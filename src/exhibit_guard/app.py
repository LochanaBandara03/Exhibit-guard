"""Entry point: auto-routed setup wizard (RGB ROI -> 3-D artifact -> margins) and guard mode."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np

from exhibit_guard import __version__, artifact, config, geometry, synthetic
from exhibit_guard.alarm import AlarmReason, AlarmState
from exhibit_guard.detection import (
    BackgroundModel,
    DynamicGuard,
    Guard,
    GuardResult,
    clean_depth,
    effective_safety_box,
)
from exhibit_guard.logger import DEFAULT_EVENTS_DIR, EventLogger
from exhibit_guard.sources import CameraError, EndOfSource, PlaybackSource, RealSenseSource

WINDOW_NAME = "Exhibit Guard"
CYAN_BGR = (255, 220, 0)
YELLOW_BGR = (0, 255, 255)
GREEN_BGR = (0, 255, 0)
GREY_BGR = (200, 200, 200)


def _ref_path_for(cfg_path: Path) -> Path:
    return cfg_path.with_name("artifact_ref.npz")


def _beep() -> None:
    try:
        import winsound

        winsound.Beep(1000, 150)
    except Exception:
        pass


def _colorize_depth(depth_m: np.ndarray, max_m: float = 3.0) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0)
    norm = np.zeros(depth_m.shape, dtype=np.uint8)
    norm[valid] = np.clip((depth_m[valid] / max_m) * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def _build_source(args: argparse.Namespace):
    if args.source == "realsense":
        return RealSenseSource()
    if args.source == "synthetic":
        return synthetic.SyntheticSource(synthetic.SCENARIOS[args.scenario], seed=0)
    return PlaybackSource(Path(args.source), realtime=args.realtime)


def _sync_intrinsics(cfg: config.Config, source) -> config.Config:
    if source.intrinsics.source != "placeholder":
        return replace(cfg, intrinsics=source.intrinsics)
    return cfg


def _parse_roi(value: str) -> tuple[int, int, int, int]:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--roi must be 'x,y,w,h', got {value!r}")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as err:
        raise ValueError(f"--roi values must be integers, got {value!r}") from err
    if w <= 0 or h <= 0:
        raise ValueError(f"--roi width and height must be positive, got {value!r}")
    return x, y, w, h


def _draw_guard_rgb(
    frame_color: np.ndarray,
    depth_m: np.ndarray,
    cfg: config.Config,
    res: GuardResult,
    show_hint: bool = True,
) -> np.ndarray:
    vis = frame_color.copy()
    box = res.active_safety_box if res.active_safety_box is not None else effective_safety_box(cfg)
    box_color = GREEN_BGR
    if res.state == AlarmState.SUSPECT:
        box_color = YELLOW_BGR
    elif res.state == AlarmState.ALARM:
        box_color = (0, 0, 255)
    T = cfg.world.matrix()
    K = cfg.intrinsics.matrix()
    if res.home_box is not None:
        geometry.draw_box_wireframe(vis, res.home_box, T, K, color=GREY_BGR, thickness=1, depth_m=depth_m)
    tracked_art = res.tracked_artifact if res.tracked_artifact is not None else (cfg.artifact if cfg.artifact.configured else None)
    if tracked_art is not None:
        art_box = geometry.Box(centre=tracked_art.centre, size=tracked_art.size, yaw=0.0)
        geometry.draw_box_wireframe(vis, art_box, T, K, color=CYAN_BGR, thickness=1, depth_m=depth_m)
    geometry.draw_box_wireframe(vis, box, T, K, color=box_color, thickness=2, depth_m=depth_m)

    for track in res.tracks:
        x, y, w, h = track.blob.bbox_px
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 165, 255), 2)
        cv2.putText(
            vis,
            f"#{track.track_id} {track.blob.area_cm2:.0f}cm2",
            (x, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            1,
        )

    if not res.bg_ready:
        status = f"LEARNING BG {int(res.bg_progress * 100)}%"
        status_color = (255, 200, 0)
    elif res.state == AlarmState.ALARM:
        reason_lbl = res.alarm_reason.value.upper().replace("_", " ") if res.alarm_reason != AlarmReason.NONE else "INTRUSION"
        status = f"ALARM: {reason_lbl}!"
        status_color = (0, 0, 255)
        cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, 45), (0, 0, 200), -1)
    else:
        status = f"STATE: {res.state.value}"
        status_color = box_color

    cv2.putText(
        vis,
        status,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255) if res.state == AlarmState.ALARM else status_color,
        2,
    )
    if res.track_status is not None:
        trk_color = GREEN_BGR if res.track_status == "TRACKING" and res.in_home_zone else (0, 140, 255)
        trk_txt = f"TRACK: {res.track_status} ({int(res.track_confidence * 100)}%)"
        if not res.in_home_zone:
            trk_txt += " | OUT OF ZONE"
        cv2.putText(vis, trk_txt, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, trk_color, 2)
    elif res.view_blocked:
        cv2.putText(vis, "VIEW BLOCKED", (12, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 140, 255), 2)
    if show_hint:
        hint = "Q: quit" if res.track_status is not None else "B: re-learn BG | Q: quit"
        cv2.putText(vis, hint, (12, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return vis


def _draw_guard_hud(frame_color: np.ndarray, depth_m: np.ndarray, cfg: config.Config, res: GuardResult) -> np.ndarray:
    vis = _draw_guard_rgb(frame_color, depth_m, cfg, res, show_hint=True)
    return np.hstack([vis, _colorize_depth(depth_m)])


def run_guard(
    source,
    cfg: config.Config,
    bg_path: Path,
    events_dir: Path,
    learn_frames: int = 30,
    display: bool = True,
    beep: bool = True,
    max_frames: int | None = None,
    verify_startup: bool = True,
    dynamic: bool = False,
    ref_path: Path | None = None,
) -> int:
    """Run Guard mode (static or dynamic tracking) over any DepthSource; returns number of alarms triggered."""
    cfg = _sync_intrinsics(cfg, source)
    use_dynamic = bool(dynamic or cfg.tracking.enabled)
    bg_model = None
    if use_dynamic:
        chosen_ref = ref_path if ref_path is not None else _ref_path_for(config.DEFAULT_PATH)
        if not chosen_ref.exists():
            raise FileNotFoundError(
                f"no artifact reference found at {chosen_ref}; run --mode setup once to save artifact_ref.npz"
            )
        ref = artifact.load_artifact_reference(chosen_ref)
        guard = DynamicGuard(cfg, ref)
        print(f"Dynamic tracking active (ref={chosen_ref.name}, home_rule={cfg.tracking.home_rule}).")
    else:
        bg_model = BackgroundModel.load(bg_path) if bg_path.exists() else None
        guard = Guard(cfg, bg_model=bg_model, learn_frames=learn_frames)
    logger = EventLogger(events_dir=events_dir)
    alarms = 0
    frames = 0
    last_ts = None
    verified = False

    try:
        while max_frames is None or frames < max_frames:
            try:
                frame = source.read()
            except EndOfSource:
                break
            frames += 1
            last_ts = frame.timestamp

            if not use_dynamic and not verified and verify_startup and bg_model is not None:
                verified = True
                if cfg.artifact.configured or cfg.world.source != "placeholder":
                    ok, ratio = artifact.verify_artifact_present(clean_depth(frame.depth_m), cfg, bg_model)
                    pct = ratio * 100.0
                    if ok:
                        print(f"Artifact verified ({pct:.0f}% depth match). Continuous 3-D guard active.")
                    else:
                        print(
                            f"WARNING: Saved artifact depth match low ({pct:.0f}%) — verify camera/artifact have not moved."
                        )

            res = guard.process(frame)
            logger.handle(frame, res, cfg)
            if res.triggered:
                alarms += 1
                if beep:
                    _beep()
            if display:
                panel = _draw_guard_hud(frame.color, frame.depth_m, cfg, res)
                cv2.imshow(WINDOW_NAME, panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("b") and not use_dynamic:
                    guard.reset_background()
    finally:
        logger.close(last_ts)
        if display:
            cv2.destroyAllWindows()
    return alarms


def run_headless_setup(
    source,
    cfg: config.Config,
    cfg_path: Path,
    bg_path: Path,
    roi_px: tuple[int, int, int, int],
    margins: config.Margins,
    learn_frames: int = 30,
    object_depth_cm: float | None = None,
) -> config.Config:
    """Non-interactive Step 1 setup: stabilize depth, extract front-anchored 3-D artifact, save config & background."""
    cfg = _sync_intrinsics(cfg, source)
    bg_model = BackgroundModel(target_frames=learn_frames)
    last_color = None

    while not bg_model.is_ready:
        try:
            frame = source.read()
        except EndOfSource:
            break
        last_color = frame.color
        bg_model.add_frame(clean_depth(frame.depth_m))

    if not bg_model.is_ready:
        if bg_model._samples:
            bg_model.finalize()
        else:
            raise artifact.ArtifactExtractionError("source ended before capturing any frames for setup")

    obj_depth_m = None if object_depth_cm is None else object_depth_cm / 100.0
    extracted = artifact.extract_artifact_from_roi(
        bg_model.median,
        roi_px,
        cfg.intrinsics.matrix(),
        color_bgr=last_color,
        margins=margins,
        object_depth_m=obj_depth_m,
    )
    cfg = replace(
        cfg,
        world=extracted.world,
        artifact=extracted.artifact,
        box=extracted.safety_box,
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    bg_path.parent.mkdir(parents=True, exist_ok=True)
    config.save(cfg, cfg_path)
    bg_model.save(bg_path)
    ref_path = _ref_path_for(cfg_path)
    if last_color is not None:
        ref = artifact.build_artifact_reference(last_color, extracted, artifact_override=extracted.artifact)
        artifact.save_artifact_reference(ref, ref_path)
    sx, sy, sz = extracted.artifact.size
    print(
        f"Saved artifact ({sx * 100:.1f} x {sy * 100:.1f} x {sz * 100:.1f} cm, "
        f"world={extracted.world.source}) to {cfg_path.name}, {bg_path.name} and {ref_path.name}"
    )
    return cfg


def _tint_mask(image: np.ndarray, mask: np.ndarray, color_bgr=CYAN_BGR, alpha: float = 0.35) -> np.ndarray:
    out = image.copy()
    if np.any(mask):
        tint = np.empty_like(out[mask], dtype=np.float32)
        tint[:] = np.asarray(color_bgr, dtype=np.float32)
        out[mask] = np.clip((1.0 - alpha) * out[mask].astype(np.float32) + alpha * tint, 0, 255).astype(np.uint8)
    return out


def _noop(_val: int) -> None:
    pass


def _clamp_trackbar_cm(val_m: float, lo: int = 1, hi: int = 100) -> int:
    return max(lo, min(hi, int(round(val_m * 100.0))))


def run_setup(
    source,
    cfg: config.Config,
    cfg_path: Path,
    bg_path: Path,
    default_margin_cm: float = 10.0,
    learn_frames: int = 30,
    object_depth_cm: float | None = None,
) -> tuple[config.Config, bool]:
    """Interactive 3-stage Setup Wizard: Select ROI -> Extract 3-D Artifact -> Set Depth & Safety Margins."""
    cfg = _sync_intrinsics(cfg, source)
    bg_model = BackgroundModel(target_frames=learn_frames)

    stage = "SELECT_ROI"
    status_msg = "Step 1/3: Drag box around artifact | ENTER/SPACE: confirm | R: reset | Q: quit"
    extracted: artifact.ArtifactExtraction | None = None
    trackbars_created = False
    last_uniform_cm = max(0, min(100, int(round(default_margin_cm))))

    # Mouse ROI drag state (in RGB panel coordinates).
    drag_state = {
        "dragging": False,
        "start": None,
        "current": None,
        "roi": None,
        "frame_wh": (cfg.intrinsics.width, cfg.intrinsics.height),
    }

    def _on_mouse(event, x, y, _flags, _param):
        if stage != "SELECT_ROI":
            return
        w, h = drag_state["frame_wh"]
        xc = max(0, min(int(x), w - 1))
        yc = max(0, min(int(y), h - 1))
        if event == cv2.EVENT_LBUTTONDOWN:
            drag_state["dragging"] = True
            drag_state["start"] = (xc, yc)
            drag_state["current"] = (xc, yc)
            drag_state["roi"] = None
        elif event == cv2.EVENT_MOUSEMOVE and drag_state["dragging"]:
            drag_state["current"] = (xc, yc)
        elif event == cv2.EVENT_LBUTTONUP and drag_state["dragging"]:
            drag_state["dragging"] = False
            sx, sy = drag_state["start"]
            x0, x1 = min(sx, xc), max(sx, xc)
            y0, y1 = min(sy, yc), max(sy, yc)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                drag_state["roi"] = (x0, y0, x1 - x0, y1 - y0)

    def _ensure_margin_trackbars() -> None:
        nonlocal trackbars_created, last_uniform_cm
        if trackbars_created or extracted is None:
            return
        init = max(0, min(100, int(round(default_margin_cm))))
        init_depth = _clamp_trackbar_cm(extracted.artifact.size[2], lo=3, hi=150)
        last_uniform_cm = init
        cv2.createTrackbar("Obj Depth cm", WINDOW_NAME, init_depth, 150, _noop)
        cv2.createTrackbar("Margin cm", WINDOW_NAME, init, 100, _noop)
        cv2.createTrackbar("Side X cm", WINDOW_NAME, init, 100, _noop)
        cv2.createTrackbar("Top Y cm", WINDOW_NAME, init, 100, _noop)
        cv2.createTrackbar("Bottom Y cm", WINDOW_NAME, 0, 100, _noop)
        cv2.createTrackbar("Depth Z cm", WINDOW_NAME, init, 100, _noop)
        trackbars_created = True

    def _read_depth_and_margins() -> tuple[float, config.Margins]:
        nonlocal last_uniform_cm
        obj_depth_cm_val = max(3, cv2.getTrackbarPos("Obj Depth cm", WINDOW_NAME))
        uni = max(0, cv2.getTrackbarPos("Margin cm", WINDOW_NAME))
        if uni != last_uniform_cm:
            last_uniform_cm = uni
            cv2.setTrackbarPos("Side X cm", WINDOW_NAME, uni)
            cv2.setTrackbarPos("Top Y cm", WINDOW_NAME, uni)
            cv2.setTrackbarPos("Depth Z cm", WINDOW_NAME, uni)
        sx_cm = max(0, cv2.getTrackbarPos("Side X cm", WINDOW_NAME))
        ty_cm = max(0, cv2.getTrackbarPos("Top Y cm", WINDOW_NAME))
        by_cm = max(0, cv2.getTrackbarPos("Bottom Y cm", WINDOW_NAME))
        dz_cm = max(0, cv2.getTrackbarPos("Depth Z cm", WINDOW_NAME))
        return obj_depth_cm_val / 100.0, config.Margins(
            left_right_m=sx_cm / 100.0,
            top_m=ty_cm / 100.0,
            bottom_m=by_cm / 100.0,
            front_back_m=dz_cm / 100.0,
        )

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)
    saved = False

    try:
        while True:
            try:
                frame = source.read()
            except EndOfSource:
                break

            h, w = frame.color.shape[:2]
            drag_state["frame_wh"] = (w, h)
            vis = frame.color.copy()
            K = cfg.intrinsics.matrix()

            if stage == "SELECT_ROI":
                active_roi = drag_state["roi"]
                if drag_state["dragging"] and drag_state["start"] and drag_state["current"]:
                    x0, y0 = drag_state["start"]
                    x1, y1 = drag_state["current"]
                    cv2.rectangle(vis, (x0, y0), (x1, y1), YELLOW_BGR, 2)
                elif active_roi is not None:
                    x, y, rw, rh = active_roi
                    cv2.rectangle(vis, (x, y), (x + rw, y + rh), YELLOW_BGR, 2)
                    cv2.putText(
                        vis,
                        f"ROI: {rw}x{rh} px",
                        (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        YELLOW_BGR,
                        2,
                    )

            elif stage == "EXTRACT":
                if not bg_model.is_ready:
                    bg_model.add_frame(clean_depth(frame.depth_m))
                    status_msg = f"Stabilizing 3-D depth {int(bg_model.progress * 100)}%..."
                    if bg_model.is_ready and drag_state["roi"] is not None:
                        try:
                            m0 = default_margin_cm / 100.0
                            init_margins = config.Margins(
                                left_right_m=m0, top_m=m0, bottom_m=0.0, front_back_m=m0
                            )
                            obj_depth_m = None if object_depth_cm is None else object_depth_cm / 100.0
                            extracted = artifact.extract_artifact_from_roi(
                                bg_model.median,
                                drag_state["roi"],
                                K,
                                color_bgr=frame.color,
                                margins=init_margins,
                                object_depth_m=obj_depth_m,
                            )
                            ax, ay, az = extracted.artifact.size
                            status_msg = (
                                f"Step 2/3: Artifact {ax * 100:.1f}x{ay * 100:.1f}x{az * 100:.1f} cm "
                                f"({extracted.world.source}) | ENTER: margins | R: reselect"
                            )
                        except artifact.ArtifactExtractionError as err:
                            bg_model.reset()
                            drag_state["roi"] = None
                            extracted = None
                            stage = "SELECT_ROI"
                            status_msg = f"Extraction failed ({err}). Drag ROI again."
                elif extracted is not None:
                    vis = _tint_mask(vis, extracted.fg_mask, color_bgr=CYAN_BGR, alpha=0.35)
                    art_box = geometry.Box(centre=extracted.artifact.centre, size=extracted.artifact.size, yaw=0.0)
                    geometry.draw_box_wireframe(
                        vis, art_box, extracted.world.matrix(), K, color=CYAN_BGR, thickness=2, depth_m=frame.depth_m
                    )

            elif stage == "MARGINS" and extracted is not None:
                _ensure_margin_trackbars()
                obj_depth_m, margins = _read_depth_and_margins()
                grown_artifact = artifact.with_object_depth(extracted.artifact, obj_depth_m)
                safety_box = artifact.compute_safety_box(grown_artifact, margins=margins)
                T = extracted.world.matrix()
                art_box = geometry.Box(centre=grown_artifact.centre, size=grown_artifact.size, yaw=0.0)
                outer_box = geometry.Box(centre=safety_box.centre, size=safety_box.size, yaw=0.0)
                geometry.draw_box_wireframe(vis, art_box, T, K, color=CYAN_BGR, thickness=2, depth_m=frame.depth_m)
                geometry.draw_box_wireframe(vis, outer_box, T, K, color=GREEN_BGR, thickness=2, depth_m=frame.depth_m)
                sx, sy, sz = safety_box.size
                status_msg = (
                    f"Step 3/3: Safety box {sx * 100:.0f}x{sy * 100:.0f}x{sz * 100:.0f} cm | "
                    "S/ENTER: save | [/]: +-1cm | R: reselect"
                )

            cv2.putText(vis, status_msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, YELLOW_BGR, 2)
            cv2.imshow(WINDOW_NAME, np.hstack([vis, _colorize_depth(frame.depth_m)]))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if stage == "SELECT_ROI":
                if key in (13, 32) and drag_state["roi"] is not None:
                    bg_model.reset()
                    extracted = None
                    stage = "EXTRACT"
                    status_msg = "Stabilizing 3-D depth 0%..."
                elif key == ord("r"):
                    drag_state["roi"] = None
                    drag_state["dragging"] = False
                    status_msg = "Step 1/3: Drag box around artifact | ENTER/SPACE: confirm | R: reset | Q: quit"

            elif stage == "EXTRACT":
                if key == ord("r"):
                    bg_model.reset()
                    extracted = None
                    drag_state["roi"] = None
                    stage = "SELECT_ROI"
                    status_msg = "Step 1/3: Drag box around artifact | ENTER/SPACE: confirm | R: reset | Q: quit"
                elif key in (13, 32) and extracted is not None:
                    stage = "MARGINS"
                    _ensure_margin_trackbars()

            elif stage == "MARGINS" and extracted is not None:
                if key == ord("r"):
                    bg_model.reset()
                    extracted = None
                    drag_state["roi"] = None
                    stage = "SELECT_ROI"
                    status_msg = "Step 1/3: Drag box around artifact | ENTER/SPACE: confirm | R: reset | Q: quit"
                elif key == ord("["):
                    new_u = max(0, cv2.getTrackbarPos("Margin cm", WINDOW_NAME) - 1)
                    cv2.setTrackbarPos("Margin cm", WINDOW_NAME, new_u)
                elif key == ord("]"):
                    new_u = min(100, cv2.getTrackbarPos("Margin cm", WINDOW_NAME) + 1)
                    cv2.setTrackbarPos("Margin cm", WINDOW_NAME, new_u)
                elif key in (ord("s"), 13):
                    obj_depth_m, margins = _read_depth_and_margins()
                    grown_artifact = artifact.with_object_depth(extracted.artifact, obj_depth_m)
                    safety_box = artifact.compute_safety_box(grown_artifact, margins=margins)
                    updated_artifact = replace(grown_artifact, margins=margins)
                    cfg = replace(cfg, world=extracted.world, artifact=updated_artifact, box=safety_box)
                    cfg_path.parent.mkdir(parents=True, exist_ok=True)
                    bg_path.parent.mkdir(parents=True, exist_ok=True)
                    config.save(cfg, cfg_path)
                    bg_model.save(bg_path)
                    ref = artifact.build_artifact_reference(frame.color, extracted, artifact_override=updated_artifact)
                    artifact.save_artifact_reference(ref, _ref_path_for(cfg_path))
                    saved = True
                    break
    finally:
        cv2.destroyAllWindows()
    return cfg, saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exhibit Guard: 3-D depth-camera exhibit alarm")
    parser.add_argument("--mode", choices=["ui", "auto", "guard", "setup"], default="ui")
    parser.add_argument("--source", default=None, help="'realsense', 'synthetic', or a recording folder")
    parser.add_argument("--scenario", choices=sorted(synthetic.SCENARIOS), default="empty")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    parser.add_argument("--background", type=Path, default=None, help="path to background.npz (defaults next to config)")
    parser.add_argument("--events-dir", type=Path, default=DEFAULT_EVENTS_DIR)
    parser.add_argument("--margin-cm", type=float, default=10.0, help="default safety margin around artifact in centimetres")
    parser.add_argument(
        "--object-depth-cm",
        type=float,
        default=None,
        help="override artifact thickness growing into depth (+Z) from its front face in cm",
    )
    parser.add_argument("--roi", type=str, default=None, help="x,y,w,h pixel ROI on RGB frame for non-interactive setup")
    parser.add_argument("--marker-size", type=float, default=0.10, help="(deprecated) ArUco marker side length in metres")
    parser.add_argument("--marker-id", type=int, default=None, help="(deprecated) ArUco marker ID")
    parser.add_argument("--learn-frames", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-display", action="store_true", help="run headlessly without OpenCV windows")
    parser.add_argument("--no-beep", action="store_true", help="disable audible alarm beep")
    parser.add_argument("--realtime", action="store_true", help="play back recordings in real time")
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="enable dynamic RGB-D artifact tracking and moving 3-D safety box",
    )
    parser.add_argument("--host", default="127.0.0.1", help="host interface for the local Web UI server")
    parser.add_argument("--port", type=int, default=8765, help="port for the local Web UI server")
    parser.add_argument("--no-browser", action="store_true", help="do not auto-open the browser in Web UI mode")
    args = parser.parse_args(argv)

    if args.margin_cm < 0:
        print("ERROR: --margin-cm must be non-negative", file=sys.stderr)
        return 2
    if args.object_depth_cm is not None and args.object_depth_cm <= 0:
        print("ERROR: --object-depth-cm must be positive", file=sys.stderr)
        return 2

    bg_path = args.background if args.background is not None else args.config.with_name("background.npz")

    if args.mode == "ui":
        from exhibit_guard import web_ui

        print(f"Exhibit Guard {__version__} | OpenCV {cv2.__version__}, NumPy {np.__version__}")
        return web_ui.run_web_ui(
            cfg_path=args.config,
            bg_path=bg_path,
            events_dir=args.events_dir,
            host=args.host,
            port=args.port,
            no_browser=args.no_browser,
            learn_frames=args.learn_frames,
            default_margin_cm=args.margin_cm,
            initial_dynamic=args.dynamic,
            initial_beep=not args.no_beep,
            auto_source=args.source,
            scenario=args.scenario,
            realtime=args.realtime,
        )

    if args.source is None:
        args.source = "synthetic"

    roi_px: tuple[int, int, int, int] | None = None
    if args.roi is not None:
        try:
            roi_px = _parse_roi(args.roi)
        except ValueError as err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 2

    m = args.margin_cm / 100.0
    default_margins = config.Margins(left_right_m=m, top_m=m, bottom_m=0.0, front_back_m=m)

    print(f"Exhibit Guard {__version__} | OpenCV {cv2.__version__}, NumPy {np.__version__}")
    cfg = config.load(args.config)
    for warning in config.placeholder_warnings(cfg):
        print(f"WARNING: {warning}")

    try:
        source = _build_source(args)
    except CameraError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    try:
        if args.mode == "setup":
            if roi_px is not None:
                run_headless_setup(
                    source,
                    cfg,
                    args.config,
                    bg_path,
                    roi_px=roi_px,
                    margins=default_margins,
                    learn_frames=args.learn_frames,
                    object_depth_cm=args.object_depth_cm,
                )
            elif args.no_display:
                print("ERROR: setup mode requires a display window (or --roi x,y,w,h)", file=sys.stderr)
                return 1
            else:
                run_setup(
                    source,
                    cfg,
                    args.config,
                    bg_path,
                    default_margin_cm=args.margin_cm,
                    learn_frames=args.learn_frames,
                    object_depth_cm=args.object_depth_cm,
                )
        elif args.mode == "auto":
            if not config.has_saved_artifact(cfg, bg_path):
                print("No saved artifact found — starting Step 1 (Artifact Setup)...")
                if roi_px is not None:
                    cfg = run_headless_setup(
                        source,
                        cfg,
                        args.config,
                        bg_path,
                        roi_px=roi_px,
                        margins=default_margins,
                        learn_frames=args.learn_frames,
                        object_depth_cm=args.object_depth_cm,
                    )
                    saved = True
                elif args.no_display:
                    print(
                        "ERROR: no saved artifact found; run interactive setup first or provide --roi x,y,w,h",
                        file=sys.stderr,
                    )
                    return 1
                else:
                    cfg, saved = run_setup(
                        source,
                        cfg,
                        args.config,
                        bg_path,
                        default_margin_cm=args.margin_cm,
                        learn_frames=args.learn_frames,
                        object_depth_cm=args.object_depth_cm,
                    )
                if not saved:
                    print("Setup cancelled before saving; exiting.")
                    return 0

            alarms = run_guard(
                source,
                cfg,
                bg_path,
                args.events_dir,
                learn_frames=args.learn_frames,
                display=not args.no_display,
                beep=not args.no_beep,
                max_frames=args.max_frames,
                dynamic=args.dynamic,
                ref_path=_ref_path_for(args.config),
            )
            print(f"Guard finished: {alarms} alarm(s) triggered.")
        else:
            alarms = run_guard(
                source,
                cfg,
                bg_path,
                args.events_dir,
                learn_frames=args.learn_frames,
                display=not args.no_display,
                beep=not args.no_beep,
                max_frames=args.max_frames,
                dynamic=args.dynamic,
                ref_path=_ref_path_for(args.config),
            )
            print(f"Guard finished: {alarms} alarm(s) triggered.")
    except (artifact.ArtifactExtractionError, FileNotFoundError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
