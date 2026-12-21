"""Entry point: setup mode and guard mode."""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard import __version__, calibration, config, enrollment, geometry, synthetic
from exhibit_guard.alarm import AlarmController, AlarmState, AudibleOutput, VisualAlertOutput
from exhibit_guard.detection import BackgroundModel, Guard, GuardResult, clean_depth, monitored_box
from exhibit_guard.logger import DEFAULT_EVENTS_DIR, EventLogger
from exhibit_guard.sources import CameraError, EndOfSource, PlaybackSource, RealSenseSource, check_rgb_quality
from exhibit_guard.state import SystemState

WINDOW_NAME = "Exhibit Guard"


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


def _draw_guard_hud(
    frame_color: np.ndarray,
    depth_m: np.ndarray,
    cfg: config.Config,
    res: GuardResult,
    *,
    allow_bg_reset: bool = False,
    awaiting_bg_reset_confirm: bool = False,
) -> np.ndarray:
    vis = frame_color.copy()
    box = monitored_box(cfg)
    box_color = (0, 255, 0)
    if res.state == AlarmState.SUSPECT:
        box_color = (0, 255, 255)
    elif res.state == AlarmState.ALARM:
        box_color = (0, 0, 255)
    elif res.state == AlarmState.FAULT:
        box_color = (255, 0, 255)
    geometry.draw_box_wireframe(vis, box, cfg.world.matrix(), cfg.intrinsics.matrix(), color=box_color, thickness=2)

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

    if res.system_state == SystemState.FAULT or res.state == AlarmState.FAULT:
        status = "SYSTEM: FAULT"
        status_color = (255, 0, 255)
    elif not res.bg_ready or res.system_state == SystemState.STARTING:
        status = f"STARTING: LEARNING BG {int(res.bg_progress * 100)}%"
        status_color = (255, 200, 0)
    elif res.system_state == SystemState.ALARM or res.state == AlarmState.ALARM:
        status = "ALARM: EXHIBIT MISSING!" if res.exhibit_missing else "ALARM!"
        status_color = (0, 0, 255)
        cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, 45), (0, 0, 200), -1)
    elif res.system_state in (SystemState.DEGRADED, SystemState.RECOVERY_CHECK):
        status = f"SYSTEM: {res.system_state.value}"
        status_color = (0, 140, 255)
    else:
        status = f"STATE: {res.state.value}"
        status_color = box_color

    cv2.putText(vis, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255) if res.state == AlarmState.ALARM else status_color, 2)
    if res.view_blocked:
        cv2.putText(vis, "DEGRADED: VIEW BLOCKED", (12, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 140, 255), 2)
    if awaiting_bg_reset_confirm:
        footer = "MAINTENANCE: press Y to confirm BG reset, any other key to cancel"
    elif allow_bg_reset:
        footer = "B+Y: re-learn BG (maintenance) | Q: quit"
    else:
        footer = "Q: quit"
    cv2.putText(vis, footer, (12, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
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
    alarm_controller: AlarmController | None = None,
    event_logger: EventLogger | None = None,
    recovery_frames: int = 5,
    max_camera_retries: int = 3,
    camera_retry_delay_s: float = 0.05,
    allow_placeholder: bool = False,
    allow_bg_reset: bool = False,
    check_rgb: bool = False,
    exhibit_profile_path: Path | None = None,
) -> int:
    """Run Guard mode over any DepthSource; returns number of alarms triggered."""
    cfg = _sync_intrinsics(cfg, source)
    if config.is_placeholder(cfg) and not allow_placeholder:
        print(
            "SYSTEM STATE -> CALIBRATION_REQUIRED (placeholder intrinsics/world; pass --allow-placeholder for dev runs)",
            file=sys.stderr,
        )
        return 0
    bg_model = BackgroundModel.load(bg_path) if bg_path.exists() else None
    if bg_model is not None:
        expected_shape = (cfg.intrinsics.height, cfg.intrinsics.width)
        if bg_model.median.shape != expected_shape or bg_model.std.shape != expected_shape:
            print(
                f"SYSTEM STATE -> FAULT (background shape {bg_model.median.shape}/{bg_model.std.shape} does not match intrinsics {expected_shape})",
                file=sys.stderr,
            )
            return 0
    exhibit_profile = None
    if exhibit_profile_path is not None and Path(exhibit_profile_path).exists():
        exhibit_profile = enrollment.ExhibitProfile.load(exhibit_profile_path)
        expected_shape = (cfg.intrinsics.height, cfg.intrinsics.width)
        if exhibit_profile.mask.shape != expected_shape:
            print(
                f"SYSTEM STATE -> FAULT (exhibit profile shape {exhibit_profile.mask.shape} does not match intrinsics {expected_shape})",
                file=sys.stderr,
            )
            return 0
    guard = Guard(
        cfg,
        bg_model=bg_model,
        learn_frames=learn_frames,
        recovery_frames=recovery_frames,
        exhibit_profile=exhibit_profile,
    )
    logger = event_logger if event_logger is not None else EventLogger(events_dir=events_dir)
    owns_controller = alarm_controller is None
    if alarm_controller is None:
        outputs = []
        if display:
            outputs.append(VisualAlertOutput())
        if beep:
            outputs.append(AudibleOutput())
        alarm_controller = AlarmController(outputs)
    alarms = 0
    frames = 0
    last_ts = None
    camera_failures = 0
    fault_alarm_active = False
    awaiting_bg_reset_confirm = False
    last_system_state: SystemState | None = None

    def _audit(event_type: str, message: str, **details: object) -> None:
        if isinstance(logger, EventLogger):
            try:
                logger.audit.log(event_type, message, **details)
            except OSError as err:
                print(f"ERROR: audit logging failed: {err}", file=sys.stderr)

    def _report_system_state(state: SystemState, reason: str | None = None) -> None:
        nonlocal last_system_state
        if state == last_system_state:
            return
        last_system_state = state
        suffix = f" ({reason})" if reason else ""
        msg = f"SYSTEM STATE -> {state.value}{suffix}"
        if state in (SystemState.DEGRADED, SystemState.FAULT, SystemState.CALIBRATION_REQUIRED):
            print(msg, file=sys.stderr)
        elif state in (SystemState.RECOVERY_CHECK, SystemState.MONITORING):
            print(msg)
        _audit("state_transition", msg, state=state.value, reason=reason or "")

    _audit("startup", "guard mode started", display=display, allow_placeholder=allow_placeholder)
    try:
        while max_frames is None or frames < max_frames:
            try:
                frame = source.read()
            except EndOfSource:
                break
            except CameraError as err:
                camera_failures += 1
                guard.alarm.set_fault()
                guard.system_state.transition(SystemState.FAULT, f"camera error: {err}")
                _report_system_state(SystemState.FAULT, f"camera error: {err}")
                print(
                    f"CAMERA FAULT ({camera_failures}/{max_camera_retries}): {err}",
                    file=sys.stderr,
                )
                if not alarm_controller.command_active:
                    alarm_controller.trigger()
                    fault_alarm_active = True
                if display:
                    h, w = cfg.intrinsics.height, cfg.intrinsics.width
                    banner = np.zeros((h, w, 3), dtype=np.uint8)
                    cv2.putText(banner, f"SYSTEM FAULT: {err}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    cv2.imshow(WINDOW_NAME, banner)
                    cv2.waitKey(1)
                if camera_failures >= max_camera_retries:
                    print("ERROR: camera recovery retries exhausted; exiting guard loop.", file=sys.stderr)
                    break
                if camera_retry_delay_s > 0:
                    time.sleep(camera_retry_delay_s)
                continue

            if camera_failures > 0:
                camera_failures = 0
                guard.alarm.clear_fault()
                if fault_alarm_active:
                    alarm_controller.clear()
                    fault_alarm_active = False
                if guard.bg_model.is_ready:
                    guard.system_state.transition(SystemState.RECOVERY_CHECK, "camera stream restored")
            frames += 1
            last_ts = frame.timestamp
            res = guard.process(frame)
            if check_rgb:
                rgb_ok, rgb_reason = check_rgb_quality(frame.color)
                if not rgb_ok:
                    guard.system_state.transition(SystemState.DEGRADED, rgb_reason)
                    _report_system_state(SystemState.DEGRADED, rgb_reason)
            _report_system_state(res.system_state, guard.system_state.reason)
            if res.triggered:
                alarms += 1
                alarm_controller.trigger(event_id=alarms)
            elif res.ended:
                alarm_controller.clear()
            if alarm_controller.has_fault:
                print("WARNING: alarm output fault active", file=sys.stderr)
            try:
                if isinstance(logger, EventLogger):
                    logger.handle(frame, res, cfg, alarm_requested=alarm_controller.command_active)
                else:
                    logger.handle(frame, res, cfg)
            except Exception as err:
                print(f"ERROR: event logging failed (alarm not suppressed): {err}", file=sys.stderr)
            if display:
                panel = _draw_guard_hud(
                    frame.color,
                    frame.depth_m,
                    cfg,
                    res,
                    allow_bg_reset=allow_bg_reset,
                    awaiting_bg_reset_confirm=awaiting_bg_reset_confirm,
                )
                cv2.imshow(WINDOW_NAME, panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if awaiting_bg_reset_confirm and key != 255:
                    awaiting_bg_reset_confirm = False
                    if key == ord("y"):
                        guard.reset_background()
                        alarm_controller.clear()
                        _audit("background_reset", "operator confirmed maintenance background reset")
                        print("MAINTENANCE AUDIT: background reset confirmed by operator", file=sys.stderr)
                    else:
                        print("MAINTENANCE: background reset cancelled", file=sys.stderr)
                elif key == ord("b"):
                    if not allow_bg_reset:
                        print(
                            "WARNING: background reset blocked (requires maintenance mode --allow-bg-reset)",
                            file=sys.stderr,
                        )
                    else:
                        awaiting_bg_reset_confirm = True
                        print("MAINTENANCE: press 'y' to confirm background reset, any other key to cancel", file=sys.stderr)
    finally:
        _audit("shutdown", "guard mode stopped", alarms=alarms)
        if owns_controller:
            alarm_controller.close()
        try:
            logger.close(last_ts)
        except Exception as err:
            print(f"ERROR: failed to close event logger: {err}", file=sys.stderr)
        if display:
            cv2.destroyAllWindows()
    return alarms


def run_setup(
    source,
    cfg: config.Config,
    cfg_path: Path,
    bg_path: Path,
    marker_size_m: float = 0.10,
    marker_id: int | None = None,
    learn_frames: int = 30,
) -> config.Config:
    """Interactive Setup mode: capture marker pose, adjust box, learn background, save config."""
    cfg = _sync_intrinsics(cfg, source)
    bg_model = BackgroundModel(target_frames=learn_frames)
    learning_bg = False
    status_msg = "C: marker | B: learn BG | S: save | Q: quit"

    try:
        while True:
            try:
                frame = source.read()
            except EndOfSource:
                break

            if learning_bg and not bg_model.is_ready:
                bg_model.add_frame(clean_depth(frame.depth_m))
                if bg_model.is_ready:
                    learning_bg = False
                    status_msg = "Background learned. Press S to save."

            vis = frame.color.copy()
            box = geometry.Box(centre=cfg.box.centre, size=cfg.box.size, yaw=cfg.box.yaw)
            geometry.draw_box_wireframe(vis, box, cfg.world.matrix(), cfg.intrinsics.matrix(), color=(0, 255, 0), thickness=2)
            cv2.putText(vis, status_msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(
                vis,
                f"centre={tuple(round(v, 2) for v in cfg.box.centre)} size={tuple(round(v, 2) for v in cfg.box.size)} yaw={np.degrees(cfg.box.yaw):.0f}deg",
                (12, vis.shape[0] - 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                vis,
                "Move: I/K(Y) J/L(X) U/O(Z) | Yaw: R/F | Size: 1-6",
                (12, vis.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
            )
            cv2.imshow(WINDOW_NAME, np.hstack([vis, _colorize_depth(frame.depth_m)]))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            cx, cy, cz = cfg.box.centre
            sx, sy, sz = cfg.box.size
            yaw = cfg.box.yaw
            step = 0.02

            if key == ord("c"):
                T = calibration.marker_pose(
                    frame.color,
                    cfg.intrinsics.matrix(),
                    marker_size_m,
                    marker_id=marker_id,
                    dist=cfg.intrinsics.dist,
                )
                if T is None:
                    status_msg = "Marker not found; check lighting and marker size"
                else:
                    T_tuple = tuple(tuple(float(v) for v in row) for row in T)
                    cfg = replace(cfg, world=config.World(T_world_cam=T_tuple, source="marker"))
                    status_msg = "Marker pose captured! Adjust box, B for BG, S to save."
            elif key == ord("b"):
                bg_model.reset()
                learning_bg = True
                status_msg = "Learning background..."
            elif key == ord("s"):
                config.save(cfg, cfg_path)
                if bg_model.is_ready:
                    bg_path.parent.mkdir(parents=True, exist_ok=True)
                    bg_model.save(bg_path)
                    status_msg = f"Saved {cfg_path.name} and {bg_path.name}"
                else:
                    status_msg = f"Saved {cfg_path.name} (BG not learned yet)"
            elif key == ord("i"):
                cfg = replace(cfg, box=config.Box((cx, cy + step, cz), (sx, sy, sz), yaw))
            elif key == ord("k"):
                cfg = replace(cfg, box=config.Box((cx, cy - step, cz), (sx, sy, sz), yaw))
            elif key == ord("j"):
                cfg = replace(cfg, box=config.Box((cx - step, cy, cz), (sx, sy, sz), yaw))
            elif key == ord("l"):
                cfg = replace(cfg, box=config.Box((cx + step, cy, cz), (sx, sy, sz), yaw))
            elif key == ord("u"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz + step), (sx, sy, sz), yaw))
            elif key == ord("o"):
                cfg = replace(cfg, box=config.Box((cx, cy, max(0.05, cz - step)), (sx, sy, sz), yaw))
            elif key == ord("r"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (sx, sy, sz), yaw + np.radians(5.0)))
            elif key == ord("f"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (sx, sy, sz), yaw - np.radians(5.0)))
            elif key == ord("1"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (max(0.05, sx - step), sy, sz), yaw))
            elif key == ord("2"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (sx + step, sy, sz), yaw))
            elif key == ord("3"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (sx, max(0.05, sy - step), sz), yaw))
            elif key == ord("4"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (sx, sy + step, sz), yaw))
            elif key == ord("5"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (sx, sy, max(0.05, sz - step)), yaw))
            elif key == ord("6"):
                cfg = replace(cfg, box=config.Box((cx, cy, cz), (sx, sy, sz + step), yaw))
    finally:
        cv2.destroyAllWindows()
    return cfg


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) <= 1:
        argv = ["--mode", "guard", "--source", "synthetic", "--scenario", "empty", "--no-display", "--max-frames", "5"]

    parser = argparse.ArgumentParser(description="Exhibit Guard: 3-D depth-camera exhibit alarm")
    parser.add_argument("--mode", choices=["guard", "setup"], default="guard")
    parser.add_argument("--source", default="synthetic", help="'realsense', 'synthetic', or a recording folder")
    parser.add_argument("--scenario", choices=sorted(synthetic.SCENARIOS), default="empty")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    parser.add_argument("--background", type=Path, default=None, help="path to background.npz (defaults next to config)")
    parser.add_argument("--exhibit-profile", type=Path, default=None, help="optional exhibit_profile.npz for missing-exhibit alarms")
    parser.add_argument("--events-dir", type=Path, default=DEFAULT_EVENTS_DIR)
    parser.add_argument("--marker-size", type=float, default=0.10, help="ArUco marker side length in metres")
    parser.add_argument("--marker-id", type=int, default=None)
    parser.add_argument("--learn-frames", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-display", action="store_true", help="run headlessly without OpenCV windows")
    parser.add_argument("--no-beep", action="store_true", help="disable audible alarm beep")
    parser.add_argument("--realtime", action="store_true", help="play back recordings in real time")
    parser.add_argument("--allow-placeholder", action="store_true", help="allow monitoring with placeholder calibration (dev only)")
    parser.add_argument("--allow-bg-reset", action="store_true", help="enable maintenance 'b'+'y' background reset hotkey")
    args = parser.parse_args(argv)

    print(f"Exhibit Guard {__version__} | OpenCV {cv2.__version__}, NumPy {np.__version__}")
    cfg = config.load(args.config)
    for warning in config.placeholder_warnings(cfg):
        print(f"WARNING: {warning}")

    bg_path = args.background if args.background is not None else args.config.with_name("background.npz")
    try:
        source = _build_source(args)
    except CameraError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    try:
        if args.mode == "setup":
            if args.no_display:
                print("ERROR: setup mode requires a display window", file=sys.stderr)
                return 1
            run_setup(
                source,
                cfg,
                args.config,
                bg_path,
                marker_size_m=args.marker_size,
                marker_id=args.marker_id,
                learn_frames=args.learn_frames,
            )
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
                allow_placeholder=args.allow_placeholder,
                allow_bg_reset=args.allow_bg_reset,
                check_rgb=(args.source == "realsense"),
                exhibit_profile_path=args.exhibit_profile,
            )
            print(f"Guard finished: {alarms} alarm(s) triggered.")
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
