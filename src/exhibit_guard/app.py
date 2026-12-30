"""Entry point: setup mode and guard mode."""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard import __version__, calibration, config, enrollment, geometry, synthetic, ui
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
    alarms: int = 0,
) -> np.ndarray:
    vis = frame_color.copy()
    box = monitored_box(cfg)
    box_color = ui.GREEN
    if res.state == AlarmState.SUSPECT:
        box_color = ui.YELLOW
    elif res.state == AlarmState.ALARM:
        box_color = ui.RED
    elif res.state == AlarmState.FAULT:
        box_color = ui.MAGENTA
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

    progress = None
    alert = False
    if res.system_state == SystemState.FAULT or res.state == AlarmState.FAULT:
        headline, accent = "SYSTEM FAULT", ui.MAGENTA
        detail = "Camera or system error. Check the camera connection; the alarm stays raised until it recovers."
    elif not res.bg_ready or res.system_state == SystemState.STARTING:
        headline, accent = f"STARTING - learning the empty scene {int(res.bg_progress * 100)}%", ui.CYAN
        detail = "Keep everyone out of view until monitoring starts."
        progress = res.bg_progress
    elif res.system_state == SystemState.ALARM or res.state == AlarmState.ALARM:
        headline = "ALARM!  EXHIBIT MISSING" if res.exhibit_missing else "ALARM!  INTRUSION IN THE PROTECTED BOX"
        accent, alert = ui.RED, True
        detail = "Event saved to events/ (colour, depth and pre-alarm frames)."
    elif res.view_blocked:
        headline, accent = "DEGRADED - VIEW BLOCKED", ui.ORANGE
        detail = "Something between the camera and the box hides it. The system cannot see intrusions."
    elif res.system_state in (SystemState.DEGRADED, SystemState.RECOVERY_CHECK):
        headline, accent = f"{res.system_state.value.replace('_', ' ')}", ui.ORANGE
        detail = "Waiting for a run of healthy frames before monitoring resumes."
    elif res.state == AlarmState.SUSPECT:
        headline, accent = "SUSPECT - something is entering the box", ui.YELLOW
        detail = "Alarm fires if it stays for the dwell time."
    else:
        headline, accent = "MONITORING - all clear", ui.GREEN
        detail = "Only the green box is protected. People behind or beside it are ignored."

    if awaiting_bg_reset_confirm:
        keys = [[("Y", "confirm background reset"), ("any key", "cancel")]]
    elif allow_bg_reset:
        keys = [[("B", "then Y: re-learn background (maintenance)"), ("Q / Esc", "quit")]]
    else:
        keys = [[("Q / Esc", "quit")]]
    keys.append([("box colour", "green = clear, yellow = suspect, red = alarm, purple = fault")])

    return ui.compose(
        ui.label_panel(vis, "COLOUR + PROTECTED BOX"),
        ui.label_panel(_colorize_depth(depth_m), "DEPTH (red = near, blue = far)"),
        title=f"EXHIBIT GUARD  |  GUARD MODE  |  alarms this session: {alarms}",
        headline=headline,
        detail=detail,
        accent=accent,
        alert=alert,
        progress=progress,
        keys=keys,
    )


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
                    blank = np.zeros((cfg.intrinsics.height, cfg.intrinsics.width, 3), dtype=np.uint8)
                    banner = ui.compose(
                        blank,
                        blank,
                        title=f"EXHIBIT GUARD  |  GUARD MODE  |  alarms this session: {alarms}",
                        headline=f"SYSTEM FAULT - camera error ({camera_failures}/{max_camera_retries})",
                        detail=f"Retrying automatically. Check the USB cable. {err}"[:150],
                        accent=ui.MAGENTA,
                    )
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
                    alarms=alarms,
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


PLINTH_CLEARANCE_M = 0.01  # points less than 1 cm above the marker plane count as plinth, not exhibit


def fit_exhibit_box(
    color: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    cfg: config.Config,
    padding_m: float,
) -> tuple[enrollment.ExhibitProfile, config.Box]:
    """Fit the protected box around a selected exhibit, standing on the plinth.

    Plinth pixels caught in the selection are dropped (world Z below PLINTH_CLEARANCE_M), the box
    is padded sideways and on top, and its bottom face sits on the plinth (world Z = 0, the marker
    plane) rather than below it. Raises ValueError if too few exhibit points remain.
    """
    K = cfg.intrinsics.matrix()
    T = cfg.world.matrix()
    ys, xs = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0.0))
    keep = np.zeros_like(mask, dtype=bool)
    if ys.size:
        pts = geometry.apply_transform(T, geometry.deproject_points(np.column_stack((xs, ys)), depth_m[ys, xs], K))
        above = pts[:, 2] > PLINTH_CLEARANCE_M
        keep[ys[above], xs[above]] = True
    profile = enrollment.build_exhibit_profile(color, depth_m, keep, K, T, padding_m=padding_m)
    (x0, y0, _), (x1, y1, z1) = profile.bbox_world_min, profile.bbox_world_max
    top = z1 + padding_m
    centre = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, top / 2.0)
    size = (
        float(np.clip(x1 - x0 + 2 * padding_m, config.MIN_BOX_SIZE_M, config.MAX_BOX_SIZE_M)),
        float(np.clip(y1 - y0 + 2 * padding_m, config.MIN_BOX_SIZE_M, config.MAX_BOX_SIZE_M)),
        float(np.clip(top, config.MIN_BOX_SIZE_M, config.MAX_BOX_SIZE_M)),
    )
    profile = replace(profile, box_centre=centre, box_size=size)
    return profile, config.Box(centre=centre, size=size, yaw=0.0)


def _setup_step(marker_done: bool, box_done: bool, bg_done: bool, learning: bool, saved: bool) -> tuple[str, str]:
    """Headline and hint for the next thing the operator has to do."""
    if not marker_done:
        return (
            "Step 1 of 4:  Lay the ArUco marker flat on the plinth, then press C",
            "The marker sets the world frame. Lay its edges parallel to the plinth edges so the box lines up.",
        )
    if not box_done:
        return (
            "Step 2 of 4:  Press E, then click the exhibit",
            "A 3-D box is fitted around it from depth. You can also move or resize the box by hand (keys below).",
        )
    if learning:
        return "Step 3 of 4:  Learning the empty scene...", "Stay out of view. The exhibit must stay in place."
    if not bg_done:
        return (
            "Step 3 of 4:  Remove the marker, step out of view, then press B",
            "The background is learned with the exhibit in place and nobody in view.",
        )
    if not saved:
        return "Step 4 of 4:  Press S to save", "Saves config.yaml, background.npz and exhibit_profile.npz."
    return (
        "Setup complete.  Press Q, then start guard mode",
        "uv run --extra realsense exhibit-guard --mode guard --source realsense --exhibit-profile exhibit_profile.npz",
    )


def run_setup(
    source,
    cfg: config.Config,
    cfg_path: Path,
    bg_path: Path,
    marker_size_m: float = 0.10,
    marker_id: int | None = None,
    learn_frames: int = 30,
    max_camera_failures: int = 30,
    padding_m: float = enrollment.DEFAULT_BOX_PADDING_M,
) -> config.Config:
    """Guided Setup mode: marker -> mark exhibit -> learn background -> save.

    The window shows the current step at the top and the keys that work at the bottom.
    """
    cfg = _sync_intrinsics(cfg, source)
    profile_path = cfg_path.with_name("exhibit_profile.npz")
    bg_model = BackgroundModel(target_frames=learn_frames)
    learning_bg = False
    camera_failures = 0

    marker_done = cfg.world.source == "marker"
    box_done = False
    saved = False
    notice, notice_until, notice_colour = "", 0.0, ui.YELLOW

    # Exhibit selection (E): a frozen snapshot the operator clicks on.
    selecting = False
    pending_snapshot = False
    snap_color: np.ndarray | None = None
    snap_depth: np.ndarray | None = None
    sel_mask: np.ndarray | None = None
    sel_profile: enrollment.ExhibitProfile | None = None
    sel_box: config.Box | None = None
    profile: enrollment.ExhibitProfile | None = None
    mouse: dict = {"down": False, "start": None, "curr": None, "done": None}
    view_w, view_h = cfg.intrinsics.width, cfg.intrinsics.height

    def _say(msg: str, colour=ui.YELLOW, seconds: float = 4.0) -> None:
        nonlocal notice, notice_until, notice_colour
        notice, notice_until, notice_colour = msg, time.monotonic() + seconds, colour

    def _on_mouse(event, x, y, flags, param):
        if not selecting:
            return
        pt = ui.to_view_coords(x, y, view_w, view_h)
        if event == cv2.EVENT_LBUTTONDOWN and pt is not None:
            mouse.update(down=True, start=pt, curr=pt)
        elif event == cv2.EVENT_MOUSEMOVE and mouse["down"] and pt is not None:
            mouse["curr"] = pt
        elif event == cv2.EVENT_LBUTTONUP and mouse["down"]:
            mouse["down"] = False
            mouse["done"] = (mouse["start"], pt if pt is not None else mouse["curr"])

    def _refit() -> None:
        nonlocal sel_profile, sel_box
        sel_profile, sel_box = None, None
        if sel_mask is None or not np.any(sel_mask):
            _say("Nothing selected there. Click directly on the exhibit, or drag a rectangle around it.", ui.ORANGE)
            return
        try:
            sel_profile, sel_box = fit_exhibit_box(snap_color, snap_depth, sel_mask, cfg, padding_m)
        except ValueError as err:
            _say(f"Could not fit a box: {err}. Try dragging a rectangle around the exhibit.", ui.ORANGE)
            return
        sx, sy, sz = (round(v * 100) for v in sel_box.size)
        _say(f"Box {sx} x {sy} x {sz} cm fitted. Press Enter to accept.", ui.GREEN)

    window_open = False

    try:
        while True:
            if selecting:
                color, depth = snap_color, snap_depth
            else:
                try:
                    frame = source.read()
                except EndOfSource:
                    break
                except CameraError as err:
                    # Setup runs no detection, so a transient bad frameset (e.g. a one-off
                    # RGB/depth sync skew while the window opens) is skipped, not fatal.
                    camera_failures += 1
                    print(f"CAMERA WARNING ({camera_failures}/{max_camera_failures}): {err}", file=sys.stderr)
                    if camera_failures >= max_camera_failures:
                        raise
                    continue
                camera_failures = 0
                color, depth = frame.color, frame.depth_m
                if pending_snapshot:
                    pending_snapshot, selecting = False, True
                    snap_color, snap_depth = color.copy(), depth.copy()
                    color, depth = snap_color, snap_depth
                    sel_mask, sel_profile, sel_box = None, None, None
                    mouse.update(down=False, start=None, curr=None, done=None)
                    _say("Snapshot taken. Click the exhibit.", ui.CYAN)
                if learning_bg and not bg_model.is_ready:
                    bg_model.add_frame(clean_depth(depth))
                    if bg_model.is_ready:
                        learning_bg = False
                        saved = False
                        _say("Background learned.", ui.GREEN)

            if selecting and mouse["done"] is not None:
                (x0, y0), (x1, y1) = mouse["done"]
                mouse["done"] = None
                if abs(x1 - x0) < 8 and abs(y1 - y0) < 8:
                    sel_mask = enrollment.segment_by_point(depth, (x1, y1))
                else:
                    sel_mask = enrollment.segment_by_rect(depth, (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)))
                _refit()

            # --- draw -----------------------------------------------------------------
            vis = color.copy()
            K, T = cfg.intrinsics.matrix(), cfg.world.matrix()
            if selecting:
                if sel_mask is not None and np.any(sel_mask):
                    tint = np.zeros_like(vis)
                    tint[sel_mask] = (40, 180, 90)
                    vis = cv2.addWeighted(vis, 0.7, tint, 0.3, 0.0)
                if mouse["down"] and mouse["start"] and mouse["curr"]:
                    cv2.rectangle(vis, mouse["start"], mouse["curr"], ui.YELLOW, 2)
                if sel_box is not None:
                    geometry.draw_box_wireframe(vis, geometry.Box(sel_box.centre, sel_box.size, 0.0), T, K, color=ui.CYAN, thickness=2)
            elif marker_done:
                box = geometry.Box(centre=cfg.box.centre, size=cfg.box.size, yaw=cfg.box.yaw)
                geometry.draw_box_wireframe(vis, box, T, K, color=ui.GREEN if box_done else ui.GREY, thickness=2)

            if selecting:
                headline = "Step 2 of 4:  Click the exhibit, or drag a rectangle around it"
                hint = "Green tint = what was selected, blue box = fitted protected volume (sits on the plinth)."
                keys = [
                    [("click / drag", "select exhibit"), ("+ / -", f"padding ({padding_m * 100:.0f} cm)"), ("Enter", "accept box")],
                    [("E", "new snapshot"), ("Esc", "cancel"), ("Q", "quit")],
                ]
                left_label = "SNAPSHOT - click the exhibit"
            else:
                headline, hint = _setup_step(marker_done, box_done, bg_model.is_ready, learning_bg, saved)
                keys = [
                    [("C", "capture marker"), ("E", "mark exhibit"), ("B", "learn background"), ("S", "save"), ("Q / Esc", "quit")],
                ]
                if marker_done:
                    keys.append(
                        [
                            ("J/L", "move X"),
                            ("I/K", "move Y"),
                            ("U/O", "up/down"),
                            ("R/F", "rotate"),
                            ("1/2 3/4 5/6", "resize X Y Z"),
                        ]
                    )
                left_label = "COLOUR + PROTECTED BOX"
            if notice and time.monotonic() < notice_until:
                hint, accent = notice, notice_colour
            else:
                accent = ui.GREEN if saved else ui.CYAN

            cx, cy, cz = cfg.box.centre
            sx, sy, sz = cfg.box.size
            title = (
                f"EXHIBIT GUARD  |  SETUP  |  box {sx * 100:.0f} x {sy * 100:.0f} x {sz * 100:.0f} cm"
                f"  yaw {np.degrees(cfg.box.yaw):.0f} deg"
            )
            screen = ui.compose(
                ui.label_panel(vis, left_label),
                ui.label_panel(_colorize_depth(depth), "DEPTH (red = near, blue = far)"),
                title=title,
                headline=headline,
                detail=hint,
                accent=accent,
                checklist=[
                    ("Marker", marker_done),
                    ("Exhibit box", box_done),
                    ("Background", bg_model.is_ready),
                    ("Saved", saved),
                ],
                progress=bg_model.progress if learning_bg else None,
                keys=keys,
            )
            if not window_open:
                cv2.namedWindow(WINDOW_NAME)
                cv2.setMouseCallback(WINDOW_NAME, _on_mouse)
                window_open = True
            cv2.imshow(WINDOW_NAME, screen)
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue

            # --- keys while selecting the exhibit -------------------------------------
            if selecting:
                if key == ord("q"):
                    break
                if key == 27:
                    selecting = False
                    _say("Exhibit selection cancelled.")
                elif key == ord("e"):
                    selecting, pending_snapshot = False, True
                elif key in (ord("+"), ord("=")):
                    padding_m = min(0.30, padding_m + 0.01)
                    _refit()
                elif key in (ord("-"), ord("_")):
                    padding_m = max(0.0, padding_m - 0.01)
                    _refit()
                elif key in (13, 10):
                    if sel_box is None:
                        _say("Select the exhibit first (click on it).", ui.ORANGE)
                    else:
                        cfg = replace(cfg, box=sel_box)
                        profile = sel_profile
                        box_done, saved, selecting = True, False, False
                        _say("Exhibit box set. Fine-tune with the keys, or go on to step 3.", ui.GREEN)
                continue

            # --- keys in the live view -----------------------------------------------
            if key in (ord("q"), 27):
                break
            step = 0.02
            yaw = cfg.box.yaw
            moved = None
            if key == ord("c"):
                T_new = calibration.marker_pose(color, cfg.intrinsics.matrix(), marker_size_m, marker_id=marker_id, dist=cfg.intrinsics.dist)
                if T_new is None:
                    _say("Marker not found. Check it is flat, fully visible and well lit.", ui.ORANGE)
                else:
                    cfg = replace(cfg, world=config.World(T_world_cam=tuple(tuple(float(v) for v in r) for r in T_new), source="marker"))
                    if box_done:
                        _say("Marker captured. The world frame changed: mark the exhibit again (E).", ui.ORANGE)
                    else:
                        _say("Marker captured. The world frame is set.", ui.GREEN)
                    marker_done, box_done, profile, saved = True, False, None, False
            elif key == ord("e"):
                if not marker_done:
                    _say("Capture the marker first (C): the box is placed in the marker's frame.", ui.ORANGE)
                else:
                    pending_snapshot = True
            elif key == ord("b"):
                bg_model.reset()
                learning_bg = True
            elif key == ord("s"):
                if not marker_done:
                    _say("Capture the marker (C) before saving.", ui.ORANGE)
                    continue
                config.save(cfg, cfg_path)
                written = [cfg_path.name]
                if bg_model.is_ready:
                    bg_path.parent.mkdir(parents=True, exist_ok=True)
                    bg_model.save(bg_path)
                    written.append(bg_path.name)
                if profile is not None:
                    profile.save(profile_path)
                    written.append(profile_path.name)
                saved = box_done and bg_model.is_ready
                print(f"Saved {', '.join(written)}")
                _say(f"Saved {', '.join(written)}" + ("" if saved else "  (setup not finished yet)"), ui.GREEN)
            elif key == ord("i"):
                moved = ((cx, cy + step, cz), (sx, sy, sz), yaw)
            elif key == ord("k"):
                moved = ((cx, cy - step, cz), (sx, sy, sz), yaw)
            elif key == ord("j"):
                moved = ((cx - step, cy, cz), (sx, sy, sz), yaw)
            elif key == ord("l"):
                moved = ((cx + step, cy, cz), (sx, sy, sz), yaw)
            elif key == ord("u"):
                moved = ((cx, cy, cz + step), (sx, sy, sz), yaw)
            elif key == ord("o"):
                moved = ((cx, cy, max(0.05, cz - step)), (sx, sy, sz), yaw)
            elif key == ord("r"):
                moved = ((cx, cy, cz), (sx, sy, sz), yaw + np.radians(5.0))
            elif key == ord("f"):
                moved = ((cx, cy, cz), (sx, sy, sz), yaw - np.radians(5.0))
            elif key == ord("1"):
                moved = ((cx, cy, cz), (max(0.05, sx - step), sy, sz), yaw)
            elif key == ord("2"):
                moved = ((cx, cy, cz), (sx + step, sy, sz), yaw)
            elif key == ord("3"):
                moved = ((cx, cy, cz), (sx, max(0.05, sy - step), sz), yaw)
            elif key == ord("4"):
                moved = ((cx, cy, cz), (sx, sy + step, sz), yaw)
            elif key == ord("5"):
                moved = ((cx, cy, cz), (sx, sy, max(0.05, sz - step)), yaw)
            elif key == ord("6"):
                moved = ((cx, cy, cz), (sx, sy, sz + step), yaw)
            if moved is not None:
                if not marker_done:
                    _say("Capture the marker first (C).", ui.ORANGE)
                else:
                    cfg = replace(cfg, box=config.Box(*moved))
                    box_done, saved = True, False
    finally:
        if window_open:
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
