"""Interactive OpenCV exhibit enrollment tool (E2).

Freeze a snapshot, click or drag to select the exhibit, preview the segmented mask
and auto-fitted padded 3-D box wireframe, then save config.yaml + exhibit_profile.npz.

Usage:
  uv run --extra realsense python tools/enroll_exhibit.py --source realsense
  uv run python tools/enroll_exhibit.py --source synthetic --scenario poke_side
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard import config, enrollment, geometry, synthetic
from exhibit_guard.app import _colorize_depth, _sync_intrinsics
from exhibit_guard.sources import CameraError, EndOfSource, PlaybackSource, RealSenseSource

WINDOW_NAME = "Exhibit Guard — Enroll Exhibit"


def _build_source(args: argparse.Namespace):
    if args.source == "realsense":
        return RealSenseSource()
    if args.source == "synthetic":
        return synthetic.SyntheticSource(synthetic.SCENARIOS[args.scenario], seed=0)
    return PlaybackSource(Path(args.source), realtime=False)


def _render_view(
    color: np.ndarray,
    depth_m: np.ndarray,
    cfg: config.Config,
    *,
    frozen: bool,
    mask: np.ndarray | None,
    profile: enrollment.ExhibitProfile | None,
    drag_rect: tuple[int, int, int, int] | None,
    padding_m: float,
    status_msg: str,
) -> np.ndarray:
    vis = color.copy()
    if mask is not None and np.any(mask):
        tint = np.zeros_like(vis)
        tint[mask] = (40, 180, 90)
        vis = cv2.addWeighted(vis, 0.72, tint, 0.28, 0.0)
    if drag_rect is not None:
        x0, y0, x1, y1 = drag_rect
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 215, 255), 2)
    if profile is not None:
        box = geometry.Box(centre=profile.box_centre, size=profile.box_size, yaw=0.0)
        geometry.draw_box_wireframe(vis, box, cfg.world.matrix(), cfg.intrinsics.matrix(), color=(200, 120, 30), thickness=2)

    header = f"[{'SNAPSHOT' if frozen else 'LIVE'}] {status_msg}"
    cv2.putText(vis, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
    cv2.putText(
        vis,
        f"Padding: {padding_m * 100:.0f} cm | SPACE: capture | Click/Drag: select | +/-: pad | R: retake | S/Enter: save | Q: quit",
        (12, vis.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (235, 235, 235),
        1,
    )
    return np.hstack([vis, _colorize_depth(depth_m)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="realsense", help="'realsense', 'synthetic', or recording folder")
    parser.add_argument("--scenario", choices=sorted(synthetic.SCENARIOS), default="poke_side")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    parser.add_argument("--profile-out", type=Path, default=None, help="defaults to exhibit_profile.npz next to config")
    parser.add_argument("--padding-m", type=float, default=enrollment.DEFAULT_BOX_PADDING_M)
    parser.add_argument("--depth-band-m", type=float, default=enrollment.DEFAULT_DEPTH_BAND_M)
    args = parser.parse_args(argv)

    cfg = config.load(args.config)
    profile_path = args.profile_out if args.profile_out is not None else args.config.with_name("exhibit_profile.npz")
    try:
        source = _build_source(args)
    except CameraError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    cfg = _sync_intrinsics(cfg, source)
    if args.source == "synthetic":
        T = tuple(tuple(float(v) for v in r) for r in synthetic.SYNTHETIC_T_WORLD_CAM)
        cfg = replace(cfg, world=config.World(T_world_cam=T, source="marker"))

    padding_m = float(max(0.0, args.padding_m))
    frozen = False
    snap_color: np.ndarray | None = None
    snap_depth: np.ndarray | None = None
    mask: np.ndarray | None = None
    profile: enrollment.ExhibitProfile | None = None
    status_msg = "Press SPACE to freeze snapshot"

    mouse = {"down": False, "start": (0, 0), "curr": (0, 0), "event": None}

    def _on_mouse(event, x, y, flags, param):
        # Clamp clicks to the left (RGB) half of the split display.
        if snap_color is None:
            return
        w = snap_color.shape[1]
        xc = max(0, min(w - 1, x))
        yc = max(0, min(snap_color.shape[0] - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["down"] = True
            mouse["start"] = (xc, yc)
            mouse["curr"] = (xc, yc)
        elif event == cv2.EVENT_MOUSEMOVE and mouse["down"]:
            mouse["curr"] = (xc, yc)
        elif event == cv2.EVENT_LBUTTONUP and mouse["down"]:
            mouse["down"] = False
            mouse["curr"] = (xc, yc)
            mouse["event"] = (mouse["start"], mouse["curr"])

    def _recompute_profile():
        nonlocal profile, status_msg
        if mask is None or snap_color is None or snap_depth is None or not np.any(mask):
            profile = None
            status_msg = "No object selected; click or drag on the exhibit"
            return
        try:
            profile = enrollment.build_exhibit_profile(
                snap_color,
                snap_depth,
                mask,
                cfg.intrinsics.matrix(),
                cfg.world.matrix(),
                padding_m=padding_m,
            )
            sx, sy, sz = (round(v * 100) for v in profile.box_size)
            status_msg = f"Box {sx}x{sy}x{sz} cm ready — press S/Enter to save"
        except ValueError as err:
            profile = None
            status_msg = str(err)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    try:
        while True:
            if not frozen:
                try:
                    frame = source.read()
                except EndOfSource:
                    if isinstance(source, synthetic.SyntheticSource):
                        source = synthetic.SyntheticSource(synthetic.SCENARIOS[args.scenario], seed=0)
                        continue
                    break
                except CameraError as err:
                    status_msg = f"Camera error: {err}"
                    print(f"ERROR: {status_msg}", file=sys.stderr)
                    continue
                cur_color, cur_depth = frame.color, frame.depth_m
            else:
                assert snap_color is not None and snap_depth is not None
                cur_color, cur_depth = snap_color, snap_depth

            if frozen and mouse["event"] is not None:
                (x0, y0), (x1, y1) = mouse["event"]
                mouse["event"] = None
                if abs(x1 - x0) < 8 and abs(y1 - y0) < 8:
                    mask = enrollment.segment_by_point(cur_depth, (x1, y1), depth_band_m=args.depth_band_m)
                else:
                    mask = enrollment.segment_by_rect(
                        cur_depth,
                        (x0, y0, x1 - x0, y1 - y0),
                        depth_band_m=args.depth_band_m,
                    )
                _recompute_profile()

            drag_rect = None
            if frozen and mouse["down"]:
                drag_rect = (*mouse["start"], *mouse["curr"])

            panel = _render_view(
                cur_color,
                cur_depth,
                cfg,
                frozen=frozen,
                mask=mask,
                profile=profile,
                drag_rect=drag_rect,
                padding_m=padding_m,
                status_msg=status_msg,
            )
            cv2.imshow(WINDOW_NAME, panel)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and not frozen:
                frozen = True
                snap_color = cur_color.copy()
                snap_depth = cur_depth.copy()
                mask = None
                profile = None
                status_msg = "Click the exhibit or drag a rectangle around it"
            elif key == ord("r"):
                frozen = False
                snap_color = None
                snap_depth = None
                mask = None
                profile = None
                status_msg = "Press SPACE to freeze snapshot"
            elif key in (ord("+"), ord("=")) and frozen:
                padding_m = min(0.50, padding_m + 0.01)
                _recompute_profile()
            elif key in (ord("-"), ord("_")) and frozen:
                padding_m = max(0.0, padding_m - 0.01)
                _recompute_profile()
            elif key in (ord("s"), 13) and profile is not None:
                updated = replace(cfg, box=config.Box(centre=profile.box_centre, size=profile.box_size, yaw=0.0))
                config.save(updated, args.config)
                profile.save(profile_path)
                cfg = updated
                status_msg = f"Saved {args.config.name} and {profile_path.name}"
                print(status_msg)
    finally:
        cv2.destroyAllWindows()
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
