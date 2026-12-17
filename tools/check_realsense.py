"""Verify Intel RealSense D4xx connection, factory intrinsics and static depth noise (T-HW1, T-HW3).

Usage:
  uv run --extra realsense python tools/check_realsense.py
  uv run --extra realsense python tools/check_realsense.py --measure-noise 60
"""

import argparse
import sys

import numpy as np

from exhibit_guard.sources import CameraError, RealSenseSource


def _device_summary():
    try:
        import pyrealsense2 as rs
    except ImportError:
        return []
    out = []
    for dev in rs.context().query_devices():
        info = {}
        for key, label in (
            (rs.camera_info.name, "name"),
            (rs.camera_info.serial_number, "serial"),
            (rs.camera_info.firmware_version, "firmware"),
            (rs.camera_info.usb_type_descriptor, "usb"),
        ):
            if dev.supports(key):
                info[label] = dev.get_info(key)
        out.append(info)
    return out


def measure_depth_noise(source, num_frames):
    """Capture num_frames of a static scene and return (median_std_m, p95_std_m, hole_fraction)."""
    stack = []
    for _ in range(num_frames):
        frame = source.read()
        depth = frame.depth_m.copy()
        depth[depth <= 0] = np.nan
        stack.append(depth)
    arr = np.stack(stack, axis=0)
    hole_fraction = float(np.isnan(arr).mean())
    valid_counts = np.sum(~np.isnan(arr), axis=0)
    mask = valid_counts >= max(3, num_frames // 2)
    if not np.any(mask):
        return float("nan"), float("nan"), hole_fraction
    with np.errstate(invalid="ignore"):
        std = np.nanstd(arr[:, mask], axis=0)
    return float(np.nanmedian(std)), float(np.nanpercentile(std, 95)), hole_fraction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measure-noise", type=int, default=0, metavar="N", help="capture N static frames to measure depth std")
    args = parser.parse_args(argv)

    devices = _device_summary()
    if devices:
        for idx, info in enumerate(devices):
            print(f"Device {idx}: {info}")

    try:
        src = RealSenseSource()
    except CameraError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    try:
        i = src.intrinsics
        print(
            f"Intrinsics ({i.source}): {i.width}x{i.height}, "
            f"fx={i.fx:.2f}, fy={i.fy:.2f}, cx={i.cx:.2f}, cy={i.cy:.2f}"
        )
        frame = src.read()
        valid = frame.depth_m[frame.depth_m > 0]
        valid_pct = 100.0 * valid.size / frame.depth_m.size
        median_d = float(np.median(valid)) if valid.size else 0.0
        print(f"Sample frame: {valid_pct:.1f}% valid depth, median distance {median_d:.3f} m")

        if args.measure_noise > 0:
            print(f"Measuring depth noise over {args.measure_noise} frames (keep scene static)...")
            med_std, p95_std, holes = measure_depth_noise(src, args.measure_noise)
            print(f"Depth noise: median std = {med_std * 1000:.2f} mm, p95 std = {p95_std * 1000:.2f} mm, holes = {holes * 100:.2f}%")
            if np.isfinite(med_std):
                print(f"Suggested config detection.depth_floor_m >= {max(0.003, round(3.0 * med_std, 4))}")
    finally:
        src.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
