"""Generate a printable ArUco marker image for the world-frame origin (T1.11, T-HW5).

Usage:
  uv run python tools/make_marker.py --id 0 --out marker_0.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from exhibit_guard.calibration import DEFAULT_DICTIONARY


def make_marker_image(marker_id=0, size_px=600, border_px=100, dictionary=DEFAULT_DICTIONARY):
    aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary)
    marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)
    canvas = np.full((size_px + 2 * border_px, size_px + 2 * border_px), 255, dtype=np.uint8)
    canvas[border_px : border_px + size_px, border_px : border_px + size_px] = marker
    cv2.putText(
        canvas,
        f"DICT_4X4_50 id={marker_id} (measure black square with calipers)",
        (20, canvas.shape[0] - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        0,
        2,
    )
    return canvas


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", type=int, default=0, help="ArUco marker ID in DICT_4X4_50 (0..49)")
    parser.add_argument("--size-px", type=int, default=600, help="marker square size in pixels")
    parser.add_argument("--out", type=Path, default=Path("marker_0.png"), help="output PNG path")
    args = parser.parse_args(argv)
    img = make_marker_image(marker_id=args.id, size_px=args.size_px)
    cv2.imwrite(str(args.out), img)
    print(f"wrote ArUco marker id={args.id} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
