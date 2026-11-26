"""Compute camera intrinsics from chessboard photos and write them to the config file."""

import argparse
import dataclasses
import sys
from pathlib import Path

import cv2

from exhibit_guard import calibration, config

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder of chessboard images")
    parser.add_argument("--cols", type=int, required=True, help="inner corners per row")
    parser.add_argument("--rows", type=int, required=True, help="inner corners per column")
    parser.add_argument("--square-m", type=float, required=True, help="square size in metres, measured with calipers")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    args = parser.parse_args(argv)
    if args.square_m <= 0:
        parser.error("--square-m must be positive")

    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    images = [img for img in (cv2.imread(str(p)) for p in files) if img is not None]
    result = calibration.calibrate_chessboard(images, args.cols, args.rows, args.square_m)

    K = result.K
    cfg = config.load(args.config)
    intrinsics = config.Intrinsics(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        width=result.width,
        height=result.height,
        source="chessboard",
    )
    config.save(dataclasses.replace(cfg, intrinsics=intrinsics), args.config)
    print(f"Used {result.used} of {len(files)} views, RMS reprojection error {result.rms:.3f} px")
    print(f"fx={intrinsics.fx:.2f} fy={intrinsics.fy:.2f} cx={intrinsics.cx:.2f} cy={intrinsics.cy:.2f}")
    print(f"Wrote intrinsics (source: chessboard) to {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
