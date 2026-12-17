"""Record from a DepthSource to the recording format in sources.py.

Preview window keys: SPACE starts the recording, SPACE again stops it, Q quits.
A recording also stops after --seconds of video (measured in frame timestamps).

Examples:
  uv run python tools/record.py --source synthetic --scenario reach_front --out recordings/test1
  uv run --extra realsense python tools/record.py --source realsense --out recordings/lab1 --seconds 60
"""

import argparse
import sys
from pathlib import Path

import cv2

from exhibit_guard import synthetic
from exhibit_guard.sources import EndOfSource, RealSenseSource, RecordingWriter

START_STOP_KEY = ord(" ")
QUIT_KEY = ord("q")
REALSENSE_FPS = 30


def run_session(source, out_dir, fps, max_seconds, poll_key, show, origin, T_world_cam=None):
    """Return the number of frames written. poll_key() returns a key code or -1; show(frame, recording)."""
    writer = None
    start_ts = None
    written = 0
    try:
        while True:
            try:
                frame = source.read()
            except EndOfSource:
                break
            key = poll_key()
            if writer is None:
                if key == QUIT_KEY:
                    break
                if key == START_STOP_KEY:
                    writer = RecordingWriter(out_dir, source.intrinsics, fps, origin, T_world_cam)
                    start_ts = frame.timestamp
            else:
                if key in (START_STOP_KEY, QUIT_KEY) or frame.timestamp - start_ts >= max_seconds:
                    break
                writer.write(frame)
                written += 1
            show(frame, writer is not None)
    finally:
        if writer is not None:
            writer.close()
    return written


def _poll_window_key():
    key = cv2.waitKey(1)
    return -1 if key < 0 else key & 0xFF


def _show_window(frame, recording):
    image = frame.color.copy()
    label = "REC - SPACE to stop" if recording else "SPACE to start, Q to quit"
    cv2.putText(image, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if recording else (0, 255, 0), 2)
    cv2.imshow("Exhibit Guard record", image)


def _make_source(args):
    if args.source == "realsense":
        return RealSenseSource(fps=REALSENSE_FPS), REALSENSE_FPS, "realsense", None
    scenario = synthetic.SCENARIOS[args.scenario]
    source = synthetic.SyntheticSource(scenario, seed=args.seed)
    return source, scenario.fps, "synthetic", source.T_world_cam


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["realsense", "synthetic"], default="synthetic")
    parser.add_argument("--scenario", choices=sorted(synthetic.SCENARIOS), default="reach_front")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="new folder for the recording")
    parser.add_argument("--seconds", type=float, default=60.0, help="duration limit for one recording")
    args = parser.parse_args(argv)
    source, fps, origin, T_world_cam = _make_source(args)
    try:
        written = run_session(source, args.out, fps, args.seconds, _poll_window_key, _show_window, origin, T_world_cam)
    finally:
        source.close()
        cv2.destroyAllWindows()
    print(f"wrote {written} frames to {args.out}" if written else "nothing recorded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
