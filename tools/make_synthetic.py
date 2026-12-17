"""Regenerate every synthetic scenario: ground truth (tracked) and recordings (git-ignored).

Usage: uv run python tools/make_synthetic.py [scenario ...]
"""

import shutil
import sys
import zlib
from pathlib import Path

import yaml

from exhibit_guard import synthetic
from exhibit_guard.sources import EndOfSource, RecordingWriter

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / "scenarios"
RECORDING_DIR = ROOT / "recordings" / "synthetic"


def make(name):
    scenario = synthetic.SCENARIOS[name]
    truth_dir = SCENARIO_DIR / name
    truth_dir.mkdir(parents=True, exist_ok=True)
    (truth_dir / "ground_truth.yaml").write_text(
        yaml.safe_dump(synthetic.ground_truth(scenario), sort_keys=False), encoding="utf-8"
    )
    folder = RECORDING_DIR / name
    shutil.rmtree(folder, ignore_errors=True)
    source = synthetic.SyntheticSource(scenario, seed=zlib.crc32(name.encode()))
    writer = RecordingWriter(
        folder, source.intrinsics, source.fps, origin="synthetic", T_world_cam=source.T_world_cam
    )
    frames = 0
    while True:
        try:
            frame = source.read()
        except EndOfSource:
            break
        writer.write(frame)
        frames += 1
    writer.close()
    return frames


def main(argv):
    names = argv or sorted(synthetic.SCENARIOS)
    unknown = [n for n in names if n not in synthetic.SCENARIOS]
    if unknown:
        raise SystemExit(f"unknown scenario(s): {', '.join(unknown)}")
    for name in names:
        print(f"{name}: {make(name)} frames -> {RECORDING_DIR / name}")


if __name__ == "__main__":
    main(sys.argv[1:])
