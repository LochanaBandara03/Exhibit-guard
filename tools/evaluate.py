"""Replay recordings through Guard (and/or 2-D baseline) and score against ground_truth.yaml.

Usage:
  uv run python tools/evaluate.py --all
  uv run python tools/evaluate.py --all --compare
  uv run python tools/evaluate.py --recording recordings/synthetic/poke_side --truth scenarios/poke_side/ground_truth.yaml
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from exhibit_guard import config
from exhibit_guard.baseline2d import Baseline2DGuard
from exhibit_guard.detection import Guard
from exhibit_guard.sources import EndOfSource, PlaybackSource

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EvalMetrics:
    scenario: str
    system: str
    caught: int
    total_intrusions: int
    false_alarms: int
    mean_latency_s: float | None
    passed: bool


def config_for_source(base_cfg: config.Config, src: PlaybackSource) -> config.Config:
    world = base_cfg.world
    if src.T_world_cam is not None:
        T_tuple = tuple(tuple(float(v) for v in row) for row in src.T_world_cam)
        world = config.World(T_world_cam=T_tuple, source="marker")
    return config.Config(
        intrinsics=src.intrinsics,
        world=world,
        box=base_cfg.box,
        detection=base_cfg.detection,
    )


def score_alarms(
    alarm_times: list[float],
    gt_intrusions: list[dict],
    scenario_name: str,
    system_name: str,
    tolerance_s: float = 0.5,
) -> EvalMetrics:
    matched_gt: set[int] = set()
    latencies: list[float] = []
    false_alarms = 0

    for t_alarm in alarm_times:
        hit_idx = None
        for idx, gt in enumerate(gt_intrusions):
            if idx in matched_gt:
                continue
            if gt["start_s"] - tolerance_s <= t_alarm <= gt["end_s"] + tolerance_s:
                hit_idx = idx
                break
        if hit_idx is not None:
            matched_gt.add(hit_idx)
            latencies.append(max(0.0, t_alarm - gt_intrusions[hit_idx]["start_s"]))
        else:
            false_alarms += 1

    caught = len(matched_gt)
    total = len(gt_intrusions)
    mean_lat = sum(latencies) / len(latencies) if latencies else None
    passed = (caught == total) and (false_alarms == 0)
    return EvalMetrics(
        scenario=scenario_name,
        system=system_name,
        caught=caught,
        total_intrusions=total,
        false_alarms=false_alarms,
        mean_latency_s=mean_lat,
        passed=passed,
    )


def evaluate_recording(
    rec_dir: Path,
    truth_path: Path,
    base_cfg: config.Config,
    system: str = "depth3d",
    learn_frames: int = 10,
    stride: int = 1,
) -> EvalMetrics:
    gt = yaml.safe_load(truth_path.read_text(encoding="utf-8"))
    gt_intrusions = gt.get("intrusions", [])
    scenario_name = gt.get("scenario", rec_dir.name)

    src = PlaybackSource(rec_dir)
    cfg = config_for_source(base_cfg, src)
    runner = Guard(cfg, learn_frames=learn_frames) if system == "depth3d" else Baseline2DGuard(cfg, learn_frames=learn_frames)

    alarm_times: list[float] = []
    idx = 0
    try:
        while True:
            try:
                frame = src.read()
            except EndOfSource:
                break
            if idx % stride == 0:
                res = runner.process(frame)
                if res.triggered:
                    alarm_times.append(frame.timestamp)
            idx += 1
    finally:
        src.close()

    return score_alarms(alarm_times, gt_intrusions, scenario_name, system)


def format_markdown_table(rows_3d: list[EvalMetrics], rows_2d: list[EvalMetrics] | None = None) -> str:
    if rows_2d is None:
        lines = [
            "| Scenario | Caught | False Alarms | Mean Latency | Result |",
            "|---|---|---|---|---|",
        ]
        for r in rows_3d:
            lat = f"{r.mean_latency_s:.2f} s" if r.mean_latency_s is not None else "—"
            lines.append(
                f"| {r.scenario} | {r.caught}/{r.total_intrusions} | {r.false_alarms} | {lat} | {'PASS' if r.passed else 'FAIL'} |"
            )
        return "\n".join(lines)

    lines = [
        "| Scenario | 3-D Depth Caught | 3-D False Alarms | 3-D Result | 2-D MOG2 Caught | 2-D False Alarms | 2-D Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for r3, r2 in zip(rows_3d, rows_2d, strict=True):
        lines.append(
            f"| {r3.scenario} | {r3.caught}/{r3.total_intrusions} | {r3.false_alarms} | {'PASS' if r3.passed else 'FAIL'} "
            f"| {r2.caught}/{r2.total_intrusions} | {r2.false_alarms} | {'PASS' if r2.passed else 'FAIL'} |"
        )
    return "\n".join(lines)


def _discover_scenarios() -> list[tuple[Path, Path]]:
    pairs = []
    for truth_path in sorted((ROOT / "scenarios").glob("*/ground_truth.yaml")):
        name = truth_path.parent.name
        rec_dir = ROOT / "recordings" / "synthetic" / name
        if (rec_dir / "meta.yaml").exists():
            pairs.append((rec_dir, truth_path))
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="evaluate all synthetic scenarios")
    parser.add_argument("--recording", type=Path, default=None)
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    parser.add_argument("--compare", action="store_true", help="also run naive 2-D MOG2 baseline and print comparison table")
    parser.add_argument("--stride", type=int, default=3, help="process every Nth frame for faster evaluation")
    parser.add_argument("--learn-frames", type=int, default=10)
    args = parser.parse_args(argv)

    base_cfg = config.load(args.config)
    if args.all:
        pairs = _discover_scenarios()
    elif args.recording and args.truth:
        pairs = [(args.recording, args.truth)]
    else:
        parser.error("specify --all or both --recording and --truth")
        return 2

    rows_3d = [
        evaluate_recording(rec, truth, base_cfg, system="depth3d", learn_frames=args.learn_frames, stride=args.stride)
        for rec, truth in pairs
    ]
    rows_2d = (
        [
            evaluate_recording(rec, truth, base_cfg, system="baseline2d", learn_frames=args.learn_frames, stride=args.stride)
            for rec, truth in pairs
        ]
        if args.compare
        else None
    )
    print(format_markdown_table(rows_3d, rows_2d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
