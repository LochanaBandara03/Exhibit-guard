from pathlib import Path
import sys

from exhibit_guard import config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evaluate import evaluate_recording  # noqa: E402


def test_walk_behind_false_alarms_in_2d_baseline_but_not_depth():
    rec = ROOT / "recordings" / "synthetic" / "walk_behind"
    truth = ROOT / "scenarios" / "walk_behind" / "ground_truth.yaml"
    if not (rec / "meta.yaml").exists():
        return
    base_cfg = config.load(config.DEFAULT_PATH)
    m_3d = evaluate_recording(rec, truth, base_cfg, system="depth3d", learn_frames=5, stride=6)
    m_2d = evaluate_recording(rec, truth, base_cfg, system="baseline2d", learn_frames=5, stride=6)
    assert m_3d.false_alarms == 0 and m_3d.passed
    assert m_2d.false_alarms >= 1 and not m_2d.passed
