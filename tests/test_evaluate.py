from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate import EvalMetrics, format_markdown_table, score_alarms  # noqa: E402
from sweep import _svg_plot  # noqa: E402


def test_score_alarms_deterministic_matching():
    gt = [{"start_s": 5.0, "end_s": 7.0}]
    m_pass = score_alarms([5.2], gt, "poke_side", "depth3d")
    assert m_pass.caught == 1 and m_pass.false_alarms == 0 and m_pass.passed
    assert abs(m_pass.mean_latency_s - 0.2) < 1e-6

    m_fa = score_alarms([1.0, 5.2], gt, "poke_side", "depth3d")
    assert m_fa.caught == 1 and m_fa.false_alarms == 1 and not m_fa.passed


def test_format_markdown_table_comparison():
    r3 = [EvalMetrics("walk_behind", "depth3d", 0, 0, 0, None, True)]
    r2 = [EvalMetrics("walk_behind", "baseline2d", 0, 0, 1, None, False)]
    md = format_markdown_table(r3, r2)
    assert "walk_behind" in md
    assert "PASS" in md and "FAIL" in md


def test_sweep_svg_plot_renders_valid_svg():
    svg = _svg_plot("Test", "k", [1.0, 2.0, 3.0], [0.5, 1.0, 1.0], [2, 0, 0])
    assert svg.startswith("<svg") and svg.endswith("</svg>")
