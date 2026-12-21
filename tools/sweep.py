"""Parameter sensitivity sweep on synthetic scenarios (T3.4).

Writes crisp SVG plots (catch rate & false alarms vs parameter value) with zero extra dependencies.

Usage:
  uv run python tools/sweep.py --out-dir report
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from exhibit_guard import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import ROOT, evaluate_recording  # noqa: E402

DEFAULT_SCENARIOS = ("walk_behind", "wave_beside", "poke_side", "two_people")


def _svg_plot(title: str, x_label: str, xs: list[float], catch_rates: list[float], false_alarms: list[int]) -> str:
    w, h = 640, 360
    pad_l, pad_r, pad_t, pad_b = 65, 65, 50, 55
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def sx(i: int) -> float:
        return pad_l + (i / max(1, len(xs) - 1)) * pw

    def sy_rate(v: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, v))) * ph

    max_fa = max(1, max(false_alarms))

    def sy_fa(v: int) -> float:
        return pad_t + (1.0 - v / max_fa) * ph

    pts_catch = " ".join(f"{sx(i):.1f},{sy_rate(v):.1f}" for i, v in enumerate(catch_rates))
    pts_fa = " ".join(f"{sx(i):.1f},{sy_fa(v):.1f}" for i, v in enumerate(false_alarms))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w / 2}" y="26" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{title}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + (1.0 - frac) * ph
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#16a34a">{int(frac * 100)}%</text>')
        lines.append(f'<text x="{pad_l + pw + 8}" y="{y + 4:.1f}" text-anchor="start" font-size="10" fill="#dc2626">{frac * max_fa:.1f}</text>')

    for i, xv in enumerate(xs):
        x = sx(i)
        lines.append(f'<text x="{x:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="10" fill="#334155">{xv:g}</text>')

    lines.append(f'<text x="{w / 2}" y="{h - 12}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">{x_label}</text>')
    lines.append(f'<polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="{pts_catch}"/>')
    lines.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="5,3" points="{pts_fa}"/>')

    for i, (cr, fa) in enumerate(zip(catch_rates, false_alarms, strict=True)):
        lines.append(f'<circle cx="{sx(i):.1f}" cy="{sy_rate(cr):.1f}" r="4" fill="#16a34a"/>')
        lines.append(f'<circle cx="{sx(i):.1f}" cy="{sy_fa(fa):.1f}" r="4" fill="#dc2626"/>')

    # Legend
    lines.append(f'<rect x="{pad_l + 10}" y="{pad_t + 8}" width="12" height="4" fill="#16a34a"/>')
    lines.append(f'<text x="{pad_l + 28}" y="{pad_t + 14}" font-size="10" fill="#0f172a">Catch rate</text>')
    lines.append(f'<rect x="{pad_l + 100}" y="{pad_t + 8}" width="12" height="4" fill="#dc2626"/>')
    lines.append(f'<text x="{pad_l + 118}" y="{pad_t + 14}" font-size="10" fill="#0f172a">False alarms</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def run_sweep(
    base_cfg: config.Config,
    param_name: str,
    values: list[float],
    scenarios: tuple[str, ...] = DEFAULT_SCENARIOS,
    stride: int = 6,
) -> tuple[list[float], list[int]]:
    catch_rates: list[float] = []
    false_alarms: list[int] = []
    for val in values:
        det = replace(base_cfg.detection, **{param_name: float(val)})
        cfg = replace(base_cfg, detection=det)
        total_caught, total_gt, total_fa = 0, 0, 0
        for name in scenarios:
            rec_dir = ROOT / "recordings" / "synthetic" / name
            truth_path = ROOT / "scenarios" / name / "ground_truth.yaml"
            if not (rec_dir / "meta.yaml").exists():
                continue
            m = evaluate_recording(rec_dir, truth_path, cfg, system="depth3d", learn_frames=5, stride=stride)
            total_caught += m.caught
            total_gt += m.total_intrusions
            total_fa += m.false_alarms
        catch_rates.append(total_caught / total_gt if total_gt else 1.0)
        false_alarms.append(total_fa)
    return catch_rates, false_alarms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "report")
    parser.add_argument("--stride", type=int, default=6)
    args = parser.parse_args(argv)

    base_cfg = config.load(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sweeps = [
        ("background_k", "Background threshold k (sigma)", [1.5, 2.0, 3.0, 4.0, 5.0], "sweep_k.svg"),
        ("dwell_ms", "Dwell time (ms)", [0.0, 100.0, 200.0, 400.0, 800.0], "sweep_dwell.svg"),
        ("min_blob_area_cm2", "Minimum blob area (cm^2)", [2.0, 5.0, 10.0, 25.0, 50.0], "sweep_area.svg"),
    ]
    for param, label, vals, filename in sweeps:
        rates, fas = run_sweep(base_cfg, param, vals, stride=args.stride)
        svg = _svg_plot(f"Sensitivity: {label}", label, vals, rates, fas)
        out_path = args.out_dir / filename
        out_path.write_text(svg, encoding="utf-8")
        print(f"wrote {out_path}: catch={[round(r, 2) for r in rates]}, fa={fas}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
