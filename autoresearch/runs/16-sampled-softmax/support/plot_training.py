"""Render this run's training figure as SVG from the analyzer JSON (no matplotlib on the server).

Usage (repository root):
    python3 autoresearch/runs/16-sampled-softmax/support/plot_training.py --attempt probe-1800-01
Reads artifacts/<attempt>-analysis.json written by 00-baseline/support/analyze_control.py and,
when present, the parent's analysis for an overlaid matched control.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PARENT = RUN.parent / "06-norm-restore"
W, H, LEFT, RIGHT, TOP, GAP, PANEL = 900, 640, 80, 20, 40, 60, 230


def _scale(lo, hi, a, b):
    span = (hi - lo) or 1.0
    return lambda v: a + (v - lo) * (b - a) / span


def _polyline(points, color, width=1.5, dash=None):
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{extra} points="{path}"/>'


def _panel(top, series, ylabel, x_hi, switch):
    ys = [y for _, pts, _, _ in series for _, y in pts]
    lo, hi = min(ys), max(ys)
    pad = 0.05 * ((hi - lo) or 1.0)
    lo, hi = lo - pad, hi + pad
    sx = _scale(0, x_hi, LEFT, W - RIGHT)
    sy = _scale(lo, hi, top + PANEL, top)
    out = [f'<rect x="{LEFT}" y="{top}" width="{W - LEFT - RIGHT}" height="{PANEL}" fill="none" stroke="#999"/>']
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        y = sy(v)
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eee"/>')
        out.append(f'<text x="{LEFT - 6}" y="{y + 4:.1f}" font-size="11" text-anchor="end">{v:.3g}</text>')
    if switch is not None:
        x = sx(switch)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + PANEL}" stroke="#c0392b" stroke-dasharray="4,3"/>')
        out.append(f'<text x="{x + 4:.1f}" y="{top + 14}" font-size="11" fill="#c0392b">full softmax from update {switch}</text>')
    for _, pts, color, dash in series:
        out.append(_polyline([(sx(x), sy(y)) for x, y in pts], color, dash=dash))
    out.append(f'<text x="18" y="{top + PANEL / 2:.1f}" font-size="12" transform="rotate(-90 18 {top + PANEL / 2:.1f})" text-anchor="middle">{ylabel}</text>')
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--parent-attempt", default="probe-1800-01")
    parser.add_argument("--switch-update", type=int, help="first full-softmax completed update, from train.log")
    args = parser.parse_args()
    run = json.loads((RUN / "artifacts" / f"{args.attempt}-analysis.json").read_text())
    parent_path = PARENT / "artifacts" / f"{args.parent_attempt}-analysis.json"
    parent = json.loads(parent_path.read_text()) if parent_path.exists() else None

    def pts(analysis, key, scale=1.0, start=0):
        return [(s["completed_updates"], s[key] * scale) for s in analysis["sampled_steps"] if s["step"] >= start]

    x_hi = max(s["completed_updates"] for a in (run, parent) if a for s in a["sampled_steps"])
    loss = [("18", pts(run, "logged_ema_loss"), "#1877F2", None)]
    step = [("18", pts(run, "step_seconds", 1000, 5), "#1877F2", None)]
    if parent:
        loss.append(("06", pts(parent, "logged_ema_loss"), "#555", "5,3"))
        step.append(("06", pts(parent, "step_seconds", 1000, 5), "#555", "5,3"))
    top2 = TOP + PANEL + GAP
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{W / 2}" y="22" font-size="14" text-anchor="middle">16-sampled-softmax vs 06-norm-restore · 1800-second standalone · seed 42</text>']
    svg += _panel(TOP, loss, "Logged EMA loss (nats/token)", x_hi, args.switch_update)
    svg += _panel(top2, step, "Logged step dt (ms)", x_hi, args.switch_update)
    sx = _scale(0, x_hi, LEFT, W - RIGHT)
    for i in range(6):
        v = round(x_hi * i / 5)
        svg.append(f'<text x="{sx(v):.1f}" y="{top2 + PANEL + 16}" font-size="11" text-anchor="middle">{v}</text>')
    svg.append(f'<text x="{W / 2}" y="{top2 + PANEL + 34}" font-size="12" text-anchor="middle">Completed optimizer updates</text>')
    svg.append(f'<text x="{LEFT}" y="{H - 8}" font-size="10" fill="#555">Source: original train.log via analyze_control.py. Solid blue 18, dashed grey parent 06. '
               'Loss before the switch is the sampled CE (not comparable with 06); dt sampled every 10 steps, steps 1-5 omitted.</text>')
    svg.append("</svg>")
    target = RUN / "artifacts" / f"{args.attempt}-training.svg"
    target.write_text("\n".join(svg) + "\n")
    print(target)


if __name__ == "__main__":
    main()
