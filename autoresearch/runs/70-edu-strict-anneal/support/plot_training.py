"""Render this run's training figure as SVG from the original train.log files (no matplotlib on the server).

Usage (repository root):
    python3 autoresearch/runs/70-edu-strict-anneal/support/plot_training.py --attempt probe-1800-01
Plots logged EMA loss and step dt against charged training time (budget minus the trainer's
remaining_time), overlaying the parent 42: same model plus eight hashed n-gram tables in host memory,
so step time also shows the memory pipeline cost.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PARENT = RUN.parent / "42-width1536-fast"
W, H, LEFT, RIGHT, TOP, GAP, PANEL = 900, 640, 80, 20, 40, 60, 230
LINE = re.compile(r"step (\d+) \| loss ([\d.]+) \| lrm [\d.]+ \| dt ([\d.]+)s .*remaining_time (\d+)s")


def read_log(path: Path, budget: int) -> list[tuple[int, float, float, float]]:
    """(step, charged seconds, EMA loss, dt ms) for every logged step after the startup five."""
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        m = LINE.search(line)
        if m and int(m.group(1)) >= 5:
            rows.append((int(m.group(1)), budget - int(m.group(4)), float(m.group(2)), 1000 * float(m.group(3))))
    return rows


def _scale(lo, hi, a, b):
    span = (hi - lo) or 1.0
    return lambda v: a + (v - lo) * (b - a) / span


def _polyline(points, color, width=1.5, dash=None):
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{extra} points="{path}"/>'


def _panel(top, series, ylabel, x_hi, y_range=None):
    ys = [y for pts, _, _ in series for _, y in pts]
    lo, hi = y_range or (min(ys), max(ys))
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
    for pts, color, dash in series:
        clipped = [(x, min(max(y, lo), hi)) for x, y in pts]
        out.append(_polyline([(sx(x), sy(y)) for x, y in clipped], color, dash=dash))
    out.append(f'<text x="18" y="{top + PANEL / 2:.1f}" font-size="12" transform="rotate(-90 18 {top + PANEL / 2:.1f})" text-anchor="middle">{ylabel}</text>')
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--parent-attempt", default="probe-1800-02")
    parser.add_argument("--budget", type=int, default=1800)
    parser.add_argument("--stage", default="probe")
    args = parser.parse_args()
    run = read_log(RUN / "out" / args.stage / args.attempt / "train.log", args.budget)
    # The parent's attempt at the same stage; plotted alone when the parent has none.
    parent_log = PARENT / "out" / args.stage / args.parent_attempt / "train.log"
    parent = read_log(parent_log, args.budget) if parent_log.exists() else []
    late = [r[2] for r in run + parent if r[1] >= 0.2 * args.budget]
    loss_range = (min(late), max(late))
    loss = [([(r[1], r[2]) for r in run], "#1877F2", None), ([(r[1], r[2]) for r in parent], "#555", "5,3")]
    step = [([(r[1], r[3]) for r in run], "#1877F2", None), ([(r[1], r[3]) for r in parent], "#555", "5,3")]
    top2 = TOP + PANEL + GAP
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{W / 2}" y="22" font-size="14" text-anchor="middle">70-edu-strict-anneal (8 host-memory n-gram tables) vs 42-width1536-fast, 19 x 1536 · {args.budget}-second standalone · seed 42</text>']
    svg += _panel(TOP, loss, "Logged EMA loss (nats/token)", args.budget, loss_range)
    svg += _panel(top2, step, "Logged step dt (ms)", args.budget)
    sx = _scale(0, args.budget, LEFT, W - RIGHT)
    for i in range(7):
        v = round(args.budget * i / 6)
        svg.append(f'<text x="{sx(v):.1f}" y="{top2 + PANEL + 16}" font-size="11" text-anchor="middle">{v}</text>')
    svg.append(f'<text x="{W / 2}" y="{top2 + PANEL + 34}" font-size="12" text-anchor="middle">Charged training seconds (budget minus logged remaining_time)</text>')
    svg.append(f'<text x="{LEFT}" y="{H - 8}" font-size="10" fill="#555">Source: original train.log files. Solid blue 44 (last logged step {run[-1][0] if run else 0}), '
               f'dashed grey parent 42 (last logged step {parent[-1][0] if parent else 0}). Loss axis clipped to the last 80% of the budget; steps 0-4 omitted.</text>')
    svg.append("</svg>")
    target = RUN / "artifacts" / f"{args.attempt}-training.svg"
    target.write_text("\n".join(svg) + "\n")
    print(target)


if __name__ == "__main__":
    main()
