"""Matched-update comparison of short probes and reference runs from their train.log step lines (every 10th update).

Usage (server, repository root): python3 compare_probes.py LABEL=PATH/train.log [...] [--windows 0-100,100-200,...]
Prints, per window, the mean logged loss of each run and its difference from the first run, plus the median update
time (dt) over updates 50+ of each run. Same seed and data order, so runs differ only by their sources.
"""
from __future__ import annotations

import argparse
import re
import statistics

STEP = re.compile(r"^step (\d+) \| loss ([0-9.naninf]+) \| lrm [0-9.]+ \| dt ([0-9.]+)s")


def parse(path: str) -> dict[int, tuple[float, float]]:
    out = {}
    with open(path, errors="replace") as handle:
        for line in handle:
            m = STEP.match(line)
            if m:
                out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--windows", default="100-200,200-300,300-400")
    args = ap.parse_args()
    runs = [(spec.split("=", 1)[0], parse(spec.split("=", 1)[1])) for spec in args.runs]
    windows = [tuple(int(v) for v in w.split("-")) for w in args.windows.split(",")]
    print("window      " + "".join(f"{label:>16}" for label, _ in runs))
    for lo, hi in windows:
        means = []
        for _, data in runs:
            vals = [data[s][0] for s in data if lo <= s < hi]
            means.append(statistics.fmean(vals) if vals else float("nan"))
        cells = "".join(f"{m:>9.4f} ({m - means[0]:+.3f})" if i else f"{m:>16.4f}" for i, m in enumerate(means))
        print(f"{lo:>5}-{hi:<5} {cells}")
    dts = []
    for label, data in runs:
        vals = [data[s][1] for s in data if s >= 50]
        dts.append(f"{label}: {statistics.median(vals):.3f}s" if vals else f"{label}: -")
    print("median dt (updates 50+): " + " | ".join(dts))


if __name__ == "__main__":
    main()
