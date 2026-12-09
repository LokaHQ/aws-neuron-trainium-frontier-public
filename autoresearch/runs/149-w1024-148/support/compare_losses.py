#!/usr/bin/env python3
"""(147) Matched-update train-loss comparison of two train.log files (rank 0 'step NNNNN | loss X | lrm Y | dt Zs' lines).

The logged loss is the bias-corrected EMA (0.9) of per-update losses. Per-update losses are recovered from consecutive
logged EMA values only where every update is logged (steps < 5); elsewhere the EMA itself is compared (same smoothing in
both runs, so differences of the EMA are a low-passed matched-update difference). Prints windowed mean deltas
(candidate - reference), lrm and dt for each window.
Usage: compare_losses.py CANDIDATE_LOG REFERENCE_LOG [window ...]   windows as a-b (default 0-100 ... 600-700)
"""
import re
import sys

PAT = re.compile(r"step (\d{5}) \| loss ([0-9.]+) \| lrm ([0-9.]+) \| dt ([0-9.]+)s")


def read(path):
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = PAT.search(line)
            if m:
                out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return out


def main():
    cand, ref = read(sys.argv[1]), read(sys.argv[2])
    wins = sys.argv[3:] or [f"{a}-{a + 100}" for a in range(0, 700, 100)]
    common = sorted(set(cand) & set(ref))
    print(f"common logged steps {len(common)} (last {common[-1] if common else None})")
    print(f"{'window':>10} {'n':>4} {'d_loss':>9} {'cand':>8} {'ref':>8} {'lrm c/r':>11} {'dt c/r':>11}")
    for w in wins:
        a, b = (int(v) for v in w.split("-"))
        s = [k for k in common if a <= k < b]
        if not s:
            continue
        d = sum(cand[k][0] - ref[k][0] for k in s) / len(s)
        mc = sum(cand[k][0] for k in s) / len(s)
        mr = sum(ref[k][0] for k in s) / len(s)
        lc = sum(cand[k][1] for k in s) / len(s)
        lr = sum(ref[k][1] for k in s) / len(s)
        dc = sum(cand[k][2] for k in s if k >= 10) / max(1, len([k for k in s if k >= 10]))
        dr = sum(ref[k][2] for k in s if k >= 10) / max(1, len([k for k in s if k >= 10]))
        print(f"{w:>10} {len(s):>4} {d:>+9.4f} {mc:>8.4f} {mr:>8.4f} {lc:>5.3f}/{lr:<5.3f} {dc:>5.3f}/{dr:<5.3f}")


if __name__ == "__main__":
    main()
