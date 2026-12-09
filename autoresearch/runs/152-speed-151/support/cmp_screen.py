"""Compare a 64-rank screen with a reference: median update interval (updates A..B of step-times.txt) and logged losses.
Usage: python3 cmp_screen.py REF_DIR NEW_DIR [A B]"""
import re
import statistics
import sys
ref, new = sys.argv[1], sys.argv[2]
a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (100, 249)
def times(d):
    t = {}
    for ln in open(d + "/step-times.txt"):
        s, e = ln.split(); t[int(s)] = float(e)
    return t
def losses(d):
    out = {}
    for ln in open(d + "/train.log"):
        m = re.match(r"step (\d+) \| loss ([0-9.]+)", ln)
        if m: out[int(m.group(1))] = m.group(2)
    return out
def hbm(d):
    best = None
    for ln in open(d + "/train.log"):
        if "hbm1 mem" in ln:
            m = re.search(r"peak[^0-9]*([0-9.]+)\D+([0-9.]+)", ln)
            best = ln.strip()[:200]
    return best
for d in (ref, new):
    t = times(d)
    dts = [t[i] - t[i - 1] for i in range(a, b + 1) if i in t and i - 1 in t]
    print(f"{d.split('/')[-1]:34s} n={len(dts)} median {statistics.median(dts):.4f} s  mean {statistics.mean(dts):.4f} s")
lr, ln = losses(ref), losses(new)
common = sorted(set(lr) & set(ln))
eq = sum(lr[s] == ln[s] for s in common)
print(f"logged losses equal: {eq}/{len(common)}")
diffs = [float(ln[s]) - float(lr[s]) for s in common if s >= 100]
if diffs: print(f"mean logged loss diff (steps >= 100): {statistics.mean(diffs):+.5f} over {len(diffs)}; first diff at step {next((s for s in common if lr[s] != ln[s]), None)}")
print("HBM ref:", hbm(ref)); print("HBM new:", hbm(new))
