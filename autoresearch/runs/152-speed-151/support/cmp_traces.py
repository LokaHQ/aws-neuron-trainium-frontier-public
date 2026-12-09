"""Per-task accuracy / centered CORE from two core_traces.py dirs (A vs B), paired item-level differences. CPU only."""
import collections
import glob
import json
import math
import sys
BASE = {}
import csv
for row in csv.DictReader(open("/mnt/frontier-data/neuron_competition_r2/eval_bundle/eval_meta_data.csv")):
    BASE[row["Eval Task"]] = float(row["Random baseline"]) / 100.0
def load(d):
    r = {}
    for f in glob.glob(d + "/rank*.jsonl"):
        for ln in open(f):
            x = json.loads(ln); r[(x["task"], x["idx"])] = bool(x["correct"])
    return r
A, B = load(sys.argv[1]), load(sys.argv[2])
tasks = sorted({t for t, _ in A})
ca = cb = 0.0
print(f"{'task':34s} {'n':>6s} {'accA':>7s} {'accB':>7s} {'cenA':>7s} {'cenB':>7s} {'dCen':>7s} {'z':>6s}")
for t in tasks:
    keys = [k for k in A if k[0] == t and k in B]
    n = len(keys); a = sum(A[k] for k in keys) / n; b = sum(B[k] for k in keys) / n
    base = BASE.get(t, 0.0)
    cen = lambda acc: (acc - base) / (1 - base)
    d = [B[k] - A[k] for k in keys]; m = sum(d) / n
    sd = math.sqrt(max(sum((x - m) ** 2 for x in d) / max(n - 1, 1), 1e-12) / n)
    ca += cen(a); cb += cen(b)
    print(f"{t:34s} {n:6d} {a:7.4f} {b:7.4f} {cen(a):7.4f} {cen(b):7.4f} {cen(b)-cen(a):+7.4f} {m/sd if sd>0 else 0:+6.1f}")
print(f"CORE A {ca/len(tasks):.6f}  B {cb/len(tasks):.6f}  diff {(cb-ca)/len(tasks):+.6f}  ({len(tasks)} tasks)")
