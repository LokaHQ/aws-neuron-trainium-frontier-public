"""(153) Paired per-item comparison of two trace dirs (rank*.jsonl from support/core_traces.py) on multiple-choice tasks:
accuracy and soft p_gold = softmax(-mean loss)[gold], paired differences with their item SE. CPU, stdlib only.
Usage: trace_cmp.py BASE_DIR OTHER_DIR"""
import glob
import json
import math
import sys


def load(d):
    out = {}
    for f in glob.glob(f"{d}/rank*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if "losses" in r:
                out[(r["task"], r["idx"])] = r
    return out


def pgold(r):
    m = min(r["losses"])
    e = [math.exp(-(x - m)) for x in r["losses"]]
    return e[r["gold"]] / sum(e)


a, b = load(sys.argv[1]), load(sys.argv[2])
tasks = sorted({t for t, _ in a} & {t for t, _ in b})
print(f"{'task':28s} {'n':>5s} {'acc A':>7s} {'dAcc':>7s} {'+-se':>6s} {'pg A':>7s} {'dPg':>8s} {'+-se':>7s} {'z':>6s}")
for t in tasks:
    keys = [k for k in a if k[0] == t and k in b]
    da = [b[k]["correct"] - a[k]["correct"] for k in keys]
    dp = [pgold(b[k]) - pgold(a[k]) for k in keys]
    n = len(keys)
    def mse(x):
        mu = sum(x) / n
        return mu, math.sqrt(sum((v - mu) ** 2 for v in x) / (n - 1) / n)
    ma, sa = mse(da)
    mp, sp = mse(dp)
    acc = sum(a[k]["correct"] for k in keys) / n
    pg = sum(pgold(a[k]) for k in keys) / n
    print(f"{t:28s} {n:5d} {acc:7.4f} {ma:+7.4f} {sa:6.4f} {pg:7.4f} {mp:+8.4f} {sp:7.4f} {mp / sp if sp else 0:+6.2f}")
