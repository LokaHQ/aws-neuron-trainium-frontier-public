"""(153) CPU-only CORE headroom from per-example traces (core_traces.py output; stdlib). For every task: accuracy, centered
score and its CORE weight (1/22), then the error classes a training-recipe change could plausibly remove, each with the CORE
gain if every item of that class were fixed (an upper bound, not a forecast):
- multiple choice (option losses): position prior (accuracy after subtracting each option position's mean loss offset,
  fitted on half the items and applied to the other half, then swapped), near misses (gold within 0.05 nats of the pick);
- language-modelling tasks (greedy continuation): case-only, whitespace/punctuation-only, stops early (prediction is a
  proper prefix of the gold), wrong first token vs later tokens.
This is analysis of our own model outputs; nothing from CORE enters training data.
Usage: core_headroom.py TRACE_DIR CORE_JSON [TRACE_DIR_B NAME_A NAME_B]"""
import collections
import glob
import json
import string
import sys


def load(d):
    out = collections.defaultdict(dict)
    for p in glob.glob(d + "/rank*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            out[r["task"]][r["idx"]] = r
    return out


T = load(sys.argv[1])
core = json.load(open(sys.argv[2]))
res, cen = core["results"], core["centered_results"]
base = {t: (res[t] - cen[t]) / (1 - cen[t]) if cen[t] != 1 else 0.0 for t in res}   # random baseline per task
N = len(cen)


def gain(task, d_acc):
    return d_acc / (1 - base[task]) / N   # CORE change from an accuracy change


rows = []
for task in sorted(T):
    items = list(T[task].values())
    n = len(items)
    acc = sum(r["correct"] for r in items) / n
    line = {"task": task, "n": n, "acc": acc, "centered": cen.get(task), "base": base.get(task)}
    if "losses" in items[0]:
        k = len(items[0]["losses"])
        same_k = [r for r in items if len(r["losses"]) == k]
        # position prior removed, two-fold cross-fitted
        half = [same_k[0::2], same_k[1::2]]
        fixed = 0
        for a, b in ((0, 1), (1, 0)):
            off = [sum(r["losses"][j] for r in half[a]) / max(1, len(half[a])) for j in range(k)]
            mean = sum(off) / k
            for r in half[b]:
                adj = [l - (off[j] - mean) for j, l in enumerate(r["losses"])]
                fixed += min(range(k), key=lambda j: adj[j]) == r["gold"]
        acc_debias = (fixed + sum(r["correct"] for r in items if len(r["losses"]) != k)) / n
        picks = collections.Counter(r["choice"] for r in items)
        golds = collections.Counter(r["gold"] for r in items)
        near = sum((not r["correct"]) and (r["losses"][r["gold"]] - min(r["losses"]) < 0.05) for r in items) / n
        line.update(kind="mc", k=k, debias=acc_debias - acc, near=near,
                    pick_share=[round(picks[j] / n, 3) for j in range(k)], gold_share=[round(golds[j] / n, 3) for j in range(k)])
    else:
        cls = collections.Counter()
        for r in items:
            if r["correct"]:
                continue
            g, p = r["gold"], r["pred"]
            if p.lower() == g.lower():
                cls["case only"] += 1
            elif "".join(ch for ch in p if ch not in string.punctuation).split() == \
                    "".join(ch for ch in g if ch not in string.punctuation).split():
                cls["space/punct only"] += 1
            elif g.startswith(p) and len(p.strip()) < len(g.strip()):
                cls["stops early"] += 1
            elif r.get("first_wrong") == 0:
                cls["wrong first token"] += 1
            else:
                cls["wrong later token"] += 1
        line.update(kind="lm", classes={c: v / n for c, v in cls.items()})
    rows.append(line)

tot = 0.0
print(f"{'task':34s} {'n':>6s} {'acc':>6s} {'cent':>6s} {'base':>5s}  fixable classes (share of items -> CORE if all fixed)")
for r in rows:
    head = f"{r['task']:34s} {r['n']:6d} {r['acc']:6.3f} {r['centered']:6.3f} {r['base']:5.2f}  "
    if r["kind"] == "mc":
        g1, g2 = gain(r["task"], r["debias"]), gain(r["task"], r["near"])
        print(head + f"position prior removed {r['debias']:+.3f} -> {g1:+.4f}; near misses (<0.05 nats) {r['near']:.3f} -> "
              f"{g2:+.4f}; picks {r['pick_share']} golds {r['gold_share']}")
    else:
        parts = [f"{c} {v:.3f} -> {gain(r['task'], v):+.4f}" for c, v in sorted(r["classes"].items(), key=lambda kv: -kv[1])]
        print(head + "; ".join(parts))
print(f"\nCORE weight per task 1/{N}; an accuracy gain d on a task with random baseline b moves CORE by d / (1 - b) / {N}.")
