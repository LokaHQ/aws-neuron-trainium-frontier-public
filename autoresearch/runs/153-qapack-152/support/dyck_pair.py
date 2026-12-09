"""(153) Paired per-example comparison of CORE traces (Dyck error anatomy, Winograd/Winogrande flips) between two scored
checkpoints. CPU only, stdlib; analysis of our own model outputs (nothing enters training data).
Usage: dyck_pair.py TRACE_DIR_A TRACE_DIR_B [NAME_A NAME_B]"""
import collections
import glob
import json
import sys


def load(d):
    out = collections.defaultdict(dict)
    for p in glob.glob(d + "/rank*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            out[r["task"]][r["idx"]] = r
    return out


A, B = load(sys.argv[1]), load(sys.argv[2])
na, nb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
OPEN, CLOSE = "([{<", ")]}>"
for task in sorted(set(A) & set(B)):
    ids = sorted(set(A[task]) & set(B[task]))
    ca = sum(A[task][i]["correct"] for i in ids) / len(ids)
    cb = sum(B[task][i]["correct"] for i in ids) / len(ids)
    ab = sum(A[task][i]["correct"] and not B[task][i]["correct"] for i in ids)
    ba = sum(B[task][i]["correct"] and not A[task][i]["correct"] for i in ids)
    print(f"{task}: n={len(ids)} acc {na} {ca:.3f} {nb} {cb:.3f}; only {na} right {ab}, only {nb} right {ba}")
    if task != "bigbench_dyck_languages":
        if "losses" in A[task][ids[0]]:
            # margin of the gold choice (loss of the wrong one minus the gold one), mean over items
            def margin(r):
                g = r["gold"]
                return sum(l - r["losses"][g] for j, l in enumerate(r["losses"]) if j != g) / (len(r["losses"]) - 1)
            ma = sum(margin(A[task][i]) for i in ids) / len(ids)
            mb = sum(margin(B[task][i]) for i in ids) / len(ids)
            print(f"  mean gold margin (nats): {na} {ma:+.4f} {nb} {mb:+.4f}")
        continue
    for name, T in ((na, A), (nb, B)):
        kinds, by_len, first = collections.Counter(), collections.defaultdict(lambda: [0, 0]), collections.Counter()
        for i in ids:
            r = T[task][i]
            n = r["gold_tokens"]
            by_len[min(n, 8)][0] += 1
            by_len[min(n, 8)][1] += r["correct"]
            if r["correct"]:
                continue
            g, p = r["gold"].split(), r["pred"].split()
            fw = r.get("first_wrong")
            first[min(fw, 6) if fw is not None else -1] += 1
            if len(p) < len(g) and p == g[:len(p)]:
                kinds["stops early (prefix of gold)"] += 1
            elif any(t in OPEN for t in p):
                kinds["emits an opening bracket"] += 1
            elif len(p) == len(g) and sorted(p) == sorted(g):
                kinds["same brackets, wrong order"] += 1
            elif len(p) == len(g):
                kinds["wrong closing type"] += 1
            elif len(p) > len(g) and p[:len(g)] == g:
                kinds["gold then extra tokens"] += 1
            else:
                kinds["other (length and content differ)"] += 1
        print(f"  {name} errors {sum(kinds.values())}: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
        print(f"  {name} first wrong position: " + ", ".join(f"{k}:{v}" for k, v in sorted(first.items())))
        print(f"  {name} accuracy by gold length (tokens, 8 = 8+): " + ", ".join(
            f"{k}:{c / t:.2f}({t})" for k, (t, c) in sorted(by_len.items())))
    flips = [i for i in ids if B[task][i]["correct"] and not A[task][i]["correct"]]
    for i in flips[:8]:
        a, b = A[task][i], B[task][i]
        print(f"  idx {i}: gold {a['gold']!r} | {na} {a['pred']!r} | {nb} {b['pred']!r} | ctx {a['context_tokens']}")
