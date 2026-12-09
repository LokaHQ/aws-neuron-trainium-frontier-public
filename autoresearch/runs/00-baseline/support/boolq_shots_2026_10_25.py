"""How boolq answers depend on the few-shot answers left visible in the prompt, from per-example CORE dumps
(run 99's support/core_dump99.py: per-choice mean losses, unchanged scorer). Read-only, CPU-only, no torch: the standard
library plus tiktoken from a run's restored runtime-deps directory and the pinned tokenizer.pkl (SHA checked). Every
prompt is rebuilt as core_eval renders it (data shuffled with Random(1337), demos sampled with Random(1234 + idx), the
"\nAnswer: " delimiter, BOS prepended, the last 1024 tokens kept), and a demo counts as visible when its answer token
survives the crop. The margin is loss(" no") - loss(" yes") (positive leans yes); a least-squares fit splits it into a
constant, the visible yes and no demos, the last visible demo's label, the other " yes"/" no" tokens in the visible
context and the gold label (what the passage tells the model). The paired fit of one dump against the first gives the
coefficient changes with standard errors. Diagnostic only: CORE data is read for analysis, never for training, and no
constant is chosen from it.
Usage: boolq_shots_2026_10_25.py --deps RUNTIME_DEPS [--probe PROBE_DIR] OUT.json DUMP_DIR [DUMP_DIR ...]
"""
import argparse
import collections
import glob
import hashlib
import json
import math
import pickle
import random
import statistics
import sys

BUNDLE = "/home/ubuntu/.cache/neuron_competition_r2/eval_bundle/eval_data/reading_comprehension/boolq.jsonl"
TOKENIZER = "/home/ubuntu/.cache/neuron_competition_r2/tokenizer/tokenizer.pkl"
TOKENIZER_SHA256 = "ae73c5f7a960edc56022dfd46a653df2b9b38d84456e5e9f48eb5e02a60c21c2"   # prepare.TOKENIZER_PKL_SHA256
DELIMITER, MAX_TOKENS, NUM_FEWSHOT = "\nAnswer: ", 1024, 10
FEATURES = ("const", "visible_yes_demos", "visible_no_demos", "last_demo_yes", "other_yes_tokens", "other_no_tokens",
            "gold_yes")


def prompts(enc):
    """Per boolq idx: the evaluator's demos, prompt length, crop and the labels of the demos whose answers stay visible."""
    bos, no, yes = enc.encode_single_token("<|bos|>"), enc.encode_single_token(" no"), enc.encode_single_token(" yes")
    data = [json.loads(line) for line in open(BUNDLE) if line.strip()]
    random.Random(1337).shuffle(data)
    out = {}
    for idx, item in enumerate(data):
        demos = random.Random(1234 + idx).sample([i for i in range(len(data)) if i != idx], NUM_FEWSHOT)
        text, answer_pos = "", []
        for j in demos:
            text += data[j]["query"] + DELIMITER + data[j]["choices"][data[j]["gold"]]
            answer_pos.append(len(enc.encode_ordinary(text)))   # BOS shifts the answer token to this index
            text += "\n\n"
        tokens = [bos] + enc.encode_ordinary(text + item["query"] + DELIMITER + item["choices"][0])
        crop = max(0, len(tokens) - MAX_TOKENS)
        visible = [data[j]["gold"] for j, pos in zip(demos, answer_pos) if pos >= crop]
        context = tokens[crop:-1]
        out[idx] = {"gold": item["gold"], "demos": demos, "length": len(tokens), "crop": crop, "visible": visible,
                    "other_yes": context.count(yes) - sum(visible), "other_no": context.count(no) - (len(visible) - sum(visible))}
    return out


def features(p):
    v = p["visible"]
    return [1.0, sum(v), len(v) - sum(v), float(bool(v) and v[-1] == 1), p["other_yes"], p["other_no"], float(p["gold"])]


def least_squares(X, y):
    """Coefficients and standard errors (normal equations, Gauss-Jordan inverse)."""
    k = len(X[0])
    A = [[sum(r[a] * r[b] for r in X) for b in range(k)] + [float(a == b) for b in range(k)] for a in range(k)]
    for a in range(k):
        piv = A[a][a]
        A[a] = [x / piv for x in A[a]]
        for b in range(k):
            if b != a:
                f = A[b][a]
                A[b] = [x - f * z for x, z in zip(A[b], A[a])]
    inv = [row[k:] for row in A]
    xty = [sum(r[a] * t for r, t in zip(X, y)) for a in range(k)]
    beta = [sum(inv[a][b] * xty[b] for b in range(k)) for a in range(k)]
    resid = [t - sum(b * x for b, x in zip(beta, r)) for r, t in zip(X, y)]
    s2 = sum(e * e for e in resid) / (len(y) - k)
    return beta, [math.sqrt(s2 * inv[a][a]) for a in range(k)]


def auc(pos, neg):
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        rank_sum += sum(1 for t in range(i, j + 1) if ranked[t][1]) * ((i + j) / 2 + 1)
        i = j + 1
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load_dump(path):
    out = {}
    for name in glob.glob(f"{path}/rank*.jsonl"):
        for line in open(name):
            r = json.loads(line)
            if r["task"].endswith("/boolq.jsonl"):
                out[r["idx"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deps", required=True)
    ap.add_argument("--probe")
    ap.add_argument("out")
    ap.add_argument("dumps", nargs="+")
    args = ap.parse_args()
    sys.path.insert(0, args.deps)
    import tiktoken  # noqa: F401  (the pickle needs tiktoken.core.Encoding)
    with open(TOKENIZER, "rb") as fh:
        raw = fh.read()
    assert hashlib.sha256(raw).hexdigest() == TOKENIZER_SHA256
    info = prompts(pickle.loads(raw))
    res = {"bundle": BUNDLE, "items": len(info), "features": FEATURES,
           "mean_visible_demos": statistics.mean(len(p["visible"]) for p in info.values()),
           "mean_visible_yes_share": statistics.mean(sum(p["visible"]) / max(len(p["visible"]), 1) for p in info.values())}
    if args.probe:   # identity check against the probe's own rendering of the official prompts
        same = diff = 0
        for name in glob.glob(f"{args.probe}/rank*.jsonl"):
            for line in open(name):
                r = json.loads(line)
                if r["task"] == "boolq" and r["variant"] == "original10":
                    p = info[r["idx"]]
                    ok = (r["demo_indices"], r["raw_lengths"][0], r["crop_tokens"][0]) == (p["demos"], p["length"], p["crop"])
                    same, diff = same + ok, diff + (not ok)
        res["probe_original10_identical"], res["probe_original10_different"] = same, diff
    margins = {}
    for path in args.dumps:
        d = load_dump(path)
        assert sorted(d) == sorted(info), path
        m = {i: r["mean_loss"][0] - r["mean_loss"][1] for i, r in d.items()}
        margins[path] = m
        X = [features(info[i]) for i in sorted(d)]
        beta, se = least_squares(X, [m[i] for i in sorted(d)])
        by_no = collections.defaultdict(list)
        for i, r in d.items():
            by_no[len(info[i]["visible"]) - sum(info[i]["visible"])].append((m[i], r["pred"] == 1))
        res[path] = {
            "accuracy": statistics.mean(r["correct"] for r in d.values()),
            "pred_yes": statistics.mean(r["pred"] == 1 for r in d.values()),
            "mean_margin": statistics.mean(m.values()),
            "mean_loss_no": statistics.mean(r["mean_loss"][0] for r in d.values()),
            "mean_loss_yes": statistics.mean(r["mean_loss"][1] for r in d.values()),
            "auc": auc([m[i] for i in d if info[i]["gold"] == 1], [m[i] for i in d if info[i]["gold"] == 0]),
            "fit": {f: [b, s] for f, b, s in zip(FEATURES, beta, se)},
            "by_visible_no_demos": {k: {"n": len(v), "mean_margin": statistics.mean(x for x, _ in v),
                                        "pred_yes": statistics.mean(p for _, p in v)} for k, v in sorted(by_no.items())}}
    base = args.dumps[0]
    for path in args.dumps[1:]:
        X = [features(info[i]) for i in sorted(info)]
        beta, se = least_squares(X, [margins[path][i] - margins[base][i] for i in sorted(info)])
        res[f"{path} minus {base}"] = {f: [b, s] for f, b, s in zip(FEATURES, beta, se)}
    print(json.dumps({k: v for k, v in res.items() if k != "features"}, indent=1))
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
