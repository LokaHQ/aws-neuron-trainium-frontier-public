"""First words of the answers that run 99's weighted Q&A layouts supervise (loss weight 8): 98's qa examples and 99's
passage-preserving blocks, on the raw documents of training shards 00000-00004 (the shards of 99's data-yield count; both
layouts read every raw document, before the selection). Read-only, CPU-only, no torch: pyarrow plus the layout code itself,
taken from 99's train.py by its syntax tree (the `_QA_PAIR` pattern, the constants and the two example builders) and run on
its own, so the answers are exactly the ones the loader builds. It asks whether yes/no answers and their balance could
explain 99's boolq shift toward "no" (boolq's gold answers are 62% "yes", lowercase, after "\nAnswer: ").
Usage: qa_answer_words_2026_10_25.py TRAIN_PY OUT.json
"""
import ast
import collections
import json
import re
import sys
import time

import pyarrow.parquet as pq

DATA = "/mnt/frontier-data/neuron_competition_r2/data"
SHARDS = range(5)
NAMES = {"_QA_PAIR", "RELAY_ANSWER_WEIGHT", "CTX_PASSAGE_CHARS", "CTX_MAX_PAIRS", "CTX_MAX_CHARS", "CTX_GAP_CHARS",
         "QA_LABELS"}
FUNCS = {"qa_examples", "ctx_blocks"}
YES_NO = re.compile(r"(yes|no)\b", re.I)
BARE = re.compile(r"\s*(yes|no)[\s.!,]*", re.I)


def layout_code(train_py):
    """Namespace holding 99's Q&A pattern, constants and example builders, executed without the rest of the file."""
    keep = []
    for node in ast.parse(open(train_py).read()).body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCS:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
            if names & NAMES:
                keep.append(node)
    ns = {"re": re, "_relay_hash": lambda data, salt: (0,)}   # the hash only picks the label pair, never the answer
    exec(compile(ast.Module(body=keep, type_ignores=[]), train_py, "exec"), ns)
    missing = (NAMES | FUNCS) - set(ns)
    assert not missing, missing
    return ns


def main():
    ns = layout_code(sys.argv[1])
    stats = {k: {"answers": 0, "first": collections.Counter(), "yes_no_forms": collections.Counter(),
                 "bare": collections.Counter()} for k in ("qa", "ctxqa")}
    docs, t0 = 0, time.time()
    for shard in SHARDS:
        pf = pq.ParquetFile(f"{DATA}/shard_{shard:05d}.parquet")
        for rg in range(pf.num_row_groups):
            for doc in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                docs += 1
                answers = {"qa": [a for _, a in ns["qa_examples"](doc)],
                           "ctxqa": [p for block in ns["ctx_blocks"](doc) for p, w in block if w > 0]}
                for k, items in answers.items():
                    s = stats[k]
                    for a in items:
                        s["answers"] += 1
                        words = a.split(maxsplit=1)
                        s["first"][re.sub(r"[^\w']+$", "", words[0]).lower() if words else ""] += 1
                        m = YES_NO.match(a.lstrip())
                        if m:
                            s["yes_no_forms"][m.group(1)] += 1
                        if BARE.fullmatch(a):
                            s["bare"][a.strip().strip(".!,").lower()] += 1
        print(f"shard {shard}: {docs:,} documents so far, {time.time() - t0:.0f} s", flush=True)
    res = {"train_py": sys.argv[1], "shards": list(SHARDS), "documents": docs}
    for k, s in stats.items():
        yes, no = s["first"]["yes"], s["first"]["no"]
        res[k] = {"answers": s["answers"], "first_word_yes": yes, "first_word_no": no,
                  "yes_no_share": (yes + no) / max(s["answers"], 1), "no_share_of_yes_no": no / max(yes + no, 1),
                  "yes_no_forms": dict(s["yes_no_forms"]), "bare_answers": dict(s["bare"]),
                  "top_first_words": s["first"].most_common(25)}
    print(json.dumps(res, indent=1))
    with open(sys.argv[2], "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
