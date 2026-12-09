"""Read support/core_traces.py output and show where a checkpoint goes wrong (analysis only; CORE text is read to look at
the mistakes, never written into training data). Joins every traced example to its CORE item (same 1337 shuffle), then per
task: accuracy, the error pattern (multiple choice: chosen vs gold position, option-length bias, loss margin; language
modelling: first wrong token, prediction vs gold), sample mistakes, and, with a second trace directory, the examples one
checkpoint gets right and the other wrong.
Usage: analyse_traces.py TRACE_DIR [OTHER_TRACE_DIR] [--samples N]
"""
import argparse
import glob
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

BUNDLE = Path.home() / ".cache/neuron_competition_r2/eval_bundle"


def load(trace_dir):
    rows = {}
    for f in glob.glob(f"{trace_dir}/rank*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            rows[(r["task"], r["idx"])] = r
    return rows


def data_for(tasks):
    out = {}
    for t in tasks:
        with (BUNDLE / "eval_data" / t["dataset_uri"]).open(encoding="utf-8") as h:
            data = [json.loads(line) for line in h if line.strip()]
        random.Random(1337).shuffle(data)
        out[t["label"]] = (t, data)
    return out


def item_text(task, item):
    kind = task["icl_task_type"]
    if kind == "multiple_choice":
        return item["query"][-300:], item["choices"]
    if kind == "schema":
        return item["continuation"][:200], item["context_options"]
    return item["context"][-300:], [item["continuation"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("other", nargs="?")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()
    tasks = yaml.safe_load(open(BUNDLE / "core.yaml"))["icl_tasks"]
    data = data_for(tasks)
    a = load(args.trace_dir)
    b = load(args.other) if args.other else None
    by_task = defaultdict(list)
    for (task, idx), r in a.items():
        by_task[task].append(r)
    for task in sorted(by_task, key=lambda t: sum(r["correct"] for r in by_task[t]) / len(by_task[t])):
        rows = by_task[task]
        meta, items = data[task]
        acc = sum(r["correct"] for r in rows) / len(rows)
        line = f"\n=== {task} ({meta['icl_task_type']}, {meta['num_fewshot'][0]}-shot): accuracy {acc:.3f} over {len(rows)}"
        if b:
            other = [b.get((task, r["idx"])) for r in rows]
            fixed = sum(1 for r, o in zip(rows, other) if o and r["correct"] and not o["correct"])
            broke = sum(1 for r, o in zip(rows, other) if o and o["correct"] and not r["correct"])
            line += f" | vs other: fixed {fixed}, broke {broke}, net {fixed - broke:+d}"
        print(line)
        wrong = [r for r in rows if not r["correct"]]
        if meta["icl_task_type"] in ("multiple_choice", "schema"):
            chosen = Counter(r["choice"] for r in wrong)
            gold = Counter(r["gold"] for r in rows)
            longest = sum(1 for r in wrong if len(item_text(meta, items[r["idx"]])[1][r["choice"]]) ==
                          max(map(len, item_text(meta, items[r["idx"]])[1])))
            margins = sorted(r["losses"][r["gold"]] - min(r["losses"]) for r in wrong)
            print(f"  gold positions {dict(sorted(gold.items()))} | wrong picks {dict(sorted(chosen.items()))} | "
                  f"wrong picks that are the longest option {longest}/{len(wrong)} | median loss margin "
                  f"{margins[len(margins) // 2] if margins else 0:.3f}")
        else:
            first = Counter(min(r["first_wrong"], 3) for r in wrong if r["first_wrong"] is not None)
            print(f"  first wrong token position (3 = 3 or later) {dict(sorted(first.items()))} | median gold length "
                  f"{sorted(r['gold_tokens'] for r in rows)[len(rows) // 2]} tokens")
        for r in random.Random(0).sample(wrong, min(args.samples, len(wrong))):
            text, options = item_text(meta, items[r["idx"]])
            if meta["icl_task_type"] in ("multiple_choice", "schema"):
                print(f"  - ...{text[-160:]!r}\n    picked {options[r['choice']][:80]!r} | gold {options[r['gold']][:80]!r}")
            else:
                print(f"  - ...{text[-160:]!r}\n    predicted {r['pred'][:80]!r} | gold {r['gold'][:80]!r}")


if __name__ == "__main__":
    main()
