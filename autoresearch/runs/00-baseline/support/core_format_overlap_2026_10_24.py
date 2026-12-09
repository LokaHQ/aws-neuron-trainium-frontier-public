"""Which labels of run 98's re-laid training text occur in the CORE prompts? Read-only, CPU-only, standard library only.

For each of the 22 tasks in the pinned bundle's core.yaml it counts the records that contain each label at the start of a
line (and anywhere), over every text field of a record (query or context, continuation, choices, context options). The
labels are run 98's own (train.py b76bc6d3..., staged 2026-10-24 15:33Z) and the native question/answer labels its Q&A
layout keeps verbatim; dyck_languages' "Input:"/"Output:" are included for reference. For records with "Sequence:" it also
counts those whose text after the label is brackets only, up to the next line. Each task's few-shot count and continuation
delimiter (core.yaml; the evaluator's default is a space) are recorded too, since the delimiter adds "Answer:" to some
rendered prompts. Only counts and those settings are written, no CORE text.
Usage: core_format_overlap_2026_10_24.py OUT.json
"""
import json
import re
import sys

BUNDLE = "/mnt/frontier-data/neuron_competition_r2/eval_bundle"
LABELS_98 = ("Sequence:", "Closing:", "Prompt:", "Response:", "Next:", "Phrase:", "Twice:", "Three times:", "Four times:")
NATIVE_QA = ("Q:", "A:", "Question:", "Answer:")
REFERENCE = ("Input:", "Output:")
BRACKETS_ONLY = re.compile(r"Sequence:[ \t]*([()\[\]{}<> \t]+)\n")


def record_text(rec: dict) -> str:
    parts = [rec[k] for k in ("query", "context", "continuation") if isinstance(rec.get(k), str)]
    for k in ("choices", "context_options"):
        parts += [x for x in rec.get(k) or [] if isinstance(x, str)]
    return "\n".join(parts)


def main():
    out_path = sys.argv[1]
    with open(f"{BUNDLE}/core.yaml") as fh:
        blocks = [b for b in fh.read().split("\n-") if "label:" in b]
    tasks = []
    for b in blocks:
        delim = re.search(r'continuation_delimiter: "(.*)"', b)
        tasks.append((re.search(r"label: (\S+)", b).group(1), re.search(r"dataset_uri: (\S+)", b).group(1),
                      int(re.search(r"num_fewshot: \[(\d+)\]", b).group(1)),
                      json.loads(f'"{delim.group(1)}"') if delim else " "))
    assert len(tasks) == 22, f"expected 22 CORE tasks, found {len(tasks)}"
    res = {"bundle": BUNDLE, "labels_98": list(LABELS_98), "native_qa": list(NATIVE_QA), "reference": list(REFERENCE),
           "tasks": {}}
    for label, uri, shots, delim in tasks:
        with open(f"{BUNDLE}/eval_data/{uri}") as fh:
            texts = [record_text(json.loads(line)) for line in fh if line.strip()]
        row = {"records": len(texts), "num_fewshot": shots, "continuation_delimiter": delim, "line_start": {},
               "anywhere": {}}
        for lab in LABELS_98 + NATIVE_QA + REFERENCE:
            pat = re.compile(r"(^|\n)[ \t]*" + re.escape(lab))
            row["line_start"][lab] = sum(1 for t in texts if pat.search(t))
            row["anywhere"][lab] = sum(1 for t in texts if lab in t)
        if row["line_start"]["Sequence:"]:
            row["sequence_brackets_only"] = sum(1 for t in texts if BRACKETS_ONLY.search(t))
        res["tasks"][label] = row
        hits = {k: v for k, v in row["line_start"].items() if v}
        print(f"{label}: {len(texts)} records; labels at a line start: {hits or 'none'}", flush=True)
    found = {lab: {t: r["anywhere"][lab] for t, r in res["tasks"].items() if r["anywhere"][lab]} for lab in LABELS_98}
    res["labels_98_found"] = {lab: v for lab, v in found.items() if v}
    print(f"run 98 labels found anywhere in CORE records: {res['labels_98_found'] or 'none'}")
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
