"""Full document-level audit of every row group of shards 00000-00364 (the ~30M documents a four-hour run's stream reads),
under a 119 configuration's extractors (the collaborator’s question 2026-10-29: how the re-laid rules change all 365 shards). Per shard,
inside each worker: documents, kept documents, characters, items and characters per lane, yes/no and multiple-choice
letter balance, and items sharing a word 13-gram with any CORE bundle file (checked only; nothing from CORE is written
into training data). Usage (repository root): audit_all_365.py OUT.json KEY=VALUE...   (AUDIT_TRAIN_PY selects the source)
"""
import glob
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import pyarrow.parquet as pq

DATA = "/mnt/frontier-data/neuron_competition_r2/data"
CORE = os.path.expanduser("~/.cache/neuron_competition_r2/eval_bundle")
N = 13
M = None
CG = None


def grams(text):
    w = text.lower().split()
    return {hashlib.blake2b(" ".join(w[i:i + N]).encode(), digest_size=8).digest() for i in range(len(w) - N + 1)}


def core_grams():
    out = set()
    for f in glob.glob(f"{CORE}/**/*.jsonl", recursive=True):
        for line in open(f, errors="replace"):
            out |= grams(line)
    return out


def shard(i):
    pf = pq.ParquetFile(f"{DATA}/shard_{i:05d}.parquet")
    r = Counter()
    for g in range(pf.num_row_groups):
        docs = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
        kept, _ = M._select_documents(docs)
        r["docs"] += len(docs)
        r["kept_docs"] += len(kept)
        r["kept_chars"] += sum(map(len, kept))
        r["bracket_spans"] += sum(len(M.bracket_spans(d)) for d in docs)
        items = [it for d in kept for it in M.yesno_items(d) + M.mc_items(d) + M.copy_items(d) + M._extra_kinds(d)
                 + M._new_kept_kinds(d)]
        for kind, text in items:
            base, _, letter = kind.partition(":")
            if base not in M.TASKMIX_KINDS:
                continue
            r[f"items:{base}"] += 1
            r[f"chars:{base}"] += len(text)
            if base == "yesno":
                r["yes" if text.rsplit("\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else "no"] += 1
            if letter:
                r[f"letter:{letter}"] += 1
            if grams(text) & CG:
                r[f"core_overlap:{base}"] += 1
    return i, dict(r)


def main():
    out = sys.argv[1]
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    global M, CG
    spec = importlib.util.spec_from_file_location("t119", os.environ.get("AUDIT_TRAIN_PY", "autoresearch/runs/119-autodata-103/train.py"))
    M = importlib.util.module_from_spec(spec)
    sys.modules["t119"] = M
    spec.loader.exec_module(M)
    CG = core_grams()
    with Pool(int(os.environ.get("AUDIT_PROCS", "48"))) as pool:
        rows = dict(pool.imap_unordered(shard, range(365)))
    total = Counter()
    for r in rows.values():
        total.update(r)
    kc = total["kept_chars"]
    report = {"switches": {k: v for k, v in os.environ.items() if k.startswith("R119_")}, "shards": 365,
              "totals": dict(total),
              "chars_per_lane_vs_kept_text": {k[6:]: round(v / kc, 5) for k, v in total.items() if k.startswith("chars:")},
              "items_per_lane": {k[6:]: v for k, v in total.items() if k.startswith("items:")},
              "core_overlap_items": {k[13:]: v for k, v in total.items() if k.startswith("core_overlap:")},
              "per_shard_items_min_max": [min(sum(v for k, v in r.items() if k.startswith("items:")) for r in rows.values()),
                                          max(sum(v for k, v in r.items() if k.startswith("items:")) for r in rows.values())],
              "per_shard": rows}
    open(out, "w").write(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_shard"}, indent=1))


if __name__ == "__main__":
    main()
