"""List the generated layout items of the first 365 shards that share a 13-gram with CORE, with the CORE task they match."""
import glob
import hashlib
import importlib.util
import json
import os
import sys
from multiprocessing import Pool
import pyarrow.parquet as pq
CORE = os.path.expanduser("~/.cache/neuron_competition_r2/eval_bundle")
N = 13
def grams(t):
    w = t.lower().split(); return {hashlib.blake2b(" ".join(w[i:i+N]).encode(), digest_size=8).digest() for i in range(len(w)-N+1)}
os.environ.update({"R119_TASKMIX_KINDS": "yesno,mc,qa2,spanrec,copy", "R119_YESNO_LOWER": "1", "R119_MC_NO_NEGATED": "1", "R119_IO_LABELS": "1", "R119_COPY_EXTRA": "1", "R119_MC_FORMS": "1", "R119_TASKMIX": "1"})
s = importlib.util.spec_from_file_location("t", "/mnt/frontier-data/autodata-analysis/taskmix/train_v8.py"); m = importlib.util.module_from_spec(s); sys.modules["t"] = m; s.loader.exec_module(m)
def shard(i):
    docs = pq.ParquetFile(f"/mnt/frontier-data/neuron_competition_r2/data/shard_{i:05d}.parquet").read_row_group(0, columns=["text"]).column("text").to_pylist()
    kept, _ = m._select_documents(docs)
    out = []
    for d in kept:
        for k, t in m.qa2_items(d) + m.spanrec_items(d): out.append((i, k, t, d[:300]))
    for d in docs:
        for k, t in m._dropped_taskmix(d): out.append((i, k, t, d[:300]))
    return out
if __name__ == "__main__":
    index = {}
    for f in glob.glob(f"{CORE}/**/*.jsonl", recursive=True):
        task = f.split("/")[-1][:-6]
        for line in open(f, errors="replace"):
            for g in grams(line): index.setdefault(g, task)
    with Pool(64) as p: rows = [r for rs in p.map(shard, range(365)) for r in rs]
    hits = []
    for i, k, t, src in rows:
        g = grams(t)
        tasks = sorted({index[x] for x in g if x in index})
        if tasks: hits.append({"shard": i, "kind": k.split(":")[0], "core_tasks": tasks, "item": t[:400], "source_start": src[:200]})
    from collections import Counter
    print("items:", len(rows), "| overlapping:", len(hits), "| by kind:", dict(Counter(h["kind"] for h in hits)), "| by CORE task:", dict(Counter(t for h in hits for t in h["core_tasks"])))
    json.dump(hits, open("/mnt/frontier-data/autodata-analysis/taskmix/overlap-items.json", "w"), indent=1)
    for h in hits[:8]: print("\n---", h["kind"], h["core_tasks"], "shard", h["shard"], "\nSOURCE:", h["source_start"][:160].replace("\n", " "), "\nITEM:", h["item"][:260].replace("\n", " | "))
