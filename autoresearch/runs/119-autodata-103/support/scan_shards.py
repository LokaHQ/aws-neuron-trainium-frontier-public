"""Per-document cheap statistics for every training shard (00000-06499); no models, no eval shards.

Writes per-shard npz (chars, words, lines, alpha fraction per doc) and prints per-shard summaries as JSON lines.
Usage: python -I scan_shards.py OUT_DIR [WORKERS]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATA = "/mnt/frontier-data/neuron_competition_r2/data"
OUT = sys.argv[1]


def scan(i):
    path = os.path.join(OUT, f"shard_{i:05d}.npz")
    if os.path.exists(path):
        z = np.load(path)
        chars, words = z["chars"], z["words"]
    else:
        col = pq.read_table(f"{DATA}/shard_{i:05d}.parquet", columns=["text"]).column("text")
        chars = pc.utf8_length(col).to_numpy(zero_copy_only=False).astype(np.int32)
        words = np.fromiter((len(t.split()) for t in col.to_pylist()), dtype=np.int32, count=len(col))
        np.savez(path, chars=chars, words=words)
    return {
        "shard": i,
        "docs": int(chars.size),
        "chars": int(chars.sum()),
        "words": int(words.sum()),
        "mean_words": float(words.mean()),
        "frac_lt100w": float((words < 100).mean()),
        "frac_gt1000w": float((words > 1000).mean()),
        "chars_per_word": float(chars.sum() / max(words.sum(), 1)),
    }


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    with Pool(workers) as pool, open(os.path.join(OUT, "summary.jsonl"), "w") as f:
        for r in pool.imap(scan, range(6500), chunksize=4):
            f.write(json.dumps(r) + "\n")
