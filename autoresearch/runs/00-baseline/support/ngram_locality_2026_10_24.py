"""Do training shards read later share more long n-grams with earlier ones than unread shards do? Read-only, CPU-only,
no torch (numpy, pyarrow, tiktoken); training shards 00000-06499 only, never the evaluation shards.

Builds a table of every order-k context (k = 6, 8, 12) and of every (k+1)-gram (the context with its next token) from the
first row groups of a few early training shards (tokenized like the loader: BOS before each document, no document
selection). For each test set it reports the share of positions whose context, and whose context plus next token, occurs
in the table at least 1, 2 and COUNT_MINS times. Test sets: later row groups of a table shard (same shard), an adjacent
shard, a shard a four-hour run reads late, and shards a four-hour run never reads. With a shuffled corpus all rates match;
shard-order locality (for example near-duplicate documents in nearby row groups) shows as higher rates for the near sets.
Usage: ngram_locality.py OUT.json  (shards and sizes are the constants below)
"""
import json
import pickle
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# tiktoken lives in the restored dependency directory every run puts on PYTHONPATH (run with -I, so add it here)
sys.path.insert(0, "/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps")
import tiktoken  # noqa: E402,F401  (needed to unpickle the encoding)

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

DATA = "/mnt/frontier-data/neuron_competition_r2"
ORDERS = (6, 8, 12)
COUNT_MINS = {6: 3, 8: 4, 12: 2}     # run 94's training/scoring gates per order
TABLE_SHARDS = tuple(range(10))
TABLE_TOKENS_PER_SHARD = 20_000_000
TEST_TOKENS = 20_000_000
SAME_SHARD_FIRST_GROUP = 45          # later row groups of shard 0, past those the table read
TESTS = {"same shard (0, row groups 45+)": (0, SAME_SHARD_FIRST_GROUP), "adjacent shard 10": (10, 0),
         "late-read shard 250": (250, 0), "unread shard 5000": (5000, 0), "unread shard 6499": (6499, 0)}
MIX = np.uint64(0x9E3779B97F4A7C15)


def load_encoding():
    with open(f"{DATA}/tokenizer/tokenizer.pkl", "rb") as fh:
        return pickle.load(fh)


def tokens(enc, shard, first_group, cap):
    """Token array of shard's row groups from first_group on, BOS before each document, at most about cap tokens."""
    bos = enc.encode_single_token("<|bos|>")
    pf = pq.ParquetFile(f"{DATA}/data/shard_{shard:05d}.parquet")
    if first_group >= pf.num_row_groups:
        raise ValueError(f"shard {shard} has only {pf.num_row_groups} row groups")
    parts, got, rg = [], 0, first_group
    for rg in range(first_group, pf.num_row_groups):
        docs = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        for ids in enc.encode_ordinary_batch(docs, num_threads=1):
            parts.append(np.asarray([bos] + ids, dtype=np.int64))
            got += len(ids) + 1
        if got >= cap:
            break
    print(f"shard {shard}: {got:,} tokens from row groups {first_group}..{rg} of {pf.num_row_groups}", flush=True)
    return np.concatenate(parts)


def keys(x, n):
    """64-bit key of every n-token window of x (windows ending at n-1 .. len-1); collisions ~ m^2 / 2^65."""
    m = x.shape[0] - n + 1
    key = np.zeros(m, dtype=np.uint64)
    for j in range(n):
        key = (key ^ (x[j:j + m].astype(np.uint64) + np.uint64(1))) * MIX
        key ^= key >> np.uint64(31)
    return key


def main():
    out_path = sys.argv[1]
    t0 = time.time()
    enc = load_encoding()
    table_x = [tokens(enc, s, 0, TABLE_TOKENS_PER_SHARD) for s in TABLE_SHARDS]
    test_x = {name: tokens(enc, s, g, TEST_TOKENS) for name, (s, g) in TESTS.items()}
    print(f"tokenized in {time.time() - t0:.0f} s", flush=True)
    res = {"table_shards": list(TABLE_SHARDS), "table_tokens": int(sum(x.shape[0] for x in table_x)),
           "tests": {name: {"shard": s, "first_row_group": g, "tokens": int(test_x[name].shape[0])}
                     for name, (s, g) in TESTS.items()}, "orders": {}}
    for order in ORDERS:
        res["orders"][order] = {}
        for n, label in ((order, "context"), (order + 1, "context+next")):
            # windows never span two table shards: each shard's keys are computed separately
            table = np.concatenate([keys(x, n) for x in table_x])
            uniq, cnt = np.unique(table, return_counts=True)
            del table
            row = {"table_distinct": int(uniq.shape[0])}
            for name, x in test_x.items():
                k = keys(x, n)
                pos = np.searchsorted(uniq, k)
                pos[pos == uniq.shape[0]] = 0
                c = np.where(uniq[pos] == k, cnt[pos], 0)
                row[name] = {">=1": round(float((c >= 1).mean()), 5), ">=2": round(float((c >= 2).mean()), 5),
                             f">={COUNT_MINS[order]}": round(float((c >= COUNT_MINS[order]).mean()), 5)}
                del k, pos, c
            res["orders"][order][label] = row
            print(f"order {order} {label}: " + "  ".join(f"{name} {v['>=1']:.4f}/{v['>=2']:.4f}"
                  for name, v in row.items() if name != "table_distinct"), flush=True)
            del uniq, cnt
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"done in {time.time() - t0:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
