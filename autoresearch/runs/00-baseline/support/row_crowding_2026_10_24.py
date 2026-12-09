"""How crowded are the hashed host-memory rows? Read-only, CPU-only, no torch (numpy, pyarrow, tiktoken).

Samples documents from training shards in the range a four-hour run reads (the loader takes row groups in shard
order), tokenizes them with the competition tokenizer (BOS before each document, as the loader does), and for each
head of run 94's HOSTMEM_HEADS (plus hypothetical order-5/6 heads) measures:
  - distinct contexts in the sample at N/4, N/2 and N tokens, the Heaps exponent, and the extrapolated count of
    distinct contexts at the four-hour token count with the load per row of a 67,108,859-row head;
  - the share of positions whose context recurs in the sample (sample count >= 2, i.e. roughly >= 2 * T/N
    occurrences in a four-hour run, more than the ~285 occurrences an average row receives);
  - a scaled simulation: the same hash into a prime near 67.1M * N/T rows, so occurrences per row match a four-hour
    run, then the share of each row's occurrences that belong to the position's own context (frequency-weighted),
    and the share of positions whose own context holds most of its row. This overstates crowding by rare contexts,
    which are a larger share of a small sample.
Usage: row_crowding.py OUT.json SHARD [SHARD ...]  (tokens per shard capped by MAX_TOKENS_PER_SHARD)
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
PRIME = 67_108_859
T_FULL = 18_203 * 1_048_576          # run 94's four-hour token count
MAX_TOKENS_PER_SHARD = 20_000_000
HEADS = [                            # run 94 HOSTMEM_HEADS (orders 2, 2, 4, 4, 3, 3, 3, 3)
    (45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149),
    (61200178, 38298074, 28121377, 25574369), (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),
    (18766443, 62532714, 67015473), (52503613, 15604122, 41478665),
]
rng = np.random.default_rng(97)
for order in (5, 6):                 # hypothetical heads, multipliers drawn like the others
    for _ in range(2):
        HEADS.append(tuple(int(v) for v in rng.integers(PRIME // 8, PRIME, size=order)))


def tokens(shards):
    with open(f"{DATA}/tokenizer/tokenizer.pkl", "rb") as fh:
        enc = pickle.load(fh)
    bos = enc.encode_single_token("<|bos|>")
    parts = []
    for s in shards:
        pf = pq.ParquetFile(f"{DATA}/data/shard_{s:05d}.parquet")
        got = 0
        for rg in range(pf.num_row_groups):
            docs = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for ids in enc.encode_ordinary_batch(docs, num_threads=1):
                parts.append(np.asarray([bos] + ids, dtype=np.int64))
                got += len(ids) + 1
            if got >= MAX_TOKENS_PER_SHARD:
                break
        print(f"shard {s}: {got:,} tokens from {rg + 1} of {pf.num_row_groups} row groups", flush=True)
    return np.concatenate(parts)


def windows(x, order, mults, prime):
    """(exact 64-bit context key, row) of every full window ending at positions order-1 .. N-1 (as hostmem_rows)."""
    n = x.shape[0] - order + 1
    h = np.zeros(n, dtype=np.int64)
    key = np.zeros(n, dtype=np.uint64)
    for j in range(order):
        tok = x[order - 1 - j:order - 1 - j + n]
        h = (h + mults[j] * tok) % prime            # each term < 2**41, so int64 stays exact
        key = key * np.uint64(32771) + tok.astype(np.uint64) + np.uint64(1)   # injective for order <= 4 (< 2**64)
    if order > 4:                                    # beyond 4 the base-32771 key wraps: mix it (collisions ~1e-4)
        key ^= key >> np.uint64(29)
        key *= np.uint64(0xBF58476D1CE4E5B9)
        key ^= key >> np.uint64(32)
    return key, h


def next_prime(n):
    def is_prime(m):
        if m < 2:
            return False
        i = 2
        while i * i <= m:
            if m % i == 0:
                return False
            i += 1
        return True
    while not is_prime(n):
        n += 1
    return n


def main():
    out_path, shards = sys.argv[1], [int(s) for s in sys.argv[2:]]
    t0 = time.time()
    x = tokens(shards)
    N = x.shape[0]
    print(f"{N:,} tokens in {time.time() - t0:.0f} s", flush=True)
    p_small = next_prime(int(PRIME * N / T_FULL))
    res = {"tokens": int(N), "shards": shards, "t_full": T_FULL, "prime": PRIME, "scaled_prime": p_small, "heads": []}
    for k, mults in enumerate(HEADS):
        order = len(mults)
        key, _ = windows(x, order, mults, PRIME)
        n = key.shape[0]
        d = [int(np.unique(key[: n // 4]).shape[0]), int(np.unique(key[: n // 2]).shape[0])]
        uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        d.append(int(uniq.shape[0]))
        beta = float(np.log(d[2] / d[0]) / np.log(4.0))
        d_full = d[2] * (T_FULL / N) ** beta
        recur = float((cnt[inv] >= 2).mean())
        # scaled simulation: same multipliers into p_small rows (occurrences per row as in a four-hour run)
        _, hs = windows(x, order, mults, p_small)
        row_tot = np.bincount(hs, minlength=p_small)
        own = cnt[inv] / row_tot[hs]                  # share of the row's occurrences that are this context's
        res["heads"].append({
            "head": k, "order": order, "hypothetical": k >= 8, "distinct_sample": d, "heaps_beta": round(beta, 4),
            "distinct_full_est": round(d_full), "contexts_per_row_full_est": round(d_full / PRIME, 2),
            "share_recurring": round(recur, 4), "own_share_mean": round(float(own.mean()), 4),
            "share_own_majority": round(float((own > 0.5).mean()), 4),
        })
        h = res["heads"][-1]
        print(f"head {k} order {order}{' (new)' if k >= 8 else ''}: distinct {d[2]:,} beta {beta:.3f} "
              f"full ~{d_full / 1e6:,.0f}M ({d_full / PRIME:.1f}/row) recurring {recur:.3f} "
              f"own share {h['own_share_mean']:.3f} majority {h['share_own_majority']:.3f}", flush=True)
        del key, uniq, inv, cnt, hs, row_tot, own
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"done in {time.time() - t0:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
