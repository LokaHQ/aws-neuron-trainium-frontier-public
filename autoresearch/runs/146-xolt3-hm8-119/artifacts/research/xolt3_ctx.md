# XOLT v3: count-selected exact context rows

Author: research sub-agent. CPU only (numpy, torch CPU and gloo; `run_guarded.sh`; no device). Module
`taskmix/xolt3_ctx.py`, tests `taskmix/xolt3_ctx_test.py` (`ALL OK`). Study scripts, logs and JSON are in the session
scratchpad: `study.py`/`study.json` (coverage and stability), `gain.py`/`gain2.py` (selection criterion), `dist64.py`
(64-rank freeze).

## 0. Bottom line

1. **Use exact order-2 contexts (x[t-1], x[t]), N = 90,736, frozen at about update 200.** These rows cover **54.7%** of
   held-out positions. The same N at order 3 covers only **19.6%**, so order 3 is not worth it at this N.
2. **About 128 updates of the 64-rank stream is enough to select.** That is 134 M positions. The selected set covers
   **99.7%** of what a 10.2 B-token oracle selection covers (0.5462 against 0.5475). At 256 updates it is 99.9%, with
   96% of keys identical.
3. **The keys cost 362,944 B of stored data (int32), so the n-gram store does not need to shrink.**
   - The headroom is 1,073,741,824 − 262,144 − 1,072,956,032 = **523,648 B**. The integrator's message said 524,648;
     that is off by 1,000.
   - Without shrinking the store, the cap is **130,912 rows** at order 2.
   - Order 3 (int64 keys) would need `R119_NGRAM_BUCKETS=16,757,672`, which is 3,160 fewer buckets.
4. **Speed:**
   - Row ids for 16,384 positions take **0.38 ms** with numpy (0.64-0.80 ms in pure torch). The target was 5 ms.
   - `observe` takes 0.07-0.24 ms per update.
   - The collective freeze at 64 ranks over 256 updates takes **0.92 s** with `rank_by="count"` and **3.0 s** with
     `"kl"`. It runs once and is charged.
   - In both modes the freeze is exact (it equals a single-process selection over the union) and identical on all
     ranks.
5. **Selection criterion: keep count as the default. `rank_by="kl"` is a ready alternative for an A/B test.**
   - The alternative ranks by count × KL(p(·|a,b) ‖ p(·|b)), Miller-Madow-corrected, within the 4N most frequent
     contexts.
   - On a held-out n-gram proxy it captures **1.84×** the order-2-over-order-1 information of count ranking:
     0.128 against 0.069 nats per position at N = 90,736, from the module's own in-run selection over 256 updates. Coverage is lower: 49.5% against 54.6%.
   - That proxy ignores the backbone, which already models order-2 statistics well. High-KL contexts (near-
     deterministic continuations) are probably the ones the backbone gets right anyway.
   - Its rows are also rarer: the least-hit selected row gets about 0.34 hits per update against 1.4 under count. That
     is the regime where XOLT v2's row rule is least safe.
   - Them Bones' rows look count-selected. Count is the safer first build; test kl only if there is a spare probe.

## 1. Design

- **Key.** At position t of a row the key is `x[t-1]*32768 + x[t]`, which is below 2^30 and fits int32. The row at
  position t predicts `y[t] = x[t+1]`. Position 0 of every row has key −1, which matches eval: prepare's val rows are
  contiguous 1024-token slices with no visible predecessor.
- **Optional `bos=` masking.** With `bos=` set, a context with BOS at x[t] (one spanning a document start) is −1. A
  context *starting* at BOS is kept, because it holds the document's first words.
  - Measured effect: without the mask only **0.04%** of the top-90,736 rows end in BOS, and 0.2% start with BOS.
  - **Recommendation: leave `bos=None`.** That matches the integrator's spec, and the gain is negligible.
  - Whichever is chosen, training, selection and scoring must use the same value, because the keys depend on it.
- **Index.** The index is the sorted key array itself: row r belongs to `keys[r]`, and there is no value array.
  - Lookup is one `searchsorted` plus an equality check.
  - The array is padded with the sentinel 2^31−1, which matches no context. Before the freeze it is all sentinel.
- **In-run selection (`CtxSelector`).**
  - Every rank calls `observe` on its own CPU batch each update. This keeps an int32 key list, about 16 MB per rank
    for 256 updates.
  - At `freeze_update`, `maybe_freeze` runs on every rank:
    1. local `np.unique`;
    2. a hash-partitioned **exact** merge of the partial counts with gloo `all_to_all_single` (uneven splits; works on
       torch 2.11 CPU);
    3. an **exact distributed top-n** by (count desc, key asc). Each rank sends its best m = 4n/W + 64 entries, and m
       doubles until no rank could still hold a better entry. One round is enough on real data.
    4. a sorted key array, identical everywhere and checked by MIN/MAX all-reduce of a checksum.
  - The counts are discarded.
  - `rank_by="kl"` stores (a,b,y) triples instead and partitions them by b, so c(b,y) and c(a,b) are local to one
    rank. It scores c·KL − (distinct y − 1)/2, quantised to nats·1024 so ties are exact, inside the top-`pool_mult`·n
    count pool.

## 2. Coverage and stability (real shards)

Method:
- The stream is emulated as the first K·2^20 tokens of shards 00000, 00001, …, which is about the first K updates of a
  64-rank run.
- Test sets: the first 16 M tokens of shards 06499 and 00195, in 1024-token rows (t = 0 has no context).
- Reference ("oracle"): top-N over shards 00000-00189 (10.2 B tokens) at order 2, and 00000-00015 (0.86 B tokens) at
  order 3.

Order 2, test coverage on 06499 (00195 within ±0.001):

| N | oracle cov | K=16 | K=64 | K=128 | K=256 | K=512 | key overlap with oracle at K=256 | Nth-row hits/update (oracle) | median-row hits/update |
|---|---|---|---|---|---|---|---|---|---|
| 16,384 | 0.3717 | 0.3700 | 0.3713 | 0.3716 | 0.3716 | 0.3716 | 0.983 | 5.9 | 10.7 |
| 32,768 | 0.4381 | 0.4339 | 0.4367 | 0.4372 | 0.4378 | 0.4379 | 0.979 | 3.2 | 5.9 |
| 65,536 | 0.5098 | 0.5025 | 0.5077 | 0.5088 | 0.5091 | 0.5092 | 0.962 | 1.8 | 3.2 |
| **90,736** | **0.5475** | 0.5381 | 0.5448 | 0.5462 | **0.5468** | 0.5469 | **0.961** | **1.4** | **2.4** |
| 130,912 | 0.5921 | 0.5810 | 0.5887 | 0.5905 | 0.5912 | 0.5913 | 0.960 | 1.0 | 1.8 |
| 262,144 | 0.6785 | 0.6619 | 0.6733 | 0.6758 | 0.6769 | 0.6776 | 0.953 | 0.5 | 1.0 |

- "Hits/update" is at 1,048,576 positions per update.
- At N = 90,736 the least-frequent row gets about 26 k hits over a 4 h, 20 B-token run.
- The count threshold at K = 256 is 353 occurrences.

Order 3, N = 90,736:
- oracle coverage 0.1957; K = 64: 0.1937; K = 256: 0.1954;
- Nth-row hits/update 0.68.
- Order 3 is dominated by order 2 at every N tested: at N = 262,144 order 3 covers 0.26 against order 2's 0.68.

Order-2 rows are individually rare: the median selected row is hit 2.4 times per update. The integrator should check
the row rule (XOLT v2's capped running mean, HCAP 512, n0 1) at this hit level. In the v2 simulation the 5-hits/update
row was the one damaged by Adam and safe under the cap rule.

## 3. Selection criterion (proxy)

Held-out gain = Σ over covered positions of log p̂(y|a,b) − log p̂(y|b), per test position.
- p̂(y|b) is smoothed with a unigram prior; p̂(y|a,b) is smoothed toward p̂(y|b) with β = 8.
- Both come from build shards 00000-00007 (0.43 B tokens).
- Selections are made by the module itself over the first 256 updates.
- Test: shard 06499 (00195 within ±0.002).

| N | count: gain / coverage | kl, pool 4N | kl, pool 2N | kl, pool 8N |
|---|---|---|---|---|
| 32,768 | 0.0662 / 0.437 | 0.1192 / 0.383 | 0.1015 / 0.395 | 0.1209 / 0.382 |
| 90,736 | 0.0694 / 0.546 | **0.1279 / 0.495** | 0.1149 / 0.503 | 0.1282 / 0.494 |
| 130,912 | 0.0724 / 0.591 | 0.1262 / 0.540 | 0.1164 / 0.547 | 0.1263 / 0.540 |

- An oracle held-out selection reaches 0.275 at N = 90,736 (`gain.py`).
- The kl and count sets share about 65% of their keys.
- In `kl` mode the least-frequent selected context has count 87 over 268 M positions (about 0.34 per update), against
  353 under count.
- **Caveat:** this measures the n-gram information an exact row could add over the previous-token row. It does not
  measure the backbone's residual, so it says nothing about BPB directly. See §0.5 for the recommendation.

## 4. Byte accounting (1 GiB non-parameter cap)

| item | bytes |
|---|---|
| run 119's logged non-parameter bytes (ngram1 store at 16,760,832 buckets + weights + other buffers) | 1,072,956,032 |
| prepare's pickle/zip margin | 262,144 |
| headroom | **523,648** |
| `xolt_ctx_keys` int32 [90,736] | **362,944** (160,704 left) |
| order-2 cap without shrinking the store | 130,912 rows (`ngram_buckets_with_ctx(n)` returns the unchanged 16,760,832) |
| order 3, int64 [90,736] | 725,888, so `R119_NGRAM_BUCKETS = 16,757,672` (−3,160 × 64 B) |

`torch.save` of an extra small tensor adds a few hundred bytes of pickle, which is inside the margin; a two-tensor dict
measured 1,893 B in total. The trainer's existing check (`ngram_nonparam_bytes(model)` against `NGRAM_ALLOWANCE -
NGRAM_SIZE_MARGIN`) counts the buffer automatically once the GPT registers it as a persistent buffer **before** that
check, sentinel-filled at size n.

## 5. API for the integrator

The module text is stdlib + numpy + torch only. It has no `__future__` import, so it can be pasted mid-file, and every
private name is prefixed `_ctx` or `_CTX`. No public name collides with the 87eba35f trainer.

| function / object | signature and dtypes | where to call it |
|---|---|---|
| `ctx_keys_of(ids, order=2, bos=None)` | ids int [B,T] (CPU torch or numpy) → torch int64 [B,T]; −1 at t < order−1 | (diagnostics) |
| `ctx_rows(ids, keys_sorted, order=2, bos=None, miss=-1)` | → torch int64 [B,T] in [0,n) or `miss`; `ctx_rows_np` returns numpy | training: right after `batches = [next(train_loader) ...]`, on `loader_state["cpu"][0]`, one update ahead; 0.4 ms. Use `miss=n` if the kernel needs a null row (row n zero-initialised, its step forced to 0). Cast to int32 for the kernels. |
| `ctx_rows_torch(idx, keys, order=2, bos=None)` | pure torch, same result | scoring, on `idx.cpu()` and `self.xolt_ctx_keys` |
| `ctx_add_rows(logits, idx, keys, table, order=2, bos=None)` | logits [B,T,V] += table[row] where row ≥ 0; in place under no_grad | reference scoring tail; or use your own fused add |
| `CtxSelector(n_rows, freeze_update, group, order=2, bos=None, start_update=0, rank_by="count", pool_mult=4.0)` | `group` is the gloo group; every rank builds it | after `dist` init, beside `XOLTrainer` |
| `.observe(ids_cpu, update=None)` | this rank's CPU batch [B,T]; no-op once frozen | every micro-batch of every update until frozen |
| `.maybe_freeze(update)` | **collective**; returns True on the update that froze | top of every update on all ranks, before `xolt.prefetch`, in the main thread (do not overlap other collectives on the same group) |
| `.frozen`, `.keys` | `.keys` is torch int32 [n], sorted, sentinel-padded | after the freeze: `model.xolt_ctx_keys.copy_(sel.keys)` (or at export) |
| `.nbytes()`, `.info`, `.summary()` | stored bytes; selection statistics; one log line | log once at the freeze |
| `ctx_store_bytes(n, order)`, `ngram_buckets_with_ctx(n, order)` | byte accounting | at config time |

Suggested switches:
- `R119_XOLT_CTX=N` (default 90736);
- `R119_XOLT_CTX_ORDER=2`;
- `R119_XOLT_CTX_FREEZE=200`;
- `R119_XOLT_CTX_RANK=count|kl`.

Before the freeze every id is −1 or `miss`, so the context table gets no rows and no gradient. If the run is shorter
than the freeze update, the keys stay all sentinel and scoring adds nothing.

## 6. Compliance

| item | status |
|---|---|
| Keys | Count-derived, so **stored data**: the persistent buffer `xolt_ctx_keys` (362,944 B) inside the 1 GiB. |
| Counts | Host scratch, discarded at the freeze. |
| Context table rows | Zero-initialised and changed only by the model's output-loss gradients, so they are eligible trained parameters ("gradient-trained rows indexed by count lookups are unlimited"). |
| Data source | Only the trainer's own batches: prepare's training row groups, shards 00000-06499. |
| Timing | Selected inside the timed run at update about 200; 0.9 s charged (3 s for kl). |
| Val / CORE | No val or CORE data. |
| Fitted outside the run | Nothing; the hyperparameters N, order and freeze update are hand-set. |
| Inference | The row id at t depends only on x[t−1] and x[t] of the same row and on the frozen keys: causal, stateless and batch-independent (tested by perturbing future tokens, permuting the batch and scoring rows singly). |

## 7. Tests (`xolt3_ctx_test.py`, `ALL OK`)

- **Exactness:** keys and rows match a Python reference at orders 2-4, with and without bos, including a `miss` id and
  the torch variant.
- **Causality and batch independence:** 200 future-token perturbations, a batch permutation, and rows scored singly.
- **Selection:**
  - world 1: count selection equals a brute-force Counter top-n; kl selection equals a brute-force Miller-Madow
    count×KL top-n.
  - gloo worlds 2, 3 and 4: 21 cases (count and kl, skewed data forcing 2-6 widening rounds). All are exact against
    the union and identical on every rank.
- **Scoring and bytes:** `ctx_add_rows` matches a dense loop. The byte accounting checks state_dict non-parameter bytes
  of 362,944, the 130,912 cap and order-3 buckets of 16,757,672.
- **Speed:** row ids 0.38 ms (numpy) and 0.64-0.80 ms (torch) for 16,384 positions against 90,736 keys; observe 0.07 ms;
  world-1 freeze of 4.2 M positions 0.09 s.
- **Scale (`dist64.py`, real tokens):** 64 gloo ranks × 256 updates × 16,384 positions.
  - count: freeze 0.92 s, exact against a single-process top-N of 268 M positions, identical on all ranks;
  - kl: freeze 3.0 s, identical to the single-process selection.
