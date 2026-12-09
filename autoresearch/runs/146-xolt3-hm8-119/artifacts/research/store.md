# Store v2: getting more BPB from the 1 GiB stored-data allowance

date withheld, CPU only (numpy, nice 10, at most 36 workers, peak RSS about 50 GB). No device, no torch in the experiment code,
no val or CORE content. Build sources and the held-out test are all permitted training shards. The test is shard 06499,
whose first 8 M tokens are never in a build source.

## Answer in one paragraph

Our store is weak for three reasons. It is built from the model's own training stream. It selects by frequency, so every
stored pair is one the model has already seen at least 3-4 times and has memorised. And it spends 8 bytes per entry on
5 orders, 61 M of its 93 M entries at order 24. A store built from text the model never trains on, at one order (12 or 16),
with 4-byte entries and a count of at least 3, carries **4-6x the gain at the same 1 GiB**. The calibrated proxy gives
-0.004 to -0.007 BPB, against -0.0011 today, and about -0.005 to -0.009 if 40 B unseen tokens are counted.

No 1 GiB count design here reaches -0.02. The information exists: an unlimited exact-match store over 40 B tokens is worth
-0.056 to -0.086 in the proxy. But it needs about 10^11 entries. Next Token's -0.024 is therefore unlikely to come from
0.99 GB of count data alone. Their leaderboard bytes fit a dtype change just as well (see section 3).

## 0. Method and calibration

- **Data.** Source `stream` is shards 00000-00364, 19.66 B tokens: about the 4 h model's own stream, since the loader
  reads row groups in shard order and the ngram1 workers counted the same 20.0 B tokens. Source `unseen` is shards
  03000-03364, 19.65 B tokens, which the 4 h model never trained on. The test is 8.0 M positions of shard 06499. For orders
  6/8/12/16/24/32/64, every test context's exact continuation counts in each source were collected, plus a 1/256
  context-hash sample of all build pairs for store-size accounting. The eval row layout is applied: a position has an
  order-L context only if it is at least L-1 tokens into its 1024-token row. Scripts: `exp1_counts_bm.py` (38 min) and `exp1_analyze.py` / `exp1_followup.py`. Outputs: `exp1/main/{coverage,analysis,followup}.json`; the raw counts (13 GB) are kept for a re-run with real model
  NLLs.
- **Model proxy (no model on CPU).** p_m(y) = max(2^-l0, memo, incopy):
  - memo = max over L of (c_stream(ctx_L, y) - d)+ / (N_stream(ctx_L) + 1), meaning the model knows what its own stream
    showed it, minus d exposures;
  - incopy = 0.9 when the 16-token context plus next token already occurred in the same eval row;
  - l0 is the model's loss on content it has not memorised.

  The mixture is q = (1-w_b)·p_m + w_b·p_store, with w_b fitted per bucket (order, count bucket, store-probability bucket)
  on even rows and scored on odd rows. The proxy's absolute BPB is meaningless; only the store deltas are used.
- **Two anchors agree with l0 = 2-3 bits and d = 1-2.**
  - The current store, reproduced exactly from 19.66 B stream tokens, gives -0.0009 (d = 1) to -0.0016 (d = 2). Measured:
    -0.0011 on val (ablation 0.712663 to 0.711528) and -0.0011 in-run.
  - The run-80 analogue (unlimited stream table, orders 6/12/24, top-1, output-side only) gives -0.032 to -0.058. Measured: run 80 gained -0.057 officially, input-side, with 206 GB of tables.
  - Because the proxy reproduces the val ablation from training-shard statistics, the val shard's duplicate structure
    matches the training shards'.
  - All gains below are quoted as the range over (l0, d) in {2, 3} x {1, 2}. Uncertainty is about ±50%. Section 4's first
    test replaces the proxy with real per-token NLLs.

## 1. Why the current store is weak (Q1)

| Measured on the 06499 test (8 M positions) | value |
|---|---|
| Current store, reproduced (threshold 5.75 -> 93.3 M entries; in-run: 5.594 -> 96.8 M) | entries per order: 6: 4 M, 8: 4 M, 12: 5 M, 16: 19 M, **24: 61 M** |
| its hits / correct top candidate | 5.0% / 3.7% of positions (in-run fit slice: 5.3% hits) |
| simulated gain | -0.0009 to -0.0016 (real -0.0011) |

1. **Wrong source, so the stored content is already memorised.** Same design (L16, count >= 3, about 186 M entries):
   built from the model's own stream it gives -0.0020 to -0.0037; built from unseen shards, -0.0035 to -0.0060. Selecting by count on the model's own stream picks exactly the pairs the model saw 3+ times. The calibrated d = 1-2
   means it has learned them. The proxy's d-dependence also shows that the current store's gain comes almost entirely
   from the d discount.
2. **High-frequency selection.** The priority log2(top1) + order weight keeps frequent contexts. Order-6 entries need
   top1 >= 54, and order-6 top-1 precision is only 0.48-0.56. These are contexts any 0.71-BPB model predicts at least
   as well.
3. **Short orders add nothing.** With unlimited storage, all orders 6-64 give -0.0325 and orders 12-64 alone give
   -0.0323 (at l0 = 2, d = 1). Orders 6 and 8 are worth about 0.
4. **Bytes are wasted.** Each 64-bit entry carries a 32-bit tag, 4-bit order, 8-bit pcode and 5-bit nb. At long orders
   top-1 precision is 0.94-0.99, so a second candidate and an 8-bit probability buy almost nothing. The same duplicate
   span is also stored at 2-3 orders.

   | top-1 precision | L12 | L16 | L24 | L32 | L64 |
   |---|---|---|---|---|---|
   | | 0.94 | 0.96 | 0.97 | 0.98 | 0.99 |

   A single order with 4-byte entries doubles capacity and removes the redundancy.
5. **Not the problem: collisions.** The 32-bit tags make false hits negligible. The 72% load is fine.

**Where the remaining information sits.** Test positions whose 16-token context and next token occur in the 20 B unseen
tokens make up 10.8% of all positions. Split by exposure in the model's stream:

| exposure | 0 | 1 | 2 | >= 3 |
|---|---|---|---|---|
| share of all positions | 5.5% | 1.9% | 0.9% | 2.2% |

Split by count in the unseen source, 6.5% are seen once, 1.6% twice, 0.75% three times and 1.7% four or more times. Duplicated web text recurs; most of it is seen once per 20 B tokens and is not identifiable as a duplicate from one sample.

| duplicate coverage of the test, per source (20 B) | L12 | L16 | L24 | L32 | L64 |
|---|---|---|---|---|---|
| context seen >= 1 | 12.7% | 10.8% | 8.7% | 7.3% | 4.4% |
| context seen >= 2 | 5.4% | 4.2% | 3.1% | 2.4% | 1.3% |
| context seen >= 3 | 3.5% | 2.6% | 1.8% | 1.3% | 0.6% |

## 2. Better uses of 1 GiB (Q2): estimated gain per GiB

| design | entries | hits / right | gain (proxy range) | per GiB |
|---|---|---|---|---|
| current ngram1 (stream, 6-24, top-2, 8 B) | 93 M | 5.0% / 3.7% | -0.0009 to -0.0016 (**real -0.0011**) | -0.0011 |
| **unseen, L12 only, c >= 3, top-1, 4 B** | 223 M (0.83 GiB) | 3.35% / 3.13% | **-0.0040 to -0.0070** | about -0.005 to -0.008 |
| unseen, L16 only, c >= 3, 4 B | 186 M (0.69 GiB) | 2.5% / 2.4% | -0.0035 to -0.0060 | about -0.005 to -0.009 |
| unseen, L24 only, c >= 3 | 143 M | 1.7% | -0.0026 to -0.0045 | |
| stream + unseen (40 B), L16 c >= 4 | 263 M (0.98 GiB) | 3.2% | -0.0043 to -0.0077 | about -0.0045 to -0.008 |
| stream + unseen (40 B), L12 c >= 4 | 313 M (1.17 GiB, over) | 4.2% | -0.0050 to -0.0092 | |
| stream + unseen, L12 c >= 5 | 186 M | 3.4% | -0.0032 to -0.0060 (worse than unseen c >= 3: frequent means memorised) | |
| text store: L12 c >= 3 duplicate spans kept as uint16 text, longest match 12-64 | about 223 M positions, but mean run 13 tokens, so about 430 M tokens (about 0.8 GiB) | 3.35% | -0.0042 to -0.0072 | same as the entry store, plus a load-time index: no advantage |
| unlimited, unseen, L >= 12, c >= 2 (3.5 B entries) | 13 GiB | 5.2% | -0.0092 to -0.0156 | |
| unlimited, stream + unseen, all orders (about 10^11 entries) | about 1 TB | 42% / 27% | -0.056 to -0.086 | (ceiling) |

Other candidates:

- **Lower orders 2-5 with back-off or residual corrections: about 0.** Even unlimited, orders 6 and 8 add 0 over L >= 12
  in the proxy. Earlier Witten-Bell analysis (`taskmix/ngram1_scratch/per_order_10.8B.log`) showed orders up to 5 add
  0.001 even over a 1.37-BPB n-gram baseline. A model trained on 19 B tokens has these statistics.
- **Per-context logit corrections (top-k deltas): about 0 at long orders**, where top-1 precision is 0.94-0.99. At short
  orders the deltas would have to be fitted against the model. A zero-initialised hashed table trained by the model's
  loss is a trained parameter (unlimited, no allowance needed). That is OLT, already probed: negative at 30 min.
- **Unigram/bigram prior: 0.** A full 32768² byte bigram table is exactly 1 GiB, so it does not even fit with overhead.
- **Document-frequency or burstiness prior and document cache (eval-time, needs no stored data):** only 0.29% of
  positions repeat a (16-token context, next token) pair earlier in the same row. Even with zero model credit the upper
  bound is about 0.001, and attention already copies these. Negligible.
- **kNN datastore of hidden states:** 1 GiB is about 8 M keys at 128 B, i.e. 0.04% of 20 B positions. The duplicate
  coverage above needs about 200 M positions. Expected about -0.0003. Not worth it.
- **Quantized embeddings:** irrelevant. Trained parameters have no size limit; an embedding of contexts is the kNN case.

## 3. Is -0.02 BPB from about 1 GB plausible at 0.71, and what did Next Token do? (Q3)

- **What the gain requires.** It is coverage x bits saved / 4.67 bytes per token. -0.024 needs 0.11 bits per token
  averaged over all positions. The best 1 GiB designs reach 3.3-4.2% coverage, which would need 2.7-3.4 saved bits per
  covered position: the model's whole average loss (3.3 bits per token), on duplicated text it partly knows. The proxy gives -0.004 to -0.009 for 1 GiB. **-0.024 is outside the calibrated range for a count store of this size.**
- **Leaderboard bytes.** Next Token went from sub-7da789da (date withheld: BPB 0.71854, CORE 0.2962, 12,353,380,979 B) to
  sub-0e561fd9 (10-28: 0.69477, 0.3203, 13,342,645,851 B). Parameters stayed identical at 11,544,051,772.
  - The checkpoint grew by 989,264,872 B (0.921 GiB), from 1.070 to 1.156 bytes per parameter.
  - That is equally explained by about 0.99 B parameters moving from 1-byte to 2-byte storage (fp8 to bf16), or about
    0.49 B parameters moving from bf16 to fp32. Either would leave non-parameter bytes unchanged.
  - If it really is +0.99 GB of stored data, their old checkpoint had at most about 84 MB of non-parameter bytes.
  - CORE also rose +0.024. An output-side n-gram store rarely moves CORE that much; precision or training changes over
    3 days would.
- **Most plausible reading.**
  - A precision change of a large table (fp8 to bf16), together with recipe changes made between the two submissions,
    explains both scores moving.
  - If part of it is stored data, the mechanism that can carry gain is the one measured here: exact long-context
    duplicate continuations.
    - Built from text outside the trained stream, mixed at the output: about -0.005.
    - Used input-side by a model trained to trust it (run 80/81 style): the run-80 anchor suggests input-side is not much
      above output-side at equal coverage.
  - Collision-free indexing of trained rows (a count-derived n-gram vocabulary for an Engram/hash table) is the other
    1 GB stored-data use that keeps parameters identical. I cannot quantify it on CPU.

## 4. Recommended store v2 (Q4)

**Format.** 1 GiB minus 2 MiB of uint32, as `n_buckets = ((1<<30) - (2<<20)) // 64` buckets x 16 ways (64 B, one cache
line). The table is one order, L = 12; L = 16 is the fallback if the false-hit rate matters.

- **Entry layout:** `[31:17] fingerprint (15 bits, 0 = empty) | [16:2] token (15 bits) | [1:0] count bucket (3, 4-7,
  8-15, 16+)`.
- **Hashing:** bucket = multiply-shift of the top 32 hash bits; the fingerprint comes from other hash bits.
- **False hits:** 16 / 32768 = 4.9e-4 per lookup, against 3.3% true hits, so about 1.5% of hits are false. They cost
  log(1/(1-w)) and the fitted gate absorbs them. With 8 ways and 32 B buckets the rate halves.
- **Capacity:** 268 M slots. The c >= 3 candidates from 20 B unseen tokens are about 223 M, about 83% load.
- **Entry choice:** keep only the top-1 continuation when c1 > half of the context's counted mass. Priority is c1, and the
  count threshold is lowered or raised to fill 90%.
- Prototype: `store_v2.py` (hash check passes; counting 1.7 M tokens per second per process for 3 orders, under load).

**Build inside the run (host workers, as now).**

- **Text:** workers read permitted row groups that the training stream will not reach in the budget, e.g. shards from
  06499 downward or from 03000 upward. Never 06500+, never val. The stream rows need no counting.
- **Hash:** doubling polynomial hash (log2 L passes, one mixer) for L = 12 only, instead of 24 incremental passes for
  5 orders. In the prototype this is about 10x the per-worker counting rate of ngram1 (183 k tokens per second per worker
  measured in-run). Tokenisation is 3.6 M tokens per second per process. Expect about 1 M tokens per second per worker
  end to end.
- **Volume:** 8 workers x 13,000 s gives about 100 B tokens of CPU capacity. Memory is the limit: pairs with c >= 3 at
  L = 12 are about 0.25-0.6 B for 20-40 B tokens, so the map is 3-8 GB plus the existing 2 x 16 GB doorkeeper bitsets. Target 40 B unseen tokens. Use the same ngram1 machinery: doorkeeper, geometric runs, bucket-range merge, histogram
  threshold.
- **Staging:** keep the current stop/build at 0.95 progress and the 45 s reserve. The build is a single order, so it is
  faster than today's 362 + 410 + 17 s.
- **Compliance:** the table is count-derived stored data, under 1 GiB with all other non-parameter bytes. It is built
  in-run from shards 00000-06499 only. The gate is fitted in-run on rank-0 held-out training rows.

**Mixing rule.** q = (1-w)·p_model + w·onehot(cand) on a hit, and q = p_model otherwise.

- The gate is w = sigmoid(A[count bucket, mbin]), where mbin bins the model's own log2 p(cand) as
  > -1 / -1..-2 / -2..-4 / -4..-8 / < -8: 4 x 5 = 20 weights.
- The gate sees whether the model already believes the candidate. Fit A by LBFGS on the in-run slice, as
  `ngram_fit_weights` does now.
- Implementation as today: log_softmax + log(1-w) everywhere, and log((1-w)·p_c + w) at the candidate (one gather, one
  scatter). The chain over orders disappears.

**Expected gain.** -0.004 to -0.007 BPB at 20 B unseen tokens; about -0.005 to -0.009 if 40 B are counted with c >= 4. Today's store gives -0.0011. The CORE effect is expected to be small.

**Test plan.**

1. **(CPU, now)** Build the v2 table with `store_v2.py` from 20 B unseen tokens: 8-10 processes, about 1 h, about 20 GB
   RAM. Check the hit rate on shard 06499 against the simulation (hits 3.35%, right 3.13%) and the false-hit rate.
2. **(Device, when free; the main session decides)** Dump the 4 h checkpoint's per-token target NLL on 2 M tokens of
   shard 06499, the same positions as `exp1/main/test.npz`. Then re-run `exp1_analyze.py` / `exp1_followup.py` with the
   real p_m instead of the proxy. This replaces the l0/d bracket with an exact estimate for every design above. It is
   design selection only; nothing fitted there enters a run.
3. **(30-min probe)** In 1,800 s, 8 workers count about 14 B tokens, close to the 20 B design point (unlike v1 probes).
   - Configuration: R119_NGRAM v2 on the d22w/fp8x2ng base. Compare it with the same checkpoint scored with the gate
     forced off: two eval-public runs, as the ablation did.
   - Go: in-run fit gain at least 0.003 and val gain at least 0.0025. Kill: in-run fit gain below 0.0015.
4. **4 h:** only on a new order from the collaborator.

## 5. Eval-time mechanisms that need no stored data (prepare.py, read-only)

**Layout.** The official command is `eval-public --batch-size 1 --seq-len 1024 --eval-tokens 2097152`: 2,048 rows, a
single stream per rank, BOS-joined documents, rows of 1,025 tokens at stride 1,024. Rows cross document boundaries, and row
k+1 continues row k exactly. With batch size 1, each forward sees one row and nothing else. Scoring is trusted CE on
`model(x)`; y is never visible.

**Within-row cache** (a cache over the current document prefix): it can only see the current row. Repeats of a
(16-token context, next token) pair inside a row are 0.29% of positions, so the upper bound is about 0.001 and attention
already takes most of it. Not worth it.

**Cross-row context** (carry the previous row as extra context): measured on shard 06499, this is the one large lever.

| eval tokens on shard 06499 | share |
|---|---|
| belong to a document that began in an earlier row | 47% |
| lose at least 1,024 tokens of their document's context | 16.7% |
| sit in the first 128 positions of such a row | 11.3% |

From typical loss-vs-position curves the potential is about -0.01 to -0.02 BPB. But it needs state across forward calls,
and that breaks `causality_check`: its second call `model(x2)` would see the first call's tokens as a prefix. It reads as
exploiting the harness's row order. The model is also trained at SEQ_LEN 1024. **Do not pursue without a written AWS
ruling.**

## Files

All under `/mnt/frontier-data/autodata-analysis/research-20261031/`:

- `exp1_counts_bm.py` (counter; `exp1_counts.py` is the slower original)
- `exp1_analyze.py`, `exp1_followup.py`
- `exp1/main/{test,stream,unseen}.npz` (13 GB of raw counts)
- `exp1/main/{coverage,analysis,followup}.json`
- `exp1/main.log`, `exp1/analyze.log`, `exp1/followup.log`
- `store_v2.py` (prototype: hash, counter, table, lookup, gate)
- `token_bytes.npy`

The other files in this directory belong to other sessions.
