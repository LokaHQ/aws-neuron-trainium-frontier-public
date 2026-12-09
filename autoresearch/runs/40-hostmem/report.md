# Run 40: Host-memory hashed n-gram tables

## Idea

Scale learned lookup memory far beyond what fits on the device. [33-bigram-ve](../33-bigram-ve/report.md)'s two hashed-bigram tables (67M parameters) gave our best four-hour result: BPB 0.776292 and CORE 0.251347, beating [31](../31-depth16-ve3/report.md). The rules allow unlimited learned parameters, including large memory tables, and the leaderboard leaders have 0.78B-37B parameters against our 0.40B. Every rank currently holds a full copy of each device table, so only about 9 GiB of tables fit per rank.

This run keeps an Engram-style memory in host RAM shared by the 64 training processes. It has 8 hashed tables, 4 bigram heads and 4 trigram heads, each 4,194,304 × 64. That is 2.15B lookup parameters beside the 0.40B model. The 512-wide concatenated memory fills the first 512 value-embedding dimensions of layers 0-2, on top of 33's bigram sum.

## Hypothesis

At 1800 s the memory lowers BPB by more than its host pipeline costs. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 33 `probe-1800-01`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058;
- CORE at least 0.200378;
- loss at update 20 at most 7.5.

A failure of the device smoke test also falsifies it.

## Changes

- **Host tables.** Rows are hashed on the CPU in int64: multiplier tuples mod the prime 4,194,301. Rows 4,194,303 and 4,194,302 are reserved for positions without enough history. The tables live in a per-attempt /dev/shm directory, 24 GB including the optimizer state. The device model holds none of them.
- **Lookups.** At publish time, each rank gathers its next batch's rows from a bf16 copy of the masters and sends them to the device as one [B, T, 512] input. Zeros pad it to the model width, and it is added to the value embedding of layers 0-2.
- **Updates.** After each step, every rank writes its rows and gradients to shared exchange slots. Owners of contiguous row ranges sum the contributions in rank order, divide by the world size, and apply Adam to the touched rows only. The settings are lr 0.1624 × the schedule multiplier, betas 0.8/0.995, eps 1e-10, fp32 masters and bf16 moments.
- **Ordering.** Gloo barriers make the pipeline deterministic with two-step staleness: the gather for batch t sees exactly the updates through step t-3. Each update therefore has about one step of wall time.
- **Checkpoint and scoring.** The checkpoint stores the tables as bf16 parameters `hostmem.{k}.weight`: 4.3 GB of tables in a 5.9 GB checkpoint, with 23 KB of non-parameter bytes. Scoring rebuilds them as embedding modules and computes the same hashes on the CPU. `inference.py` is unchanged.
- **CPU checks.** The checks in [local-checks.json](artifacts/local-checks.json) cover the following:
  - with the memory disabled, the run is bitwise 33;
  - the training and scoring paths agree bitwise;
  - with 4 gloo ranks, the masters and moments equal a single-process reference bitwise, two runs are identical, and staleness controls differ;
  - an end-to-end 2-rank run completes;
  - a full-size save and load round trip gives exact logits.
- **Optimizer tolerance.** One tolerance was set after seeing a result: the float64 Adam comparison allows 2⁻⁷ of max |w| because of the bf16 moments.
- **Table width.** 64 values per row (first built at 128).
- **Expected cost.** The previous revision's [timing](artifacts/timing-previous-revision.json) measured 287-362 ms per update job with 64 ranks.
  - The first device smoke test (unscored, 300 updates) measured 0.4425 s per update against 33's 0.3480 s. The single-threaded Adam apply took about 315 ms per step, because torchrun starts workers with 1 CPU thread.
  - The same capture showed a loss 0.031 below 33 at update 290 (3.3384 against 3.3695).
  - A second capture with three CPU threads per rank was slower still, 0.5105 s per update: 64 ranks × 3 threads oversubscribe the 192 vCPUs. That version is reverted to 1 thread.
  - Halving the row width to 64 halves the per-update host traffic.
  - The exchange check's reference is now computed single-threaded, because `index_add_` over duplicate keys with several threads made it flaky.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01` passed its criterion. Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json) and [training curve](artifacts/probe-1800-01-training.svg) are exported, with a checksum-verified [transfer](artifacts/probe-1800-01-transfer.json).

- **Public BPB** — 40: **0.816748**; 33 `probe-1800-01`: 0.821058
- **CORE** — 40: 0.205028; 33 `probe-1800-01`: 0.205378
- **Updates** — 40: 4,582; 33 `probe-1800-01`: 5,163
- **Median step** — 40: 0.38 s; 33 `probe-1800-01`: 0.34 s
- **Loss at update 20** — 40: 6.7302; 33 `probe-1800-01`: 6.7296

Logged training loss (EMA) at matched updates. Both runs are at the full rate until update 2000:

**Update:**

- **100** — 40: 4.0739; 33: 4.0998; Difference: -0.026
- **500** — 40: 3.2161; 33: 3.2405; Difference: -0.024
- **1000** — 40: 3.0312; 33: 3.0636; Difference: -0.032
- **2000** — 40: 2.8531; 33: 2.8836; Difference: -0.031

The host pipeline on rank 0, averaged over the logged updates 98-1798, took:

- 102 ms to aggregate;
- 177 ms to apply Adam;
- 184 ms to gather one batch;
- about 320 ms busy at most on any owner.

Each step left about 23 ms of waiting. Each owner updated about 71,400 rows per step. The 5.9 GB checkpoint passed the size contract and scored normally: CORE took 280 s.

## Analysis

The memory lowers the training loss by about 0.03 at matched updates. That gap holds through the full-rate phase. It costs 11% of the updates, because the host Adam work (about 280 ms of single-threaded CPU per step on each rank) barely fits behind the device step. The net is BPB -0.0043. CORE is flat at -0.0003: the large per-task changes, such as commonsense_qa -0.19 and boolq +0.18 centered, are within the noise of single tasks at this scale.

A four-hour run should favour the memory more than the probe. At 0.38 s per update, it would get about 37,500 updates against 33's 41,682. Late in training, 11% fewer updates cost less loss than at 1800 s. The hashed tables also see each n-gram more often as the run goes on. Both effects are expectations, not measurements.

## Conclusion

**Ledger decision:** `pending`.

Passed: BPB 0.816748 is below 0.821058, CORE 0.205028 is at least 0.200378, and the loss at update 20 is 6.7302. On the leaderboard fit, the probe estimates at composite 0.8969, against 0.9080 for 33's probe and 0.8892 for 31's. 31's probe estimates better because of its higher CORE (0.208543), but 33 beat 31 at four hours on both metrics. Probes are provisional: KEEP requires a fresh 14400 s run. `full-14400-01` was selected under the collaborator's delegation of date withheld and is prepared in the [plan](artifacts/experiment-plan.json).

## Next Ideas

- Run `full-14400-01`.
- Add the memory to [42-width1536-fast](../42-width1536-fast/report.md)'s 19 × 1536 model. Its 0.71 s step gives the host pipeline twice the time, so the memory should cost almost no updates there.
- Cut the host cost on the 16-block model: update the tables every second step, or use bigram heads only.
- Add larger tables or 4-gram heads once the pipeline has headroom. /dev/shm uses 24 GB of 1,000 GB.
