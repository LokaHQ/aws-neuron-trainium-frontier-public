# Run 39: Hashed trigram tables on the bigram-table model

## Idea

Add longer-context lookup memory where it helps. [33-bigram-ve](../33-bigram-ve/report.md)'s two hashed-bigram value tables on layers 0-2 beat [31](../31-depth16-ve3/report.md) at 1800 s, and at four hours by 0.0022 BPB (0.776292 against 0.778463). Moving the same memory to the late layers hurt ([38](../38-bigram-late/report.md), +0.0036 BPB). Engram combines 2-gram and 3-gram heads at early layers. This run adds two hashed-trigram tables, indexed by (t-2, t-1, t), to the same sum on layers 0-2.

## Hypothesis

Trigram identity in the early layers lowers BPB at 1800 s by more than the cost of two more lookups and tables. That cost is estimated at about 5% fewer updates, as 33's two tables cost against 31. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 33 `probe-1800-01`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058;
- CORE at least 0.200378;
- loss at update 20 at most 7.5.

## Changes

- `TRIGRAM_TABLES = 2` adds two zero-initialized [32768, 1024] tables.
  - Table k is indexed by `(a_k * t + b_k * t[-1] + c_k * t[-2]) mod 32749`.
  - Positions 0 and 1 use the reserved rows 32767 and 32766.
  - The hash is causal, per-row and stateless.
- Their lookups join the bigram sum that 33 adds to the value embeddings of layers 0-2.
- The tables train in the value-table group, with the same full-row FP8 one-hot gradient kernel as 33's tables. There are now nine ZeRO tables of the same shape; the Muon plan is unchanged.
- The CPU checks in [local-checks.json](artifacts/local-checks.json) cover the following:
  - the int32 hash matches an int64 reference;
  - the hash depends only on positions p, p+1 and p+2;
  - every initial weight of 33 is bitwise unchanged, and the initial logits are bitwise 33's;
  - gradients reach exactly the hashed rows;
  - the checkpoint round-trips exactly.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`probe-1800-01` ran from time withheld to time withheld on date withheld with both trusted scorers. The [recorded result](artifacts/probe-1800-01.json) and [analysis](artifacts/probe-1800-01-analysis.json) are exported with verified checksums ([transfer](artifacts/probe-1800-01-transfer.json)). The [training figure](artifacts/probe-1800-01-training.svg) overlays 33.

- **Updates** — 39 (+ 2 trigram tables): 4,891; 33: 5,163
- **Loss at update 20** — 39 (+ 2 trigram tables): 6.7306; 33: 6.7296
- **Loss at update 3000** — 39 (+ 2 trigram tables): 2.7797; 33: 2.7859
- **Loss at update 4800** — 39 (+ 2 trigram tables): 2.6470; 33: 2.6484
- **BPB** — 39 (+ 2 trigram tables): 0.824093; 33: 0.821058
- **CORE** — 39 (+ 2 trigram tables): 0.199663; 33: 0.205378

## Analysis

The two extra tables cost 5.3% of the updates, about as 33's two tables cost against 31. At matched update counts the loss is lower by only 0.001-0.006, and part of that comes from the time-based schedule: 39 reaches each update later in its budget, at a lower learning rate. At 1800 s the trigram lookups do not pay for their cost, and both BPB and CORE fail.

Trigram rows are far sparser than bigram rows, so 32,768 hashed buckets per head learn little in 4.8B tokens. Whether a four-hour run (about 8 times the tokens) would turn this around is open; 33's bigram gain did grow from 1800 s to four hours.

## Conclusion

**Ledger decision:** `pending`.

Failed: 33 stays the probe parent. With [38](../38-bigram-late/report.md) also failing, early bigram tables are the lookup configuration to keep at this budget.

## Next Ideas

No additional follow-up experiment is recorded.
