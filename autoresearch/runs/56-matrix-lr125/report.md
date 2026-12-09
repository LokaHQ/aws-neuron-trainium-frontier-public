# Run 56: Matrix learning rate x1.25 on the bigram-table model

## Idea

Raise the Anvil (matrix) learning rate by 25%, from 0.04375 to 0.0546875. [51-matrix-lr075](../51-matrix-lr075/report.md) lowered it by 25% and learned more slowly from the first updates (loss +0.005 at update 100, +0.023 at 500; final BPB +0.0046). So 33's rate is not too high for 16 blocks, and the optimum may lie above it. A faster rate can also make the early depth-16 instability more likely, so the update-20 gate stays.

## Hypothesis

At 1800 s the change lowers BPB against [33-bigram-ve](../33-bigram-ve/report.md) `probe-1800-01` (BPB 0.821058, CORE 0.205378, 5,163 updates) without a CORE loss beyond noise. BPB is the probe's reliable signal: an identical repeat of 42's probe moved BPB by 0.0013 but CORE by 0.0068, so CORE effects need a four-hour run. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058 (33's probe);
- CORE at least 0.195378 (33 - 0.01, a guard: CORE moved 0.0068 between two identical runs of 42);
- loss at update 20 at most 7.5.

The composite estimate on the leaderboard fit of timestamp withheld, is reported but does not decide.

A pass is provisional: KEEP needs a four-hour confirmation.

## Changes

- MATRIX_LR = 0.0546875 (was 0.04375), plus a comment

Every Anvil group's learning rate (and so its decoupled weight decay step) is 1.25x 33's; the AdamW groups (embedding, head, value and bigram tables, scalars) are unchanged. Config, initialization, tables and plan are 33's, bitwise.

The CPU checks are in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01`: criterion passed. Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [training curve](artifacts/probe-1800-01-training.svg) and checksum-verified [transfer](artifacts/probe-1800-01-transfer.json) are exported. This section was written automatically when the probe was recorded.

- **Public BPB** — 56: **0.820755**; 33 `probe-1800-01`: 0.821058; Bound: below 0.821058
- **CORE** — 56: 0.205779; 33 `probe-1800-01`: 0.205378; Bound: at least 0.195378
- **Composite estimate** — 56: 0.9055; 33 `probe-1800-01`: 0.9085; Bound: reported only
- **Updates** — 56: 5,188; 33 `probe-1800-01`: 5,163; Bound: —
- **Median step** — 56: 0.34 s; 33 `probe-1800-01`: 0.34 s; Bound: —
- **Loss at update 20** — 56: 6.7446; 33 `probe-1800-01`: 6.7296; Bound: at most 7.5

Logged training loss (EMA) at matched updates. Schedules are time-based, so later rows compare different learning rates:

**Update:**

- **20** — 56: 6.7446; 33: 6.7296; Difference: +0.015
- **100** — 56: 4.0946; 33: 4.0998; Difference: -0.005
- **500** — 56: 3.2583; 33: 3.2405; Difference: +0.018
- **1000** — 56: 3.0771; 33: 3.0636; Difference: +0.014
- **2000** — 56: 2.8912; 33: 2.8836; Difference: +0.008
- **3000** — 56: 2.7965; 33: 2.7859; Difference: +0.011
- **4000** — 56: 2.6818; 33: 2.6768; Difference: +0.005

## Analysis

Recorded automatically at date withheld; review pending.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed. Probes are provisional: KEEP needs a fresh 14400 s run.

## Next Ideas

Pending evidence.
