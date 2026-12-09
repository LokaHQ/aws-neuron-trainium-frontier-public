# Run 51: Matrix learning rate x0.75 on the bigram-table model

## Idea

Lower the Anvil (matrix) learning rate by 25%, from 0.04375 to 0.0328125. The rate was set on the 9-block model. With 16 blocks, each update moves the network function through almost twice as many orthogonalized matrix updates. [29-depth16-lr075](../29-depth16-lr075/report.md) tested the same rate on 26's source, but an early blow-up stopped it at update 304, so the hypothesis is still untested. 33's source starts cleanly; this probe keeps the update-20 loss gate in case the early instability returns on the new trajectory.

## Hypothesis

At 1800 s the change lowers BPB against [33-bigram-ve](../33-bigram-ve/report.md) `probe-1800-01` (BPB 0.821058, CORE 0.205378, 5,163 updates) without a CORE loss beyond noise. BPB is the probe's reliable signal: an identical repeat of 42's probe moved BPB by 0.0013 but CORE by 0.0068, so CORE effects need a four-hour run. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058 (33's probe);
- CORE at least 0.195378 (33 - 0.01, a guard: CORE moved 0.0068 between two identical runs of 42);
- loss at update 20 at most 7.5.

The composite estimate on the leaderboard fit of timestamp withheld, is reported but does not decide.

A pass is provisional: KEEP needs a four-hour confirmation.

## Changes

- MATRIX_LR = 0.0328125 (was 0.04375), plus a comment

Every Anvil group's learning rate (and so its decoupled weight decay step) is 0.75x 33's; the AdamW groups (embedding, head, value and bigram tables, scalars) are unchanged. Config, initialization, tables and plan are 33's, bitwise.

The CPU checks are in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01`: criterion failed (bpb). Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [training curve](artifacts/probe-1800-01-training.svg) and checksum-verified [transfer](artifacts/probe-1800-01-transfer.json) are exported. This section was written automatically when the probe was recorded.

- **Public BPB** — 51: **0.825616**; 33 `probe-1800-01`: 0.821058; Bound: below 0.821058
- **CORE** — 51: 0.199284; 33 `probe-1800-01`: 0.205378; Bound: at least 0.195378
- **Composite estimate** — 51: 0.9527; 33 `probe-1800-01`: 0.9085; Bound: reported only
- **Updates** — 51: 5,180; 33 `probe-1800-01`: 5,163; Bound: —
- **Median step** — 51: 0.34 s; 33 `probe-1800-01`: 0.34 s; Bound: —
- **Loss at update 20** — 51: 6.7303; 33 `probe-1800-01`: 6.7296; Bound: at most 7.5

Logged training loss (EMA) at matched updates. Schedules are time-based, so later rows compare different learning rates:

**Update:**

- **20** — 51: 6.7303; 33: 6.7296; Difference: +0.001
- **100** — 51: 4.1046; 33: 4.0998; Difference: +0.005
- **500** — 51: 3.2631; 33: 3.2405; Difference: +0.023
- **1000** — 51: 3.0791; 33: 3.0636; Difference: +0.015
- **2000** — 51: 2.8903; 33: 2.8836; Difference: +0.007
- **3000** — 51: 2.7945; 33: 2.7859; Difference: +0.009
- **4000** — 51: 2.6872; 33: 2.6768; Difference: +0.010

## Analysis

The lower matrix rate learns more slowly from the start. The loss is +0.005 at update 100, +0.023 at 500, +0.015 at 1000 and still +0.010 at 4000, against 33 at the same updates. Final BPB is +0.0046, beyond the 0.0013 noise. CORE moved by -0.0061, within its 0.0068 noise. The start was clean (6.7303 at update 20), so the early depth-16 instability that stopped [29-depth16-lr075](../29-depth16-lr075/report.md) did not recur. The 9-block rate is therefore not too high for 16 blocks.

## Conclusion

**Ledger decision:** `pending`.

Failed on BPB: a 0.75x matrix rate is worse than 33's. The rate stays at 0.04375.

## Next Ideas

- If the rate is tuned again, try 1.25x (0.0547). A faster rate may also raise the risk of the early blow-up, so keep the update-20 gate.
