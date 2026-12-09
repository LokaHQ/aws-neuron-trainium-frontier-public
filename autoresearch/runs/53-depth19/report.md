# Run 53: 19 blocks on the bigram-table model

## Idea

Explore model size along depth. Going from 9 to 16 blocks gave the biggest four-hour gain of the campaign, and the bigger models improved more from 1800 s to 14400 s (BPB -0.044 against -0.034 at 9 blocks). 24 blocks ([34-depth24-ve3](../34-depth24-ve3/report.md)) was too slow at 1800 s (0.47 s per update) and lost CORE. 19 blocks is the deepest 1024-wide model that keeps one Muon matrix per owner chunk (exactly 64 chunks), so the optimizer stays balanced across ranks. It adds 19% of the non-table parameters at about 18% more step time.

## Hypothesis

At 1800 s the change lowers BPB against [33-bigram-ve](../33-bigram-ve/report.md) `probe-1800-01` (BPB 0.821058, CORE 0.205378, 5,163 updates) without a CORE loss beyond noise. BPB is the probe's reliable signal: an identical repeat of 42's probe moved BPB by 0.0013 but CORE by 0.0068, so CORE effects need a four-hour run. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058 (33's probe);
- CORE at least 0.195378 (33 - 0.01, a guard: CORE moved 0.0068 between two identical runs of 42);
- loss at update 20 at most 7.5.

The composite estimate on the leaderboard fit of timestamp withheld, is reported but does not decide.

A pass is provisional: KEEP needs a four-hour confirmation.

## Changes

- DEPTH = 19 (was 16), plus a comment: 3 more blocks, U-net skip pairs 9 (was 7), value embeddings on layers 0-2 and 16-18

Every block is 33's; the U-net pairs and the shared value-embedding layers follow the depth. Initialization draws three more blocks from the RNG, so weights differ from 33's after block 15 in draw order. The packed Muon plan has 64 owner chunks of 3,145,728 elements (33: 54). Expected step about 0.40 s (33: 0.34 s) and about 20 GiB per core (33: 18 GiB).

The CPU checks are in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01`: criterion failed (bpb, core). Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [training curve](artifacts/probe-1800-01-training.svg) and checksum-verified [transfer](artifacts/probe-1800-01-transfer.json) are exported. This section was written automatically when the probe was recorded.

- **Public BPB** — 53: **0.824299**; 33 `probe-1800-01`: 0.821058; Bound: below 0.821058
- **CORE** — 53: 0.187863; 33 `probe-1800-01`: 0.205378; Bound: at least 0.195378
- **Composite estimate** — 53: 1.0083; 33 `probe-1800-01`: 0.9085; Bound: reported only
- **Updates** — 53: 4,616; 33 `probe-1800-01`: 5,163; Bound: —
- **Median step** — 53: 0.38 s; 33 `probe-1800-01`: 0.34 s; Bound: —
- **Loss at update 20** — 53: 6.7681; 33 `probe-1800-01`: 6.7296; Bound: at most 7.5

Logged training loss (EMA) at matched updates. Schedules are time-based, so later rows compare different learning rates:

**Update:**

- **20** — 53: 6.7681; 33: 6.7296; Difference: +0.038
- **100** — 53: 4.0961; 33: 4.0998; Difference: -0.004
- **500** — 53: 3.2513; 33: 3.2405; Difference: +0.011
- **1000** — 53: 3.0694; 33: 3.0636; Difference: +0.006
- **2000** — 53: 2.8809; 33: 2.8836; Difference: -0.003
- **3000** — 53: 2.7662; 33: 2.7859; Difference: -0.020
- **4000** — 53: 2.6584; 33: 2.6768; Difference: -0.018

## Analysis

Recorded automatically at date withheld; review pending.

## Conclusion

**Ledger decision:** `pending`.

Criterion failed (bpb, core). Probes are provisional: KEEP needs a fresh 14400 s run.

## Next Ideas

Pending evidence.
