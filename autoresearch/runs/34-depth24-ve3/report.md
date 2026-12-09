# Run 34: 24 blocks on the bigram-table model

## Idea

Prepare a deeper final 4-hour candidate. The 9-block model saturates at 4 hours, so capacity is the lever. At 1800 s, [27-depth24-fast](../27-depth24-fast/report.md) tied [26-depth16-fast](../26-depth16-fast/report.md) on BPB with 30% fewer updates, which means the deeper model learns more per token. Scaling-law projections give the deeper model about -0.004 to -0.0055 BPB at 4 hours.

This run applies 27's depth change to [33-bigram-ve](../33-bigram-ve/report.md), the probe parent. The collaborator session predeclared it as 35-depth24-ve3 on a 31-plus-head-kernel source. On date withheld the user removed that 34 and ordered this run renumbered to 34 and rebuilt on 33. The fused head backward is left out: in unscored captures on 33 it set off the early depth-16 divergence.

## Hypothesis

At 1800 s, the 24-block model roughly ties 33 on BPB. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 33 `probe-1800-01`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058;
- CORE at least 0.200378.

A narrow BPB miss with a sane CORE still counts as 4-hour evidence, as it did for 27. The probe also checks memory and early stability. A 4-hour run needs an explicit user order.

## Changes

- `DEPTH = 24` and `MUON_CHUNK_MAX_MULTIPLE = 4`: exactly the 40 changed lines that turned 26 into 27, applied to 33's source.
  - The owner chunks become 40 chunks of 6,291,456 elements, with two matrices per owner.
  - The value tables sit on layers 0-2 and 21-23, the bigram tables on layers 0-2, and exclusive self-attention on layers 21-23.
- The CPU checks in [local-checks.json](artifacts/local-checks.json) cover the following:
  - at 16 blocks, the source builds 33's model and 54-chunk plan bitwise;
  - at 24 blocks, the model has 486.5M parameters;
  - the checkpoint (1.95 GB) round-trips exactly.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`probe-1800-01` was launched on timestamp withheld by an earlier the user session. An earlier attempt, `preflight-failed-01`, stopped in preflight without device work. The probe completed training and both trusted scorers at time withheld, but it was not exported or recorded until date withheld. The date withheld the user session did that, after finding the scored attempt on the server.

**1800 s:**

- **Updates** — 34 (24 blocks): 3,717; 33 (control): 5,163
- **Step time (median)** — 34 (24 blocks): 0.48 s; 33 (control): 0.34 s
- **BPB** — 34 (24 blocks): 0.822520; 33 (control): 0.821058
- **CORE** — 34 (24 blocks): 0.195505; 33 (control): 0.205378

Both bounds fail: BPB is 0.0015 above 33, and CORE is 0.0099 below it, past the 0.005 allowance. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [transfer](artifacts/probe-1800-01-transfer.json) (44 files verified over SSM tunnels). Single seed 42.

![Training loss and sampled step time](artifacts/probe-1800-01-training.png)

## Analysis

This repeats [27-depth24-fast](../27-depth24-fast/report.md) on 33's tables: at 1800 s, 24 blocks do not recover their 1.41× step time. CommonsenseQA (0.077 centered, against 33's 0.238) accounts for about −0.007 of the CORE gap.

[42-width1536-fast](../42-width1536-fast/report.md) reaches BPB 0.814624 and CORE 0.203654 at 1800 s with 2,483 updates. Against this run, the larger model's gain comes from width and step time, not depth.

## Conclusion

**Ledger decision:** `pending`.

Criterion failed. 33 remains this run's control. Depth 24 at width 1024 is not pursued further.

## Next Ideas

None for depth alone; 42 is the size direction.
