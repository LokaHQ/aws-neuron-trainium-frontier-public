# Overnight : shiv-style memory screens and the four-hour choice

this is the night's record: what was run (all 1800 s probes or shorter screens, no four-hour run, no submission, no push), what it showed, and what I recommend for the four-hour run. Raw evidence is in each run's report and `artifacts/`.

## What the leaderboard numbers say about shiv (inference, not disclosure)

Both shiv entries (37.15B and 77.15B parameters) carry the same 3.368 GB over one byte per parameter, which fits about 1.12B fp32 dense parameters plus about 36B and then about 76B one-byte sparse parameters. The +40B step moved shiv by about −0.022 BPB and +0.028 CORE. Compared with Eldrun (1.08B, 0.7435 / 0.2856), shiv's earlier entry (0.715 / 0.283) gained about 0.03 BPB with CORE level. Nothing about shiv's method is public (the leaderboard API exposes only scores, sizes and timestamps).

## Results

Run numbers are the numbering after the renumbering of date withheld (mapping and the removed runs (`renumbering-2026-10-14.md`; local artifact)). The matched-update loss gaps below are deterministic: the repeat of 42 ([probe-1800-03](../../42-width1536-fast/report.md)) matched its first run at every logged step to four decimals until the time-based cooldown diverged. Final BPB and CORE can still move with the time-based schedule (the repeat ran 0.73 s per update against 0.71 s).

| Run | What it is | Result | Verdict |
|---|---|---|---|
| [46](../../46-hostmem-rows67m/report.md) | 42 backbone, 35.16B host memory (67.1M rows per head) | BPB 0.819078, CORE 0.192110, 2,121 updates | fails vs 42; rows help (−0.004 BPB vs 43) |
| [47](../../47-hostmem-gated/report.md) | 46 + context-gated projected residual after block 2 | BPB 0.814397, CORE 0.182221 | BPB passes, CORE fails |
| [48](../../48-narrow-hostmem67m/report.md) | 40's narrow fast model + 67.1M rows (34.76B) | BPB 0.815232, CORE 0.198566, 4,403 updates | fails both bounds |
| [42 repeat](../../42-width1536-fast/report.md) | exact repeat of 42's 1800 s probe | BPB 0.815947, CORE 0.196884, 2,418 updates | noise calibration |

Screens without a score (removed date withheld, kept here as text): head orders 2,2,3,3,4,4,5,5 gave −0.002 loss against 46 (no effect); memory learning rate ×0.5 was +0.014 worse and ×2 level; host-update speed screens (huge pages, chunk 4096, two CPU threads, chunk 512) all failed to beat 0.38 s per update, and huge pages cut startup by 76 s; 22 blocks of 1536 do not fit at device batch 16 and at batch 8 × 2 were level then 0.068 worse than 42 at 0.88 s per update; width 1792 (1.02B) returned a NaN loss in the first update.

Leaderboard composite proxy (2.76207341·BPB − 5.18899072·CORE − 0.29366085, lower is better; refit snapshot date withheld), 1800 s probes: 31 0.8956, 40 0.8984, 42 0.8996, 33 0.9085, 48 0.9277, 46 0.9718, 47 1.0102, 43 1.0205.

## What I conclude

1. **No memory variant beat the memory-free 42 or the narrow 31 on the composite at 1800 s.** BPB reached 42's level (47: 0.8144, 48: 0.8152, 42: 0.8146) but never beat it.
2. **The memory family gives a small real effect.** At matched updates 16× more rows lowered the training loss by 0.011–0.018, and the gate by a further 0.010, but only about half of a loss gap transfers to held-out BPB.
3. **None of this reproduces shiv's effect size** (−0.03 BPB for 36B, then −0.022 per +40B). Our memory gives −0.001 to −0.004 BPB per 16× in rows. Either shiv's memory is a different mechanism, or it is the same kind of table at a much longer horizon, or it is a table the rules treat as out of bounds (see below).
4. **CORE weighs 1.88× BPB.** 0.001 CORE is worth 0.0019 BPB, so a BPB-only gain that costs CORE loses on the composite.
5. **Dense scale is the biggest lever we have measured against.** 31 and 33 gained about −0.044 BPB and +0.042 CORE from 1800 s to four hours. A wide dense model such as 42 is under-trained at 1800 s (2.6B tokens) and should gain more.

## A question for you about the rules

The leader's one byte per parameter matches an `uint8`-counter table (a hashed n-gram count table accumulated during training) at least as well as it matches a gradient-trained fp8 table. The repo's reading of the rules excludes precomputed count tables and corpus indexes. A table accumulated online from the training stream and stored as parameters is a gray case. I did not build one. If you want that reading tested, it needs your decision and, ideally, the organizers' answer.

## How much of this is noise

An exact repeat of 42's probe (same source, same command) matches the first run at every logged step until the time-based cooldown schedules diverge, and then ends 65 updates (2.6%) earlier because it ran 0.73 s per update instead of 0.71 s. Its scores moved: BPB 0.814624 → 0.815947, CORE 0.203654 → 0.196884, composite proxy 0.8996 → 0.9384. So differences below about 0.0015 BPB, 0.007 CORE or 0.04 composite between two single 1800 s probes are not distinguishable. By that standard 31, 33, 40, 42 and 48 are indistinguishable on the composite; 43, 46 and 47 (0.97–1.02) are worse than that group. Matched-update training-loss gaps are deterministic, so the memory effects on the loss are real for this seed, but about half of a loss gap carries over to held-out BPB.

## Recommendation for the four-hour run

Nothing tonight found a recipe that beats the memory-free 42 or 31 at 1800 s, and nothing tonight approaches shiv (0.693 / 0.312). A dense backbone larger than 42 does not run yet (22 blocks do not fit at device batch 16 and are no better per update at batch 8; width 1792 returns NaN). The four-hour candidates that are ready and validated are:

1. **[42-width1536-fast](../../42-width1536-fast/report.md)**, the wide dense model with no memory. Best-supported by the scaling argument: it is under-trained at 1800 s (2.6B tokens) and should gain more from four hours than the narrow models (31 and 33 gained about −0.044 BPB and +0.042 CORE). My rough estimate is a local BPB near 0.76 and a CORE of 0.26–0.28, which would put it near rank 3–4 (composite about 0.4 against our current 0.56). This is an estimate from a scaling law with loose constants, not a measurement. Command: `bash autoresearch/runs/42-width1536-fast/support/run_control.sh 14400`.
2. **[48-narrow-hostmem67m](../../48-narrow-hostmem67m/report.md)**, the narrow fast model with the 34.4B table. It is the closest thing we have to shiv's structure and the one that tests whether tables gain from eight times more tokens per row. Expected local BPB about 0.77 and CORE about 0.25. Command: `bash autoresearch/runs/48-narrow-hostmem67m/support/run_control.sh 14400` (writes a 70 GB checkpoint; 354 GB of disk are free).
3. A third slot for the better of the two plus one change, or [47-hostmem-gated](../../47-hostmem-gated/report.md) (wide plus memory plus gate; BPB level with 42 at 1800 s).

Each run is about 4.7 hours including startup, finalization and both scorers, and each produces a submittable checkpoint. From a time withheld start, the first ends near time withheld, the second near time withheld and a third near time withheld; the reservation ends date withheld, with a last useful launch at about time withheld that day.