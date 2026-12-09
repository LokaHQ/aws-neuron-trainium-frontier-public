# Run 54: Longer late-EMA half-life: 5% of the budget

## Idea

Average the token embedding and output head over a longer window. The late EMA starts at 90% of the charged budget, samples every 10 updates and is blended 65% into the final checkpoint. Its half-life is 2% of the budget: 36 s at 1800 s and 288 s at 4 hours. A half-life of 5% weights the whole final 10% almost evenly. [05-late-ema](../05-late-ema/report.md) found the 2% EMA neutral at 1800 s on the 9-block model, so this probe has the weakest prior of the four. It tests whether more averaging moves CORE, which counts about 1.9 times as much as BPB on the current fit.

## Hypothesis

At 1800 s the change lowers BPB against [33-bigram-ve](../33-bigram-ve/report.md) `probe-1800-01` (BPB 0.821058, CORE 0.205378, 5,163 updates) without a CORE loss beyond noise. BPB is the probe's reliable signal: an identical repeat of 42's probe moved BPB by 0.0013 but CORE by 0.0068, so CORE effects need a four-hour run. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058 (33's probe);
- CORE at least 0.195378 (33 - 0.01, a guard: CORE moved 0.0068 between two identical runs of 42);
- loss at update 20 at most 7.5.

The composite estimate on the leaderboard fit of timestamp withheld, is reported but does not decide.

A pass is provisional: KEEP needs a four-hour confirmation.

## Changes

- LateGroupEMA half_life_fraction default = 0.05 (was 0.02)

The final checkpoint's token embedding and output head are 0.65 x an EMA with a 5% half-life plus 0.35 x the final iterate (33: 2% half-life). Training itself is 33's, bitwise: the EMA only changes the saved weights.

The CPU checks are in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01`: criterion passed. Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [training curve](artifacts/probe-1800-01-training.svg) and checksum-verified [transfer](artifacts/probe-1800-01-transfer.json) are exported. This section was written automatically when the probe was recorded.

- **Public BPB** — 54: **0.820843**; 33 `probe-1800-01`: 0.821058; Bound: below 0.821058
- **CORE** — 54: 0.205681; 33 `probe-1800-01`: 0.205378; Bound: at least 0.195378
- **Composite estimate** — 54: 0.9063; 33 `probe-1800-01`: 0.9085; Bound: reported only
- **Updates** — 54: 5,192; 33 `probe-1800-01`: 5,163; Bound: —
- **Median step** — 54: 0.34 s; 33 `probe-1800-01`: 0.34 s; Bound: —
- **Loss at update 20** — 54: 6.7296; 33 `probe-1800-01`: 6.7296; Bound: at most 7.5

Logged training loss (EMA) at matched updates. Schedules are time-based, so later rows compare different learning rates:

**Update:**

- **20** — 54: 6.7296; 33: 6.7296; Difference: +0.000
- **100** — 54: 4.0998; 33: 4.0998; Difference: +0.000
- **500** — 54: 3.2405; 33: 3.2405; Difference: +0.000
- **1000** — 54: 3.0636; 33: 3.0636; Difference: +0.000
- **2000** — 54: 2.8836; 33: 2.8836; Difference: +0.000
- **3000** — 54: 2.7872; 33: 2.7859; Difference: +0.001
- **4000** — 54: 2.6774; 33: 2.6768; Difference: +0.001

## Analysis

Recorded automatically at date withheld; review pending.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed. Probes are provisional: KEEP needs a fresh 14400 s run.

## Next Ideas

Pending evidence.
