# Run 50: Shorter cooldown: the final 25% of the budget

## Idea

Cool down over the final 25% of the charged budget instead of 50%. Run 33 spends half of every run decaying the learning rate, which was set on the 9-block model and never revisited at depth 16. There, at 1800 s, [03-cooldown25](../03-cooldown25/report.md) traded BPB +0.0028 for CORE +0.0046 against [01-batch16](../01-batch16/report.md). On the leaderboard fit of date withheld (time withheld) that is a composite gain (1.0806 against 1.0970). Longer runs usually need a smaller cooldown fraction, so a shorter cooldown that holds up at 1800 s should help more at 4 hours.

## Hypothesis

At 1800 s the change lowers BPB against [33-bigram-ve](../33-bigram-ve/report.md) `probe-1800-01` (BPB 0.821058, CORE 0.205378, 5,163 updates) without a CORE loss beyond noise. BPB is the probe's reliable signal: an identical repeat of 42's probe moved BPB by 0.0013 but CORE by 0.0068, so CORE effects need a four-hour run. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058 (33's probe);
- CORE at least 0.195378 (33 - 0.01, a guard: CORE moved 0.0068 between two identical runs of 42);
- loss at update 20 at most 7.5.

The composite estimate on the leaderboard fit of timestamp withheld, is reported but does not decide.

A pass is provisional: KEEP needs a four-hour confirmation.

## Changes

- COOLDOWN_FRACTION = 0.25 (was 0.50), plus a comment

lr_multiplier stays 1.0 until 75% of the charged budget (33: 50%), then follows the same quantized 1 - sqrt(t) shape to the 0.02 floor over the final 25%. The Anvil momentum tail and the late EMA are unchanged. Config, initialization, tables and plan are 33's, bitwise.

The CPU checks are in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01`: criterion failed (bpb). Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [training curve](artifacts/probe-1800-01-training.svg) and checksum-verified [transfer](artifacts/probe-1800-01-transfer.json) are exported. This section was written automatically when the probe was recorded.

- **Public BPB** — 50: **0.823459**; 33 `probe-1800-01`: 0.821058; Bound: below 0.821058
- **CORE** — 50: 0.203935; 33 `probe-1800-01`: 0.205378; Bound: at least 0.195378
- **Composite estimate** — 50: 0.9226; 33 `probe-1800-01`: 0.9085; Bound: reported only
- **Updates** — 50: 5,181; 33 `probe-1800-01`: 5,163; Bound: —
- **Median step** — 50: 0.34 s; 33 `probe-1800-01`: 0.34 s; Bound: —
- **Loss at update 20** — 50: 6.7296; 33 `probe-1800-01`: 6.7296; Bound: at most 7.5

Logged training loss (EMA) at matched updates. Schedules are time-based, so later rows compare different learning rates:

**Update:**

- **20** — 50: 6.7296; 33: 6.7296; Difference: +0.000
- **100** — 50: 4.0998; 33: 4.0998; Difference: +0.000
- **500** — 50: 3.2405; 33: 3.2405; Difference: +0.000
- **1000** — 50: 3.0636; 33: 3.0636; Difference: +0.000
- **2000** — 50: 2.8836; 33: 2.8836; Difference: +0.000
- **3000** — 50: 2.8331; 33: 2.7859; Difference: +0.047
- **4000** — 50: 2.7539; 33: 2.6768; Difference: +0.077

## Analysis

The run is 33's, bitwise, until the cooldown begins. Losses match exactly through update 2000, because training is deterministic at matched updates and both runs are still at the full rate. 33 starts cooling at 50% of the budget, about update 2,600. This run keeps the full rate until 75%, so at updates 3000 and 4000 its loss is still 0.047 and 0.077 higher. The shorter cooldown over the final quarter does not recover the gap: final BPB is +0.0024. That is beyond the run-to-run noise measured on 42's repeat (BPB 0.0013). CORE moved by -0.0014, within its noise (0.0068). On the 9-block model, [03-cooldown25](../03-cooldown25/report.md) also lost BPB (+0.0028), but gained CORE there.

## Conclusion

**Ledger decision:** `pending`.

Failed on BPB. At 1800 s on the 16-block model, a 25% cooldown is worse than 33's 50%, so it is not carried forward. Whether a shorter cooldown pays at 14400 s is still untested; the probe gives no reason to try it.

## Next Ideas

- Leave the cooldown at 50%.
- The probe cannot decide the four-hour optimum. That needs a four-hour pair, which is too expensive for the remaining time.
