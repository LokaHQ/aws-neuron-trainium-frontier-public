# Run 52: Half batch: 512K tokens per update

## Idea

Halve the batch to 524,288 tokens per update (64 ranks x 8 sequences x 1024 tokens) for more updates in the same time. Halving it once already helped: on the 9-block model, [01-batch16](../01-batch16/report.md) went from 2M to 1M tokens and improved both BPB and CORE at 1800 s, while 2M on the 16-block model ([28-depth16-batch32](../28-depth16-batch32/report.md)) was worse. The cost is that the step's fixed work (optimizer, communication, launches) does not halve, so tokens per second fall. The probe measures the net.

## Hypothesis

At 1800 s the change lowers BPB against [33-bigram-ve](../33-bigram-ve/report.md) `probe-1800-01` (BPB 0.821058, CORE 0.205378, 5,163 updates) without a CORE loss beyond noise. BPB is the probe's reliable signal: an identical repeat of 42's probe moved BPB by 0.0013 but CORE by 0.0068, so CORE effects need a four-hour run. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058 (33's probe);
- CORE at least 0.195378 (33 - 0.01, a guard: CORE moved 0.0068 between two identical runs of 42);
- loss at update 20 at most 7.5.

The composite estimate on the leaderboard fit of timestamp withheld, is reported but does not decide.

A pass is provisional: KEEP needs a four-hour confirmation.

Before the probe, an unscored capture of about 100 updates at device batch 8 checks compilation, memory and the step time. Its failure also falsifies the hypothesis.

## Changes

- --device-batch-size 8 --global-batch-tokens 524288 in support/run_control.sh (33: 16 and 1048576)
- train.py, kernels, learning rates and step-based warmup/momentum schedules unchanged (warmup covers half the tokens)

Same source and learning rates as 33; each update averages half as many tokens, so gradient noise doubles. Every kernel shape halves in its token dimension (8,192 tokens per rank; the NKI tiles need multiples of 512), and the compact embedding vocabulary of 8,192 rows still holds every unique id of a batch.

The CPU checks are in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01`: criterion failed (bpb, core). Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [training curve](artifacts/probe-1800-01-training.svg) and checksum-verified [transfer](artifacts/probe-1800-01-transfer.json) are exported. This section was written automatically when the probe was recorded.

- **Public BPB** — 52: **0.828035**; 33 `probe-1800-01`: 0.821058; Bound: below 0.821058
- **CORE** — 52: 0.188872; 33 `probe-1800-01`: 0.205378; Bound: at least 0.195378
- **Composite estimate** — 52: 1.0134; 33 `probe-1800-01`: 0.9085; Bound: reported only
- **Updates** — 52: 8,156; 33 `probe-1800-01`: 5,163; Bound: —
- **Median step** — 52: 0.22 s; 33 `probe-1800-01`: 0.34 s; Bound: —
- **Loss at update 20** — 52: 6.8701; 33 `probe-1800-01`: 6.7296; Bound: at most 7.5

Logged training loss (EMA) at matched updates. Schedules are time-based, so later rows compare different learning rates:

**Update:**

- **20** — 52: 6.8701; 33: 6.7296; Difference: +0.141
- **100** — 52: 4.3423; 33: 4.0998; Difference: +0.242
- **500** — 52: 3.1878; 33: 3.2405; Difference: -0.053
- **1000** — 52: 3.2284; 33: 3.0636; Difference: +0.165
- **2000** — 52: 3.0679; 33: 2.8836; Difference: +0.184
- **3000** — 52: 2.8915; 33: 2.7859; Difference: +0.106
- **4000** — 52: 2.9257; 33: 2.6768; Difference: +0.249

## Analysis

Recorded automatically at date withheld; review pending.

## Conclusion

**Ledger decision:** `pending`.

Criterion failed (bpb, core). Probes are provisional: KEEP needs a fresh 14400 s run.

## Next Ideas

Pending evidence.
