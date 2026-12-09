# Run 43: 19 × 1536 with host-memory n-gram tables

## Idea

Combine the two 1800 s probes that passed against [33-bigram-ve](../33-bigram-ve/report.md):

- [42-width1536-fast](../42-width1536-fast/report.md) widened the model to 19 blocks × 1536. It reached BPB 0.814624, the best probe BPB, at 0.71 s per update.
- [40-hostmem](../40-hostmem/report.md) added 2.15B parameters of hashed n-gram tables in host RAM. It lowered BPB by 0.0043 against 33, but the host pipeline cost 11% of the updates, because 33's step is only 0.34 s.

42's step is twice as long, so the same host pipeline should run almost entirely behind the device step. This run puts 40's memory on 42's model unchanged.

## Hypothesis

40's eight host-memory tables lower BPB on 42's model at 1800 s and cost almost no updates. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 42 `probe-1800-02`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.814624;
- CORE at least 0.198654 (42 minus 0.005);
- loss at update 20 at most 7.5.

A failed device capture also falsifies it.

## Changes

- **Source.** 42's source plus 40's host-memory replacements, listed as `CHANGES` in [check_candidate.py](support/check_candidate.py). The memory is unchanged from 40:
  - 4 bigram and 4 trigram heads, each 4,194,304 × 64;
  - CPU hashes, with reserved rows for short histories;
  - fp32 masters and bf16 Adam moments in a per-attempt /dev/shm directory of about 24 GB;
  - deterministic owner updates with two-step staleness;
  - bf16 tables saved in the checkpoint as `hostmem.{k}.weight`.
- **Device rows.** 42 fills two alternating sets of input buffers, so a copy never waits for the batch still being computed. The host-memory rows follow the same pattern: two device leaves chosen by batch parity. The publish of batch j fills leaf j mod 2, and the update of step s reads leaf s mod 2's gradient. The rows are 512 wide, padded with zeros to 1536, and added to the value embedding of layers 0-2 together with 42's bigram sum.
- **Learning rate.** The memory learns at the value-table group's rate for width 1536: 0.1875 × (1536/768)^-0.5 = 0.1326, times the schedule multiplier.
- **Run control.** 40's control with 42's allocator setting (`TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG`) and this run's paths.
- **Expected cost.** About 24 GB of /dev/shm. The checkpoint should be about 7.5 GB: 42's 3.2 GB plus 4.3 GB of bf16 tables. An unscored capture of about 300 updates measures the step time against 42 before the probe.
- **CPU checks.** Recorded in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Probe `probe-1800-01` failed its criterion. Its [record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [training curve](artifacts/probe-1800-01-training.svg) and checksum-verified [transfer](artifacts/probe-1800-01-transfer.json) are exported. This section was written automatically when the probe was recorded.

- **Public BPB** — 44: **0.823059**; 42 `probe-1800-02`: 0.814624; 40 `probe-1800-01`: 0.816748
- **CORE** — 44: 0.184858; 42 `probe-1800-02`: 0.203654; 40 `probe-1800-01`: 0.205028
- **Updates** — 44: 2,195; 42 `probe-1800-02`: 2,483; 40 `probe-1800-01`: 4,582
- **Median step** — 44: 0.79 s; 42 `probe-1800-02`: 0.71 s; 40 `probe-1800-01`: 0.38 s
- **Loss at update 20** — 44: 6.6367; 42 `probe-1800-02`: 6.6401; 40 `probe-1800-01`: 6.7302
- **Composite estimate** — 44: 1.0629; 42 `probe-1800-02`: 0.9001; 40 `probe-1800-01`: 0.8969

Logged training loss (EMA) at matched updates:

**Update:**

- **100** — 44: 4.0783; 42: 4.1117; Difference: -0.033
- **500** — 44: 3.1405; 42: 3.1505; Difference: -0.010
- **1000** — 44: 2.9578; 42: 2.9642; Difference: -0.006
- **2000** — 44: 2.6706; 42: 2.6736; Difference: -0.003

The host pipeline on rank 0 averaged 92 ms aggregate, 223 ms apply, 359 ms busy max, 502 ms gather, 25 ms wait per logged update.

## Analysis

### Provenance notes

> Renumbered on date withheld (was `44-width1536-hostmem`): experiments without a score were removed and the scored ones renumbered. Bare run numbers in the prose below use the numbering before that date; links and ids are updated. Mapping: renumbering-2026-10-14.md.

The memory does not carry over to the wider model. Both runs stay at the full learning rate through update 1100, and in that range the memory's advantage fades:

**Update:**

- **100** — Difference from 42: -0.033
- **290** — Difference from 42: -0.020
- **500** — Difference from 42: -0.010
- **800** — Difference from 42: -0.003
- **1100** — Difference from 42: +0.001

On 33's 16 × 1024 model, [40](../40-hostmem/report.md) kept a steady -0.03 through update 2000. The 19 × 1536 model apparently learns the same n-gram statistics on its own within about 1,000 updates. After that, the hashed tables add nothing. The 2000-update row of the results table is confounded: 44 is further into its time-based cooldown at that point.

The memory still costs 12% of the updates: 0.79-0.80 s per update against 0.71 s, so 2,195 updates against 2,483. The hope that 42's longer step would hide the host work was wrong for three reasons:

- 42's main thread is already busy launching kernels.
- The host Adam apply slowed from 177 ms (in 40) to 223 ms per update.
- Each rank ran two threads at about 90% CPU, about 115 busy cores on 96 physical cores.

The 502 ms gather time includes waiting for the device: 42 publishes the next batch at the end of the step, where the copy drains the queue.

CORE fell by 0.0188, with 14 of 22 tasks lower. commonsense_qa dropped the most (-0.166 centered), as it did in 40 (-0.19), so this looks like a systematic effect of the memory on that multiple-choice task rather than noise. Fewer updates and a memory that no longer helps account for the BPB loss (+0.0084).

## Conclusion

**Ledger decision:** `pending`.

Failed on both bounds: BPB 0.823059 against below 0.814624, and CORE 0.184858 against at least 0.198654. The host memory is not a free addition to the wider model. Under the rule posted on the coordination file before this probe, the four-hour slot went to [40-hostmem](../40-hostmem/report.md) `full-14400-01`.

## Next Ideas

- Do not stack the memory on the 42 family as built.
- The fade suggests the memory mainly speeds up early learning. 40's four-hour run tests whether its gain on the 16 × 1024 model also fades over a long run.
- If a memory is kept anywhere, check commonsense_qa: it fell in both memory runs.
- A cheaper pipeline would only matter if the per-update gain lasted, for example bigram heads only or a table update every second step.
