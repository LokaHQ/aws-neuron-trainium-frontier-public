# Run 28: 16 blocks at batch 32 on the fastest kernels

## Idea

[26-depth16-fast](../26-depth16-fast/report.md) is the strongest probe so far (1800s BPB 0.824763, CORE 0.199783). At four hours, the batch-32 [00-baseline](../00-baseline/report.md) control beat [24-head-bwd-fused](../24-head-bwd-fused/report.md)'s batch-16 run on both metrics despite 14% fewer tokens. The user chose 26 as the base and the baseline's 2,097,152-token batch, first as an 1800s probe comparable with 26.

## Hypothesis

Halving the updates per token spreads per-update optimizer and communication costs over twice the tokens. At 1800s the halved update count may offset that; this probe measures throughput and the short-budget quality cost against 26 before any four-hour decision. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- 26's source (23 kernels, 16 blocks, fp32 Muon-gradient reduce-scatter) plus 24's fused head backward, verified as an exact union of the two diffs against 23 by [the source check](support/check_source.py) ([result](artifacts/source-check.json)).
- Launch batch 2,097,152 tokens per update, as in 00-baseline; peak learning rates, warmup, momentum warmup and the fractional cooldown are unchanged (01-batch16 changed only the batch in the other direction).
- Unscored 21-update pre-checks: 32 sequences per rank ran out of device memory on the first update (2 GiB allocations failed; 16 blocks hold ~1.8x the 9-block baseline's activations). 16 sequences with two accumulation steps ran at 0.59–0.61 s per 2,097,152-token update (~3.5M tokens/s, 26: ~3.38M) using 13.75 GiB per rank, so the probe uses that shape ([plan](artifacts/experiment-plan.json)).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-1800-01` (device batch 16, two accumulation steps); the ledger owns the numbers. Against 26 `probe-1800-02`: 3,016 vs 5,727 updates of twice the size, 6.33B vs 6.01B tokens (+5.3%), BPB 0.827288 vs 0.824763 (+0.0025) and CORE 0.191459 vs 0.199783 (−0.0083). Both quality bounds fail.

![Training loss and sampled step time](artifacts/probe-1800-01-training.png)

## Analysis

Throughput rose from ~3.35M to ~3.54M tokens/s (0.59–0.60 s per 2M-token update): halving the optimizer and communication work per token pays for the second micro-step. At equal tokens the logged loss starts behind 26 (fewer updates) and is level from about 2B tokens, but at 1800s the 1M-token batch still ends ahead on both trusted metrics. This matches the expectation that small batches win short budgets; the four-hour trade-off, where 00-baseline's 2M batch beat 24's 1M batch, remains untested at 16 blocks. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [transfer](artifacts/probe-1800-01-transfer.json) (48 files verified) and the [plan](artifacts/experiment-plan.json) with both pre-check results. Single seed 42.

## Conclusion

**Ledger decision:** `reject`.

Reject at 1800s. The batch change is not adopted for short probes; a four-hour comparison is a separate user decision.

## Next Ideas

- 30: the same source at the 1M-token batch (26 plus 24's fused head backward) isolates the kernel gain at 16 blocks.
- Fit 32 sequences per device in one pass (CE gradient computed in the head forward, no stored logits) to remove the accumulation cost.
