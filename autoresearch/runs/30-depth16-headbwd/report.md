# Run 30: Fused head backward at 16 blocks

## Idea

[26-depth16-fast](../26-depth16-fast/report.md) and its successors were built on [23-proj-fused](../23-proj-fused/report.md), before [24-head-bwd-fused](../24-head-bwd-fused/report.md) fused the CE gradient with the head input-gradient GEMM (about −6 ms per update at 9 blocks). [28-depth16-batch32](../28-depth16-batch32/report.md) carried that kernel but also doubled the batch and lost at 1800s, so the kernel's own effect at 16 blocks is unmeasured.

## Hypothesis

At 26's batch the kernel gives about 2% more updates in 1800s with unchanged quality. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- `train.py` is byte-identical to 28's: 26's source plus 24's fused head backward ([28's source check](../28-depth16-batch32/artifacts/source-check.json)).
- Launch identical to 26: 16 sequences per rank, 1,048,576 tokens per update, no accumulation.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-1800-01`; the ledger owns the numbers. Against 26 `probe-1800-02`: 5,831 vs 5,727 updates (+1.8%), BPB 0.825171 vs 0.824763 (+0.0004) and CORE 0.190909 vs 0.199783 (−0.0089). Throughput and BPB pass; CORE misses the 0.005 allowance.

![Training loss and sampled step time](artifacts/probe-1800-01-training.png)

## Analysis

Steady state was 306.6 vs 313.1 ms per update (updates 50–1,880), in line with the kernel's −6 ms. Logged loss tracks 26 within rounding, as expected from 24's device check (dz and dW bitwise, dx at bf16 rounding). Two readings of the CORE drop remain open: 26's 0.1998 is the highest 16-block draw (25: 0.1745, 27: 0.1826, 28: 0.1915, 30: 0.1909), or the fused head backward costs CORE, since 24 (−0.0067 at 600s) and 30 both fell against their parents. A fresh re-run of 26 or a longer run would separate them. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [transfer](artifacts/probe-1800-01-transfer.json) (44 files verified). Single seed 42.

## Conclusion

**Ledger decision:** `reject`.

Reject under the predeclared criterion; 26 remains the reference 16-block source.

## Next Ideas

- Re-run 26 unchanged to measure its CORE draw, or validate 26 at 14400s.
