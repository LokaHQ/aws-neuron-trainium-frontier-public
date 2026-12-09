# Run 23: Fused head-merge and attention out-projection

## Idea

Improvement-table item #3, on parent [20-kernel-trim](../20-kernel-trim/report.md). On the six non-XSA layers, the attention output passes through a merge kernel and a compiled projection in each direction, with a launch between them.

## Hypothesis

Standalone kernels predict about −3 ms per update. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- `proj_pm_fwd` and `proj_pm_bwd` gather and scatter the partition-major attention layout directly and run the GEMMs on TensorE with resident weights.
- bf16 out-projection weights join the hoisted per-forward prep call.
- XSA layers are unchanged.
- The [local checks](artifacts/local-checks.json) also record the measured rejections of this round: add-norm folded into the MLP kernels, and an FP8 weight-gradient GEMM.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-600-01`; the ledger owns the numbers. Against 20: 2,851 vs 2,820 updates (+1.1%), BPB 0.869302 vs 0.869436 (−0.0001), CORE 0.162513 vs 0.161056 (+0.0015).

![Training loss and sampled step time](artifacts/probe-600-01-training.png)

## Analysis

Losses track 20 to within rounding, as expected for kernels that match production to bf16 rounding. Steady state is about 1.3 ms per update faster than 20 (sampled windows 206.5 vs 207.8 ms over updates 50–820), below the ~3 ms standalone estimate: the removed launches overlapped other work more than assumed. [Record](artifacts/probe-600-01.json), [analysis](artifacts/probe-600-01-analysis.json) and [transfer](artifacts/probe-600-01-transfer.json) (41 files verified). Single seed 42. An earlier launch of this source under the provisional id `24-proj-fused` was stopped during compilation at the user's request and its outputs deleted before any training step.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed (the user also counts small throughput gains); 23 is the campaign parent. Ledger decision stays pending until four-hour validation.

## Next Ideas

[24-head-bwd-fused](../24-head-bwd-fused/report.md): CE gradient and head input-gradient GEMM in one NKI kernel.
