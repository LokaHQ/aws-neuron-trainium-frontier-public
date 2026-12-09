# Run 20: Compact embedding gradients and hoisted FP8 preps

## Idea

User-directed kernel and throughput round on [19-head-fused](../19-head-fused/report.md) (step ~0.21 s; target below that). Standalone profiles of every production NKI kernel ([local checks](artifacts/local-checks.json)) show most kernels near their engine bounds. `embedding_bwd8` is the exception: it takes 4.1 ms per table with TensorE, ScalarE and software-DGE DMA all saturated. It runs a full 32768-row one-hot GEMM and re-reads and re-quantizes the whole gradient for each vocab group, while a rank batch holds only 3,001–4,472 unique ids. Separately, 18 per-layer FP8 weight-prep launches repeat work that only changes at the optimizer step.

## Hypothesis

About −6 ms/step with bitwise-identical gradients. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- The loader thread maps each batch onto an 8192-row compact vocabulary: unique ids padded with non-occurring ids, plus the inverse map. The unchanged FP8 one-hot kernel runs at vocab 8192, and a compiled `index_copy` restores the dense gradient. Batches with more than 8192 unique ids fall back to the full kernel.
- All layers' FP8 weight copies and scales are computed in one compiled call per training forward.
- Two ideas were rejected by measurement this round: an NKI bf16 wgrad GEMM (not faster than the compiled one) and collective/compute overlap on a side stream (no concurrency on this runtime).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-600-01`; the ledger owns the numbers. Against 19: 2,820 vs 2,740 updates (+2.9%), BPB 0.869436 vs 0.870514 (−0.0011), CORE 0.161056 vs 0.159150 (+0.0019). This is the best 600s result so far.

![Training loss and sampled step time](artifacts/probe-600-01-training.png)

## Analysis

The profile capture's losses match 19 exactly, as expected for bitwise-identical gradients. Steady state is ~0.20 s per update vs 0.21 s, consistent with the standalone estimate (−5 ms embedding, −1 ms prep launches). [Record](artifacts/probe-600-01.json), [analysis](artifacts/probe-600-01-analysis.json) and [transfer](artifacts/probe-600-01-transfer.json) (41 files verified). Single seed 42.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed; 20 is the campaign parent. Ledger decision stays pending until four-hour validation.

## Next Ideas

[21-host-pipeline](../21-host-pipeline/report.md) (windowed host synchronisation), then [22-bf16-live](../22-bf16-live/report.md).
