# Run 06: Norm restoration after averaging

## Idea

Test idea 3 against completed `05-late-ema`. The [pinned source audit](artifacts/norm-source-audit.json) records PR360's global Frobenius norm target.

## Hypothesis

Restore the final iterate's scale while retaining the averaged direction to improve BPB without lowering CORE. The [predeclared plan](artifacts/experiment-plan.json) owns numeric criteria, falsifier, costs and horizon mapping. Because 05 failed selection, 06 must also dominate retained `01-batch16`.

## Changes

After the same selected embedding/output-head EMA blend, sum owned live/blended squared norms through one SUM allreduce of four FP32 scalars (16-byte payload), apply one global ratio per matrix, cast and use existing gathers. Zero blended norms stay zero. This is whole-matrix restoration, rather than independent shard restoration.

EMA starts at 90%, half-life 2% of budget, period 10 updates,65% blend and 15s finalization reserve match 05. First-real-step exact-copy priming covers new shapes within the existing five-boundary startup allowance; terminal costs are charged. Batch 16 per rank, 1,048,576 global tokens per update and accumulation 1, optimizer/model/inference/data remain unchanged. Full 64-rank LNC2, fresh seed 42 and all 6,500 readable permitted shards verified. Reserved shards remain evaluation-only. At 1,800/14,400s, EMA starts at 1,620/12,960s with 36/288s half-life. No automatic full queue.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh 1,800s training and both trusted scorers completed. The ledger owns numerical measurements. [Attempt evidence](artifacts/probe-1800-01.json) verifies all 22 CORE tasks and 91,037 examples, consecutive optimizer boundaries, sources, checkpoint size and scorer costs. All outputs/checkpoint/source/support are copied locally with [size/SHA256 verification](artifacts/probe-1800-01-transfer.json).

## Analysis

[Log analysis](artifacts/probe-1800-01-analysis.json) and [both matched comparisons](artifacts/probe-1800-01-comparison.json) preserve quality directions, curve windows, updates/tokens, throughput and costs. The matched 05 reserve is unchanged at 15s; retained 01 has a 5s reserve. The candidate completed 6,908 updates. Training loss describes the live model before terminal averaging/restoration and cannot establish transformed-checkpoint quality.

[Canonical CPU checks](artifacts/local-checks.json) cover actual two-rank Gloo/global unequal-shard energies, FP32 relative 2e-6/BF16 0.5% norm tolerances, zeros, exact-copy priming, unselected weights and exact checkpoint logits/causal stateless adapter. Neuron training exercised these paths, but independent device gradient/rank hashes, terminal norm ratios and peak device memory remain unmeasured. Single-seed evidence has no repeat uncertainty interval; no linear four-hour extrapolation or equivalent-work speedup claim.

![Norm restoration training loss and sampled step time](artifacts/probe-1800-01-training.png)

[Execution](artifacts/execution.json) and [checksum staging](artifacts/server-stage.json) preserve launch provenance. Original staged reserve metadata is retained in transfer snapshots; local metadata corrects the matched 05 reserve delta to 0s without changing execution. Server originals remain retained.

A fresh 600s run of the unchanged source (`probe-600-01`) is the matched control for the 600s throughput campaign. Both trusted scorers completed; the ledger's 600 slot owns the numbers ([record](artifacts/probe-600-01.json), [analysis](artifacts/probe-600-01-analysis.json), [transfer](artifacts/probe-600-01-transfer.json), 60 files verified). A separate unscored 40-update capture produced the [rank-0 profile breakdown](artifacts/profile-01-breakdown.txt) that motivated [17-comm-pack](../17-comm-pack/report.md). The profiling wrapper and control script are `support/profiled_train.py` and `support/run_probe_600.sh`.

## Conclusion

**Ledger decision:** `pending`.

Provisionally accept 06-norm-restore as the next learning parent: both matched 05 and retained 01 criteria passed. Probe status remains inconclusive, analysis stage probe, decision pending. Fresh 14,400s validation and confirmed joint scoring are required for KEEP.

## Next Ideas

Next is auxiliary Adam updates every two batches, with summed local gradients, separate 1,800s predeclaration and matched control.
