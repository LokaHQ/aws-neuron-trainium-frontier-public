# Run 07: Auxiliary Adam every two batches

## Idea

Test idea 4 against accepted `06-norm-restore`. The [pinned source audit](artifacts/cadence-source-audit.json) records PR360's paired Adam cadence and summed gradients.

## Hypothesis

Fewer auxiliary Adam synchronization/update events may improve quality at fixed charged time enough to offset the altered learning trajectory. The [predeclared plan](artifacts/experiment-plan.json) owns numeric criteria, falsifier, tolerances, costs and horizon mapping.

## Changes

Matrix ANVIL updates and synchronization remain every batch. Retain auxiliary Adam local gradients across two batches, sum without dividing by two, then rank-average and update on odd zero-based steps. The event uses its current scheduled LR. Peak LRs, betas, epsilon and per-event decay are unchanged; bias correction counts Adam events. Fewer events alter cumulative decay and momentum horizon per token. Upstream period-four value/ngram updates and beta changes are excluded.

Keep the parent model/inference, full 64-rank LNC2, fresh seed 42, batch 16/rank, global 1048576 tokens/update, accumulation 1 and data order. All 6500 permitted shards were verified before training; reserved shards remain evaluation-only. EMA/global norm restoration remains fixed: 90% start, 2% budget half-life, period 10, 65% blend and 15s reserve. The 1800/14400s horizons retain paired Adam cadence and 20 matrix-step warmup (10 Adam events), fractional cooldown and EMA mapping. No extra startup or training update, and no terminal Adam flush.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh 1800s training and both trusted scorers completed. The ledger owns numerical measurements. [Attempt evidence](artifacts/probe-1800-01.json) verifies all 22 CORE tasks/full 91037 examples, source/checkpoint identity, consecutive optimizer boundaries and scoring costs. All outputs/checkpoint/source/support were copied locally with [size/SHA256 verification](artifacts/probe-1800-01-transfer.json).

## Analysis

[Log analysis](artifacts/probe-1800-01-analysis.json) and [matched comparison](artifacts/probe-1800-01-comparison.json) preserve both quality directions, curves, updates/tokens and costs. The run completed 7116 matrix updates, 3558 Adam events and 0 unapplied terminal batch. Both runs retain a 15s finalization reserve. Live training loss precedes terminal averaging/restoration.

Every 10-step log samples an even Adam-skip step. The reported sampled median dt does not represent full two-branch cadence latency. Aggregate charged throughput and actual completed updates/tokens describe fixed-budget progress; they do not establish equivalent-work speedup because Adam semantics differ. No separate both-branch device timing was captured.

[Canonical CPU checks](artifacts/local-checks.json) cover actual two-rank Gloo retained autograd sums, conditional large/small collectives, matrix updates every batch, exact skipped weights, reference Adam moments/bias counts, five matrix/two Adam/one pending batch and checkpoint causal/stateless behavior. Gloo AVG uses a SUM/world adapter. Independent device gradient/rank hashes and peak device memory remain unmeasured. Single-seed evidence has no repeated uncertainty interval or linear four-hour extrapolation.

![Auxiliary Adam cadence training loss and sampled step time](artifacts/probe-1800-01-training.png)

[Execution](artifacts/execution.json) and [checksum staging](artifacts/server-stage.json) preserve provenance. Server originals and immutable transferred metadata snapshots remain retained.

## Conclusion

**Ledger decision:** `pending`.

Retain 06-norm-restore; this candidate did not pass both quality directions. Probe status remains inconclusive, analysis stage probe, decision pending. Fresh 14400s validation and confirmed joint scoring are required for KEEP.

## Next Ideas

Sparse MUDD residual mixing is next, with separate architecture predeclaration and matched parent.
