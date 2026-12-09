# Run 02: Earlier learning-rate cooldown

## Idea

Test more time at reduced learning rates on the provisionally accepted half-batch parent. The matched control is `001-batch16/probe-1800-01`, with complete BPB, all 22 CORE tasks and a verified local handoff.

## Hypothesis

Earlier decay may improve fixed-time quality. The [predeclared plan](artifacts/experiment-plan.json) requires strictly lower BPB and no CORE decrease against the parent, with zero tolerance. The observed parent curve motivates this test but does not establish a causal mechanism. Seed 42 evidence is provisional; follow the [campaign protocol](../../AGENTS.md#run-protocol).

## Changes

Change only `COOLDOWN_FRACTION` from 0.50 to 0.75. The final 75% of charged training time uses the same quantized square-root cooldown: starts at 450s in the 1800s probe and 3600s in any 14400s validation, ends at the budget boundary. Floor 0.02, 32 levels and all peak learning rates stay fixed. Warmup 20 updates, momentum warmup 240 updates and the final 50-update momentum tail stay step-based. Batch 16/rank, global 1,048,576 tokens/update, accumulation1, model, kernels, precision and inference bytes match the parent. Use fresh seed 42, all 64 LNC2 ranks and all 6,500 permitted shards.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

The fresh 1800s attempt completed training and both trusted evaluations successfully. Both BPB and CORE worsened against the matched half-batch parent, failing the predeclared criterion. The ledger owns numeric scores. The [attempt record](artifacts/probe-1800-01.json) preserves checkpoint identity, exact corpus, source hashes and separate timing costs; all 22 CORE tasks and 91,037 examples were verified locally. [Staging evidence](artifacts/server-stage.json) and [local checks](artifacts/local-checks.json) preserve the launch and CPU contract.

## Analysis

The [matched comparison](artifacts/probe-1800-01-comparison.json) and [training analysis](artifacts/probe-1800-01-analysis.json) show nearly identical completed update counts and charged throughput, with a median sampled step near 260ms. Earlier decay failed to improve either final quality metric at this horizon. The sampled EMA curve cannot establish why; the outcome is consistent with reducing the learning rate before useful optimization completed, but this remains an interpretation.

![Sampled EMA loss and step time from preserved training output](artifacts/probe-1800-01-training.png)

All exported outputs, the checkpoint, executed sources and support files are retained locally with the verified [transfer receipt](artifacts/probe-1800-01-transfer.json). Server originals remain available. The local handoff is complete. No peak device memory, explicit gradient-finiteness audit or rank parameter hashes were measured. This is one seed42 standalone horizon without repeat uncertainty or full-budget validation. No official normalized score is inferred.

## Conclusion

**Ledger decision:** `pending`.

Do not stack this earlier-cooldown change. Retain `01-batch16` as the provisional learning parent. Ledger decision stays pending and status inconclusive at the probe stage; this result does not establish four-hour behavior.

## Next Ideas

Test a later cooldown against the retained half-batch parent: final25% of training time, starting1350s at1800s and10800s at14400s, with batch, peak LRs, warmup and floor fixed. The failed earlier-decay direction motivates this opposite test but does not guarantee improvement. Predeclare its criteria and cost before execution. Evidence-led NKI work follows learning experiments; fresh four-hour validation remains required for promotion.
