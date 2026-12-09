# Run 08: Sparse MUDD residual mixing

## Idea

Test idea 5 against selected `06-norm-restore`. The [source audit](artifacts/mudd-source-audit.json) pins Violetto section 2.4/Table 1 and PR259. This is an isolated single-stream adaptation, not complete upstream recipe parity.

## Hypothesis

Input-dependent reuse of early residual states may improve sample efficiency enough to offset added routing work at fixed charged time. The [predeclared plan](artifacts/experiment-plan.json) owns strict lower BPB/no CORE decrease, numeric thresholds, falsifier, tolerances, costs and horizon mapping.

## Changes

At zero-based block inputs 4 and 8 in the nine-block model, one shared 32-wide GELU router reads the RMS-normalized current residual. Site-specific second projections emit three coefficients mixing x0, midpoint block inputs 2/4 and current residual. The mixture precedes existing U-skip addition and unchanged block-scale/attention/MLP paths. Separate attention/residual mixtures, V corrections and architectural gates are excluded.

Zero second weights and current-only bias preserve initial CPU logits, shared gradients and parent initialization/RNG. Dedicated Adam uses peak LR 0.0019, betas (0.9,0.95), epsilon 1e-10 and zero decay at the selected parent's cadence. All other optimizer groups, model dimensions, inference adapter bytes, full64-rank LNC2/fresh seed42, batch16/global1048576/accum1, full6500 corpus/data order, EMA/globalnorm,15s reserve and50% cooldown remain fixed. Router architecture/peak LR and20-step warmup stay fixed at both horizons; EMA/cooldown remain fractional. No automatic full queue.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh1800s training and both trusted scorers completed. The ledger owns measurements. [Attempt evidence](artifacts/probe-1800-01.json) verifies22CORE tasks/full91037examples, source/checkpoint/budget/size and scorer timings. All outputs/checkpoint/source/support were copied locally with [size/SHA256 verification](artifacts/probe-1800-01-transfer.json).

## Analysis

[Log analysis](artifacts/probe-1800-01-analysis.json) and [matched comparison](artifacts/probe-1800-01-comparison.json) preserve both quality directions, curve windows, optimizer updates/tokens and aggregate charged throughput. Both runs use15s finalization reserve. Candidate completed 5999 updates. Live training loss precedes terminal EMA/norm restoration. The candidate has added router work and lower fixed-budget update progress; no equivalent-work kernel speedup claim.

[Canonical CPU checks](artifacts/local-checks.json) verify initial shared weights/RNG/logits, common gradients, learned-router checkpoint, two-rankGloo/referenceAdam and causal/stateless behavior. Extra32966parameters/up to64MiB BF16tap lifetimes were planning estimates; measured peak device memory, explicit gradients/rank hashes remain missing. Single seed42; no linear four-hour extrapolation. Server originals and immutable metadata snapshots retained.

![Sparse MUDD training loss and sampled step time](artifacts/probe-1800-01-training.png)

[Execution](artifacts/execution.json) and [checksum staging](artifacts/server-stage.json) retain provenance.

## Conclusion

**Ledger decision:** `pending`.

Retain 06-norm-restore; sparse mixing did not pass both quality directions. Probe status stays inconclusive, analysis stage probe, decision pending. Fresh14400s plus confirmed jointscore required forKEEP.

## Next Ideas

Learnable XSA strength is next in the ordered queue.
