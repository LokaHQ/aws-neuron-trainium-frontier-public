# Run 10: Token-dependent value-embedding gates

## Idea

Test idea7 against selected `06-norm-restore`. The [pinned source audit](artifacts/value-gate-source-audit.json) follows Violetto section2.3/Table1, residual-only12-channel gates. Later PR360 six residual plus six VE channels and MUDD bundle are excluded; no complete upstream recipe parity.

## Hypothesis

Token-dependent value-embedding strength improves fixed-budget quality. Require BPB strictly below0.8412059308205347 and CORE at least0.18274235237076927 at1800s; the [plan](artifacts/experiment-plan.json) owns falsifier/cost/tolerances/horizon mapping.

## Changes

Add bias-free zero-initialized Wgate[H,12] at existing VE sites0/8,192 parameters total. Read the first12 channels of already-normalized attention input; compute2sigmoid inFP32, multiply VE inFP32 and cast to its original dtype. Existing mixture stays `lambda0 * projectedV + lambda1 * (gate * VE)`, keeping tables/projections/scalar lambdas/sites unchanged. Initial gate1 preserves parent weights/RNG/logits/common gradients.

A small torch-compiled gate/multiply island precedes unchanged fusedQKV/VE; CPU evaluation applies the same logical gate once. DedicatedAdam LR0.0019/betas0.9,0.99/epsilon1e-10/WD0 at parent cadence; old groups/model/data/batch16/global1048576/accum1 and64LNC2/freshseed42 remain unchanged. Keep50%cooldown/20-stepwarmup/15sreserve and EMA/globalnorm;1800/14400 EMAstart1620/12960s,halflife36/288s. Actual shapes run in first5real optimizer boundaries, unchanged startup cap/excess, no synthetic updates. Retain06 fixed-strength XSA; failed10 learned XSA is excluded.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh1800s training and both trusted scorers completed. The ledger owns measurements. [Attempt evidence](artifacts/probe-1800-01.json) verifies all22CORE tasks/full91037examples, source/checkpoint/budget/size and scorer timings. All outputs/checkpoint/source/support copied locally with [size/SHA256 verification](artifacts/probe-1800-01-transfer.json).

## Analysis

[Log analysis](artifacts/probe-1800-01-analysis.json) and [matched comparison](artifacts/probe-1800-01-comparison.json) retain both quality directions, curve windows, optimizer updates/tokens and aggregate charged throughput. Candidate completed6742updates. Both controls reserve15s for finalization. Live loss precedes terminalEMA/norm restoration; no linear full-horizon extrapolation or equivalent-work speedup claim. [Learned gate weights](artifacts/probe-1800-01-learned-gates.json) retain192 finite parameters in the final checkpoint; actual2sigmoid coefficients depend on token residuals. This is not independent cross-rank agreement.

[Canonical CPU checks](artifacts/local-checks.json) retain analytic/shared-gradient/checkpoint/causal/stateless evidence. Real full64-rank training completed, but explicit device-gradient/rank-hash/peak-memory evidence remains unmeasured. Gate output0.5MiB/site/rank is an estimate; no equivalent-work speedup claim.

![Value-gate training loss and sampled step time](artifacts/probe-1800-01-training.png)

[Execution](artifacts/execution.json) and [checksum staging](artifacts/server-stage.json) preserve provenance. Server originals and immutable transfer metadata snapshots retained.

## Conclusion

**Ledger decision:** `pending`.

Retain06-norm-restore; value gates did not pass both quality directions. Probe remains inconclusive/probe/pending; fresh14400s plus confirmed jointscore required forKEEP.

## Next Ideas

Idea8 isolated architectural U-skip gates,prefix12, after bothscorers/verifiedhandoff/parentselection. Finish before timestamp withheld.
