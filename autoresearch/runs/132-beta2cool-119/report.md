# Run 132: AdamW beta2 raised in the cooldown, on the maxcore02 configuration

## Idea

[Run 119](../119-autodata-103/report.md)'s source `f0bf1ecf` under its maxcore02 configuration, with one optimizer switch from item A7 of the plan (`../../../reports/Experiment%20plan%20to%20Nov%204.md`; server reference, absent from this local snapshot): a larger AdamW beta2 during the LR cooldown only. Dremov et al. year withheld ([arXiv 2508.01483](https://arxiv.org/pdf/2508.01483)) found that this gives consistent gains (literature report (`../../../reports/BPB%20CORE%20and%20training%20practices.md`; server reference, absent from this local snapshot)).

## Hypothesis

Declared in [artifacts/experiment-plan.json](artifacts/experiment-plan.json). Attempt `probe-1800-beta2cool099-01` (`support/run_probe.sh beta2cool099 0.99`), against 119 `probe-1800-relaid-maxcore02-01` (2,091 updates, val BPB 0.811920, CORE 0.2246).

- **Pass:** val BPB ≤ 0.811120 at a similar update count, and CORE ≥ 0.2146 (probe CORE can only veto). On a pass: B3, the four-hour run. Otherwise: close A7.

Compliance is unchanged from runs 103 and 119: an optimizer hyperparameter only, no fitted values.

## Changes

### Implementation

[support/port132.py](support/port132.py) writes `train.py` from `train_v14.py` (`f0bf1ecf`) with one switch. `R132_COOL_BETA2` sets every AdamW group's beta2 to max(its own, value) once the agreed progress passes the cooldown entry (`progress > 1 - COOLDOWN_FRACTION`, the same test `lr_multiplier` uses). A group's beta2 is only raised, never lowered. At 0.99 the head moves from 0.96 to 0.99 and the scalar and aux groups from 0.95 to 0.99; the embedding and value-embedding groups stay at 0.995. The Muon/Anvil matrices and the hashed host-memory rows (which have their own row Adam) are not touched. Unset or empty, the optimizer behaves exactly like run 119's.

- **Packed optimizer (64 ranks).** The ZeRO-table AdamW and the replicated small-group AdamW run variants that read beta2 and 1 − beta2 from an fp32 device tensor, otherwise the parent's operations. The host writes that tensor once, at the boundary, so there is no mid-run recompile; the graphs compile at the first update.
- **Single-process `AnvilAdamW`.** The group states' beta2 is rewritten at the boundary.

Bias correction keeps the existing formula, 1 − beta2^t, with the beta2 in force and the global step. At the probe's boundary (about update 1,045), 1 − 0.99^t is 0.99996, so the step size does not jump.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Pending.

## Analysis

### Validation evidence

[support/check_132.py](support/check_132.py) passed on CPU through the device guard ([artifacts/local-checks.json](artifacts/local-checks.json)):

- the source is the port of the parent; the switch is parsed correctly; the beta2 call sits between `set_schedule` and `step`;
- both optimizers over a 12-update schedule crossing the boundary: unset, bitwise the parent at every update; at 0.99, bitwise the parent up to the boundary, then beta2 0.995/0.96/0.995 (tables) and 0.95/0.95 (small groups) become 0.995/0.99/0.995 and 0.99/0.99; every update matches a float64 AdamW reference to 4e-6 relative error (the same reference matches the parent at constant beta2); a 0.97 target leaves the 0.995 groups unchanged;
- the runner exports exactly the maxcore02 switches; prepare's submission check and ruff pass.

Not checked: the Neuron compile of the tensor-beta2 graphs. The train.log line `(132) cooldown beta2 on at update N` records the switch.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

## Conclusion

**Ledger decision:** `pending`.

Server preparation imported with original provenance; no device attempt recorded.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
