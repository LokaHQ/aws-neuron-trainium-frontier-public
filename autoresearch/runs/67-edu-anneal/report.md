# Run 67: 46 with 63's quality selection during the cooldown only

## Idea

Data annealing: train on the natural mix, then shift to higher-quality text while the rate decays. The model keeps 46's coverage of the unfiltered distribution that official BPB measures, and spends the anneal, where most of the final quality is set, on explanatory text that should help CORE (worth about 1.6 times BPB in the composite). 62 and 63 select for the whole run; their official scores are pending.

Blind candidate (the collaborator's order, date withheld): the instance ends before any device run, so this is a code-only official submission without a local probe. Parent: [46-hostmem-rows67m](../46-hostmem-rows67m/report.md), official BPB 0.733447, CORE 0.286725.

## Hypothesis

Selecting only during the cooldown raises official CORE against 46 with at most a small BPB cost, lowering the composite. The [plan](artifacts/experiment-plan.json) predeclares the decision: KEEP-worthy only if the official composite is below 46's official composite in the same leaderboard snapshot. Risk: Low to medium: the selection code ran only on CPU; 62's loader hook, which this uses, runs on the device.

## Changes

- 63-edu-filter's selection block, ported onto 46 (46 -> this base is exactly 59 -> 63's diff, checked).
- The selection runs only once the rank-agreed training progress reaches 0.5. The training loop publishes `synced_progress` in a module-level dict that the loader thread reads; before 0.5 every document passes through, as in 46.
- Everything else is 46's source, including the 2% late-EMA half-life.
- Inference, run control and launch are 46's (same 251-character launch command).
- CPU checks in [local-checks.json](artifacts/local-checks.json): source equals the declared edits, configuration and optimizer groups, the changed mechanism, and `prepare.py check`.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Not run.

## Analysis

Pending execution.

The date withheld Mac handoff preserves 12 checksum-verified server files from commit `5cc265cc62e3`. This imports prepared sources and records, without launching training or assigning measured scores. Existing local report/evidence conflicts remain preserved; original server bytes are in the receipt’s immutable snapshot paths.

## Conclusion

**Ledger decision:** `pending`.

Pending execution.

## Next Ideas

Pending evidence.
