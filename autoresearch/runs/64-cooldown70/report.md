# Run 64: 46 with a 70% cooldown

## Idea

The only cooldown evidence is 50-cooldown25: shortening the 1 - sqrt cooldown from 50% to 25% of the budget lost 0.0024 BPB on 33's 1800 s probe. The trend points the other way: a longer anneal. At four hours the host memory keeps learning while the rate decays, and the late EMA (from 90%) samples a lower-rate tail.

Blind candidate (the collaborator's order, date withheld): the instance ends before any device run, so this is a code-only official submission without a local probe. Parent: [46-hostmem-rows67m](../46-hostmem-rows67m/report.md), official BPB 0.733447, CORE 0.286725.

## Hypothesis

A 70% cooldown lowers official BPB against 46 with CORE at least equal. The [plan](artifacts/experiment-plan.json) predeclares the decision: KEEP-worthy only if the official composite is below 46's official composite in the same leaderboard snapshot. Risk: Low: one schedule constant, no new code path. Too long a cooldown can undertrain at the high rate.

## Changes

- `COOLDOWN_FRACTION` 0.70 (46: 0.50). The 1 - sqrt shape, its 32 levels and the 0.02 floor are unchanged; only the window starts earlier (progress 0.3 instead of 0.5).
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
