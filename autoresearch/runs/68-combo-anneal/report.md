# Run 68: 64 + 66 + 67 combined

## Idea

The bold option: stack the three low-risk ideas (64's longer cooldown, 66's 4-gram heads, 67's data annealing) in one submission. If each helps on its own, the stack is the best single shot; if one hurts, the separate submissions show which.

Blind candidate (the collaborator's order, date withheld): the instance ends before any device run, so this is a code-only official submission without a local probe. Parent: [46-hostmem-rows67m](../46-hostmem-rows67m/report.md), official BPB 0.733447, CORE 0.286725.

## Hypothesis

The combination lowers the official composite against 46 by more than any one change. The [plan](artifacts/experiment-plan.json) predeclares the decision: KEEP-worthy only if the official composite is below 46's official composite in the same leaderboard snapshot. Risk: Low to medium: the union of 64, 66 and 67's risks; stacked untested changes cannot be attributed.

## Changes

- 64's `COOLDOWN_FRACTION` 0.70.
- 66's two 4-gram host-memory heads.
- 67's cooldown-only selection, starting at progress 0.3 to match the earlier cooldown.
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
