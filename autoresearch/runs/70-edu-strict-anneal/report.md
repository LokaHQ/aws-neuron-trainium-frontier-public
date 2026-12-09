# Run 70: 46 with a strict quality cut during the cooldown

## Idea

Informed by Dwarkesh Patel and Jerry Han, 'Pretraining progress is mostly data' (year withheld): at up to 1e19 FLOPs, data improvements gave 12.0x compute efficiency against 3.7x from model changes, small models gain most from quality, and aggressive filtering hurts mainly when it forces repeated epochs. 46 is in that regime (about 0.76B dense parameters x 19B tokens, ~9e19 FLOPs) and reads only ~5% of ClimbMix, so a strict cut repeats nothing. Annealing on the highest-quality slice keeps 46's coverage of the unfiltered distribution for the first half, then spends the whole anneal on the top third: a stronger version of 67, which drops only ~9% of words.

Blind candidate (the collaborator's order, date withheld): the instance ends before any device run, so this is a code-only official submission without a local probe. Parent: [46-hostmem-rows67m](../46-hostmem-rows67m/report.md), official BPB 0.733447, CORE 0.286725.

## Hypothesis

A strict cut during the cooldown raises official CORE more than 67's mild one, at a small BPB cost, lowering the composite against 46. The [plan](artifacts/experiment-plan.json) predeclares the decision: KEEP-worthy only if the official composite is below 46's official composite in the same leaderboard snapshot. Risk: Low to medium: the strict loader cost applies only in the cooldown; same CPU-only selection code as 67.

## Changes

- 67's cooldown-only selection (from progress 0.5).
- Strict cut: keep only junk-free documents with a score of at least 3 (`SELECT_MIN_SCORE`) once selection is on.
- Everything else is 46's source.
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
