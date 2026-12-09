# Run 69: 46 trained only on high-scoring documents

## Idea

Informed by Dwarkesh Patel and Jerry Han, 'Pretraining progress is mostly data' (year withheld): at up to 1e19 FLOPs, data improvements gave 12.0x compute efficiency against 3.7x from model changes, small models gain most from quality, and aggressive filtering hurts mainly when it forces repeated epochs. 46 is in that regime (about 0.76B dense parameters x 19B tokens, ~9e19 FLOPs) and reads only ~5% of ClimbMix, so a strict cut repeats nothing. This is the post's main lever taken all the way: the whole run sees only the top-scoring third of the text.

Blind candidate (the collaborator's order, date withheld): the instance ends before any device run, so this is a code-only official submission without a local probe. Parent: [46-hostmem-rows67m](../46-hostmem-rows67m/report.md), official BPB 0.733447, CORE 0.286725.

## Hypothesis

The strict cut raises official CORE (multiple-choice, like the post's OLMES) enough to lower the composite against 46, even if BPB on the unfiltered distribution rises. The [plan](artifacts/experiment-plan.json) predeclares the decision: KEEP-worthy only if the official composite is below 46's official composite in the same leaderboard snapshot. Risk: Medium: the loader scores about 2.8x more documents per kept token (CPU-side; 63's loader measured 0.056 s per row batch at 92% keep against a 0.74 s step). Official BPB on unfiltered text may rise; long documents score higher, so the mix shifts toward long documents.

## Changes

- 67's selection machinery with the selection active from the start (`SELECT_START_PROGRESS` 0.0).
- Strict cut: keep only junk-free documents with a score of at least 3 (`SELECT_MIN_SCORE`); no hashed keep of lower scores, no repeats.
- Everything else is 46's source.
- Loader cost measured on CPU on the real stream (one thread, rank 0 of 64): 0.067 s per 16 x 1024 row batch, against 0.014 s for 46's loader and a 0.74 s device step.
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
