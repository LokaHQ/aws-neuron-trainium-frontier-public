# Run 72: Run 62 with structural text-quality filtering

## Idea

The user authorized creating run72 and directly submitting runs71 and72 on date withheld, while the training server is unavailable until the following day withheld. Use the best official parent, [run62](../62-data-select/report.md), and spend more of its training budget on structurally clean text. The [campaign review](artifacts/campaign-review-20261016.md) inventories every canonical experiment and compares the remaining candidates.

## Hypothesis

Removing malformed, repetitive and truncated documents improves general language learning enough to lower the official composite relative to run62. Lower training loss on a selected distribution is not proof of improved held-out BPB or capability. Run71 tests a harder length cut; run72 keeps run62's length thresholds and tests structural quality instead.

## Changes

- Run62 remains the exact model, optimizer, schedule, inference and stream-packing parent.
- Before its existing length/hash/repeat rule, apply run63's exact `_select_junk` helper: mean whitespace-word length 3–10, at least 80% of words containing a letter, at least two occurrences of its eight English stopwords, at most 30% of nonempty lines ending in ellipses, and at least 70% unique nonempty lines.
- Keep run62's minimum100 words, fixed BLAKE2b half-keep for100–249 words, and one delayed textbook-style repeat after50 tokenizer batches.
- Do not import run63's educational/commercial keyword score. No benchmark-specific patterns, CORE questions/answers, evaluation documents or external training data are used.
- All6,500 permitted shards remain eligible through the unchanged fixed reader. The only data change is participant-side selection in `train.py`, explicitly authorized by the user.
- Standalone submission uses the existing run62 packaging changes: batch16/global1,048,576, allocator and LNC2 settings, and frozen inference-only FP32. Training remains BF16. The [plan](artifacts/experiment-plan.json) pins source hashes,14400s,64ranks,seed42, costs, risks and the decision criterion.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

**Official `sub-dd5a4ab2` — SCORED**, checked date withheld. BPB **0.733579283**, CORE **0.274411956**: both regress versus original run62. The [timestamped result](artifacts/official-result-20261018-01.json) and portal detail supersede the preserved date withheld EXECUTING observation. The current-scale fitted composite is0.453088 versus run62’s0.415040; these are estimates, not separately published official composites.

**Historical date withheld submission `sub-dd5a4ab2`: QUEUED**, observed `date withheld`. [Receipt](artifacts/official-20261016-01.json) and submission confirmation preserve the exact uploaded package and portal acknowledgement. Official BPB and CORE are pending. The queue confirmation at `date withheld` shows both71 and72 QUEUED after organizer review.

The [synthetic CPU checks](artifacts/local-checks.json) pass: only the declared selector AST changes, exact run63 helper reuse, deterministic hash decisions, clean-text/repeat preservation, malformed-text rejection, empty selected batches and contiguous input/target packing. Selection took about0.0071s per128 synthetic documents on this Mac; this is not a real-corpus or full-loader throughput measurement.

The [submission preparation receipt](artifacts/official-20261016-01.json) records bitwise CPU training loss/gradient parity between canonical and packaged source, FP32 logits, causality, batch independence, state invariance, official worker metadata and static submission compliance. Its612.6s CORE timing reference is from the existing run46 checkpoint re-scored in run57, not a run72 device measurement.

No local device training, checkpoint, BPB or CORE score exists. Real-corpus retention and device throughput are unmeasured. Direct official submission is confirmed below.

## Analysis

The [leaderboard API context](artifacts/leaderboard-context-20261016.json) preserves the official baseline and leader parameter/checkpoint metadata used in the campaign comparison.

Run63's structural helper was previously exercised on real training data, but its retention result also included its different length and lexical rules. It cannot be reused as a measured run72 retention fraction. Run72 intentionally preserves the measured best parent's model and broad100/250-word gate, making it complementary to71's200/500 gate.

The English-prose checks can discard useful code, equations, dialogue or multilingual text. Duplicate-line counts are not semantic deduplication and can reject intentional repetition. Selection may increase CPU scans or worsen BPB on the unfiltered distribution. These risks are accepted for this direct-submission experiment; the official result shows a CORE regression versus original run62.

## Conclusion

**Ledger decision:** `pending`.

The official trial regressed on both metrics versus original run62. Do not promote the structural filter from this result. No local score or checkpoint handoff is inferred from organizer scores or CPU checks.

## Next Ideas

Use the official71/72 results to distinguish length selection from structural quality. When hardware returns, compare candidates at matched updates and against a common unfiltered validation slice. Do not stack additional keyword gates, architecture changes or new learning rates before learning from these trials.
