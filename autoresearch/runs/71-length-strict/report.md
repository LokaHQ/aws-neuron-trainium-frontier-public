# Run 71: Run 62 with a harder length cut

## Idea

[62-data-select](../62-data-select/report.md) is our best official entry (4th on the public leaderboard on date withheld), and its local loss ran visibly below 59's. Its selection rule is mostly a length cut. 71 keeps 62's rule and moves the thresholds up, so that more of the four-hour budget goes to long documents. Ordered by the collaborator on date withheld (~time withheld), shortly before the instance ended.

## Hypothesis

62's gain comes from training on longer, denser documents. Cutting harder keeps that gain growing, and official BPB on unfiltered held-out shards does not get worse by more than the CORE gain is worth. Risk: Medium. Official BPB includes short documents, and 71 trains on only 80% of 62's word share.

## Changes

- Documents under 200 whitespace words are skipped (62: 100).
- Documents of 200-499 words are kept when the first BLAKE2b byte of their UTF-8 text is below 128 (62: 100-249).
- 62's textbook repeat, model, optimizer, schedule, loader, inference (byte-identical) and launch are unchanged.
- CPU check on rank 0's real stream ([selection-check.json](artifacts/selection-check.json)): kept 54.7% of documents and 80.1% of words (62: 77.4% / 94.5%), repeated 62 textbook-style documents (1.1% of kept), deterministic, and took 0.021 s per rank batch in the loader against a 0.75 s device step.
- A CPU sweep of the same 10,240 documents: 150/400 keeps 88.1% of words, 200/500 keeps 80.1%, 250/600 keeps 68.1% and 300/800 keeps 60.8%. 200/500 was chosen as a clear step past 62 that still avoids the most extreme cut.
- `prepare.py check` passes with 46's launch command and 71's `train.py`/`inference.py`.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

Latest [date withheld official observation](artifacts/official-result-20261017-01.json): **sub-17f8c015 SCORED**, BPB **0.734812130**, CORE **0.273654455**. Both metrics are worse than the original run62 submission (BPB0.731585909 / CORE0.289873385). These are official held-out scores; local budget measurements and checkpoint-handoff status are unchanged.

**Historical date withheld submission `sub-17f8c015`: QUEUED**, observed `date withheld`. [Receipt](artifacts/official-20261016-01.json) and submission confirmation preserve the exact uploaded package and portal acknowledgement. Official BPB and CORE were pending at that snapshot; the date withheld result above supersedes it.

No device result is recorded in this checkout. On date withheld the user reported faster local loss decline and explicitly authorized direct official submission without another local device run. This observation is qualitative; no corresponding training trace or held-out score was supplied. train.py sha256 `040a4598994d030fb4ef3ce546488715d1d0ac3c0515cda5ccae433aa686cb7b`.

## Analysis

The [submission preparation receipt](artifacts/official-20261016-01.json) pins the actual run71 source and standalone package, with CPU training parity, FP32 inference and official worker-contract checks. The inherited `experiment-plan.json` is an older run62 plan with a different ID/hash; it remains preserved as historical evidence and is not used to construct this submission. The ledger description now correctly says200/500 words. The [campaign review](../72-clean-length/artifacts/campaign-review-20261016.md) explains the selection and comparison criteria. Official confirmation is recorded in Results.

The date withheld Mac handoff preserves 12 checksum-verified server files from commit `5cc265cc62e3`. This imports prepared sources and records, without launching training or assigning measured scores. Existing local report/evidence conflicts remain preserved; original server bytes are in the receipt’s immutable snapshot paths.

## Conclusion

**Ledger decision:** `pending`.

Submitted by the user's explicit order and now officially scored. The harder length cut is worse than original run62 on both BPB and CORE; this trial does not support adopting it. Local device scores remain unmeasured.

## Next Ideas

Pending evidence.
