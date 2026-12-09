# Run 141: Sub-38a38700 with WEIGHT_DECAY x0.75 (blind one-constant variant)

## Idea

Import the server-prepared experiment and preserve its source, packages and reported results. Parent: [119-autodata-103](../119-autodata-103/report.md).

On date withheld the collaborator ordered ("Go along with everything!") one-constant blind variants of the team's board entry `sub-38a38700` (maxcore-04: official BPB 0.720008, CORE 0.341636, composite 0.112922, rank 4/10; [board](../119-autodata-103/artifacts/leaderboard-20261031-01.json)). This one changes the matrix weight decay: `WEIGHT_DECAY` 0.0299 → 0.022425 (×0.75). Evidence for the step: a milder step than run 128's x0.5 (sub-ef8024d5 on maxcore02: BPB -0.0023), which diverged when stacked with MATRIX_LR x0.75 on maxcore-04 (run 137, sub-dfabca33: NaN).

## Hypothesis

The original hypothesis, declared criteria, compliance and CPU evidence are retained below. This handoff authorizes no execution or submission.

## Changes

### Implementation

- [train.py](train.py) is run 119's v16 source `7cd4167d` (sub-38a38700's canonical source) with one switch, `R141_WD_MULT`, written by [port141.py](support/port141.py). Unset, it is v16 bit for bit. [inference.py](inference.py) is run 103's.
- [package_141.py](support/package_141.py) changes exactly the one constant line of sub-38a38700's uploaded train.py, using run 119's `package_variant.build_edits`.

### Package

[submission-20261031-04.zip](artifacts/submission-20261031-04.zip) ([receipt](artifacts/queue-package-20261031-04.json)). The collaborator submitted it on date withheld as `sub-69569500` ([record](artifacts/official-submission-20261031-04.json)); official result pending.

Decision rule: against sub-38a38700's portal BPB, ≥ 0.0008 lower is positive, ≥ 0.0008 higher is negative, and anything between is inconclusive. A CORE change below ~0.012 is within single-run noise; the board composite is reported alongside.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

No completed local device attempt was recovered for this experiment. Official results, if present in the receipts below, are shown separately by the graph. Reported portal observations retain their original provenance; this handoff did not access the portal.

- [official-submission-20261031-04.json](artifacts/official-submission-20261031-04.json)

## Analysis

### CPU validation

All passed ([receipt](artifacts/local-checks-submission-20261031-04.json)):
- the base is the submitted package;
- the diff is exactly the declared line;
- this run's train.py, frozen with maxcore-04's switches and its switch line replaced by the constant, equals the variant byte for byte;
- the frozen line evaluates to 0.022425;
- inference.py is run 103's;
- the upload settings each occur once;
- prepare's submission check passes.

### Rules compliance

The training text, model, stored data and inference are sub-38a38700's. One optimizer hyperparameter differs; it was chosen by experiment.

[Verified transfer](artifacts/source-transfer-20261101-01.json), [immutable source/evidence archive](artifacts/repository-evidence-20261101-01.json), [import analysis](artifacts/import-analysis-20261101-01.json), [original server report](artifacts/server-report-20261101-01.md). Sources and packages were preserved byte-for-byte. Checkpoints remain on the server by the user's order. Imported CPU receipts describe prior checks, not newly performed device verification.

## Conclusion

**Ledger decision:** `pending`.

Results-only handoff. No local KEEP, baseline promotion or queued job is implied.

## Next Ideas

Use the retained declared criteria and measured results for the next decision. New training or submissions require their own authority.
