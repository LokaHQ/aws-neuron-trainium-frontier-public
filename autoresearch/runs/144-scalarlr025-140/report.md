# Run 144: Sub-38a38700 with SCALAR_LR x0.25 (blind one-constant variant)

## Idea

Import the server-prepared experiment and preserve its source, packages and reported results. Parent: [140-scalarlr-119](../140-scalarlr-119/report.md).

Run 140 halved the scalar (AdamW) learning rate of sub-38a38700 (`SCALAR_LR` 0.25 → 0.125; `sub-e2fa2e01`): official BPB 0.715540 against 0.720008 (−0.004468, positive), CORE 0.338368 against 0.341636 (−0.003269, within noise), composite +0.000116 on the [date withheld board fit](../119-autodata-103/artifacts/leaderboard-20261031-01.json). It is the largest single-constant BPB gain measured on this base. This run takes the next step in the same direction, `SCALAR_LR` 0.25 → 0.0625 (x0.25), to find where the gain stops, as run 142 does for `MATRIX_LR`. It falls under the collaborator's date withheld order ("Go along with everything!").

The scalar learning rate drives the per-block scales and value-embedding lambdas. Expected, not measured: a smaller further gain or a turn; the result places the optimum between x0.25 and x1.

## Hypothesis

The original hypothesis, declared criteria, compliance and CPU evidence are retained below. This handoff authorizes no execution or submission.

## Changes

### Implementation

- [train.py](train.py) (`8d3f988b`) is run 119's v16 source `7cd4167d` (sub-38a38700's canonical source) with one switch, `R144_SCALAR_LR_MULT`, written by [port144.py](support/port144.py). Unset, it is v16 bit for bit. [inference.py](inference.py) is run 103's.
- [package_144.py](support/package_144.py) changes exactly the one constant line of sub-38a38700's uploaded train.py, using run 119's `package_variant.build_edits`.

### Package

[submission-20261101-02.zip](artifacts/submission-20261101-02.zip) (159,350 bytes, sha256 `fd77934c…`, train.py `60e7ae7f…`, [receipt](artifacts/queue-package-20261101-02.json)). The collaborator submitted it on date withheld as `sub-d5371c68` ([record](artifacts/official-submission-20261101-02.json)); official result pending.

Decision rule: against sub-38a38700's portal BPB, ≥ 0.0008 lower is positive, ≥ 0.0008 higher is negative, and anything between is inconclusive; against sub-e2fa2e01's BPB the same rule decides whether x0.25 beats x0.5. A CORE change below ~0.012 is within single-run noise; the board composite is reported alongside.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

No completed local device attempt was recovered for this experiment. Official results, if present in the receipts below, are shown separately by the graph. Reported portal observations retain their original provenance; this handoff did not access the portal.

- [official-submission-20261101-02.json](artifacts/official-submission-20261101-02.json)

## Analysis

### CPU validation

All passed ([receipt](artifacts/local-checks-submission-20261101-02.json)): the base is the submitted package; the diff is exactly the declared line; this run's train.py, frozen with maxcore-04's switches and its switch line replaced by the constant, equals the variant byte for byte; the frozen line evaluates to 0.0625; inference.py is run 103's; the upload settings each occur once; prepare's submission check passes.

### Limitations

- Blind: no device attempt of this source exists; it is sub-38a38700's upload with one constant changed.
- Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, scoring time and stored data, as for sub-38a38700.

### Rules compliance

The training text, model, stored data and inference are sub-38a38700's. One optimizer hyperparameter differs; it was chosen by experiment (portal scores of our own uploads).

[Verified transfer](artifacts/source-transfer-20261101-01.json), [immutable source/evidence archive](artifacts/repository-evidence-20261101-01.json), [import analysis](artifacts/import-analysis-20261101-01.json), [original server report](artifacts/server-report-20261101-01.md). Sources and packages were preserved byte-for-byte. Checkpoints remain on the server by the user's order. Imported CPU receipts describe prior checks, not newly performed device verification.

## Conclusion

**Ledger decision:** `pending`.

Results-only handoff. No local KEEP, baseline promotion or queued job is implied.

## Next Ideas

Use the retained declared criteria and measured results for the next decision. New training or submissions require their own authority.
