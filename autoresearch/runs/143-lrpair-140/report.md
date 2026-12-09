# Run 143: Sub-38a38700 with SCALAR_LR x0.5 and MATRIX_LR x0.75 (blind two-constant stack)

## Idea

Import the server-prepared experiment and preserve its source, packages and reported results. Parent: [140-scalarlr-119](../140-scalarlr-119/report.md).

Two learning-rate changes have each scored positive alone on the team's board entry `sub-38a38700` (maxcore-04: official BPB 0.720008, CORE 0.341636, composite 0.112922 on the [date withheld board fit](../119-autodata-103/artifacts/leaderboard-20261031-01.json)):

**Change:**

- **`SCALAR_LR` 0.25 → 0.125 (x0.5)** — Run: [140](../140-scalarlr-119/report.md); Submission: `sub-e2fa2e01`; ΔBPB: −0.004468; ΔCORE: −0.003269; ΔComposite: +0.000116
- **`MATRIX_LR` 0.04375 → 0.0328125 (x0.75)** — Run: [137](../137-optstack-119/report.md); Submission: `sub-50f81947`; ΔBPB: −0.001478; ΔCORE: −0.003677; ΔComposite: +0.003588

This run stacks the two on sub-38a38700, under the collaborator's date withheld order ("Go along with everything!") and the plan to combine every scored single change. The d22x recipe (`full-14400-d22x-04-01`, local BPB 0.715719) ran the same pair with 22 blocks. Both parents scored, so this is not failed-parent stacking.

Expected, not measured: BPB between the better single (0.715540) and their sum (~0.714), with CORE within noise of the singles (~0.338). Under the date withheld fit, a BPB gain of 0.0014 offsets a CORE loss of 0.001.

## Hypothesis

The original hypothesis, declared criteria, compliance and CPU evidence are retained below. This handoff authorizes no execution or submission.

## Changes

### Implementation

- [train.py](train.py) (`94600558`) is run 119's v16 source `7cd4167d` (sub-38a38700's canonical source) with two switches, `R143_SCALAR_LR_MULT` and `R143_MATRIX_LR_MULT`, written by [port143.py](support/port143.py). Unset, it is v16 bit for bit. [inference.py](inference.py) is run 103's.
- [package_143.py](support/package_143.py) changes exactly the two constant lines of sub-38a38700's uploaded train.py, using run 119's `package_variant.build_edits`. The frozen `MATRIX_LR` literal (0.0328125) is the same as in sub-50f81947's upload.

### Package

[submission-20261101-01.zip](artifacts/submission-20261101-01.zip) (159,362 bytes, sha256 `94776b0c…`, train.py `f0dfcbad…`, [receipt](artifacts/queue-package-20261101-01.json)). The collaborator submitted it on date withheld as `sub-3f3a20d1` ([record](artifacts/official-submission-20261101-01.json)); official result pending.

Decision rule: against sub-38a38700's portal BPB, ≥ 0.0008 lower is positive, ≥ 0.0008 higher is negative, and anything between is inconclusive; against sub-e2fa2e01's BPB the same rule decides whether `MATRIX_LR` x0.75 adds to `SCALAR_LR` x0.5. A CORE change below ~0.012 is within single-run noise; the board composite is reported alongside.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

No completed local device attempt was recovered for this experiment. Official results, if present in the receipts below, are shown separately by the graph. Reported portal observations retain their original provenance; this handoff did not access the portal.

- [official-submission-20261101-01.json](artifacts/official-submission-20261101-01.json)

## Analysis

### CPU validation

All passed ([receipt](artifacts/local-checks-submission-20261101-01.json)): the base is the submitted package; the diff is exactly the two declared lines; this run's train.py, frozen with maxcore-04's switches and its switch lines replaced by the constants, equals the variant byte for byte; the frozen lines evaluate to 0.125 and 0.0328125; inference.py is run 103's; the upload settings each occur once; prepare's submission check passes.

The first build ([receipt](artifacts/local-checks-submission-20261101-01-attempt1-failed.json)) failed the diff check only: the edits were declared in the opposite order to the file, and the check compares lines in order. Listing them in file order fixed it; no content changed.

### Limitations

- Blind: no device attempt of this source exists.
- The pair's gains may not add. The other learning-rate pair on this base (run 137: `MATRIX_LR` x0.75 with `WEIGHT_DECAY` x0.5, `sub-dfabca33`) diverged with a NaN loss. This pair lowers both learning rates, which is the stabilizing direction, but a crash is possible.
- Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, scoring time and stored data, as for sub-38a38700.

### Rules compliance

The training text, model, stored data and inference are sub-38a38700's. Two optimizer hyperparameters differ; both were chosen by experiment (portal scores of our own uploads).

[Verified transfer](artifacts/source-transfer-20261101-01.json), [immutable source/evidence archive](artifacts/repository-evidence-20261101-01.json), [import analysis](artifacts/import-analysis-20261101-01.json), [original server report](artifacts/server-report-20261101-01.md). Sources and packages were preserved byte-for-byte. Checkpoints remain on the server by the user's order. Imported CPU receipts describe prior checks, not newly performed device verification.

## Conclusion

**Ledger decision:** `pending`.

Results-only handoff. No local KEEP, baseline promotion or queued job is implied.

## Next Ideas

Use the retained declared criteria and measured results for the next decision. New training or submissions require their own authority.
