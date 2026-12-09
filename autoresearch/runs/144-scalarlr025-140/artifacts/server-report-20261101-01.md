# sub-38a38700 with SCALAR_LR x0.25 (blind one-constant variant)

## Idea

Run 140 halved the scalar (AdamW) learning rate of sub-38a38700 (`SCALAR_LR` 0.25 → 0.125; `sub-e2fa2e01`): official BPB 0.715540 against 0.720008 (−0.004468, positive), CORE 0.338368 against 0.341636 (−0.003269, within noise), composite +0.000116 on the date withheld board fit (`../119-autodata-103/artifacts/leaderboard-20261031-01.json`; local artifact). It is the largest single-constant BPB gain measured on this base. This run takes the next step in the same direction, `SCALAR_LR` 0.25 → 0.0625 (x0.25), to find where the gain stops, as run 142 does for `MATRIX_LR`. It falls under the collaborator's date withheld order ("Go along with everything!").

The scalar learning rate drives the per-block scales and value-embedding lambdas. Expected, not measured: a smaller further gain or a turn; the result places the optimum between x0.25 and x1.

## Source

- train.py (`train.py`; local artifact) (`8d3f988b`) is run 119's v16 source `7cd4167d` (sub-38a38700's canonical source) with one switch, `R144_SCALAR_LR_MULT`, written by port144.py (`support/port144.py`; local artifact). Unset, it is v16 bit for bit. inference.py (`inference.py`; local artifact) is run 103's.
- package_144.py (`support/package_144.py`; local artifact) changes exactly the one constant line of sub-38a38700's uploaded train.py, using run 119's `package_variant.build_edits`.

## Checks (CPU only)

All passed (receipt (`artifacts/local-checks-submission-20261101-02.json`; local artifact)): the base is the submitted package; the diff is exactly the declared line; this run's train.py, frozen with maxcore-04's switches and its switch line replaced by the constant, equals the variant byte for byte; the frozen line evaluates to 0.0625; inference.py is run 103's; the upload settings each occur once; prepare's submission check passes.

## Package

submission-20261101-02.zip (`artifacts/submission-20261101-02.zip`; local artifact) (159,350 bytes, sha256 `fd77934c…`, train.py `60e7ae7f…`, receipt (`artifacts/queue-package-20261101-02.json`; local artifact)). The collaborator submitted it on date withheld as `sub-d5371c68` (record (`artifacts/official-submission-20261101-02.json`; local artifact)); official result pending.

Decision rule: against sub-38a38700's portal BPB, ≥ 0.0008 lower is positive, ≥ 0.0008 higher is negative, and anything between is inconclusive; against sub-e2fa2e01's BPB the same rule decides whether x0.25 beats x0.5. A CORE change below ~0.012 is within single-run noise; the board composite is reported alongside.

## Limitations

- Blind: no device attempt of this source exists; it is sub-38a38700's upload with one constant changed.
- Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, scoring time and stored data, as for sub-38a38700.

## Compliance

The training text, model, stored data and inference are sub-38a38700's. One optimizer hyperparameter differs; it was chosen by experiment (portal scores of our own uploads).
