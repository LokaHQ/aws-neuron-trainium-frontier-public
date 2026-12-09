# sub-38a38700 with WEIGHT_DECAY x0.75 (blind one-constant variant)

## Idea

On date withheld the collaborator ordered ("Go along with everything!") one-constant blind variants of the team's board entry `sub-38a38700` (maxcore-04: official BPB 0.720008, CORE 0.341636, composite 0.112922, rank 4/10; board (`../119-autodata-103/artifacts/leaderboard-20261031-01.json`; local artifact)). This one changes the matrix weight decay: `WEIGHT_DECAY` 0.0299 → 0.022425 (×0.75). Evidence for the step: a milder step than run 128's x0.5 (sub-ef8024d5 on maxcore02: BPB -0.0023), which diverged when stacked with MATRIX_LR x0.75 on maxcore-04 (run 137, sub-dfabca33: NaN).

## Source

- train.py (`train.py`; local artifact) is run 119's v16 source `7cd4167d` (sub-38a38700's canonical source) with one switch, `R141_WD_MULT`, written by port141.py (`support/port141.py`; local artifact). Unset, it is v16 bit for bit. inference.py (`inference.py`; local artifact) is run 103's.
- package_141.py (`support/package_141.py`; local artifact) changes exactly the one constant line of sub-38a38700's uploaded train.py, using run 119's `package_variant.build_edits`.

## Checks (CPU only)

All passed (receipt (`artifacts/local-checks-submission-20261031-04.json`; local artifact)):
- the base is the submitted package;
- the diff is exactly the declared line;
- this run's train.py, frozen with maxcore-04's switches and its switch line replaced by the constant, equals the variant byte for byte;
- the frozen line evaluates to 0.022425;
- inference.py is run 103's;
- the upload settings each occur once;
- prepare's submission check passes.

## Package

submission-20261031-04.zip (`artifacts/submission-20261031-04.zip`; local artifact) (receipt (`artifacts/queue-package-20261031-04.json`; local artifact)). The collaborator submitted it on date withheld as `sub-69569500` (record (`artifacts/official-submission-20261031-04.json`; local artifact)); official result pending.

Decision rule: against sub-38a38700's portal BPB, ≥ 0.0008 lower is positive, ≥ 0.0008 higher is negative, and anything between is inconclusive. A CORE change below ~0.012 is within single-run noise; the board composite is reported alongside.

## Compliance

The training text, model, stored data and inference are sub-38a38700's. One optimizer hyperparameter differs; it was chosen by experiment.
