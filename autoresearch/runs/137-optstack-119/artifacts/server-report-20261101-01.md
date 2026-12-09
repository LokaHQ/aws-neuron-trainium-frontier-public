# 137-optstack-119: maxcore-04 with the optimizer constants that scored positive official BPB

Base: run 119 (`../119-autodata-103/report.md`; local artifact)'s v16 source `7cd4167d` under its maxcore-04 configuration, our best local four-hour run (`full-14400-maxcore04-01`: val BPB 0.718506, CORE 0.343839, 18,518 updates; composite 0.0882 under the date withheld board fit; blind package `submission-20261029-05`).

## Change

support/port137.py (`support/port137.py`; local artifact) writes `train.py` from run 119's v16 source with two switches: R137_MATRIX_LR_MULT scales MATRIX_LR (0.04375) and R137_WD_MULT scales the matrix WEIGHT_DECAY (0.0299). Unset, the source is run 119's v16 bit for bit. Both changes scored positive official BPB as one-constant blind variants of `sub-58984305` (maxcore02): matrix LR ×0.75 (129 (`../129-mlr075-119/report.md`; local artifact), BPB −0.0017) and weight decay ×0.5 (128 (`../128-wdscale-119/report.md`; local artifact), BPB −0.0023). They have never run together, and their gains may not add.

## Blind packages

On the collaborator's order of date withheld, support/package_137.py (`support/package_137.py`; local artifact) builds two variants of the maxcore-04 package with run 119's package_variant.py (`../119-autodata-103/support/package_variant.py`; local artifact) (`build_edits`, extended for several constants, another base package and switches left at their defaults; a rebuild of 129's package through it is byte-identical). Checks: base hash (`3e43ad09…`), diff limited to the declared lines, equality with this run's source frozen to maxcore-04's switches, the frozen values, inference.py run 103's, upload settings and prepare's submission check.

| Arm | Change against the maxcore-04 package | Zip (sha256) | Checks |
|---|---|---|---|
| mlr075 | MATRIX_LR 0.0328125 | submission-20261030-01.zip (`artifacts/submission-20261030-01.zip`; local artifact) (`9fe4402f…`) | passed (`artifacts/local-checks-submission-20261030-01.json`; local artifact) |
| mlr075wd050 | MATRIX_LR 0.0328125, WEIGHT_DECAY 0.01495 | submission-20261030-02.zip (`artifacts/submission-20261030-02.zip`; local artifact) (`14eedd04…`) | passed (`artifacts/local-checks-submission-20261030-02.json`; local artifact) |

Decision: against the maxcore-04 package's official BPB. Lower by at least 0.0008: positive; higher by at least 0.0008: negative; between: inconclusive.

## Four-hour runs

support/run_full.sh (`support/run_full.sh`; local artifact) `LABEL MATRIX_LR_MULT WD_MULT [NN]` is run 128's driver with maxcore-04's switches (package_119.MAXCORE04_ENV, identical to `full04.sh`'s) and both multipliers; check_137.py (`support/check_137.py`; local artifact) passed (receipt (`artifacts/local-checks.json`; local artifact)): source, switch values, runner exports, prepare's submission check and ruff. Declared attempts in the plan (`artifacts/experiment-plan.json`; local artifact): `full-14400-mlr075wd050-01` and `full-14400-mlr075-01`, each only on the collaborator's explicit order. The device run's 0.04375·0.75 is 0.032812499999999994 against the package's 0.0328125; both round to the same fp32 value.

Compliance: unchanged from run 119's maxcore-04 configuration (hashed tables gradient-trained from zero, stored data as run 103, training text from shards 00000–06499 with maxcore-04's audited layouts, no fitted values; the multipliers are experiment-chosen hyperparameters).

## Results

The collaborator submitted all three on date withheld: the maxcore-04 base as `sub-38a38700` (run 119's record (`../119-autodata-103/artifacts/official-submission-20261029-05.json`; local artifact)), mlr075 as `sub-50f81947` (record (`artifacts/official-submission-20261030-01.json`; local artifact)) and mlr075wd050 as `sub-dfabca33` (record (`artifacts/official-submission-20261030-02.json`; local artifact)); the collaborator reported the results on date withheld.

| Upload | val BPB | CORE | Composite (date withheld fit) | ΔBPB vs sub-38a38700 | Verdict |
|---|---|---|---|---|---|
| maxcore-04 base `sub-38a38700` | 0.720008 | 0.341636 | 0.092829 | — | base |
| mlr075 `sub-50f81947` | 0.718530 | 0.337959 | 0.096647 | −0.0015 | BPB positive; composite +0.0038 (CORE −0.0037, within noise) |
| mlr075wd050 `sub-dfabca33` | — | — | — | — | crashed: `RuntimeError: bad loss detected: nan`, no checkpoint |

MATRIX_LR ×0.75 repeats its maxcore02 BPB gain (run 129: −0.0017) on maxcore-04. Adding WEIGHT_DECAY ×0.5 diverged on the official run, although the same weight decay completed on maxcore02 (run 128); the update of the NaN was not reported.

The four-hour attempt `full-14400-mlr075wd050-01` was ordered by the collaborator (~time withheld) and held before it started (no device use, no outputs) when the collaborator gave the device to run 119's output-logit-table work in the other session (~time withheld); it waits for a re-order.
