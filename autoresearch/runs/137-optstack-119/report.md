# Run 137: 137-optstack-119: maxcore-04 with the optimizer constants that scored positive official BPB

## Idea

Import the server-prepared experiment and preserve its source, packages and reported results. Parent: [119-autodata-103](../119-autodata-103/report.md).

## Hypothesis

The original hypothesis, declared criteria, compliance and CPU evidence are retained below. This handoff authorizes no execution or submission.

### Acceptance criteria

Decision: against the maxcore-04 package's official BPB. Lower by at least 0.0008: positive; higher by at least 0.0008: negative; between: inconclusive.

## Changes

### 137-optstack-119: maxcore-04 with the optimizer constants that scored positive official BPB

Base: [run 119](../119-autodata-103/report.md)'s v16 source `7cd4167d` under its maxcore-04 configuration, our best local four-hour run (`full-14400-maxcore04-01`: val BPB 0.718506, CORE 0.343839, 18,518 updates; composite 0.0882 under the date withheld board fit; blind package `submission-20261029-05`).

### Implementation

[support/port137.py](support/port137.py) writes `train.py` from run 119's v16 source with two switches: R137_MATRIX_LR_MULT scales MATRIX_LR (0.04375) and R137_WD_MULT scales the matrix WEIGHT_DECAY (0.0299). Unset, the source is run 119's v16 bit for bit. Both changes scored positive official BPB as one-constant blind variants of `sub-58984305` (maxcore02): matrix LR ×0.75 ([129](../129-mlr075-119/report.md), BPB −0.0017) and weight decay ×0.5 ([128](../128-wdscale-119/report.md), BPB −0.0023). They have never run together, and their gains may not add.

### Blind packages

On the collaborator's order of date withheld, [support/package_137.py](support/package_137.py) builds two variants of the maxcore-04 package with run 119's [package_variant.py](../119-autodata-103/support/package_variant.py) (`build_edits`, extended for several constants, another base package and switches left at their defaults; a rebuild of 129's package through it is byte-identical). Checks: base hash (`3e43ad09…`), diff limited to the declared lines, equality with this run's source frozen to maxcore-04's switches, the frozen values, inference.py run 103's, upload settings and prepare's submission check.

**Arm:**

- **mlr075** — Change against the maxcore-04 package: MATRIX_LR 0.0328125; Zip (sha256): [submission-20261030-01.zip](artifacts/submission-20261030-01.zip) (`9fe4402f…`); Checks: [passed](artifacts/local-checks-submission-20261030-01.json)
- **mlr075wd050** — Change against the maxcore-04 package: MATRIX_LR 0.0328125, WEIGHT_DECAY 0.01495; Zip (sha256): [submission-20261030-02.zip](artifacts/submission-20261030-02.zip) (`14eedd04…`); Checks: [passed](artifacts/local-checks-submission-20261030-02.json)

### Four-hour runs

[support/run_full.sh](support/run_full.sh) `LABEL MATRIX_LR_MULT WD_MULT [NN]` is run 128's driver with maxcore-04's switches (package_119.MAXCORE04_ENV, identical to `full04.sh`'s) and both multipliers; [check_137.py](support/check_137.py) passed ([receipt](artifacts/local-checks.json)): source, switch values, runner exports, prepare's submission check and ruff. Declared attempts in the [plan](artifacts/experiment-plan.json): `full-14400-mlr075wd050-01` and `full-14400-mlr075-01`, each only on the collaborator's explicit order. The device run's 0.04375·0.75 is 0.032812499999999994 against the package's 0.0328125; both round to the same fp32 value.

Compliance: unchanged from run 119's maxcore-04 configuration (hashed tables gradient-trained from zero, stored data as run 103, training text from shards 00000–06499 with maxcore-04's audited layouts, no fitted values; the multipliers are experiment-chosen hyperparameters).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

The collaborator submitted all three on date withheld: the maxcore-04 base as `sub-38a38700` (run 119's [record](../119-autodata-103/artifacts/official-submission-20261029-05.json)), mlr075 as `sub-50f81947` ([record](artifacts/official-submission-20261030-01.json)) and mlr075wd050 as `sub-dfabca33` ([record](artifacts/official-submission-20261030-02.json)); the collaborator reported the results on date withheld.

**Upload:**

- **maxcore-04 base `sub-38a38700`** — val BPB: 0.720008; CORE: 0.341636; Composite (date withheld fit): 0.092829; ΔBPB vs sub-38a38700: —; Verdict: base
- **mlr075 `sub-50f81947`** — val BPB: 0.718530; CORE: 0.337959; Composite (date withheld fit): 0.096647; ΔBPB vs sub-38a38700: −0.0015; Verdict: BPB positive; composite +0.0038 (CORE −0.0037, within noise)
- **mlr075wd050 `sub-dfabca33`** — val BPB: —; CORE: —; Composite (date withheld fit): —; ΔBPB vs sub-38a38700: —; Verdict: crashed: `RuntimeError: bad loss detected: nan`, no checkpoint

MATRIX_LR ×0.75 repeats its maxcore02 BPB gain (run 129: −0.0017) on maxcore-04. Adding WEIGHT_DECAY ×0.5 diverged on the official run, although the same weight decay completed on maxcore02 (run 128); the update of the NaN was not reported.

The four-hour attempt `full-14400-mlr075wd050-01` was ordered by the collaborator (~time withheld) and held before it started (no device use, no outputs) when the collaborator gave the device to run 119's output-logit-table work in the other session (~time withheld); it waits for a re-order.

No completed local device attempt was recovered for this experiment. Official results, if present in the receipts below, are shown separately by the graph. Reported portal observations retain their original provenance; this handoff did not access the portal.

- [official-submission-20261030-01.json](artifacts/official-submission-20261030-01.json)
- [official-submission-20261030-02.json](artifacts/official-submission-20261030-02.json)

## Analysis

[Verified transfer](artifacts/source-transfer-20261101-01.json), [immutable source/evidence archive](artifacts/repository-evidence-20261101-01.json), [import analysis](artifacts/import-analysis-20261101-01.json), [original server report](artifacts/server-report-20261101-01.md). Sources and packages were preserved byte-for-byte. Checkpoints remain on the server by the user's order. Imported CPU receipts describe prior checks, not newly performed device verification.

## Conclusion

**Ledger decision:** `pending`.

Results-only handoff. No local KEEP, baseline promotion or queued job is implied.

## Next Ideas

Use the retained declared criteria and measured results for the next decision. New training or submissions require their own authority.
