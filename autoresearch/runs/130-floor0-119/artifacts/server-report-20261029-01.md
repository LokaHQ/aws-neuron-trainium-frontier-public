# 130-floor0-119: cooldown floor 0.02 → 0, on the maxcore02 configuration

Base: run 119 (`../119-autodata-103/report.md`; local artifact)'s source `f0bf1ecf` under its maxcore02 configuration, our best local four-hour run (`full-14400-maxcore02-01`: val BPB 0.719571, CORE 0.316530, composite 0.120423; blind `sub-58984305`).

## Change

support/port130.py (`support/port130.py`; local artifact) writes `train.py` from run 119's source with one switch: R130_FLOOR sets COOLDOWN_FLOOR, the floor of the 1-sqrt cooldown (run 103/119: 0.02). Unset, the source is run 119's bit for bit. Decay straight to zero against a small floor (plan B6); run 121 measured a 0.08 floor at 30 minutes (−0.0008 BPB), so the four-hour direction is open.

## Blind package

On the collaborator's order of date withheld ("build all the blind submissions"), the portal measures this change first: official BPB for every submission, CORE once an entry is the team's best. support/package_130.py (`support/package_130.py`; local artifact) builds it with run 119's package_variant.py (`../119-autodata-103/support/package_variant.py`; local artifact): sub-58984305's uploaded train.py with exactly one line changed (COOLDOWN_FLOOR 0.0). Checks: base hash, one-line diff, equality with this run's source frozen to maxcore02's switches, the frozen value, inference.py run 103's, upload settings and prepare's submission check (receipt (`artifacts/local-checks-submission-20261029-04.json`; local artifact), package (`artifacts/queue-package-20261029-04.json`; local artifact), zip (`artifacts/submission-20261029-04.zip`; local artifact)).

Decision: against sub-58984305's portal BPB. Lower by at least 0.0008: a four-hour device run or the stack; higher by at least 0.0008: closed; between: inconclusive.

Compliance: unchanged from run 119's maxcore02 upload (hashed tables gradient-trained from zero, stored data as run 103, training text from shards 00000-06499 with maxcore02's audited layouts, no fitted values; the constant is an experiment-chosen hyperparameter).

## Results

Submitted by the collaborator as `sub-1e2af76d` (record (`artifacts/official-submission-20261029-04.json`; local artifact)); official BPB pending.
