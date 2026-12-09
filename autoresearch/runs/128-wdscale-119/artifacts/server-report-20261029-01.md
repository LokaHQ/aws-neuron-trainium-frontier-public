# 128-wdscale-119: matrix weight decay at four hours, on the maxcore02 configuration

Run 119 (`../119-autodata-103/report.md`; local artifact)'s source under its maxcore02 configuration is our best local four-hour run (`full-14400-maxcore02-01`: val BPB 0.719571, CORE 0.316530, composite 0.120423 against run 103's 0.137470; blind `sub-58984305`). This experiment tests one late-acting optimizer setting on top of it, item 1 of the literature report (`../../../reports/BPB%20CORE%20and%20training%20practices.md`; local artifact) and B1/B2 of the plan (`../../../reports/Experiment%20plan%20to%20Nov%204.md`; local artifact).

## Change

support/port128.py (`support/port128.py`; local artifact) writes `train.py` from run 119's source `f0bf1ecf` with one switch: `R128_WD_MULT` scales `WEIGHT_DECAY`, the decoupled, cautious decay Anvil applies to the Muon matrices as `lr · WEIGHT_DECAY · w`. The embedding and head groups keep their own small decays. Unset, the source is run 119's bit for bit. support/run_full.sh (`support/run_full.sh`; local artifact) sets maxcore02's R119_* switches, exactly `package_119.MAXCORE02_ENV`.

Why: at 0.0299 and matrix LR 0.04375 the decay timescale is about 765 updates (~4% of the run) before the cautious mask, against ~15% from the AdamW timescale fit of the Power Lines paper. Weight decay acts late, so only a four-hour run can decide it.

## Checks

support/check_128.py (`support/check_128.py`; local artifact) (CPU, no torch) passed: the port of the parent, the switch values (0.0299 unset, 0.01495 at ×0.5), the runner's switches, prepare's submission check and ruff (artifacts/local-checks.json (`artifacts/local-checks.json`; local artifact)).

## Plan

Declared before any device run in artifacts/experiment-plan.json (`artifacts/experiment-plan.json`; local artifact), on the collaborator's order of date withheld. Attempt `full-14400-wd050-01` (×0.5), against 119 `full-14400-maxcore02-01`. Pass: val BPB at least 0.0008 lower and CORE not more than 0.006 lower. If BPB is at least 0.0008 higher, `full-14400-wd150-01` (×1.5) follows; within ±0.0008 the line is closed.

Compliance: unchanged from runs 103 and 119 (hashed tables gradient-trained from zero, stored data as run 103, training text from shards 00000-06499 with maxcore02's audited layouts, no fitted values).

## Blind package

On the collaborator's order of date withheld ("build all the blind submissions"), the same change also goes to the portal: support/package_128.py (`support/package_128.py`; local artifact) builds sub-58984305's uploaded train.py with `WEIGHT_DECAY = 0.01495`, checked by run 119's package_variant.py (`../119-autodata-103/support/package_variant.py`; local artifact) (receipt (`artifacts/local-checks-submission-20261029-02.json`; local artifact), package (`artifacts/queue-package-20261029-02.json`; local artifact), zip (`artifacts/submission-20261029-02.zip`; local artifact)). Its official BPB, against sub-58984305's, and the local attempt below measure the same change twice. The collaborator submitted it as `sub-ef8024d5` (record (`artifacts/official-submission-20261029-02.json`; local artifact)).

## Results

**`full-14400-wd050-01`: stopped, no scores.** Started time withheld; stopped at time withheld after update ~1,100 (phase `training`, rc 1) by the ubuntu-ae session, which sent SIGTERM to the training wrapper on the collaborator's direct order there ("stop run 128, this is our priority the maxcore-03"). No checkpoint. Losses at updates 10/100/300/500 were 7.9765/3.8954/3.1487/2.9952 against maxcore02's 7.9773/3.8909/3.1464/2.9964; step time 0.78-0.83 s. A relaunch takes a new attempt identity (`full-14400-wd050-02`).
