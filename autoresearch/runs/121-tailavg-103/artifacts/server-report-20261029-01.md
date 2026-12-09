# 121-tailavg-103: tail averaging over every matrix, and a higher LR floor

Run 103 (`../103-layouts-noom-97/report.md`; local artifact)'s source is our scored four-hour entry (`sub-2a469d4b`). Its late tail EMA averages only the token embedding and the output head (05-late-ema (`../05-late-ema/report.md`; local artifact)'s two groups). This experiment tests two end-of-training changes from the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; local artifact), item 9.

## Change

support/port121.py (`support/port121.py`; local artifact) writes `train.py` from run 103's source with two probe switches. With both unset, the source behaves as run 103's.

- `R121_EMA_MATRICES=1`: the same EMA also averages the Muon matrices. It reads each rank's owned fp32 Anvil master chunk, at the same samples and rate as the two table groups. `finalize()` then blends the average into the masters in place, and `publish_masters` gathers them into the live weights as before.
- `R121_FLOOR`: sets the cooldown floor. Run 103's is 0.02.

## Checks

support/check_121.py (`support/check_121.py`; local artifact) runs on the CPU, guarded against opening the device. It passed at date withheld; the result is in artifacts/local-checks.json (`artifacts/local-checks.json`; local artifact).

- **Source:** run 103's source plus exactly port121.py's edits.
- **Defaults:** run 103's learning-rate multiplier at 1,001 progress points.
- **EMA:** the blend of a flat master matches the closed-form recurrence, and `prime()` leaves it unchanged.
- **Table groups:** the blend stays bitwise run 103's.
- **Floor:** with `R121_FLOOR=0.08` the floor is 0.08.
- **Tooling:** prepare's submission check and ruff pass.

## Plan

The plan was declared before any device run, in artifacts/experiment-plan.json (`artifacts/experiment-plan.json`; local artifact). Two 1,800 s probes run with both scorers, each against 114 `probe-1800-ctl-01`: `ema-matrices-01`, and `floor08-ema-matrices-01`.

A probe passes when val BPB is at least 0.0010 below the control's and CORE is not more than 0.007 below it.

## Results

**`ema-matrices-01`: negative.** Averaging every matrix over the tail is no better than averaging only the embedding and output layers.

Attempt `probe-1800-ema-matrices-01` ran on date withheld from time withheld to time withheld with phase `complete`.

| | Updates | Loss at 300 / 500 / 1000 / 2000 | Val BPB | CORE |
|---|---|---|---|---|
| 114 `probe-1800-ctl-01` | 2,226 | 3.1866 / 3.0404 / 2.8606 / 2.5770 | 0.806055 | 0.2020 |
| 121 `probe-1800-ema-matrices-01` | 2,228 | 3.1866 / 3.0404 / 2.8606 / 2.5771 | 0.805820 | 0.1954 |
| Change | +0.1% | matched | −0.00024 | −0.0066 |

- **BPB fails.** −0.00024, against the −0.0010 the plan required. The composite change is +0.0094.
- **The difference is the average alone.** The EMA is only applied at finalize, so training runs exactly as in the control. The late EMA took 13 samples (start 0.9, period 10).
- **CORE noise.** The CORE change of −0.0066 is inside the single-probe noise of about ±0.007, measured in 120.
- **Next.** `floor08-ema-matrices-01` (runner entry 0120) still runs. Since the matrix average has shown no effect, that probe effectively tests the 0.08 cooldown floor.

**`floor08-ema-matrices-01`: negative.** A floor of 0.08 adds a little BPB, but not enough.

Attempt `probe-1800-floor08-ema-matrices-01` ran on date withheld from time withheld to time withheld with phase `complete`.

| | Updates | Loss at 2000 | Val BPB | CORE |
|---|---|---|---|---|
| 114 `probe-1800-ctl-01` | 2,226 | 2.5770 | 0.806055 | 0.2020 |
| 121 `probe-1800-floor08-ema-matrices-01` | 2,227 | 2.5811 | 0.805246 | 0.1963 |
| Change | 0% | +0.0041 | −0.00081 | −0.0057 |

- **BPB fails.** −0.00081, against the −0.0010 required. The composite change is +0.0075.
- **What the higher floor does.** It is 0.0006 better on BPB than `ema-matrices-01` at floor 0.02. During the decay the higher learning rate keeps the training loss slightly higher: +0.004 at update 2000, where the learning-rate multiplier is 0.224 against 0.173.
- **CORE.** −0.0057 is inside the single-probe noise. Both 121 probes, though, sit 0.006–0.007 below the control.
- **Closed.** Neither the matrix tail average nor the higher floor clears the bar.

Checkpoint: `out/probe/probe-1800-floor08-ema-matrices-01/final.pt` (sha256 prefix `286c34181659c8ec`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.

Checkpoint: `out/probe/probe-1800-ema-matrices-01/final.pt` (sha256 prefix `72c094c9bf97bf87`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.
