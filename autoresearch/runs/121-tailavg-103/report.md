# Run 121: Tail averaging over every matrix, and a higher LR floor

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). Its late tail EMA averages only the token embedding and the output head ([05-late-ema](../05-late-ema/report.md)'s two groups). This experiment tests two end-of-training changes from the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; server reference, absent from this local snapshot), item 9.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json). Two 1,800 s probes run with both scorers, each against 114 `probe-1800-ctl-01`: `ema-matrices-01`, and `floor08-ema-matrices-01`.

A probe passes when val BPB is at least 0.0010 below the control's and CORE is not more than 0.007 below it.

## Changes

### Implementation

[support/port121.py](support/port121.py) writes `train.py` from run 103's source with two probe switches. With both unset, the source behaves as run 103's.

- `R121_EMA_MATRICES=1`: the same EMA also averages the Muon matrices. It reads each rank's owned fp32 Anvil master chunk, at the same samples and rate as the two table groups. `finalize()` then blends the average into the masters in place, and `publish_masters` gathers them into the live weights as before.
- `R121_FLOOR`: sets the cooldown floor. Run 103's is 0.02.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**`ema-matrices-01`: negative.** Averaging every matrix over the tail is no better than averaging only the embedding and output layers.

Attempt `probe-1800-ema-matrices-01` ran on date withheld from time withheld to time withheld with phase `complete`.

- **114 `probe-1800-ctl-01`** — Updates: 2,226; Loss at 300 / 500 / 1000 / 2000: 3.1866 / 3.0404 / 2.8606 / 2.5770; Val BPB: 0.806055; CORE: 0.2020
- **121 `probe-1800-ema-matrices-01`** — Updates: 2,228; Loss at 300 / 500 / 1000 / 2000: 3.1866 / 3.0404 / 2.8606 / 2.5771; Val BPB: 0.805820; CORE: 0.1954
- **Change** — Updates: +0.1%; Loss at 300 / 500 / 1000 / 2000: matched; Val BPB: −0.00024; CORE: −0.0066

- **BPB fails.** −0.00024, against the −0.0010 the plan required. The composite change is +0.0094.
- **The difference is the average alone.** The EMA is only applied at finalize, so training runs exactly as in the control. The late EMA took 13 samples (start 0.9, period 10).
- **CORE noise.** The CORE change of −0.0066 is inside the single-probe noise of about ±0.007, measured in 120.
- **Next.** `floor08-ema-matrices-01` (runner entry 0120) still runs. Since the matrix average has shown no effect, that probe effectively tests the 0.08 cooldown floor.

**`floor08-ema-matrices-01`: negative.** A floor of 0.08 adds a little BPB, but not enough.

Attempt `probe-1800-floor08-ema-matrices-01` ran on date withheld from time withheld to time withheld with phase `complete`.

- **114 `probe-1800-ctl-01`** — Updates: 2,226; Loss at 2000: 2.5770; Val BPB: 0.806055; CORE: 0.2020
- **121 `probe-1800-floor08-ema-matrices-01`** — Updates: 2,227; Loss at 2000: 2.5811; Val BPB: 0.805246; CORE: 0.1963
- **Change** — Updates: 0%; Loss at 2000: +0.0041; Val BPB: −0.00081; CORE: −0.0057

- **BPB fails.** −0.00081, against the −0.0010 required. The composite change is +0.0075.
- **What the higher floor does.** It is 0.0006 better on BPB than `ema-matrices-01` at floor 0.02. During the decay the higher learning rate keeps the training loss slightly higher: +0.004 at update 2000, where the learning-rate multiplier is 0.224 against 0.173.
- **CORE.** −0.0057 is inside the single-probe noise. Both 121 probes, though, sit 0.006–0.007 below the control.
- **Closed.** Neither the matrix tail average nor the higher floor clears the bar.

Checkpoint: `out/probe/probe-1800-floor08-ema-matrices-01/final.pt` (sha256 prefix `286c34181659c8ec`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.

Checkpoint: `out/probe/probe-1800-ema-matrices-01/final.pt` (sha256 prefix `72c094c9bf97bf87`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.

## Analysis

### Validation evidence

[support/check_121.py](support/check_121.py) runs on the CPU, guarded against opening the device. It passed at date withheld; the result is in [artifacts/local-checks.json](artifacts/local-checks.json).

- **Source:** run 103's source plus exactly port121.py's edits.
- **Defaults:** run 103's learning-rate multiplier at 1,001 progress points.
- **EMA:** the blend of a flat master matches the closed-form recurrence, and `prime()` leaves it unchanged.
- **Table groups:** the blend stays bitwise run 103's.
- **Floor:** with `R121_FLOOR=0.08` the floor is 0.08.
- **Tooling:** prepare's submission check and ruff pass.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-ema-matrices-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-ema-matrices-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-ema-matrices-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-ema-matrices-01/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-ema-matrices-01/eval-public.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-ema-matrices-01/core.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-ema-matrices-01/core-provenance.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-ema-matrices-01/core-status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/eval-public.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/core.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/core-provenance.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-floor08-ema-matrices-01/core-status.json` (local output; also retained in the immutable archive)

Selected probe: `probe-1800-floor08-ema-matrices-01`, BPB 0.8052460277993392, CORE 0.19631980119961473. Both pinned scorers completed all 22 CORE tasks. Other attempts remain in the import analysis.

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 2 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Scored probe misses its declared criterion; both pinned scorer results and server evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
