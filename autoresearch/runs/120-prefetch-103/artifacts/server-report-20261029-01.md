# 120-prefetch-103: run 116's gather prefetch on run 103

Run 103 (`../103-layouts-noom-97/report.md`; local artifact)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment adds run 116 (`../116-prefetch-111/report.md`; local artifact)'s gather prefetch thread. 116 targeted 24 heads, and its device probe never completed: a rank died when the launching session ended.

## Why

On run 103's source, the 1,800 s probes log the following per update on the training thread (119 `probe-1800-uniform-random-01`, updates 2098–2198):

- the memory gather takes about 410 ms (addressing, row read, copy);
- the training thread also waits about 156 ms for the update thread.

A full update takes about 0.81 s. Throughput is the largest composite lever measured so far: from 114's scaling, 10% more updates is worth about −0.005 to −0.01 composite.

## Change

- support/port120.py (`support/port120.py`; local artifact) writes `train.py` from run 103's source.
  - Five of port116.py (`../116-prefetch-111/support/port116.py`; local artifact)'s eight edits apply unchanged.
  - The other three are restated for run 103's float32 tables, which lack run 109's one-byte tables and its timing counters.
- A `hostmem-prefetch` thread computes each batch's keys and reads its rows into a private buffer, in batch order. It reads as soon as update j−1−L is applied, which is the same table state the training-thread gather reads.
- The training thread keeps only the host-to-device copy.
- `R97_PREFETCH=0` restores run 103's gather.

## Checks

support/check_120.py (`support/check_120.py`; local artifact) runs on the CPU, guarded against opening the device. Its result is in artifacts/local-checks.json (`artifacts/local-checks.json`; local artifact); it passed at date withheld. It checks:

- the source is run 103's plus exactly port120.py's edits;
- at small scale, the training-thread gather and the prefetch thread give bitwise-equal rows for every published batch and bitwise-equal final tables;
- the prefetch thread ran ahead of the publishes, and `close()` stopped it;
- prepare's submission check passes;
- ruff passes.

## Plan

The plan was declared before any device run, in artifacts/experiment-plan.json (`artifacts/experiment-plan.json`; local artifact): one 1,800 s probe with both scorers, against 114 `probe-1800-ctl-01`.

- **Speed passes** if seconds per update drop by at least 3%, which means at least 2,293 updates.
- **Learning passes** if loss at matched updates stays within 0.01 of the control's at update 2000, and val BPB ends no more than 0.002 worse.

## Results

**Negative: speed fails, so the experiment is closed.** The gather is not on the critical path.

Attempt `probe-1800-prefetch-02` ran on date withheld from time withheld to time withheld with phase `complete`. Attempt 01 stopped in preflight before it touched the device: the `R97_` listing in `support/run_probe.sh` failed under `pipefail` when no `R97_*` was set. That line is fixed.

| | Updates | Loss at 2000 | Val BPB | CORE |
|---|---|---|---|---|
| 114 `probe-1800-ctl-01` | 2,226 | 2.5770 | 0.806055 | 0.2020 |
| 120 `probe-1800-prefetch-02` | 2,222 | 2.5769 | 0.806113 | 0.1946 |
| Change | −0.2% | −0.0001 | +0.00006 | −0.0074 |

- **Speed fails.** 2,222 updates against the 2,293 the plan required.
- **Learning passes.** The model is the same: loss is matched, and the health lines agree with the control's at updates 300, 500, 1000 and 2000.
- **Why speed did not move.** The prefetch thread works as designed: addressing takes about 10 ms, the row reads about 20 ms, and the training thread no longer waits on the update thread (0 ms, against about 151 ms in the control). Yet the training thread's remaining host-to-device copy now takes about 565 ms per update. In the control, gather plus wait came to about 413 + 151 = 564 ms. The copy into the device leaf is where the training thread waits for the device. Moving the reads off that thread only moves the waiting.
- **CORE noise.** The CORE change of −0.0074 comes from the same data stream and the same rows, at matched loss. That calibrates the noise of a single probe's CORE at about ±0.007 on its own.
- **Next.** As the plan says, this closes. Any further throughput work belongs on the device side, not in the host gather.

Checkpoint: `out/probe/probe-1800-prefetch-02/final.pt` (sha256 prefix `96b41443d08e5875`), scored with both pinned scorers.