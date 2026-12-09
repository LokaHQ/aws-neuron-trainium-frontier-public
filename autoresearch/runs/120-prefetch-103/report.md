# Run 120: Run 116's gather prefetch on run 103

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment adds [run 116](../116-prefetch-111/report.md)'s gather prefetch thread. 116 targeted 24 heads, and its device probe never completed: a rank died when the launching session ended.

On run 103's source, the 1,800 s probes log the following per update on the training thread (119 `probe-1800-uniform-random-01`, updates 2098–2198):

- the memory gather takes about 410 ms (addressing, row read, copy);
- the training thread also waits about 156 ms for the update thread.

A full update takes about 0.81 s. Throughput is the largest composite lever measured so far: from 114's scaling, 10% more updates is worth about −0.005 to −0.01 composite.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): one 1,800 s probe with both scorers, against 114 `probe-1800-ctl-01`.

- **Speed passes** if seconds per update drop by at least 3%, which means at least 2,293 updates.
- **Learning passes** if loss at matched updates stays within 0.01 of the control's at update 2000, and val BPB ends no more than 0.002 worse.

## Changes

### Implementation

- [support/port120.py](support/port120.py) writes `train.py` from run 103's source.
  - Five of [port116.py](../116-prefetch-111/support/port116.py)'s eight edits apply unchanged.
  - The other three are restated for run 103's float32 tables, which lack run 109's one-byte tables and its timing counters.
- A `hostmem-prefetch` thread computes each batch's keys and reads its rows into a private buffer, in batch order. It reads as soon as update j−1−L is applied, which is the same table state the training-thread gather reads.
- The training thread keeps only the host-to-device copy.
- `R97_PREFETCH=0` restores run 103's gather.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**Negative: speed fails, so the experiment is closed.** The gather is not on the critical path.

Attempt `probe-1800-prefetch-02` ran on date withheld from time withheld to time withheld with phase `complete`. Attempt 01 stopped in preflight before it touched the device: the `R97_` listing in `support/run_probe.sh` failed under `pipefail` when no `R97_*` was set. That line is fixed.

- **114 `probe-1800-ctl-01`** — Updates: 2,226; Loss at 2000: 2.5770; Val BPB: 0.806055; CORE: 0.2020
- **120 `probe-1800-prefetch-02`** — Updates: 2,222; Loss at 2000: 2.5769; Val BPB: 0.806113; CORE: 0.1946
- **Change** — Updates: −0.2%; Loss at 2000: −0.0001; Val BPB: +0.00006; CORE: −0.0074

- **Speed fails.** 2,222 updates against the 2,293 the plan required.
- **Learning passes.** The model is the same: loss is matched, and the health lines agree with the control's at updates 300, 500, 1000 and 2000.
- **Why speed did not move.** The prefetch thread works as designed: addressing takes about 10 ms, the row reads about 20 ms, and the training thread no longer waits on the update thread (0 ms, against about 151 ms in the control). Yet the training thread's remaining host-to-device copy now takes about 565 ms per update. In the control, gather plus wait came to about 413 + 151 = 564 ms. The copy into the device leaf is where the training thread waits for the device. Moving the reads off that thread only moves the waiting.
- **CORE noise.** The CORE change of −0.0074 comes from the same data stream and the same rows, at matched loss. That calibrates the noise of a single probe's CORE at about ±0.007 on its own.
- **Next.** As the plan says, this closes. Any further throughput work belongs on the device side, not in the host gather.

Checkpoint: `out/probe/probe-1800-prefetch-02/final.pt` (sha256 prefix `96b41443d08e5875`), scored with both pinned scorers.

## Analysis

### Validation evidence

[support/check_120.py](support/check_120.py) runs on the CPU, guarded against opening the device. Its result is in [artifacts/local-checks.json](artifacts/local-checks.json); it passed at date withheld. It checks:

- the source is run 103's plus exactly port120.py's edits;
- at small scale, the training-thread gather and the prefetch thread give bitwise-equal rows for every published batch and bitwise-equal final tables;
- the prefetch thread ran ahead of the publishes, and `close()` stopped it;
- prepare's submission check passes;
- ruff passes.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-prefetch-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-01/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/eval-public.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/core.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/core-provenance.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-prefetch-02/core-status.json` (local output; also retained in the immutable archive)

Selected probe: `probe-1800-prefetch-02`, BPB 0.8061125341333903, CORE 0.19463435919020358. Both pinned scorers completed all 22 CORE tasks. Other attempts remain in the import analysis.

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 2 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Scored probe misses its declared criterion; both pinned scorer results and server evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
