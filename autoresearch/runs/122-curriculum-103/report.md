# Run 122: Easy-first warmup by in-run selection

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 5 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; server reference, absent from this local snapshot): an easy-to-hard warmup, then the unchanged stream. "Beyond Random Sampling" ([arXiv:2506.11300](https://arxiv.org/abs/2506.11300)) reports +3.2 average points at 1B parameters and 20B tokens with a Flesch warmup.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): one 1,800 s probe, `flesch45-until040-01`, against 114 `probe-1800-ctl-01`.

It passes when all three hold:

- the composite change is at most −0.006;
- val BPB is no more than 0.001 worse than the control's;
- it runs at least 2,190 updates.

## Changes

### Implementation

[support/port122.py](support/port122.py) writes `train.py` from run 103's source.

- **Warmup:** before rank-agreed progress `R122_UNTIL`, a document that passes run 103's length rule is also kept only when its approximate Flesch reading ease is at least `R122_FLESCH_MIN`. The loader thread computes the score from the document's own text.
- **After the warmup:** run 103's rule alone.
- **Re-laid layouts:** they still read every raw document.
- **Defaults:** with the switches unset, the stream is run 103's.

## Results

**Ledger status:** `failed`. **Analysis stage:** `probe`.

**`flesch45-until040-01`: no result. The loss turned NaN at update 644.**

Attempt `probe-1800-flesch45-until040-01` started at time withheld on date withheld and stopped at time withheld with phase `training` and exit code 1.

- **114 `probe-1800-ctl-01`** — Loss at 100 / 300 / 500: 4.009 / 3.187 / 3.040; Last logged: —
- **122 `probe-1800-flesch45-until040-01`** — Loss at 100 / 300 / 500: 3.908 / 3.214 / 3.076; Last logged: 2.961 at update 640

- **What failed.** The fixed numerical check stopped the run with `RuntimeError: bad loss detected: nan` right after update 644. The flag is a maximum over ranks, so all 64 ranks stopped. The logged loss was healthy up to update 640, and there was no spike before it.
- **Before the failure.** In the curriculum phase, the easier stream gave a lower loss at update 100 (−0.10). By updates 300 and 500 it was slightly higher than the control's (+0.03).
- **Cause.** Not identified. There is no checkpoint to inspect, and the same seed and stream would likely reproduce the failure. The numerical check is not loosened.
- **Next.** Not retried tonight.

No checkpoint was written.

## Analysis

### Validation evidence

[support/check_122.py](support/check_122.py) passed at date withheld; the result is in [artifacts/local-checks.json](artifacts/local-checks.json). It tested 6,500 real documents, one row group from every 13th shard.

- **Defaults:** the kept and textbook lists equal run 103's at every progress.
- **Warmup on (until 0.4, Flesch 45):** about 46% of the length rule's survivors are kept before progress 0.4. That is 45% of their words, at 0.18 ms per raw document. From 0.4 on, run 103's lists come back.
- **Tooling:** prepare's submission check and ruff pass.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-flesch45-until040-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-flesch45-until040-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-flesch45-until040-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-flesch45-until040-01/executed-control.sh` (local output; also retained in the immutable archive)

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Probe failed before checkpoint/scoring; original server sources and failure evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
