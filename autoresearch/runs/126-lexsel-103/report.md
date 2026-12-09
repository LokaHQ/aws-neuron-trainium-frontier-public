# Run 126: In-run lexical selection

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 6 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; server reference, absent from this local snapshot), in the submittable form of 119's `lex_only` probe.

That probe used an offline mask built from the AutoData bank's lexical columns, and AWS does not allow that bank. It reached BPB 0.804372, −0.0017 against 114's control, with CORE +0.0037.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): one 1,800 s probe, `lexsel-01`, against 114 `probe-1800-ctl-01`.

It passes when all three hold:

- val BPB is at least 0.0012 below the control's;
- CORE is no more than 0.007 below it;
- it runs at least 2,190 updates.

## Changes

### Implementation

[support/port126.py](support/port126.py) writes `train.py` from run 103's source. With `R126_LEXSEL=1`, a document that passes the length rule is kept when either of two conditions holds:

- a fixed hash of its text puts it in the 2/7 random backbone;
- its distinctness lies in the 75–95% band of its word-count bin. Distinctness is the mean over n = 1..5 of distinct word n-grams divided by n-grams.

The band's quantiles come from a per-rank reservoir of the documents the run has read. The kept stream is then about 2/3 random and 1/3 distinct, like `lex_only`'s.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**`lexsel-01`: fails the predeclared BPB criterion.** The composite change of −0.0090 rests on a CORE gain that is probably noise.

Attempt `probe-1800-lexsel-01` ran on date withheld from time withheld to time withheld with phase `complete`.

- **114 `probe-1800-ctl-01`** — Updates: 2,226; Loss at 300 / 1000 / 2000: 3.187 / 2.861 / 2.577; Val BPB: 0.806055; CORE: 0.2020
- **126 `probe-1800-lexsel-01`** — Updates: 2,192; Loss at 300 / 1000 / 2000: 3.309 / 2.887 / 2.699; Val BPB: 0.809674; CORE: 0.2107
- **Change** — Updates: −1.5%; Loss at 300 / 1000 / 2000: —; Val BPB: +0.0036; CORE: +0.0087

- **Criteria.** BPB fails: +0.0036, against at least −0.0012 required. CORE passes, and so does the update count (2,192).
- **BPB.** The in-run rule does not reproduce the BPB gain of 119's offline `lex_only-01` (−0.0017 there). The selected stream is harder: training loss is +0.12 at update 2000.
- **CORE.** +0.0087 is just past the single-probe noise of about ±0.007. It is carried by noisy tasks (BoolQ +0.080, COPA +0.060, `bigbench_qa_wikidata` +0.044, `bigbench_operators` +0.043), against a large loss on CommonsenseQA (−0.117) and smaller ones on LSAT-AR and ARC (−0.02 to −0.03).
- **With layouts.** In the 2×2 with 119's no-mask layouts, lexsel does not add: all-stack scores −0.0097, and all-stack plus lexsel scores −0.0073.
- **Next.** Closed for submission. The pruner keeps the checkpoint, because the composite change is at or below −0.005.

Checkpoint: `out/probe/probe-1800-lexsel-01/final.pt` (sha256 prefix `b2e13078fea0c1f1`), scored with both pinned scorers.

## Analysis

### Validation evidence

[support/check_126.py](support/check_126.py) passed at date withheld; the result is in [artifacts/local-checks.json](artifacts/local-checks.json). It ran on 6,500 real documents.

- **Defaults:** run 103's lists.
- **Selection on:**
  - every kept document is a run 103 survivor;
  - in the second half, 40% of survivors are kept (target 43%), 29% of them from the band (target 33%);
  - the cost is 0.45 ms per raw document.
- **Tooling:** prepare's submission check and ruff pass.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-lexsel-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-lexsel-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-lexsel-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-lexsel-01/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-lexsel-01/eval-public.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-lexsel-01/core.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-lexsel-01/core-provenance.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-lexsel-01/core-status.json` (local output; also retained in the immutable archive)

Selected probe: `probe-1800-lexsel-01`, BPB 0.8096737558047816, CORE 0.21067812214571432. Both pinned scorers completed all 22 CORE tasks. Other attempts remain in the import analysis.

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Scored probe misses its declared criterion; both pinned scorer results and server evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
