# Run 127: Case-canonical memory keys

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 7 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; server reference, absent from this local snapshot): Engram's tokenizer compression ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372)). Run 103 already contains this as its CANON path, which is off by default.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): one 1,800 s probe, `canon-01`, against 114 `probe-1800-ctl-01`.

It passes when val BPB is at least 0.0010 below the control's and CORE is no more than 0.007 below it.

## Changes

### Implementation

[support/port127.py](support/port127.py) makes run 103's CANON path reachable through `R127_CANON=1`, because the probe launcher refuses `R97_*` switches.

- **Keys:** the 8 hashed heads hash canonical token ids. Each id becomes the smallest id with the same NFKC-normalized, lower-cased text, which leaves 26,792 classes.
- **Effect:** case variants pool their updates into one row.
- **Config:** `GPTConfig.hostmem_canon` already stores the setting for scoring.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**`canon-01`: negative. Case-canonical memory keys make no difference on run 103's recipe.**

Attempt `probe-1800-canon-01` ran from time withheld on date withheld to time withheld on date withheld with phase `complete`. The model config logs `hostmem_canon: True`.

- **114 `probe-1800-ctl-01`** — Updates: 2,226; Loss at 100 / 300 / 1000 / 2000: 4.009 / 3.187 / 2.861 / 2.577; Val BPB: 0.806055; CORE: 0.2020
- **127 `probe-1800-canon-01`** — Updates: 2,221; Loss at 100 / 300 / 1000 / 2000: 4.008 / 3.186 / 2.861 / 2.576; Val BPB: 0.806047; CORE: 0.1959
- **Change** — Updates: −0.2%; Loss at 100 / 300 / 1000 / 2000: within 0.004; Val BPB: −0.00001; CORE: −0.0061

- **BPB fails.** −0.00001, against at least −0.0010 required. The composite change is +0.0088.
- **CORE.** −0.0061 is inside the single-probe noise of about ±0.007.
- **Next.** Closed.

Checkpoint: `out/probe/probe-1800-canon-01/final.pt` (sha256 prefix `264101f7813ffb86`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.

## Analysis

### Earlier evidence

Run 105's batch screened this change at 2,000 updates, without scorers. The decision-window loss was −0.0024 against `ctl-01`.

### Validation evidence

[support/check_127.py](support/check_127.py) passed at date withheld; the result is in [artifacts/local-checks.json](artifacts/local-checks.json).

- **The switch:** unset, CANON is off, as in run 103. With `R127_CANON=1`, CANON is on and `hostmem_canon` is True.
- **Tooling:** prepare's submission check and ruff pass.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-canon-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-canon-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-canon-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-canon-01/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-canon-01/eval-public.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-canon-01/core.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-canon-01/core-provenance.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-canon-01/core-status.json` (local output; also retained in the immutable archive)

Selected probe: `probe-1800-canon-01`, BPB 0.8060468486621113, CORE 0.1959328224257278. Both pinned scorers completed all 22 CORE tasks. Other attempts remain in the import analysis.

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Scored probe misses its declared criterion; both pinned scorer results and server evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
