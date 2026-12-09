# Run 125: Related documents next to each other

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 2 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; server reference, absent from this local snapshot): putting related documents in one context. The evidence:

- In-Context Pretraining ([arXiv:2310.10638](https://arxiv.org/abs/2310.10638)), which uses an external retriever that our rules exclude. Ours is lexical and computed in the run.
- BM25-grouped packing ([arXiv:2402.13991](https://arxiv.org/abs/2402.13991)), which raised 1.3B in-context learning from 63.5 to 70.9.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): one 1,800 s probe, `relpack1024-01`, against 114 `probe-1800-ctl-01`.

It passes when the composite change is at most −0.006 and it runs at least 2,190 updates. One risk is recorded: the public BPB windows are validation rows in natural order, so BPB may lose a little.

## Changes

### Implementation

[support/port125.py](support/port125.py) writes `train.py` from run 103's source. With `R125_RELPACK=N`, each rank holds N documents of prepare's batches and reorders them before release.

- **Vectors:** in-buffer TF-IDF over hashed lower-case words, with function words dropped.
- **Ordering:** a greedy nearest-neighbour chain over the cosine of those vectors.
- **Near duplicates:** cosine above 0.9 is chained only when nothing else is left.
- **Release:** the same documents come back in batches of the original sizes.

Run 103's contiguous stream packer then places related documents side by side.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**`relpack1024-01`: negative. Both criteria fail.**

Attempt `probe-1800-relpack1024-01` ran on date withheld from time withheld to time withheld with phase `complete`.

- **114 `probe-1800-ctl-01`** — Updates: 2,226; Loss at 100 / 300 / 1000 / 2000: 4.009 / 3.187 / 2.861 / 2.577; Val BPB: 0.806055; CORE: 0.2020
- **125 `probe-1800-relpack1024-01`** — Updates: 2,099; Loss at 100 / 300 / 1000 / 2000: 3.943 / 3.314 / 2.871 / 2.559; Val BPB: 0.810575; CORE: 0.1818
- **Change** — Updates: −5.7%; Loss at 100 / 300 / 1000 / 2000: —; Val BPB: +0.0045; CORE: −0.0202

- **Criteria.** The composite change is +0.0337, against at most −0.006 required. The run made 2,099 updates, against at least 2,190.
- **An easier stream that does not transfer.** By update 2000 the training loss is 0.018 below the control's, because the related document next door makes the stream easier to predict. Held-out BPB still loses 0.0045, and CORE loses 0.0202, about three noise bands.
- **Speed.** Reordering in the loader costs 127 updates. The slow updates (1.0–1.4 s) come mostly in the first ~230.
- **Next.** Closed. Related-document packing at this buffer size does not help this model at this budget.

Checkpoint: `out/probe/probe-1800-relpack1024-01/final.pt` (sha256 prefix `e47b3001d2344744`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.

## Analysis

### Validation evidence

[support/check_125.py](support/check_125.py) passed at date withheld; the result is in [artifacts/local-checks.json](artifacts/local-checks.json).

- **Defaults:** the reader is wrapped only when the switch is set, and selection equals run 103's.
- **Ordering:** on 1,024 real documents the chain is a deterministic permutation with no avoidable near-duplicate link. It raises the mean adjacent cosine from 0.042 to 0.141, at 0.61 ms per document.
- **Batches:** re-released with prepare's sizes and epochs, holding the same documents.
- **Tooling:** prepare's submission check and ruff pass.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-relpack1024-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-relpack1024-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-relpack1024-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-relpack1024-01/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-relpack1024-01/eval-public.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-relpack1024-01/core.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-relpack1024-01/core-provenance.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-relpack1024-01/core-status.json` (local output; also retained in the immutable archive)

Selected probe: `probe-1800-relpack1024-01`, BPB 0.8105746060474501, CORE 0.18183509863628514. Both pinned scorers completed all 22 CORE tasks. Other attempts remain in the import analysis.

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Scored probe misses its declared criterion; both pinned scorer results and server evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
