# 125-relpack-103: related documents next to each other

Run 103 (`../103-layouts-noom-97/report.md`; local artifact)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 2 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; local artifact): putting related documents in one context. The evidence:

- In-Context Pretraining ([arXiv:2310.10638](https://arxiv.org/abs/2310.10638)), which uses an external retriever that our rules exclude. Ours is lexical and computed in the run.
- BM25-grouped packing ([arXiv:2402.13991](https://arxiv.org/abs/2402.13991)), which raised 1.3B in-context learning from 63.5 to 70.9.

## Change

support/port125.py (`support/port125.py`; local artifact) writes `train.py` from run 103's source. With `R125_RELPACK=N`, each rank holds N documents of prepare's batches and reorders them before release.

- **Vectors:** in-buffer TF-IDF over hashed lower-case words, with function words dropped.
- **Ordering:** a greedy nearest-neighbour chain over the cosine of those vectors.
- **Near duplicates:** cosine above 0.9 is chained only when nothing else is left.
- **Release:** the same documents come back in batches of the original sizes.

Run 103's contiguous stream packer then places related documents side by side.

## Checks

support/check_125.py (`support/check_125.py`; local artifact) passed at date withheld; the result is in artifacts/local-checks.json (`artifacts/local-checks.json`; local artifact).

- **Defaults:** the reader is wrapped only when the switch is set, and selection equals run 103's.
- **Ordering:** on 1,024 real documents the chain is a deterministic permutation with no avoidable near-duplicate link. It raises the mean adjacent cosine from 0.042 to 0.141, at 0.61 ms per document.
- **Batches:** re-released with prepare's sizes and epochs, holding the same documents.
- **Tooling:** prepare's submission check and ruff pass.

## Plan

The plan was declared before any device run, in artifacts/experiment-plan.json (`artifacts/experiment-plan.json`; local artifact): one 1,800 s probe, `relpack1024-01`, against 114 `probe-1800-ctl-01`.

It passes when the composite change is at most −0.006 and it runs at least 2,190 updates. One risk is recorded: the public BPB windows are validation rows in natural order, so BPB may lose a little.

## Results

**`relpack1024-01`: negative. Both criteria fail.**

Attempt `probe-1800-relpack1024-01` ran on date withheld from time withheld to time withheld with phase `complete`.

| | Updates | Loss at 100 / 300 / 1000 / 2000 | Val BPB | CORE |
|---|---|---|---|---|
| 114 `probe-1800-ctl-01` | 2,226 | 4.009 / 3.187 / 2.861 / 2.577 | 0.806055 | 0.2020 |
| 125 `probe-1800-relpack1024-01` | 2,099 | 3.943 / 3.314 / 2.871 / 2.559 | 0.810575 | 0.1818 |
| Change | −5.7% | | +0.0045 | −0.0202 |

- **Criteria.** The composite change is +0.0337, against at most −0.006 required. The run made 2,099 updates, against at least 2,190.
- **An easier stream that does not transfer.** By update 2000 the training loss is 0.018 below the control's, because the related document next door makes the stream easier to predict. Held-out BPB still loses 0.0045, and CORE loses 0.0202, about three noise bands.
- **Speed.** Reordering in the loader costs 127 updates. The slow updates (1.0–1.4 s) come mostly in the first ~230.
- **Next.** Closed. Related-document packing at this buffer size does not help this model at this budget.

Checkpoint: `out/probe/probe-1800-relpack1024-01/final.pt` (sha256 prefix `e47b3001d2344744`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.
