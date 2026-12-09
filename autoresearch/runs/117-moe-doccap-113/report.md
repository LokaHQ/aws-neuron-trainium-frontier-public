# Run 117: Uniform document exposure on MoE113

## Idea

Apply the winning local document-exposure policy to the immutable scored [MoE113](../113-moe-fast-104/report.md) source. The user requested local preparation; this run has not trained or been submitted.

## Hypothesis

Limiting long ordinary documents gives more distinct source documents per retained token at the same 1024-token model context. In a fresh 30,801,920-parameter dense proxy, uniform 2048 exposure reached **BPB 1.305065159**, versus 1.328654518 for the original prefix baseline (1.775% lower) and 1.315396598 for the previous data recipe (0.785% lower). Confirm loss was 4.253895659. These are proxy measurements, not run 117 scores. The proxy processed 227,545 documents versus 206,403 for the previous recipe. Sampling and source-format mix also changed, so source diversity alone is not established as the cause.

## Changes

[train.py](train.py) is the exact parent 113 snapshot (`4626ac02…`) with only `_weighted_rows` ordinary `add_docs` emission changed and two small helper functions added. [support/port117.py](support/port117.py) reproduces it; [support/data_policy117.py](support/data_policy117.py) defines the policy. Inference is byte-identical to 113.

Ordinary sources of at most 2048 tokens stay intact. Each longer source contributes two disjoint 1023-token spans from separate halves, each prefixed by its original BOS (2048 tokens total). Source pieces and their original weights remain paired. Existing answer-piece tokenization is preserved. Seed 42 rank-local data randomness does not consume the model RNG.

Native QA/layout extraction still receives the full original source. Its placement, context masks, row-fit logic, harvest and replay code are unchanged; replay/native lanes are uncapped. Packing, training and evaluation remain 1024. All 6500 permitted shards remain available. No fitted proxy arrays, quality ranks, embeddings, teacher or proxy loss weighting are imported.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**Prepared locally; no run 117 device execution, loss, BPB, CORE or checkpoint.** Budgets and measurements remain empty in the ledger. The imported [V5 proxy score](artifacts/local-proxy-v5-scored-summary.json), [context proof](artifacts/local-proxy-context-proof.json) and [comparison integrity](artifacts/local-proxy-comparison-integrity.json) preserve the motivating evidence. The final format-dependent alternative was rejected at 65.544M tokens: development loss 4.597706065 versus uniform-cap 4.592936575; no final BPB/checkpoint exists for it.

## Analysis

CPU preparation checks passed: [source/packing/weight checks](artifacts/local-checks.json), [4-/8-rank Gloo MoE checks](artifacts/cpu-moe-checks-01.json), [optimizer invariants](artifacts/cpu-optimizer-checks-01.log), and [every input token of the 128M proxy policy](artifacts/proxy-policy-parity-01.json). The cap helper exactly reproduces the V5 input hash inside its original sampler; production still uses parent 113 sampling. [Standalone package](artifacts/submission-20261027-01.zip), [checksum manifest](artifacts/package-manifest-20261027-01.json) and [source diff](artifacts/source-117-vs-113.patch) are ready for review. No upload or device work was performed.

See the [predeclared plan and compliance](artifacts/experiment-plan.json). Parent 113's validated local 1800s result is BPB 0.82875703284 / CORE 0.19204477853, with 0.79s median updates. There is no matched local four-hour 113 measurement. The server's current 113 working source differs; this run uses the immutable scored local snapshot and does not overwrite the server copy.

The dense proxy uses different sampling and loss weighting and omits production MoE, host memory and native lanes. Full-source tokenization/IO can cost more per retained token. Faster traversal of raw batches also advances existing batch-index taper/replay schedules, so unchanged native functions do not imply identical token-time mixture. CPU checks cannot establish native throughput or four-hour stability.

Compliance: no tensor, saved buffer or offline fitted value is added. Fresh seed 42 and model-own-loss gradient provenance are unchanged. Selection and all IO remain within the timed run, using source tokens from 00000–06499 only. CORE content and derivatives are excluded. Actual checkpoint eligible/nonparameter bytes remain pending; the 1 GiB allowance must be checked after execution. Both pinned scorers remain required for a future real checkpoint; the local proxy CORE waiver does not apply to server runs.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

[Project checks](artifacts/project-checks-01.log) and [local handoff receipt](artifacts/handoff-checks-01.json) passed. Runs115/116 were imported with immutable snapshots;115 was still active and its complete stopped-run handoff remains pending. [experiment plan](artifacts/experiment-plan.json) pins the exact source and execution limits.

Local preparation only. The matched 1800s falsifier is BPB at most 0.826757033 and CORE at least 0.187044779, with successful numerical/finalization checks. No automatic queue is created.

## Next Ideas

First assess this exact cap-only port under an authorized matched probe. Decide any later work from its measured quality and ingestion throughput; no further candidate is queued.
