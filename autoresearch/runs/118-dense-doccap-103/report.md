# Run 118: Uniform document exposure on dense 103

## Idea

Apply run 117's uniform 2048-token ordinary-document exposure cap to the dense 19 x 1536 run [103](../103-layouts-noom-97/report.md), our best-scoring dense line. The user asked for it in chat on date withheld after run 117 tested the cap on the MoE.

## Hypothesis

Limiting long ordinary documents gives more distinct source documents per trained token at the same 1024-token context. A fresh 30.8M-parameter dense proxy reached BPB 1.305065 against 1.328655 for the original prefix baseline (1.775% lower). Run 117 applied the same cap to MoE 113 and measured public BPB 0.827693 against 0.828757 (-0.0011), short of its -0.002 criterion, so transfer to the production models is unproven. This run tests the dense parent, which has a matched 1800 s control.

## Changes

[train.py](train.py) is run 103's source (`f10fa954…`) with three anchored edits to `_stream_rows` plus two helpers, written by [support/port118.py](support/port118.py). The kept ordinary documents of each batch (the first entries after `_select_documents`) pass through the cap: at most 2048 tokens stays whole, a longer document gives two disjoint 1023-token spans, one from each half of its body, each led by the original BOS. Run 97's bracket, recall and repetition layouts, the Q&A repeat and the delayed textbook repeat are appended after them and stay uncapped. Inference is byte-identical to run 103's. Context, model, optimizer, host-memory heads, shards, ranks and seed are unchanged.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**Prepared locally; no run 118 device execution, loss, BPB, CORE or checkpoint.** The matched control is the collaborator session's 114 probe-1800-ctl-01 (run 103's selection, 1800 s, both scorers): BPB 0.806055 / CORE 0.2020 (coordination file, date withheld; artifacts are server-only).

## Analysis

[CPU checks](artifacts/local-checks.json) passed: port118 reproduces train.py exactly with only `_stream_rows` and the two helpers changed; the cap keeps a 2048-token document whole and cuts a 6001-token one into two disjoint 1024-token units, deterministically per rank; the real patched `_stream_rows` caps kept documents (3000 to 2046 tokens), leaves a 900-token document whole, and keeps the delayed Q&A replay uncapped (3000 tokens); `prepare.check_submission` and `ruff` pass. See the [plan and compliance](artifacts/experiment-plan.json).

The the collaborator session's five-shard estimate (date withheld) is that 3.8% of kept documents exceed 2048 tokens and the cap removes about 13% of ordinary tokens, about 1.15x raw text per trained token. That adds tokenization work per update. More raw batches per trained token also advance the batch-index replay and taper schedules sooner, so the layout mixture is not identical to run 103's. CPU checks cannot establish throughput or any quality effect.

Compliance: no tensor, buffer or fitted value is added; the cap is a fixed token-count rule applied during timed ingestion using source tokens from shards 00000-06499 only. CORE content and derivatives are excluded. Actual checkpoint non-parameter bytes must be rechecked after a run (run 103: 42,765).

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 3 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

Local preparation only. The matched 1800 s criterion is BPB at most 0.804055 and CORE at least 0.1970, with both pinned scorers complete and finite training. No queue is created.

## Next Ideas

Judge this exact cap-only port under an authorized matched probe, together with run 117's MoE result. If both show only a sub-0.002 BPB effect, the cap alone is not a lever and the next candidate should change which documents are shown, not only how long ones are cut.
