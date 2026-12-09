# Run 94: Compacted count memory with redundancy pruning

## Idea

Run 93's build plus run 81's <= 1 GiB count memory: unlimited count scratch during training (orders 6/8/12, one candidate token and a 1-7 confidence per hashed context), features (candidate, count) indexing gradient-trained rows of three count heads in blocks 0-2; at the end the scratch is compacted to 940 MB, keeping only entries that change the prediction of their shorter context (redundancy pruning, a cheap entropy-pruning proxy).

## Hypothesis

Counts recover part of run 80's count-table gain (run 81 proxy: -0.005 to -0.015 BPB) on top of run 92/93's CORE gain; pruning keeps more informative entries per byte (order 8: 93% of gated entries were redundant at 800 updates).

## Changes

Canonical source `e84f2ce090df27cc039c3d69bc1a17147ad272b8fff72b3ebac83762705a43a0`, inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Parent: [93-rowopt-fused-92](../93-rowopt-fused-92/report.md). Source bytes were preserved during ledger reconciliation. Full-server contract: 64 LNC2 ranks, seed42, 1024 tokens, all 6,500 permitted training shards, fresh initialization and 14,400 seconds for full validation.

**trained parameters:** ~0.69B dense backbone, 34.36B zero-initialized hashed host rows and the count heads' rows (zero-initialized), all changed only by the model's backpropagated loss; gate scalars and skip weights likewise

**stored data:** compacted count tables 940,000,000 bytes (persistent buffers countmem.{0,1,2}.table) plus ~tens of KB of other non-parameter bytes; within the 1 GiB allowance (AWS reply 2: scratch discarded, saved count data counts toward 1 GiB)

**scratch:** ~206 GB of count tables and the per-row visit counters live in /dev/shm during training and are deleted; never written to final.pt

**fitted values:** None from outside the run; count tables and their pruning are computed inside the timed run on shards 00000-06499; orders, gates, slot counts and the pruning rule are hand-set

**training text:** Run 62/75's document selection on shards 00000-06499 unchanged

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `full`.

The plan records bpb94-01 at 800 updates: BPB 0.8959794123, 0.78 s/update, with compaction and serialization. Run 95's plan separately summarizes run 94 full-14400-01 at BPB 0.7137198042 / CORE 0.2972492356. Those secondary summaries are retained; absent raw scorer/provenance exports, no full-budget result is added to the ledger.

- [experiment-plan.json](artifacts/experiment-plan.json)
- [local-checks.json](artifacts/local-checks.json)

## Analysis

This report reconciles existing source and evidence for version control; it launches no device work. Historical CPU/device outcomes in the plan and local-checks file remain attributed summaries. Final scores are entered only where the local raw scorer output and provenance are available. Update-count diagnostics are not relabeled as fixed-budget probes. No KEEP or parent promotion is asserted.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `inconclusive`.

Existing experiment source and evidence are now indexed in the canonical ledger. Count-memory source/probe summaries preserved; final raw scorer export remains pending.

## Next Ideas

Recover any missing terminal/scorer evidence and checkpoint handoff before drawing further conclusions.
