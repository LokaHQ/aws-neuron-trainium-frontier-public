# Run 93: Fused Engram gate and host row optimizer

## Idea

Fuse run 92's Engram gates and explore host-memory row optimizer choices. Preserve the existing global-clock configuration as the current source.

## Hypothesis

Reduce Engram overhead and evaluate row-optimizer alternatives while preserving the selected model. Source and CPU checks do not establish a final device result.

## Changes

Canonical source `f892dfc3f245f46e34858fb5aaa45d4b3d30bbd500509325ec859c842a0b1c10`, inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Parent: [92-engram-unet-87](../92-engram-unet-87/report.md). Source bytes were preserved during ledger reconciliation. Full-server contract: 64 LNC2 ranks, seed42, 1024 tokens, all 6,500 permitted training shards, fresh initialization and 14,400 seconds for full validation.

Backbone and hashed host-memory rows initialize independently of training statistics and train through model output-loss gradients. Visit counters are training scratch. No new stored-data structure is introduced by this source inventory; final checkpoint accounting remains unverified locally.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

The current source and CPU checks define fused Engram gates, learned skip weights, raw residual scales, global host-row optimizer and disabled gradient guard. Run 94's plan cites an 800-update run 93 BPB of 0.8961755168 as a control; that secondary summary is not a completed-run export.

- [source-inventory-20261025.json](artifacts/source-inventory-20261025.json)

## Analysis

This report reconciles existing source and evidence for version control; it launches no device work. Historical CPU/device outcomes in the plan and local-checks file remain attributed summaries. Final scores are entered only where the local raw scorer output and provenance are available. Update-count diagnostics are not relabeled as fixed-budget probes. No KEEP or parent promotion is asserted.

## Conclusion

**Ledger decision:** `inconclusive`.

Existing experiment source and evidence are now indexed in the canonical ledger. Fused Engram and row-optimizer source preserved; completed-run evidence not imported.

## Next Ideas

Recover any missing terminal/scorer evidence and checkpoint handoff before drawing further conclusions.
