# Run 90: Bounded scalar depth-20 memory routes

## Idea

Run 89 attempt 05's source (77B host rows, per-head memory gains, gradient guard and commit bound, HBM levers) at 20 x 1536 blocks, with the frozen residual scale replaced by bounded learnable scalars: s0 = 0.25 + 1.35 sigmoid(3a) in [0.25, 1.6], s1 = 2 tanh(b/2) in [-2, 2], memory gains 50 tanh(c/50).

## Hypothesis

Bounded scalars remove the s0 drift without forcing s1/gains to blow up (run 89: s1 ~36, gains ~200); at 20 blocks the model runs ~0.88 s/update and learns at least as much per update as run 87 (bounded-02: 3.2587 vs run 87 3.2592 mean loss at updates 200-400; base-01 without bounds 3.2682).

## Changes

Canonical source `3ef16d950eecbed6acaca35122beda790e5bc1039d050a1622c0306d0c962af4`, inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Parent: [89-depth24-scalefix](../89-depth24-scalefix/report.md). Source bytes were preserved during ledger reconciliation. Full-server contract: 64 LNC2 ranks, seed42, 1024 tokens, all 6,500 permitted training shards, fresh initialization and 14,400 seconds for full validation.

**trained parameters:** ~0.76B dense backbone (gradient-trained, fresh seed 42) plus 76,348,416,000 zero-initialized host-memory row values trained only by the model's backpropagated output loss (unchanged from 87-89)

**checkpoint:** ~152.7 GB bf16 rows + ~3 GB fp32 backbone, within trained-parameter bytes + 1 GiB

**stored data bytes:** Unchanged (~27-37 KB of buffers/metadata)

**fitted values:** None; bounds and probe choices are hand-set hyperparameters selected on training-loss probes

**training text:** Run 62/75's document selection on shards 00000-06499 unchanged

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `full`.

The plan records 400-update loss comparisons and a four-hour launch recipe. The bounded probe mean loss at updates 200–400 was 3.2587 at 0.88 s/update. Terminal full-run records and pinned scorers are absent locally, so no final measurements are asserted.

- [experiment-plan.json](artifacts/experiment-plan.json)
- [local-checks.json](artifacts/local-checks.json)

## Analysis

This report reconciles existing source and evidence for version control; it launches no device work. Historical CPU/device outcomes in the plan and local-checks file remain attributed summaries. Final scores are entered only where the local raw scorer output and provenance are available. Update-count diagnostics are not relabeled as fixed-budget probes. No KEEP or parent promotion is asserted.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `inconclusive`.

Existing experiment source and evidence are now indexed in the canonical ledger. Bounded scalar depth-20 source and short-probe summaries preserved; final local result not imported.

## Next Ideas

Recover any missing terminal/scorer evidence and checkpoint handoff before drawing further conclusions.
