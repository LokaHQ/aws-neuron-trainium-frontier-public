# Run 98: Answer-weighted text layouts and compressed host memory

## Idea

Run 97 (1.0B-row tagged OM, no doc mask) with run 97's layouts replaced by answer-weighted re-laid permitted text (Codex consultation, artifacts in run 97): bracket closings from single real spans (2-6 real closers), native Q&A line pairs (half verbatim, half Prompt:/Response:), phrase repetition (1-8 words), cloze (64-192 words then the next 1-4), Q&A pages (>= 2 pairs) replayed 3 times (128/384/768 batches later); answers weight 8, setups/labels/separators and BOS targets 0, ordinary 1; answers supervised only with their setup in the row; quotas 0.5/0.75/0.125/0.375/1.25 % of tokens, tapered to a third over the last 10%.

## Hypothesis

Run 97 4 h: dyck +0.117 and commonsense_qa +0.201 vs run 92 but squad -0.048 and BPB +0.0012 (re-laid tokens displaced natural text; copied recall gave easy tokens). Weighting only the answers and dropping copied recall should keep the CORE gains at lower BPB cost.

## Changes

Canonical source `4117d99d56e025f1ff8eee75c88daede6fe42b75e81f0f0636249b7b1a19225d`, inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Parent: [97-omscale-93](../97-omscale-93/report.md). Source bytes were preserved during ledger reconciliation. Full-server contract: 64 LNC2 ranks, seed42, 1024 tokens, all 6,500 permitted training shards, fresh initialization and 14,400 seconds for full validation.

**trained parameters:** as run 96: backbone, 8 hashed heads (34.36B), OM rows (1,006,632,960 x 64 bf16 = 64.4B parameters) and 4 OM gains; zero/constant/random init, changed only by backpropagated next-token loss; OM row claims decided by tags and a training-only count scratch, never reset or count-initialized

**stored data:** OM tags 1,006,632,960 uint8 bytes + ~27 KB (+131 KB if CANON were on) < 1,073,741,824

**training text:** run 62/75 selection on shards 00000-06499; re-laid examples contain only permitted text (masked, truncated, reordered, repeated, whitespace-separated) and our fixed labels Sequence:/Closing:/Prompt:/Response:/Phrase:/Twice:/Three times:/Four times:/Next:; native Q&A pairs are the documents' own question and answer lines; no generated or computed text, no CORE content or CORE label words. Loss weights only scale the model's own next-token loss (masking is permitted). Label wording to be confirmed with AWS before any submission.

**constants:** codebook and hash multipliers from fixed seeds; no fitted values from outside the run

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

The plan records 800-update bpb98-01 BPB 0.8983777742 / CORE 0.1398144674 versus control 0.9003399903 / 0.1346485358. The first four-hour attempt was stopped by the user during startup before an optimizer step. Later compression/speed profiles are summarized in local-checks.json; no completed four-hour result exists in this checkout. Run 99 builds on the exact current source.

- [experiment-plan.json](artifacts/experiment-plan.json)
- [local-checks.json](artifacts/local-checks.json)

## Analysis

This report reconciles existing source and evidence for version control; it launches no device work. Historical CPU/device outcomes in the plan and local-checks file remain attributed summaries. Final scores are entered only where the local raw scorer output and provenance are available. Update-count diagnostics are not relabeled as fixed-budget probes. No KEEP or parent promotion is asserted.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `inconclusive`.

Existing experiment source and evidence are now indexed in the canonical ledger. Weighted layouts and compressed host-state source preserved; first full run interrupted; no final scores.

## Next Ideas

Recover any missing terminal/scorer evidence and checkpoint handoff before drawing further conclusions.
