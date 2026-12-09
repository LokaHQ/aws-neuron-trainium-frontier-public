# Run 99: Passage-preserving Q&A on run 98

## Idea

Preserve a document's passage and consecutive native Q&A pairs as one contiguous permitted-text slice. Build on run 98's weighted layouts and compressed output-memory implementation.

## Hypothesis

Keeping passage context with native answers could improve passage-based capability scores without material BPB loss. No run 99 final scores exist at submission.

## Changes

Exact source SHA256 `921e40719bdc5945248a29053df2de0c618f3f36e0d172eeca84a390a6caa5f6` and inference SHA256 `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3` match the running full-14400-01 server preflight. No training/inference bytes changed for submission. Use seed 42, full 64 ranks/LNC2, 14,400 seconds, sequence 1024, batch 16, all 6,500 permitted shards. Run 99 adds passage-preserving Q&A blocks to run 98; half the native-Q&A quota becomes contiguous passage/question/answer slices, with only existing answers supervised. Immediate parent is run 98's working source; the graph now records that exact parent after the missing run 98 ledger row was reconciled.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

The user explicitly ordered submission on date withheld. Official **sub-ef827431** accepted at **time withheld local time**, pipeline triggered, **UPLOAD_PENDING → REVIEWING**. Local full-14400-01 started timestamp withheld and remains in progress at submission. Local and official BPB/CORE are null; full-size scorer timing and final checkpoint size are unmeasured.

- [experiment-plan.json](artifacts/experiment-plan.json)
- [local-checks.json](artifacts/local-checks.json)
- [submission-source-evidence-20261025.json](artifacts/submission-source-evidence-20261025.json)
- [official-20261025-01.json](artifacts/official-20261025-01.json)
- [submission-20261025-01.zip](artifacts/submission-20261025-01.zip)
- [official-submission-20261025-01.json](artifacts/official-submission-20261025-01.json)
- official-submitted-20261025-01.png.withheld.md
- official-status-20261025-01.png.withheld.md

### Ten-minute watch

On the user's order, monitored sub-ef827431 from time withheld through time withheld local time. The portal showed EXECUTING throughout; no failure was reported. Scores remain pending. Monitoring ended after the requested window.

### Completed local and official results

Official **sub-ef827431 is SCORED**, verified at **time withheld local time**. The exact portal success message reports BPB **0.718168185799** and CORE **0.292402908725**.

**Metric:**

- **BPB (lower is better)** — Local full-14400-01: 0.717587778; Official sub-ef827431: 0.718168186; Official minus local: +0.000580408
- **CORE (higher is better)** — Local full-14400-01: 0.302834113; Official sub-ef827431: 0.292402909; Official minus local: -0.010431204

Official CORE is **1.043120 percentage points lower**. Both metrics are worse in the organizer run. Source and inference hashes match the uploaded archive and local preflight; this compares independent training executions of the same source. Local BPB uses dev shard06542 and official BPB uses organizer held-out data, so the BPB difference combines training and evaluation-data differences. The portal exposes no per-task CORE breakdown, training log or official checkpoint to isolate the cause of the CORE gap.

Local full-14400-01 completed **17,721 updates / 18,581,815,296 tokens**. Both fixed scorers completed; full22-task CORE wall **868.77s**, public BPB evaluation **283.91s**. All eight files in the existing authenticated SSM export were rechecked against their SHA256 and sizes; the CORE bundle and scorer source hashes match the pins. The checkpoint is **102,993,285,328 bytes**, with **1,006,678,932 non-parameter bytes**, within1GiB with **67,062,892 bytes headroom.

At API update **date withheld**, Loka remains **rank5/10**, represented by **run75 `sub-b34e061a-rq1`**, BPB0.728845630, CORE0.302579932, composite0.147816020. Run99 is scored but has not replaced the public team entry. First remains shiv, BPB0.673382608/CORE0.366640893.

- [full-14400-01.json](artifacts/full-14400-01.json)
- [full-14400-01-evidence-20261025.json](artifacts/full-14400-01-evidence-20261025.json)
- [official-result-20261025-01.json](artifacts/official-result-20261025-01.json)
- [official-result-20261025-01.txt](artifacts/official-result-20261025-01.txt)
- official-result-20261025-01.png.withheld.md
- [leaderboard-20261025-01.json](artifacts/leaderboard-20261025-01.json)
- [leaderboard-standing-20261025-01.json](artifacts/leaderboard-standing-20261025-01.json)

## Analysis

CPU checks passed: check_ctxqa99 provenance/masks/quotas; check_98 output memory, gradient/export parity, compressed state and layouts using the torch fallback; disposable checkpoint round-trip, frozen fp32 linear/logit inference, causality, batch independence, determinism and worker contract. The native host extension was unavailable locally because its configured server build path is inaccessible. At submission, make lint and make check passed while make autoresearch-check and graph regeneration were blocked by existing missing ledger rows. During the date withheld repository handoff, all six missing rows/reports were reconciled from existing evidence; make autoresearch-check, graph validation and the TypeScript/Vite build now pass. The rendered run 99 drawer and report show sub-ef827431 and the saved EXECUTING observation. [Merge validation](artifacts/merge-validation-20261025.json).

The submitted tables initialize without training statistics and train through model output-loss gradients; count scratch is discarded. Saved OM tags are 1,006,632,960 bytes plus small metadata/buffers, below 1 GiB by plan; actual final checkpoint accounting remains pending. Fixed-label wording is unconfirmed by AWS; the prior run 97 waiver is retained in memory. The package has no checkpoint and does not claim completed-run validation.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [official-monitor-20261025-01.json](artifacts/official-monitor-20261025-01.json)

## Conclusion

**Ledger decision:** `inconclusive`.

Official sub-ef827431 is SCORED and trails the exact-source local run on both metrics. The public team entry remains run75, rank5/10.

## Next Ideas

Complete the pending checksum-verified checkpoint handoff. The aggregate official CORE result cannot establish which tasks or training differences caused the gap; organizer per-task results and execution logs would be required. No automatic retry or new training is queued by this comparison.
