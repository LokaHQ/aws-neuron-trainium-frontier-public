# Run 62: Run 59 with text-based document selection

## Idea

Preserve the server's prepared `62-data-select` candidate and its lineage from [run 59](../59-hostmem-ema05/report.md). The server had no report at the backup time; this local report describes the retrieved files.

## Hypothesis

The prepared source tests whether deterministic selection and repetition based on training-document text properties improve the run 59 recipe. No model-quality result is available.

## Changes

The retrieved source skips documents shorter than 100 words, keeps a fixed BLAKE2b half of documents with 100–249 words, and repeats selected textbook-style documents after 50 tokenizer batches. Source and inference bytes are preserved unchanged from the server.

## Results

**Ledger status:** `running`. **Analysis stage:** `smoke`.

date withheld update: [run75](../75-hostmem-4gram/report.md), `sub-b34e061a-rq1`, supersedes run62 as the best official team result: BPB0.728845630 / CORE0.302579932, rank3/10. Run62 remains the historical control. The [common-scale comparison](../75-hostmem-4gram/artifacts/leaderboard-20261018-01.json) preserves the current public snapshot; local run62 attempts below are unchanged.

The [date withheld leaderboard snapshot](artifacts/leaderboard-20261017-01.json) confirms the original **sub-04a4a74c remains best, rank4/9**, BPB0.731585909 / CORE0.289873385; current field-dependent composite **0.511432562**.

Latest [date withheld official observation](artifacts/official-result-20261017-01.json): **sub-c60f7a1e SCORED**, BPB **0.731766367**, CORE **0.283537182**. Both metrics are worse than the original run62 submission (BPB0.731585909 / CORE0.289873385). These are official held-out scores; local budget measurements and checkpoint-handoff status are unchanged.

The [team submission queue snapshot](artifacts/official-queue-20261016-01.json) also identifies `sub-c60f7a1e` as a second, queued submission of canonical run 62, independently of the scored packaged submission `sub-04a4a74c`. The server report pins its ID and source hash. The initially unmapped IDs are resolved by the later [colleague-confirmed map](artifacts/official-submission-mapping-20261016.json): `sub-905bd2cb` → run61 and `sub-f7d027c2` → run63.

Best official submission at the historical [date withheld leaderboard refresh](artifacts/leaderboard-20261016-01.json) is **run 62**, `sub-04a4a74c`: rank **4 of 9**, BPB **0.731585909**, CORE **0.289873385**, composite **0.456755302**. The API was updated at `date withheld`. Attribution is verified against the date withheld submission receipt and the deterministically reconstructed package SHA256; document-selection functions are unchanged from canonical run 62. This public leaderboard snapshot contains no run63 score; the later colleague report maps queued submission `sub-f7d027c2` to run63. These are organizer scores, separate from the active shared-server attempt and its unmeasured local budget slots.

Official submission authorized by the user on date withheld: **`sub-04a4a74c` passed review and was QUEUED at the date withheld portal snapshot**. The [submission receipt](artifacts/official-20261015-01.json) pins the standalone source and launch command. Its package embeds batch 16 / 1,048,576 tokens, allocator/compiler LNC2 settings and frozen inference-only FP32; training, document-selection rules and canonical source bytes stay unchanged. CPU forward/backward parity, causality, batch independence, state invariance, worker metadata and all project checks passed. The same inference architecture has an existing 612.6-second FP32 CORE timing reference from run 57; the local shared-server attempt remains unscored, separate from the official result above.

Official run 62 queued (local figure; not included)

The copied [selection check](artifacts/selection-check.json) reports deterministic selection on 10,240 documents: 7,927 kept, 94.54% of words retained and 77 textbook repeats. These are the server's CPU loader diagnostics, not training or scoring results. No run 62 output existed at the snapshot.

Shared-server attempt `full-14400-01` stopped in preflight on timestamp withheld local time. [Failure evidence](artifacts/full-14400-01-preflight-failure.json) and the verified terminal export preserve the exact error: `Run source does not match recorded hash: 60-depth-grow`. No optimizer step, checkpoint, public BPB or CORE was produced. The failure is in the shared workspace validation, before run62 training. No repair or retry was launched.

## Analysis

The [complete submission map](artifacts/official-submission-mapping-20261016.json) keeps both run62 submissions separate:

**Submission:**

- **`sub-e10ca616`** — Run: [59-hostmem-ema05](../59-hostmem-ema05/report.md); Reported platform state: Scored; BPB0.7340 rounded; Provenance: Colleague mapping + existing run59 report
- **`sub-905bd2cb`** — Run: [61-depth-grow-fast](../61-depth-grow-fast/report.md); Reported platform state: Scored; BPB0.760912988 / CORE0.229483785; Provenance: Colleague mapping + authenticated portal detail
- **`sub-04a4a74c`** — Run: 62-data-select; Reported platform state: Scored; best official entry at the leaderboard snapshot above; Provenance: Verified packaged-source receipt
- **`sub-c60f7a1e`** — Run: 62-data-select; Reported platform state: Scored; BPB0.731766367 / CORE0.283537182; Provenance: Colleague mapping + canonical-source server report + authenticated portal
- **`sub-f7d027c2`** — Run: [63-edu-filter](../63-edu-filter/report.md); Reported platform state: Scored; BPB0.734008430 / CORE0.275952568; Provenance: Colleague mapping + date withheld authenticated portal

The [authenticated portal observation](../61-depth-grow-fast/artifacts/official-result-20261016-01.json) on date withheld supersedes the earlier status snapshots for run61 (now SCORED) and the second run62 submission (now EXECUTING); run63 remains QUEUED. The date withheld observation in Results supersedes the date withheld statuses for the second run62 execution and run63; original observations remain preserved. The two run62 IDs represent separate organizer executions; `sub-04a4a74c` uses the preserved submission package, while the server report pins `sub-c60f7a1e` to canonical run62. This does not establish identical submitted bytes.

Colleague-provided submission mapping (local figure; not included)

The backup receipt records SHA256 and size checks for the source, support files, CPU diagnostic and external chain script/log. The raw server ledger is retained in the immutable backup records. The local graph uses the existing `training` category and now records the terminal preflight failure with unmeasured scores. Official submission status is separate from this shared-server attempt; the portal was not rechecked during server reconciliation.

The date withheld Mac handoff preserves 35 checksum-verified server files from commit `5cc265cc62e3`. The stopped attempts `full-14400-01` and `full-14400-02` were also received with the existing export/receive helpers ([first receipt](artifacts/full-14400-01-transfer.json), [second receipt](artifacts/full-14400-02-transfer.json)). `full-14400-03` was actively training at capture time; its logs/runtime files are a point-in-time snapshot, with no terminal status, consolidated checkpoint, BPB or CORE available. Earlier failure and official-submission evidence remain intact.

## Conclusion

**Ledger decision:** `pending`.

The first two shared-server attempts stopped in preflight. Retry `full-14400-03` was actively training at the date withheld handoff snapshot. Its terminal status, checkpoint and joint scoring remain pending; all BPB/CORE budget slots remain unmeasured. The separate official submission is scored and was our best official result at that historical snapshot; run75 supersedes it in the date withheld snapshot above. Its mapping to run62 remains verified by receipt and reconstructed package hash.

## Next Ideas

Reconcile the shared workspace source-hash record before any separately authorized retry. Preserve the independent official submission record. [Run 63](../63-edu-filter/report.md) is the separately prepared content-filter candidate.
