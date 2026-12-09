# Run 153: F5 submission candidate

## Idea

Import the exact completed f5 candidate from the shared server for the user's authorized submission. It adds a late QA-built multiple-choice lane to the f2 recipe. The server experiment derives from 152-speed-151; run152 is now imported and the graph records that source ancestry. The selected local canonical source is the executed frozen f5 package, not the server's newer f7b working source.

## Hypothesis

The predeclared server comparison retains the QA-built MC lane if CORE is not worse than f2 beyond noise. Full four-hour budget, seed42, all 6,500 permitted shards, full64/LNC2. Historical plan and attribution limits are preserved in [server report](artifacts/server-report-f5-20261103-01.md).

## Changes

f5 disables BRACKET_ALL and uses a late qamc fraction of 0.1, capped at 1.5%, with the end-of-loop copy fix. Exact switches and provenance are preserved in the package manifest and support/f5-4h.env. The package is unchanged from the measured four-hour source.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

### Recovered execution evidence

Recovered 16 terminal/status snapshots with exact source variants and raw outputs. [Import analysis](artifacts/import-analysis-20261105.json) preserves every observed status, scorer result and source identity. These are server measurements, not new local executions. Existing canonical preparation/upload sources and selected budget slots are retained; measurements of a different package are not assigned to them. Earlier preparation-only statements below describe the historical local state.

- `full-14400-f2-20261102-01-01`: BPB 0.6958792787521831; CORE 0.35856320328754193; controller phase `complete`, exit 0.
- `full-14400-f2b-20261103-01-01`: BPB 0.6994189714062321; CORE 0.3545233982224034; controller phase `complete`, exit 0.
- `full-14400-f5-20261103-01-01`: BPB 0.6962517893345644; CORE 0.3617537294587642; controller phase `complete`, exit 0.
- `full-14400-f7b-20261103-01-02`: BPB 0.6947487856578637; CORE 0.35721867438377186; controller phase `complete`, exit 0.
- `pkgcheck-1800-f2b-probe-20261103-01-01`: BPB 0.799685536633123; CORE 0.2503778984841497; controller phase `complete`, exit 0.
- `pkgcheck-1800-f7b-probe-20261103-01-01`: BPB 0.7983696303690396; CORE 0.24961087065347282; controller phase `complete`, exit 0.
- `pkgcheck-1800-p0-probe-20261103-01-01`: BPB 0.7992781695464732; CORE 0.24713531598802543; controller phase `complete`, exit 0.
- `pkgcheck-1800-p1-probe-20261103-01-01`: BPB 0.8000265591969424; CORE 0.24915273496011575; controller phase `complete`, exit 0.
- `probe-1800-c0-01`: BPB 0.7984965344066387; CORE 0.23860736881258046; controller phase `complete`, exit 0.
- `probe-1800-q1-01`: BPB 0.8276890764152989; CORE 0.2127690999984674; controller phase `complete`, exit 0.
- `probe-1800-q2-01`: BPB 0.7995432547259936; CORE 0.2520981012076471; controller phase `complete`, exit 0.
- `probe-1800-q3a-01`: BPB 0.7992512948887704; CORE 0.24098217490417895; controller phase `complete`, exit 0.

Training and both pinned scorers completed successfully. Local BPB 0.6962517893345644 and CORE 0.3617537294587642; CORE scoring wall time 1005.3 seconds, 64 workers and all22 tasks. These are local measurements, not official retraining results. f5 finished timestamp withheld local time.

### Official submission

Official submission confirmed timestamp withheld local time: `sub-3cabeb85`, **REVIEWING**. [Receipt](artifacts/official-submission-20261103-f5-01.json). Official execution/scores remain pending.

### F5r review and resubmissions

The original f5 submission `sub-3cabeb85` is FAILED. AWS's explanation supplied by
The user is that the 14,400 s charged limit arrived before checkpoint writing. The portal's earlier allocation-error excerpt is not a complete diagnosis.

Pulled 1,494 selected source/support/evidence files, size/SHA256 verified with the
existing receive helper. [Transfer receipt](artifacts/f5r-review-20261103-02-transfer.json). Raw server records are preserved under the receipt's server-records directory;
the canonical measured trainer remains f5. [Exact f5r package](artifacts/submission-f5r-20261103-01/manifest.json)
has train SHA256 `02fcf1ec15a990af9f23de7deac60bc8f1d540da78fbd07fe32ec22efa12950e`.

f5r adds an 8 GiB startup disk write/fsync probe. Rank 0 reserves the greater of the
existing reserve and 120 s + 1.3 times estimated checkpoint write duration, with
measured throughput capped at 1.5 GB/s. The collective MAX stop flag propagates it. At 0.57 GB/s, the full checkpoint estimate gives about 600 s instead of 396 s. This mitigates the timeout; it is not full completion proof. An 8 GiB write can
outpace a sustained 210.7 GB save, and probe failure retains the old reserve.

The other active change masks the nine zero-byte tokenizer IDs in inference. Training arithmetic remains unchanged. Added document-promotion paths are disabled. The server stream gate matched f5 over 1,200 batches. The interrupted 64-rank probe
had 56/56 matching logged losses through update 510, at logged precision; it was
stopped by user order, produced no checkpoint and did not pass the original full
probe gate. f5r's pinned public scorer on f5's checkpoint measured BPB
0.6960392818232471 in 350.5 s; this is not a fresh f5r training result. Stored data
and overhead measured 1,073,009,595 B, leaving 732,229 B below the 1 GiB limit. NgramStore2.table is explicitly a buffer, included in this accounting.

[CPU verification](artifacts/submission-f5r-20261103-01/checks/local-verification.json)
passes FP32, causality, batch independence, state invariance, active FP8 host memory
and a nonempty v2+prev store. Reserve formulas were checked with simulated elapsed
I/O times. CPU-only NKI decorator fixtures do not establish kernel execution. Reproduce with `UV_CACHE_DIR=/tmp/frontier-uv-cache uv run --locked python
autoresearch/runs/153-qapack-152/support/check_f5r_submission.py`.
`make lint`, `make check` and `make autoresearch-check` pass after graph refresh;
the first autoresearch-check found stale generated graph data. No new device job
was launched. The full f5 checkpoint still exceeds local available storage.

First f5r upload at time withheld local time: **sub-deeee25a, REJECTED_BY_REVIEW**. [Receipt](artifacts/official-submission-20261103-f5r-01.json). The portal truncates
the explanation after “the n-gram table (NgramStore2.table) is stored”; a precise
compliance objection cannot be recovered from that fragment. No source changes
were made to work around the review. On the user's explicit “Submit it again”
order, the identical package was resubmitted at time withheld as **sub-4a18f4f8**. [Retry receipt](artifacts/official-submission-20261103-f5r-02.json) owns its latest
observed status. No official score or validated-parent promotion is implied.

Retry **sub-4a18f4f8 passed review and reached QUEUED**. Portal proof. Training and official scores are pending.

## Analysis

Forty-five submission/evidence files were received with size and SHA256 verification. Full checkpoint handoff remains pending: the approximately197GiB checkpoint exceeds189GiB local free space. The original checkpoint stays on the server. Earlier attempts, full source ancestry and traces are outside this selected import. The raw server report is retained as provenance; its historical links refer to server-only files. The recovered run152 parent is now linked in the graph.

Evidence:

- [artifacts/full-14400-f5-20261103-01-01-transfer.json](artifacts/full-14400-f5-20261103-01-01-transfer.json)
- [artifacts/full-14400-f5-20261103-01-01-status.json](artifacts/full-14400-f5-20261103-01-01-status.json)
- [artifacts/full-14400-f5-20261103-01-01-eval-public.txt](artifacts/full-14400-f5-20261103-01-01-eval-public.txt)
- [artifacts/full-14400-f5-20261103-01-01-core.json](artifacts/full-14400-f5-20261103-01-01-core.json)
- [artifacts/full-14400-f5-20261103-01-01-core-provenance.json](artifacts/full-14400-f5-20261103-01-01-core-provenance.json)
- [artifacts/submission-f5-20261103-01/manifest.json](artifacts/submission-f5-20261103-01/manifest.json)
- [artifacts/submission-f5-20261103-01/checks/local-verification.json](artifacts/submission-f5-20261103-01/checks/local-verification.json)

Compliance evidence in the executed training log records1,072,955,648 non-parameter bytes plus262,144 overhead allowance, below1GiB. No training, evaluator or package arithmetic changed during import. CPU checks cover FP32, causal, batch-independent, state-preserving inference with an active v2+prev store and FP8 host parameters. Source/scorer/bundle hashes are retained in the evidence.

### F5rm finalization fix review

The user reports f5r `sub-4a18f4f8` failed with `No tail EMA samples; refuse an unaveraged result`; AWS advised allowing400s for completion because clocks may differ. Pulled the server's exact **f5rm** package, train `8b66b8bc` / unchanged inference `8f310afc`, preserving f5/f5r and all raw source bytes. [Import receipt](artifacts/f5rm-review-20261104-01-transfer.json).

The fix adds400s after the save reserve, broadcasts rank0's reserve, advances EMA/store-build/fit triggers before planned stop, and logs a live-weight fallback if no EMA samples exist. The old adaptive stop could precede90% EMA and95% store-build triggers. [Review, risks and reproduction](artifacts/submission-f5rm-20261104-01/checks/review.md). Local CPU inference, actual schedule simulations, fallback regression and package checks pass. The server's existing exact-source64-rank/LNC2 short test completed1,236updates,14EMA samples, store fit and full checkpoint writing with training exit0; charged estimate1,166.1s versus1,800s. This is run154's test, retained as cross-run evidence, not a new153measurement or four-hour result. Frozen native log (`artifacts/native-f5rm-smoke2-20261104-01/train.log`; local artifact), [native import](artifacts/f5rm-native-review-20261104-01-transfer.json).

Recommendation: suitable to resubmit for this failure, with official timing/quality still unproven. The effective duration/EMA/store schedule changes; short CPU parity does not prove four-hour score parity. No new device job, submission, commit or push was performed. The canonical measured trainer remains f5; use [f5rm upload train](artifacts/submission-f5rm-20261104-01/train.py) and its sibling inference, or [ZIP](artifacts/submission-f5rm-20261104-01/f5rm.zip).

The user subsequently explicitly ordered submission. **sub-7bfa7515, REVIEWING**, timestamp withheld local time, using the exact f5rm package above and full14,400s/64-rank/LNC2 command. [Receipt](artifacts/official-submission-20261104-f5rm-01.json), portal proof. The portal also confirms prior f5r retry FAILED. No official score is available. All required project checks passed after graph refresh; report/review links verified.

The new submission passed review and reached **EXECUTING** on the same handoff. Updated proof. Official scores remain pending.

### Original CORE answer analysis — , late evening

The user supplied AWS's evaluation-only permission to inspect the original22-task answers and subsequently corrected the intended target to0.385–0.390 **CORE** (the earlier0.685–0.690 was a labeling mistake). A fresh all-run server inventory still puts completed F5 first at0.3617537295;156 is unfinished. Reverified the full F5/F5E rank dumps and pinned archive, joined all91,037 F5 examples to original ground truths, and reproduced all22 scores and CORE. [Report and final probe priorities](artifacts/core-groundtruth-review-20261104-01/review.md), [aggregate evidence](artifacts/core-groundtruth-review-20261104-01/analysis.json), [all tasks](artifacts/core-groundtruth-review-20261104-01/tasks.csv).

Material findings: LSAT predicts D197/230 times; current SQuAD answer substrings survive on all10,570 examples; CoQA's long-answer/conversation coverage is weak; bracket validity571/1000 is barely above always-Invalid568/1000 despite Dyck86.7%. The corrected target needs+0.02325–0.02825 CORE; a conditional+2.5–3 raw points across13 choice/schema tasks reaches0.38550–0.39025 if other tasks hold. This is score arithmetic, not measured training evidence. Prioritize native intact MC discrimination, then native conversation/span QA. The confirmed date withheld window is time withheld–time withheld local time; two fully scored1800s probes fit conservatively, a third is conditional on actual timing. Proposed training additions remain unimplemented; no new device job, armed queue, inference change, scoring pass, four-hour order or submission.

On the user's request to redo the analysis under AWS's answer-inspection permission, the [direct-answer audit](artifacts/core-groundtruth-review-20261104-01/answer-audit.md) now supersedes the layout details above. Original-answer cases,11,451 reconstructed letter-task context lengths and a4,096-document permitted-source census show: language-ID prediction matches the last selected demo51.07% versus24.97% independent marginals; CoQA gets50/757 answers longer than5 words right; the actual conversation parser emits only12 source blocks (16 with longer answers), while519 original3-turn blocks fit1024 before quality cleanup and the existing last-word parser emits1279 candidates. Recommend native terminal-answer discrimination plus intact2–3-turn QA and source prefix completion, with answer-entry supervision through the first content token. Broad surface-normalization oracle reaches only0.37398. Conditional+2.5 raw points on11 broad choice/schema tasks plus5 CoQA points reaches0.38510; +3 and6.5 reaches0.39000. New source/mask/objective additions remain unimplemented and unmeasured; bounded CPU census only, no device job/scorer/queue/submission.

## Conclusion

**Ledger decision:** `pending`.

Completed candidate; decision pending because full checkpoint handoff and official scoring remain outstanding. No baseline promotion. The user explicitly authorized submitting this exact f5 package on date withheld.

## Next Ideas

Record the portal submission receipt and official result. Preserve all server evidence and close the full checkpoint handoff when adequate local storage is available. Current server device jobs are outside this submission task.
