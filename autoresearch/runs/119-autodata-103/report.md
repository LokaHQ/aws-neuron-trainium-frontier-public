# Run 119: Source-derived task layouts on dense run 103

## Idea

Submit the prepared run119 package on the user's date withheld order. It adds Input/Output and natural yes/no and multiple-choice layouts to run103's dense model and training stream. The submission is **sub-f2f20fce**, last observed **EXECUTING**; organizer scores are pending. The [submission receipt](artifacts/official-submission-20261028-01.json) pins the exact uploaded bytes.

## Hypothesis

More task-shaped examples extracted from permitted training documents can improve CORE at tolerable BPB cost. A related1800s probe improved CORE by0.025165358 (+2.5165 percentage points) against the control while increasing BPB by0.001584799. That probe used an external-feature selection mask, so it does not establish the unmasked upload's effect or four-hour stability.

## Changes

The base is [run103](../103-layouts-noom-97/report.md):19 blocks, width1536,8 host-memory heads,35,160,327,730 total parameters. Model tensors, optimizer and inference are unchanged. Training uses fresh seed42,64 LNC2 ranks, all6500 permitted shards,1024-token context and14400s; evaluation is frozen fp32.

The uploaded train.py (`out/submission-20261028-01/train.py`; local artifact) (`c395c142…`) differs from canonical [train.py](train.py) (`fffc813b…`) only through the declared [package edits](support/package_119.py): every R119 environment switch is frozen. `SELECT_MASK` is empty; the external AutoData feature bank and document masks are disabled. `SELECT_BRACKET_ALL=True`, labels are `Input:`/`Output:`, task kinds are `yesno,mc`, yes/no answers are lower-cased, negated MC questions are excluded, and `RELAID_EXTRA=16` reads additional permitted documents from the far end for layout extraction. Fixed labels and the source's own question/answer text are used; cloze/copy kinds are disabled. [Submission plan and compliance](artifacts/submission-plan-20261028-01.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `full`.

### Imported results and submission context

**date withheld handoff:** the latest completed local full run is `full-14400-fp8x2ng-01`: **BPB 0.711527726 / CORE 0.352221594**, 16,644 updates, finished scoring timestamp withheld local time. Both pinned scorers and all 22 CORE tasks are verified in the [import analysis](artifacts/import-analysis-20261101-01.json). Its executed source is [06efdf34](artifacts/sources/train_fp8n-06efdf34.py), distinct from this directory's older canonical source and the [frozen upload](artifacts/submission-fp8x2ng-20261031-01/upload/train.py). **The frozen upload was submitted as `sub-411229e3`**; [authenticated receipt](artifacts/official-submission-20261031-fp8x2ng-01.json), last observed REVIEWING. The user confirms it is queued. This handoff does not claim a fresh authenticated queue observation or an official score.

The earlier date withheld narrative and date withheld active-run notes below are historical. [Current server audit](artifacts/server-audit-20261101.md) records the later attempts and kernel incident. Work after this completed stack continues in [run 146](../146-xolt3-hm8-119/report.md), which remains unvalidated.

**Historical date withheld upload:** no exact-source local device result existed for that upload at that time. The later completed full runs are recorded in the date withheld handoff above. Related1800s measurements are retained in [probe-results.json](artifacts/probe-results.json):

**Configuration:**

- **Run103-style control (114 probe-1800-ctl-01)** — BPB: 0.806054538; CORE: 0.202008949; Relationship to upload: Comparator, not119
- **Gemini selection + Input/Output bracket layouts** — BPB: 0.807274076; CORE: 0.215857358; Relationship to upload: Uses disabled selection mask
- **Gemini selection + stacked Input/Output and fixed task layouts** — BPB: 0.807639337; CORE: 0.227174307; Relationship to upload: Closest related probe; uses disabled mask
- **Exact unmasked upload** — BPB: —; CORE: —; Relationship to upload: Official result pending

The closest probe completed2208 updates and both pinned scorers. Status (`out/probe/probe-1800-relaid-stack-bio-tmfix-01/status.json`; local artifact), public scorer (`out/probe/probe-1800-relaid-stack-bio-tmfix-01/eval-public.log`; local artifact), CORE (`out/probe/probe-1800-relaid-stack-bio-tmfix-01/core.json`; local artifact) and training log (`out/probe/probe-1800-relaid-stack-bio-tmfix-01/train.log`; local artifact) are local. Its checkpoint remains on the server. Budget slots stay empty because the uploaded bytes have no matching local measurement; no KEEP or parent promotion is claimed.

### active fp8x2ng official submission

Submitted **sub-411229e3**, authenticated **REVIEWING**, timestamp withheld local time. [Official receipt](artifacts/official-submission-20261031-fp8x2ng-01.json), [frozen package](artifacts/submission-fp8x2ng-20261031-01.zip), portal evidence.

The user explicitly selected the currently running `full-14400-fp8x2ng-01`: captured source `06efdf34406f525899ca47d55d4e8c585fbca43378ce405c6d5d141f1157b629`, confirmed against its preflight and active64-rank process. This variant has22 blocks,8 FP8 host tables of134,217,728×64 values, xor/span addressing, and an output n-gram store built and fitted inside the charged budget. The uploaded source `61e9ab3e9f17fc09cbd6fd290cd97bac98fae149ce992b428e2eddb10adf35fa` freezes126 R119 environment reads, including membership-dependent defaults, to the captured settings; model configuration matches exactly. Inference is unchanged (`8f310afc…`), scoring precision frozen fp32, training bf16. External selection mask is empty and `mcspan` is absent. [Captured source/settings and manifest](artifacts/submission-fp8x2ng-20261031-01/manifest.json), [submission manifest](artifacts/submission-fp8x2ng-20261031-01/submission-manifest.json), [launch command](artifacts/submission-fp8x2ng-20261031-01/launch-command.txt), [reproduction helper](support/prepare_fp8x2ng_submission.py).

The official static check and disposable CPU checkpoint/inference contract pass. A separate tiny checkpoint exercises FP8 host parameters with an active n-gram mixture: fp32 finite logits, causality, batch independence and trusted state invariance pass. CPU log (`artifacts/submission-fp8x2ng-20261031-01/cpu-check.log`; local artifact) retains initial packaging-helper failures and the final passes. Native startup reports1,072,956,032 persistent non-parameter bytes; with262,144 bytes reserved for serialization,523,648 bytes remain under1GiB. [Native evidence](artifacts/submission-fp8x2ng-20261031-01/native-readiness.json), [tensor/data/timing provenance and limitations](artifacts/submission-fp8x2ng-20261031-01/readiness-and-compliance.json). Final serialized overhead and full-size CORE timing remain unmeasured. At the date withheld submission capture, local full training was still active. It subsequently completed with the local scores above; no official scores or new parent promotion are claimed. Original sources, evidence and the active job were preserved. The source-only HTTP service and SSM tunnel were closed after hash verification.

All required project checks pass after refreshing the initially stale graph: make lint/check/autoresearch-check (`artifacts/submission-fp8x2ng-20261031-01/project-checks-final.log`; local artifact).

### d22x submission with mcspan disabled

Submitted **sub-8ee52662**, authenticated status **EXECUTING** at the receipt timestamp.

The user selected server probe `probe-1800-d22x-04-01`, label `d22x_04`. The source snapshot is `b5f4f60b5d1569638407639ab834d3ce023b09d78370a1479173415f33c5b27f`, identical to `/mnt/frontier-data/autodata-analysis/taskmix/train_lanes12.py`; inference remains `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. The probe was still training when inspected; its checkpoint and scores were unavailable and were not transferred. No local device job was launched or stopped.

The coordinator flagged one raw mcspan item with a CORE 13-gram overlap. The user explicitly chose to disable that lane: `mcspan` removed from task kinds and its cap set to zero. The submission freezes 90 R119 environment reads to captured active settings or their original defaults, preserving depth22, HBM/speed switches, xor/span hashing, lanes1/lanes2 settings and an empty external selection mask. Uploaded train SHA256 is **8f3ee1c3232ac547c26a54ac8e1ced9c26f66e1ba90ed2d0910ad3bbc0d8cc4f**. No CORE-derived overlap filter was added. This configuration is distinct from the still-running probe and earlier run119 submissions.

[Reproduction helper](support/prepare_d22x_submission.py), [original source manifest](artifacts/submission-d22x-20261031-01/manifest.json), [captured probe settings](artifacts/submission-d22x-20261031-01/probe-environment.json), [submission settings](artifacts/submission-d22x-20261031-01/submission-environment.json), [upload source](artifacts/submission-d22x-20261031-01/train-submission.py), [launch command](artifacts/submission-d22x-20261031-01/launch-command.txt), CPU check log (`artifacts/submission-d22x-20261031-01/cpu-check.log`; local artifact).

The organizer static submission check passed. A disposable tiny CPU checkpoint passed loading, causal logits, batch independence, worker metadata, context limit and trusted state-invariance checks. Captured settings assert depth22, xor/span heads and mcspan absence/cap zero. Full model memory, stored-data bytes, both pinned device scores and CORE runtime remain unmeasured for this configuration. It is a blind official retraining submission, not a validated new parent. Eligible tensor and layout provenance follows the captured source; no exhaustive corpus contamination audit is claimed. Original server/local canonical sources and prior evidence were preserved. The temporary source-only HTTP service and SSM tunnel were closed.

### Official queue and results

## Analysis

The initial server report is preserved byte-for-byte in the transfer's `server-records`; its pending-results and external-bank discussion are historical. The prepared upload already disables that bank. [Package receipt](artifacts/queue-package-20261028-01.json) and [server CPU checks](artifacts/local-checks-submission-20261028-01.json) pin parity, frozen constants, declared source diff, layout dose and loader speed(0.1421s per16×1024 batch for one rank). A local official `prepare.py check` passed for the exact uploaded files. These are CPU checks, not device parity or scoring proof for this configuration.

The [source transfer](artifacts/probe-1800-relaid-stack-bio-tmfix-01-transfer.json) verified32 files. The [stopped-attempt evidence transfer](artifacts/probe-1800-core-gemini3pro-step93-01-transfer.json) verified261 files including immutable metadata, source/support, logs and scores, following server attempt symlinks. [Scope and omissions](artifacts/pull-scope-20261028-01.json) list13 checkpoints retained server-side because the871GB run exceeds197GB free locally. Active attempt outputs and shared runtime dependencies were excluded. No checkpoint was deleted. The first evidence-transfer connection failed transiently with `TargetNotConnected`; the retry verified all261 files and closed its tunnels.

The original server support scripts are preserved in checksum-verified snapshots. Local support import formatting and ambiguous comprehension names were cleaned up for lint; training/inference and the submitted ZIP remain byte-identical.

The exact upload has no measured CORE wall time or checkpoint stored-data audit. Unchanged model/inference are supported by parent103's734.739s CORE and42,765 nonparameter bytes, not measurements of119. The package records early instability in3 of14 related probes; four-hour stability is unproven. Yes/no case-folding and answer-before-question ordering are explicitly disclosed in the package. Source-only upload causes organizer retraining; local checkpoint weights were not uploaded.

### Related CORE review

date withheld diagnostic review, requested by the user: [CORE failures and ranked layout options](artifacts/core-layout-review-20261028-01/review.md). This distinguishes the completed unmasked extra16 probe (0.809986879 BPB /0.212780680 CORE), its exact recovered source/environment, the running expanded mix, and historical97/99 per-example errors. These related measurements do not replace the exact-upload attribution limits above. Automated reviews examined the source, scoring protocol and recorded experiments; no new device work, queue, submission or parent promotion was performed.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 97 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [official-submission-20261031-d22x-01.json](artifacts/official-submission-20261031-d22x-01.json)

## Conclusion

**Ledger decision:** `pending`.

Submission **sub-f2f20fce** passed review and reached **EXECUTING** at approximately time withheld local time on date withheld. The requested monitoring milestone is complete; official scores remain pending. Public Loka standing at submission was fifth; pending119 has no leaderboard score.

Project checks (`artifacts/project-checks-20261028-02.log`; local artifact) passed: `make lint`, `make check`, `make autoresearch-check` and graph validation. The initial check found imported support lint issues (fixed without changing train/inference); the next attempt required graph regeneration, then the full required checks passed. [Handoff checks](artifacts/handoff-checks-20261028-01.json) verify local hashes and report links. No new shared-server device job, push or retry submission was launched by this task.

## Next Ideas

Observe official execution and evaluate both official scores when available. Preserve this exact upload and its attribution limits. No additional experiment or autonomous queue is authorized by this submission.
