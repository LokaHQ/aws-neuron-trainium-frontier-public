# Server handoff and incident audit

Run119's best completed local stack is **full-14400-fp8x2ng-01**: BPB **0.7115277255581537**, CORE **0.352221593631292**, 16,644 consecutive updates. Training finished timestamp withheld; both scorers finished time withheld /time withheld local time. Source [06efdf34](sources/train_fp8n-06efdf34.py) and its [environment](sources/fp8x2ng-01.env) were recovered. Both pinned scorers,22 CORE tasks,64 ranks/LNC2 and contiguous step boundaries passed the static evidence audit. CORE eval754.17s (compile96.83s). The checkpoint is deliberately still server-only; its integrity and final nonparameter overhead were not rechecked by loading it.

The frozen source-only upload is already submitted as **sub-411229e3**, per the [authenticated receipt](official-submission-20261031-fp8x2ng-01.json). The user confirms it is queued. No fresh portal status was inspected during this handoff. The canonical train.py, executed full source, frozen upload and subsequent XOLT source are distinct, preserved identities; no weights were submitted.

## Completed and failed full attempts

| Attempt | Local public BPB | Local CORE | Recorded phase / exit |
|---|---|---|---|
| `full-14400-d22x-04-01` | 0.7157192934243826 | 0.33401024659548567 | complete / 0 |
| `full-14400-fp8x2ng-01` | 0.7115277255581537 | 0.352221593631292 | complete / 0 |
| `full-14400-maxcore02-01` | 0.7195710836019442 | 0.31653011031237444 | complete / 0 |
| `full-14400-maxcore04-01` | 0.7185064224348041 | 0.3438390823401476 | complete / 0 |
| `full-14400-maxcore05-01` | 0.7196177298061859 | 0.34289840821787476 | complete / 0 |
| `full-14400-package-01` | — | — | launch-guards / 3 |
| `full-14400-package-02` | 0.7188618709048019 | 0.3017454592888666 | complete / 0 |

All97 recovered run119 full/probe attempts, including failed, interrupted and BPB-only runs, are retained in [import analysis](import-analysis-20261101-01.json). The selected graph slot uses the latest complete paired result per budget, not a score cherry-picked across different protocols. Seed43 diagnostics stay in history and are excluded from selected metrics.

## Last pre-reboot work

The last completed full run was fp8x2ng. Later, `probe-1800-xolt3h-full-01` (cde399a3) started timestamp withheld and stopped at time withheld with exit143 and no scores. Its raw training log records capacity overflow around the context-freeze/update200 transition and a fallback to legacy scatter. The source owner suspects a hang in that unvalidated fallback; this has not been proved from a kernel stack.

A separate 64-rank `xolt3_k_scatter_devtest.py --variants oob,tightoob,legacy --ks 5` started time withheld. The [prior-boot journal](kernel-hang-20261101-01/previous-boot-kernel.log) reports `Logical Neuron Core(s) not available` / `cores busy` at time withheld and names preceding-probe workers2307071–2307134 still owning devices. New test workers2429915,2429919,2429923,2429927 and2429937 appear in the test teardown and subsequent [console soft-lockups/RCU stalls](kernel-hang-20261101-01/pre-reboot-console.log). This establishes residual device ownership and associates the failing test/teardown processes with the hang. It does not establish an out-of-bounds scatter or physical CPU damage, and the new test's kernels may not have executed. Test wrapper exit137 at time withheld; some workers had failed to terminate.

[Launch logs, test output and checksums](kernel-hang-20261101-01/manifest.json) preserve provenance. The reboot was explicitly ordered by the user at time withheld; new boot time withheld. SSH, the four-disk RAID0 data mount and all16 Neuron devices/64cores recovered. The data filesystem reported98% used/206GiB available. No cleanup or new device job was performed.

Run143 had a persisted waiting driver (`peer driver2305442 exited` at time withheld), but no local training attempt directory/output was recovered. It remains preparation/pending rather than a claimed executed full run.

## Experiment inventory and transfer

Runs137–146 are now canonical local directories with ledger entries. Runs137–145 contain the collaborator's optimizer/lane packages and official receipts;146 is unvalidated XOLT/hm8 continuation. Original reports and hashes are retained. The handoff totals are68 receipts across65 audited canonical runs,11467 verified files/5687576033bytes. Published source/log/result packages total154652912compressed bytes in197 checksum-verified parts;1956 bulky historical profiling files remain local with manifests. The stale “fp8x2ng not submitted” note is corrected locally using sub-411229e3's receipt; the original server narrative remains preserved.

Sources, support, logs, scores, original source variants, external run119 research, ablations and CORE trace outputs were brought into their matching local run. Checkpoints, model sidecars and compiler scratch are excluded. No server originals were deleted. Existing source/report conflicts are preserved in immutable snapshot archives and receipt-addressed server-records; local canonical sources were not silently replaced.

[Primary transfer](source-transfer-20261101-01.json), [external research transfer](source-transfer-20261101-02.json), [new source snapshots](source-transfer-20261101-03.json), and [CORE trace/ablation transfer](source-transfer-20261101-04.json) record every file size and SHA256. Large raw profiling snapshots stay in ignored local out directories; repository evidence packages retain sources/logs/results with their archive manifests. The shared /tmp coordination file was lost at reboot; persisted order files were copied as evidence, not adopted as new execution authority.

## Verification scope

These are CPU/static checks and existing device evidence; no training, evaluation, kernel test, queue, submission or checkpoint load was launched during this handoff. Run146's work-in-progress numerical and device checks remain pending.
