# Run 150: FM3 speedups, no mcspan, store v2.1

## Idea

Apply run 150's selected FM3 speed configuration to run 148, remove the mcspan training lane, and use the v2.1 count-derived store with a previous-hint gate. The user ordered the server import and official submission on date withheld.

## Hypothesis

The combined changes may improve the official BPB/CORE ranking through more updates, fuller store occupancy and reduced cs_algorithms bias. The server estimate of a 0.0012 BPB gain is unmeasured. Attribution across these changes is limited.

## Changes

The imported canonical `train.py` retains the server base source (7663ed8a). The selected, screened source is [support/speed/train_150s_fm3.py](support/speed/train_150s_fm3.py), SHA256 6a182aee43d58a02e2fd70f06d38f3711feab78532a4691674745caafd75a548, with [fm3.env](support/speed/fm3.env). The 945,051-byte [upload](artifacts/submission-150-fm3-20261102-01/train.py) freezes that configuration and disables screen/timing flags. Its inference adapter is byte-identical to run 148. The complete server report is preserved in the verified server snapshot (`out/probe/screen-14400-fm3-01/server-records/autoresearch/runs/150-fast-148/report.md`; local artifact).

Training remains seed 42, bf16, full 64 ranks / LNC2, batch 16, global 1,048,576 tokens, sequence 1024, all 6,500 permitted shards; inference computes in fp32. The official launch uses a fresh 14,400-second budget and no whole-model compile flag. No new local native job is authorized or launched by this import.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

### Recovered execution evidence

Recovered 6 terminal/status snapshots with exact source variants and raw outputs. [Import analysis](artifacts/import-analysis-20261105.json) preserves every observed status, scorer result and source identity. These are server measurements, not new local executions. Existing canonical preparation/upload sources and selected budget slots are retained; measurements of a different package are not assigned to them. Earlier preparation-only statements below describe the historical local state.

- `probe-1800-fm3p-01`: BPB 0.8033014595832717; CORE 0.23928764706525607; controller phase `complete`, exit 0.
- `probe-1800-fm3p-ms-01`: BPB 0.8066093125471656; CORE 0.23630331626206427; controller phase `complete-core-deferred`, exit 0.
- `probe-1800-fm3pa-03`: BPB 0.8035756250286099; CORE 0.23935159045575957; controller phase `complete`, exit 0.

No run 150 checkpoint, BPB or CORE score exists. All budget slots remain empty. The [native screen status](artifacts/screen-14400-fm3-01-status.json) reports successful completion of 200 checkpoint-free updates. Its [training log](artifacts/screen-14400-fm3-01-train.txt), executed source, launch command, inventory and timing records were transferred with provenance. Reported median update time is 0.8543 seconds versus control 0.9172 seconds. All 24 logged, four-decimal smoothed losses match the reference; this is not proof of bitwise tensor equality.

The [transfer receipt](artifacts/screen-14400-fm3-01-transfer.json) verifies all 53 source/evidence files. The [package manifest](artifacts/submission-150-fm3-20261102-01/manifest.json) records native-environment configuration comparison (571 values), transformed AST equality and Python 3.11 syntax. Imported CPU main logs contain identical source/package losses for 12 small updates. [Local package verification](artifacts/submission-150-fm3-20261102-01/checks/local-verification.json) checks exact hashes, 430 primitive globals, model configuration, official static checks, trusted CPU inference contract, and active v2+prev store with FP8 host tables for causality, batch independence, fp32 output and unchanged state.

## Analysis

The exact compact upload has not been launched on Trainium. Full store v2.1 construction, four-hour mcspan removal, checkpoint export and both pinned scorers remain unmeasured for run 150. CPU checks use an unused NKI decorator fixture; no kernel body is executed by that fixture. Source screens are native evidence, distinct from package CPU evidence.

Run 148's official no-checkpoint failure remains unresolved. FM3 does not include the rejected reduce-scatter staging allocation change. The successful speed screen cannot establish that the official allocation failure is fixed. No AWS infrastructure fault is asserted.

## Conclusion

**Ledger decision:** `pending`.

Official **sub-d4bd8a8c** submitted at **time withheld local time (time withheld), date withheld** and observed **REVIEWING**. The [official receipt](artifacts/official-submission-20261102-150-01.json) pins the upload hashes and exact command. This is a provisional four-hour candidate, with scores pending; it is not a completed/KEEP result. The upload hash is aed3a332754a8ca05b37022d9c01793858b9b6427a8edd8c1b0c95089c10ad10.

## Next Ideas

Record the official submission receipt and status. Assess the actual official training/export/scoring outcome before choosing another experiment. No autonomous queue or new local four-hour run is created.
