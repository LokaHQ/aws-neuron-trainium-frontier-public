# Run 09: Learnable XSA on selected PM merge

## Idea

Test idea6 against retained `06-norm-restore`. Preserve failed09 and its passing fused-kernel fixture; correct its integration error under new10 identity. [Pinned source audit](artifacts/xsa-source-audit.json) and [plan](artifacts/experiment-plan.json) own provenance, numeric thresholds, cost, falsifier and1800/14400 mapping.

## Hypothesis

Learned head-specific XSA removal may retain useful value-aligned information. Require BPB strictly below0.8412059308205347 and CORE at least0.18274235237076927 at1800s.

## Changes

Add24 zero-initialized raw scalars with tanh on existing last-three-layer sites6/7/8, using existing scalar Adam0.25/betas0.9,0.95/epsilon1e-10/WD0. Zero effective gates initially disable removal intentionally; shared weights/RNG remain identical.

Clone the actually selected standalone PM XSA merge forward/backward, leaving originals intact. Scale removal/dy/dv by the runtime gate, mask denominator derivatives below squared-norm clamp1e-24, emit per-token FP32 gate partials and sum B/T; outer tanh chain stays in autograd. Preserve parent ATTN_PM=True/PROJ8_PM=False/QKV_FP8=True/QKV_ROPE_FUSED=True. The separate compiled BF16 output projection and unused fused FP8 projection branch remain unchanged. CPU dispatch stubs execute the actual attention method and reject any fixed-strength or FP8 branch.

Full-shape B16/H8/T1024/D128 LNC2 rank-zero device fixture exercises this standalone PM path before first optimizer update, with zero/unit/mixed/clamped cases, separate ordinary/zero/clamped derivatives and actual wrapper/tanh chain. BF16 upstream gradient feeds FP64 reference directly. Other63 ranks wait for MAX failure status. No synthetic updates or training RNG advance; fixture/compile/reference/sync remains inside existing launch-to-fifth-boundary startup cap and excess charging. Keep15s reserve, batch16/global1048576/accum1, full6500/64LNC2/freshseed42,50%cooldown/20stepwarmup, EMA/globalnorm and inference bytes.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Historical attempts remain separately traceable in their original-source snapshots:

- `09-xsa-strength`: source (`out/probe/probe-1800-01/source-records/09-xsa-strength/train.py`; local artifact), report (`out/probe/probe-1800-01/source-records/09-xsa-strength/report.md`; local artifact), ledger record (`out/probe/probe-1800-01/source-records/09-xsa-strength/ledger-record.json`; local artifact).
- `10-xsa-strength-pm`: source (`out/probe/probe-1800-repair-01/source-records/10-xsa-strength-pm/train.py`; local artifact), report (`out/probe/probe-1800-repair-01/source-records/10-xsa-strength-pm/report.md`; local artifact), ledger record (`out/probe/probe-1800-repair-01/source-records/10-xsa-strength-pm/ledger-record.json`; local artifact).

Fresh1800s training and both trusted scorers completed. The ledger owns measurements. [Attempt evidence](artifacts/probe-1800-repair-01.json) verifies all22CORE tasks/full91037examples, source/checkpoint/budget/size and scorer timings. All outputs/checkpoint/source/support copied locally with [size/SHA256 verification](artifacts/probe-1800-repair-01-transfer.json).

## Analysis

[Log analysis](artifacts/probe-1800-repair-01-analysis.json) and [matched comparison](artifacts/probe-1800-repair-01-comparison.json) retain both quality directions, curve windows, optimizer updates/tokens and aggregate charged throughput. Candidate completed6871updates. Both controls reserve15s for finalization. Live loss precedes terminalEMA/norm restoration; no linear full-horizon extrapolation or equivalent-work speedup claim. [Learned gates](artifacts/probe-1800-repair-01-learned-gates.json) retain24 finite final raw/tanh checkpoint coefficients, not independent cross-rank agreement.

[Canonical CPU checks](artifacts/local-checks.json) and selected device fixture (`out/probe/probe-1800-repair-01/xsa-device-parity.json`; local artifact) retain actual standalonePM dispatch/output/gradient evidence. Rank-zero B16/H8/T1024/D128 LNC2 four-case parity passed; other ranks joined the failure flag. This does not measure64-rank gradients/rank hashes, peak device memory or speed. Added0.5MiB gate-partial output/layer/rank is a planning estimate. Historical09 fused-fixture and failed source remain preserved separately.

![Learned XSA training loss and sampled step time](artifacts/probe-1800-repair-01-training.png)

[Execution](artifacts/execution.json) and [checksum staging](artifacts/server-stage.json) preserve provenance. Server originals and immutable transfer metadata snapshots retained.

Additional retained evidence: [device-harness-checks](artifacts/device-harness-checks.json), [device-parity-observation](artifacts/device-parity-observation.json).

## Conclusion

**Ledger decision:** `pending`.

Retain06-norm-restore; learned XSA did not pass both quality directions. Probe remains inconclusive/probe/pending; fresh14400s plus confirmed jointscore required forKEEP.

## Next Ideas

Finish before timestamp withheld.
