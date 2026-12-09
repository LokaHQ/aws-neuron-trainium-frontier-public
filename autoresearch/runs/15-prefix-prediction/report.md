# Run 15: Prefix prediction with corrected charged-time clock

## Idea

Repair the schedule integration for idea 15 against retained parent `06-norm-restore`. Its auxiliary weight stayed at 0.25, so it did not test the declared decay. Preserve that source, checkpoint and result; start this new attempt from fresh seed 42.

## Hypothesis

A decaying proper-byte-prefix auxiliary CE objective may improve shared representations without adding inference parameters or work. Require BPB strictly below 0.8412059308205347 and CORE at least 0.18274235237076927. The [predeclared plan](artifacts/experiment-plan.json) owns the fixed tolerances, costs, horizon mapping and falsifier.

## Changes

Convert synchronized progress to elapsed seconds at the actual call: `prefix_weight(synced_progress * max_train_seconds, max_train_seconds)`. Log the host coefficient in existing sampled lines. These are the only source differences from frozen run 18; there are no extra optimizer updates or readbacks.

The intended weight is 0.25 through the first third, decreases linearly to zero during the second third, and stays zero for the last third. Use the prior agreed charged progress, as the existing LR schedule does. Both 1,800- and 14,400-second horizons use the same fractions.

Retain the original CE forward loss/LSE plus the small auxiliary gather kernel, combined FP32 primary/prefix corrections before BF16 rounding, saved coefficient clone, tanh cap 10 and full softmax. The fixed 32K tokenizer map contains 32,503 proper-byte-prefix targets and 265 ineligible tokens; its int32 SHA256 remains `8b352e88468086bb9a71a03803e8cdf50b94e566ded8ae2a448b749ae425ee33`. Rebuild and hash it inside startup. No tokenizer, data, trusted evaluator, model, old optimizer, inference or EMA changes. Preserve batch 16 per rank, global batch 1,048,576 tokens, accumulation 1, 15-second reserve, 50% cooldown and 20-update warmup.

The unchanged native gate runs before the loader and first optimizer boundary: rank zero checks full N16384/V32768 CE and the actual compiled head/wrapper; all 64 ranks participate in MAX failure status. Exact zero-weight parent loss and wrapper composition remain mandatory. Loss/LSE bounds are 2e-5 relative L2 and 5e-5 scaled maximum; gradient bounds are 0.006/0.012. Never loosen bounds after observation. Export the exclusive original `prefix-device-parity.json` on success or failure. Compilation, FP64 references and synchronization count toward the existing startup cap/excess; no hidden updates or RNG advance.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Historical attempts remain separately traceable in their original-source snapshots:

- `15-prefix-prediction`: source (`out/probe/probe-1800-01/source-records/15-prefix-prediction/train.py`; local artifact), report (`out/probe/probe-1800-01/source-records/15-prefix-prediction/report.md`; local artifact), ledger record (`out/probe/probe-1800-01/source-records/15-prefix-prediction/ledger-record.json`; local artifact).
- `18-prefix-prediction-stable`: source (`out/probe/probe-1800-repair-01/source-records/18-prefix-prediction-stable/train.py`; local artifact), report (`out/probe/probe-1800-repair-01/source-records/18-prefix-prediction-stable/report.md`; local artifact), ledger record (`out/probe/probe-1800-repair-01/source-records/18-prefix-prediction-stable/ledger-record.json`; local artifact).
- `19-prefix-prediction-clock`: source (`out/probe/probe-1800-repair-02/source-records/19-prefix-prediction-clock/train.py`; local artifact), report (`out/probe/probe-1800-repair-02/source-records/19-prefix-prediction-clock/report.md`; local artifact), ledger record (`out/probe/probe-1800-repair-02/source-records/19-prefix-prediction-clock/ledger-record.json`; local artifact).

Fresh1800s training finished time withheld; both trusted scorers completed2026-10-11T time withheld. BPB0.8424319131618416 and CORE0.18175319948215254 both worsened against06. The [declared criterion failed](artifacts/probe-1800-repair-02-comparison.json); retain06 and do not stack19. Full22CORE/91037examples, source/checkpoint lineage, corpus/budget verified. [Recordedresult](artifacts/probe-1800-repair-02.json), [analysis](artifacts/probe-1800-repair-02-analysis.json), [transferreceipt](artifacts/probe-1800-repair-02-transfer.json), [checkpointobservation](artifacts/probe-1800-repair-02-checkpoint-observation.json) preserve provenance.

6651optimizerupdates/1785.6s chargedestimate/6974078976globaltokens includingstartup. Chargedthroughput3904109.9tok/s (-3.73% versus06), sampledmedian270.0ms. This is fixed-budget cost, not equivalent-work speed evidence. [Actualhostcoefficient samples](artifacts/observed-prefix-schedule.json) confirm .25, intermediate decline and finalzero, so19 tests the declared schedule. Early sampled EMA includes auxiliaryCE; curvecomparisons are qualified.

Native rankzero fixturepassed394.941s, originalCE/head/wrapper/zero-parent comparisons exact, fixedbounds unchanged. Originaldevice receipt (`out/probe/probe-1800-repair-02/prefix-device-parity.json`; local artifact) checksum-exported; allcheckpointweightsfinite. No64rankgradient/hashagreement orpeakmemoryclaim. [Trainingcurve](artifacts/probe-1800-repair-02-training.png) retains sampledtiming units;serveroriginals retained, ownedHTTP/tunnels stopped afterchecksums.

## Analysis

![Decaying auxiliary objective loss and sampled synchronized step time; early loss includes auxiliary CE](artifacts/probe-1800-repair-02-training.png)

[Execution](artifacts/execution.json), [native gate observation](artifacts/device-parity-observation.json) and [verified server staging](artifacts/server-stage.json) record dispatch. [Actual trainer schedule checks](artifacts/draft-schedule-checks.json) prove run 18's constant-weight bug and evaluate the repaired trainer call at start, one third, half, two thirds and end for both horizons. [Draft CPU checks](artifacts/draft-checks.json), [full-shape CPU harness](artifacts/draft-device-harness-checks.json), [mapping checks](artifacts/mapping-checks.json), [pinned source audit](artifacts/prefix-source-audit.json), [API audit](artifacts/runtime-api-audit.json) and [unchanged-kernel NKI CPU simulation receipt](artifacts/prefix-stable-simulator-01/receipt.json) preserve provenance. CPU interpretation, NKI CPU simulation and historical rank-zero device evidence are distinct; CPU evidence does not establish native behavior; this attempt now has rankzero native parity and scored quality, but64rank gradient agreement and peakmemory remain unmeasured.

Verify mounted DATA and all 6,500 permitted shards before training. Use the full 64-rank LNC2 allocation and fresh initialization. The campaign cutoff is timestamp withheld, including handoff. No automatic four-hour queue or linear quality extrapolation.

## Conclusion

**Ledger decision:** `pending`.

Both quality directions failed despite repaired charged-time schedule; retain06. Probe inconclusive/pending; fresh14400s and confirmed jointscoring requiredKEEP. No automaticfullqueue.

## Next Ideas

User-authorized20 repairs frozen12 architectural gates with centeredscale/directweighted-skipderivative/fullshape nativegate and first5realAdam/128finite diagnostics.21 repairs13 FP8wgrad using byte transport (CPU/NKI CPU simulation passed,nativepending), then22copyhead andremaining independentideas. Eachpredecessorbothscorers/checksumUI/selection required; no failed-parent stacking. Ngramideas12–14deferred;remaining16–23unmeasured,ANVIL3awaitssource/retrieval-countcontractspending. Hard time withheld cutoff includesallhandoff.
