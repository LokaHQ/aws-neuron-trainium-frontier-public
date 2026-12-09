# CORE layout review

**Recommendation:** combine source-native QA/choice sessions, complete-row layout placement and measured token quotas next. The higher-risk alternative is a source-native candidate-ranking objective. Simply increasing layout volume has not demonstrated broad CORE improvement.

Automated reviews audited the source/loader, scorer/statistics, and historical experiments. This is a design review; no experiment was launched, queued, stopped, submitted or promoted.

## Selected starting point

The best **completed unmasked run119 layout probe** at the server inspection is `probe-1800-relaid-extra16-nomask-01`: **BPB 0.8099868785 / CORE 0.2127806799**, 2,176 updates. This is not the overall best four-hour model: parent103 scored local CORE 0.3022886195 at 14,400s.

The measured trainer was recovered byte-for-byte as [reconstructed-train-ed6e09ca.py](reconstructed-train-ed6e09ca.py). SHA256 `ed6e09caafec726b4bf807ae15f16dbadb261f07943133bd07f8223c58e8ceb6` matches its original preflight. Reconstruction reversed subsequent isolated source additions; the original transferred working file remains preserved. The later working snapshot `d60281c7…` and official upload `c395c142…` are separate identities.

The original queue entry, preserved in [launcher/status evidence](launcher-and-live-status-20261028T171503Z.json), confirms: no mask; extra16 reader; Input/Output bracket labels; taskmix kinds **yesno,mc**; lowercase yes/no; non-negated MC; half of extra documents eligible for yes/no. The completed best does **not** enable shortqa/arith/copy. The running `probe-1800-relaid-allstack-nomask-01` adds those kinds and Input/Output copy/repetition labels. At **time withheld local time**, it had reached update1,310 and had no scores.

Both use run103's 19×1536 dense backbone, eight host-memory heads, no output memory, unchanged inference, fresh seed42, 64 LNC2 ranks, 1024 context and the permitted6500 training shards. Unmasked disables the external selection mask; it retains the inherited length rules. A future probe starts fresh from this recipe, not its checkpoint.

## What the completed results establish

| Completed configuration | Budget | BPB ↓ | CORE ↑ | Interpretation |
|---|---:|---:|---:|---|
| Matched103 control, 114/probe-1800-ctl-01 |1800s|0.806055|0.202009|Same short-run comparator |
|119 extra16 unmasked |1800s|0.809987|0.212781|+0.010772 CORE, +0.003932 BPB |
|119 QA/arithmetic02, external selection enabled |1800s|0.808976|0.232199|Context only; not an unmasked result |
|103 parent |14400s|0.715926|0.302289|Different budget; no direct short-run comparison |

Extra16's CORE contributions versus the matched control are **Dyck +0.009773**, BoolQ +0.005231, COPA +0.003636, offset by **CommonsenseQA −0.006701** and other losses. Without Dyck, the net gain is only **+0.000999**; without Dyck and BoolQ it is **−0.004232**. The masked QA/arithmetic result also loses0.001840 CORE when those two contributions are removed. These are useful narrow gains, not proof that the expanded layouts teach broad comprehension.

See the complete [22-task CSV](agent-task-metrics.csv) and [scoring audit](agent-metrics.md). CORE equally averages centered task accuracies; raw task percentages are not interchangeable. BoolQ uses a62% baseline. One repeat/copy answer changes total CORE by0.001420 because that task has only32 examples.

## Actual examples and prediction traces inspected

The119 scorer saved full task results/logs, **not per-example predictions**. Two installed CORE examples per task were inspected to understand the tasks. Those examples cannot establish which answers119 got wrong.

For actual error diagnosis, every prediction record in the retained **97 and99** dumps was read:64 rank files per model, all22 tasks, with counts and raw accuracies exactly reproducing each saved full CORE result. Each input file was SHA256 recorded. Failed examples were joined to the pinned task data and prediction/actual token IDs decoded with the checksum-verified official tokenizer. Raw benchmark content stays in ignored diagnostic outputs, outside training inputs. These older models provide evidence about failure modes, not current119-specific causation.

| Observed historical failure | Evidence | Consequence for the next design |
|---|---|---|
| Wrong answer onset or span head |99 SQuAD:5,076 of5,831 failures start at answer token0; CoQA:4,513 of5,320. SQuAD token accuracy85.77%, whole-answer accuracy44.83%. | Teach evidence-to-answer selection and intact question/answer context. Matching later teacher-forced tokens does not mean the model generated a nearly correct answer. |
| Answer-label/demonstration priors |99 predicts C965/1,221 times (79.0%; C is gold40.3%) and A only5 times. Retained BoolQ margin diagnostics show a prior shift despite similar passage discrimination. | Teach source answers independently of unrelated earlier answers and their positions; include native key and option-text response forms. Global yes/no balancing alone is insufficient. |
| Semantic choice-ranking errors |Actual ARC failures favor wrong options with nontrivial loss margins; its predicted positions are not all collapsed onto one label. | A label-balance repair cannot teach all the missing discrimination. Consider a model-output candidate-ranking loss on native source options. |
| Procedural copying, not just punctuation |99 repeat/copy:77.31% token accuracy but0/32 exact answers; inspected errors misapply substitutions, insertions or restart positions. No error is last-token-only. | Train longer source reconstruction and source-native procedures; ordinary literal repetition is insufficient evidence of conditional-rule competence. |
| Numeric content errors |99 operators:38/210 exact. Many answers are only whitespace plus a numeric token, so121 last-token-only errors do not establish a termination problem. | Increase original worked-example coverage only if source supply supports it; do not invent computed training answers or treat punctuation as the fix. |

Detailed distinctions and actual-record checks are in [experiment review](agent-experiments.md) and [metric audit](agent-metrics.md). Historical diagnostic data and its receipt are under `../../out/core-layout-review-20261028-01/`; that content must never become training examples, selectors or copied templates.

## Ranked next-run options

These are alternatives to decide after the running probe, not an execution queue. All emitted question/answer/candidate text comes from permitted training documents. Generic labels, extraction, masking, reordering and repetition are allowed; no CORE-derived samples, outside-fitted feature bank, solver-generated answers or inference calibration are proposed.

| Priority | Coherent experiment | Concrete changes beyond current119 | Why it could produce a substantial gain | Cost, risk and decisive measurement |
|---|---|---|---|---|
| **1** | **Evidence-grounded QA/choice sessions with independent preceding answers** |Keep successful bracket dose and ordinary LM. Extract native same-line and multiline QA, original MC key and option-text answers; use bounded sessions with varied numbers/order of unrelated source records. Make the final source answer independent of preceding answer-label majorities. Keep each layout's setup and answer in one row, with fixed token quotas. Test guarded extractive-QA supply rather than blindly restoring its failed bundle. |Attacks answer-onset selection and demonstrated prior sensitivity across QA and MC. Also repairs real supply/context gaps instead of merely adding names to `TASKMIX_KINDS`. |Moderate loader/packing work; no model/kernel changes. Earlier context bundles hurt BoolQ, so retain normal context loss and avoid answer-weight8. Log family/answer-token dose, final-answer/prefix cross-tabs, row splits and ordinary-token displacement. Reject a one-task gain with broader regressions. |
| **2** | **Native MC contrastive ranking plus key/text forms** |Use questions, options and answer keys already present in source documents. Add a bounded auxiliary loss ranking the correct source completion above its original distractors by conditional mean token loss. Retain ordinary CE and unchanged inference. |Directly trains discrimination between plausible answers, which positive-only replay does not explicitly enforce. Addresses semantic errors as well as label priors. Highest conceptual upside beyond formatting. |Highest engineering risk: extra candidate forwards and a new objective need fixed numerical/native checks. Predeclare a small candidate-token budget/coefficient; audit full-model gradient provenance and throughput. Require gains across several reasoning/QA tasks, not only answer-letter accuracy. |
| **3** | **Source-span retrieval and longer exact reconstruction** |Use fixed hash-selected short/medium/long spans from permitted documents; mask a source span in its evidence window and emit that original span. Preserve case/punctuation and whole layout context. Feed bounded copy items through the extra-document path, which currently omits them. |Targets precise answer selection and longer copying, with a route to passage-QA transfer. Current copy phrases are only1–3 words and receive none of the K16 extra harvest. |Moderate loader work, no new tensors; consumes ordinary LM tokens. Existing recall/copy machinery overlaps, so target length and source position must actually change. Require passage-QA gains, not just one or two extra successes on32-example copy. |
| **4** | **Native worked/procedural chains** |Extract contiguous original multi-step worked text and its original final answer; retain source steps instead of reducing everything to isolated equations. Mix with original short-answer records. |Could teach intermediate dependencies that literal repetition and isolated arithmetic do not cover. |Conditional, lower confidence: earlier worked-lane supply was tiny. Audit usable source yield first; drop if sparse or repetitive. Never compute missing answers, author explanations or recreate CORE exercises. |
| **5** | **Selective answer-gradient emphasis** |After a usable source layout is established, retain weight1 on ordinary/setup tokens and add a bounded multiplier on actual source answer tokens. Adapt the existing row-scale CE mechanics to the no-output-memory path. |Spends gradient on answer selection without multiplying long prompt tokens; a direct response to very low answer exposure. |Kernel/numerical work and known prior-shift risk. The fast CE path is not mask-safe; negative target IDs are not an implementation. Require all-ones parity, weighted forward/backward proof, and unchanged inference. This is lower-ranked than supply/context repair. |

For option1, the current extractive parser is not a sufficient implementation: it uses substring matching to find an answer in earlier text and can retain a later window without the original passage's full evidence. Any replacement needs source-boundary checks and a training-only evidence audit. Also, extqa was intentionally omitted from allstack after the masked bundle's CoQA regression; re-enabling it alone is not a new justified experiment.

**Suggested advancement gate, chosen before results:** at least **+0.015 CORE** against the selected completed unmasked control, BPB cost at most0.003, positive CORE change after removing the largest single task contribution, positive change on the historical19-task diagnostic, and no more than3% update-throughput loss unless a larger joint gain justifies it. These are proposed engineering thresholds, not confidence intervals, forecasts or new global rules. The official22-task total remains the objective. Preserve fresh seed42, full6500 shards/64ranks/LNC2/1024 context, full1800s, numerical bounds and both pinned scorers.

The stored timestamp withheld board snapshot implies roughly **+0.04776 official CORE at unchanged run103 BPB** to tie third place. This explains why another isolated+0.003 is insufficient for the campaign. It does not predict that any proposed layout will deliver+0.05, or that a short-run gain survives four hours. Multiple skills must improve while retaining the language model.

## Evidence and verification

- [Transfer manifest](transfer-manifest.json):48 server files, each locally size/SHA256 verified; checkpoint bytes were outside this diagnostic scope. No local checkpoint/scoring handoff is claimed.
- [Exact historical trainer](reconstructed-train-ed6e09ca.py), [saved launcher and live status](launcher-and-live-status-20261028T171503Z.json), [source audit](agent-source.md).
- [Metric audit](agent-metrics.md), [experiment review](agent-experiments.md), [22-task CSV](agent-task-metrics.csv).
- Existing fixed scorer sources were read, never changed. No new device evaluation or model inference ran. Server-side analysis used CPU only on existing files; temporary diagnostic snapshots remain inside run119.
- Raw benchmark diagnostics remain ignored under run119/out, with local SHA receipts and original128-file hashes. Their per-example content is excluded from training and this report.
- Final project checks (`final-checks.log`; local artifact) passed: lint, official root/baseline submission checks, graph/record validation and the local CPU Phase2 baseline probe. Rehashed all48 transferred files, checked the exact recovered source/AST,22-row CSV arithmetic and36 local report links. Graph layout bytes were unchanged during verification.
- Initial checks could not write the shared uv cache, then detected the graph's newly added artifact index as stale. Using the existing activated local environment and regenerating the derived graph resolved both; no installation or trusted-source change was required. No new native model validation was performed.
