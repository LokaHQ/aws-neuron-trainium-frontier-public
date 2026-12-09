# Frozen probe99 decision rules, version 1

Frozen UTC: date withheld

Status: predeclared before Codex reads any real probe-01 records. Codex has inspected the driver diff, frozen manifest structure and CPU test receipt, not real probe outputs. No server access. CPU fixture outcomes cannot support scientific decisions. These rules do not authorize training, submission or inference changes.

## Integrity and analysis population

Use the copied output manifest, require its canonical manifest SHA256 and all planned (manifest_i, variant) records exactly once, and require each item key/task/index/gold/span/variant to agree with that manifest. Accept absent MC first_token_top10: the reviewed driver intentionally omits it. Require LM top10 and finite losses. Missing, duplicate, unexpected or incompatible records block decisions; partial summaries must say incomplete. Never silently discard failed variants. Treat dummy CORE as nonnumeric diagnostic metadata.

All subsets come from the frozen manifest, including the one structurally ineligible CoQA exclusion. No outcome-based filtering, threshold search or changes to the subsets, verbalizers, case normalization or effect thresholds. Case-variant analysis excludes only cases with answer_case_changed=false, a source-text property fixed before outcomes; report this coverage. Official CORE semantics remain unchanged and modified-prompt accuracy is not a new official score.

Generation uses fixed gold token length. Compare exact token equality and only the predeclared string normalization strip().casefold(); no punctuation/article removal, answer aliases, human semantic rescoring or learned normalization. CPU fixtures using compact token IDs cannot produce meaningful decoded text: suppress decoded-normalization conclusions for them.

## Estimands and uncertainty

For MC, preserve minimum mean token NLL selection. Report raw accuracy, prediction prevalence, gold priors, each class recall, macro recall, and score margins. Binary BoolQ score is loss(no)-loss(yes), higher favors yes. Also report binary ranking AUC. For four-choice tasks, report each class AUC under BOTH scores: mean(other losses)-own loss and min(other losses)-own loss. These are different estimands; neither is universally calibration-free. Do not compare differing definitions as a recipe effect.

All contrasts are paired on the same manifest-selected examples, within task. Report only-base-correct and only-variant-correct counts, accuracy difference, two-sided exact McNemar p (2*Binomial(n_discordant,0.5) lower tail, capped at1), and Holm-adjusted p within each probe's binary contrast family. Exact McNemar conditions on independent discordant items; shared passages/stories can invalidate that assumption, so treat it as a reference and require a cluster-bootstrap interval too. Do not pool differently weighted tasks as though all examples were independent.

Use 5000 deterministic paired cluster-bootstrap replicates, seed derived from SHA256(task + ':' + contrast + ':probe99-v1') first16 hex digits. Resample clusters with replacement and retain all their examples/variants. Report percentile 95% intervals for paired accuracy, prevalence and macro-recall differences, AUC differences, mean NLL differences and flip/consistency rates. Clusters are: BoolQ passage prefix before '\nQuestion:'; SQuAD original passage; CoQA original story; LSAT passage prefix before '\nQ:' when present; language-ID correct language name from its ORIGINAL alternatives; CSQA full original query; Jeopardy full original clue. Report cluster counts. An AUC replicate without both classes is undefined: report and skip it, and block AUC conclusions if fewer than90% of replicates are valid.

Binary directional support requires the stated effect size, the paired cluster95% interval excluding zero in that direction, and Holm p<.05. Continuous/ranking intervals are predeclared mechanistic estimates, not a familywise error guarantee; report all contrasts, mark secondary contrasts, and require convergent evidence rather than claiming multiple-comparison-controlled discovery. A nonsignificant result is not equivalence. The equivalence bounds below require the WHOLE 95% interval within the stated bounds. Small subsets may legitimately be inconclusive.

Teacher-forced LM metrics: per-example mean gold-token NLL, total gold NLL, first-token NLL, first non-whitespace gold-token NLL (using the pinned tokenizer), token accuracy by position and exact token accuracy. First-token formatting is not evidence of successful numeric prediction. Per-example averaging is primary; token-weighted NLL is secondary.

## Probe 1: BoolQ case versus ranking

Baseline target_lower_demos_lower. Primary contrast target_upper_demos_lower; secondary target_lower_demos_upper and target_upper_demos_upper against baseline. Also report the 2x2 accuracy interaction without promoting it as an independently selected result.

Verbalizer/case sensitivity: absolute accuracy delta>=.03 with directional support, OR absolute yes-prevalence delta>=.10 with cluster interval excluding zero. Mainly preference/threshold sensitivity: that signal plus AUC-difference interval wholly within[-.03,+.03]. Changed ranking: absolute AUC delta>=.03 and its interval excludes zero; report direction. If uncertainty does not distinguish these, say mixed/inconclusive. Case sensitivity alone does not establish a training-corpus cause or that calibration repairs general reasoning.

Training implication: raise native case-preserving answered-decision/extractive QA only if macro recall also improves>=.03 with cluster interval above0, or ranking improves. Accuracy gains solely from majority prevalence do not justify setting a yes/no training prior. Large case effects raise the need for source-weight/case accounting; do not lower-case or author targets.

## Probe 2: dependence on demonstrations

Baseline original10. Primary swapped_demo_labels contrast; zero, reverse10 and balanced10 are secondary, all reported. Report actual retained crop lengths and reconstruct original demo identities/labels; full-ten counts do not imply all ten labels survived cropping.

Strong demonstration dependence: swap or reverse flip rate>=.15 with lower95% bound>.10, OR absolute yes-prevalence delta>=.10 with interval excluding0. Correct-demo semantic benefit: original-minus-swapped AUC>=.03 and accuracy>=.03, both intervals above0 (binary accuracy also directional-support gate). If preferences move strongly but AUC remains equivalent within[-.03,+.03], evidence favors label/format dependence over improved discrimination. This is still not an explanation of training execution variance.

Balanced demos move native-decision/parallel-QA candidates up only if macro recall improves>=.03 with cluster interval above0 and AUC does not show supported degradation>=.03. Zero-shot improves>=.03 with directional support: original few-shot format is hurting this checkpoint; investigate training episodes/label robustness, not a new inference mode. Reverse sensitivity identifies recency/order/crop confounding. Story lengths/visible demos can differ in zero/balanced conditions; report these confounds and do not isolate a pure label mechanism from those conditions alone.

## Probe 3: letters versus semantic answers

Within each task, baseline rotate_0_all; compare rotate_1_all, rotate_2_all, rotate_3_all, and rotate_1_test_only. Holm family includes all12 task/contrast accuracy comparisons.

For nonzero joint rotations measure semantic agreement with baseline after mapping predictions back by subtracting shift mod4; literal-letter agreement uses unremapped predicted indices. Strong letter attachment: mean literal agreement across3 joint rotations>=.70, mean semantic agreement<=.50, with lower literal95% bound>.60 and upper semantic95% bound<.60. Semantic robustness: mean semantic agreement>=.80 with lower95% bound>.70 and accuracy differences equivalent within[-.05,+.05] for all3 rotations. Otherwise report mixed/inconclusive. Baseline semantic accuracy and all four gold recalls remain essential: invariance alone is not competence.

Training implication: strong letter attachment moves intact native answered-MC/parallel-example exposure above generic worked reasoning for this mechanism, without matching CORE letter frequencies or fabricating answers. If semantic consistency is high but accuracy low, a letter-format cure moves down; native relevant content/grounding remains possible, capacity-bound does not follow. Test-only versus joint rotation distinguishes consistency with demonstrations from a persistent surface-letter preference.

## Probe 4: real continuations and case alternatives

All80 items per task are hash-selected, not selected for errors. Baseline teacher_forced_original; compare teacher_forced_first_letter_case only on source-case-changeable items. Report total and per-token case-variant-minus-original NLL, first-content-token NLL, and the share preferring the case variant. These score DIFFERENT strings; variant correctness is not an improvement on the unchanged gold answer.

Protocol invariant: greedy exact-token success must agree with original teacher-forced exact success, and the first predicted token must agree item-by-item for the same fixed prefix/length. Any discrepancy is a blocking integration/numerical-path issue requiring investigation, not a discovery about free-running ability. Record all discrepancies. Divergent NON-gold generated continuations are exactly what the greedy probe is intended to inspect.

Format opportunity: actual greedy strip+casefold-exact minus greedy token-exact accuracy>=.03, with directional support. Add case-variant preference evidence only if mean original-minus-case TOTAL NLL>=.10 nats/answer with cluster interval above0; break out lowercase- versus uppercase-initial source answers. This supports surface-form preference, not its training-data cause. Compare normalized teacher-forced concatenations with normalized actual greedy continuations; disagreement refutes treating concatenations as real generated answers. Remaining non-normalizable outputs require content/grounding analysis, not automatic capacity attribution.

Training implication: native verbatim extractive QA/case-preserving natural answer formats move up if a real generated format opportunity AND relevant case-preference signal are supported. Numeric/no-case targets stay reported but cannot support a case claim. No manufactured lowercase variants, CORE-derived training ratios or normalization-based inference rule. If only teacher-forced concatenations look repairable, the case-layout proposal moves down. No gain forecast equates an observed ceiling with achievable learning gain.

## Probe 5: supplied evidence versus priors/format

Within task baseline original. Primary unrelated_story contrast for both tasks; remove_story and CoQA remove_history are secondary. Holm family includes all5 accuracy contrasts. NLL impairment is altered-minus-original per-example mean gold-token NLL; accuracy impairment is original-minus-altered. Report donor idx, exact story-token deltas, query/answer tail preservation and prompt crops. Main replacement controls differ by only0..3 story tokens in this frozen manifest; removal changes available demo context and cannot alone isolate evidence loss.

Strong evidence use: unrelated replacement NLL impairment>=.20 nats/token with cluster interval above0 AND accuracy impairment>=.05 with directional support. Subthreshold evidence signal: NLL impairment>=.10 with interval above0 even when exact accuracy is unresolved. Negligible measured evidence effect: NLL interval wholly within[-.10,+.10] and accuracy-impairment interval wholly within[-.03,+.03]. Otherwise inconclusive. Positive evidence use does not imply all misses are format; negligible effect does not establish capacity-bound behavior.

Training implication: evidence use plus probe4 real surface-form opportunity raises native extractive QA. Weak evidence response with demo/letter dependence raises intact context-dependent native blocks/history and answered-decision exposure as hypotheses, without declaring them proven fixes. CoQA history impairment meeting the same strong gate specifically raises conversational-history preservation. A row-contained ctxqa fix remains structurally motivated but requires actual surviving answer-mass accounting on permitted data before forecasting gain.

## Ranking and stopping rules

Candidate names: (1) row-contained existing ctxqa; (2) native verbatim extractive QA preserving source case; (3) intact native answered decisions/MC; (4) related native QA/history groups; (5) real-bracket suffix exposure; (6) native worked results. These probes can reorder1–4 only. They supply no new direct evidence about5–6. Preserve all positive and negative contrasts. Do not automatically launch a training run. Promotion means prepare ONE reviewable candidate after mechanism evidence and a source-supply/provenance audit; uncertain/conflicting results retain no-training-now. No CORE text, derivatives, fitted offsets or task label frequencies enter training. Official run99 has one observed same-source execution difference0.010431204 CORE, cause unattributed; it does not identify a statistical noise-floor bound.

## Hash convention

The final footer records SHA256 of all UTF-8 bytes BEFORE that footer. This is an embedded content digest, not a self-referential whole-file checksum. The whole-file SHA256 is recorded in the adjacent .sha256 receipt and reported to Claude. Rules remain immutable after those hashes are issued.

Payload-SHA256-before-this-footer: d2455f4583999191bf961599e7833ff8cf79010a9245ffc3fe859840b9b89fce
