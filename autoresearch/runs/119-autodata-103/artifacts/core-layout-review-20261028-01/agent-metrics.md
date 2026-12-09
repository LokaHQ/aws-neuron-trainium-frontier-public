# CORE scoring and statistical audit

Review date: date withheld. Scope: trusted scorer implementation and our own aggregate results. No scoring/training/device job was run, and no trusted source was edited. Completed server snapshots cover control 114, unmasked extra16, completed stack-qa-arith-02, and four-hour parent 103. The later currently running allstack candidate is not represented by a completed score in this snapshot.

## Scoring mechanics

For task i, let a_i be raw accuracy and b_i the trusted baseline expressed as a fraction. Then c_i = (a_i - b_i)/(1 - b_i), and CORE = sum(c_i)/22. Values below baseline are negative; there is no clipping. Every task receives the same 1/22 weight regardless of its example count. A raw accuracy delta contributes delta_a_i/[22(1-b_i)], and maximum remaining task headroom is (1-c_i)/22. See `core_eval/score.py:193-200`.

Baselines inferred algebraically from our own paired raw/centered aggregate outputs, rather than inspecting benchmark answers:

| Tasks | b | CORE from +1 raw accuracy percentage point in one task |
|---|---:|---:|
| BoolQ | 0.620 | 0.001196 |
| PIQA, COPA, Winograd, Winogrande | 0.500 | 0.000909 |
| ARC easy/challenge, OpenBookQA, HellaSwag/fewshot and zeroshot | 0.250 | 0.000606 |
| CommonsenseQA, LSAT AR | 0.200 | 0.000568 |
| Language identification | 0.091 | 0.000500 |
| Remaining tasks | 0 | 0.000455 |

Multiple choice and schema use the lowest **mean token cross-entropy** of each candidate continuation, not summed log probability, byte normalization, PMI, or a generated answer (`core_eval/evaluator.py:334-345`, `475-480`). Exact ties choose the first candidate (`480`); no evidence of actual ties is available here. The MC boundary is computed against a separately tokenized context, backing up over tokenizer merges (`253-273`). Schema scores the common suffix across candidate prompts (`276-283`).

Language-modeling tasks require every continuation token's argmax to equal its gold token (`466-474`). This is teacher forcing: later predictions receive the actual earlier continuation tokens, not their own generated tokens. One mismatch fails the example; the scorer contains no answer-alias, case, punctuation, or semantic equivalence normalization. Aggregate accuracy cannot reveal which token failed.

Prompts include the configured few-shot demonstrations and continuation delimiter; those are trusted task metadata, not inference-wrapper behavior (`134-217`, `350-386`). Inputs longer than the limit are cropped from the left (`390-405`). The long-context hypothesis is therefore possible, but counts of affected examples are not present in these aggregates. It should not be presented as an observed cause.

The full evaluation is deterministic in its data assignment: shuffle seed 1337 (`score.py:178`), demonstration seed 1234+idx (`evaluator.py:360-366`), worker-strided example assignment (`35-36`), exactly one worker leader contributing each example and checked total counts (`635-701`). There is no fresh random task subsample unless `--max-per-task` is explicitly used. Non-finite logits/losses cause failures (`314-344`); they are not counted as wrong answers silently.

Model import/loading and behavioral gates count toward the CORE deadline; only the explicit warm compile phase is excluded (`score.py:241-334`). Full aggregate scoring is valid only when all 22 pinned tasks complete inside the 3600 s charged budget.

## Parent 103 headroom

Source: `103-layouts-noom-97/artifacts/full-14400-01.json`. Local four-hour CORE 0.3022886195; official 0.299738896. The theoretical total headroom is 0.6977113805. These are ceilings, not estimates of attainable gains.

| Task | Parent centered | Maximum additional CORE |
|---|---:|---:|
| Repeat/copy logic | 0.031250 | 0.044034 |
| BoolQ | 0.036697 | 0.043786 |
| CommonsenseQA | 0.082719 | 0.041695 |
| LSAT AR | 0.141304 | 0.039032 |
| Winogrande | 0.160221 | 0.038172 |
| Operators | 0.180952 | 0.037229 |
| Language identification | 0.182508 | 0.037159 |
| Dyck languages | 0.192000 | 0.036727 |
| OpenBookQA | 0.213333 | 0.035758 |
| Jeopardy | 0.215872 | 0.035642 |
| ARC challenge | 0.219568 | 0.035474 |

The largest ceiling does not identify the easiest skill. In particular, near-zero exact-match tasks can require a large capability change before producing any scored gain.

## Existing masked-stack attribution warning

The existing selected-data stack probe scores 0.2271743070, against 0.2158573584 for the selected-data Input/Output bracket probe. Its +0.0113169487 CORE is concentrated: COPA contributes +0.0054545455; CommonsenseQA +0.0053505326; BoolQ +0.0020851. Excluding these three tasks, the remaining 19 tasks contribute approximately -0.0015733 to full CORE. This comparison does not establish broad comprehension improvement, and neither probe matches the unmasked upload.

## Uncertainty and comparison criteria

Task metadata confirms the fixed baselines above. They must not be replaced by 1/number_of_options: the inspected metadata/configuration includes tasks with four candidate labels and a 20% or 9.1% fixed baseline. This is the pinned organizer calculation, not a reason to alter it.

The diagnostic metadata also confirms HellaSwag and HellaSwag zeroshot use the same 10,042 examples and file digest, with 10 versus 0 demonstrations. They supply two official task weights but should not be counted as independent replication.

1. Re-running the same checkpoint on the fixed full bundle does not supply independent benchmark draws. Repeated scorings can detect runtime/numerical nondeterminism, but do not estimate training-seed variance.
2. Task sample sizes are now available in the diagnostic manifest and CSV, but paired correctness/discordance is absent from the aggregate `core.json` format. Do not invent a McNemar p-value or training-run standard error from these outputs. Nominal binomial estimates additionally require independent examples; repeated stories and shared task files make that a substantive assumption. Task bootstrap/jackknife describes dependence on the task mix, not uncertainty across fresh training runs; HellaSwag and HellaSwag zeroshot should not be assumed independent.
3. A single seed-43 repeat of the GPT55 selection probe is lower than its seed-42 counterpart by 0.0193213088 CORE and worse by 0.0127377090 BPB. It demonstrates substantial sensitivity in that comparison; one pair cannot estimate a general noise floor. Seed 42 remains mandatory for campaign runs.
4. Parent 103's official-minus-local CORE is -0.0025497235, while run 99's reported difference is -0.010431204. These are realized execution differences, not confidence bounds or interchangeable correction constants.
5. The parent control rises from 0.2020089487 at 1800 s to 0.3022886195 at four hours (+0.1002796708). This does not imply a layout's short-run delta persists, scales by eight, or adds unchanged. Training exposure, schedule/cooldown, memory coverage and format saturation change together. The exact upload has no matching local four-hour result in these snapshots. The extra16 probe completed 2,176 updates versus control's 2,226 (-2.25%); the completed QA/arithmetic stack completed 2,172 (-2.43%). These are wall-clock effects, not matched-token comparisons.

Use the same full bundle, scorer hashes, fp32 wrapper, full sequence limit, seed42, schedule horizon, budget, base source and topology. Report throughput/updates and actual layout exposure, since a wall-clock probe can change both training distribution and dose. Compare the exact unmasked recipe to the exact control; masked probes supply context only.

For each pair, report BPB, CORE, every centered task delta/22, the largest positive and negative contributors, and leave-one-task-out CORE deltas. Also show a diagnostic sum excluding BoolQ, CommonsenseQA and Dyck, predeclared before inspecting the next result, without replacing the official 22-task objective. Check response-prior sensitivity with fixed generic CPU diagnostics only when useful; do not tune constants to CORE.

At the recorded board's descriptive coefficients, composite delta = 0.981418394*delta_BPB - 1.447862275*delta_CORE. Define net capability gain G = delta_CORE - 0.67784*delta_BPB. G>0 improves the fitted composite. These coefficients depend on the submission field and are not a permanent official formula.

Practical campaign screen: total CORE gains under about 0.003 are weak evidence by themselves; seek at least 0.010 absolute CORE and G at least 0.008, with improvements remaining positive after removing the single largest contributor. These are engineering decision thresholds, not claimed statistical significance. For a high-value four-hour candidate, target about +0.020 or more CORE at small BPB cost and retain a plausible route toward the much larger current top-three gap. No probe alone authorizes a four-hour launch or submission.

Broad families worth evaluating, in order: (1) source-derived coherent question/evidence/answer and choice-comparison layouts that help several comprehension/reasoning tasks; (2) balanced natural yes/no and alternative-selection layouts, judging improvements beyond BoolQ/COPA/CommonsenseQA; (3) lawful extraction/copy and structured-span completion from permitted documents, preserving exact source answers and measuring transfer beyond Dyck. These are broad skill hypotheses, not benchmark-example-derived selectors or templates. Do not generate answers or exercises, copy benchmark content, or infer a training rule from an individual CORE example.

## Inputs and limitations

Read: repository instructions, README, trusted `core_eval/score.py` and `evaluator.py`, run 103 full aggregate record/report, run 119 own-model aggregate CORE outputs and `probe-results.json`, run 114 report. After the user explicitly authorized diagnostic example inspection, read the ignored diagnostic manifest with two fixed shuffled examples per task, task configs, counts and digests. This grounded the task taxonomy only. No benchmark text/answer was copied into this report, CSV, training data, selector or template. The pinned scorer recorded no per-example predictions for the reviewed 119 attempts, so no individual sample is described as an observed model failure. No tests were run because this is read-only analysis; formulas were checked with local Python arithmetic over existing aggregate JSON.


## Completed snapshot comparison

Each entry below is an actual completed attempt. The completed `stack-qa-arith-02` must not be conflated with a later currently executing allstack candidate or with the exact official upload.

| Attempt | Budget | Updates | BPB | CORE | Delta BPB vs 1800s control | Delta CORE | Fitted composite delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| 114/probe-1800-ctl-01 | 1800s | 2226 | 0.806054538 | 0.202008949 | 0 | 0 | 0 |
| 119/probe-1800-relaid-extra16-nomask-01 | 1800s | 2176 | 0.809986879 | 0.212780680 | +0.003932341 | +0.010771731 | -0.011736711 |
| 119/probe-1800-relaid-stack-qa-arith-02 | 1800s | 2172 | 0.808976040 | 0.232199088 | +0.002921502 | +0.030190139 | -0.040843948 |
| 103/full-14400-01 | 14400s | 18721 | 0.715925577 | 0.302288620 | Different budget | Different budget | Different budget |

All four report 64 workers/ranks, 22 task metrics, charged CORE time 669.6–675.8s, finite matching raw/centered formulas and complete status. Every recorded score equals the recomputed mean to floating-point precision. BPB scorer logs report 2,097,152 tokens and 9,850,713 bytes. This verifies the snapshot's arithmetic/provenance consistency, not native execution performed by this reviewer.

The extra16 result has 11 task gains, 10 losses and 1 tie. Dyck contributes +0.009772727 (215 additional correct of 1000), BoolQ +0.005230967 (143 of 3270), COPA +0.003636364 (4 of 100), and CommonsenseQA -0.006700916 (144 fewer of 1221). Without Dyck the net gain is +0.000999004; without Dyck and BoolQ it is -0.004231963; the predeclared historical 19-task diagnostic excluding Dyck/BoolQ/CommonsenseQA is +0.002468952. It shows a real change in the fixed test's answers and a substantial offsetting regression, not broad improvement across tasks.

The completed QA/arithmetic stack also has 11 gains, 10 losses and 1 tie. Dyck contributes +0.020727273 (456 additional correct), BoolQ +0.011303279 (309 additional correct), and repeat/copy +0.001420455 (one additional correct of 32). Without Dyck and BoolQ, it is -0.001840413; the historical 19-task diagnostic is -0.002445356. SQuAD is +0.000778361 CORE, while CoQA is -0.002624896. The exact source recipe and its mask settings must come from its declared control/manifest; an attempt name alone is not sufficient attribution.

A task with few examples has coarse steps: one COPA answer changes total CORE by 0.000909091; one repeat/copy answer changes it by 0.001420455. The repeat/copy gain of one answer is not persuasive evidence of systematic copying. Dyck's 215/1000 and 456/1000 improvements are much larger changes on that fixed task, though they still do not imply reading-comprehension transfer. BoolQ's fixed 62% baseline amplifies its contribution and can turn response-prior shifts into large CORE movements.

Conditional statistical bound, if examples were iid within a task: for paired raw accuracies p and q and unknown discordance d, |q-p| <= d <= min(p+q,2-p-q), and SE(q-p) = sqrt((d-(q-p)^2)/n). Under the conservative maximum d, extra16's nominal SE upper bounds are 0.01972 for Dyck, 0.01639 BoolQ, 0.02086 CommonsenseQA and 0.08476 COPA, all in raw accuracy units. Thus the large Dyck and CommonsenseQA movements are not explained by a few flipped cases; COPA's four-answer gain is weak. These conditional bounds describe uncertainty about a hypothetical iid task population, not evaluation randomness or training-seed variation, and do not establish an overall CORE confidence interval.

## Diagnostic taxonomy and prior evidence

The inspected configs/examples separate three mechanisms: direct scoring of candidate text; scoring a shared suffix under alternative contexts (Winograd/Winogrande); and exact-token continuation (knowledge, passage answers, symbolic strings and repeated text). Some MC tasks score a candidate label rather than its answer text. General passage comprehension can therefore remain unchanged while a label/yes-no prior or demonstration aggregation changes the score. The examples have no accompanying model logits or predictions, so this is an evaluator-grounded mechanism, not an observed 119 error attribution.

There is direct historical evidence for this failure mode in runs 97/99, already recorded in `00-baseline/artifacts/candidates-2026-10-22.md:245-270`: the saved diagnostic margin analysis reports nearly preserved BoolQ discrimination (AUC 0.632 versus 0.644), but yes predictions dropping 64.8% to 42.8%, attributable to changed handling of visible demonstration labels. The report also records a heavy letter prior on CommonsenseQA. That makes prior-sensitive task concentration a credible risk for 119, without proving it is 119's cause. Diagnostics should compare fixed-prompt margin/AUC and predicted-label distributions if existing traces are available; aggregate accuracy cannot replace those measurements. No inference calibration or task-specific score adjustment is proposed.

## Per-task comparison

All deltas below are contributions to the official 22-task CORE, not raw accuracy changes. Full precision, counts, task types, shots, baselines, raw/centered scores, headroom and one-answer score steps are in `agent-task-metrics.csv`.

| Task | n | Control centered | Extra16 delta CORE | QA/arithmetic02 delta CORE | Parent 103 centered |
|---|---:|---:|---:|---:|---:|
| bigbench_dyck_languages | 1000 | 0.110000 | +0.009773 | +0.020727 | 0.192000 |
| boolq | 3270 | -0.215194 | +0.005231 | +0.011303 | 0.036697 |
| copa | 100 | 0.240000 | +0.003636 | +0.001818 | 0.320000 |
| bigbench_cs_algorithms | 1320 | 0.388636 | +0.001928 | +0.001894 | 0.452273 |
| bigbench_operators | 210 | 0.104762 | +0.001082 | -0.000216 | 0.180952 |
| squad | 10570 | 0.245695 | +0.000430 | +0.000778 | 0.477200 |
| openbook_qa | 500 | 0.141333 | +0.000364 | +0.000364 | 0.213333 |
| lambada_openai | 5153 | 0.380555 | +0.000300 | -0.000856 | 0.488841 |
| bigbench_qa_wikidata | 20321 | 0.387432 | +0.000277 | +0.000351 | 0.551252 |
| bigbench_language_identification | 10000 | 0.179208 | +0.000275 | +0.000000 | 0.182508 |
| coqa | 7983 | 0.221596 | +0.000068 | -0.002625 | 0.331454 |
| bigbench_repeat_copy_logic | 32 | 0.000000 | +0.000000 | +0.001420 | 0.031250 |
| hellaswag_zeroshot | 10042 | 0.274514 | -0.000139 | +0.000404 | 0.446193 |
| hellaswag | 10042 | 0.269203 | -0.000187 | +0.000471 | 0.452566 |
| arc_easy | 2376 | 0.524691 | -0.000332 | -0.000765 | 0.613356 |
| jeopardy | 2117 | 0.057156 | -0.000515 | -0.000558 | 0.215872 |
| winogrande | 1267 | 0.076559 | -0.000574 | -0.000933 | 0.160221 |
| winograd | 273 | 0.245421 | -0.000666 | -0.000333 | 0.340659 |
| agi_eval_lsat_ar | 230 | 0.076087 | -0.000741 | -0.002223 | 0.141304 |
| piqa | 1838 | 0.431991 | -0.001187 | -0.000247 | 0.520131 |
| arc_challenge | 1172 | 0.139932 | -0.001551 | -0.001189 | 0.219568 |
| commonsense_qa | 1221 | 0.164619 | -0.006701 | +0.000605 | 0.082719 |


## Additional observed historical failures: runs 97 and 99 only

Source: ignored `119-autodata-103/out/core-layout-review-20261028-01/historical-dump-diagnosis.json`, prepared by the parent analysis from the existing 97/99 `core-dump-01` rank records. The parent validated all 22 task counts/accuracies against the corresponding pinned aggregate outputs and supplied SHA-256 manifests for 128 inputs. This reviewer inspected its aggregate token/choice diagnostics and concrete failed-example records across QA, knowledge, symbolic, schema and multiple-choice tasks. To interpret token errors, this reviewer decoded the stored prediction/actual IDs with the fixed official tokenizer: ZIP member `tokenizer.pkl` SHA-256 verified as `ae73c5f7a960edc56022dfd46a653df2b9b38d84456e5e9f48eb5e02a60c21c2` before trusted unpickling. No new model inference was performed; decoded benchmark strings are not reproduced here.

1. **QA failures concentrate at answer onset.** In 99, SQuAD token accuracy is 85.77% but exact accuracy 44.83%; 5,076 of 5,831 failed answers (87.05%) first differ at continuation token 0. CoQA is 72.45% token versus 33.36% exact, and 4,513 of 5,320 failures (84.83%) first differ at token 0. The inspected SQuAD failures include a wrong initial subword followed by six matching subwords, a wrong initial entity subword followed by two matching subwords, and an article/span-boundary mismatch in 97. CoQA examples show a missing answer-type head and an entity-onset/conjunction mismatch. These are actual stored token errors. Later matching tokens are conditional on the gold prefix, so they do not prove the model could generate the whole answer or had selected its correct source span. **Broad hypothesis:** improve question-conditioned selection of an exact source span and coherent answer boundaries using already-permitted source text; do not treat punctuation cleanup alone as the main route to QA gains.

2. **Knowledge errors include wrong content, not only exact-match harshness.** In 99, Jeopardy has 59.88% token versus 21.40% exact accuracy, with 91.83% of failed answers first differing at token 0; Wikidata is 64.73% token versus 56.24% exact, with 98.09% first-token failures. Inspected uncropped records include a wrong scientific-entity stem, a wrong first content word, and a semantically adjacent one-token substitute. The latter may reflect alternate wording; its semantic acceptability was not adjudicated. The clearly wrong stem/content selections show that end-of-answer formatting alone cannot explain the failures. **Broad hypothesis:** coherent source-derived definitions, entity relations and factual question/answer continuity may help; trailing-token optimization by itself will leave most of this error mass untouched.

3. **Symbolic arithmetic often preserves format while missing the result.** The inspected uncropped CS-algorithm and operator failures have the expected initial whitespace token but the wrong numeric-result token. In 99, 121 of 172 operator failures differ only at the final token; here those are multi-token answers, and the examples show that the final token carries the answer, not punctuation. CS-algorithm examples also select the wrong validity-class stem. In contrast, inspected Dyck failures select the wrong closing-symbol type or output whitespace where a closing symbol is required, despite no input cropping. **Broad hypothesis:** source-authored worked calculations, definitions and structured state transitions are a more relevant skill family than merely matching an Input/Output surface form. Computed answers or new exercises remain prohibited; the training evidence must already exist in permitted documents.

4. **Conditional copying and position control remain weak despite high token accuracy.** In 99, repeat/copy has 77.31% token accuracy but 0 of 32 complete answers; 97 has 77.69% token accuracy and 2 of 32 exact. In the inspected repetition failures, unchanged words mostly match, but position-dependent substitutions, insertion location and restart-of-repetition tokens fail. None is a final-token-only error. This is not evidence that the task is almost solved: teacher forcing supplies earlier gold words and the task requires a correct sequence of operations. **Broad hypothesis:** lawful source-derived copying/extraction and ordered-reference continuity are worth testing as broad sequence-control skills, with a full-answer success metric and more than a one-answer gain needed for confidence. Do not derive a repetition exercise or rule from these individual benchmark examples.

5. **MC failures include both label skew and ordinary semantic discrimination.** In 99, CommonsenseQA chooses candidate index 2 on 965 of 1,221 items (79.03%), while it is gold on 492 (40.29%); candidate 0 is chosen only 5 times despite 239 gold answers. Language identification also has strongly uneven prediction counts against nearly balanced gold counts. This is direct distributional evidence of skew, though counts alone do not identify its causal mechanism. Separately, inspected uncropped ARC, HellaSwag and schema examples choose a plausible but incorrect physical mechanism, continuation or referent; their saved candidate losses give the wrong alternative a strictly lower score. Thus context cropping cannot explain every MC failure. **Broad hypothesis:** coherent evidence-to-alternative comparison and stable use of demonstrations are higher-value targets than a benchmark-specific answer prior. The historical BoolQ margin analysis above provides stronger causal evidence for demonstration-prior sensitivity; no label-frequency constant or scorer adjustment should be learned from these diagnostics.

Two interpretation guards matter. First, concatenated decoded argmax tokens are teacher-forced predictions, not a free-running generated sentence; odd mixed stems must not be called observed generated hallucinations. Second, `last_token_only_errors` includes every failed one-token answer. In 99 Wikidata, 6,286 reported last-only errors reduce to 66 multi-token last-only errors after subtracting 6,220 one-token failures. In SQuAD, 996 reduce to 294; CoQA, 1,775 to 439; Jeopardy, 317 to 32. The raw last-only statistic cannot establish widespread trailing-punctuation failure, and multi-token final errors still need semantic inspection.

These five findings concern historical 97/99 checkpoints only. They strengthen the broad skill hypotheses and identify useful future diagnostics, but do not establish the failure distribution of 119, its submitted checkpoint, or the currently running allstack recipe. 119's existing aggregate concentration remains the measured evidence for 119.
