# Final CORE candidate: native discrimination plus answer-onset training

date withheld. The user requested the latest existing CORE traces and a proposal targeting0.38 while156 trains. This is CPU analysis and a proposed recipe, not an execution order. No new run, device job, probe, scorer pass or queue was started.

## What was retrieved and verified

Latest completed diagnostic source:154 `full-14400-f5e-20261104-01-01/traces-7953abf0`, checkpoint trainer `39fe8b8be18b5029ca48d7bfd5025c9f927e7e02af36520868302a6fbd877b34`. Comparator:153 `full-14400-f5-20261103-01-01/traces-7953abf0`. All128 rank files,28,823,538 bytes, were copied locally and checked against server SHA256/size records. Each model has91,037 examples across22 tasks, with identical task/index/gold identities. Every task accuracy and both full CORE totals reproduce the pinned scorer outputs to1e-12. Provenance includes the original source hashes, run statuses and pinned scorer/bundle hashes in the [transfer manifest](transfer-manifest.json).

Raw prediction/gold strings remain in ignored `154-stack-153/out/core-review-20261104-01/`. They are diagnostic-only and must never enter training, source selectors, templates, fitted constants or inference. Published artifacts contain aggregate scores and error counts. Prediction strings are concatenated teacher-forced predictions, not free-running generations.

## Findings that change the decision

| Result | F5 | F5E | Contribution to total CORE change |
|---|---:|---:|---:|
| Full22-task CORE |0.361754|0.359081|−0.002673|
| CoQA accuracy |28.61%|31.93%|+0.001509|
| ARC-Challenge accuracy |41.04%|42.15%|+0.000672|
| CommonsenseQA accuracy |49.96%|51.19%|+0.000698|
| LSAT accuracy |31.30%|26.96%|−0.002470|
| Winograd accuracy |67.40%|65.20%|−0.001998|
| Winogrande accuracy |59.51%|58.17%|−0.001220|
| Dyck exact match |86.70%|83.50%|−0.001455|

F5E is not an overall improvement over F5. Its three LSAT/schema regressions alone cost0.005688 CORE. Increasing late QA volume or moving it earlier is not sufficient evidence for the final design. Capacity and training-time differences mean the comparison does not isolate a single causal change.

**Case normalization alone cannot reach the target.** Fixing every case-only error in every task would add at most0.003939 CORE to F5E, reaching approximately0.36302. That is an oracle diagnostic ceiling, not an inference transformation or predicted training gain. It leaves most of the0.020919 gap untouched.

**Choice discrimination has substantial measured headroom.** Winogrande has214 incorrect decisions within0.1 mean-token-loss of the correct choice, out of530 errors. Winograd has35/95 in that band; PIQA113/451; ARC-Challenge58/678. These are raw loss margins, not calibrated confidence estimates. Correcting all near misses would be an unrealizable oracle; their presence supports testing a margin objective rather than assuming the model lacks all relevant content knowledge. CommonsenseQA still overpredicts C (594/1221 versus492 gold), while LSAT predicts C/D198/230 times versus126/230 gold. Many other choice tasks have balanced position counts, so there is no justified universal label-bias correction.

**Passage answers still fail at onset.** SQuAD's first mismatch is at answer token0 in3759/4253 failures (88.38%); CoQA4628/5434 (85.17%). First-token mismatch does not distinguish missing knowledge from span selection or formatting by itself. However, most later answer tokens cannot repair an incorrect onset under exact-match scoring. Generic source-grounded answer-onset supervision is worth a bounded allocation.

The existing F5S-safe source already has IID answer-label plans and within-session question deduplication. Re-enabling those switches is not a new fix. Repeat/copy remains0/32 and small tasks can move CORE by a few examples; that does not justify writing benchmark-derived exercises or betting the final run on a tiny task.

## Recommended coherent final candidate

**Extend the prepared155 signed-row objective with two source-native answer forms and a bounded QA-onset stream.** Preserve the selected incumbent's architecture and ordinary language-model anchor; make the training objective spend more gradient on selecting the right source answer.

1. Native MC pairs use the original question, all original3–5 options and native key. Half score original correct/incorrect **option text**; half score the corresponding **answer labels**. Relabel/permutate original options deterministically and track the true key. Incorrect continuations must be genuine source options, not fabricated answers or QAMC distractors. Label and text forms align broad choice tasks without inference task detection or evaluation-derived label priors.
2. Preserve155's global question deduplication, single-rank ownership, source-only eligibility census and at most two presentations per question. Keep its all-ones/signed CE parity and fixed native numerical gates. Its existing NKI kernel remains unvalidated on native hardware; the fact that it is prepared is not a passing device gate.
3. Add positive QA-onset updates from intact native source QA records already harvested by the trainer. Score the first actual answer token at its joint-tokenizer boundary, with the complete question/evidence context in the row. Do not compute or invent answers. This requires a new sampler/mask implementation and gradient checks; it is not currently implemented in155.
4. Use every other update for auxiliary work. Alternate those auxiliary updates equally between MC pairs and QA-onset records. At peak, MC updates use `0.6 LM + 0.2 correct-answer CE + 0.2 R`; QA-onset updates use `0.8 LM + 0.2 onset CE`; remaining updates use ordinary LM. Here `R = 0.5 mean(relu(0.10 + correct_mean_CE - wrong_mean_CE))`. Average peak coefficients are **85% LM /5% answer CE /5% ranking /5% QA onset**. These are proposed hyperparameters, not fitted CORE constants or measured optimal values.
5. Retain the original F5/F5S75% late-mixture settings rather than stacking F5E's earlier curriculum change. Ramp auxiliary work late: nominal60% start,65% peak, taper before actual host freeze or planned stop, whichever is earlier. Derive bounds from the actual save controller, not an assumed92% end. Allocate the candidate rows inside the existing batch and compile the same fixed metadata shapes from startup. Preserve both pinned scorers,400s end margin, fresh seed42, all6500 training shards and64-rank LNC2 execution.

Implementation reuses155's per-token signed CE scales and full-model backpropagation, rather than building a new model family. It still needs native parity, global supply/coverage and stability validation. QA-onset masking must preserve setup/LM normalization and exactly one global distributed reduction convention. No new count-derived saved structure or independently trained predictor is proposed.

## What reaching0.38 would require

Relative to F5E, the gap is0.020919. A **counterfactual**2.2 percentage-point raw accuracy gain across11 broad choice/schema tasks plus3 points each on SQuAD and CoQA gives approximately **0.38036**, provided the other9 tasks do not regress. HellaSwag's two variants are correlated; this is score arithmetic, not evidence of independent gains or a forecast. [Exact scenario](target-scenario.json).

This is the strongest evidence-grounded learning change identified here, but there is no basis for promising0.38. Adding auxiliary gradients can worsen BPB, calibration or throughput. More sparse table capacity is already being tested by156 and does not directly address all of these errors.

## Parent and decision gate

Wait for156's exact completed source and both scores before selecting the final backbone/table configuration. If it improves the incumbent under unchanged checks, port this objective onto that measured source; otherwise retain the known F5/F5S1x recipe. Do not stack a failed156 or treat its current incomplete run as a validated parent. Every new competition run starts from fresh initialization, not the preceding checkpoint.

Suggested success criterion: CORE at least0.38, BPB cost no more than0.003 versus the chosen matched incumbent, positive aggregate CORE delta after removing the largest positive task contribution, unchanged numerical gates and complete charged-budget/export evidence. These are proposed acceptance criteria, not execution authority. A full64-rank native check must exercise signed gradients and the new masks before the last full run; no such check or queue was launched here.

## Reproduction and limits

Run `python3 autoresearch/runs/154-stack-153/support/analyze_core_traces_20261104.py` against the retrieved ignored inputs. [Aggregate analysis](analysis.json), [all22-task comparison](task-comparison.csv), execution log (`analysis.log`; local artifact). The script checks input hashes, duplicate IDs, matched gold labels, choice argmins, all task accuracies, both centered totals and the summed task delta. Paired differences are not independent-seed uncertainty estimates. Source-only supply, native costs and training gains remain unmeasured.
