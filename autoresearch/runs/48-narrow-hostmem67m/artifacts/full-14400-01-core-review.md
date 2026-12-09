# Run 48 CORE analysis and next experiment proposal

Run 48 establishes a large four-hour language-modeling improvement with a modest, uneven capability gain. Preserve its 34.36B-parameter memory capacity. The next combined experiment should pair it with the proven efficient 19 × 1536 backbone, improve sparse learning, and expose normalized memory features across the hidden width. Increasing row count again is less supported than improving the backbone and how it uses memory. This updates the [previous campaign analysis and two GPT-6 Pro consultations](../../00-baseline/artifacts/strategy-2026-10-14.md); it is a proposal, not a launch or a demonstrated first-place solution.

## Completed measurements

| Four-hour local run | Public BPB ↓ | CORE ↑ | Updates | Tokens B | Median update s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31 | 0.778462905 | 0.250172709 | 43,927 | 46.060798 | 0.32 |
| 33 | 0.776291989 | 0.251346950 | 41,682 | 43.706745 | 0.34 |
| 48 | **0.745170550** | **0.255280432** | 36,893 | 38.685114 | 0.38 |

Run 48 improves BPB by 0.031121439 and CORE by 0.003933482 against 33, with 11.49% fewer updates. Run 33 is the closer control: it has the same 402,654,252-parameter dense backbone. It is still not a pure memory ablation because recipe, timing, data exposure and cooldown differ. Against 31, the deltas are −0.033292355 BPB and +0.005107723 CORE.

Run 48 charged 14,376.5 of 14,400 seconds, including its recorded finalization charge, and reports no budget violation. The 70,330,117,532-byte checkpoint remains on the server; its SHA256 is recorded in the [receipt](full-14400-01-transfer.json). All 15 received small evidence files were reverified. Checkpoint/runtime-dependency handoff remains partial. These are local development scores, not an official submission result. Run 42's local official receipt still says EXECUTING; no completed score is available to this analysis.

## What the 22 tasks actually show

CORE is the arithmetic mean of 22 baseline-centered task scores. For a task with raw accuracy a and baseline b, its score is (a−b)/(1−b). A centered-task change of 0.022 changes overall CORE by 0.001. Question counts do not change task weights.

Against 33, 13 tasks improve, seven regress and two tie. Positive task movements contribute +0.010199067 CORE; negative movements remove 0.006265585, leaving +0.003933482.

| Bundle category | Tasks | 33 centered mean | 48 centered mean | Contribution to total CORE change |
| --- | ---: | ---: | ---: | ---: |
| World knowledge | 4 | 0.317807 | 0.350001 | **+0.005853** |
| Language understanding | 6 | 0.295308 | 0.301218 | +0.001612 |
| Symbolic problem solving | 5 | 0.158626 | 0.158615 | −0.000003 |
| Commonsense reasoning | 4 | 0.263360 | 0.247475 | **−0.002888** |
| Reading comprehension | 3 | 0.213328 | 0.208629 | −0.000641 |

These are descriptive bundle categories, not alternate scoring objectives. HellaSwag appears twice, with zero and ten shots on the same questions; its two gains are correlated evidence.

**Factual recall is the strongest result.** Wikidata improves by 0.069534 centered against 33: 1,413 more correct answers out of 20,321. Jeopardy improves by 0.028814: 61 more correct out of 2,117. ARC also improves. This pattern supports useful factual/local memory, though it does not isolate a mechanism.

**Language understanding is mixed.** Both HellaSwag variants improve, as do LAMBADA and language identification. Winograd loses four correct answers out of 273, and Winogrande loses two out of 1,267. The Winograd drop has visible aggregate impact because of baseline centering and equal task weighting, but four questions should not carry an architectural diagnosis alone.

**Commonsense remains weak.** CommonsenseQA is 305/1,221 (24.98%), versus 339/1,221 (27.76%) in 33 and 453/1,221 (37.10%) in 31. The large −0.151515 centered drop against 31 overstates the memory-specific comparison: 33 already regressed substantially. The additional regression against 33 is −0.034808 centered, costing 0.001582 CORE. COPA falls from 66 to 64 correct out of just 100; PIQA and OpenBookQA improve slightly. Do not dismiss the entire family as noise, or attribute its whole deficit to the large table.

**Reading does not follow factual recall upward.** SQuAD loses 218 correct answers out of 10,570 versus 33; CoQA loses 25 out of 7,983. BoolQ improves by 12 answers, reaching 60.46%, but the bundle's baseline is 62%, so its centered score remains negative at −0.040560. Above 50% raw accuracy is not above the scorer's baseline.

**There is no demonstrated symbolic breakthrough.** LSAT and repeat-copy tie 33. Repeat-copy's 0.03125 is exactly one correct question out of 32. Algorithms regresses by 0.006818; Dyck and operators improve slightly. The apparent algorithms/repeat-copy gains against 31 do not survive the closer comparison. These tasks need better computation and context use; more n-gram rows alone have not supplied it.

**The horizon matters.** Relative to its own 1800-second probe, 48 gains 0.056714 CORE, with 18 improvements, three regressions and one tie. BPB improves by 0.070061281. CommonsenseQA, COPA and operators are the three regressions. A 30-minute probe can validate stability, throughput and early joint quality, but its ordering did not predict the four-hour ordering. Reject a poor short-run score as evidence for short-run promotion, not as proof that the architecture cannot pay at four hours.

There are no paired prediction records or repeat seeds here. The scorer is deterministic for a fixed checkpoint; one run 42 sensitivity comparison is not a universal 0.007 CORE noise bound. No significance claim follows from these aggregate results. The category counts come from actual bundle files: ARC Challenge has 1,172 records, despite the metadata CSV's stale 2,376 description. Counts are evaluation events, not unique questions across tasks.

## Implication for first place

The [preserved live response](full-14400-01-core-leaderboard.json) has API update time date withheld. First remains shiv at BPB 0.700766474 / CORE 0.335045248 with 77.149B reported parameters and an 80.517GB checkpoint. At the current fitted exchange of about 1.556957 BPB per CORE, roughly 74% of the illustrative gap from local 48 is CORE. Local and official results are different evaluations; this is target arithmetic, not a rank prediction. [Public leaderboard API](https://v9bq52h2rk.execute-api.us-east-2.amazonaws.com/v1/leaderboard)

If 48 recovered every regression against 33 while retaining all gains, CORE would be 0.261546, still 0.073499 short of the leader. At BPB 0.745171, tying the current fitted composite would require CORE about 0.363565. A balanced 0.705 / 0.340 would beat this snapshot on the fitted scale; it is an aspiration, not a forecast.

Them Bones remains 0.735251 / 0.276241. Its checkpoint still fits our exact 34.36B BF16 bank plus roughly 711M FP32 parameters. That makes stronger dense capacity with large memory a useful hypothesis. It does not reveal their architecture. Shiv's compact bytes per parameter supports compact storage, not an instruction to double our table immediately. A one-run local-to-official offset from 31 should not be applied as a forecast for 48.

## One combined 1800-second candidate

**Backbone: the proven 19 × 1536 efficient run 42 source.** Its approximately 800.6M dense parameters provide substantially more capacity than 48's 402.7M, without making the first combined experiment depend on a new heterogeneous optimizer layout. Preserve full topology, fresh seed 42, all 6,500 shards, sequence length, batch, numerical checks, schedule and scorers. Run 42's official result remains a pending control, not evidence of a measured four-hour win.

**Memory: retain 48's 8 × 67,108,864 × 64 bank.** Preserve the four bigram and four trigram heads, BF16 storage/transport and current delayed pipeline. This retains the capacity that paid at four hours without quadrupling bytes read per lookup. Do not change to 69B, INT8 storage or long n-grams in this combined probe.

**Learning: the previously reviewed direction-preserving row-RMS proposal.** Use no momentum, beta2 0.95, FP32 row second moments and explicit decay for missed global update events. Coalesce signed duplicate gradients before the single world-size division; keep FP32 masters and BF16 shadows. The estimated persistent memory state falls from about 343.6GB to 210.5GB before exchange buffers. This is an algorithmic hypothesis, not a repair of a proven Adam bug. Match initial update RMS analytically and verify actual distributions against an independent oracle. The earlier narrow LR starting convention 0.10270 scales to approximately 0.08385 at width 1536; neither value is a tuned optimum. Do not alter dense/value-embedding LRs to implement a memory-only LR change.

**Integration: retain the existing early value path and add one normalized projected residual after block 2.** Project the 512 memory features to all 1536 hidden dimensions, using FP32 normalization with a fixed numerical floor and a zero-initialized output projection. This adds 786,432 parameters, without wider host-table reads. The existing value path trains the initially zero bank, so the new zero projection does not leave the entire memory branch dead. The added branch starts with zero effect on parent logits. It gives subsequent Q/K and MLP computation access to projected features, whereas the current padding feeds only the first four of twelve attention-head value slices. Projection expands access, not the number of independent memory features. This is a compromise relative to the earlier genuinely full-width table proposal, which costs more host traffic.

Train the new projection in its own AdamW group, using the previous projection convention of 0.001 × model-width LR scaling, betas (0.9, 0.95), and no weight decay. Keep it outside the dense Muon group. This is a declared starting point, not a measured optimum.

Do not transplant 47's gate unchanged. It gained BPB but lost CORE; 44 also failed joint quality. A normalized residual without the key/gate branch has fewer moving parts and avoids claiming that gating itself was isolated. It can still fail, and the retained value path can still interfere with capability learning.

**Addressing: independently signed causal hashes.** Generate coordinate signs from each original n-gram, independently of its bucket hash, and apply them to both reads and gradients before duplicate coalescing. Keep training and inference identical, preserve sequence boundaries and use a private RNG stream. A sign derived only from the bucket is just a reparameterization and provides no collision cancellation. This has a mathematical motivation; its measured quality benefit remains unknown.

These changes form one combined quality test. We give up attribution between components in exchange for testing the package, as requested. Repair it in the same canonical experiment with unique attempt identities and source hashes; every learning probe starts fresh. Do not inherit failed 44/47 sources or continue training their checkpoints.

**Working finish line.** CPU/oracle parity, causal and batch-independent inference, and a bounded native integration check must pass before the fresh 1800-second probe. Include serialization in charged time and complete both full scorers. Predeclare a median update gate around 0.85s for this 19-layer package, versus 46's measured 0.79s; this is a proposed gate, not a prediction. Check host waits, total completed updates and finalization time, not only rounded medians. A useful quality target is CORE at least 0.215 with BPB no worse than 48's 0.815232 at 1800 seconds. Evaluate the full current joint metric and all task contributions; the target is an engineering screen, not a statistical threshold or permission to launch four hours.

**Why defer 24 layers.** The previous Pro-backed 24 × 1536 capacity target remains plausible, but the measured CPU metadata audit shows a doubled gradient buffer at 20 layers. Host optimizer savings do not fix device HBM. Packing, QKV representation, device fit and speed must first be demonstrated. Run 48 strengthens the case for preserving proven memory capacity; it does not supply those missing device measurements. The 19-layer package is the more defensible first combined probe.

## Reproduction and evidence

The [complete task data](full-14400-01-core-analysis.csv) and [machine-readable reconciliation](full-14400-01-core-analysis.json) include raw/centered scores, both four-hour controls, 48's short probe, counts, task types, shots and aggregate contributions. The pinned bundle archive, its metadata, trusted scorer sources and received small evidence hashes were verified. No model checkpoint was scanned and no evaluation or training was launched.

```bash
UV_NO_SYNC=1 uv run --locked python autoresearch/runs/48-narrow-hostmem67m/support/analyze_core.py --bundle $HOME/.cache/neuron_competition_r2/eval_bundle
make lint
make check
make autoresearch-check
```

Validation passed: the reconciliation reproduced all four 22-task means and checked all 15 received evidence files; `make lint`, `make check` and `make autoresearch-check` passed. The first research validation encountered pre-existing stale generated graph data; `make research ARGS=leaderboard` refreshed it and the rerun passed. The second leaderboard response at time withheld left the leading scores and fitted exchange unchanged. The unrelated `graph/layout.json` was preserved byte-for-byte. No native execution of the proposed architecture has occurred.

## All 22 task results

Raw accuracy is a percentage. Centered scores and deltas are decimals. MC chooses the lowest mean answer-token loss; schema tasks use the analogous contextual alternatives. LM requires every teacher-forced continuation argmax to match. These semantics make the LM scores stricter than token accuracy or semantic answer matching; no scorer or prompt change is proposed.

<!-- generated task table -->

| Task | N | Type/shots | Raw 48 % | Centered 31 | Centered 33 | Centered 48 | Δ vs 33 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| agi_eval_lsat_ar | 230 | MC/3 | 24.78 | 0.038043 | 0.059783 | 0.059783 | +0.000000 |
| arc_challenge | 1,172 | MC/10 | 36.69 | 0.151308 | 0.146758 | 0.155859 | +0.009101 |
| arc_easy | 2,376 | MC/10 | 67.76 | 0.559484 | 0.548822 | 0.570146 | +0.021324 |
| bigbench_cs_algorithms | 1,320 | LM/10 | 43.41 | 0.390909 | 0.440909 | 0.434091 | -0.006818 |
| bigbench_dyck_languages | 1,000 | LM/10 | 8.70 | 0.078000 | 0.085000 | 0.087000 | +0.002000 |
| bigbench_language_identification | 10,000 | MC/10 | 25.51 | 0.170737 | 0.174367 | 0.180528 | +0.006161 |
| bigbench_operators | 210 | LM/10 | 18.10 | 0.176190 | 0.176190 | 0.180952 | +0.004762 |
| bigbench_qa_wikidata | 20,321 | LM/10 | 54.13 | 0.448305 | 0.471729 | 0.541263 | +0.069534 |
| bigbench_repeat_copy_logic | 32 | LM/10 | 3.12 | 0.000000 | 0.031250 | 0.031250 | +0.000000 |
| boolq | 3,270 | MC/10 | 60.46 | -0.047803 | -0.050217 | -0.040560 | +0.009657 |
| commonsense_qa | 1,221 | MC/10 | 24.98 | 0.213759 | 0.097052 | 0.062244 | -0.034808 |
| copa | 100 | MC/0 | 64.00 | 0.280000 | 0.320000 | 0.280000 | -0.040000 |
| coqa | 7,983 | LM/0 | 29.27 | 0.307153 | 0.295879 | 0.292747 | -0.003132 |
| hellaswag | 10,042 | MC/10 | 53.56 | 0.352984 | 0.358826 | 0.380734 | +0.021908 |
| hellaswag_zeroshot | 10,042 | MC/0 | 53.75 | 0.362013 | 0.355374 | 0.383390 | +0.028016 |
| jeopardy | 2,117 | LM/10 | 13.27 | 0.089277 | 0.103921 | 0.132735 | +0.028814 |
| lambada_openai | 5,153 | LM/0 | 44.58 | 0.438579 | 0.433922 | 0.445760 | +0.011838 |
| openbook_qa | 500 | MC/0 | 38.40 | 0.157333 | 0.170667 | 0.178667 | +0.008000 |
| piqa | 1,838 | MC/10 | 73.45 | 0.478781 | 0.465724 | 0.468988 | +0.003264 |
| squad | 10,570 | LM/10 | 37.37 | 0.392148 | 0.394324 | 0.373699 | -0.020624 |
| winograd | 273 | schema/0 | 65.20 | 0.355311 | 0.333333 | 0.304029 | -0.029304 |
| winogrande | 1,267 | schema/0 | 55.64 | 0.111287 | 0.116022 | 0.112865 | -0.003157 |
