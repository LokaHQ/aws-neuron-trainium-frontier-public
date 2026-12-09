# Best-server CORE traces, original answers, and final probe priorities

Analysis on date withheld; server inventory observed at time withheld–time withheld
(time withheld–time withheld local time). Evaluation analysis only. No training source,
inference, evaluator, task data or fitted constants were changed.

**Subsequent direct-answer audit:** [revised analysis and preferred layouts](answer-audit.md)
uses original answer cases and a bounded permitted-source census. It supersedes
the earlier suggestion that enabling the existing conversation miner is sufficient:
only12 sampled documents pass that parser; intact2–3-turn source blocks and
native prefix completion are better-supported additions.

## Outcome

The best completed server CORE result remains **run153 F5,
0.3617537294587642**, attempt `full-14400-f5-20261103-01-01`, trainer SHA256
`aa36a34e165fa80bb0e0fcadb0036068a4f8f161d20a38f6a774113bbfa0003b`. Its previously measured public BPB is 0.6962517893345644. F5E is second on
CORE at 0.3590805854820167. The live run156 four-hour job is not a completed
comparison in this inventory. [All-run maximum and live checksum verification](server-best-verification.json),
[server inventory and coordination](server-inventory.json).

**The corrected target is 0.385–0.390 CORE**, requiring +0.02325 to +0.02825
absolute CORE, or removing3.64–4.43% of the incumbent's remaining centered
error. The user corrected the earlier0.685–0.690 label after the initial
analysis. This is a plausible experimental scale for broader answer-selection
gains, although no measured candidate yet establishes it. The most credible
probes target answer discrimination and passage/conversation answer selection.

## Rules provenance and boundary

The user supplied this AWS update verbatim during this analysis:

> Because the competition has less than 12h we are giving you the ability to analyse the original answers of the CORE 22 tasks for evaluation and their ground truth answers

This is user-supplied organizer text; no public URL or independent publication
timestamp was supplied. The public repository's latest Round2 commit returned
by GitHub remained date withheld's `8005d3f3`. The quoted update permits the
evaluation inspection performed here. It does not explicitly permit putting
CORE questions, answers, exemplars or derivatives into training, nor answer
lookup, inference task detectors or out-of-run fitted calibration. Those
earlier restrictions remain the boundary for the proposed experiments.

Ground truths were read directly from the pinned local bundle; no benchmark
records or answer strings are emitted into these aggregate artifacts. Training
proposals below use only original records from permitted shards00000–06499,
with their original answers, fixed labels, reordering and masks. No computed
answer exercises or benchmark-derived prompt banks are proposed.

## What was checked

The complete F5 diagnostic dump is on the server at:

```text
/mnt/frontier-data/frontier-attempts/153-qapack-152/full/full-14400-f5-20261103-01-01/traces-7953abf0/
```

Its64 rank files were already retained locally under
`154-stack-153/out/core-review-20261104-01/f5/`. This analysis rechecked their
sizes/SHA256s, and compared their canonical manifest hash to a fresh server
hash: `18a7b8acb0ee7fd6be93582fccef677ac552965d89f814914404b32fd2409e45`. It also verified the64 F5E files for the paired comparator. A second F5 dump,
`traces-182699eb`, contains a smaller subset; the complete dump was used.

The bundle archive matches pin
`90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200`;
all23 unique configuration/metadata/dataset members used here agree with
the archive byte-for-byte. The analysis joins each trace to the actual dataset using the trusted
`Random(1337)` shuffle, checks all91,037 task/index identities and gold
labels/continuations, and reconstructs all22 raw scores and the full centered
CORE to1e-12. Per-file bundle hashes are in [analysis.json](analysis.json).

The scorer averages22 centered task scores:

```text
CORE = mean_task((accuracy - pinned_random_baseline) / (1 - pinned_random_baseline))
```

There are **13 choice/schema tasks and9 exact-match tasks**. Example counts do
not determine task weights:32 copy examples get the same task weight as20,321
Wikidata examples. Exact-match predictions are teacher-forced token argmaxes,
not free-running generations. Formatting-equivalence checks below are ceilings
on recorded errors, not alternative scoring rules.

## All22 tasks and the ground-truth forms that matter

| Task | Examples | F5 raw accuracy | Scored ground truth / useful training form |
|---|---:|---:|---|
| HellaSwag zero-shot |10,042|59.96%|Full natural-language ending; next-span continuation |
| HellaSwag10-shot |10,042|60.13%|Same examples, different demonstrations; continuation with demonstrations |
| Jeopardy |2,117|21.73%|Exact short factual answer; native clue/answer records |
| Wikidata QA |20,321|59.38%|Exact entity/relation completion; native factual completions |
| ARC Easy |2,376|70.29%|Full option text after a question; native answer-text supervision |
| ARC Challenge |1,172|41.04%|Full option text; native science/causal answer discrimination |
| COPA |100|66.00%|Causal continuation, not an answer letter |
| CommonsenseQA |1,221|49.96%|A–D letter for options embedded in the query |
| PIQA |1,838|76.22%|Full procedural option text |
| OpenBookQA |500|40.20%|Full sentence/phrase completion |
| LAMBADA |5,153|47.97%|Exact final word, possibly multiple BPE tokens |
| Winograd |273|67.40%|Common suffix scored under two different candidate contexts |
| Winogrande |1,267|59.51%|Common suffix scored under candidate contexts |
| Dyck |1,000|86.70%|Exact closing-bracket sequence |
| LSAT analytical reasoning |230|31.30%|A–D letter after a passage, question and full options |
| CS algorithms |1,320|45.76%|1,000 validity labels plus320 numerical LCS lengths |
| Operators |210|19.52%|Exact numerical result conditional on an operator definition |
| Repeat/copy logic |32|0.00%|Exact instruction-dependent repeated/transformed phrase |
| SQuAD |10,570|60.70%|Exact answer span after a passage and question |
| CoQA |7,983|28.61%|Exact contextual answer using story and prior question/answer turns |
| BoolQ |3,270|70.15%|`yes`/`no` after passage and question |
| Language identification |10,000|26.10%|A–D letter mapping a sentence to one of four language names |

Pinned baselines sometimes differ from actual option chance. Language ID has
four choices but a9.1% pinned baseline; CommonsenseQA and LSAT have four
choices but20% baselines; BoolQ uses62%. These are organizer inputs, preserved
unchanged. Raw26.1% language ID is close to four-choice chance, even though its
centered score is0.1870. [Exact per-task table and headroom](tasks.csv).

## Findings that should drive the probes

### 1. Letter selection is a real failure, especially on long exam records

LSAT predicts D197/230 times (85.65%); only69/230 gold answers are D. Of161
non-D gold answers, F5 gets7 correct (4.35%). Its overall31.30% is only1.30
percentage points above always choosing D. F5E shifts this bias but remains
weak, at26.96% overall. This evidence supports testing native answer selection;
it does not establish whether label priors, reasoning or training-context
coverage causes the failure.

F5 already uses option rotation, IID label plans and both letter/text forms. Re-enabling those is not an improvement. Its MC packer groups4–10 records;
the source extractors mostly accept a single question line, and the extended
stem patterns cap it at300 characters. An intact passage-plus-question MC lane
is a substantive addition. It must preserve actual source passage, options
and key; reject missing evidence and ambiguous keys. Deduplicate original
questions rather than counting rotations as independent supply.

The prepared155 ranking objective supplies another substantive mechanism:
positive answer CE plus correct-versus-original-wrong-answer discrimination,
backpropagated through the full model. Extend it to both letter and answer-text
views. Mean-loss continuation discrimination is relevant to full-text tasks;
for schema tasks the corresponding form is the same suffix under alternative
source contexts, only where the source already supplies a valid pair and key. Do not fabricate schema answers or distractors to imitate benchmark records.

### 2. Passage answers need better selection and conversation coverage

SQuAD has the literal answer retained in the current passage on all10,570
examples. Its current examples have median182 tokens, none exceeding1024. All scored inputs hit1024 because demonstrations are left-cropped; this does
not mean the current passage or answer was lost. First-token mismatch accounts
for87.22% of its4,154 errors. Enlarging context cannot fix the measured
current-passage truncation problem, because that problem was absent here.

CoQA is28.61% overall,23.71% on non-yes/no answers and50.27% on yes/no answers. It falls to11.35% exact accuracy on the1,471 answers with at least6 BPE tokens. The existing conversation miner permits at most5 **words**, and `convqa` is
not in F5's enabled task kinds. Words and BPE tokens are different units; this
is a source-code length/coverage mismatch, not a measured count of excluded
training answers. Enable native intact conversations with their actual story,
turn order and original answers, including longer answers that fit1024.

Of63 cropped CoQA current examples, the literal answer substring is lost in
only1; this is a string-based diagnostic and not semantic answerability. Most of the larger deficit remains with evidence available. Pair intact QA
layouts with answer-only/onset loss emphasis; do not just increase global QA
volume. F5E improved CoQA but regressed overall CORE, so volume alone is not
a demonstrated solution.

### 3. Symbolic weakness is specific; generic bracket completion is insufficient

Within CS algorithms, F5 gets571/1,000 bracket-validity examples correct:
486/568 Invalid and85/432 Valid. Always Invalid would get568/1,000. Its
86.7% Dyck completion therefore does not transfer to validity classification. LCS is33/320 (10.31%), while operators remain19.52% exact. These are not
primarily case or whitespace errors.

A native input/output validity lane is worth a small, supply-gated test if
permitted shards already contain explicit labeled records. Preserve their
actual answers; do not calculate labels for new exercises. Fixing all429
validity errors would add only0.01477 total CORE. New LCS/operator generators
are not authorized by the supplied evaluation-only rules update.

Repeat/copy0/32 has a theoretical0.04545 CORE ceiling, but no measured evidence
that ordinary repetition layouts will solve its compositional instructions. Only use original instruction/response pairs already present in the corpus. Do not let this tiny task dominate the final probe decision: each one-example
flip changes aggregate CORE by0.00142045.

### 4. Language identification is a coverage problem as well as a label problem

The original answers span1,000 distinct languages;68 have0/10 correct. Gold
positions are nearly balanced but predicted A is only16.94% versus25.02% gold. Most option-loss margins are small, yet true gold ranks are close to uniform
across1–4. Small margins here do not imply useful hidden knowledge. A
multilingual/language-name lane needs native explicit text/label pairs from
the permitted corpus and a supply census. Merely balancing answer letters
cannot establish1,000-language competence. Do not infer labels from filenames,
call external language ID or hard-code benchmark language mappings.

## Headroom and the corrected0.385–0.390 target

| Counterfactual on the existing F5 predictions | Resulting CORE |
|---|---:|
| Correct every case-only exact-match failure |0.365802|
| Oracle selects correct F5/F5E prediction per example |0.431869|
| Correct every choice error within0.10 mean-token CE |0.429325|
| Correct every choice error within0.50 mean-token CE |0.583286|
| Make all9 exact-match tasks perfect, other tasks unchanged |0.602495|
| Make all13 choice/schema tasks perfect, exact tasks unchanged |0.759259|

These are different, non-additive oracle scenarios, not implementable
inference schemes or predictions of training gains. The language-ID margins
inflate the near-miss ceilings despite near-chance accuracy.

An illustrative uniform raw-accuracy improvement of **2.447–2.974 percentage
points across all13 choice/schema tasks**, with exact tasks unchanged, is
the arithmetic needed for0.385–0.390. Specifically, +2.5 points yields
**0.385502**, and +3 points yields **0.390251**. These are feasible score
scenarios, not measured improvements or forecasts; correlated tasks and
regressions elsewhere still matter.

A mixed scenario can share that burden with QA: +5 raw points on CoQA adds
0.002273 CORE, leaving about2.208–2.734 points of uniform choice/schema
improvement. Case-only fixes alone still cannot reach the corrected target. Select probes on complete CORE and BPB rather than requiring every task to
improve uniformly. The0.385 lower bound is the proposed four-hour quality
target, with0.390 as the stretch target; an1800s probe is a relative comparison,
not required to reach the four-hour absolute target.

## Probe decisions for – local time

The user confirmed this window and wants as many useful probes as possible.
time withheld is the earliest availability, not permission to preempt the current job.
time withheld is the user's planning cutoff for another submission, not an independently
verified official deadline. No four-hour run or submission is ordered by this
analysis. There is no armed launcher or autonomous queue.

The last156 full-topology1800s probe took67m52s through both scorers. Three
similar probes consume3h23m36s of the3h30m window, leaving6m24s for all
transitions, decisions and packaging. **Plan two fully scored probes, with a
third only if actual runtimes and remaining time support it.** Shortening the
budget, topology, corpus or CORE suite to fit more jobs is not acceptable.

1. **First: native answer discrimination.** Retain one exact selected backbone
   and finalization recipe; add intact native passage/question/option/key
   records and dual letter/text selection losses. Reuse155's signed-gradient
   implementation only after its native parity gate passes. Keep the fixed
   numerical checks and ordinary LM anchor. A concrete starting objective is
   the already prepared155 alternate-update schedule: at peak, auxiliary
   updates use0.6 LM +0.2 positive-answer CE +0.2 margin objective, ordinary
   updates use LM; average peak80/10/10. Margin0.10 is a proposed training
   hyperparameter, not a CORE-fitted inference constant. This tests a new
   gradient mechanism and missing intact contexts together; attribution is
   intentionally limited.
2. **Decide the second after that result.** If implementation is stable and
   selection improves broadly, combine it with native conversational/span QA
   and answer-onset emphasis. One explicit bounded combination alternates
   ordinary LM updates with auxiliary updates; half of auxiliary updates are
   the MC objective above, half are0.8 LM +0.2 onset CE. Mean peak coefficients
   are85/5/5/5 for LM/positive-answer/ranking/onset. This intentionally trades
   some ranking weight for QA coverage. If the first probe regresses broadly,
   use a QA-only alternative on the same base instead of stacking the failed
   candidate. Every probe still initializes from fresh seed42.
3. **Conditional third:** compare the better mechanism with a small native
   validity/long-cloze allocation only if original source pairs have sufficient
   unique supply, prior gates pass and both scorers can finish before the cutoff
   with package-review time reserved. Otherwise stop at two. Do not fabricate
   symbolic exercises or enable every low-supply lane merely to fill a probe.

Before the first launch, inspect156's completed source and both scores if
available. Its current2x-memory job is not yet a validated parent; a worse or
failed156 must not become the base. Hold the chosen architecture/table capacity,
save controller and schedule fixed across the head-to-head comparisons. A
source-matched existing1800s control is preferable; without one, the first
probe is a head-to-head reference for the second, not proof of improvement
over four-hour F5.

CPU preparation/native parity, source-only supply and a real device release
are prerequisites. Ensure auxiliary phases actually occur before planned
table freeze/stop in the1800s budget; preserve the declared schedule horizon
and document any new schedule rather than silently compressing it. Count
global unique source questions, actual answer-loss tokens and presentation
limits; rotated views are not independent examples. No per-task benchmark
answer frequencies may be fitted into sampling or inference.

Compare complete per-task CORE deltas, BPB, charged time, save completion and
the contribution remaining after removing the largest positive task. With
32 copy and100 COPA examples, a few flips are weak evidence. An1800s ranking
is provisional and cannot promise a four-hour or official result. Preserve
both pinned scorers and exact source/checkpoint hashes for each result.

## Reproduction and deliverables

```bash
.venv/bin/python autoresearch/runs/153-qapack-152/support/analyze_core_groundtruth_20261104.py
make lint check autoresearch-check
```

Inputs must be the existing ignored trace directories and checksum-pinned
bundle. The script performs no model forward pass or device work. Outputs:
[aggregate analysis](analysis.json), [all22 tasks](tasks.csv),
analysis log (`analysis.log`; local artifact), and the server evidence linked above.

The proposed training additions have **not** been implemented or measured by
this analysis. No checkpoint was produced, transferred or rescored. Check
results and limitations are recorded in [verification.md](verification.md).
