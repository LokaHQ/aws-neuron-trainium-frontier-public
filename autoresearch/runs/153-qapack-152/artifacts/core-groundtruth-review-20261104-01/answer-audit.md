# Revised CORE analysis using the original evaluation answers

date withheld. Target: **0.385–0.390 CORE**. This is a new analysis of
individual original answers, question structures and native training supply,
not just a recalculation of the earlier aggregate report.

## Decision

**The strongest combination remains answer discrimination plus better
contextual answer supervision, but the layout recommendation changes.**
Do not merely enable the existing conversation miner or allocate more QA
volume. Build intact, short source QA blocks and native prefix-completion
examples, and emphasize the actual answer entry. Test native correct/wrong
answer discrimination with those layouts when the signed-gradient device
gate passes. Symbolic validity and repeat/copy are lower priorities because
the bounded source sample did not establish useful native supply.

The fresh server inventory still ranks F5 first among completed CORE results:
**0.3617537294587642**, trainer `aa36a34e`, attempt
`full-14400-f5-20261103-01-01`. The current156 four-hour attempt was incomplete
at inspection. [Fresh server response](server-best-reanalysis.json).

## What AWS's update enabled here

The user supplied the organizer statement:

> Because the competition has less than 12h we are giving you the ability to analyse the original answers of the CORE 22 tasks for evaluation and their ground truth answers

I used that permission to read the original examples and answer strings,
join them to individual predictions, reconstruct prompt properties, inspect
answer conventions and examine representative failures. The supplied wording
allows this evaluation analysis; it does not itself say CORE content may enter
training. All proposed training text below comes from original permitted-shard
records. No benchmark-derived answer bank, inference calibration or scoring
change is proposed.

## Evidence and scope

- Reused the complete checksum-verified64-rank F5 dump and64-rank F5E comparator. All91,037 F5 examples across22 tasks match the original shuffled ground truths. All task scores and aggregate CORE reproduce the pinned scorer.
- Reconstructed the scored first-option context lengths for **all11,451
  examples in the three letter-output tasks**. Each agrees with the traces. The demonstration index sampling agrees with the trusted scorer's exact
  selection on checked cases.
- Examined original teacher-forced prediction strings and gold answer forms
  for all9 exact-match tasks, not free-running generations.
- Ran a bounded read-only source census on512 rows from each of8 predeclared
  permitted shards:00000,00929,01857,02786,03714,04643,05571,06499. It inspected
  4,096 documents /11,453,262 prefix characters, excluded72 dump-like documents,
  and used the existing server runtime at low CPU priority. No device work.
- Ran the actual F5 pure conversation and last-word parser definitions on
  that sample, isolated from trainer/model initialization. Additional source
  block counts use the official32,768-token tokenizer and1024-token limit.

[All22-task direct-answer diagnostics](answer-audit.json),
[short original-answer cases, evaluation only](answer-cases.json),
[source census and parser eligibility](source-supply-eligibility-04-response.json). The original full task map remains in [the earlier report](review.md#all22-tasks-and-the-ground-truth-forms-that-matter)
and [per-task results](tasks.csv).

## What the original answers reveal

### 1. The letter tasks have different failure mechanisms

| Task | Matches last selected demo answer | Match expected from independent marginals | Interpretation |
|---|---:|---:|---|
| Language identification |51.07%|24.97%|Strong association with the previous demonstration answer |
| CommonsenseQA |36.45%|28.91%|Some association, alongside a strong C preference |
| LSAT |30.00%|27.22%|Previous-answer copying does not explain its overwhelming D preference |

These are observational associations, not causal interventions. The comparison
with independent marginals accounts for different label frequencies; comparing
every task to25% alone would be misleading.

Language ID's current examples have median126 tokens. Only42/10,000 current
examples themselves exceed1024. Its near-chance26.1% raw accuracy and
previous-demo association do not justify treating small option-loss margins
as latent language knowledge. Broad multilingual answer knowledge is still
needed; do not build a language-specific lookup or fit label offsets.

LSAT's current examples have median215 tokens and **none** exceed1024. Thus
the current passage/question/options are not lost by left-cropping. It predicts
D197/230 times, with mean answer losses A1.746, B1.655, C1.405, D1.016. This is a different failure from language ID. Of161 non-D gold answers it gets
7 correct. The original cases include a C answer scored at1.306 versus the
incorrect D at1.165, and a B answer at1.638 versus D at0.862. More context
length or more arbitrary demonstrations is not an evidence-backed fix.

**Layout implication:** supervise the final native question's answer explicitly
after0–3 independently sampled native demonstrations, while preserving the
complete terminal question/options. Use both the original answer-text view
and the correctly mapped letter view. Pair the native correct answer with a
genuine original incorrect option/letter in the same context. Existing F5
already rotates options and has IID label sessions; these switches are not new
mechanisms. The new elements are explicit terminal-answer discrimination,
intact question evidence, and the dual view in the auxiliary objective.

### 2. CoQA is missing answer forms and intact contextual supervision

| CoQA ground-truth property | Correct / total | Exact accuracy |
|---|---:|---:|
| One word |1503 /3695|40.68%|
|2–5 words |731 /3531|20.70%|
|More than5 words |50 /757|6.61%|
|Starts with article |99 /881|11.24%|
|Starts with preposition |34 /346|9.83%|
|Starts with pronoun |36 /449|8.02%|
|Question at most25 characters |944 /3828|24.66%|
|Longer question |1340 /4155|32.25%|

The original golds include contextual noun phrases and connected spans,
not just bare entities or yes/no. For one question about an investment
connection, the gold is `telecommunications company OTE`; the teacher-forced
prediction is `yes\n OTE`. For another, the gold is `Romania and Serbia`,
while the prediction is `ia\n Serbia`. Later tokens see the true history,
so these malformed concatenations are evidence of token errors, not actual
free-running responses or proof of a particular reasoning process.

The model is32.0% accurate on first questions and27.62% with at least8 prior
turns. Only92/5,699 errors exactly repeat the immediately previous answer,
so simple last-answer copying is not the main CoQA explanation. A literal
gold substring appears in the story itself for5,741 examples; performance
on them is31.58%. It is21.01% on the2,242 without that substring. Unlike
the earlier broader context-string diagnostic, this excludes preceding QA
answers from the story search. Literal occurrence remains a string diagnostic,
not a semantic answerability label.

**Layout implication:** use original contiguous source blocks containing a
passage and2–3 real QA turns, preserving original responses and order. Allow
original longer responses and non-extractive answers when they are already
present in that source block. Do not require every answer to be a literal
substring of the passage, strip its article or reduce it to an entity name. Keep whole source blocks that fit1024 rather than synthesizing new questions
or attaching unrelated passages. Quality/association filtering is still needed;
the coarse block counts below do not prove semantic eligibility.

### 3. Simply enabling `convqa` is substantially weaker than first suggested

The bounded sample produced:

| Source measure | Count |
|---|---:|
|Original labeled QA pairs |3767|
|Those answers longer than5 words |2276|
|Documents with at least3 labeled QA pairs |524|
|Prefix plus first3 intact QA turns fits1024 tokens |519|
|Prefix plus first2 intact QA turns fits1024 tokens |990|
|Prefix plus first6 intact QA turns fits1024 tokens |3|
|Actual legacy conversation parser outputs, if enabled |12|
|Same parser with15-word answers,12-turn cap and no article mask |16|
|Actual existing last-word parser outputs, if enabled |1279|

The last parser gate—fewer than3 accepted turns or no extractive answer—rejects
489 documents under the legacy settings and485 under the expanded settings. The small12→16 improvement demonstrates that the five-word limit alone is
not the principal supply bottleneck. Enabling the old miner with a larger
maximum is not the proposed new layout. Intact original2–3-turn blocks bypass
the requirement to reconstruct3 filtered extractive answers. Conversely,
forcing6–12 turns is poorly supported by this sample's1024-token budget.

The source prefix/QA-block counts are pre-cleanup candidates, not a new
validated bank. No global size estimate follows from these ordered sample
rows. The original per-rank MC bank observation remains separate evidence;
the4 legacy MC regex matches here neither establish nor disprove155's required
global native-question supply.

### 4. Answer entry must include real content, not only whitespace

For SQuAD,3,336/4,154 errors first diverge at the first non-whitespace answer
token;347 first diverge before it, and471 later. For CoQA the corresponding
counts are4,939 /51 /709 out of5,699 errors. Reencoding all these gold answer
strings reproduces their recorded target-token counts.

The original tokenizer exposes an implementation trap: a numeric answer can
begin with a standalone space token. An auxiliary loss on only the first
target token could teach that space and miss the number. A proposed answer-entry
mask should cover the entry through its first content token, with correct
joint prompt/answer tokenization, while ordinary answer CE retains later
tokens and exact whitespace. It must not discard delimiter errors merely
because they look cosmetic: the trusted scorer counts them.

SQuAD gold `the Ouseburn valley` versus prediction `O Ouseburn valley`, and
gold `greater density of cold water` versus `because density of cold water`,
show why original answer boundaries matter. They do not prove that a single
onset objective will recover the entire phrase or that global article removal
is helpful. Preserve the original answer in the new native span/block lane.

Even an oracle repairing every recorded exact-match error made equivalent by
case, whitespace, edge punctuation or initial-article removal reaches only
**0.373980 CORE**. These diagnostic transforms are not inference changes;
formatting alone still falls short of0.385.

### 5. Add native prefix completion before inventing sparse symbolic lanes

LAMBADA's2,681 errors include2,656 at the first content token. Its target is
an actual final word, not an answer following `Question:`. The existing source
last-word parser yields1,279 candidates in the sample and is disabled in F5's
task kinds. It extracts a real source prefix and its real next word, often
with an earlier mention. This is a concrete, relatively abundant source-native
layout that complements QA and MC.

Use a bounded fraction of positive auxiliary rows for these original prefix/
suffix examples. The suffix remains verbatim source text; do not write a new
question or computed answer. Emphasize the suffix entry so the120-word context
does not dilute its gradient. These are proposals, not measured gains.

HellaSwag's official0-shot and10-shot evaluations use the same10,042 questions:
319 are correct only at0-shot,336 only at10-shot,5,702 at both. The net gain
from10 demonstrations is just17 examples. There is no evidence for making
longer demonstration sessions the main improvement mechanism.

Bracket validity remains57.1%, close to the56.8% always-Invalid baseline in
that subtask, while LCS is10.31%. All716 CS-algorithm errors first diverge at
the first content token. But the bounded source scan found **zero explicit
native validity input/output pairs** under the declared pattern and only1
labeled repeat QA pair. That is not a global absence claim; it is insufficient
support for spending the next probe on those new lanes. The new AWS permission
is for answer analysis, not for generating answers to symbolic exercises.

## Concrete combination and probe order

**First candidate: native terminal-answer discrimination.** Use the prepared155
full-model objective, extended to original answer text and mapped letters. Where source supply permits, add0–3 source-native demonstrations and retain
the whole final question/options. At peak, alternate ordinary LM updates with
`0.6 LM +0.2 correct-answer CE +0.2 R`, where
`R =0.5 mean(relu(0.10 + CEcorrect - CEwrong))`. Average peak coefficients
are80/10/10. No question gets more than the declared two target presentations;
demonstration exposure must also be logged and bounded. Native parity and
global unique-source supply are gates, not assumed passes.

**Second candidate, chosen after that result: discrimination plus native
answer-entry layouts.** On the same selected architecture/save recipe,
alternate ordinary LM with auxiliary work; split auxiliary work equally
between the MC objective above and `0.8 LM +0.2 positive-entry CE`. Split
positive-entry rows equally between intact native QA blocks and native
prefix-completion examples. Average peak coefficients are85% LM,5% positive
MC CE,5% ranking, and5% positive entry CE. QA and prefix completion each receive
half the positive-entry allocation. This is one explicit proposed combination,
not a fitted optimum. If the first candidate regresses broadly, the second
should test the positive-entry/layout change on the incumbent instead of
stacking the failed objective.

This revises the earlier QA-only onset proposal in three ways: preserve real
multiword answers, cover answer entry through the first content token, and
include original prefix completion rather than relying on the existing scarce
conversation extractor. Keep the LM anchor and inspect BPB; a CORE gain that
substantially worsens BPB may lose the combined ranking.

New masks, terminal demonstration packing and the new intact-block intake are
not implemented in155. Its current signed-gradient kernel has CPU/simulator
evidence, not native proof. If these gates cannot be met inside the available
window, use a simpler layout-only test rather than represent it as a validated
ranking experiment. Do not change inference or fixed numerical gates.

## What would reach the corrected target

The joint hypothesis does not require solving1,000-language ID or LSAT first. Holding those two and all other tasks unchanged:

| Conditional score change on F5 | Resulting CORE |
|---|---:|
|+2.5 raw points across the other11 choice/schema tasks; +5 points CoQA |0.385104|
|+3 raw points across those11; +5 points CoQA |0.389320|
|+3 raw points across those11; +6.5 points CoQA |0.390001|

These are counterfactual outcome budgets, not forecasts, training weights,
label-frequency targets or measured improvements. HellaSwag's two settings
are correlated. Requiring positive delta after removing the single largest
task contribution helps prevent a few small-task flips from deciding the run.

For1800s probes, compare exact source-matched budgets and complete per-task
scores; do not require the four-hour absolute0.385 target from a short run. Use actual coverage/loss/supply to decide each next probe. The previously
confirmed time withheld–time withheld local time window still supports two fully scored
probes conservatively. A third is conditional on actual runtimes and remaining
package-review time. The current job retains priority through both scorers.

## Reproduction, checks and limitations

```bash
.venv/bin/python autoresearch/runs/153-qapack-152/support/audit_core_answers_20261104.py
make lint check autoresearch-check
```

The source census script runs only in the existing server runtime against
permitted mounted shards. Its frozen source and all SSM responses are retained;
the first eligibility extraction failed on an omitted annotated constant,
then passed after including annotated assignments. Later bounded scans add
parser rejection counts and native block token-budget checks. The final
response completes in3.36s and preserves the same sampled-text hash as the
first scan. The Neuron import warning in stderr is retained; no device forward
or model construction was performed.

This is evaluation inspection and CPU feasibility analysis, not causal proof,
new training evidence or a validated global bank. No new checkpoint, scorer
pass, model source change, device launch, autonomous queue, four-hour order,
submission or push. [Verification](verification.md).
