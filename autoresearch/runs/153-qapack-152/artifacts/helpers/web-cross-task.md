# Cross-task CORE levers from pretraining-data layout (web + repo review, )

Helper for run 153. CPU and reading only: no device use, no training, no scoring. Scope: levers that come from how
permitted shard text is laid out (grouping, ordering, session construction, late-phase mix) and that act across tasks, not
task-specific formats. Target: +0.01 to +0.02 four-hour CORE from f2 (0.6959 / 0.3586) without losing held-out BPB.

## 0. What we already have or have tried (not proposed again)

| Lever | Our record | Outcome |
|---|---|---|
| Topical related-document packing (TF-IDF nearest-neighbour chain, 1,024-document buffer, whole run) | run 125 `relpack1024-01` | BPB +0.0045, CORE −0.020, 5.7% fewer updates. **Confounded** (see L1): it reordered from step 0, and its loss at update 300 was 3.314 against 3.187. That is the early-warmup bifurcation signature run 153 found in q1. |
| Intra-document mask; best-fit packing | runs 96 and 97 | BPB +0.004 and +0.0165 on our concatenated eval |
| Heuristic quality and edu cues (whole run, and as a late anneal) | runs 62, 63, 67, 73, 74, 114 | Official BPB and CORE both worse. 114's anneal from progress 0.75: CORE −0.0098, BPB +0.0025, and CSQA −0.114. |
| Lexical distinctness band (in-run) | run 126 | BPB +0.0036. CORE +0.009 is noise. |
| AutoData selection (external feature bank, disallowed) | run 119 | CORE +0.008 to +0.013 at probe for four recipes, but the consensus scored below the control |
| Flesch easy-first warmup | run 122 | NaN at update 644 |
| Higher LR floor 0.08 | run 121 | BPB −0.0006 at probe (insufficient alone) |
| BOS drop (27% of CORE prompts are left-truncated) | run 136 | Blind package only |
| QA, MC, yes/no and extractive sessions; i.i.d. letters and rotations; late-only replay | runs 119, 138, 153 | f2: +0.0127 CORE against r148 at four hours. More late dose did not help (q3a). |
| MeCo-style cluster tags | plan item B8 | Not run. Published gain is +0.2 at 600M. |

Two facts from our record shape everything below:
- **Format exposure looks saturated.** q3a, which raised the late QA cap from 4.35% to 6%, scored −0.011 against q2. The f2
  gain came from removing biases (yes prior, letter copying), not from more format tokens.
- **The val BPB stream is natural-order random documents.** Any layout that makes training contexts more predictable than
  eval contexts (topical neighbours) or shifts the document distribution (selection) costs BPB. That cost is the binding
  constraint, not the CORE upside.

## 1. Evidence by topic

### 1.1 Data distribution properties and in-context learning (ICL) circuits
- **Burstiness, rare classes and Zipf.** [Chan et al. 2022](https://arxiv.org/html/2205.05055), Omniglot transformers:
  - ICL emerges only with both burstiness and many classes (sweep from 100 to 1,600 classes, and 12,800 with rotations).
  - Standard training is P(bursty) = 0.9.
  - A bursty context holds 3 exemplars of the query class **and 3 of a second class "to prevent copying the most common
    label"**.
  - Zipf exponent 1 lets ICL and in-weights learning coexist.
  - More within-class variation gives more ICL.
  - *Mapping:* the design principle that defeats majority-label copying is a context in which **two labels are each
    repeated** and only content decides between them. Our i.i.d.-letter sessions give that only by chance.
- **Transience.** [Singh et al. 2023 (NeurIPS)](https://arxiv.org/abs/2311.08360): emergent ICL often fades with continued
  training as in-weights circuits win. L2 regularization makes ICL persistent.
  - *Mapping:* this matches our pattern of probe format gains vanishing at four hours (run 119: probe +0.011 CORE, four-hour
    −0.0005). It argues for keeping bursty sessions to the end (our late-only design).
  - It also argues **against lowering weight decay** for CORE reasons. The pending WD x0.75 idea (f4w, `sub-69569500`)
    should be read with this in mind. This is an inference; it was not measured on LMs.
- **Which heads do few-shot ICL.** [Yin & Steinhardt, ICML year withheld](https://proceedings.mlr.press/v267/yin25e.html), 12 LMs:
  - Few-shot ICL is carried mainly by function-vector (FV) heads. Ablating induction heads barely hurts few-shot accuracy.
  - Many FV heads start as induction heads during training.
  - *Mapping:* answer copying (CSQA letters, BoolQ's previous answer) is the induction/copy mechanism. Content-based
    answering needs the FV mechanism, which is trained by contexts holding many instances of one *task*, not by verbatim
    repeats.
- **Parallel structures.** [Chen et al. year withheld, "Parallel Structures in Pre-training Data Yield In-Context Learning"](https://arxiv.org/html/2402.12530):
  - Setting: GPT-2 117M–1.6B, continued pretraining on OpenWebText in 1,024-token windows.
  - Parallel structures are phrase pairs in one window that follow the same template. Ablating them cuts ICL accuracy by
    **51% relative** (38.7 → 24.0 average at XL), against 1.5% for random ablation. Excluding plain n-gram repeats still
    gives −37.9%.
  - Fine-tuning accuracy is unchanged, so this is specifically an ICL ability.
  - Pairs sit 343 tokens apart on average (median 292). They span formats, punctuation and line-break patterns,
    syntactic and knowledge pairs.
  - *Mapping:* repeated templates *within natural documents* (lists, Q/A blocks, tables, "Term: definition" lines) are the
    raw material of few-shot ability. This is a selection or upweighting target computed from the document's own text.
- **Supportive pretraining data.** [Han et al. 2023](https://arxiv.org/abs/2306.15091):
  - Data that supports ICL is *not* more domain-relevant to the tasks.
  - It has more long-tail tokens and lower-than-average information gain from long-range context, i.e. hard examples.
  - Continued pretraining on a small supportive subset raises ICL by up to 18%.
  - *Mapping:* it is a warning against "easy" related-neighbour contexts, which is consistent with run 125's easier stream
    that did not transfer.
- **Task diversity.** [Raventós et al. 2023](https://arxiv.org/abs/2306.15063): ICL that generalises beyond memorised tasks
  needs pretraining task diversity above a threshold.
  - *Mapping:* many distinct item sources per session beat replaying one bank. Keep the replay share bounded.

### 1.2 Grouping and packing
- **Topical grouping.** [ICLM](https://arxiv.org/abs/2310.10638) (dense retriever: disallowed as published) and
  [BM25Chunk](https://arxiv.org/html/2402.13991) (1.3B, 150B tokens, ICL 63.5 → 70.9 at 2K) are in our notes. Our
  in-run version failed (run 125, confounded).
- **Grouping by task beats grouping by topic.** [PICL, Gu et al. 2023](https://arxiv.org/html/2305.09137): GPT2-Large
  770M, continued pretraining for 100K steps on OpenWebText, Wiki and Books. Paragraphs are concatenated to 1,024 tokens
  (11.7 per window) by a retriever. 4-shot classification average:
  - vanilla 55.2;
  - random paragraphs 56.7;
  - **BM25 59.2**;
  - RoBERTa 58.7;
  - **task-semantic retriever 64.4** (it beats a vanilla 2.7B at 59.9).
  - Super-NaturalInstructions: random grouping 29.3 vs vanilla 34.3 (worse), BM25 34.5, PICL 37.6.

  The PICL retriever is trained on labelled downstream tasks, so it is **disallowed**. The lesson is still usable:
  what helps few-shot is windows of paragraphs sharing a **task/format**, not a topic, and random grouping can hurt.
- **SPLiCe.** [Staniszewski et al.](https://arxiv.org/abs/2312.17296) (3B–13B, BM25/repository structure) helps long-context
  tasks. It gives no short-context few-shot evidence at our scale.

### 1.3 "Training on the test task"
- [Dominguez-Olmedo et al. year withheld](https://arxiv.org/html/2407.07890v3) (in our notes): format and task exposure is a head
  start. About 30M tokens of task data equalise models.
- *Mapping:* our late lanes already deliver ~1.2% of all tokens (~200M) in QA/MC/yes-no format, so format familiarity
  should be saturated. q3a confirms this. Further CORE must come from (a) removing answer biases, (b) the content/ICL
  mechanism (FV heads), or (c) BPB.

### 1.4 Late phase: mid-training and annealing
- **Domain upsampling.** [Blakeney et al. year withheld](https://arxiv.org/abs/2406.03476) (7B, 1T tokens): upsampling small
  high-value domains at the end gives MMLU +6.9, GSM8K +8.3, HumanEval +6.2. The best window is **the last 10–20%**;
  5–30% was tested, with a stated cost to general LM.
  - *Mapping:* our late window is 0.75–0.98 (23%), at the upper edge of that range.
- **The LR decay "wastes" late high-quality data.** [Luo et al., ICLR year withheld](https://arxiv.org/html/2511.18903v1) (1.5B,
  30B DCLM tokens, ordering by DCLM fastText score):
  - Under constant LR, ascending-quality order clearly beats shuffling. Under WSD/cosine decay the advantage mostly
    disappears (Ascend+WSD −0.22 average against WSD+Uniform).
  - Fixes are a moderate decay (final LR ~1/3 of peak) or replacing decay with EMA (α = 0.2 over the last 6 checkpoints):
    Ascend+EMA +0.39 average (**DCLM-Core +0.74**). In the two-phase mid-training setting: +1.20 average,
    **Core +2.21**.
  - Mechanism: LR acts as a per-sample importance weight, so data seen at the lowest LR barely moves the weights.
  - *Mapping:* our QA/MC lanes and replays sit at progress 0.75–0.98, which is exactly the low-LR tail (floor 0.02). Run
    121's floor 0.08 already bought −0.0006 BPB at probe.
- **Dolmino, Llama 3 and MiniCPM** (in our notes) mostly use external or synthetic data; only the timing lesson transfers.

### 1.5 In-run self-scored selection
- **Perplexity pruning.** [Ankner et al. year withheld "Perplexed by Perplexity"](https://arxiv.org/abs/2405.20541): a 125M
  reference trained on the same pool prunes data for a 3B model, +2.04 average downstream.
  - *Our evidence:* ClimbMix is already classifier-curated and cluster-mixed (run 119: shards statistically identical,
    1.67% near-dup). Every selection we tried cost BPB against a val drawn from the unselected pool.
  - A proxy model inside the run costs device time we do not have, and an n-gram proxy is a weaker signal than the 125M
    LM of the paper.
- **[RHO-1](https://arxiv.org/abs/2404.07965) token dropping** removes loss on tokens the BPB eval still scores.
- **Verdict:** low expected value. The one variant worth keeping is a *format* classifier used for late upweighting (L3),
  not a quality or perplexity cut.

### 1.6 Answer copying and label bias
- **Format matters more than mapping.** [Min et al. 2022](https://arxiv.org/abs/2202.12837): random labels in the
  demonstrations cost only 0–5 points. Format, label space and input distribution matter most. [Wei et al. 2023](https://arxiv.org/abs/2303.03846): small models follow semantic priors and largely ignore flipped
  labels.
- **Inference-time fixes are not ours to use.** [Zhao et al. 2021](https://arxiv.org/abs/2102.09690) names majority-label
  and recency bias, removable at inference by calibration (up to +30 absolute). We cannot change the pinned scorer. [Ali et al. year withheld](https://arxiv.org/html/2410.01288v2) find a small set of "copy" neurons whose pruning reduces copying
  of demonstration answers (also inference-side).
- **Implication for pretraining:** the copy prior is the model's generic induction tendency. Data counters it only when
  copying is *unrewarded and content is rewarded in the same context* (Chan's two-repeated-labels design). Copying
  should be neutral, not punished: q2's 10x late i.i.d. dose turned CSQA copying into anti-copying at probe
  (P(pred = majority) 0.29 → 0.15 against gold 0.33).

### 1.7 Recent small-model recipes (–)
SmolLM2/3, OLMo 2 Dolmino, Marin and nanochat get their layout-attributable gains from (i) late upsampling of
instruction/QA/math data (mostly external or synthetic: not usable) and (ii) quality-classifier selection (external:
not usable). DCLM's strongest positive class was instruction-format text (OH-2.5 + ELI5): +2.7 CORE at 1B-1x against the
RefinedWeb reproduction, and +5 against Wikipedia positives at 7B. The part we can reproduce is "QA-shaped web documents,
identified by rules or a classifier fitted inside the run". No public result shows +0.02 CORE at ≤1B from layout of a
fixed curated pool alone. The board's +0.02 to +0.06 single-step jumps most likely combine format work like ours with
model changes; see the top-three analysis.

## 2. Levers: mapping and compliant implementation

Effect sizes are four-hour estimates against f2 under the same seed. Four-hour single-run noise is ±0.004 CORE. Late-phase
probe noise is ±0.01 CORE (q2 vs q3a), so only BPB and trace mechanisms are readable from a 1,800 s probe.

### L1. Format-grouped packing of natural documents, late only (new)
- **Evidence.**
  - PICL: task/format grouping gives +9.2 points, BM25 +4.0, random +1.5 (and −5 on generation tasks).
  - Chen year withheld: within-window template repetition drives ICL.
  - Han 2023: topical relevance is *not* what supports ICL.
  - Run 125 tested *topical* grouping from step 0 (bifurcation-confounded, 5.7% slower loader).
- **Change.** From R151_LATE_FROM (0.75; same `R153_LATE_ONLY` gate, so the stream before it is f2's bit for bit), each
  rank holds a buffer of B = 4,096 natural documents in the loader thread. A fraction f of the released rows is filled by
  a greedy nearest-neighbour chain over a **format signature**, not word content:
  - hashed features of line-start shapes (digit, bullet, `Q:`/`A:`, `Question`, `Step`, capitalised word, `Name:` key);
  - the punctuation skeleton of lines;
  - fraction of lines ending in `?`, `:` or `.`;
  - line-length and paragraph-count buckets;
  - function-word trigrams (stylometry);
  - no content words, so neighbours share structure but not topic. That limits run 125's "easier stream" BPB effect.

  The remaining rows stay natural order. Documents stay whole and BOS-separated. The cosine > 0.9 near-duplicate guard
  stays as in run 125.
- **Dose.** f = 0.5 of late rows; no tokens added.
- **Expected effect.** CORE +0.003 to +0.010 (BoolQ, CSQA, ARC, OBQA, COPA via the FV mechanism); BPB +0.000 to +0.002. Evidence: moderate in principle (two papers), weak for our scale and pool.
- **Risks.**
  - The BPB mismatch run 125 saw (+0.0045, whole-run) at the half-dose, late-only scale.
  - Loader cost: run 125's 0.61 ms per document is fine in the loader thread, but the buffer fill must not stall the late
    start. Pre-fill before 0.75.
- **Compliance.** ALLOWED: reordering of whole permitted documents, computed in the run. It is not text recombination,
  because packing already places documents side by side.

### L2. Parallel-structure upweighting, late only (new)
- **Evidence.** Chen year withheld (−51% ICL when parallel structures are removed: necessity, not yet shown sufficient); DCLM's
  instruction-format positives; Blakeney's late-window timing.
- **Change.** A template-repetition score per natural document, computed in the loader:
  - share of lines whose shape key (first-2-token class plus punctuation skeleton) repeats ≥ 3 times in the document;
  - plus `key: value` and `Q/A` line pairs;
  - with the gaps between repeats counted, and a cap on verbatim-identical lines (verbatim repeats train copying, not
    templates).

  From 0.75, documents in the top 10% of a per-rank reservoir quantile get one extra copy (natural text repeated), placed
  at least 8 reader batches later, like run 153's replay.
- **Dose.** About +1.5–2% of late tokens (+0.4% of all tokens).
- **Expected effect.** CORE +0.002 to +0.006; BPB +0.0003 to +0.001 (lane arithmetic ~0.0004 per 1% share). Evidence:
  moderate for mechanism, weak for size.
- **Risks.** Table and list spam (the junk gate from run 63 must apply); overlap with the QA-format repeat lane, so
  deduplicate against it.
- **Compliance.** ALLOWED (selection plus repetition of whole documents).

### L3. In-run self-bootstrapped "QA-shaped document" classifier for the late window (DCLM recipe with our own positives)
- **Evidence.** DCLM (instruction-format positives: +2.7 CORE at 1B over heuristics; the positive set dominates);
  Blakeney (late 10–20%). Against it: run 114's cue anneal lost CORE −0.0098. It selected "explanatory" prose and narrowed
  the stream, *replacing* natural text rather than adding to it.
- **Change.**
  - Before progress 0.5, fit a hashed unigram+bigram logistic regression (2^18 buckets, CPU, a few seconds of fitting
    per rank on reservoir samples). Positives are documents in which any of our miners fired (qa2short/longx, mc, yes/no,
    extqa). Negatives are random documents where none fired.
  - Score documents from 0.75 and give the top 5% one extra copy. Whole natural documents only; this **adds** to the
    stream rather than filtering it, which avoids 114's narrowing.
  - The classifier finds Q&A forum, FAQ and explanation documents the regex miners miss.
- **Dose.** About +2–3% of late tokens.
- **Expected effect.** CORE +0.002 to +0.008; BPB +0.0005 to +0.0015. Evidence: moderate (DCLM) but discounted for our
  already curated pool.
- **Risks.** It overlaps the existing QA/MC lanes (saturation); a CSQA/commonsense loss like 114's if the selected
  documents skew to one style.
- **Compliance.** ALLOWED: in-run fitted on permitted data with rule-derived labels, no external model. Add a 13-gram
  CORE audit of the selected documents, as for the lanes.

### L4. Eval-shaped long sessions (dose-neutral re-layout of existing items)
- **Evidence.**
  - Run 136: about 27% of CORE prompts are left-truncated at the context length (SQuAD, BoolQ, language ID), so the
    scored answer sits after ~1,000 tokens of same-format shots, often with no BOS and a cut first shot.
  - Our sessions are 4–10 items (`MCL_MIN/MAX` 4/10, `YESNO_SESS` 6/10, mixed 4..`TASKMIX_PER_DOC`), placed anywhere in
    the contiguous stream.
  - Chan (bursty contexts with ≥ 6 relevant exemplars); PICL (windows of 11.7 same-task paragraphs).
- **Change.** In the late phase only, about half of the yes/no, MC-letter and extqa sessions become **long sessions**:
  - items are added until the session reaches 85–100% of a row;
  - the packer starts the session at a row boundary so the last item ends within the final ~100 tokens of the row;
  - in half of them the first item is cut at a random token with no BOS, as truncated CORE prompts are.

  The same items are delivered, only fewer and longer sessions.
- **Dose.** No added tokens; a small padding/fill loss at row edges, filled with natural text.
- **Expected effect.** CORE +0.002 to +0.006 (BoolQ/SQuAD/CoQA long-prompt subsets; MC at 10 shots); BPB ±0.000. Evidence: weak to moderate. It is an eval/train position match, not a published effect.
- **Risks.** Longer i.i.d.-letter runs strengthen the anti-copy shift seen at the 10x dose; pair it with L5's balance
  rule.
- **Compliance.** ALLOWED (truncation, ordering, fixed separators; the items are the shards' own).

### L5. Chan-style copy-neutral session statistics (refines existing lanes)
- **Evidence.**
  - Chan 2022: two repeated classes per context.
  - Our traces at four hours: CSQA accuracy 0.741 when gold is the shots' majority letter, 0.288 otherwise. BoolQ 0.769
    when gold equals the previous answer, 0.579 otherwise.
  - q2 probe: anti-copying at 10x dose.
  - The source's balanced shuffled yes/no runs (yes and no differ by ≤ 1) build *negative* serial correlation into the
    earlier answers.
- **Change.**
  - In each late MC-letter session, choose the letter plan so that copying is exactly neutral. The query's gold equals
    the shot majority with the probability an i.i.d. draw gives, and **at least two letters each appear ≥ 2 times** among
    the shots, so that "copy the majority" and "copy the last" are both uninformative.
  - In yes/no sessions, replace balanced earlier runs with i.i.d. draws at the supply's yes rate for every position (the
    rate `R153_YN_NATP` uses). P(aᵢ = aᵢ₋₁) then equals p² + (1−p)², with no anti-recency pattern.
  - Log the delivered serial statistics as a mechanism check.
- **Dose.** Unchanged (letter and answer assignment only).
- **Expected effect.** CORE +0.001 to +0.005 (CSQA and BoolQ; it lowers the risk of the probe-scale anti-copy overshoot). BPB 0. Evidence: moderate mechanism, small size.
- **Compliance.** ALLOWED: keys stay the documents' own; rotations relabel with the key following its option; no
  CORE-derived constant (the rate is the supply's).

### L6. Move high-value late data off the LR floor (timing; Luo et al. ICLR )
- **Evidence.** Luo year withheld (late high-quality data at LR → 0 is under-weighted; EMA or moderate decay recovers +0.7 to
  +2.2 DCLM-Core at 1.5B); Blakeney (10–20% window); run 121 (floor 0.08: −0.0006 BPB alone).
- **Change.** Either:
  - (a) keep the total late lane dose but spread it from 0.65 instead of 0.75, front-loaded (share descending to ~0 by
    0.97); or
  - (b) keep 0.75 and raise the cooldown floor to 0.08 during the lane window.

  (a) stays late-only for the warmup guard, since 0.65 is far past warmup. An EMA over the full tail (Luo's α = 0.2 over 6
  checkpoints) was already tried on matrices (run 121): no gain, so do not repeat it.
- **Dose.** Same tokens.
- **Expected effect.** CORE +0.000 to +0.005; BPB −0.0006 to +0.0005. Evidence: moderate (one strong 2025/26 paper),
  direction-only for us.
- **Compliance.** ALLOWED (ordering and schedule).

### L7. Knowledge-dense repetition (content failures are BPB-bound)
- **Evidence.**
  - Our traces: Jeopardy, LAMBADA, CoQA, wikidata and SQuAD fail mostly at the first content token; f2's lanes displaced
    wikidata (−0.014/−0.022) and Jeopardy (−0.009/−0.011).
  - [Allen-Zhu & Li, Physics of LMs 3.1/3.3](https://arxiv.org/abs/2404.05405): facts need many exposures, junk dilutes
    knowledge capacity.
  - [Muennighoff et al. 2023](https://arxiv.org/abs/2305.16264): repetition up to ~4 epochs is nearly free.
- **Change.** From 0.75, give one extra copy to the top ~3% of natural documents by an in-run entity/fact-density rule:
  - share of capitalised multi-word names, numbers and dates per 100 words;
  - "is a / was a / born / located" patterns;
  - junk gate applied.
- **Dose.** About +3% of late tokens.
- **Expected effect.** CORE +0.001 to +0.004 (Jeopardy, wikidata, ARC); BPB +0.0005 to +0.001. Evidence: weak (synthetic
  setting), but it is the only layout lever aimed at the content failures.
- **Compliance.** ALLOWED (repetition).

### Not recommended now
- **Topical BM25/TF-IDF grouping again.** Only as a late-only retest if L1 is positive; run 125 stands as negative.
- **Perplexity-band or RHO-1 selection with an in-run proxy.** Device cost; BPB mismatch; curated pool; our record.
- **MeCo cluster tags (plan B8).** +0.2 at 600M; borderline under the fixed-label rule.
- **More late QA/MC format dose.** Saturated (q3a).
- **Recombining spans of different documents into synthetic "related" contexts.** BORDERLINE (recombination); not
  needed for any lever above.

## 3. Ranked top five

| Rank | Lever | Effort | Four-hour CORE / BPB (est.) | Evidence | Can a 1,800 s probe decide it? |
|---|---|---|---|---|---|
| 1 | **L1 format-grouped packing, late only, f = 0.5** | Medium: port run 125's loader buffer and chain; new format features; `R153_LATE_ONLY` gate; CPU stream-identity check to 0.75 | +0.003..0.010 / +0.000..0.002 | Moderate (PICL task > BM25 > random; parallel structures) | **Partly.** A paired late-only probe vs c0 detects the BPB cost and gross CORE harm, and traces can read BoolQ/CSQA soft p_gold. The CORE gain needs four hours. |
| 2 | **L5 copy-neutral session statistics** (two repeated letters; i.i.d. yes/no at the supply rate) | Low: letter-plan and yes/no assignment code | +0.001..0.005 / 0 | Moderate mechanism (Chan; our traces) | **Mechanism yes:** the paired traces' P(pred = majority/last) against base rates are readable at probe scale. Four hours for CORE. |
| 3 | **L4 eval-shaped long, row-aligned, partly left-truncated sessions** | Low to medium: session builder plus a packer row-alignment hook | +0.002..0.006 / ~0 | Weak to moderate | **Mechanism only** (traces on the truncated-prompt subset). Four hours for CORE. |
| 4 | **L2 parallel-structure late repeat** (top 10% template-repetition, +1 copy) | Low: loader score plus the existing replay bank | +0.002..0.006 / +0.0003..0.001 | Moderate mechanism, weak size | **No**, except for BPB. Four hours only. |
| 5 | **L3 in-run QA-shape classifier, late +1 copy of the top 5%** | Medium: in-run hashed logistic regression; 13-gram audit | +0.002..0.008 / +0.0005..0.0015 | Moderate (DCLM), discounted for the curated pool | **No.** Four hours only (114-style probe/four-hour sign flips). |

Also cheap and orthogonal: **L6 timing** (spread the late lanes from 0.65 descending, or floor 0.08 in the lane window). It is an environment-level change that only a four-hour run can decide. **L7** is the only lever aimed at the content
failures.

**Combination.** L1 + L2 + L5 share the late gate and the loader thread and add ≤ 0.5% of tokens. Together they plausibly
give +0.005 to +0.015 CORE at ≤ +0.002 BPB. That is not enough alone for 0.381 from 0.3586; the rest needs about
−0.01 BPB (core-gap analysis).

**Order.** Build L5 and L4 first: low effort, and the probe mechanism is readable. Then run L1 as one paired late-only
probe against c0, gated on BPB ≤ c0 + 0.0015, with traces. Put L1 + L2 + L5 in a single four-hour run on f2's stream and
read the per-task changes against f2. One four-hour sample is ±0.004 CORE, so treat any result below +0.008 as
unconfirmed.

## 4. Gaps
- PICL, parallel-structure and Luo results are continued-pretraining or 1.5B/30B-token settings. None tests a 0.9B
  from-scratch, fixed four-hour run on a curated pool.
- Not verified from full text: Chen et al. 2022 (self-supervised few-shot meta-training from raw text) numbers;
  WebOrganizer format-mix numbers; SPLiCe short-context results. The abstracts give no numbers.
- The format-signature features (L1) and the template score (L2) are untested on our shards. A CPU audit of neighbour
  quality and selected-document samples should precede any device run.
