# Layouts for the multiple-choice / commonsense CORE tasks (web + repo review, , CPU only)

Scope: commonsense_qa, arc_easy, arc_challenge, openbook_qa, piqa, copa, winograd, winogrande, hellaswag (10-shot and
zero-shot), agi_eval_lsat_ar. Question: which re-layouts of our own shard text could raise them for the ~0.9B backbone
in a four-hour (~18B-token) run. No device use, training or scoring. The eval files were read for format analysis only
(counts and shapes below), and nothing from them is proposed as training text.

Already covered elsewhere and not repeated here: DCLM / FineWeb-Edu / OLMES / "Training on the test task" /
Signal-and-Noise basics (`research_notes/*/core_*.md`, `data_techniques.md` Q6), the lane history (runs 103, 114, 119,
138, 146, 148, 153), and the f2b trace findings (`core-traces-r148-4h.md`, `core-gap-analysis.md`).

## 0. Bottom line

- **Letter-scored vs content-scored.** Only CommonsenseQA (and LSAT-AR) are scored on a letter. The other nine are
  content-scored: per-token mean loss of the option text (PIQA, ARC, OBQA, HellaSwag ×2, COPA), or of a shared suffix
  after a substituted entity (Winograd, Winogrande).
  - For content-scored tasks the literature and our own record agree that format exposure moves little. OLMES puts cloze
    prompt variation under about 1-2 points at 1B. Our "knowledge-10" mean has stayed at 0.378-0.392 across every
    four-hour run, lanes or not.
  - What does move them is *what the model knows*: the topic and register of the tokens, i.e. BPB on the right kind of
    text.
- **Narrowing the stream hurts.** Our own evidence is negative here. Selection by explanatory cues lost CORE both over
  the whole run (run 63, −0.014 official) and as a late anneal (run 114: CSQA −0.114, Winograd −0.059, COPA −0.020,
  PIQA −0.013, ARC-C −0.016). Any content lever must *add repeats* and never narrow the stream.
- **Where the gains are.** The largest layout-addressable item in this family is still CSQA letter copying (trace upper
  bound about +0.011-0.014 CORE). After that come small, low-evidence domain repeats for HellaSwag and PIQA.
  - Realistic total for this family: **+0.002 to +0.008 CORE**. That is not enough alone to reach 0.381.
  - Every CORE delta below is a guess with that ceiling in mind.
- **Measurement limits.** Single four-hour runs cannot resolve +0.002 CORE (CSQA alone swings ±0.07 between runs;
  Winograd sd 0.055, COPA sd 0.094 centered). Decisions should read paired soft p_gold on the large tasks
  (HellaSwag 10,042 items, ARC-E 2,376, PIQA 1,838, Winogrande 1,267, CSQA 1,221), not accuracy on Winograd or COPA.

## 1. Per-task format, drivers and data effects

Formats are from `core_eval/evaluator.py` and `core.yaml`: shots are `Random(1234+idx)` draws from the same file, each
shot is followed by its gold continuation, and the prediction is the argmin of mean per-token loss over the continuation
tokens. Centered = (acc − base) / (1 − base). Our f2 four-hour scores are centered.

| Task (items, shots) | Scoring / format (analysis only) | f2 | What drives small-model scores | Pretraining-data effects (evidence) |
|---|---|---|---|---|
| commonsense_qa (1,221, 10-shot, base 20) | **letter MC**: `Question: … / Choices: / A. … D. / Answer:` + `" A"`…`" D"`; options are 1-2 words (mean 1.5); gold letter distribution A 239, B 255, **C 492**, D 235 | 0.342 (acc ~0.47) | Symbol binding (option text to letter) plus ConceptNet-type relational knowledge (UsedFor, AtLocation, Causes); recency and majority label bias from the shots | MC-format exposure is what raised it for us: lanes +0.098 (run 119), late QA/MC +0.08 (f2 vs 148). The probe at 10x dose turned copying into anti-copying (q2). DCLM's QA-like positives raise MC tasks. The MC format emerges late or with format data (below). |
| agi_eval_lsat_ar (230, 3-shot, base 20) | letter MC `Passage: … Q: … Choices: A.) … Answer:`; passages ~885 characters, so 3 shots + query is close to the 1,024-token window; gold A 52, B 52, C 57, **D 69** | 0.141 | Analytical reasoning beyond 1B scale; the score is set by which letter the model prefers (picks one option 80%) | No credible data lever at this scale. **Coupling risk:** every change to the letter prior moves LSAT by up to ±0.08 centered (±0.004 CORE) by luck. |
| arc_easy / arc_challenge (2,376 / 1,172, 10-shot, base 25) | content MC: `Question: q` + `\nAnswer: ` + option text (mean 3.7 words) | 0.599 / 0.204 | Grade-school science knowledge; a lexical-overlap bias (our traces: the option sharing most question words is picked 0.37 vs gold 0.107) | Topic reweighting toward Science & Technology: ARC-E 62.2→70.3, ARC-C 34.0→40.6 at 1B/29B (WebOrganizer, classifier-based). FineWeb-Edu 71.9 / 42.3. Our rule-based explanatory cues were negative (runs 63, 114). Late QA formats +0.012 / +0.001 at probe (q2). |
| openbook_qa (500, 0-shot, base 25) | content MC; raw stem completion (no labels), options ~3 words | 0.221 | Science fact plus commonsense composition | Topic +5.0 points (WebOrganizer); run 114 anneal +0.013; q2 +0.013 / q3a +0.016 (late QA). |
| piqa (1,838, 10-shot, base 50) | content MC: `Question: <goal>\n` + `\nAnswer: ` + solution (two near-identical procedures); goals mostly "How to / how do I…" (instructables.com origin) | 0.510 | Physical procedure knowledge; the minimal-pair options make it a loss comparison on one or two words | WebOrganizer **Format** reweighting (Tutorial strongly upweighted) 71.3→74.1; Topic×Format 73.4; FineWeb-Edu *lower* (69.9). In our runs 19-layer > 22-layer (architecture). |
| hellaswag / zero-shot (10,042 each, 10 / 0-shot, base 25) | content MC: `<activity label>: <context>` + `" "` + ending (~135 characters); the most common labels are WikiHow categories (Personal Care and Style 2,627, Family Life 980, Food and Entertaining 500, …) plus ActivityNet caption scenes | 0.473 / 0.471 | Fluency and plausibility of everyday procedures and scenes; tracks LM loss closely | WebOrganizer Format (Tutorial, Home & Hobbies, Fashion & Beauty) 57.5→60.9. Topic-only *drops* it (56.2) and FineWeb-Edu drops it (56.0). RegMix: web text correlates with HellaSwag more than curated sources. |
| copa (100, 0-shot, base 50) | content MC: `<premise>, therefore` / `<premise> because` (48 / 52) + lower-case alternative | 0.340 | Causal commonsense; sd 0.094 centered at our level (pure noise for decisions) | PMI on a corpus of **personal blog stories** gave 65.4% (Gordon, Bejan, Sagae 2011) and beat Gutenberg. Run 114 −0.020. R119_CAUSAL (standalone because/so sentences) was among d22x's loss switches. |
| winograd (273, 0-shot, base 50) | **schema partial scoring**: two contexts that differ in the entity before the shared continuation; the score is the loss of the continuation | 0.319 | LM continuation after a named entity; sd 0.055 | Trinh & Le 2018: LM scoring reached 63.7% WSC with a STORIES corpus selected to resemble the questions (selection by test similarity, not allowed for us). Masked-name data (MaskedWiki / WikiCREM) helps *fine-tuned MC* models (71.8% WSC), not partial LM scoring. Our run-119 two-name cloze lane (Option 1/2 format) was part of a negative taskmix. |
| winogrande (1,267, 0-shot, base 50) | schema partial scoring (as Winograd); ~10% near-ties in our traces | 0.146 (acc ~0.57) | As Winograd; 1B / 29B models sit at 55-59% (WebOrganizer table), so we are at par | No data intervention in the WebOrganizer table moves it beyond ±2 points (54.8-58.8). |

### 1a. MC-format (letter) emergence and copying

- **The MC letter format is a late or data-dependent skill.**
  - OLMES: OLMo-7B shows non-random MMLU MCF only after ~400B tokens; cloze gives the earlier signal.
  - "Answer, Assemble, Ace" (Wiegreffe et al.): OLMo-0724-7B learns formatted MCQA between 80k and 100k steps, abruptly,
    from near-random to near-100% on a synthetic task. Failing models "cannot separate answer choice symbols in
    vocabulary space". The binding sits in a few middle-layer attention heads. Few-shot examples make the predicted
    symbol take almost all the mass.
  - Du et al. year withheld (cited by the MAI-Thinking-1 report): MCF ability appears below a pretraining-loss threshold,
    independent of size.
  - Dominguez-Olmedo et al.: training on the task moves MMLU emergence from ~1e22 to ~6e20 FLOPs (64k examples).
  - Reading for us: our CSQA (~0.47 accuracy) shows the format is acquired, but only partly. When the content signal is
    weak the model falls back on the letters in context.
- **Copying is a known few-shot bias, larger in small and base models.**
  - Zhao et al. 2021 ("Calibrate Before Use") name majority-label and recency bias. A "P P N" prompt gives ~90% N; a
    one-shot drop came from repeating the single example's class.
  - The Salamandra report finds recency bias on ARC strongest in smaller and base models.
  - "ABCD: All Biases Come Disguised" (year withheld) shows models copying the few-shot answer distribution and proposes uniform
    relabelling.
  - Min et al. 2022: demonstrations act mainly through label space and format, not label correctness.
  - Chan et al. 2022 and Singh et al. 2023: whether the model uses context or weights depends on the data's burstiness,
    and ICL can be transient. Label copying is an induction-style ICL strategy that natural text keeps rewarding.
- **CSQA specifics (eval-side analysis, not a training input).**
  - Gold C is 40% of items, and the shots are drawn from the same file, so the shots' majority letter is *weakly
    informative* in this eval. Recency (the last shot's letter: P(gold) 0.276, about uniform) is not.
  - A model that drops all reliance on the shots loses the majority part. That is consistent with q2's probe CSQA drop
    under anti-copying (P(pred = majority) 0.148 vs gold 0.332).
  - Lesson: the cure is a stronger *content-to-symbol* signal, not more letter-statistics engineering. Training sessions
    must stay i.i.d. uniform (already the case: `R119_MC_LETTER_IID`), never anti-correlated and never skewed toward
    any letter. Mirroring the C skew would be CORE-derived and is forbidden.
- **Knowledge extraction needs QA-shaped exposure to the same facts.** Allen-Zhu & Li (Physics of LMs 3.1):
  "mixed training" with QA pairs for part of the entities lets the model extract the knowledge of the rest. Jiang et al.
  year withheld (PIT): QA exposure before documents gives +17.8 points of knowledge QA. This supports keeping natural Q&A *next
  to* the documents that hold the facts (ARC, OBQA, CSQA relations). It is controlled-data evidence, not a benchmark
  result.

## 2. Designs (all on shard text; fixed labels only; late-only by default)

Shared implementation conventions (from run 153):
- `R153_LATE_ONLY` semantics: the early stream stays bit for bit the parent's, which avoids the q1 warmup bifurcation.
- A new lane gets a required cap (`R151_LANE_CAPS_LATE`) and goes through `_lane_ok` / the 13-gram audit.
- Letter items go through `_mcl_bundle` → per-letter pools → `_mc_letter_sessions` (i.i.d. letters, all rotations,
  letter or option-text form).
- Dose is quoted as a share of *late kept text*. Our lane arithmetic is about +0.0004 BPB per +1% of late kept text
  reformatted (q2/q3a/f5 expectations).

### D1. Glossary / definition MC (CSQA-shaped content→concept items with same-document distractors)

- **Why.** CSQA asks a descriptive clause → short concept (1-2 words). Natural keyed MC supply is the binding
  constraint: 374 keyed questions per rank per probe, 0.15-0.4% of late text.
  - QAMC (f5, in flight) scales supply with **cross-document** distractors (borderline).
  - Glossaries, vocabulary lists, "term – definition" lists, key-terms boxes and crossword-clue pages give
    definition→term pairs whose distractors are **other terms of the same list in the same document**.
  - This is a compliant (masking + reordering) source of the exact relation CSQA scores, and a substitute for QAMC if
    the organizers reject cross-document recombination.
- **Detection (raw text, CPU).** A document qualifies with ≥ 5 consecutive lines matching
  `^\s*(?:[-*•]|\d{1,3}[.)])?\s*(?P<term>[A-Za-z][\w'’ -]{1,38}?)\s*(?::|\s[-–—]\s|\s=\s)\s*(?P<def>[A-Z][^\n]{25,240})$`. Then filter:
  - terms of 1-4 words, distinct (case-folded), not stopword or numeric;
  - definitions not containing the term or its stem (≥ 5 characters), so lexical overlap gives no cue (see the ARC
    overlap bias);
  - no line referring to other entries ("see above", "both", "all of the");
  - drop the document if its terms have > 2 distinct shapes (mixed lists);
  - crossword-clue pages (`(?i)crossword|clue`) as a second pattern: `Clue: … Answer: …` lines, or the
    `<clue> (\d+ letters)` style (keep the clue, drop the letter count).

  Expected yield is unknown. Run `mc_ext.py`-style counting on shards 00000-00019 first (CPU, about 15 min). Precision
  is judged by hand on 200 samples (target ≥ 90%, as in the MC extraction study).
- **Layout** (fixed labels, existing session code): `Question: <definition>\nA. <term>\nB. <term>\nC. <term>\nD. <term>`
  then `\nAnswer: <letter>` or `\nAnswer: <term>`.
  - Gold = the defined term. The 3 distractors are hash-chosen from the same list, same shape (word count ±1,
    capitalisation).
  - All four rotations. Sessions of 4-10 items with i.i.d. uniform gold letters (the existing `_mcl_plan`).
  - At most 3 questions per document, so one glossary cannot dominate.
  - Do **not** add a "Choices:" line. It is the CORE prompt's label, and the rules treat CORE prompts and their
    derivatives as forbidden. If any options header is wanted, take the most frequent header found in the shards'
    own keyed MC pages (count it with the extractor) and record that provenance.
- **Dose / timing.** Late only, lane `gloss` capped at 1.0% of late kept text, sharing the letter-session pools with
  `mc`.
- **Expected effect.**
  - CSQA +0.02 to +0.06 centered (`R119_MC_LETTERSESS`+ALLROT gave +0.098 at a smaller dose; f2's late MC +0.08).
  - Possibly ARC/OBQA +0.00-0.01 through the content form.
  - About **+0.001 to +0.003 CORE**. Evidence: moderate for "more letter-MC practice helps CSQA" (our runs 119/153;
    Dominguez-Olmedo; OLMES), weak for this specific source.
- **Risks.**
  - BPB about +0.0004.
  - Anti-copying at high total letter dose (q2 at 10x): keep the *total* late letter-session share ≤ ~2% unless f5
    shows otherwise.
  - LSAT letter-prior lottery (±0.004 CORE).
  - Glossaries can be junk SEO lists: the shape filter matters.
- **Compliance.** Allowed by the same reading as mcspan (masking and reordering inside one document, fixed labels). It is a "new construction" of a question from a document's own lines, so it needs the same sign-off the collaborator gave
  mcspan. No cross-document text.
- **Effort.** Medium: extractor about 120 lines plus feeding `_mcl_bundle`, a CPU yield and precision study, a late-only
  switch, and a 13-gram audit.

### D2. Letter-answer audit, then content-binding sessions (diagnose before adding)

- **Why.** At four hours copying persists (P(pred = last shot) 0.34-0.42). At 10x probe dose it reverses. Nobody has
  measured which stream sources teach "answer letter = previous answer letter".
  - Natural keyed quiz pages are suspected: human answer keys tend to avoid runs (anti-copy), or list "1. C 2. C …"
    (copy).
  - Also suspected: yes/no sessions (BoolQ previous-answer coupling rose in q2/q3a) and generic induction.
- **Step 1, CPU audit (no device).** Over rank 0's replayed f2 stream (`qa_audit.py` machinery), for every
  `Answer: <X>` / `Answer: (X)` / `Correct answer: X` occurrence (lane items *and* natural text), log the
  previous answer token in the same row and the answer counts in the preceding 2,000 tokens. Report by source:
  - P(X_t = X_{t-1}) against the marginal;
  - P(X_t = majority of previous k);
  - the number of such events per 1M tokens, early vs late.

  If natural text supplies copy-informative events in bulk, the i.i.d. sessions are fighting a large prior and only dose
  (D1 or QAMC) can change it. If the lanes are anti-informative (pool or slack effects such as `MC_LETTER_SLACK` and the
  `used`/`taken` constraints), fix the planner.
- **Step 2, rotation-pair sessions (optional, `R153_MC_PAIR=p`).** In a fraction p (e.g. 0.25) of letter sessions, one
  earlier question reappears later in the same session under a *different* rotation. Its gold letter then differs while
  its option text is the same.
  - To predict the second letter the model must find the previously answered option text in the new list and emit its
    *new* symbol. That trains option→symbol binding (the head mechanism Wiegreffe et al. localise) and is
    letter-copy-negative but content-copy-positive.
  - Template: unchanged session bodies. The pair is ≥ 2 items apart, and the second copy uses the same response form
    as the session.
- **Expected effect.** Audit: none (it is information). Pairs: CSQA +0.00-0.04 centered (speculative; no published
  pretraining test of this layout), about **+0.000 to +0.002 CORE**.
- **Risks.**
  - The pair trains a retrieval shortcut that never occurs in CORE, since shots are different questions; cap p.
  - Duplicates cost a little BPB (no new information); at p 0.25 the duplicate text is ~0.1% of late text.
  - LSAT coupling as in D1.
- **Compliance.** Allowed: repetition and reordering of the same document's own question with fixed letters (rotations
  already do this).
- **Effort.** Audit low (~1 h CPU). Pairs low (about 30 lines in `_mc_letter_sessions`).

### D3. Tutorial / how-to late repeat (HellaSwag ×2, PIQA, possibly COPA)

- **Why.**
  - HellaSwag's items are mostly WikiHow-category procedures and everyday scenes. PIQA goals are instructables-style
    "how to".
  - WebOrganizer's Format reweighting (Tutorial upweighted strongly for HellaSwag) gave HellaSwag 57.5→60.9 and PIQA
    71.3→74.1 at 1B / 29B. That is our scale, though classifier-based and over the whole run.
  - Topic-only and FineWeb-Edu selection *lowered* HellaSwag. Domain register is the lever, not "educational" text,
    which matches our run 63 / 114 failures.
  - Format/label exposure is not the lever for these cloze-scored tasks (OLMES), so this is a *repeat* design, not a
    re-layout.
- **Detection (raw text, CPU; a fixed rule).** A document qualifies when one of these holds:
  - its first non-empty line matches `(?i)^(how to\b|\d{1,2}\s+(ways|tips|steps|tricks)\s+to\b|(a\s+)?(step[- ]by[- ]step|beginner'?s?)\s+guide\b|diy\b)`;
  - or it has ≥ 3 lines matching `(?i)^\s*(step\s*\d+|\d{1,2}[.)])\s+[A-Z]` *and* ≥ 30% of its sentences start with an
    imperative verb from a fixed list of ~150 common ones (add, apply, avoid, choose, clean, cut, fill, fold, hold,
    keep, make, mix, place, pour, press, put, remove, rinse, set, start, take, try, turn, use, wash, wipe, …);
  - or it has a header line `(?i)^(things you('ll| will) need|what you('ll| will) need|materials|ingredients|instructions|directions|method|tips|warnings)\s*:?\s*$`.

  Exclude:
  - product pages and ads: run 63's commercial cues (`buy now`, `add to cart`, price patterns);
  - documents of more than 3,000 words.

  Expected share is a few percent of documents. Measure it on shard 0 (86,016 documents) and record it. Recipes
  ("ingredients" plus imperative lines) count; they are WikiHow's "Food and Entertaining".
- **Layout.** None. The document stays intact as natural text (no labels). Reuse the textbook-repeat path
  (`SELECT_EDU_REPEAT` / `R151_LATE_REPEATS`): a qualifying document is emitted once more `SELECT_EDU_DELAY` batches
  later, late only (`R153_TUT_REPEAT=1`).
- **Dose / timing.**
  - Late only (progress ≥ 0.75). At most one extra copy per document, capped at 4% of late kept text.
  - No removal of any other text: this is the opposite of run 114's narrowing.
  - An optional whole-run variant at 0.5 extra copies per document, but four-hour-only and with the early-stream
    bifurcation risk.
- **Expected effect.**
  - HellaSwag +0.005-0.015 centered each, PIQA +0.005-0.02, COPA ±noise: about **+0.0005 to +0.0025 CORE**.
  - Weak-moderate evidence. The WebOrganizer numbers come from a whole-run classifier mixture of a 200B pool, so a
    rule-based late repeat should capture a fraction of them.
- **Risks.**
  - BPB: repeats of in-distribution text, about +0.0002-0.0006.
  - Displacing late QA/MC share: the caps are independent, but `kept_chars` grows, so lane caps scale up slightly. Check the audit.
  - Knowledge-recall tasks (Jeopardy/wikidata) were displaced by late QA in q2/q3a; the same could happen here.
- **Compliance.** Allowed (filtering and repetition of whole shard documents by a fixed text rule).
- **Effort.** Low: a detector plus a branch in the existing repeat path; CPU share and stream-identity checks.
- **Extension (allowed, more effort).** An in-run hashed-bigram logistic classifier. Positives are the strict-rule hits
  of the first N shards read in the run, negatives a random sample, fitted on CPU in the first minutes and charged to
  the budget. It would raise recall beyond the regexes. In-run fitting on permitted data is allowed; no imported
  model.

### D4. mcspan late-only, extended with relation-cue spans (CSQA relations)

- **Why.** CSQA's distractors and answers are ConceptNet relations. Natural sentences state them with fixed cues: "is
  used for/to", "can be found in/at", "is made of/from", "is a kind/type of", "is part of", "causes", "you need (a/an)
  X to".
  - mcspan (same-document-distractor cloze MC through the letter sessions; code exists, `MCSPAN_EVERY` 4) currently
    masks names, numbers and "the <noun>".
  - Adding relation-object spans makes the masked span the concept after the cue, which is the CSQA answer type.
- **Detection.** In sentences of 40-200 characters, match `(?i)\b(is|are)\s+(used\s+(for|to)|made\s+(of|from)|found\s+(in|at|on)|a\s+(kind|type|part|form)\s+of|kept\s+in|stored\s+in)\s+(?:an?\s+|the\s+)?(?P<obj>[a-z]{3,14}(?:\s[a-z]{3,14})?)\b`. Keep the span if `obj` is not a stopword. Same-document distractors come from other relation objects or "the
  <noun>" spans of the same shape.
- **Layout (existing mcspan form).** `Question: <sentence with obj replaced by ___>\nA. …\nB. …\nC. …\nD. …` then
  `\nAnswer: <letter|obj>`, with all rotations and i.i.d. letters.
- **Dose.** Late only, cap 0.5-1% of late kept text (d22x ran mcspan at 1% over the whole run).
- **Expected effect.** CSQA +0.00-0.04, ARC/OBQA ~0: about **+0.000 to +0.002 CORE**. Weak: d22x, the only four-hour
  mcspan run, had CSQA 0.433 accuracy with anti-copying and other losses (confounded with convqa, yes/no sessions and
  CAUSAL).
- **Risks.**
  - The 13-gram audit is still open for mcspan.
  - Cloze stems are not questions, and the format differs from CSQA.
  - BPB as D1.
- **Compliance.** Same as mcspan: allowed by in-document masking, flagged "new construction", needs sign-off.
- **Effort.** Low: span types added to `_mcs_spans`, with the late-only switch.

### D5. Science-first priority inside the existing QA/MC lanes (ARC-E/C, OBQA)

- **Why.**
  - Late QA formats gave robust ARC-E (+0.012 / +0.005) and OBQA (+0.013 / +0.016) gains in both late-only probes.
  - The lexical-overlap bias (0.37 picked vs 0.107 gold) is a weak-content symptom.
  - WebOrganizer Topic (Science & Tech, Health) is the strongest published ARC/OBQA lever (+8 / +6.6 / +5 points).
  - Narrowing the *stream* lost (runs 63, 114). Narrowing *which mined QA items fill an existing, fixed lane cap* does
    not change the natural stream at all.
- **Rule.** Score each qa2short / mcqa / extqa / mc item by the count of distinct science-vocabulary hits in its question
  and answer. Use a fixed list of ~300 grade-school science words (energy, force, gravity, mass, cell, organism,
  photosynthesis, ecosystem, predator, erosion, mineral, …). The list is written a priori from general science
  curricula and never from CORE items, and is recorded in the patch.
  - When a lane slot is filled, prefer items with ≥ 2 hits with probability 0.5; otherwise use the current order.
  - The qa2short surplus is 82% evicted unseen at the cap, so supply exists.
  - Add the PIT ordering where an item's own document is also in the stream: place the QA bundle *before* the document's
    reappearance (delay the document's second pass by `SELECT_EDU_DELAY`). Optional.
- **Layout.** Unchanged (existing `Question:` / `Answer:` session forms).
- **Dose.** No new budget: the same caps, with only the composition changing.
- **Expected effect.** ARC-E/C +0.005-0.02, OBQA +0.00-0.02: about **+0.0005 to +0.002 CORE**. Weak-moderate.
- **Risks.**
  - SQuAD/CoQA/BoolQ items are displaced inside the lane. Keep yes/no and extqa quotas fixed and apply the priority
    only within qa2short and mcqa.
  - Topic narrowing inside the lane may cost Jeopardy/wikidata a little.
- **Compliance.** Allowed (selection among the shard's own items by a fixed rule). The word list is authored metadata,
  not training text. Document its provenance.
- **Effort.** Low: a scoring function plus a priority deque in the lane intake.

### Examined and not recommended

- **COPA because/so sentence pairs** (R119_CAUSAL style standalone items, or `X. So Y.` re-layouts).
  - COPA's format is plain text, and natural text already contains millions of "because" / ", so" / ", therefore"
    sentences. Pulling them out of context removes the narrative that carries the causal knowledge (Gordon et al.:
    the signal lives in personal stories).
  - CAUSAL was among d22x's loss switches, and COPA's sd (0.094) makes it unmeasurable.
  - If anything, add first-person narrative documents to D3's repeat rule (≥ 8% first-person pronouns plus past-tense
    verbs). Measure it as part of D3, not alone.
- **Pronoun-resolution layouts for Winograd/Winogrande.**
  - The scoring is partial LM continuation after the entity, which natural text already trains token for token.
  - The MC "Option 1/2" form (run 119 cloze lane, WikiCREM) matches a fine-tuned classifier, not this scorer.
  - The partial-scoring analogue would need substituting the other name into a sentence, which is authored/generated
    text: forbidden.
  - We are already at the 1B/29B par (WebOrganizer 55-59%).
- **PIQA goal→solution QA re-layouts** (`Question: How to X` / `Answer: <step>`). PIQA is cloze-scored on a minimal
  pair, so format exposure is not the bottleneck (OLMES), and the knowledge comes from the tutorials themselves (D3). Turning a "How to X" heading into a question adds authored punctuation or words, which is borderline at best.
- **"Science textbook Q&A" via selection or anneal.** Already tested as rule-based explanatory selection: negative
  twice (runs 63, 114). Only the in-lane priority (D5) survives.
- **Few-shot sessions with skewed or anti-correlated letters.** They would remove the eval's legitimately informative
  majority-letter signal (CSQA gold C 40%) or create an anti-recency bias. Mirroring any CORE letter skew is
  CORE-derived. Keep i.i.d. uniform.
- **LSAT-AR layouts.** At chance for 1B models in the literature; the score is a letter lottery. Monitor it as a side
  effect of D1, D2 and D4, and do not target it.
- **Inference-side calibration** (contextual calibration, PriDe). It changes scoring behaviour and counts as hidden
  adaptation under our inference contract. Out of scope.

## 3. Ranked shortlist

| Rank | Design | Tasks | Expected four-hour CORE Δ | Evidence | Effort | Compliance |
|---|---|---|---|---|---|---|
| 1 | **D1 glossary / definition MC** (same-document distractors, letter sessions, late, cap 1%) | CSQA (+ARC/OBQA) | +0.001 to +0.003 | moderate (lane history) / weak (source) | medium (extractor + yield study + audit) | allowed-by-analogy (mcspan class; sign-off); the compliant fallback if QAMC is rejected |
| 2 | **D2 letter-answer audit → rotation-pair sessions** | CSQA (LSAT watch) | audit 0 (enables D1/QAMC dose choice); pairs +0.000 to +0.002 | audit: none needed; pairs: speculative (symbol-binding literature) | low | allowed |
| 3 | **D3 tutorial / how-to late repeat** (no removal, cap 4%) | HellaSwag ×2, PIQA, (COPA) | +0.0005 to +0.0025 | weak-moderate (WebOrganizer Format +3.4 / +2.8 points at 1B/29B) | low | allowed |
| 4 | **D5 science-first priority inside existing QA lanes** (no new budget) | ARC-E/C, OBQA | +0.0005 to +0.002 | weak-moderate (q2/q3a robust ARC-E/OBQA; WebOrganizer Topic) | low | allowed |
| 5 | **D4 mcspan late-only + relation-cue spans** | CSQA | +0.000 to +0.002 | weak (d22x confounded) | low | mcspan class (sign-off, 13-gram audit open) |

Combined, if roughly additive: **+0.002 to +0.008 CORE** at about +0.001 BPB. Suggested order:
1. D2's audit (CPU, now).
2. Read f5's CSQA and copy traces.
3. D3 + D5 together as one late-only package. They touch disjoint mechanisms and add little BPB.
4. D1 as the letter-MC scale-up: it replaces QAMC if the organizers reject cross-document distractors, or is stacked
   with it if f5 is positive and the total letter dose stays ≤ ~2%.

Decide on paired soft p_gold for HellaSwag, PIQA, ARC-E and CSQA (Signal & Noise), not on single-run CORE.

## Sources

- WebOrganizer, Wettig et al. year withheld, Table 1 (1B / 29B; per-task Topic / Format / FineWeb-Edu / DCLM numbers):
  https://arxiv.org/abs/2502.10341
- Answer, Assemble, Ace, Wiegreffe et al. (formatted MCQA learned at 80k-100k steps of OLMo-0724-7B; symbol binding in
  mid-layer heads): https://arxiv.org/abs/2407.15018
- OLMES, Gu et al. year withheld (MCF after ~400B tokens for OLMo-7B; cloze variation < 1-2 points): https://arxiv.org/abs/2406.08446
- Training on the test task, Dominguez-Olmedo et al. year withheld: https://arxiv.org/abs/2407.07890
- Du et al. year withheld, emergent abilities from the loss perspective (via MAI-Thinking-1): https://arxiv.org/abs/2403.15796 ;
  https://microsoft.ai/pdf/mai-thinking-1.pdf
- Calibrate Before Use, Zhao et al. 2021 (majority / recency bias): https://arxiv.org/abs/2102.09690
- Salamandra technical report (recency / majority bias larger for small and base models on ARC): https://arxiv.org/abs/2502.08489
- ABCD: All Biases Come Disguised (few-shot answer-distribution copying, year withheld): https://arxiv.org/abs/2602.17445
- Min et al. 2022, Rethinking the role of demonstrations: https://arxiv.org/abs/2202.12837
- Chan et al. 2022, data distributional properties drive ICL: https://arxiv.org/abs/2205.05055 ; Singh et al. 2023, the
  transient nature of ICL: https://arxiv.org/abs/2311.08360
- Robinson & Wingate, Leveraging LLMs for MCQA (symbol binding): https://arxiv.org/abs/2210.12353 ; Xue et al. year withheld,
  strengthened symbol binding: https://arxiv.org/abs/2406.01026
- Physics of LMs 3.1, Allen-Zhu & Li (mixed training / augmentation for extractable knowledge): https://arxiv.org/abs/2309.14316
- Jiang et al. year withheld, pre-instruction-tuning (QA before documents, +17.8 points): https://arxiv.org/abs/2402.12847
- Gordon, Bejan & Sagae 2011, COPA via personal-story PMI (65.4%; secondary citation): https://ojs.aaai.org/index.php/AAAI/article/view/8072
- Trinh & Le 2018, a simple method for commonsense reasoning (LM scoring, STORIES corpus): https://arxiv.org/abs/1806.02847
- Kocijan et al. 2019, WikiCREM (masked repeated names; 71.8% WSC after fine-tuning): https://arxiv.org/abs/1908.08025
- Zellers et al. 2019, HellaSwag (ActivityNet + WikiHow): https://arxiv.org/abs/1905.07830 ; Bisk et al. 2020, PIQA
  (instructables): https://arxiv.org/abs/1911.11641
- RegMix, Liu et al. year withheld (web-text domains correlate with downstream scores): https://arxiv.org/abs/2407.01492
- Repo: `autoresearch/runs/119-autodata-103/report.md`, `114-anneal-103/report.md`, `146-xolt3-hm8-119/artifacts/research/core.md`,
  `153-qapack-152/report.md` (q2/q3a/f2/f2b/f5), `artifacts/helpers/core-gap-analysis.md`, `core_eval/evaluator.py`,
  `~/.cache/neuron_competition_r2/eval_bundle/{core.yaml,eval_meta_data.csv}`.

Not verified this session: Luo et al. 2016 CausalNet (COPA ~70% from web cue patterns; omitted from the table), the
exact WebOrganizer per-task mixtures (Table 10 not read), and the yield of every regex above on our shards. Measure
the yields on the CPU before predeclaring.
