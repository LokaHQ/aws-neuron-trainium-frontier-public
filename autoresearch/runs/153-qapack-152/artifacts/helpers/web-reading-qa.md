# Reading-comprehension, knowledge and LM tasks of CORE: compliant training-data layouts (, CPU and web only)

Scope: squad, coqa, boolq, jeopardy, bigbench_qa_wikidata, lambada_openai. The question is which re-layouts of our own
shard text could raise them for the f2 recipe (0.9B, four hours, ~18B tokens).

Inputs:
- Literature: web, linked inline.
- Scorer: `core_eval/evaluator.py`, `core_eval/score.py`, `core.yaml`.
- Eval files: analysis only, aggregate statistics; no eval text appears below except the generic labels the scorer uses.
- Lane source: `153-qapack-152/train.py`, comments at lines ~24946-25440.
- Earlier reports: run 119 report; run 153 report; `core-gap-analysis.md`; `core-traces-r148-4h.md`.
- A shard supply count over 43,008 documents of shard 00002, 40 row groups. The script is outside the repo, at
  `/tmp/claude-1000/-home-ubuntu-aws-neuron-trainium-frontier/b5375bf8-01a5-434e-b0ff-dd06a8be5347/scratchpad/supply/supply.py`.

No device, no training, no scoring.

Earlier reviews already cover these, so they are only referenced here:
- DCLM's QA-shaped fastText positives;
- "Training on the test task";
- contamination effect sizes;
- sequence composition and "Fewer truncations";
- Calibrate-before-use;
- OLMES.

## 0. Bottom line

- **These six tasks are mostly knowledge- and BPB-bound.** First-token content errors are 0.27-0.67 of items. Format-only
  error classes total about +0.013 CORE over all tasks, and only part of that is reachable.
- **Realistic layout gain on the six tasks: about +0.003 to +0.007 CORE.** That is not enough for 0.381 (+0.022). The
  rest needs BPB, roughly −0.010 to −0.014 for the leaders' level (`core-gap-analysis.md`).
- **Displacement is the main risk for the knowledge tasks.** Run 119's package at four hours lost LAMBADA −0.021 and
  Jeopardy −0.024 (z ≈ −2) to re-laid tokens that displaced natural text. So:
  - any knowledge-oriented layout should be token-neutral, replacing late verbatim repeats rather than adding tokens;
  - or it should stay under ~0.5% of late kept text.
- **Two literature results argue against obvious ideas:**
  - *Attribute-permutation repeats* (Allen-Zhu) help only with several permutations per fact. One permuted copy hurt
    extraction in their data (4.4% vs 9.7%). With our one or two exposures per document, expect zero or harm.
  - *Reverse training* costs standard-task accuracy at matched compute.
- **The literature result that transfers best is "mixed training"** (Physics of LMs 3.1). Extraction-form items for
  some facts in the same run let the model extract other facts from their documents: 9.7% → 86.6% QA accuracy on
  held-out people. Our QA lanes already supply this for natural Q/A. The untested extension is declarative facts in
  the description → entity direction (Jeopardy), delayed so that recall must come from the weights.

## 1. Per task: format, scoring, what drives small-model scores, known data effects

General scoring facts (from `evaluator.py`):
- **LM tasks** (SQuAD, CoQA, Jeopardy, wikidata, LAMBADA) are teacher-forced exact match: every continuation token
  must be the argmax. There is no SQuAD-style normalization of case, articles or punctuation, so "the", case and
  number form all count.
- **Prompt rendering.** Each shot is `context|trim + delimiter + continuation`, shots are joined by a blank line, and
  the prompt is `.strip()`ped. The delimiter is " " unless set; it is "\nAnswer: " for Jeopardy and BoolQ.
- **Cropping.** Inputs are cropped to the last 1024 tokens (our `SEQ_LEN`).
- **BoolQ** is multiple choice over `["no","yes"]`, scored by mean per-token loss of the option.

Estimated prompt lengths (chars/4.3, our shot reproduction):

| task | shots | est. prompt tokens (median) | cropped? | answer form |
|---|---|---|---|---|
| SQuAD | 10 | ~2,240 | always: only the last ~4 shots are visible and the first is cut mid-passage | span; 32% one word; 46% start lower case, 39% upper case, 14% digit |
| BoolQ | 10 | ~1,600 | always (3269/3270): ~4 shots visible, the last always | yes/no; gold yes 0.62 |
| CoQA | 0 (the preceding turns of the same story act as shots: median 7, 69% have ≥5) | ~510 | no | free form: 66% exact story substrings (72% ignoring case); ~20% yes/no (some with a trailing "."); 49% start lower case; frequent first words are yes, no, the, a, he, in |
| Jeopardy | 10 | ~300 | no | entity; 50% one word; 69% capitalised; five categories, each about 17-23% of items |
| wikidata | 10 | ~120 | no | single word; 78% capitalised; "The country of …" relations are 33% of items |
| LAMBADA | 0 | ~70 | no | last word; target already in context 81%; 47% capitalised (names); dialogue in the last 200 chars 42% |

### SQuAD (centered 0.594, our best task)
- **Driver:** copying an exact span from a passage that was read and cropped mid-way. Errors are mostly at the first
  token: content 0.27 of items, then the "starts later in the gold" class 3.0%, "drops the article" 2.0%, and
  "number vs word" 2.9%.
- **Data effects:** extractive QA formats move it strongly. Run 119's lanes swung SQuAD by −0.079 when the answer
  convention was wrong, so it is a format-threshold task.
  - Natural document → question → span sequences in pretraining are the compliant core of the
    [Instruction Pre-Training](https://arxiv.org/html/2406.14491) M-shot layout: raw text followed by its own QA pairs,
    several documents concatenated.
  - That paper's synthesized pairs are forbidden for us.
- **Already covered by lanes:** extqa, qa2longx, late extqa replay, ANS_SPAN=2 / KEEP 112, ANS_TRIM/STOP.
- **Remaining format classes:** choosing the right boundary ("Santa Clara, California" vs "California"; "the 1960s"
  vs "1960s"). Any rate we tune toward SQuAD's gold statistics is a CORE-derived constant, which is not allowed. That
  is the same reason R153_YN_NATP removed the BoolQ clamp.

### CoQA (0.324, swings ±0.04 between runs)
- **Format:** 0-shot. A fixed instruction header, then the story, then the preceding Q/A turns, then the final
  question and "Answer:". Do not copy that header or its section labels: they are CORE wording. Our generic
  Question:/Answer: labels are fine.
- **Drivers:**
  - comprehension (content errors 0.50);
  - a yes bias: in r148, a "no" gold got "yes" 42% of the time and a "yes" gold got "no" 24%;
  - capitalising a lower-case gold: 448 items, 5.6%, on every four-hour run;
  - degradation after 3+ earlier turns (the d22w/d22x note in the lanes4 comment).
- **Data effects:** no paper isolates CoQA. The mechanism is the conversational form plus free-form short answers
  (articles kept, lower case). That is where it differs from SQuAD: CoQA golds often start "the"/"a", while SQuAD
  span golds usually do not.

### BoolQ (centered 0.189, accuracy 0.692; baseline 0.62)
- **Format:** "Passage: …\nQuestion: <lower-case question>?" + "\nAnswer: " + yes/no. Mean-loss multiple choice.
- **Drivers at our scale:**
  - the answer prior;
  - a previous-shot coupling;
  - a passage-length effect: r148 P(pred yes) is .729/.718/.640/.500 by passage-length quartile. Long passages push
    the model to "no".
- **Literature:**
  - [Instruction Pre-Training](https://arxiv.org/html/2406.14491) found BoolQ the most responsive task to
    pretraining-time QA formatting: 500M from scratch 57.5 → 62.0; 1.3B 60.3 → 62.2; ~10% of tokens as QA pairs after
    their raw text. Its pairs are synthetic, so the compliant analogue is our natural yes/no sessions.
  - [Calibrate Before Use](https://arxiv.org/abs/2102.09690) (majority-label and recency bias) explains the
    previous-answer coupling as an in-context prior, not comprehension.
  - [Chan et al. 2022](https://arxiv.org/abs/2205.05055): ICL behaviour is a product of training-sequence statistics
    (burstiness), so the coupling is learnable and packing can move it. Our runs show it flipping sign (d22x
    anti-copies).
- **Caveat on our coupling statistic** ("accuracy 0.756 when gold == previous vs 0.619 otherwise"). It is confounded
  with the yes prior: gold == previous cells are dominated by yes/yes (0.62² ≈ 0.38 vs no/no 0.14), so a pure yes bias
  alone produces such a gap. The clean measure, within each gold class, is:
  - Δcopy = P(pred yes | prev yes, gold g) − P(pred yes | prev no, gold g), averaged over g.
  - Or use a logistic regression of the prediction on the gold and the previous answer.
  - r148 gives only one cell (prev yes, gold no: P(yes) .528). Compute the rest from the existing traces before
    designing against "copying".

### Jeopardy (0.221)
- **Format:** "CATEGORY: clue" + "\nAnswer: " + entity, 10-shot.
- **Driver:** recall in the **description → entity** direction. Content errors are 0.67 of items, the largest class;
  case-only errors are 3-4%.
- **Direction matters:**
  - Web text mostly states facts entity-first ("Algeria gained independence …").
  - The [reversal curse](https://arxiv.org/abs/2309.12288) and
    [Physics of LMs 3.2](https://arxiv.org/abs/2309.14402) show that left-to-right models trained on "A is B" do not
    answer "B → A", and that inverse search fails unless the reversed form occurs in pretraining.
  - [Reverse training](https://arxiv.org/html/2403.13799), 1.4B, 2T tokens: entity-preserving reversal lifted parent →
    celebrity best@1 from 0.8 to 3.6. At matched compute it cost the standard average (49.4 → 48.1-48.8; BoolQ
    65.1 → 62.7-63.7), so we reject it.
- **Supply:** natural trivia and quiz pages exist (the qa2short lane). The SNR is high (20-24 in the Signal & Noise
  tables), so real moves are visible at four hours.

### bigbench_qa_wikidata (0.595)
- **Format:** "The <relation> of <subject> is" + " " + object, 10-shot, one-word objects.
- **Driver:** entity → attribute recall, the forward direction. Content errors are 0.41.
- **Shard check:** the exact "The <relation> of <Name> is <X>." form is rare in shards (16 per 100k documents), and
  "<Name> is the capital/official language/… of <Y>." also is (9 per 100k). A format lane from that form alone has no
  supply.
- **Literature:**
  - [Kandpal et al.](https://arxiv.org/abs/2211.08411): accuracy tracks how many pretraining documents mention the
    entity.
  - [Chang et al. year withheld](https://arxiv.org/html/2406.11813): facts accumulate per exposure and are forgotten as a power
    law of steps. Facts re-encountered at intervals beyond a "learnability threshold" may never be learned. Duplicated
    exposures give a bigger immediate gain but faster forgetting than paraphrased ones (decay 0.25 vs 0.21). Larger
    batches forget less.
  - So late exposure of a fact counts for more at the final evaluation.

### LAMBADA (0.478)
- **Format:** 0-shot, last word of a BookCorpus-style passage.
- **Driver:** in-context tracking. 81% of targets already occur in the passage, often names in dialogue, so it is
  copy/induction plus narrative coherence. Content errors are 0.51.
- **Data effects:** it scales with BPB and is sensitive to displacement (run 119 −0.021). No public ablation isolates a
  fiction share at small scale; the search found none. GPT-3-era scores are partly contaminated through BookCorpus
  ([T0 paper](https://arxiv.org/pdf/2110.08207)), so published LAMBADA gains from book data are hard to read.
- **Existing lane:** the `lastword` kind (default off; no recorded probe found in the reports) is the compliant
  LAMBADA-shaped layout. It is a plain window that ends on a word used ≥20 words earlier.

### What transfers from the broader literature (compliant parts only)

- **Physics of LMs 3.1** ([2309.14316](https://arxiv.org/html/2309.14316v3)):
  - Extraction needs either diversity per fact (multi5+permute: 9.7% → 96.6%; multi5 alone 41%; **permute1 hurts,
    4.4%**; permute5 70%) or mixed training (biographies plus QA for half the people: 86.6% on the other half).
  - The "celebrity" effect: augmenting only some people lifted the minority from 4.4% to 86.8%.
  - These synthetic numbers rest on hundreds of exposures per biography. Our documents are seen about once, so only
    the mixed-training lesson (some extraction-form items teach extraction in general) clearly transfers.
- **Physics of LMs 3.3** ([2404.05405](https://arxiv.org/html/2404.05405)):
  - Capacity is ~2 bits/param at 1000 exposures; it drops to ≥1 bit/param at 100.
  - With 7/8 junk data, capacity falls up to 20x at 100 exposures. Prepending a domain token to the useful data cuts
    that loss to 2x.
  - Whether the tag must be present at test time is not stated. ClimbMix is curated, not 7/8 junk, so the effect for us
    is probably far smaller. A rule-detected fixed tag before encyclopedic documents is compliant (a fixed label), but
    it is a whole-run, four-hour-only test with early-stream bifurcation risk.
- **AdaptLLM** ([2309.09530](https://arxiv.org/html/2309.09530)): regex-mined comprehension tasks appended after the
  raw text, in 7B continued pretraining.
  - Mining patterns: titles, definition sentences ("is defined as"), connective pairs (Therefore/However …).
  - Without general instructions, the reading-comprehension texts beat raw text by +2.0 to +2.6 domain points.
  - Compliant parts: definition-sentence mining and placing a document's own items right after it.
  - Not compliant: labels inferred from connectives ("However" → contradiction) are computed answers. Their paraphrased
    instruction templates are authored text.
- **Pre-instruction-tuning** ([2402.12847](https://arxiv.org/abs/2402.12847)): QA before documents beats documents then
  QA (+17.8% in their setting). The order lesson: extraction-form practice before or alongside new documents helps
  absorption, which supports keeping some QA early. But our q1 shows early stream shifts risk a warmup bifurcation, so
  any early dose must be the parent's stream bit for bit until a late start.

## 2. Designs

The following holds for every design:
- default-off switch;
- `R153_LATE_ONLY` semantics (the parent's stream bit for bit until progress 0.75);
- items built only from shard text, by filtering, masking, truncation, reordering, repetition and case-folding of the
  document's own words;
- fixed generic labels only (Question:/Answer:);
- no CORE text, wording or statistics;
- a paired late-only probe against q2 with traces, then a four-hour run for anything memory- or knowledge-related.

### D1. Late-only answer casing for CoQA (exists: `R119_ANS_LOWERFIRST`)
- **Text:** qa2/extqa/qa2short answers whose first word is capitalised only as a sentence start (the document writes it
  in lower case elsewhere and never capitalises it after a lower-case word).
- **Template:** unchanged; the answer is case-folded (the same kind of operation as YESNO_LOWER).
- **Dose and timing:** the lane's existing late items; gate the switch to progress ≥ 0.75 (one condition at
  `_ans_post`).
- **Expected:** CoQA +0.01-0.03 centered (448 case-only items, 5.6%) → **+0.0005-0.0013 CORE**. SQuAD is neutral
  because the rule never lowers a word the passage capitalises mid-sentence. Evidence strength: medium for the
  mechanism (the class replicates on every four-hour run); the earlier negative was the d22x bundle (whole run, with
  convqa and a halved mixedqa dose), never isolated.
- **Risks:** SQuAD proper nouns at sentence start, when the document never shows them mid-sentence. Audit the folded
  answers on CPU: the share that are capitalised in the item's own passage must be ~0.
- **Compliance:** compliant (case-folding of the document's own word; already in the source).

### D2. BoolQ: long-passage yes/no items plus a clean coupling diagnostic
- **Diagnostic first (CPU, existing traces):** Δcopy within each gold class (section 1). If Δcopy ≈ 0 once the prior
  is controlled, drop the "anti-copy" goal and target the prior and length effect only.
- **Text:** the existing yes/no supply (natural yes/no questions answered by the document; NOECHO passage).
- **Template:** unchanged ("Passage-like text\nQuestion: q\nAnswer: yes|no"; generic labels). Change only the passage
  window: draw its length per item by hash from a broad range of 600-1,500 characters of the document's own text
  before the answer. Today the window is fixed at TASKMIX_PASSAGE_CHARS = 600, about 100 words. Truncation is allowed.
  - Do not set the range from BoolQ's passage lengths; use a generic range.
  - Keep i.i.d. answers at the supply's natural yes share (R153_YN_NATP).
- **Dose and timing:** late only, inside the existing yes/no session cap. The tokens per item rise, so hold the share
  fixed with fewer items.
- **Expected:**
  - Mechanism: the four-hour model says "no" on long passages (P(yes) .50 in the top quartile vs gold-independent
    .62-.73 elsewhere). Training items have never had long passages.
  - +0.01-0.02 accuracy → +0.03-0.05 centered → **+0.0012-0.0024 CORE**.
  - Evidence strength: weak to medium (one trace pattern, plus Instruction Pre-Training's BoolQ responsiveness). BoolQ
    has the worst SNR of all tasks; read the trace z-scores, not the headline.
- **Risks:** the yes/no supply is the scarce lane (far-end reader), and longer passages mean fewer items. A passage can
  reach back into unrelated text. Mitigation: start the window at a paragraph start.
- **Compliance:** compliant (truncation and selection of the document's own text).

### D3. Delayed fact-recall items (Jeopardy and wikidata direction practice)
- **Text:** definitional sentences in documents the stream has already delivered, matched by a rule:
  - Form: a sentence that starts with a 1-4-word capitalised name (excluding pronouns, determiners and question words),
    an optional parenthetical, then is/was/are/were + a/an/the + 10-200 characters, ending in ".".
  - Supply: ~11 per 100 documents in shard 00002 (4,775 in 43,008 documents, in 8.8% of documents). That is ~3M
    candidates over a four-hour run, so a strict filter can be used.
  - Quality filter: the name occurs ≥2 times in its document and the predicate has ≥1 capitalised entity or number. This rejects "First is the …" and "Chai Simone is the illustrator, and this is…"-type sentences.
- **Template:** two forms by item hash, both the sentence's own words.
  - **(a) Description → entity** (masking + reordering + fixed label): the sentence with the subject span replaced by
    "____", then "\nAnswer: " + the subject as written. Example shape: `____ was the wife of Zeus and Queen of the
    Olympians.\nAnswer: Hera`. Do not rewrite the subject into "this <noun>": that is authored text.
  - **(b) Entity → attribute** (truncation): the sentence cut after its first predicate noun phrase of ≤3 words that
    ends at a comma or "." (plain text, no labels). This is the wikidata-style completion, in the text's own wording.
  - Sessions of 6-10 items joined by blank lines, items of one document only (preferred, compliant). Cross-document
    sessions recombine documents and are borderline; flag them if used.
- **Delay:** bank items when their document is delivered and release them ≥5,000 updates later, i.e. in the late phase
  from a bank filled before 0.75. This is R153_QA_REPLAY's bank mechanism, so the subject must come from the weights,
  not from the context.
  - Literature: mixed training (3.1); Chang et al.'s forgetting curve (late exposure is retained at evaluation);
    inverse-direction practice (reversal curse, 3.2).
- **Dose:** ≤0.5% of late kept text. Preferably **token-neutral**: take the budget from the late verbatim textbook/QA
  repeats (R151_LATE_REPEATS). Chang et al. find duplicates give a faster-forgetting gain, so a verbatim second copy is
  the cheapest thing to replace.
- **Expected:**
  - Jeopardy +0.01-0.03 centered, wikidata +0.005-0.015 → **+0.0007-0.002 CORE**.
  - LAMBADA/HellaSwag about 0 if token-neutral, −0.01 to −0.02 if additive (run 119 displacement).
  - Evidence strength: weak (strong synthetic evidence on mechanism and direction; nothing on natural web text at one
    exposure per fact).
- **Risks:**
  - Most facts are seen once, so recall from the weights fails often. The model may then learn a "guess a frequent
    entity" prior, which hurts Jeopardy precision.
  - Coreference in masked sentences ("He was …" is excluded by the filter, but "Its capital …" style inside the
    predicate is not).
  - BPB +0.0002-0.0004 if additive.
  - Needs a four-hour decision: at 1,800 s Jeopardy is near its noise floor and knowledge is shallow.
- **Compliance:** compliant for same-document sessions (masking, truncation, reordering of one sentence's own spans,
  fixed label). Cross-document sessions are borderline.

### D4. Conversational QA v2 (fixing convqa, CoQA)
- **Why the old lane went negative:**
  1. It was never isolated. The −0.136 came from d22x, whole-run, bundled with ANS_LOWERFIRST, balanced yes/no
     sessions and a halved mixedqa dose. The lanes3 note itself attributes −0.033 of CoQA to LOWERFIRST plus the dose. The stream shift was early (q1-type warmup risk), and n = 1 at four hours with ±0.04 run-to-run CoQA swings.
  2. Grounding was weak. The passage was "the last 1,200 characters before the first question", and an answer only had
     to be *some* whole-word span of it. Short answers (≤5 words) of independent FAQ questions match coincidentally, so
     the lane taught "answer with any passage phrase".
  3. The turns were independent FAQ questions in document order, unlike CoQA's dependent dialogue.
- **New text:** ClimbMix contains many documents that are a passage followed by questions about *that passage*:
  - Examples seen: "Who is the developer of the game?" / "What is the name of the game mentioned in the text?".
  - Supply: ≥3 labelled Q/A pairs, ≥3 of them yes/no or ≤5-word answers found in a ≥400-character preceding passage, in
    ~0.4% of documents (175 of 43,008). That is ~120k documents per four-hour run, ample for a ≤1% lane.
- **Stricter filters:** the answer span occurs **exactly once** in the passage, and the question shares ≥2 content words
  with the passage sentence containing it. This removes coincidental matches.
- **Template:**
  - The passage (the document's own text before its first question, cut at a sentence start, up to 2,400 characters).
  - Then the turns in document order: "Question: q\nAnswer: a", no section labels.
  - Answers keep the passage's casing and articles exactly as in the span. Yes/no answers are the document's own word
    lower-cased (YESNO_LOWER). No balance or rate shaping.
  - Each conversation is a standalone item (CoQA is 0-shot); never pack two stories into one session.
- **Dose and timing:** late only, inside the mixedqa late cap (take ~0.5 points of its 4.35%, not additive). Use
  R153_MIX_AVAIL-style redraws if supply runs short.
- **Expected:** CoQA +0.01-0.03 centered → **+0.0005-0.0014 CORE**; SQuAD ±0.005. Evidence strength: weak (our own
  traces only). Read paired traces by turn index (≤2 vs ≥5 earlier turns) and by yes/no vs span.
- **Risks:** the old negative; these documents may be machine-written quiz text inside ClimbMix (still permitted shard
  text); answer-key documents whose answers come after all questions need a separate pattern, or are skipped.
- **Compliance:** compliant (selection, truncation, reordering of one document's own passage and Q/A, fixed labels).

### D5. LAMBADA: late-only `lastword` windows, token-neutral (exists)
- **Text:** narrative/dialogue windows. Prefer documents with ≥10 quote marks and ≥15 said/asked/he/she tokens: ~450
  per 100k documents (195 of 43,008). Use the existing kind otherwise.
- **Template:** a plain window ending on a word already used ≥20 words earlier. No labels: LAMBADA is plain
  continuation.
- **Dose:** replace part of the late verbatim repeats, ≤0.3% of late text.
- **Expected:** LAMBADA +0.00-0.01 → **+0-0.0005 CORE**. Evidence strength: weak (copy mechanics; no data paper). Risk: a fiction tilt against the ClimbMix-like val BPB.
- **Compliance:** compliant (truncation and repetition).

### Examined and not recommended
- **Attribute/sentence-permutation repeats (Allen-Zhu "permute"):** one permuted copy hurt extraction in the source
  (4.4% vs 9.7%), it breaks coreference, and permuted text is off-distribution for val BPB.
  - Paragraph-level permutation of list-like encyclopedic documents is the only defensible variant, and only as a
    token-neutral replacement for verbatim repeats.
  - Expected ~0.
- **"Fullname" pronoun replacement:** substituting the document's own name for its pronouns is borderline (substitution
  that creates new sentences), with no evidence at one exposure.
- **Reverse training** (any variant): matched-compute cost on standard tasks; BPB cost.
- **Labels from connectives** (AdaptLLM NLI/paraphrase yes/no from "However"/"Therefore"): computed answers;
  forbidden.
- **Wikidata "The <relation> of <X> is" sessions from natural sentences:** no supply (~16 per 100k), and rewriting
  other sentences into that form is authored text.
- **Tuning article/number/yes rates or passage lengths to CORE gold statistics:** CORE-derived constants; not allowed
  (the R153_YN_NATP precedent).
- **Domain tag before encyclopedic documents** (Physics 3.3): compliant and cheap, but whole-run (early-stream
  bifurcation risk), test-time behaviour unknown, and our corpus is not junk-heavy. Four-hour only; park it.

## 3. Ranked shortlist (expected four-hour CORE delta, effort)

| # | design | tasks | expected Δ CORE (4 h) | effort | compliance |
|---|---|---|---|---|---|
| 1 | D2 BoolQ long-passage yes/no items, late (after the Δcopy diagnostic on existing traces) | BoolQ | +0.0012 to +0.0024 | small: one window-length rule in the yes/no builder + late gate; CPU diagnostic ~1 h | compliant |
| 2 | D1 `R119_ANS_LOWERFIRST`, late only | CoQA (SQuAD neutral) | +0.0005 to +0.0013 | very small: late gate on an existing switch + CPU audit of folded answers | compliant |
| 3 | D4 conversational QA v2 (unique-span grounding, standalone, late, inside the mixedqa cap) | CoQA, SQuAD | +0.0005 to +0.0014 | medium: rework `convqa_items` filters + a late gate; trace split by turn index | compliant |
| 4 | D3 delayed fact-recall items (masked-subject → "Answer:", truncated completions), token-neutral against late repeats | Jeopardy, wikidata | +0.0007 to +0.002 (four-hour decision only) | medium-high: new miner + quality filter + bank/release (R153_QA_REPLAY pattern) | compliant within one document; cross-document sessions borderline |
| 5 | D5 `lastword` narrative windows, late, token-neutral | LAMBADA | 0 to +0.0005 | small: existing kind + late gate + budget swap | compliant |

- **Combined plausible gain:** +0.003 to +0.007 CORE, assuming the items do not interact and stay token-neutral.
- **Order:**
  1. The BoolQ Δcopy diagnostic and D1's audit (CPU).
  2. One late-only paired probe stacking D1 + D2 + D4, against q2. Read traces for BoolQ, CoQA and SQuAD (high n), and
     require BPB ≤ q2 + 0.0005.
  3. D3 and D5 only in a four-hour run, token-neutral.
- **Gap:** none of this closes the 0.022 gap to 0.381; the bulk must come from BPB.
