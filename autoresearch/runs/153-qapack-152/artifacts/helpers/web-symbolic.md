# Symbolic BIG-bench tasks in CORE: compliant re-laid layouts (web + repo review, )

Scope: `bigbench_dyck_languages`, `bigbench_cs_algorithms`, `bigbench_operators`, `bigbench_repeat_copy_logic`,
`bigbench_language_identification`. Question: which layouts of our own shard text could raise them for the ~0.9B
four-hour model without costing held-out BPB.

What ran for this note: CPU analysis only.
- I read the CORE formats and the scorer (`core_eval/evaluator.py`, `core_eval/score.py`, `eval_bundle/core.yaml`,
  `eval_meta_data.csv`) and computed statistics on the five task files. This was analysis only: no CORE text goes
  anywhere near training.
- I ran a regex scan of two permitted shards (`shard_01234`, `shard_04321`; 169,984 documents, 504 MB of text) with
  pyarrow only. The script is in the session scratchpad, not the repo.
- I pulled the BIG-G per-task score files from the BIG-bench repo and read the local GPT-2 reference CSVs.
- No device use, training or evaluation runs. Numbers marked *estimate* are not measured.

Existing work this builds on (not repeated here):
- run 119's bracket lane (Input:/Output:, cuts in the final closer run, NEST, TRAIL, BRACKET_ALL, BVALID), arithmetic
  lane and repeat lane;
- run 153's f2/f2b bracket finding, `R153_BRACKET_LATE` and the late-only design;
- `core-gap-analysis.md` (Dyck accounts for 0.0067 of the gap; BVALID trades Dyck for cs_algorithms).

---

## 0. Value of one item, and the noise floor

| Task | n | Scoring | Random baseline used by CORE | 1 item = centered | 1 item = CORE | f2 four-hour |
|---|---|---|---|---|---|---|
| Dyck | 1000 | LM exact match, 10-shot, teacher-forced argmax over the continuation tokens | 0 | 0.001 | 0.000045 | 0.838 |
| cs_algorithms | 1320 (1000 valid-parentheses + 320 LCS) | LM exact match, 10-shot | 0 | 0.00076 | 0.000034 | 0.448 |
| operators | 210 | LM exact match, 10-shot | 0 | 0.0048 | 0.00022 | 0.190 (40 items) |
| repeat_copy_logic | 32 | LM exact match, 10-shot | 0 | 0.031 | **0.00142** | 0.0625 (2 items) |
| language_identification | 10000 | MC over the letters `A`–`D` (mean loss of the letter after `Answer: `), 10-shot | **9.1**, inherited from BIG-bench's 11-way version, although CORE's file has 4 options | 0.00011 | 0.000005 | 0.184 |

Scoring details that matter for layout design:
- LM tasks are teacher-forced: each continuation token must be the argmax given the gold prefix
  (`evaluator.py:465-480`). Over-generation after the gold continuation is never checked. For repeat_copy this means
  the model does not have to count when to stop. It only has to start with the right word, copy the phrase, and wrap
  back to the phrase's first word after its last word, instead of emitting the count word, a newline or the phrase's
  natural continuation.
- Tokenizer behaviour, checked with `tokenizer.pkl`:
  - Numbers are chunked left to right in 2-digit pieces, so `128` becomes `12|8` and `" 128"` becomes `" "|12|8`.
  - Each bracket is its own token, with its leading space: `" )"`, `" ]"`.
  - `" Invalid"` becomes `" In|val|id"` and `" Valid"` becomes `" Val|id"`, so the first token decides the
    validity items.
- language_identification at chance (25% raw) scores **0.175** centered. f2's 0.184 is 25.8% raw, i.e. chance. GPT-2
  small to XL also sit at 0.175–0.196.

Task-level references:
- **BIG-G T=0 results (BIG-bench repo).** These are the 11-way / original formats, 3-shot.

  | Task | 125M | 1B | 8B | 128B |
  |---|---|---|---|---|
  | dyck | 0.14 | 0.16 | 0.15 | 0.17 |
  | cs_algorithms: valid_parentheses | 0.50 | 0.55 | 0.60 | 0.58 |
  | cs_algorithms: LCS | 0.09 | 0.11 | 0.12 | 0.17 |
  | operators | 0.08 | 0.11 | 0.11 | 0.25 |
  | repeat_copy_logic | 0 | 0 | 0 | 0.125 |
  | language_identification | 0.12 | 0.09 | 0.10 | 0.12 (chance 0.091) |

- **GPT-2 (local CSVs).**
  - Dyck 0.155–0.247.
  - cs_algorithms 0.42–0.46, the same as ours.
  - operators 0.09–0.16.
  - repeat_copy 1–3 of 32.
- **Third-party nanochat d20 runs.** Dyck 0.09–0.14, repeat_copy 0–1 of 32.
- **Reading.**
  - Without task-shaped data, scale barely moves these tasks.
  - Our Dyck (0.84–0.99) and operators (0.19) are already far above web-text models.
  - cs_algorithms and language_identification are at the level of models that learned nothing task-specific.

---

## 1. Per-task analysis

### 1.1 Dyck (`bigbench_dyck_languages`)

**Format.** The instruction line, then `Input: <space-separated brackets>`, then `\nOutput:` and the continuation of 1–3
closers (359 / 348 / 293 items). The input has 3–100+ brackets (median ~12–16). Statistics of the 1000 items
(analysis only):
- 528 of the 641 multi-closer golds mix bracket types.
- The "repeat the last closer seen" heuristic is right on only 114 items.
- Maximum nesting depth is high: depth ≥ 8 in 382 items, ≥ 12 in 180.

**Our failure (four-hour f2, `traces-f2-vs-r148-4h-dyck-wino.txt`).**
- 152 of 162 errors are the right number of closers with the wrong type, usually a copy of the previous closer
  (`> > ]` becomes `> > >`).
- Accuracy falls with gold length: 0.88 / 0.86 / 0.76 for 1 / 2 / 3 closers. r148: 0.99 / 0.96 / 0.92.
- This is a stack read-out failure at type changes, not a format failure.

**Literature.**
- Self-attention can represent bounded-depth Dyck: a (D+1)-layer hard-attention recogniser and a 2-layer generator
  exist, and trained models generalise to longer inputs (Yao et al. 2021). Ebrahimi et al. 2020 show the learned
  solution attends to the matching open bracket.
- Hahn 2020 proves that unbounded Dyck is out of reach for fixed-size self-attention. Bhattamishra et al. 2020 find
  that depth generalisation is the weak spot. Our 1–3-closer completions with depth ≤ ~15 are inside the bounded
  regime.
- Ebrahimi et al. report failure rates that rise steeply with nesting depth. Friedman et al. 2023 show that
  Dyck-trained transformers' "simplified" stack explanations break on deeper or out-of-distribution nesting.
- Implication: training items must contain **type changes at depth**, not only shallow uniform runs.
- Hu et al. year withheld (ACL): pre-pretraining a 1B model on k-Dyck or k-Shuffle-Dyck reaches the baseline loss with 33% fewer
  natural-language tokens, and the bracket attention heads are reused. Bracket structure is therefore not inherently
  harmful to LM loss, but their data is generated (not allowed for us) and comes before natural text. f2b is our only
  four-hour measurement: +0.0035 BPB when the dropped-document bracket items were restored for the whole run.
- Code data helps reasoning and structure (Aryabumi et al. year withheld: up to +8.2% relative NL reasoning at 470M–2.8B, with
  code also useful in the cooldown). However, the scan finds ClimbMix almost code-free: 9 `>>>` REPL documents and
  13 `f(n)=m` documents per 170k.

**Shard supply (scan, per 170k documents).**
- 1,498 documents (0.88%) hold 3,414 balanced bracket runs of 6–80 brackets with depth ≥ 2.
- Depth distribution: 2: 58%, 3: 32%, 4: 7.4%, ≥ 5: 2.1%.
- 63% (2,147) of runs have ≥ 2 closer types in their final closer run.
- 757 runs end in a natural **mismatch** (e.g. `<()()()()())`, `((){(<)`), in 479 documents.
- Natural depth ≥ 6 is rare (0.7% of runs), so depth must come from NEST, which is already on in f2.

### 1.2 cs_algorithms (`bigbench_cs_algorithms`)

**Format.** Two subtasks:
- 1000 items: `Determine whether the given sequence of parentheses is properly matched.\n\nSequence: ...\nValid/Invalid?`
  followed by ` Valid` / ` Invalid`.
- 320 items: `Given two strings, determine the length of the longest common subsequence.\n\nStrings: A B\nLength of
  longest common subsequence:` followed by one digit, 0–9 with 32 items each, so majority chance is 10%.

**Structure of the validity items (analysis only).**
- 432 Valid and 568 Invalid.
- Invalid by first failure: closer on an empty stack 257, type mismatch 274, unclosed at the end 37.
- 280 of the 568 Invalid items have unequal opener/closer counts. A pure **count-balance** rule ("Valid iff #open ==
  #close") would score 0.712 on this subset against 0.568 for always-Invalid.

**Our level.**
- f2's 0.448 = 591/1320. Assuming LCS near its 10–15% chance, the validity subset is at ~0.55, the majority-class
  level. GPT-2 and BIG-G sit at the same 0.42–0.60. *Inference*: our model has no usable validity signal and ~35–40%
  wrong first tokens are prior errors.
- BVALID (run 119) raised Dyck but lowered cs_algorithms (five four-hour runs: 0.411 with BVALID vs 0.450 without). Its Invalid items are (a) an adjacent swap inside the closer run (type mismatch, equal counts) and (b) a right
  truncation (unclosed). It has no "closer on empty stack" class and a 50/50 label balance. Plausible reading: it shifts
  the prior toward "Valid" without teaching the count/empty-stack cue.

**Literature.** Recognition is easier than generation for bounded Dyck (Yao et al.), and the count-balance cue is
learnable even by 1-layer models (Bhattamishra et al. 2020). LCS needs dynamic programming over two strings; no
evidence suggests that a sub-1B model learns it from natural text.

**Shard supply.** No natural LCS text (1 document per 170k mentions it). Validity data has to come from the bracket
runs (see design D2).

### 1.3 operators (`bigbench_operators`)

**Format.** `Given the definition of the op operator, compute the result.\n<one definition sentence>\n<expression> =`
followed by one number (1–6 characters; 1/2/3 digits: 68/85/45 items). In 68 of 210 items the answer is one of the
expression's numbers (selection operators such as "the last multiple of 8"); 142 need computation.

**Our failure.** In 75% of the errors the first token is right and a later one wrong. With 2-digit left-to-right
chunking (`12|8`), the miss is the final chunk.

**Literature.**
- Teaching Arithmetic to Small Transformers (Lee et al. 2023): plain-format addition plateaus near 85%, while
  reversed (least significant digit first) outputs learn far faster. The obstacle is having to emit high digits before
  computing the carry.
- Singh & Strouse year withheld: right-to-left number tokenization fixes much of frontier models' arithmetic error.
- McLeish et al. year withheld (Abacus embeddings): digit-position information is the bottleneck.
- None of these is available to us: the tokenizer and scorer are fixed, and reversed outputs would not match the
  scored format.
- What remains is more natural, self-verified equations with multi-chunk results, so the model sees more
  "correct last chunk" targets.

**Shard supply (scan).**
- 260 correct `a op b = c` equations per 170k documents (plus 280 that fail the check).
- Result lengths: 1 digit 97, 2 digits 115, 3 digits 35, 4–5 digits 13.
- The existing lane's cap is `arith:0.002`.
- `f(n) = m` definition+evaluation text: 13 per 170k, negligible.

### 1.4 repeat_copy_logic (`bigbench_repeat_copy_logic`)

**Format.** `repeat with logic:\n\nQ: <instruction>\nA:` followed by the output; 32 items. A count of the 32
(analysis only):
- ~8 are pure "repeat X n times" (phrase before or after the count; 4–28 output words);
- ~10 are repeat-plus-insert ("after every other word say cool");
- the rest need conditions, alphabet or weekday knowledge, or substitution.

Because scoring is teacher-forced (section 0), the pure items need only:
1. pick the phrase start, after a verb such as say/repeat/output;
2. stop the first copy at the phrase end, before the count word;
3. wrap to the phrase start, again and again.

Items like "output if you teach a person to fish you will three times" also need the model to resist the natural
continuation of a proverb.

**Literature.**
- Induction heads (Olsson et al. 2022) implement exactly the `[A][B]…[A]→[B]` copy loop. They form in a phase change
  early in training and are the basis of in-context copying.
- Aoyama et al. year withheld: induction heads form sooner when the training data has frequent repetitions whose continuation
  is reliable.
- Transformers copy far better than SSMs (Jelassi et al. year withheld). Our model certainly has induction heads, so the skill
  is present and the deficit is format: the phrase boundary inside an instruction sentence.
- MLissard (year withheld): even Llama-3.1-405B drops from ~80% on easy RCL bins to near zero on long ones. BIG-G is 0/32
  through 8B.

**Shard supply (scan).**
- Natural instruction sentences: 188 documents per 170k contain "repeat/say/write … N times". Nearly all are about
  exercises ("Repeat the experiment three times"), and only 7 show the literal repeated output. **Natural instruction
  plus verbatim answer items are effectively absent.**
- Natural verbatim repetition (a 1–4-word phrase occurring ≥ 3 times in a row): 1,493 documents (0.88%). Examples:
  "no, no, no, no", "profit, profit, profit", "to a to a to a to a". Some are stutter or digit noise ("and and and",
  "0 0 0 0").

### 1.5 language_identification (`bigbench_language_identification`)

**Format.** The query is the instruction, then `Sentence: <Bible verse>` and `A.`–`D.` language names, ending in
`Answer: `; the choices are the letters. Analysis only:
- 1000 gold languages with 10 items each; gold letters are uniform (2502/2526/2448/2524).
- The gold is a widely known language (a 36-name list of mine) in only 3.3% of items. 12.4% of items have any widely
  known option. 13.5% have a mostly non-Latin script.

**Our state.**
- Debiased accuracy equals chance in every run (`core-gap-analysis.md`).
- The letter-pick imbalance (0.34/0.41/0.10/0.14) cannot change the expected accuracy while the content signal is
  zero, because the gold letters are uniform.

**Literature.** Caswell et al. 2020: language ID across ~1,000 languages fails badly even for dedicated classifiers on
low-resource languages. In BIG-bench, models up to 128B stay at the 11-way chance level.

**Ceiling.** A perfect recogniser of widely known languages would gain about 330 × 0.75 (major gold) + ~900 × 0.08
(eliminating one major distractor) ≈ 3.2% raw ≈ **+0.035 centered ≈ +0.0016 CORE**. A realistic 0.9B model would get a
fraction of that.

**Shard supply (scan).** 90 documents per 170k hold Wikipedia-style `(Language: native text)` parentheticals (137
spans), mostly Chinese, Greek, Latin, Arabic, German and Russian; 142 documents per 170k have predominantly non-ASCII
lines. That is too little, and the wrong languages for the 96.7% obscure golds.

---

## 2. Designs

Common conventions, as in run 153:
- Every switch is default-off (unset = f2r's stream bit for bit, checked with `stream_hash.py` over 1,200 batches).
- Late-only from `R151_LATE_FROM` (0.75) unless stated.
- Lane caps go through `R151_LANE_CAPS_LATE`.
- Generic labels only (`Input:` / `Output:`; AWS date withheld: generic markers are fine, a task's own instruction
  sentence or template is not).
- No CORE wording beyond such markers. The proportions below are generic choices, **not fitted to CORE statistics**:
  the CORE analysis above explains failures and is not a recipe to copy.

BPB pricing uses run 149's lane arithmetic, ~+0.0004 BPB per 1% of stream share. f2b is the counter-example (+0.0035
from bracket items over the whole run). Late tokens may cost more per token than early ones, because they shape the
final weights.

### D1. Late, hard-only bracket items (Dyck) — "fewer but harder"

- **Source.** Balanced bracket runs of documents (the existing `bracket_spans`), from kept *and* dropped documents
  (the R119_BRACKET_ALL path), **only from the late start**. Early phase: f2r exactly (in-document lane only, as in f2:
  0.838 at four hours). NEST stays on for depth.
- **Selection (filtering only).** Keep a run's cut only if the output is "hard":
  - (a) the output closer run contains ≥ 2 types; or
  - (b) its first closer differs from the last closer of the input part (the case that "repeat the previous closer"
    gets wrong); or
  - (c) stack depth at the cut is ≥ 3.

  Drop uniform shallow items such as `( ( ) )` and `[ ]`. The scan suggests (a) alone keeps about 60% of runs. Measure
  the kept share of (a)–(c) with the audit before launch.
- **Template.** Unchanged (the validated format):
  `Input: <space-separated brackets before the cut>\nOutput: <the run's own closers> ` (with TRAIL).
- **Dose.**
  - A late cap on a new `bracket` lane key at **~0.6% of late kept text** (≈0.15% of all text): *estimate*
    ≈ +0.0001–0.0003 BPB by the lane arithmetic.
  - Late repeats 2 instead of 3. Each repeat is the same item, so new hard items beat repeats.
  - For scale: f2b restored the dropped-document items for the entire run (and all difficulties).
- **Timing evidence.** At 1800 s (~2,000 updates) source probes with bracket items reach Dyck 0.88–0.90. The late phase
  of a four-hour run is ~4,400 updates. The skill is therefore learned well within a late-only window, at the low LR,
  which is where format effects transfer in run 153 (BoolQ, CoQA).
- **Zero-code first step.** `R153_BRACKET_LATE=2` (section 13, built, CPU-checked, never run on the device) gives
  2 extra late repeats of the in-document items. It is the cheapest arm but adds easy items too.
- **Expected effect.** Dyck 0.84 → 0.93–0.97 = **+0.004–0.006 CORE**.
  - Effect evidence is strong (f2b 0.972, r148 0.960, r119 0.986 all had more bracket items).
  - Dose and late-only evidence is medium: never measured at four hours.
  - Probes cannot decide it (probe Dyck does not show the four-hour f2 loss), so this needs a four-hour run.
- **Risks.** The late hard set may be too small: count the items in the audit, and if needed widen to (c) or let NEST
  build them. Other tasks moved between f2 and f2b, but n = 1 per arm and CSQA's run-to-run swing is ~0.07.
- **Compliance.** As BRACKET_ALL: the documents' own brackets, other characters masked, truncation and repetition. Cross-document joining or nesting (BRACKET_JOIN/NEST over the batch) is **borderline** (recombination); restrict
  joins to spans of one document if you want it clean.

### D2. Validity items v3: truncation classes plus natural mismatches (cs_algorithms, Dyck support)

- **Source.** Three cases, all built from the same balanced runs and from the runs that end in a mismatch:
  - *Valid*: a balanced run, verbatim.
  - *Invalid, unclosed*: **right truncation** inside the final closer run. This is exactly the Dyck input; reuse it.
  - *Invalid, closer on empty stack*: **left truncation**, dropping the first j ≥ 1 openers so that a closer meets an
    empty stack. This is pure truncation and a class BVALID never had.
  - *Invalid, type mismatch*: the documents' own **natural mismatch runs** (757 per 170k documents; e.g.
    `<()()()()())`), verbatim after masking. This replaces BVALID's synthetic swaps.
- **Labels.** `Input: <brackets>\nOutput: Valid` / `Output: Invalid`, as BVALID; the two words are generic answer
  labels already in use. Generic class balance: Valid ≤ 40%, the three Invalid classes in roughly equal thirds. That is
  the natural taxonomy, not CORE's mix.
- **Dose.** Late-only, cap ~0.3% of late kept text (*estimate* ≤ +0.0002 BPB). Optionally use `BVALID_SEPARATE` so that
  a run's Valid and Invalid forms are far apart.
- **Diagnostic first (no training).** Score f2's and r119's cs_algorithms traces split by subset, Invalid class and
  count equality, and record P(pred = Invalid). If f2 predicts Invalid for ~all items, the subset is at the prior
  ceiling and only a real cue helps. If r119 (BVALID) predicts more "Valid", the prior-shift reading of BVALID's
  −0.04 is confirmed.
- **Expected effect.** If the count / empty-stack cue is learned, validity rises 0.55 → 0.62–0.71, i.e. cs_algorithms
  +0.05–0.12 = **+0.002–0.005 CORE**, with small Dyck support.
  - Evidence is weak: BVALID's measured −0.04 is the counter-evidence, and the mechanism is untested.
  - It *is* probe-decidable: cs_algorithms has 1320 items, SE ~0.014, and probes read 0.41–0.43. Run a paired
    late-only probe against q2/c0 before any four-hour run.
- **Risks.** It repeats BVALID's negative if the model again only learns a prior; mitigate with the label balance and
  the diagnostic.
- **Compliance.** Truncation and masking of the documents' own text. The Valid/Invalid label is a checker verdict on
  document text, the same status as BVALID and the arithmetic lane's self-check: **borderline but team-accepted**. Left truncation and natural mismatches are cleaner than BVALID's swaps (which are reordering).

### D3. Natural verbatim repetition, with the count placed after the phrase (repeat_copy)

- **Source A (fully natural).** Runs of ≥ 3 consecutive occurrences of a 1–4-word phrase in a document (0.88% of
  documents). Filters:
  - keep only runs with at least one alphabetic content word of ≥ 3 letters;
  - drop digits-only runs and single function words ("and and and"), and drop markup and code.
- **Source B (existing).** `repeat_item` (a phrase from the document, k = 2–4, 1 document in 25).
- **Template.** Generic labels, two placements chosen by hash, so the model learns to stop the first copy before a
  count word and wrap:
  - `Input: <X> <count label>\nOutput: <X X X>`
  - `Input: <count label> <X>\nOutput: <X X X>`

  The count label is a fixed word from the existing `_REPEAT_LABELS` set ("Three times"). For Source A the output is
  **the document's own run**, with separators normalised to single spaces (masking punctuation); the count label
  describes the run.
- **Dose.** Late-only, ≤ 0.1% of late kept text; Source A alone suffices.
  - REPEAT_WIDE (2–11 copies, whole run) is on the list of d22x switches behind its losses, so keep k ≤ 4–5 and
    late-only.
  - Copy items are low-loss tokens, so they may teach over-copying; watch LAMBADA, SQuAD and CoQA.
- **Diagnostic first.** Per-item traces of repeat_copy for f2, f2b and r148 (32 items, `core_traces.py`): the first
  wrong position, and whether the error is at the wrap point (the model emits the count word, a newline or the natural
  continuation). Only a wrap-point dominance justifies D3.
- **Expected effect.** +1–4 items = **+0.0014–0.0057 CORE**, with weak evidence: no published intervention exists, and
  the four-hour binomial sd is ~1.7 items ≈ 0.0024 CORE, so even a four-hour n = 1 cannot confirm it.
- **Compliance.**
  - Source A: verbatim document text plus a fixed label, compliant.
  - Source B and the label: as the existing lane (repetition of document text under fixed labels, accepted).
  - Do **not** mine "repeat X n times" instruction sentences and synthesise their answers: that is a computed answer
    and an instruction-template look-alike, and the supply is near zero anyway (7 per 170k documents).

### D4. Late replay of self-verified multi-chunk arithmetic (operators)

- **Source.** The existing arithmetic lane: the documents' own `a op b = c` with c checked. Add a late replay restricted
  to results of ≥ 3 characters (2+ tokens: 48 of 260 per 170k documents).
- **Template.** Unchanged: `Input: a op b\nOutput: c`.
- **Dose.** Late replay ×2 under the existing `arith:0.002` cap: ~0 BPB.
  `R153_QA_REPLAY='extqa,arith'` may give the replay env-only, since `arith` is a plain taskmix lane. Verify with
  `stream_hash.py`.
- **Expected effect.** +1–4 operators items = **+0.0002–0.0009 CORE**. Weak evidence; the targeted error class is real
  (late-chunk misses).
- **Compliance.** Compliant: the documents' own arithmetic, filtered by a check. Do not compute or append results that
  a document lacks.

### D5. Language-labelled foreign spans (language_identification) — not recommended

- **Source.** Wikipedia-style parentheticals `(<Name>: <native text>)` where the name is taken from the document. The
  filter vocabulary must not come from CORE's option list.
- **Template.** `Text: <native text>\nLanguage: <name>`.
- **Supply.** ~0.05% of documents, mostly the major languages that are gold in only 3.3% of CORE items.
- **Ceiling.** +0.0016 CORE; realistic ≤ +0.0003.
- **Compliance.** Single-document items are compliant. MC versions with other documents' names as distractors are
  recombination (**borderline**).
- **Verdict.** Skip. The letter bias is not addressable with zero content signal.

### Rejected after the scan

- "Natural code snippets' own outputs" for cs_algorithms: 9 REPL documents and 38 `# Output:` comments (mostly junk)
  per 170k documents, nothing algorithmic.
- LCS: no natural source.
- Natural operator definition + evaluation (`f(n)=m`): 13 per 170k documents.

---

## 3. Ranked shortlist

| Rank | Design | Expected four-hour ΔCORE | ΔBPB risk | Effort | Decidable by |
|---|---|---|---|---|---|
| 1 | **D1** late hard-only bracket items (BRACKET_ALL late, closer-type-change/depth filter, cap ~0.6% late, repeats 2); cheaper first arm `R153_BRACKET_LATE=2` (env only) | **+0.004 to +0.006** (Dyck 0.84 → 0.93–0.97) | +0.0001 to +0.0008 | low (env) / medium (~60 lines + audit) | four-hour only |
| 2 | **D2** validity v3 (left/right truncation + natural mismatch runs, Valid ≤ 40%, late, cap 0.3%), after the trace diagnostic | 0 to +0.005 (could be negative, like BVALID) | ≤ +0.0002 | medium | 1800 s paired late-only probe (cs_algorithms high-SNR) |
| 3 | **D3** natural verbatim repeats with the count label before or after the phrase, late, ≤ 0.1% | 0 to +0.005 (noisy, n = 32) | ≤ +0.0002 (watch copy bias) | low-medium | four-hour only, and even then noisy |
| 4 | **D4** late replay of multi-chunk self-verified arithmetic | +0.0002 to +0.0009 | ~0 | low | not separable (bundle with D1) |
| 5 | **D5** language-labelled parentheticals | ≤ +0.0003 (ceiling +0.0016) | ~0 | medium | — (skip) |

- **Bundle reading.** D1 + D4 is a low-risk four-hour candidate on f2r: *estimate* +0.004–0.007 CORE at ≤ +0.001 BPB. D2 needs its probe first. D3 needs the trace diagnostic first.
- **Context.** These five tasks can supply roughly +0.005–0.012 CORE in total, about a third to a half of the +0.022
  needed to reach 0.381. The rest has to come from BPB-bound tasks (`core-gap-analysis.md`).

---

## Sources

- BIG-bench paper: https://arxiv.org/abs/2206.04615; per-task BIG-G scores:
  https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks (`<task>/results/scores_BIG-G_*_T=0.json`)
- Yao et al. 2021, Self-Attention Networks Can Process Bounded Hierarchical Languages: https://arxiv.org/abs/2105.11115
- Ebrahimi et al. 2020, How Can Self-Attention Networks Recognize Dyck-n Languages?: https://arxiv.org/abs/2010.04303
- Hahn 2020, Theoretical Limitations of Self-Attention in Neural Sequence Models: https://arxiv.org/abs/1906.06755
- Bhattamishra et al. 2020, On the Ability and Limitations of Transformers to Recognize Formal Languages:
  https://arxiv.org/abs/2009.11264
- Friedman et al. 2023, Interpretability Illusions in the Generalization of Simplified Models:
  https://arxiv.org/abs/2312.03656
- Hu et al. year withheld, Between Circuits and Chomsky (pre-pretraining on formal languages): https://arxiv.org/abs/2502.19249
- Aryabumi et al. year withheld, To Code, or Not To Code?: https://arxiv.org/abs/2408.10914
- Olsson et al. 2022, In-context Learning and Induction Heads: https://arxiv.org/abs/2209.11895
- Aoyama et al. year withheld, Predicting the emergence of induction heads (data properties): https://arxiv.org/abs/2511.16893
- Jelassi et al. year withheld, Repeat After Me: Transformers are Better than State Space Models at Copying:
  https://arxiv.org/abs/2402.01032
- MLissard year withheld (Repeat Copy Logic difficulty bins): https://arxiv.org/abs/2410.06396
- Lee et al. 2023, Teaching Arithmetic to Small Transformers: https://arxiv.org/abs/2307.03381
- Singh & Strouse year withheld, Tokenization counts (number tokenization and arithmetic): https://arxiv.org/abs/2402.14903
- McLeish et al. year withheld, Transformers Can Do Arithmetic with the Right Embeddings: https://arxiv.org/abs/2405.17399
- Caswell et al. 2020, Language ID in the Wild: https://arxiv.org/abs/2010.14571
- nanochat d20 third-party report: https://huggingface.co/sampathchanda/nanochat-d20/blob/main/report/base-model-evaluation.md
- Repo:
  - `autoresearch/runs/119-autodata-103/report.md`
  - `autoresearch/runs/153-qapack-152/report.md`
  - `artifacts/traces-f2-vs-r148-4h-dyck-wino.txt`
  - `artifacts/helpers/core-gap-analysis.md`
  - `docs/official-rules-clarification.md`
  - f2r `train.py` (`bracket_spans`, `bracket_pairs`, `_bv_item`, `repeat_item`, `arith_items`, `R153_QA_REPLAY`)
