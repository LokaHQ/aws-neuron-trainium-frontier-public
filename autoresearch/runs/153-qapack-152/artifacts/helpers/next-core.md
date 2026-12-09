# Next CORE changes to stack on f7b ( ~ Z, CPU only)

Inputs: per-example traces of the four-hour runs f2, f2b and f5 (`out/full/full-14400-{f2-date withheld,f2b-date withheld,f5-date withheld}-01-01/traces-7953abf0`), with
r148 for cs_algorithms and CoQA; `support/trace_mech.py`; `artifacts/core-headroom-f5-4h.txt`; f7b's CPU late composition
(`artifacts/checks-20261103/late-cost-f7b.txt`); counts on training shard `shard_01234.parquet` (first 60k documents). Analysis and prototype scripts: `/mnt/frontier-data/frontier-tmp/153-agents/core/an/` (`bias.py`, `coqa_cs.py`,
`case.py`, `bq.py`, `shard_count.py`, `ynlong.py`, `lexsel_late.py`). Nothing ran on the device.

CORE arithmetic: an accuracy gain d on a task with random baseline b moves CORE by d / (1 − b) / 22. Composite
= 0.97425·BPB − 1.36722·CORE − 0.12146, so +0.001 CORE is worth −0.00137 composite and +0.001 BPB costs +0.00097.

## Bottom line

- **No +0.01 CORE lever exists in the format/layout space on top of f7b.** The remaining "copy" classes cannot be
  recovered by removing a bias (point 1 below). Every recipe-addressable item measured here is worth +0.0002 to +0.0015
  CORE. The best realistic stack totals **about +0.001 to +0.003 CORE**, which is inside the ±0.004 single-run noise.
- The only candidate with +0.005-to-0.01 upside is a **late-phase quality selection**. It is not a format lane. The
  evidence for it is weak (one whole-run probe; no gain when stacked on layouts), so it is a bet that needs your decision.
- Composite ≤ 0.0259 from f5's local 0.0623 needs about −0.036 composite, i.e. about +0.027 CORE at constant BPB. That
  cannot come from CORE format work alone.

## 1. Failure classes in the traces: which ones a recipe can fix, and what each is worth

**Post-hoc bias test (`bias.py`)**: remove the copy effect from the measured per-option losses, then re-score.

| Task | Observed effect | Post-hoc removal of the effect | Reading |
|---|---|---|---|
| CSQA | last-shot letter's loss is 0.72 nats below other wrong letters; 234 of 611 f5 errors copy the last shot | penalty 0.2 nats on the last-shot letter: 0.4996 -> 0.5029 (f5); 0 to −0.007 for f2/f2b; larger penalties lose | the copy errors sit on items where the content margin is near zero. **Fixing copying is worth ≤ +0.003 acc (+0.0002 CORE).** f5's gain came from content: accuracy when gold ≠ last-shot letter went 0.419 -> 0.451, while copying fell only 0.378 -> 0.364. |
| BoolQ | margin shift from the previous shot's label, within each gold class: 0.53/0.52 nats (f2), 0.53/0.57 (f2b), 0.67/0.60 (f5) | copy removed, best bias: 0.6994 / 0.6991 / 0.7012 vs best bias alone 0.6991 / 0.7012 / 0.7049 | **copying itself is worth ~0.** The yes-rate instability (0.576 / 0.536 / 0.686 vs gold 0.622) costs 0.007 / 0.013 / 0.003 acc relative to the best bias, i.e. 0.0004 to 0.0016 CORE. It cannot be targeted without fitting BoolQ's label rate. |

- **BoolQ length bias** (`bq.py`). Across passage-length quartiles, gold P(yes) is flat (0.61 to 0.63). Predicted P(yes) falls
  from 0.73 to 0.60 (f5) and from 0.65 to 0.53 (f2), with ~0.01 accuracy cost in the longest quartile (f2b 0.661). BoolQ prompts are always left-cropped (3,269 of 3,270 at 1,024 tokens; SQuAD 86%). Training already contains mid-document
  row starts: f7b uses the contiguous stream packer, since `BESTFIT` is off at train.py:24265. "Cropped session" items
  therefore add nothing.
- **CoQA's ±0.04 swing is mostly the case of the first word, not yes/no answers** (`coqa_cs.py`, `case.py`):
  - f2 -> f5 = −0.038, by gold class:
    - lower-case span golds −0.063 (−0.022 of the total);
    - yes/no −0.038 (−0.008);
    - capitalised golds −0.015 (−0.005);
    - numbers −0.030 (−0.003).
  - Errors where the right first word was capitalised against a lower-case gold rose 0.035 -> 0.056 of all items.
  - Predicted capital-first share was 0.508 / 0.564 / 0.603 (f2 / f2b / f5) vs gold 0.445. Jeopardy moved the same way:
    0.743 / 0.698 / 0.779 vs gold 0.692; case-only errors 0.020 -> 0.026 of items.
  - **CoQA's gold case cannot be predicted from context.** The gold's case matches the majority case of the story's
    preceding answers only 45 to 49% of the time.
  - In shard text, the first letter after an `A:`/`Answer:` label is capital 94.9% of the time (yes/no 99.5%).
  - Consequences:
    - the case term cannot be fixed beyond the run-to-run noise without fitting CoQA's 0.445 rate, which is a benchmark statistic;
    - our own late letter answers ("Answer: C", the letter-form half of the mc + qamc lanes, 4.7% of late text in f7b) push in the wrong direction;
    - recoverable: about +0.01 to +0.02 CoQA plus a little Jeopardy, i.e. +0.0005 to +0.001 CORE.
- **SQuAD and Jeopardy style:**
  - SQuAD case-only errors are 0.35% of items, and article-first predictions 0.093 vs gold 0.085. The first-word errors
    with a different word (87% of errors) are comprehension.
  - Jeopardy under-predicts leading articles (0.108 vs gold 0.156); its case-only errors are 3.3% of items. All of these
    format classes together are worth ≤ +0.0015 CORE, and existing switches (`R119_ANS_SPAN`, `R119_ANS_TRIM`) already
    cover part of them.
- **cs_algorithms Valid/Invalid is a bias coin flip with almost no discrimination.**
  - P(first piece "Val") for gold Valid vs gold Invalid:
    - f2: 0.144 vs 0.121;
    - f2b: 0.782 vs 0.657;
    - f5: 0.197 vs 0.144;
    - r148: 0.877 vs 0.842.
  - f5's accuracy on these 1,000 items (0.571) equals always-Invalid (0.568).
  - When a recipe adds bracket text, the bias flips toward Valid: f2b and r148 both did, costing ~0.04 on those 1,000 items
    (−0.03 task, −0.0013 CORE). **f7b's late bracket items carry this risk.**
  - Gains need real validity checking. Every BVALID variant has swung this task by ±0.06. The 320 LCS items (accuracy
    ~0.10) need computed answers.
- **Winogrande and Winograd near-ties are noise, not something a recipe can fix:**
  - errors with a margin below 0.05 nats are 9.4% of Winogrande items;
  - per-item flip rate between runs is 0.140 (f2/f5) and 0.268 (f2/f2b) on Winogrande, and 0.08 / 0.26 on Winograd;
  - CSQA flips 0.22 / 0.26 and BoolQ 0.15 / 0.19 per item between runs.
- **High per-item tasks with no natural supply:**
  - repeat_copy_logic: 32 items, 0.0014 CORE each; f2 solved items 21 and 28, f5 none;
  - operators: first token right in 97% of errors, but needs arithmetic;
  - LSAT-AR: picks the last option 86% of the time; removing the position prior loses 0.083.

## 2. Ranked table of stackable changes (late-only, default-off)

Late text cost, measured: f5's qamc at 1.5% of late text cost +0.0004 BPB, i.e. ~0.00027 BPB per 1% of late
reformatted text. f7b's late kept text is 15.0% reformatted:

| Late lane in f7b | Share of late kept text |
|---|---|
| mixedqa | 4.32% |
| extqa (with replay) | 3.00% |
| yesno | 2.76% |
| qamc | 2.48% |
| mc | 2.17% |
| arith | 0.26% |

On top of that come 86 late bracket repeats and 18 how-to repeats per 200 late batches.

| # | Change | Target and evidence | ΔCORE (4 h) | ΔBPB | Δcomposite | Shard supply (shard 01234) | Risk | Effort and anchors |
|---|---|---|---|---|---|---|---|---|
| 1 | **qamc step, env only (conditional):** `R153_QAMC=0.3`, qamc late cap 3.5%; to keep the late reformatted total at ~15%, drop the extqa replay (`R153_QA_REPLAY='arith'`) | CSQA content effect: f5 gold≠last acc +0.032; f7b 1800 s check CSQA centred 0.022 -> 0.208 | +0.0005 to +0.0015 | +0.0001 to +0.0003 | −0.0004 to −0.0018 | f7b CPU: 1,876 bundles per 200 late batches at f 0.2 (2.48%, at its cap); qa2short surplus is 82-98% of items | saturation (q3a < q2); CoQA/Jeopardy capitalisation (letters after "Answer:"); BoolQ/PIQA, which were −0.08/−0.03 in f7b's probe | none (env); CPU stream check and late composition |
| 2 | **`R153_CASE_LOWER_LATE=p`** (new section 20): from the late start, mixed sessions draw the lower-case answer style with probability p (recommended 0.75) instead of 0.5. This only changes the first word of yes/no and function-word answers (`_answer_case` under `R119_ANS_CASE=2`); copied spans keep their case | CoQA's capital-first predictions rose 0.508 -> 0.603 (f2 -> f5); 0.035 -> 0.056 of items are capital-only errors. The late letter sessions (mc + qamc, 4.7% of late text) answer with a capital letter after "Answer:" in their letter form (about half the items, by hash); p counterweights our own lane, not CoQA's rate | +0.0002 to +0.0008 | ~0 (no tokens added) | −0.0003 to −0.0011 | every late mixed session (mixedqa, 4.3% of late text); in shard text 94.9% of labelled answers start with a capital | low. n = 1 per arm: f2b, without qamc, also rose to 0.564 | ~10 lines. train.py:26454-26456 in `_mixed_sessions` (`lower = rng.random() < 0.5` -> `u = rng.random(); lower = u < (R153_CASE_LOWER_LATE if R153_CASE_LOWER_LATE and _SESSION_STATE.get("r151_late") else 0.5)`); same rng draw count, so the stream up to the late start is unchanged. Switch after `R153_ROW_LR_FLOOR` (train.py:25105) |
| 3 | **`R153_YN_LONG=1`** (new section 21): late yes/no items with a multi-line passage. The passage is the text after the document's own Yes/No, up to the next question or Q/A label line, NOECHO cut, ≤ 900 chars cut back to a sentence end, used only when ≥ 450 chars | BoolQ predicted P(yes) falls 0.13 across passage-length quartiles at flat gold; our yes/no passages are 150-600 chars (median 198) vs BoolQ's mean 623-char query | +0.0002 to +0.0008 | +0.0001 | −0.0002 to −0.0010 | 323 of 3,710 `_YESNO_CLEAN` items (8.7%, 5.35 per 1k docs), yes share 0.681 vs 0.599 overall | yes/no lanes have broken BoolQ before (d22x's sessions −0.195). The items' yes share must stay out of `_yesno_iid_p` (train.py:26150), or the i.i.d. P(yes) moves | medium (~50 lines). Emit kind `yesnolong` from `yesno_items` (train.py:24723, `_YESNO_CLEAN` at 24705, `_passage` at 24716); bank early and deliver late through `_r153_hold` (train.py:26341, section 11); late, skip the short twin (same question); keep the short items' text and hashes unchanged |
| 4 | **`R153_LEXSEL_LATE=1`** (upside bet): run 126's in-run lexical selection (`lexsel_keep`, train.py:24294), applied only when progress ≥ R151_LATE_FROM | run 126 whole-run probe: CORE +0.0087 (noise ±0.007), BPB +0.0036, composite −0.009; in the 2×2 with layouts it did not add (−0.0097 vs −0.0073). shiv's board step paid +0.0095 BPB for +0.020 CORE (a data-mix signature) | −0.002 to +0.008 | +0.001 to +0.003 | +0.004 to −0.008 | keeps 0.416 of documents (0.400 of chars) after the length rule; lane sources kept at a similar rate (how-to 0.33, edu 0.38, lettered MC 0.42, `Answer:` docs 0.36), so capped lanes keep their share | loader reads ~2.4x raw documents late (0.45 ms per document in the loader thread on a loaded host); sign unproven at four hours | low (~6 lines) in `_select_documents` (train.py:24311): `if R153_LEXSEL_LATE and _SELECT_STATE["progress"] >= R151_LATE_FROM and not lexsel_keep(doc, doc.split()): continue`. The reservoir fills in the first late batches |
| 5 | Multi-question sessions mixing qamc and natural MC | post-hoc letter-copy removal ≤ +0.003 CSQA acc | ≤ +0.0002 | 0 | ~0 | n/a | low | low; **not worth a slot** |
| 6 | Validity items v3 (right/left-truncated natural bracket runs, Valid ≤ 40%) | cs_algorithms discrimination ~0.02-0.12; every validity variant moved the bias, not the discrimination (BVALID −0.067; BVALID off +0.0007) | −0.002 to +0.002 | +0.0002 | ± | 54.7 bracket paragraphs per 1k docs (≥ 6 brackets, ≥ 4 kinds); 77% balanced; depth ≥ 2: 13.6 per 1k docs | **compliance:** the Valid/Invalid label is computed by code (a balance check), and truncation constructs it; flag as computed-answer and borderline | medium; **not recommended** |
| 7 | CoQA-style conversational sessions v2 (one story, its own labelled questions, exact answers) | the convqa lane cost CoQA −0.136 in d22x; the swing is first-word case, not dialogue format | ± | small | ± | only 2.0 per 1k docs have ≥ 3 labelled Q/A pairs, and 0.22 per 1k have ≥ 3 short (≤ 5-word) answers: too small for a lane | high | **not recommended** |
| 8 | Fixed lower-case first-token normalisation of all short answers | would buy up to ~+0.039 CoQA only by matching CoQA's 0.445 capital rate | (+0.0018) | 0 | (−0.0025) | — | **fits a benchmark statistic** (like the BoolQ clamp `R153_YN_NATP` removed); hurts Jeopardy (gold capital 0.69) | **not compliant in spirit; do not build** |

## 3. Interactions with f7b's late lanes

- The total late reformatted share is already 15.0% of late kept text, and q3a showed that more late format dose can lose. Rule: **net added late reformatted text ≤ +0.5% of late text.** Item 1 is paired with dropping the extqa replay for
  that reason. Items 2 and 4 add no reformatted tokens. Item 3 adds about +0.1%.
- **f7b is not paired with f5 before the late start.** Section 19 (`R153_ROW_LR_FLOOR`) applies `max(lrm, 0.4)` from
  update 0, so it also changes the warmup. For a paired next run, gate the floor to the cooldown (progress ≥ the cooldown
  start). That is a one-line change at section 19's `lrm = max(...)`, and it changes BPB, not CORE.
- Read f7b's traces before choosing. Commands:
  - `TR=out/full/full-14400-f7b-20261103-01-02/traces-7953abf0 python3 -I support/trace_mech.py csqa boolq lm`;
  - the scripts in `/mnt/frontier-data/frontier-tmp/153-agents/core/an/`, with the run added to `RUNS`.

  Rules:
  - **qamc step (item 1)** only if all three hold:
    - CSQA ≥ 0.515 (f5 + 0.015) with accuracy when gold ≠ the last-shot letter up;
    - BoolQ ≥ 0.69;
    - CoQA capital-first predictions ≤ 0.62.
  - **If CoQA capital-first predictions ≥ 0.60, build item 2.** It is cheap insurance in any case.
  - **cs_algorithms:** if f7b flips to "Valid" (P(Val | gold Invalid) > 0.5), accept it as the price of Dyck. Dyck's +0.10
    (+0.0045 CORE) outweighs cs_algorithms' −0.03 task (−0.0013 CORE).

## 4. To build tonight (sections 20-21 of `support/patches/patch_qa153.py`, all default off)

1. **Section 20 `R153_CASE_LOWER_LATE`.** Zero tokens, about 10 lines, no effect before the late start. CPU checks:
   - off == f7b stream (bef586a1...) over 1,200 batches;
   - on == f7b through batch 1,000 and different after;
   - late composition: the share of capital first characters after `\nAnswer: ` in the late mixed sessions, at p = 0.5 vs 0.75.
2. **Item 1 (env only),** under the rule in section 3. CPU checks: stream hash, and late composition with qamc ≤ 3.5% and a
   total late reformatted share ≤ 15.5%.
3. **Section 21 `R153_YN_LONG`, if time allows.** If not, choose **item 4 `R153_LEXSEL_LATE`** instead, as the only
   change with +0.005-or-more upside, on your explicit decision, because its sign at four hours is unproven. For item 4, CPU checks:
   - stream unchanged before the late start;
   - late keep rate ~0.42;
   - capped lanes' late shares unchanged;
   - loader time per batch in the late phase.

**Expected value of the stack {1, 2, 3}:**

| | Range |
|---|---|
| ΔCORE | +0.001 to +0.003 |
| ΔBPB | +0.0002 to +0.0004 |
| Δcomposite | −0.001 to −0.004 |

This is not +0.01. Reaching the third-place composite needs a BPB step, the late selection bet paying off, or both.
