# Missed naturally keyed MC items: measurement and extension (153-qapack, )

CPU only (native venv, no torch import, nice 10, 16 workers). Source copied as text from
`autoresearch/runs/153-qapack-152/train.py` (`_MC`, `_MC_OPT`, `_QLABEL`, `_MC_NEGATED`, `_MC_FIGURE`, `_MC_ALLOPT`,
`_MCL_NUMBERED`, `_DUMP`/`_dump`, `mc_items`, `_mcl_bundle`'s label/distinct check). Config reproduced: CLEAN, MC_FORMS,
MC_NO_NEGATED, MC_LETTERSESS, MC_ALLROT.

**Sample:** every row group of shards 00000-00019 and 06480-06499 (40 shards, all permitted training shards):
**3,383,296 documents**, all of them read (kept and dropped alike, because mc_items runs on both). Rates below are per 100k docs.

## 1. Current yield

| stage | items | per 100k docs |
|---|---:|---:|
| docs passing the gate ("nswer"/"Ans", not `_dump`, no \x00/\x01) | 1,896,404 docs | 56,051 |
| raw `_MC` matches | 3,960 | 117.0 |
| after MC_NO_NEGATED (-2,196) | 1,764 | 52.1 |
| after CLEAN stem/option filters (-188) | 1,576 | 46.6 |
| after key-in-options (-8) | 1,568 | 46.3 |
| after the `_MCL_NUMBERED` skip (-11) | 1,557 | 46.0 |
| after `_mcl_bundle` label-order/distinct check (-20) | **1,537** | **45.4** |
| documents with >= 1 accepted item | 811 | 24.0 |

The negation filter removes 55% of raw matches. **Bug found in the current path:** 22 of the 1,537 accepted items (1.4%)
are multi-answer questions ("(Select all that apply)" stems or keys like "Answer: A, B, C"); the item gets the first
letter as the single key, which is wrong. mc_ext.py has the filter (`_MULTI_STEM`, `_MULTI_KEY`); I recommend porting it
into mc_items.

## 2-3. Candidate formats: yield and judged precision

New items = matches whose option block does not overlap any raw `_MC` match (accepted or rejected), after the same filters
plus the multi-answer filter. First column is from the first pass (`measure.py`, `full.json`/`full_all.json`); the final
column is `mc_ext.py` itself run over the whole sample (`verify.py` -> `verify.json`), with the extra precision filters
added after judging.

| format | new items (pass 1) | per 100k | judged precision | decision | final mc_ext items |
|---|---:|---:|---|---|---:|
| question line not ending in ? or : (`q_any_ending`) | 1,553 | 45.9 | 39/40 + 27/29 = 66/69 (96%) | ACCEPT | 1,546 |
| options "A:" (`opt_colon`) | 20 | 0.59 | 20/20 | ACCEPT | 20 |
| options 121-400 chars (`opt_long`) | 18 | 0.53 | 17/18 (94%); the miss is fixed by a filter | ACCEPT | 17 |
| "Correct answer: B" / "correct option: b" (`ans_lower_correct`) | 4 | 0.12 | 4/4; final 9/9 keyed by document (one source key looks wrong) | ACCEPT | 9 |
| "Answer: Option B" (`ans_option`) | 10 | 0.30 | 10/10 | ACCEPT | 10 |
| "The correct answer is B" in line (`ans_sentence`) | 18 | 0.53 | keys 18/18, but clean text 15/18 (83%): duplicate stem, ad copy, circuit-figure stem | DROP | - |
| answer as exact option text (`ans_text`) | 21 | 0.62 | about 19/21 (90%). One quiz doc has questions with another question's options; the yield sits in 6 docs | DROP (borderline) | - |
| "Answer" 4-15 lines after the options (`ans_far_4to15`) | 4 | 0.12 | <= 2/4. Keys belong to other questions or different text | DROP | - |
| inline options "(A) x (B) y ..." (`opt_inline`) | 6 | 0.18 | 4/6. Truncated stems ("L of NH3 ...?"), "code given below" | DROP | - |
| markdown/dash keys ("**Answer:** B", "Answer - B") | 3 | 0.09 | 3 items, too few to judge | DROP | - |
| options separated by blank lines | 0 | 0 | - | none found | - |
| "Answer: (B)", "Ans. B", "Answer: B) text", "(a)" labels | already matched by `_MC` (`\(?`, `[.)]`, `\b`) | | | | |

**Accepted total (final mc_ext.py): 1,602 items = 47.35 per 100k docs, in 1,265 documents (37.4 per 100k): +104% over
the current 1,537.** The most likely blend precision is about 96%: q_any_ending is 96% of the added items, and the small
formats were all keyed correctly.

The gain is almost all `q_any_ending`. Before tag stripping, 34 of the 40 judged samples ended in an instruction tag:
synthetic "Question: ... (Multiple Choice)" / "(Choose one)" / "(This is a multi-choice question)" blocks appended to web
documents, with "Answer: C) text" right after. The rest are sentence-completion stems ("Torsion is denoted by ______",
"A radiation shield should") from Sanfoundry-style banks and test banks. The same synthetic family has 1,399 multi-answer
matches ("(Select all that apply)"), which are rejected.

Precision failures seen (the extra filters in mc_ext.py target them):
- options that are sub-questions ("(a) Name two industries ...?"): fixed by skipping >= 2 options ending in "?"
- stem starting "Ans." (an answer's feature list read as options): fixed by skipping stems starting Ans/Answer
- "Answer: C) <text of another option>": skipped when the written text is another option's text
- not fixed, and also present in current items: figure/table-dependent stems without figure words ("BCN will lie in the
  region", "Which brewery produced the least in 2004?"); a stray "Solution" suffix on the last option; numbered labels left in
  stems ("Question 10 Let ...", "Q19. ...") because `_QLABEL` only strips an unnumbered "Q:"/"Question:".

## Sample excerpts (accepted formats)

```
[q_any_ending] Question: What does Richie Trimble do for a living? (This is a multiple-choice question)
A) Professional cyclist / B) Engineer / C) Thrill-seeking cycling fanatic / D) Teacher
Answer: C) Thrill-seeking cycling fanatic      -> stem tag stripped, key C
[q_any_ending] 6. Losses between the floors of the building can be determined using ________
a) Internal dimensions / b) Material used to create antenna / c) External dimension / d) Line of sight path View Answer
Answer: c                                        -> "View Answer" stripped, key C
[q_any_ending] 24) The 26,000 year cycle that changes the poles and equinoxes is called
A) a retrograde loop. ... C) precession. ... Answer: C
[opt_colon]    Which of the following is incorrect about protists?  A: They have cell walls containing peptidoglycan ... Answer: A
[ans_option]   Q4. The molecular geometry of PCl3 is:  A. Trigonal Planar B. Pyramidal ...  Answer: Option B)
[ans_lower_correct] Which of the following cannot be the probability of an event?  a) 2/3 b) -1.5 c) 15% d) 0.7  Correct answer: b
```

Full judged lists: `samples_q_any.txt` (40), `samples_small.txt` (all matches of the small formats), plus `verify.json`
(60 hash-chosen final items, 30 of them judged: 28/30) and `lower.json` (all 19 final ans_option/ans_lower items).

## 4. mc_ext.py

`/mnt/frontier-data/frontier-tmp/153-qapack/mc-agent/mc_ext.py` (md5 at writing 1080bca37aa9c90d528e495880e35110). It needs
only stdlib `re` + `hashlib` and is deterministic.
- `mc_extra_matches(doc) -> [(question, [(letter, text)...], key)]`: letters are A.. in order, 3-5 options, key in A-E.
  `mc_extra_named(doc)` also returns the format name. `item_digest(item)` gives a stable identity.
- It uses the same gate as mc_items (nswer/Ans, `_dump`, \x00/\x01). Dedupe: it skips any match whose option block overlaps a
  raw `_MC` match (one the current path accepted or rejected) or an earlier extension match.
- Filters: the CLEAN ones verbatim (negation, View/Show/Hide Answer strip, `_QLABEL`, stem >= 25 characters starting upper-case,
  `_MC_FIGURE`, no `\s[a-e][.)]\s` inside options), the `_MCL_NUMBERED` gap skip, labels in order with one letter case,
  distinct texts, and the new multi-answer, Ans-stem, question-options and key-text-contradiction skips. A lower-case key letter
  is accepted only after lower-case option labels.
- The caller still owns bundling. For example, `_mcl_bundle` drops one option of a five-option item. Rotation of "Both (a) and (b)"
  style options is not blocked by `_MCL_LETTERREF`; that affects the current items too.
- Integration sketch, after the `_MC` loop in mc_items:
  `for q, o, a in mc_extra_matches(doc): bundle = _mcl_bundle(q, [(k, v) for k, v in o], a)`, with the same `_stat`/append.
- Not covered: two relaxations at once (for example a no-"?" stem with "A:" options), multi-line stems (only the last line is the
  question line), and answer-key tables at the end of a document ("1-B 2-C"). I did not measure these.

## Files and what ran

Everything is under `/mnt/frontier-data/frontier-tmp/153-qapack/mc-agent/`. `measure.py` holds the verbatim current extractor
and the 11 candidate formats; `measure_all.py` is the same with full sampling of the small formats. `verify.py` runs mc_ext over
the sample and recomputes the current counts, which came out identical to pass 1. `unit.py` holds synthetic cases and
`lower_scan.py` collects the key-form items. Raw outputs are in `*.json` and `*.log`. Shard 00000 alone gave 28 current items
(1-shard test, `test.json`). The yields come from a 40-shard sample, not from all 6,500 shards. Everything ran on CPU; nothing
touched the device or the repo.
