# Run 153 QA packing: failure mechanisms in existing CORE traces (CPU only)

Research helper, date withheld. I used stdlib python3 only. I did not touch the device, import torch or the repo modules, or edit
the repo. Scripts: `an.py` (all sections) and `extra.py` (pairwise and confusion counts). Outputs: `r148.out` and
`{m04_4h,m05_4h,d22x_4h,fp8x2ng_4h,run103_4h}.out/.extra`. Main trace: r148_4h (CORE 0.3459). "Replicates" means the same
sign on the five older 4 h traces. SE = binomial sqrt(p(1-p)/n).

**Shot reproduction is verified.** The scorer shuffles each task's data with `random.Random(1337)`. For item idx it draws
shots with `random.Random(1234+idx).sample([i != idx], k)`. MC prompts are `query + delim + choices[gold] + "\n\n"`
repeated over the shots, then `query + delim + choice`. The delimiter defaults to " " and is "\nAnswer: " for ARC, BoolQ
and PIQA. Each option is scored by its **mean per-token loss** (argmin). Inputs are cropped to the last 1024 tokens. Check: the reconstructed prompt's character count correlates with the trace's context_tokens at r = 0.94-0.98 (CSQA,
ARC-e, HellaSwag, PIQA). With a wrong shot seed the correlation falls to 0.02-0.11. **Every BoolQ context is cropped at
1024 tokens** (3269/3270), so only the last ~4 shots are visible. The last shot is always visible.

## Bottom line
- **CSQA (0.410) is mostly letter-frequency copying, not content.**
  - The model picks a letter almost only if that letter appears in the shots. P(pick) is 0.022 when the letter appears
    in 0 shots and 0.669 at 5+ shots; the gold rates are 0.186 and 0.352.
  - Accuracy is 0.741 when the gold letter has the most shots and 0.288 otherwise. It is 0.052 when the gold letter
    appears in no shot.
  - The coupling flips sign between runs: d22x anti-copies and has the best CSQA (0.433, content win-rate 0.723). This
    looks learned from sequence statistics, so packing can plausibly move it.
- **BoolQ copies the previous answer.** r148: accuracy 0.769 when gold equals the previous shot's gold, 0.579 when it
  differs. The same gap appears on 4 of 5 older runs; d22x shows the reverse.
  - The eval itself has no previous-answer correlation (P(gold == prev) = 0.531, base 0.53), so this coupling is pure
    loss.
  - Post-hoc debiasing does not recover accuracy (0.672). The prior has to change in training.
- **SQuAD and CoQA errors are span-boundary and casing errors at the first token** (86-88% of errors are at position 0).
  - SQuAD: 20% of position-0 errors start with a function word that the gold omits ("the" ×382).
  - CoQA (0-shot): 448 items (5.6% of the task) fail only because the model capitalizes a lowercase gold. This
    replicates on all runs (322-398 items).
- **ARC-Challenge and OBQA have a lexical-association bias that no run changes**: the model picks the option that shares
  the most words with the question 3× more often than that option is gold. Letter packing will not fix it.

## Q1 commonsense_qa (4 options A-D; gold distribution A .196, B .209, C .403, D .192)
| metric | r148_4h | replication (m04 / m05 / d22x / fp8x2ng / run103) |
|---|---|---|
| accuracy | 0.410±0.014 (n=1221) | .375 / .364 / .433 / .406 / .266 |
| predicted A/B/C/D | .126/.150/**.583**/.141 | priors differ wildly: m05 D=.04, d22x C=.11, run103 A=.03 |
| P(pred = last shot's letter) vs independence base | **0.424±0.014** vs 0.316 (P(gold = last) 0.276) | .277/.148/.147/.320/.130 (copying only in r148, fp8x2ng; others anti-copy) |
| acc, gold = last vs ≠ last | 0.626±0.026 (n=337) vs 0.327±0.016 (n=884) | d22x .285 vs .490; run103 .110 vs .326 |
| P(pred = shot-majority letter) vs P(gold = maj) (n=988 unique majority) | **0.602±0.016** vs 0.332 | .386/.243/.073/.531/.224 |
| acc, gold = maj vs ≠ maj | 0.741±0.024 (n=328) vs 0.258±0.017 (n=660) | |
| P(pick letter \| shot count 0,1,2,3,4,5+) | .022/.059/.150/.285/.467/.669 (gold .186/.203/.237/.258/.286/.352) | |
| acc when gold letter is in no shot | 0.052±0.025 (n=77) | .221/.364/**.818**/.052/.260 |
| errors that pick the last-shot letter | 307/721 (0.43); fixing all would give 0.661 (upper bound) | |
| content signal: gold beats a wrong option with equal shot count (chance .5) | 0.641±0.021 (n=523) | .618/.572/**.723**/.625/.505 |
| debiased acc (subtract each letter's mean loss) / conditional on last letter | 0.347 / 0.335 | d22x .522/.514; others .33-.37 |
| mean (wrong − gold) loss: wrong letter = last vs other | −0.047 vs +1.075 | |
- **Reading.**
  - In r148 the "last letter" option beats gold on average.
  - Subtracting a per-letter prior does not help r148 (0.347 < 0.410), because the prior is per item (shot counts), not
    per letter.
  - The ranking carries content beyond the prior (equal-count win rate 0.64), but less than d22x has (0.72).

## Q2 content-continuation MC (scored by mean per-token loss)
| metric | arc_easy | arc_challenge | openbook_qa (0-shot) |
|---|---|---|---|
| acc r148 (n) | 0.675±0.010 (2376) | 0.393±0.014 (1172) | 0.412±0.022 (500) |
| shortest option chosen vs gold-shortest | .246 vs .232 | .209 vs .186 | **.195 vs .130** |
| longest chosen vs gold-longest | .265 vs .268 | .299 vs .280 | .370 vs .419 |
| max-question-overlap option chosen vs is gold | .367 vs .385 (n=226) | **.369 vs .107** (n=206) | **.388 vs .122** (n=49) |
| P(pick max-overlap \| gold is not max-overlap) | .230±.036 | .353±.035 | .419±.075 |
| most-common-words option chosen vs is gold | .345 vs .312 (n=2012) | **.382 vs .232** (n=944) | **.358 vs .220** (n=327) |
| errors where the chosen option has commoner words than gold | .542±.018 | **.616±.018** | **.609±.028** |
| errors where the chosen option is shorter than gold | .427 | .440 | .520 |
| answer-position prior | flat | flat | flat |
- **Replication.** All five older 4 h runs reproduce this. ARC-C overlap pick rate is .31-.38 against gold .107;
  common-words pick rate is .37-.39 against .232.
- **Reading.** These are content-association errors, not format errors. The model prefers generic or high-frequency
  words and question echoes. Mean-per-token scoring gives at most a small short-option bias (OBQA).

## Q3 boolq (10-shot, cropped to the last ~4 shots)
| metric | r148 | m04 / m05 / d22x / fp8x2ng / run103 |
|---|---|---|
| acc | 0.680±0.008 (n=3270) | .683/.680/.609/.688/.634 |
| P(pred yes) vs P(gold yes) .622 | 0.647 | .736/.726/**.371**/.593/.741 |
| P(pred = prev shot's gold) vs independence base | 0.606 vs 0.535 | .661/.600/.433/.590/.702 |
| acc gold = prev vs ≠ prev | **0.769±.010 (1735) vs 0.579±.013 (1535)** | .824/.524; .764/.584; **.539/.687**; .762/.605; .816/.428 |
| worst cell: prev = yes, gold = no | acc 0.472 (P(yes) .528, n=761) | m04 .305, run103 .216 |
| acc by passage-length quartile | .694/.687/.682/.655 | |
| P(pred yes) by passage quartile | .729/.718/.640/**.500** (long passages → "no") | m04 .80→.67, similar |
| debiased acc (per-option mean / conditional on prev) | 0.672 / 0.672 | |
- Errors concentrate mildly on the longest passages (−0.04). The dominant structure is the previous-answer coupling: a
  0.19 accuracy gap, larger than the yes/no prior.

## Q4 squad (10-shot) and coqa (0-shot) — greedy token match against the gold
| metric | squad r148 | coqa r148 | replication |
|---|---|---|---|
| acc | 0.586±.005 (10570) | 0.305±.005 (7983) | squad .48-.58; coqa .15-.33 |
| gold is an exact substring of the context | 1.000 | 0.736 (acc .372 vs ~.12 when it is not) | |
| errors with first wrong token at position 0 | **.871** (n=4379) | **.860** (n=5548) | .85-.88 on all runs |
| later errors only at the last gold token | .450 (n=567) | .503 (n=778) | |
| position 0: pred starts with a function word that the gold omits | **.198** ("the" 382, "a" 119, "in" 98) | .098 | squad .09-.27 |
| position 0: starts one word early / skips into the span | .144 / .130 | .051 / .068 | |
| position 0: case-only error | .014 | **.111 (448 pred capitalized vs 83 lower)** | coqa pred-upper 322-398 on every run |
| acc by gold tokens 1→6+ | .668→.473 | .459→.133 | |
| coqa yes/no/unknown golds (19.3%) | | acc .503; gold no → "yes" 287/682 (.42), gold yes → "no" 187/790 (.24) | yes bias on all runs |
| coqa span golds | | acc .258; only 3.3% of span errors say yes/no | |
- "Too long" cannot be observed: the predictions are teacher-forced to gold length. The last-token errors (45-50% of
  later errors, partly newline or punctuation) are the nearest proxy.

## Q5 other tasks (r148)
- HellaSwag 0.597 and PIQA 0.752: no length bias (HellaSwag longest chosen .218 vs gold .239).
- Winogrande: 0.575.
- Dyck: 0.960 (40 errors). 20% of errors emit "\n\n" or text before the closers are finished, which fits a
  QA-style end-of-answer habit, but n is small.
- Accuracy falls with the number of closers (.992/.963/.918). No clear QA-format damage.

## The three most actionable packing changes
1. **Make letter sessions letter-independent and count-balanced (CSQA).**
   - In mined MC sessions, permute the options of each item so that the gold letter is iid uniform. It must not match
     the previous item's letter more often than 1/k.
   - Within each session of ~10 items, balance the letter counts and include sessions where gold uses a letter that
     appears in none of the other items' golds.
   - Evidence: P(pick) climbs from .02 to .67 as a letter's shot count rises; accuracy is .052 when the gold letter is
     in no shot; the last-letter option beats gold by 0.05 nats; the coupling sign varies across runs, and the
     non-copying d22x has the best content signal (0.72).
   - Expected: CSQA +0.02 to +0.05 accuracy (ΔCORE +0.001 to +0.003). Risk: losing the "C is common" prior that
     currently pays (gold C .403).
2. **Decorrelate consecutive yes/no answers and match the base rate (BoolQ).**
   - Order the mined yes/no items so that P(gold = previous gold) equals the marginal (≈ .53 at 62% yes). Do not run
     same-answer streaks or alternate.
   - Keep the session yes share near 60-65% and include long-passage "yes" items.
   - Evidence: 0.19 accuracy gap by previous answer; the prev = yes, gold = no cell is at .47; the gap reverses in
     d22x; debiasing cannot fix it after training.
   - Expected: +0.01 to +0.03 accuracy, which is ΔCORE +0.001 to +0.004 because BoolQ has a 0.62 baseline.
3. **Use exact minimal spans with source casing after "Answer: " (SQuAD and CoQA).**
   - Answers must be verbatim substrings of the passage with no leading article or preposition, in their original case
     (lowercase unless the source capitalizes them).
   - Include 0-shot CoQA-style lowercase answers and yes/no answers ("no" ≥ 40% of yes/no items).
   - Evidence: 86-88% of errors are at the first token; 20% of SQuAD position-0 errors are a leading "the/a/in"; 448
     CoQA items (5.6%) fail only on capitalization (on every run); CoQA answers "yes" to 42% of "no" golds.
   - Expected: CoQA +0.02 to +0.04, SQuAD +0.01 to +0.02 (ΔCORE about +0.001 to +0.003).
- **Not addressable by packing:** the ARC-C and OBQA lexical-association bias (stable across all runs).
