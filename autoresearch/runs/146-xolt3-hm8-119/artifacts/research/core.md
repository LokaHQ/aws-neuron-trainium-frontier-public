# CORE headroom from data lanes: run 119 after full-14400-fp8x2ng-01

Analysis only, on the CPU. Nothing touched the device; no existing file was changed. Scratch scripts and outputs are in
`/mnt/frontier-data/autodata-analysis/research-20261031/scratch/` (`table.py`, `ptable.py`, `tr.py` / `traces.pkl`,
`mc.py`, `mcp.py`, `lm.py`, `coqa2.py`, `coqacase.py`, `csa.py`, `slope.py`, and in `h/` `exposure.py` / `exposure.json`,
`bdiv.py` / `bdiv.log`, `mcsupply.py`). Sources: the `core.json` files of the seven 4 h runs (run 103, package-02, maxcore-02/04/05, d22x, fp8x2ng); the per-item
traces of six 4 h checkpoints (`traces/{run103_4h,pkg4h,m02_4h,m04_4h,m05_4h,d22x_4h}`; fp8x2ng has no traces); probe
traces; and a CPU run of the lane code in `taskmix/train_fp8n.py` (06efdf34). That code was executed through `ast`, never
imported, on real shard text under the `common=` line of `gen_run.sh`.

## TL;DR

- **The lanes are close to exhausted.** The fp8x2ng 4 h run's lead over maxcore-04 is mostly Dyck (+0.091 centered, about
  +0.004 CORE). Its mean over the 14 large, low-noise tasks is only +0.003 above maxcore-04 (0.3782 vs 0.3750). Even the
  best mix of every per-task maximum seen at 4 h is worth only about +0.01 CORE. The gap to shiv (+0.035) cannot be closed
  with lanes. The knowledge-type tasks did not move as BPB went from 0.7196 to 0.7115, so the fp8 tables and the n-gram
  BPB gain did not reach CORE.
- **Two solid lane changes, plus one diagnostic step to run first.** Together they are worth about +0.002 to +0.007 CORE. That is at or below the noise of a single 4 h run (CORE standard deviation about 0.006), so judge them by the per-task
  trace metrics given below, not by the headline CORE.
  - **R0 (diagnostic, no training):** run CORE traces on the fp8x2ng-01 checkpoint, and CORE plus traces on the
    existing `ablate/ckpt/fp8x2ng_ngram_off.pt`. This decides R1 and tells whether the n-gram store costs CORE.
  - **R1:** bring back `mcspan`, the only scalable source of letter-answer multiple choice.
  - **R2:** drop `R119_BVALID`. The Valid/Invalid lane never taught any discrimination at 4 h, and it raises the "Valid"
    prior on a task that the always-"Invalid" answer wins.
- New trace findings:
  - **cs_algorithms:** in all six traced 4 h models the Valid/Invalid verdict follows the share of "Valid" answers in
    the 10 shots, not the sequence.
  - **CSQA:** content discrimination with the letter bias removed jumped only in d22x at 4 h (0.52 against 0.26-0.34 in
    every other run). d22x is the only 4 h run with mcspan. Thirty-minute probes cannot show this skill: every probe sits
    at 0.24-0.28.

## 1. Where the headroom is (fp8x2ng-01 4 h: CORE 0.352222, BPB 0.711528)

How to read the table:

- **sd** is the binomial standard deviation of the centered score, (acc(1-acc)/N)^0.5 / (1 - baseline). One task moves
  CORE by centered / 22.
- **best 4 h** is the best of the seven 4 h runs.
- Failure modes come from the six traced 4 h checkpoints.
- **Debiased** means the per-position mean loss subtracted before the argmin, which uses no gold labels.

| task | N | centered | sd | best 4 h | failure mode (evidence) | lane-addressable? |
|---|---|---|---|---|---|---|
| hellaswag (10-shot) | 10042 | 0.468 | 0.007 | 0.468 | LM / knowledge; debiased = raw in every run | no |
| hellaswag_zeroshot | 10042 | 0.454 | 0.007 | 0.457 d22x | LM | no |
| bigbench_qa_wikidata | 20321 | 0.548 | 0.003 | 0.577 d22x | knowledge, first token. fp8 is the **lowest of 7 runs** (z ≈ 7 vs d22x). Errors are content 37-39%, an added "the" 4-5.5% | diagnose (R0): n-gram store or mixedqa supply |
| squad | 10570 | 0.583 | 0.005 | 0.583 | content 28%. Article errors (added or dropped) sum to 8.5-10% in **every** run; lanes only move the balance | no (fixing the article rate would be CORE-statistic tuning) |
| coqa | 7983 | 0.296 | 0.005 | 0.332 run103 | Lanes cost about 0.03 against run 103, the same at every number of earlier turns (not a collapse). Case-following is at its ceiling: the models follow the history's case about 85% of the time, the golds about 81%. On yes/no golds exact 0.47 vs case-insensitive 0.65, which is gold inconsistency | weak (mixedqa trade-off, see §3) |
| boolq (base 0.62) | 3270 | 0.180 | 0.021 | 0.180 | fp8's raw acc 0.688 is above the best debiased acc of any traced run (≤ 0.664): **at its comprehension ceiling**. Prior-following helps here | no; any prior change is a risk |
| commonsense_qa (letter MC) | 1221 | 0.258 | 0.018 + prior lottery | 0.292 d22x | letter prior plus content→letter pointer. Debiased acc: run103 .333, pkg .257, m02 .305, m04 .337, m05 .335, **d22x .522**; probes all .24-.28 | **yes (R1)** |
| agi_eval_lsat_ar (letter MC) | 230 | 0.049 | 0.035 + lottery | 0.141 run103 | no content signal (debiased .17-.29, around chance); the score is the letter-prior lottery | no |
| bigbench_language_identification (letter MC, base 0.091) | 10000 | 0.183 | 0.005 | 0.186 | no content signal (debiased .253-.259 = chance in every run) | no |
| bigbench_cs_algorithms | 1320 | 0.436 | 0.014 | 0.452 run103 | Valid/Invalid (1000 items): P(say Valid) is set by the shots' Valid share; discrimination ≤ 0.10 in all six models. LCS (320): 20-31 right, would need computed answers | **R2** (drop), R4 (speculative redesign) |
| bigbench_dyck_languages | 1000 | 0.986 | 0.004 | 0.986 | saturated | keep the lanes as they are |
| jeopardy | 2117 | 0.213 | 0.009 | 0.223 d22x | knowledge; article errors about 15%, the same sum in every run | no |
| lambada_openai | 5153 | 0.480 | 0.007 | 0.489 run103 | LM; the lanes cost about 0.01 | no |
| arc_easy / arc_challenge | 2376 / 1172 | 0.595 / 0.192 | 0.013 / 0.019 | 0.613 / 0.220 run103 | knowledge, no position bias | no |
| piqa | 1838 | 0.496 | 0.020 | 0.540 m04 | LM; the d22 runs (0.505, 0.496) sit below the 19-layer runs (0.509-0.540): an architecture question, not lanes | no |
| openbook_qa / winogrande / winograd / copa | 500 / 1267 / 273 / 100 | 0.205 / 0.171 / 0.399 / 0.340 | 0.029 / 0.028 / 0.055 / 0.094 | — | knowledge / LM; copa and winograd are pure noise | no |
| operators / repeat_copy_logic | 210 / 32 | 0.186 / 0.031 | 0.027 / 0.031 | — | computation; the answers would be computed text (not allowed) | no |

**Noise.** The binomial CORE standard deviation is 0.0062. Most of it comes from copa (0.0043), winograd, lsat,
repeat_copy, openbook and operators. The letter-prior lotteries in lsat and csqa add about ±0.003. Treat single-run
differences below about 0.01 CORE as noise (run 138's note says 0.012). Better 4 h metrics:

- the mean centered score over the 14 large tasks (hellaswag ×2, wikidata, ARC ×2, piqa, lambada, winogrande, squad,
  coqa, jeopardy, lang_id, boolq, cs_alg);
- CSQA debiased accuracy;
- cs_alg discrimination, P(Valid|valid) − P(Valid|invalid), whose sd is about 0.03.

**Large-task mean:** run103 0.3677, pkg 0.3614, m02 0.3710, m04 0.3750, m05 0.3712, d22x 0.3495, fp8 **0.3782**.

**Knowledge-type mean** (hellaswag ×2, lambada, ARC ×2, piqa, obqa, winogrande, jeopardy, wikidata): it is flat at
0.377-0.388 across BPB 0.7196 → 0.7115, and run 103 is the highest at 0.3881. The lanes cost the knowledge tasks about
0.006 on average, about −0.0027 CORE.

## 2. Findings behind the recommendations

**A. cs_algorithms: the verdict is copied from the shots.** I rebuilt the few-shot draws: the trace `idx` maps to the
`Random(1337)`-shuffled data, and the shots are `Random(1234+idx).sample(...)`. Then I computed P(predict Valid)
against the Valid share among the validity shots, in bins of 0.25.5.75 and 1:

| run | BVALID lane | P(V\|valid) − P(V\|invalid) | P(V) by shot Valid-share 0 / .25 / .5 / .75 | cs_alg centered |
|---|---|---|---|---|
| run103 | none | +0.037 | 0.00 / 0.02 / 0.09 / 0.37 | 0.452 |
| pkg | none | +0.011 | 0.00 / 0.00 / 0.02 / 0.24 | 0.449 |
| m02 | BVALID | +0.097 | 0.06 / 0.41 / 0.87 / 0.98 | 0.417 |
| m04 | BVALID+MID | +0.070 | 0.00 / 0.06 / 0.37 / 0.88 | 0.439 |
| m05 | +MULTI/GARBLE/FORMS | +0.092 | 0.00 / 0.02 / 0.38 / 0.84 | 0.392 |
| d22x | +MIX | +0.026 | 0.18 / 0.78 / 0.98 / 1.00 | 0.371 |
| fp8 (no traces) | BVALID+MID | ? | ? | 0.436 |

A sequence that starts with ")" is called Valid as often as a balanced one, so the content plays almost no part. With no
discrimination, the best policy is "Invalid" (568 of 1000), which is what the runs without BVALID drift to. The lane's
only measurable effect at 4 h is a higher Valid prior. The five runs with BVALID average 0.411; the two without average
0.450.

CPU check of the lane under the gains env (12 shards, 10,904 items):

- 90% of the items are distinct, so memorising the pool is not the explanation.
- 79% of the sequences are 21 brackets or longer.
- **0 Invalid items start with a closer**, while 35% of CORE's Invalid items do.
- Every Invalid item is a near-miss sibling of a Valid item packed into the same 16-item document.

d22x had rotation Invalids (BVALID_MIX) and still did not discriminate at 4 h. The 30-minute discrimination (0.31 in the
d22x probe) disappeared at 4 h.

**B. CSQA: the content→letter pointer is real but appeared in only one 4 h run.** d22x_4h debiased 0.522, against
0.257-0.337 for the five other 4 h runs and 0.24-0.28 for every 30-minute probe. ARC, OBQA and PIQA did not move, so
this is not general knowledge: it is the letter-answer format skill.

d22x is the only 4 h run with `mcspan`. On the CPU the gains env emits letter-MC at **0.12%** of kept characters (18
letter answers per 4,000 stream docs plus 64,000 far-end docs); adding mcspan at its 1% cap makes it **~1.1%**, with 5.5×
the letter answers. d22x is also the only traced 4 h run on the 22-block architecture, so the attribution is confounded;
R0 settles it.

Natural keyed MC is scarce: 590 letter-keyed items per 510k documents (shards 300-305), and almost no text-keyed ones. More natural supply is not available, so mcspan is the only scalable source.

**C. Lane exposure (gains env, fraction of kept characters):**

- mixedqa 2.37% (supply-limited: a cap of 0.07 instead of 0.035 gives the same 2.37%);
- validity items 0.52%;
- bracket completion 0.43%;
- extqa 0.34%;
- mc 0.12%;
- shortqa 0.06%;
- arith 0.03%.

The total is about 3.9%. **Freeing budget is not a real lever**: the largest removable lane (validity) is worth at most
about −0.0002 BPB.

**D. BoolQ, CoQA, articles.**

- BoolQ is at its comprehension ceiling, and following the shot prior helps BoolQ (whose base rate is 62% "yes"), so
  label-prior changes trade BoolQ against cs_alg.
- CoQA case errors cannot be removed: the gold case disagrees with the history about 19% of the time.
- Article errors (SQuAD 8.5%, Jeopardy 15%, CoQA 11%, wikidata 4.7%) keep a constant sum across runs. The only lever
  left is the article rate itself, and moving it toward CORE's gold rate would be tuning to a CORE statistic, so it is
  excluded.

## 3. Ranked recommendations

### R0. Diagnostic: trace and score the existing fp8 checkpoints (device, about 35 min in total; no training)

**What:**

- `traces4h.sh`-style CORE traces on `out/full/full-14400-fp8x2ng-01/final.pt`.
- CORE plus traces on `/mnt/frontier-data/autodata-analysis/ablate/ckpt/fp8x2ng_ngram_off.pt`. Its BPB is already
  measured: 0.712663, against 0.711528 with the store.

Run it only once the current ablation job is finished, and only on the collaborator's go.

**Decision rules:**

1. If fp8's CSQA debiased accuracy is ≥ 0.48, the architecture or the existing letter sessions already provide the skill. R1's expected gain drops to about 0; run it only as a cheap add-on.
2. If it is ≤ 0.40, mcspan is the likely cause and R1 is worth its full range.
3. If wikidata and jeopardy rise by ≥ 0.015 / 0.01 with the store off, the n-gram store costs CORE. The break-even is a
   0.0008 CORE loss against its −0.0011 BPB (board fit composite ≈ 0.974·BPB − 1.367·CORE). Then the store's design,
   not the lanes, is the next item.
4. Record fp8's cs_alg discrimination and P(V) by shot share. This is the baseline for R2 and R4.

### R1. Re-enable `mcspan`: same-document-distractor cloze MC through the existing letter sessions

**Rationale:** finding B. The run has almost no letter-answer MC exposure (0.12% of characters), and mcspan multiplies it
about 8× using a generic construction:

- a masked span after its 1-3 preceding sentences;
- four options, all spans of the same document (the masked span plus three of the same type);
- the fixed labels `Question:` / `A.`-`D.` / `Answer:`;
- the answer letter is the position where our code put the document's own span, just like the option rotation AWS
  already approved.

It carries no CORE wording: no "Choices:" and no instruction sentence.

**Expected gain:**

- CSQA +0.03 to +0.11 centered (CORE +0.001 to +0.005) if R0 shows that fp8 lacks the skill; about 0 otherwise.
- LSAT and lang_id about 0 (no content signal).
- d22x also had the lowest OBQA (0.179). That is within noise (sd 0.029), but watch it.

**BPB risk:** low, about 1% of characters (d22x's BPB 0.7157 was not hurt; its losses came from other lanes).

**Switches** (code already in `taskmix/train_fp8n.py`: `mcspan_items` at L17163, sessions `_mc_letter_sessions` L17084,
`MCSPAN_EVERY` L16457):

- `R119_TASKMIX_KINDS=yesno,mc,shortqa,extqa,qa2,arith,mcspan`
- append `,mcspan:0.01` to `R119_LANE_CAPS`

Nothing else changes; `R119_MC_LETTERSESS=1` and `R119_MC_LETTER_IID=1` are already in `common=`.

**Compliance flag (needs the collaborator's OK):** mcspan is marked "NEW CONSTRUCTION ... to be double-checked before submission",
and its 13-gram audit is still open (1 raw item in 1,137 overlapped; it looked like encyclopedic web text). Close that
audit with the existing first-shards audit before any submission. It is not CORE-derived: its content is shard text,
and choosing it from CORE scores is an allowed design selection.

**Verification:** a 30-minute probe **cannot** show the CSQA effect (every probe sits at debiased 0.24-0.28). Use it as a
safety check only:

- BPB within +0.0005 of the control;
- no NaN;
- an `mcspan` lane share of about 1% in the rank-0 exposure log.

The verdict comes at 4 h from traces: CSQA debiased ≥ 0.45 and raw CSQA not below fp8's 0.406, with ARC, OBQA and
large-task mean unchanged.

### R2. Drop the Valid/Invalid bracket lane (`R119_BVALID=1` → off)

**Rationale:** finding A. In five of five 4 h runs BVALID produced no usable discrimination (≤ 0.10) and only raised
P(say Valid), on a task where "Invalid" is the better answer when there is no discrimination. The two runs without
BVALID score 0.449-0.452; fp8 scores 0.436, maxcore-04 (the same BVALID+MID setup) 0.439. Bracket completion (the source
of Dyck) is a separate path and is not affected: the hash extension stays because `BRACKET_FULL=1`, so the cuts are
unchanged.

**Expected gain:** cs_alg +0.00 to +0.03 centered (CORE +0.000 to +0.0015; point estimate about +0.0006). It frees 0.52% of
characters for natural text (BPB about −0.0001). It cannot affect other tasks except through label priors.

**Switch:** remove `R119_BVALID=1` and `R119_BVALID_MID=1` from `common=` in `gen_run.sh`. The consumer at L17739 is
gated on `BVALID`.

**Verification:**

- 30 minutes: Dyck no worse than −0.02 (the probe Dyck sd is about 0.01-0.02); BPB at least as good.
- 4 h: cs_alg P(say Valid) ≤ 0.15 overall and centered ≥ 0.445.

R2 and R4 are alternatives: pick one.

### R3. (Optional, low confidence) more far-end supply for the QA and yes/no kinds

Raise `R119_TASKMIX_DROPPED_BYTE` from 128 to 255. Today only half of the far-end documents are read for yes/no and
question items, and mixedqa is supply-limited at 2.37% of characters (the 0.035 cap never binds). That would roughly
double the far-end QA supply, up to the cap.

**Mixed evidence:**

- From package to maxcore-02, mixedqa brought SQuAD +0.143 and BoolQ +0.078.
- The same step cost CoQA −0.023.
- The runs with the larger mixedqa supply have wikidata 0.548-0.564 against 0.570-0.577.

**Expected gain:** −0.002 to +0.002 CORE. I do **not** recommend it before R0's wikidata answer. If tried, judge it on
SQuAD and BoolQ against CoQA and wikidata, which are all low-noise.

### R4. (Speculative; only instead of R2, in a 4 h slot that tests other things anyway) a validity lane built against shot-copying

`R119_BVALID_SEPARATE=1` already exists (lanes4; run only in the 30-minute d22z probe, never at 4 h). Add a
small patch:

- verdicts i.i.d. 50/50 per item inside a document (drop the surplus, as `MC_LETTER_IID` and `YESNO_SESS_IID` do), so
  the earlier labels in a document carry no information;
- one Invalid in three made by rotating the document's own sequence to start at one of its own closers (the logic of
  `_bvalid_mix`'s rotation branch, without MIX's short sub-sequences, which hurt at 4 h).

**Where:**

- `bracket_pairs` L15720 (choice of Invalid variant);
- `_bv_separate` L15794;
- the consumer L17739 (an i.i.d. label plan per 16-item document).

It is generic: reordering and filtering of the document's own brackets.

**Expected gain:** P(success) is low. Four earlier variants failed at 4 h, and 30-minute discrimination does not carry
over to 4 h. Gain +0.005 to +0.015 CORE if it works, and down to −0.001 if it does not.

**Verification only at 4 h:** discrimination ≥ 0.25, and P(V) no longer increasing with the shots' Valid share.

### Not recommended or dropped

- **Article- or case-rate targets for SQuAD, Jeopardy or CoQA, and BoolQ yes-rate targets:** they are tuning to CORE
  answer statistics. **Dropped.**
- **Letter-share or letter-prior shaping for LSAT and lang_id:** there is no content signal to unlock (debiased accuracy
  is at chance).
- **Yes/no sessions (`YESNO_SESS*`), `convqa`, `ANS_LOWERFIRST`, `CAUSAL`, `REPEAT_WIDE`, the `BVALID_MIX` / `GARBLE` /
  `FORMS` family:** harmful or neutral at 4 h (already off in `common=`). Keep them off.
- **Raising the `mixedqa` cap:** it does not bind, so it does nothing.
- **Cutting the bracket-completion share:** Dyck is 0.986 and the saving is at most 0.4% of characters.
- **Operators and LCS lanes:** the answers would have to be computed, which is not allowed.

### Lanes that look neutral or harmful now (for freeing budget)

- **Harmful:** `BVALID` (+`BVALID_MID`), about −0.01 to −0.04 centered on cs_alg at 4 h → R2.
- **Neutral, tiny:**
  - `arith` (0.03% of characters; operators flat at 0.18-0.20 in all seven runs);
  - `shortqa` (0.06%). Removing them changes nothing measurable; leave them.
- **Keep:**
  - `mixedqa` (SQuAD and BoolQ; it costs CoQA about 0.02-0.03 and wikidata about 0.01, but the net is strongly
    positive);
  - bracket completion: FULL, TRAIL, NEST;
  - the ANS_* answer forms;
  - `MC_LETTERSESS` / `ALLROT` / `LETTER_IID`.

## 4. Compliance flags on existing lanes (awareness, no change proposed)

- **`ANS_SPAN=2` / `ANS_SPAN_KEEP=112`** (masking a leading article in a hash share of answers). Its rationale cites the
  first-token statistics of SQuAD and CoQA golds. Choosing the value by comparing CORE scores is allowed, but if any value
  was picked to *match* a CORE answer-distribution rate, it should be re-justified as a score comparison. The text itself
  is shard text with masking.
- **mcspan** (R1): its audit is still open, as noted above.
- **`YESNO_LOWER` / `ANS_CASE=2`:** lower-casing to the scorer's token form. AWS green-lit this on date withheld (per the collaborator).

## 5. Suggested order

1. R0, as soon as the device is idle and the collaborator agrees.
2. If R0 says so, a single 30-minute safety probe of R1+R2 together. Their effects are on separate tasks and readable
   per task (CSQA debiased, cs_alg P(V)).
3. Only on the collaborator's explicit order, a 4 h run of that stack, then traces.

Expect +0.002 to +0.007 CORE in total, not a jump to 0.38. Larger gains need the model or BPB side: the knowledge-type
tasks have been flat for every lane and memory change so far.

## 6. R0 results: fp8x2ng-01 4 h traces, store on and off (added , after the diagnostic ran)

Sources:

- `traces/fp8x2ng_4h` (official, store on) and `traces/fp8x2ng_4h_ngoff` (`ngram.weights=-1e4`), compared with the six
  earlier 4 h trace sets.
- Scripts: `scratch/tr2.py`, `mc_f.py`, `csa_f.py`, `copy_f.py`, `deb2.py`, `lm_f.py`, `wcopy.py`, and `traces2.pkl`.
- The store-on traces reproduce `core.json` exactly (CORE 0.352222).

### 6.1 CSQA content discrimination → R1 goes ahead at full range

Debiased CSQA accuracy with two gold-free calibrations: the per-position mean loss (§1), and a shot-aware one (mean loss
per letter × that letter's count in the shots × whether it was the last shot's answer). "Pairwise" is the share of
(gold, wrong) option pairs where the gold has the lower letter-adjusted loss.

| run | raw | debiased (position) | debiased (shot-aware) | pairwise |
|---|---|---|---|---|
| run103 / pkg / m02 / m04 / m05 | .266-.375 | .257-.337 | .260-.347 | .523-.584 |
| d22x | .433 | **.522** | **.555** | **.715** |
| fp8x2ng | .406 | **.364** | **.407** | **.622** |

**Decision:** fp8 is at or below the 0.40 threshold on both calibrations, so **R1 (mcspan) stays at its full range**,
+0.03 to +0.11 CSQA centered (+0.001 to +0.005 CORE).

**What fp8 rules out:** fp8 also uses the 22-block architecture, so the architecture alone is not the cause. Two
candidates remain, and only these two lanes in d22x touch letter-answer MC:

- `mcspan` (about 8× the letter-MC exposure);
- d22x's balanced, non-i.i.d. letter sessions (fp8 has `MC_LETTER_IID`).

R1 as written (mcspan with the i.i.d. letters kept) tests the first.

**New finding: fp8 has a strong letter-copy bias.** P(pick X | X answered in 0, 1, 2, 3, ≥4 of the shots) is
0.01 / 0.07 / 0.18 / 0.29 / 0.52; for d22x it is 0.52 / 0.39 / 0.28 / 0.17 / 0.08 (anti-copy), for m04 0.14 → 0.37.

- On the 77 items whose gold letter never appears in the shots: fp8 0.052, d22x 0.818, m04 0.221.
- LSAT shows the same copying in fp8 and d22x.
- The shot-aware calibration does **not** raise fp8 (0.406 → 0.407), so removing this bias alone gains nothing; the
  lever is a stronger content→letter pointer (R1).
- I do not recommend switching `MC_LETTER_IID` back off: anti-copy is a bias too.

### 6.2 n-gram store: zero CORE effect

- Store on vs off: **0 of 91,037 decisions change**.
  - In MC tasks no argmin changes. The mean |Δloss| is 1e-4 on hellaswag (max 1.33 on a few items with long exact
    matches), 2e-7 on CSQA and BoolQ.
  - In LM tasks 1 prediction changes (a SQuAD item; wrong either way).
- Per-task centered on − off = 0.0000 everywhere: wikidata, jeopardy, squad, coqa, lambada, all of them.
- The store is therefore a pure BPB gain (−0.0011); the break-even (a 0.0008 CORE loss) is never approached. **Keep it.**
- There is nothing to apply differently for CORE: the store almost never fires on CORE prompts. A task-dependent
  application would not be allowed anyway.

**fp8's wikidata drop is not the store.** Per relation, the swings sit in a few default-answer relations, so this is a
prior lottery, not knowledge. Do not chase wikidata deltas between runs (targeting a default answer would be CORE-stat
tuning).

| relation (items) | accuracy across the 7 runs | fp8 | d22x |
|---|---|---|---|
| gold "English" (1,719) | 0.638-0.873 | 0.638 | 0.873 |
| native language (1,271) | 0.711-0.835 | 0.711 | 0.835 |
| religion (951) | 0.436-0.620 | 0.444 | — |
| "is located in" (640) | 0.42-0.58 | — | — |

Country-of-citizenship (3,621 items) is fp8's best at 0.672. Copying a shot's answer is the same in every run: 5-8% of
wrong predictions copy one.

### 6.3 cs_algorithms → R2 still holds

| | fp8x2ng |
|---|---|
| P(V\|valid) / P(V\|invalid) | 0.264 / 0.234 (discrimination +0.030) |
| P(V) for closer-start sequences | 0.33 (higher than for valid ones) |
| P(V) by shot Valid-share 0 / .25 / .5 / .75 / 1 | 0.00 / 0.07 / 0.28 / 0.60 / 1.00 |
| LCS | 26/320 |

The verdict again follows the shots. The validity half is 549/1000 correct, against 568 for always-Invalid. Dropping
BVALID is worth about +0.014 centered (+0.0007 CORE) if the prior returns to the run103/pkg level (P(V) 0.05-0.12).

### 6.4 Other notes against the six earlier traces

- **BoolQ:** fp8 has the best debiased accuracy of all seven runs (0.674; raw 0.688, picks "yes" 0.59). The copy effect
  is mild (0.37 → 0.53).
- **SQuAD:** article errors split 0.037 dropped / 0.052 added, total 0.09 as in every run.
- **CoQA:** errors look like m04's (pronoun 0.055, article 0.058/0.040).
- **Jeopardy:** case errors are up slightly (0.058 vs 0.039-0.046).

## 7. Other CORE levers beyond lanes (the collaborator's question): none at ≥ +0.005 holds up

**(a) Scoring and inference side**

- The scorer (`core_eval/evaluator.py`, read-only) ranks MC options by **mean** token loss and scores LM tasks by
  teacher-forced exact match. Prompts are left-cropped to the model's `max_seq_len`, which the organizer fixes at 1,024.
- The fp8 traces show **99.5-100% of SQuAD, BoolQ and lang-ID prompts cropped**: only the last few shots survive and the
  window starts mid-shot. This is the same for every team, and the length cannot be changed.
- The n-gram store does not act on CORE (§6.2). The trailing-space delimiters are handled by the common-prefix back-off.
- No compliant, task-agnostic inference change was found. **Rejected.**

**(b) Length-normalisation and tokenisation quirks**

- The mean-loss normalisation already fits our models best (§2 of the earlier traces: per-token α = 0 is best on ARC,
  OBQA and hellaswag).
- No leading-space or punctuation quirk.
- First-token errors are article and case coin flips with constant sums; fixing them would mean targeting CORE gold
  rates.
- Garbled multi-token predictions ("Napoleaparte") are just first-token errors under teacher forcing. **Rejected.**

**(c) Training side**

- **Optimizer and schedule:** the four official optimizer-shape variants moved CORE by −0.0055 to +0.003 against their
  baselines:
  - wd ×0.5: 0.3050 vs 0.3076;
  - matrix LR ×0.75: 0.3105;
  - LR floor 0: 0.3021;
  - optstack: 0.3380 vs 0.3416. All within noise; no CORE lever.
- **Quality selection and filters:** heuristic filters (runs 63, 71, 72, 114) and lexsel lost officially or on BPB.
- **Curriculum (lanes only late in the run):** no 4 h evidence. With the lanes at about 3.9% of characters, it could
  change only lane effects. Untested and unranked.
- **Document-structure diversity:** natural Q/A, lists and lettered MC are already harvested, and the natural supply is
  the limit (590 keyed MC items per 510k documents).

**(d) Model side**

- The knowledge-type mean is flat at 0.377-0.388 across all seven 4 h runs, including fp8's 2× fp8 host tables and the
  store.
- The table and store gains are BPB-only: the composite still rewards them, but they do not lift CORE.
- The tables cannot be ablated after training (tables and store off gives BPB 0.857), and no run varied their placement,
  so there is no data on placement.
- Wikidata deltas are a prior lottery (§6.2), not a knowledge signal.

**Bottom line:**

- The only item with an upper end at or above +0.005 CORE is still R1 (mcspan, +0.001 to +0.005).
- R2 adds about +0.0007.
- Everything else either has no lever or would need CORE statistics.

Beyond that, CORE has to come from general capability (more effective training and parameters, as the leaders have), not
from data layout or scoring.
