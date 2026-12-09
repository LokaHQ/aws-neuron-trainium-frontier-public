# Run 148 CORE specialist: RESULT (core-agent, , finished ~)

Scope: CORE of the best submission sub-411229e3 = run 119 `full-14400-fp8x2ng-01` (official CORE 0.353620 / BPB 0.708085;
local 0.352222 / 0.711528) and compliant levers for the 148 probe. **CPU only; no device job was run.** The existing
per-example traces of this exact checkpoint (`/mnt/frontier-data/autodata-analysis/traces/fp8x2ng_4h`, 91,037 items)
reproduce its `core.json` exactly (max |acc diff| = 0.0 on all 22 tasks), so a re-trace would have measured nothing new.

## Bottom line

- **Recommended for the probe and the 4 h run: two env changes, no source patch** (base train.py 83ee874d unchanged):
  R2 = BVALID off, R1 = mcspan on at a 1% cap. Expected **+0.0027 CORE** (80% range about -0.002 to +0.007 for one
  official run), BPB about neutral (-0.0001 to +0.0002). Composite about -0.0037.
- **The 1800 s probe cannot show either CORE effect.** None of the 9 probe trace sets shows CSQA content signal or a
  BVALID prior shift, including the two probes that had mcspan. The probe is a BPB/safety check only, and the verdict
  needs 4 h traces (thresholds below).
- **Lanes cannot close the gap to shiv (+0.033).** The large-task headroom seen anywhere in our 21 local 4 h runs is
  about +0.013 CORE in total. The knowledge-type tasks are flat (0.377-0.389) over BPB 0.7115-0.7196. The rest of the
  gap is model-side capability (cross-run slope: -0.01 BPB is worth about +0.004 CORE, r = -0.46).

## 1. Per-task table: fp8x2ng-01 vs the best of our 21 local 4 h runs (`scratch/ptable.md`, `scratch/full4h.json`)

| task | N | fp8x2ng-01 centered | binomial sd | sd across 6 lane 4h runs | best 4h (run) | gap x 1/22 (CORE) |
|---|---|---|---|---|---|---|
| copa | 100 | 0.340 | 0.094 | 0.049 | 0.460 (119/maxcore05-) | +0.0055 |
| agi_eval_lsat_ar | 230 | 0.049 | 0.035 | 0.035 | 0.141 (103/01) | +0.0042 |
| winograd | 273 | 0.399 | 0.055 | 0.034 | 0.480 (94-/01) | +0.0037 |
| coqa | 7983 | 0.296 | 0.005 | 0.057 | 0.352 (106/01) | +0.0026 |
| piqa | 1838 | 0.496 | 0.020 | 0.014 | 0.540 (119/maxcore04-) | +0.0020 |
| arc_easy | 2376 | 0.595 | 0.013 | 0.009 | 0.636 (87-/01) | +0.0018 |
| commonsense_qa | 1221 | 0.258 | 0.018 | 0.049 | 0.292 (119/d22x-04-01) | +0.0015 |
| bigbench_repeat_copy_logic | 32 | 0.031 | 0.031 | 0.026 | 0.062 (97-/01) | +0.0014 |
| bigbench_qa_wikidata | 20321 | 0.548 | 0.003 | 0.009 | 0.577 (119/d22x-04-01) | +0.0013 |
| arc_challenge | 1172 | 0.192 | 0.019 | 0.009 | 0.220 (103/01) | +0.0012 |
| bigbench_operators | 210 | 0.186 | 0.027 | 0.006 | 0.210 (96-/01) | +0.0011 |
| bigbench_cs_algorithms | 1320 | 0.436 | 0.014 | 0.028 | 0.452 (92-/01) | +0.0008 |
| jeopardy | 2117 | 0.213 | 0.009 | 0.011 | 0.223 (119/d22x-04-01) | +0.0005 |
| openbook_qa | 500 | 0.205 | 0.029 | 0.014 | 0.216 (99-/01) | +0.0005 |
| lambada_openai | 5153 | 0.480 | 0.007 | 0.005 | 0.489 (103/01) | +0.0004 |
| bigbench_language_identification | 10000 | 0.183 | 0.005 | 0.003 | 0.192 (97-/01) | +0.0004 |
| winogrande | 1267 | 0.171 | 0.028 | 0.005 | 0.178 (106/01) | +0.0003 |
| hellaswag_zeroshot | 10042 | 0.454 | 0.007 | 0.005 | 0.457 (119/d22x-04-01) | +0.0002 |
| bigbench_dyck_languages | 1000 | 0.986 | 0.004 | 0.303 | 0.986 (119/fp8x2ng-01) | +0.0000 |
| boolq | 3270 | 0.180 | 0.021 | 0.074 | 0.180 (119/fp8x2ng-01) | +0.0000 |
| hellaswag | 10042 | 0.468 | 0.007 | 0.009 | 0.468 (119/fp8x2ng-01) | +0.0000 |
| squad | 10570 | 0.583 | 0.005 | 0.064 | 0.583 (119/fp8x2ng-01) | +0.0000 |
sum of per-task gaps (CORE): 0.0293
CORE values, lane runs: [0.3165, 0.3438, 0.3429, 0.3522, 0.334, 0.3017]

How to read it:

- About 0.016 of the +0.029 sum is "max of noise" on tasks with ≤ 300 items: copa, lsat, winograd, repeat_copy,
  operators.
- The real large-task headroom is coqa +0.0026, piqa +0.0020, arc_e +0.0018, csqa +0.0015, wikidata +0.0013 and
  arc_c +0.0012. That totals about 0.01, and most of it is in non-lane or 19-block runs (an architecture or lane
  trade-off, not a free lever).

**Noise, measured:**

- **Retrains of the same source** (local vs official): the CORE difference is -0.0025 (run 103), -0.0090 (maxcore02),
  -0.0022 (maxcore04) and +0.0014 (fp8x2ng). Single-run CORE sd is about 0.003-0.005.
- **Official one-constant variants** of maxcore02 (128/129/130) span 0.302-0.310.
- **Seed pair at 1800 s** (gpt55-step105 vs seed43): 0.0193 apart. Probe CORE is not usable for decisions below about
  0.02.
- **Per-task binomial sd** is in the table. The sd across the 6 lane runs is much larger for squad, boolq, coqa, csqa
  and dyck, because the lanes move them.

## 2. Failure modes on fp8x2ng-01 (exact counts from the traces; scripts in scratch/)

| task | items | failure mode | count / rate | lever? |
|---|---|---|---|---|
| commonsense_qa (letter MC) | 1221 | Shot-letter copying: P(pick X \| X answered in 0,1,2,3,≥4 shots) = .01/.07/.18/.29/.52. On the 77 items whose gold letter never appears in the shots, 4 are right (0.052). Weak content→letter pointer: equal-shot-count pairwise .625 (523 pairs) vs d22x .723; debiased .364 vs d22x .522 | raw .406 | **R1** |
| bigbench_cs_algorithms | 1320 | Valid/Invalid verdict follows the shots' Valid share. P(V)=.247; P(V\|valid) .264 vs P(V\|invalid) .234 (disc +.030). 549/1000 correct, below always-Invalid (568). Runs without BVALID: P(V) .05-.10, 567-572 correct. LCS 26/320 | 549/1000 | **R2** |
| coqa | 7983 | Yes/no golds (1475): 793 right, as good as any run. Non-yes/no (6508): "content" (wrong span) 3144 is the loss vs run103 (rate .474 vs .435); later-token 558, case 423, article 397 dropped + 321 added. Uniform across gold lengths, so not an answer-length/ANS_TRIM effect | ok 2359 | no (mixedqa trade vs squad/boolq) |
| squad | 10570 | content 3011; article added 552, dropped 238+158; later-token 363 | ok 6163 (best of all runs) | no (article rate = CORE-stat target) |
| bigbench_qa_wikidata | 20321 | content 8153 (default-answer relations such as "English" or religion swing between runs: a prior lottery); article added 882 | ok 11142 | no |
| jeopardy | 2117 | content 1114; article 152+117; case 123 | ok 450 | no |
| lambada_openai | 5153 | content 2436; article added 235 | ok 2472 | no (LM) |
| bigbench_language_identification | 10000 | raw .257 = chance for 4 options (debiased .255); obscure languages | — | no |
| agi_eval_lsat_ar | 230 | chance (debiased .28); score is a letter-prior lottery | — | no |
| boolq | 3270 | raw .688, debiased .674: best of all runs (ceiling) | — | no |
| bigbench_dyck_languages | 1000 | 986/1000 | saturated | keep the bracket lanes |
| operators / repeat_copy | 210 / 32 | need computed answers | 39 / 1 | not allowed |

**Hypotheses tested and rejected** (no lever):

- **Answer-length bias** in coqa/squad/jeopardy/wikidata/lambada: accuracy vs gold length moves in parallel across runs.
- **QA lanes causing a copy-from-question bias** on ARC/OBQA, which share the "\nAnswer: " delimiter: P(pick the
  max-overlap option) is .53/.52/.46 in fp8, the same as run103 within noise.
- **Option-length bias** on ARC/OBQA/hellaswag/piqa: none.
- **Train/eval cropping mismatch:** none. Training is a contiguous stream at SEQ_LEN 1024 with mid-document row starts,
  matching CORE's left crop.

## 3. Ranked levers (expected CORE gain per BPB cost)

| # | lever | evidence | ΔCORE expected (range) | ΔBPB | put in probe? |
|---|---|---|---|---|---|
| R2 | BVALID + BVALID_MID off | At 4 h, the 5 runs with BVALID average 0.411 cs_alg, the 2 without 0.450. P(V) .25-.32 vs .05-.10. Bracket completions byte-identical without it (audit) | +0.0007 (0 to +0.0010) | about -0.0001 (relaid share 5.74% → 4.95%) | **yes** |
| R1 | mcspan at 1% (same-document cloze, letter sessions, i.i.d. letters) | The only 4 h run with mcspan (d22x) has CSQA content signal (equal-count .723, debiased .522) that no other 4 h run has (.505-.625 / .26-.36). The 22-block architecture alone is ruled out (fp8 is 22-block). Confounded with d22x's other lanes, so P(causal) ≈ 0.5-0.6 | +0.002 (≈0 to +0.005; CSQA +0.03 to +0.12 centered) | +0.0001 to +0.0002 (relaid +0.38 pts vs R2 alone; net 5.33% < control 5.74%) | **yes** |
| R3 | DROPPED_BYTE 128→255 (more far-end QA supply) | Mixed: helps squad/boolq, hurts coqa/wikidata | -0.002 to +0.002 | ~0 | no |
| R4 | validity lane rebuilt against shot-copying (patch) | 30-minute discrimination (d22x probe +0.306, 645/1000) vanished at 4 h in every variant | low P; +0.005 if it works | ~0 | no (replaces R2 only in a 4 h slot) |
| — | letter-prior or article-rate shaping, yes/no sessions, convqa (d22x coqa .150), causal, BVALID_MIX/GARBLE/FORMS | harmful at 4 h, or CORE-statistic tuning | — | — | no |
| — | LR or schedule (SCALAR_LR ×0.5, MATRIX_LR ×0.75, wd, floor) | Official CORE deltas -0.0055 to +0.003, all within the 0.004 run noise; they are BPB levers | 0 | BPB lever | (BPB agents) |

## 4. Exact switches for the probe and the 14400 s run

Apply to `base/best-stack.env` (all other lines unchanged; the source stays train.py 83ee874d or the integrated file
with the same lane code):

```
R119_BVALID='0'
R119_BVALID_MID='0'
R119_TASKMIX_KINDS='yesno,mc,shortqa,extqa,qa2,arith,mcspan'
R119_LANE_CAPS='mixedqa:0.035,arith:0.002,qa2long:0,mcspan:0.01'
```

Notes on the switches:

- mcspan needs `R119_MC_LETTERSESS=1`, which is already set (it raises ValueError otherwise).
- `R119_MC_LETTER_IID=1` stays: i.i.d. letters are truthful, and d22x's balanced sessions produced an anti-copy bias
  instead.
- The explicit `'0'` values work: the source tests `== "1"`, and no check requires BVALID in this configuration.
- Written as the files `cfg_C_nobvalid_mcspan.env` (sha256 c4e5ce47…), `cfg_B_nobvalid.env` (R2 only) and
  `cfg_A_control.env`. These use the old deletion form; the audit is identical either way.

### CPU checks (done on train_base.py = base/train.py sha256 83ee874ddb926bba93d6cce970d8398113ca8db9761e7a88e43e5dad4a8dfda5)

`check_lanes.sh` / `audit148.py` (adapted from run 119's `audit_first_shards.py`: same extractors, same 13-gram CORE
overlap). Document level on 96 shards (0-47, 6452-6499); stream level on 60 rank-0 batches of the configuration's own
packer:

| check | A control | B no-BVALID | C no-BVALID + mcspan |
|---|---|---|---|
| train shards only / rows (16,1024) | ok / ok | ok / ok | ok / ok |
| bracket-completion items (sha) | 938 (cb6772ec…) | 938 (cb6772ec…) **identical** | 938 (cb6772ec…) **identical** |
| validity items | 1070 | 0 | 0 |
| mcspan items / session share (cap 0.01) | — | — | 3493 / **0.00971** |
| other lane shares (extqa/mc/mixedqa/shortqa/arith) | .00464/.00168/.01785/.00055/.00022 | same | same |
| stream relaid token share | 5.736% | 4.952% | 5.328% |
| CORE 13-gram overlap (items) | qa2: 2 | qa2: 2 | qa2: 2, **mcspan: 0** |
| CORE-specific strings ("Choices:", lang-id/LSAT/cs_alg prompt phrases…) | 0 | 0 | 0 |

**Wide audit, config C, 465 shards (0-364, 6400-6499), 476,160 documents (`audit-wide-C.json`):**

- mcspan produced 16,548 items with labels `Question:`, `A.`-`D.` and `Answer:` only, and no "Choices:".
- 1 of the 16,548 shares 13-grams with CORE. It is a Wikipedia sentence in shard 6414 ("The wheel and axle consists of
  a wheel attached to a smaller axle so that these two parts rotate…") that also occurs in a BoolQ passage (line 330). Its document is already trained on as ordinary text; mcspan only re-lays it. The rate (0.006%) is the same order as
  the submitted qa2 lane's (13 of 544,226; Wikipedia/textbook passages).
- The pre-existing lanes also contain 2 natural "Choices:" strings (qa2) and 2 "Ending:" strings (extqa).

**Compliance:**

- All lane text is permitted shard text (shards 00000-06499) with fixed labels, a masked span and the document's own
  spans as distractors. The answer letter is the position our code placed the span at; no generated or computed text,
  no CORE content.
- mcspan is marked "NEW CONSTRUCTION … to be double-checked before submission" in the source. This audit closes its
  open 13-gram item with the result above. Whether the single natural-text coincidence is acceptable is the collaborator's call,
  as for the existing qa2 overlaps.
- I do **not** recommend filtering lane items by CORE n-grams: that would bring CORE content into the training
  pipeline.

**Re-check on the integrated train.py** (after the hm8/ngram edits), about 45 s of CPU, never opens the device:

```
AUDIT_TRAIN_PY=/path/to/integrated/train.py AUDIT_OUT=/tmp/x.json \
  /mnt/frontier-data/frontier-tmp/148-agents/core/check_lanes.sh /mnt/frontier-data/frontier-tmp/148-agents/core/cfg_C_nobvalid_mcspan.env 60
```

Expect the same numbers as column C: bracket-pairs sha `cb6772ec…` (the same as control A), mcspan ≈ 0.0097, relaid ≈ 5.33%, mcspan
overlap 0. The status reads "failed" only because of the pre-existing qa2 overlap.

### Predeclared readouts

**1800 s probe (safety only):**

- val BPB ≤ the matched control + 0.0008 (expected −0.0001 to +0.0002);
- no NaN, rc 0;
- the rank-0 lane log shows mcspan near 1%, and no BVALID items;
- probe CORE is not a decision variable (seed noise 0.019).

**14400 s run (the verdict):**

1. Run CORE traces on the checkpoint:
   `run_traces148.sh NAME <out>/final.pt [<out>/source/inference.py]`. It follows the device protocol: flock, fuser
   and `pgrep -x torchrun` guards, coordination lines, a 45-min cap, ~15 min.
2. Read the metrics with `python3 trace_metrics.py core/traces/NAME`. Reference values are in
   `trace_metrics_reference.txt`.

R1/R2 pass criteria:

- **R1:** CSQA equal-count pairwise ≥ 0.68 and debiased ≥ 0.45, with raw CSQA ≥ 0.406.
- **R2:** cs_alg P(V) ≤ 0.15 and validity ≥ 560/1000.
- **No regressions:** Dyck ≥ 0.97; large-task mean ≥ 0.375 (fp8 0.3782); ARC/OBQA within 2 sd.
- **Headline:** CORE is judged against 0.3522 ± 0.004 (local), so a single run cannot confirm a +0.003 gain from the
  headline number alone.

## 5. Files (all in /mnt/frontier-data/frontier-tmp/148-agents/core/)

- `RESULT.md`, `STATUS.md`
- `cfg_{A_control,B_nobvalid,C_nobvalid_mcspan}.env`
- `audit148.py`, `check_lanes.sh`
- `audit-cfg_*.json` (+ `.log`), `audit-wide-C.json`
- `trace_metrics.py`, `trace_metrics_reference.txt`, `run_traces148.sh`
- `train_base.py` (a copy of base, 83ee874d)
- `scratch/`: analysis scripts (`table.py`, `ptable.py`/`ptable.md`, `coqa*.py`, `yn.py`, `lid.py`, `arc.py`,
  `arcov.py`, `csqa.py`, `csqa_probe.py`, `csa.py`, `fm.py`), `full4h.json`, `know_vs_bpb.txt`, `tr.pkl`

sha256:
    ac95a6b5c1ad1ee82ed9b39d398c0e359228b436e2ed618ee59d8c45becf7bbd  audit148.py
    8b0fa18704493bf5219b854f73133933884f0e053a43b475d202c8f2bddb705e  check_lanes.sh
    e3a80d508be5f3c1bfde6ab3329bfd4c8d444bf004a912bd3a1917c11fb94ee8  trace_metrics.py
    a502c76e568538fa73e60676872e2c895a0e15efe3d6af0a2bb77e69a6eb115e  run_traces148.sh
    44f3abaecb47cf10c801431b8e723c264559dfcc1a063a99fd8069d9d39660c5  cfg_A_control.env
    ea8699acce6fb86dc05b4439c76c8e2f59bef1a0eb1b6b43c1f5c0b4e392c9ed  cfg_B_nobvalid.env
    c4e5ce47a373028704da098c3467f43537d38bc5e4fb50b0d4ce03f02d6e6688  cfg_C_nobvalid_mcspan.env
    83ee874ddb926bba93d6cce970d8398113ca8db9761e7a88e43e5dad4a8dfda5  train_base.py
    781913418deb740f3ba074e1fbbf70e27f35ea05c4746bc7aa344ca295a894a9  audit-cfg_A_control.json
    c2565bc5448ff55de751eaf4e3be3fa622bedb21b959036beda068a8a1c641e7  audit-cfg_B_nobvalid.json
    9219dba91f853e7ab7100e2b07eb475bc0913bbe50b3be41942712d18ac4ed86  audit-cfg_C_nobvalid_mcspan.json
    8d0175acd037d6795f35ee6fe3aa8c9b72231393334524dd10afee35ed6b342b  audit-wide-C.json
