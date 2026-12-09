# Run 158: run 157's layouts with ordinary LM loss only

## Idea

Run 157 (native answer ranking + answer-entry weighting + layouts) damaged language modelling: probe 04 val_bpb
0.926866 and CORE 0.125551 vs q2's 0.799543 / 0.252075. Plain-LM loss was +0.47 above q2 after its auxiliary phase
ended. The layouts were a small share of tokens; the objective changes are the likely cause. Run 158 keeps only the
layouts, with ordinary LM loss, to test whether they help CORE.

## Changes (`support/make_layouts_only.py`, from run 157 train.py e8202ff1; source 41a1589d)

- **Kept:**
  - Native banks, the text and mapped-letter answer views, and native demonstrations.
  - Intact conversational QA and native prefix completion.
  - Global dedup, conflict rejection, single-rank ownership and presentation caps.
  - The 0.20..end window and the MC/LM/entry/LM cadence of which updates carry one layout row.
  - The f5ssafe2 base, with the fixed rolling freeze (section 28b).
  - Run 157's q2-matched probe timing: R154_END_MARGIN 40, R154_SAFETY 1.3, R154_VCAP 1.0. Planned stop ~1,634 s,
    as q2's ~1,636 s.
- **Removed:**
  - The ranking term, the positive-answer and entry loss weights, and the signed head-loss/kernel path and parity.
  - The per-update gloo all_reduce and the blocking metadata/coefficient copies to the device.
  - The genuine wrong-option row: an MC update now shows only the correct-answer presentation.
- The finish check warns instead of refusing. The organizer `prepare.py check` passes; `verify_prepared.py` passes.

## Decision rule (predeclared)

Compare with q2 (`153-qapack-152/out/probe/probe-1800-q2-01`: 0.799543 / 0.252075, 2,020 updates). The layouts help
iff CORE >= 0.256 with val_bpb <= 0.802. Single manual probe; no queue, four-hour run or submission without an explicit
order.

## Results

`out/probe/probe-1800-layouts-only-01` (source 41a1589d; time withheld Z, Claude session 89da461a):

- **Run:**
  - ~1,930 updates at 0.82-0.87 s per update (q2: 2,020 at 0.80 s); run 157's per-update overhead is gone.
  - Banks: mc 9,013 / qa 1,047,652 unique, 0 conflicts. Layout updates per rank: 248 MC, 174 QA, 175 word.
  - Rolling freeze on schedule, 1,322-1,574 s, no degrade. Late EMA: 18 samples. final.pt 210,716,918,147 B, no wait. Charged time 1,655.6 s.
- **Loss:**
  - Up to update 399 identical to run 157 and to the f5 recipe.
  - From the window: 0.003-0.006 below the f5 recipe, +0.006..+0.03 vs q2, level with q2 at 1,600-1,800.
- **val_bpb 0.803535 (q2 0.799543: +0.0040). CORE 0.235332 (q2 0.252075: −0.0168).**
  - Gains: commonsense_qa +0.068 (centered), coqa +0.027, qa_wikidata +0.023, winograd +0.015, arc_easy +0.007.
  - Losses: dyck −0.252 (0.645 vs 0.897; −0.0115 CORE alone), operators −0.062, boolq −0.062, cs_algorithms −0.022,
    winogrande −0.019, piqa −0.018, lambada −0.013.
  - Groups vs q2: K10 −0.0025, RC3 −0.0018, F4 −0.0096, T5 −0.0029.
- **Decision (predeclared rule CORE >= 0.256 and val_bpb <= 0.802): FAIL.** The layouts are not added to the run 159
  packages.
  - The layouts help the tasks they mirror (MC letters/CSQA, conversational QA/CoQA).
  - The comparison mixes the layouts with the f5-vs-q2 recipe difference, the earlier table freeze and ~90 fewer
    updates. No matched f5-recipe probe CORE exists, so attribution is open.
  - Dyck alone is about two thirds of the CORE deficit and is volatile in probes (0.79-0.90 elsewhere).
