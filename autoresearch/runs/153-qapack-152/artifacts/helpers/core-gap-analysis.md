# CORE gap analysis: f2 four-hour (CORE 0.3586) vs the >= 0.38 field (, CPU only)

Analysis only: no device work, no training, no scoring. Inputs: the `core.json` / `status.json` of all 23 four-hour runs
(`runs/*/out/full/*/`), the 1,800 s probes of runs 146-153, the env files (`119-autodata-103/artifacts/sources/fp8x2ng-01.env`,
`148-best-147/out/full/full-14400-best-a-full-01/full.env`, `153-qapack-152/support/f2-4h.env`), the f2 package
`artifacts/submission-f2-20261102-01/train.py`, the lead's paired four-hour traces `artifacts/traces-f2-vs-r148-4h-dyck-wino.txt`,
run 146's `artifacts/research/core.md`, and the run-148 agent's lane audit (`/mnt/frontier-data/frontier-tmp/148-agents/core/RESULT.md`). Line numbers refer to `153-qapack-152/train.py` as it is now (sha256 497674dc…, modified time withheld; f2 ran on 8f6af37b, about
24 lines earlier at these places). Function names are given too, since the line numbers move.

## Numbers first

| | value |
|---|---|
| f2 local val_bpb / CORE | 0.695879 / 0.358563 |
| f2 estimated official (run 119's local-to-official offsets −0.0034 BPB, +0.0014 CORE) | ~0.6925 / ~0.360 |
| Field at >= 0.378 CORE | shiv 0.6829 / 0.3870, Bagers 0.6790 / 0.3789, Next Token 0.6825 / 0.3785 |
| Contrast | Them Bones 0.6694 / 0.3469: best BPB, yet CORE is 0.03-0.04 below the leaders |
| CORE trend over all 23 four-hour runs | CORE = 1.812 − 2.098·BPB (r² 0.48, se 0.020; Dyck's 0.1 → 0.98 lane jump inflates the slope) |
| Same trend with Dyck removed | 1.221 − 1.296·BPB (r² 0.66, se 0.008) |
| Pre-lanes runs only (82-115, n = 15) | 1.236 − 1.313·BPB (se 0.008) |
| Lane-era runs (119 maxcore04/05, d22x, fp8x2ng, 148, f2; n = 6) | 0.787 − 0.621·BPB (se 0.007) |
| f2 against the all-run trend | +0.0066 above it, so the recipe already beats the BPB-only expectation |
| CORE value of one BPB step of −0.010 to −0.014 (f2 → leaders' BPB) | +0.006 to +0.009 (lane-era slope); +0.013 to +0.018 (pre-lanes slope) |
| Knowledge-10 mean (HellaSwag ×2, LAMBADA, ARC ×2, PIQA, OBQA, Winogrande, Jeopardy, wikidata) | Flat at 0.378-0.392 for every run with BPB 0.696-0.725; f2 0.392 is the best on record |
| f2 if Dyck were at run 119's 0.986 | local CORE 0.3653; official ~0.3667; composite ~0.0519 under the date withheld fit: 4th, ahead of Them Bones (0.0564) |
| Official CORE needed for 3rd place at official BPB 0.6925 | ~0.3856 |

**Reading.** At BPB 0.6925 our own trend predicts official CORE 0.357-0.364, and f2 sits at the top of that range. The
gap of 0.019-0.027 to the three leaders splits roughly in half:
- **BPB/model quality: ~0.006-0.015.** The leaders have 0.010-0.014 better BPB.
- **Recipe/format: ~0.010-0.015.** Dyck alone accounts for 0.0067 of it. The rest is a few tasks still below our own best
  four-hour values: ARC-E, CoQA, PIQA and Winogrande, about +0.003 together.

So the recipe levers below can plausibly take local CORE to ~0.365-0.370, which still falls short of 0.38. Reaching 0.38
also needs about −0.01 BPB. Them Bones shows the reverse case: BPB without format work does not buy CORE.

## Q1. Dyck: 0.986 (119 fp8x2ng-01) → 0.960 (148) → 0.838 (f2)

### Step 1: 119 → 148, −0.026 (paired z −3.9, run 148 report)

The only bracket-lane difference is `R119_BVALID=1 → 0` and `R119_BVALID_MID=1 → 0`. Everything else in the bracket lane is
identical: `BRACKET_ALL`, `FULL`, `TRAIL`, `NEST` and `Input:|Output:`. The 148-agent audit found the bracket-completion items
byte-identical with and without BVALID: 938 items, sha cb6772ec. BVALID only removes the validity items, which are full
balanced sequences under `Input:` followed by `Output: Valid`, plus their near-miss Invalid variants. That takes the
re-laid share from 5.74% to 4.95% of tokens.

Trade-off: BVALID costs cs_algorithms. The five four-hour runs with BVALID average 0.411; the runs without it average
0.450, and f2 has 0.448. Net effect of BVALID: Dyck +0.026 → +0.0012, cs_alg −0.04 → −0.0018, so about zero.

Other 119 → 148 changes are not bracket-related: hm8 int8 tables ×3, 16 heads, n-gram store v2, private moments.

### Step 2: 148 → f2, −0.122

The lead's paired traces show:
- 140 items right only in 148, 18 right only in f2.
- Of f2's 162 errors, 152 are the **wrong closing type at the same length**, usually a repeat of the previous closer
  (gold `> > ]` → `> > >`). Only 8 stop early.
- 84 errors are already at the first token.

So this is a state-tracking failure, not an end-of-answer habit. The 1,800 s probes of the same stacks are 0.88-0.90; only
POOL_MAX 65536 probes drop, to 0.53-0.62. Whatever causes the four-hour loss has to grow with horizon.

Recipe differences between 148 and f2, from the env diff: everything in R149, R150, R151, R152 and R153. Candidates whose
effect grows with horizon:

1. **N-gram store v2.1 (`R149_NGRAM_OVERFILL=1`, `R119_NGRAM_GATE=prev`; f2-4h.env:65-66). Most likely, and testable
   without training.**
   - The store holds one 12-token context per entry with a 15-bit fingerprint. At scoring it is mixed into the logits as
     log(A·softmax + store mass); see the comment block above `ngram21_flags`, train.py ~17046-17076.
   - At four hours, 148's store had load 0.754 (no overfill) and was measured CORE-neutral: store-off changed every task
     by ±0.0017 (`152-speed-151/report.md` "CORE diagnostic"). f2's store is at **load 0.9995**: the count-3 bin is
     admitted whole, and a row-history trust gate is added (f2 `train.log` "(ngram1) store").
   - In both 1,800 s probes and four-hour runs the store is under capacity at 1,800 s (load 0.13), so overfill does
     nothing there. Run 150's own note says "a 30-minute probe cannot show it". That matches "not visible in probes".
   - **The error signature fits an n-gram prior.** In shard text, runs of space-separated closers are dominated by repeats
     of the same closer (`> > >` quoting, `) ) )`). A 12-token context hit predicts the last closer again, which is exactly
     f2's error.
   - `GATE=prev` raises the store's weight in a row once its earlier hits were right. A 10-shot Dyck prompt is full of
     closer runs where a repeat *is* right, so the gate is open at the critical position.
   - This is a hypothesis, not a finding: no per-position store mass was traced.
   - **Test (scoring only, no training):** score f2's `final.pt` with the store off, Dyck first and then full CORE. The
     run-148 agent's store-off path is `/mnt/frontier-data/frontier-tmp/148-agents/core/score-ngoff-src` and
     `run_traces148.sh`, giving `traces/r148_4h_ngoff`. It was written for store format "v2" and may need the "v2+prev"
     format added.
   - Outcome: Dyck >= 0.94 with the store off means the cause is the store.
2. **Format-anneal phase over ~4,000 low-LR updates** (`R151_LATE_FROM=0.75`, f2-4h.env:82; caps in `_r151_capped`,
   train.py:26053).
   - At four hours the late window is progress 0.75-0.98, about 4,300 updates; in a probe it is about 500.
   - In f2's four-hour audit (`artifacts/audit/f2-4h.json`) the reformatted QA/MC/yes-no share of kept text rises from
     ~2.1% early to 8.7% late: mixedqa 4.16%, extqa 1.96%, MC 1.51%, yes/no 1.03%. `R151_LATE_REPEATS=1` adds one more
     QA/textbook repeat on top (`_r151_extra_repeats`, train.py:26067, used at :26720).
   - Bracket completions get no late boost: `BRACKET_REPEATS` is a constant 3 (train.py:23367, loop at :26740). Their share
     of late tokens therefore falls by roughly 7-10% relative, while competing QA formats quadruple.
   - Plausible, but a ~10% dose cut alone seems small for a 12-point drop. More likely interference from the QA formats
     during the low-LR tail.
3. **The bank bound, POOL_MAX.** It is the only probe-visible Dyck lever on record (65536 → 0.62; 16384 → 0.887), but its
   mechanism is unknown.
   - Caveat: every package run on record has low Dyck (151-nm 0.526, 152a 0.617, 152c 0.624, f2 0.838) and every source run
     has 0.85-0.99 (n = 11).
   - c0 changed the bound and the source/package path at the same time. The package/source equivalence check covers only
     12 CPU updates, which ends long before the late phase at 0.75.
   - Cheap CPU check, not run here because the lead is auditing the bracket lanes: `support/stream_hash.py` on the f2
     package against source 8f6af37b + f2-4h.env over a replay that crosses progress 0.75.

**Most likely cause: (1) the store, else (2) late-phase composition.** First test: store-off scoring of f2 (no training). Fixes are in the ranked list below.

## Q2. Winograd / Winogrande

- The lead's traces: f2 and 148 are identical (Winograd 0.659 / 0.659 accuracy with equal margins; Winogrande 0.573 / 0.575). Runs 151-153 cost nothing here.
- 119 → 148: Winograd 191 → 180 of 273 items (centered −0.081, paired z −1.4); Winogrande −0.021 (sd 0.028).
- Across all 23 four-hour runs, Winograd is 0.380 ± 0.049 before the lanes and 0.370 ± 0.042 with them. The binomial sd is
  0.055, so the range of 0.32-0.48 is noise. Winogrande is 0.153 ± 0.015 before the lanes and 0.160 ± 0.008 with them.
- Neither tracks BPB, and no recipe lever has moved either beyond noise.
- **Diagnosis: noise in the 119 → 148 step (−0.0048 CORE combined).** Not worth a probe.

## Q4. Headroom by task (f2 centered vs our best four-hour value)

| task (N) | f2 | best 4 h (run) | gap | note |
|---|---|---|---|---|
| Dyck (1000) | 0.838 | 0.986 (fp8x2ng) | **+0.148** | Q1; the only large, low-noise gap; +0.0067 CORE |
| Winograd (273) | 0.319 | 0.480 (94) | +0.161 | noise (sd 0.055) |
| COPA (100) | 0.340 | 0.460 (maxcore05) | +0.120 | noise (sd 0.094) |
| ARC-E (2376) | 0.599 | 0.636 (87) | +0.037 | the lanes cost ~0.025 (pre 0.611 vs lanes 0.586) |
| Winogrande (1267) | 0.146 | 0.178 (106) | +0.032 | near chance; noise level |
| CoQA (7983) | 0.324 | 0.352 (106) | +0.028 | 448 items (5.6%) fail only on capitalisation (every 4 h run) |
| PIQA (1838) | 0.510 | 0.540 (maxcore04) | +0.029 | 19-layer runs are higher: architecture, not lanes |
| operators (210) / ARC-C (1172) | 0.190 / 0.204 | 0.210 / 0.220 | +0.02 | noise / knowledge |
| BoolQ, CSQA, SQuAD, OBQA, wikidata, HellaSwag ×2 | — | f2 is best | 0 | run-153 gains held at 4 h |

- The oracle of every per-task best is +0.028 CORE, but most of it is noise. Reliably reachable by recipe: Dyck +0.0067 and
  ARC-E/CoQA about +0.002.
- Tasks near chance with no lane signal: repeat_copy (32 items, computed answers), LSAT (letter lottery), language_id
  (debiased accuracy = chance in every run), Winogrande, operators.
- The leaders' per-task scores are not public (the API gives aggregates only). The three leaders probably have Dyck >= 0.95
  (it is cheap with bracket lanes), so Dyck is our clearest relative loss.

## Q5. Ranked changes (expected four-hour CORE gain per risk)

| # | change (switch / code) | mechanism and evidence | expected 4 h ΔCORE | BPB / protected-task risk | 1,800 s probe detects it? | compliance |
|---|---|---|---|---|---|---|
| 0 | **Diagnostic, not training:** score f2 `final.pt` with the n-gram store off (Dyck, then full CORE). Reuse the run-148 store-off path above. | Decides Q1(1). Store-off was neutral on 148's load-0.75 store; f2's store is overfilled and gated (load 0.9995). | Information. If Dyck recovers, a store-off f2 checkpoint is itself a candidate: Dyck +0.12 → +0.0055 CORE against ~+0.005 BPB (store worth −0.005 to −0.006), composite about −0.004 vs f2 (~0.057 vs ~0.061) | none (no training) | n/a: it measures the 4 h checkpoint directly, minutes of device time | scoring of our own model; no data change |
| 1 | If (0) confirms: **next four-hour run with 148's store build**, `R149_NGRAM_OVERFILL=0`, `R119_NGRAM_GATE=cc` (f2-4h.env:65-66; env only, default code paths) | Same as (0), with the store's BPB mostly kept | +0.004-0.0055 (Dyck back to ~0.96) | BPB +≤0.0012 (run 150's unmeasured v2.1 gain); other tasks ±0.002 (148 store-off) | no (store under capacity at 1,800 s); decide from (0) | env only; store stays within 1 GiB, counted in-run |
| 2 | **Late bracket replay.** New default-off switch, e.g. `R153_BRACKET_LATE=k`. In `_stream_rows` (train.py:26740, `for r in range(1, BRACKET_REPEATS)`) and the intact twin (:26552), use `BRACKET_REPEATS + k` when `_SELECT_STATE["progress"] >= R151_LATE_FROM`. Keep `R153_LATE_ONLY` semantics: the early stream stays bit for bit. | Keeps or raises the bracket share against the late reformatted text (2.1% → 8.7% of kept text plus doubled QA/textbook repeats), with no bracket counterpart today. Targets Q1(2). | +0.002-0.005 if the store is not the cause, ~0 otherwise | late text +~1% (bracket items ~2.4% of tokens): BPB +~0.0004 by the lane arithmetic; Dyck can only rise; HellaSwag/PIQA ±0.002 | Partly. A late-only probe paired with q2 measures the dose response (probe Dyck 0.897 has room up to ~0.95; Dyck probe sd ~0.01-0.02) and safety (BPB <= q2 + 0.0005), but cannot show the 4 h loss | repetition of shard bracket text under fixed labels; already AWS-accepted lane |
| 3 | **Shorter low-LR format phase:** `R151_LATE_FROM` 0.75 → 0.85 and `R153_REPLAY_SPAN` 0.15 → 0.10 (env only; every R151/R153 late path keys off them) | Four-hour-only losses grow with the number of low-LR updates on the 8.7% reformatted mix. The format gains saturate fast: BoolQ +0.17 within ~500 late updates in q2. | Dyck +0.002-0.004, wikidata/jeopardy displacement partly back; risk of giving back part of CSQA +0.08 / BoolQ +0.03 → net −0.003 to +0.004 | BPB −0.0002 to −0.0005 (less reformatted text) | No: the probe window shrinks to ~300 updates, so this is a four-hour-only decision. Do not use the next 4 h of probes on it. | env only |
| 4 | **BVALID late-only** (`R119_BVALID=1`, `R119_BVALID_MID=1` gated to the late phase). Needs a gate at the validity flush (`while BVALID and len(_BVALID_POOL) ...`, train.py:26731) and at the pool fill in `bracket_pairs` (variant loop, :24367). Enabling it from step 0 would shift the early stream (q1's warmup-bifurcation risk). | fp8 0.986 vs 148 0.960 (paired z −3.9). Bracket completions identical with or without it (audit). | Dyck +0.0012 against cs_alg −0.0018 → ~0 ± 0.002 | re-laid +0.8% (BPB +0.0003); cs_algorithms Valid prior rises | Partly (cs_alg P(Valid) moves within 1,800 s) | existing AWS-reviewed lane (truncation/reordering of the shard's own brackets) |
| 5 | **CoQA capitalised-gold case:** late-only `R119_ANS_LOWERFIRST=1` (exists; currently early) | 448 CoQA items (5.6%) fail only on a capitalised lower-case gold, on every four-hour run. Run 138's negative was a bundle; it was never tested late-only. | +0.0005-0.0013 (up to +0.028 centered if half fixed) | SQuAD case-sensitive spans: small risk | Yes, in principle: late-only paired with q2, read CoQA via traces (z from 8k items); headline CORE not | case-folding of the document's own word (already in the source) |

**Recommended use of the next ~4 h of device time.** First the scoring-only diagnostic (0): minutes, and it decides 1
versus 2/3. Then the late-only paired probe of (2) against q2; its source change is about three lines. Then, if there is
time, (5) late-only paired with q2. Items 1 and 3 are four-hour decisions.

Not recommended:
- Raising the late mixedqa cap: q3a −0.011 vs q2.
- Letter-prior or article-rate shaping, balanced yes/no sessions, convqa: negative at 4 h in runs 119 and 138.
- BVALID_MIX/GARBLE/FORMS.
- Softcap/temperature constants (not allowed when chosen from CORE).
- Any early-stream change without `R153_LATE_ONLY`-style gating (q1: +0.029 BPB from a warmup bifurcation).

## Caveats

- One four-hour sample per configuration; four-hour single-task binomial sd: Dyck 0.004-0.012, Winograd 0.055.
- The store hypothesis rests on the error signature and the horizon dependence, not on per-position store mass.
- The trend fits mix architectures (19/22 blocks, memory variants) and lane eras. Treat slopes as ±50%.
- Local → official offsets come from one pair (run 119).
