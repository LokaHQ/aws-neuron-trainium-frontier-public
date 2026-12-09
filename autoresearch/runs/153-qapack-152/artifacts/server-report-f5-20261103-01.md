# Run 153: QA / multiple-choice packing and late replay on the 152c recipe (CORE)

## Idea

Session b5375bf8 (date withheld from time withheld; user's order: raise CORE through the training recipe and participant-owned
QA / multiple-choice packing only - no throughput, kernel, architecture or optimizer work; priority SQuAD, BoolQ, CoQA,
CommonsenseQA, ARC-Challenge, OpenBookQA; protect HellaSwag, PIQA, Winogrande, Dyck; CPU audits first, then sequential
probes of at most 1,800 s, each decided from the previous result; no four-hour run, push or submission; deadline
date withheld local time = date withheld).

Parent: run 152's submitted configuration 152c (`sub-313ef7c0`): source `train.py` 2de6ff1f (= the source the 152c package
was frozen from; copied from `152-speed-151`'s source-path CORE diagnostic), environment `152-speed-151/support/152-c.env`.
`inference.py` 8f310afc (unchanged since run 148).

## Predeclared

- **Control `probe-1800-c0-01`** (`support/c0.env`): 152-c.env with the probe-environment values of run 151's `151p.env`
  (R151_POOL_MAX 16384 instead of the four-hour 65536; R119_HOSTMEM_RESERVE 100 and R119_NGRAM_BUILD_AT 0.83 for the
  1,800 s finalization). Same source. It is the paired control for every run-153 switch, and it answers run 152's open
  Dyck item: the 152c package run (65536) scored Dyck 0.624; every source probe with 16384 scored 0.85-0.91. Reading:
  Dyck >= 0.80 here = the bank bound is the training-side cause (the candidate then keeps 16384 or a bounded schedule);
  Dyck <= 0.70 = not the bank bound.
- Every later probe: same source plus default-off switches (unset = 2de6ff1f bit for bit), 64 ranks LNC2, device batch 16,
  1,048,576-token updates, seed 42, all 6,500 shards verified, both pinned scorers (public BPB, full 22-task CORE). Probe CORE noise is ~0.019 (run 149), so the decision reads the targeted tasks (SQuAD, BoolQ, CoQA, CSQA, ARC-C, OBQA)
  against the protected ones (HellaSwag, PIQA, Winogrande, Dyck) and the mechanism metrics from the packer logs;
  BPB must stay within +0.0010 of the control.

## Compliance

Only the packing of participant-mined shard text changes (which mined items are delivered, when, and in which order);
every question, option, key and answer is the shard text's own; no authored labels or answers, no CORE data or fitted
constants from outside the run. Topology, seed, budget, data, tokenizer, evaluators unchanged.

## Log

### Z control probe `probe-1800-c0-01` (source 2de6ff1f, env `support/c0.env` d0062833)

All phases complete (rc 0): 2,038 updates, charged 1,795.7 s, over_budget False, late anneal phase at progress 0.7510 (rank-0
bank qa2longx 7,759, qa2short 16,367, yes/no 592), HBM allocated peak 19.34 GiB; training 2,222 s wall, public BPB 379 s,
CORE 1,050 s. **val_bpb 0.798497, CORE 0.238607.** Per task against the 152c package run (65536 bank):
`artifacts/core-c0-vs-152c.txt`.

| Attempt | bank bound | updates | val_bpb | CORE | Dyck | BoolQ | CSQA | ARC-C | SQuAD |
|---|---|---|---|---|---|---|---|---|---|
| 151 `probe-1800-151p-01` (151 stack, source) | 16384 | 2,031 | 0.798255 | 0.237011 | 0.881 | −0.077 | 0.063 | 0.120 | 0.477 |
| 152 `pkgcheck-1800-152c-...-01` (submitted package) | 65536 | 2,083 | 0.795734 | 0.233619 | 0.624 | +0.003 | 0.008 | 0.098 | 0.488 |
| **153 `probe-1800-c0-01`** (152c source) | 16384 | 2,038 | 0.798497 | **0.238607** | **0.887** | −0.130 | 0.046 | 0.131 | 0.480 |

- **Dyck: the bank bound is the training-side cause.** c0 differs from the 152c package run in the bank bound only (plus
  the bitwise source/package path) and restores Dyck to the source-probe level (0.887 vs 0.624: about +0.012 CORE by
  itself). Two data streams (16384 and 65536) are behind this; the mechanism is not identified (the bound changes only
  which old qa2short items the late burst delivers). Consequence for a four-hour candidate: R151_POOL_MAX 16384 (the
  four-hour audit shows no yes/no or qa2longx shortage under it: yes/no peaks at 4,800).
- Traces of c0 (`support/run_traces.sh`, `support/core_traces.py` = run 146's tool + a task filter; CSQA, ARC-E, ARC-C,
  OBQA, BoolQ: 8,539 items in 2 min of device time; mechanism readout `artifacts/traces-c0-mech.txt`): at 1,800 s CSQA is at
  chance (0.237; letter copying weak: P(pred = last shot's letter) 0.314 vs base 0.238); **BoolQ under-predicts "yes"**
  (P(pred yes) 0.430 vs gold 0.622; accuracy 0.571 below always-yes 0.622; previous-answer copying weak, 0.511 vs 0.484). The probe-scale BoolQ failure is the yes prior, not the copying seen at four hours.
- BoolQ moves by ±0.07-0.13 centered between these near-identical recipes, CSQA by ±0.05: single probe readouts of these
  tasks are noise-dominated; the decision uses the paired traces (soft p_gold) and the target/protected sums.

### CPU audit of the QA / MC lane exposure (rank 0; `support/qa_audit.py`)

Rank 0's own packer (`_stream_rows` with the real tokenizer and the forked far-end miner) replayed on CPU with the charged
progress advanced linearly (1,800 s probe: 2,083 batches to progress 0.925; four hours: 18,000 batches to 0.98), with
counting wrappers around `_session_documents`, `_mixed_sessions`, `_mc_letter_sessions` and the bounded deques
(`TORCH_DEVICE_BACKEND_AUTOLOAD=0`, no `/dev/neuron*` handle, checked in `/proc/<pid>/fd`). Outputs: `artifacts/audit/*.json`. The replay's late-start bank on rank 0 (yes/no 592-653, qa2longx ~7.8-8.1k, qa2short at its bound) matches the device logs
of c0 and of 152c's package run.

Control configuration (c0.env), 1,800 s horizon:

| | early (progress < 0.75) | late (0.75-0.925) |
|---|---|---|
| mixedqa share of kept text | 1.449% (cap 1.45%: cap-bound, 316 cap-waits) | 3.80% (cap 4.35% per late window; 94 cap-waits) |
| qa2short mined / delivered / evicted | 92,426 / 3,181 / 72,871 | 27,587 / 2,504 / 25,102 |
| yes/no mined / delivered | 1,831 / 1,260 | 554 / 957 (bank 592 -> 168 at the end) |
| qa2longx mined / delivered | 7,955 / 528 | 2,389 / 375 |
| sessions blocked by a missing kind | 0 | 0 |
| keyed MC questions mined / letter-session variants delivered | 288 / 803 | 86 / 207 |

- **Underdelivery from scarce yes/no is not present at the probe horizon**: the yes/no bank never runs dry, no mixed session
  ends a packer call waiting for a missing kind, and the lane is cap-bound in both phases. The qa2short surplus (82% of
  mined items evicted unseen) is the cap's choice, not a scheduling loss.
- Four-hour horizon (152-c.env, POOL_MAX 65536): result in the four-hour section below.
- Multiple choice is the scarcest lane: 374 keyed questions per rank in a whole probe (0.15-0.17% of kept text).

### Per-example CORE traces (helper, CPU only; `artifacts/helpers/core-traces-r148-4h.md`)

Run 148's four-hour traces (CORE 0.3459) with the scorer's shot selection reproduced (seed 1337 shuffle, Random(1234+idx)
shots; prompt length vs traced context tokens r = 0.94-0.98):
- CommonsenseQA (letters after "Choices:", 10-shot): accuracy 0.410; a letter absent from the shots is picked 2.2% of the
  time, one in 5+ shots 66.9%; accuracy 0.741 when the gold letter is the shots' majority, 0.288 otherwise, 0.052 when it is
  in no shot. The coupling flips sign across runs (d22x anti-copies, best content signal 0.72).
- BoolQ: accuracy 0.769 when gold equals the previous shot's answer, 0.579 otherwise (eval itself uncorrelated, 0.531).
- SQuAD / CoQA: 86-88% of errors at the first answer token; SQuAD 20% of these a leading function word ("the" x382);
  CoQA 448 items (5.6%) fail only on a capitalised lower-case gold (replicates on every four-hour run).
- ARC-Challenge / OBQA: the option sharing most words with the question is picked 0.37 vs gold 0.107 (all runs).
- Not repeated here (run 138: behind d22x's losses): balanced yes/no sessions (BoolQ −0.195), the convqa lane (CoQA −0.136),
  `R119_ANS_LOWERFIRST`.

### MC extraction study (helper, CPU only; `artifacts/helpers/mc-extraction-study.md`, `mc_ext.py`)

3.38M documents (all row groups of shards 00000-00019 and 06480-06499): the current extractor accepts 1,537 items (45.4 per
100k documents). Five single relaxations add 1,602 (+104%) at ~96% judged precision (question lines not ending in "?"/":"
1,546, "A:" labels 20, options of 121-400 characters 17, "Correct answer: b" 9, "Answer: Option B" 10); dropped: in-sentence
"the correct answer is B" (83%), one-line options (67%), keys more than 3 lines below. Bug found: 22 of the 1,537 current
items (1.4%) are multi-answer questions keyed by their first letter only.

### Source eedb77b4 = 2de6ff1f + `support/patches/patch_qa153.py` (all switches default off)

- `R153_MIX_AVAIL=1` (+ `R153_MIX_WAIT`, default 0): a mixed session's unfillable slots are redrawn by the R119_MIXED weights
  among the kinds with items waiting (yes/no slots stay yes/no whenever a yes/no item waits; cap unchanged). Audit: a wait
  of 4 or 1 packer calls (one call ~5 batches) cut the late mixedqa share to 3.07% / 3.58% because the waiting session
  blocks the lane; the immediate redraw keeps it at 3.796% (c0 3.800%) with yes/no delivered 1,297 / 969 (c0 1,260 / 957).
- `R153_MC_QA=1`: each keyed MC question also yields "Question: q / Answer: <keyed option text>" with no options (kind
  `mcqa`, a mixed kind sharing the mixedqa cap) - the ARC/OBQA scoring form, content instead of a letter. Skipped when the
  keyed option refers to other options or letters.
- `R153_MC_REPLAY=1`: every bundle the `mc` letter lane takes before progress 0.75 is banked (8,192 per rank) and re-enters
  the letter pools spread over progress 0.75-0.90, so each early question is seen once more in new i.i.d.-letter sessions
  with all its rotations (original key; the gold letter follows the keyed option).
- `R153_MC_EXT=1`: the study's five formats as bundles through the same filters, plus the multi-answer skip for every item.
- CPU checks: patch anchors unique; syntax; rank 0's first 400 stream batches (crossing the late phase) hash-identical to
  2de6ff1f with the switches unset (`support/stream_hash.py`, ed064aed…), different with them set.

### Predeclared candidate `probe-1800-q1-01` (`support/q1.env` = c0.env + the four switches; mcqa weight 0.06 from qa2short)

- Mechanism (rank-0 log `r153` lines and the CPU audit): mixedqa shares within 0.05 points of c0 per phase; yes/no
  delivered >= c0's; MC questions mined about 2x; late MC-letter share about 10x c0's (0.15% -> ~1.5% of late kept text;
  the only budget increase, ~+0.3% of all kept text).
- Outcome vs c0 (paired: same source path, env and seed except the switches): BPB <= c0 + 0.0010; CORE >= c0 − 0.010 (veto
  only: probe noise ~0.019); read the targeted multiple-choice tasks (CSQA, ARC-E, ARC-C, OBQA: sum of centered changes > 0
  = promising) and the protected ones (HellaSwag, PIQA, Winogrande, Dyck: no drop beyond 0.02 centered each except Dyck,
  whose probe spread is larger). SQuAD/BoolQ/CoQA are not expected to move (mixedqa budget and yes/no unchanged).

### `probe-1800-q1-01` launched (source eedb77b4, env `support/q1.env` ee10eb6d); result below

### Source e6bfb864 = 2de6ff1f + `patch_qa153.py` sections 1-10 (two more default-off switches, added after q1's snapshot)

- `R153_YN_NATP=1` (with `R119_YESNO_SESS_IID=1`): the i.i.d. yes/no sessions draw P(yes) = the supply's own yes share,
  unclamped. The source's clamp to [0.5, 0.62] is BoolQ's gold label rate, a statistic of CORE answers; with this switch the
  training distribution carries no CORE-derived constant (the supply's share is ~0.73).
- `R153_QA_REPLAY=<lanes>` (e.g. `extqa`): late replay of the natural items of plain lanes, as for MC: every item such a lane
  takes before progress 0.75 is banked (8,192 per rank) and re-enters the lane's pool over 0.75-0.90 (repetition of shard
  text). `extqa` = passage + question + the passage's own exact span (SQuAD / CoQA form).
- CPU checks: rank 0's first 400 batches hash-identical to 2de6ff1f under c0.env (ed064aed…) and to eedb77b4 under q1.env
  (e2c3c016…), i.e. q1's stream is reproduced exactly by the later source.
- Audit (1,800 s horizon, rank 0; `artifacts/audit/q2full-probe.json`, `q2c0full-probe.json`): the yes/no session lane fed by
  the far-end documents outside the yes/no fraction (`R119_YESNO_SESS_EXTRA=1`, `R119_YESNO_SESS_IID=1`, `R153_YN_NATP=1`)
  delivers 0.38% / 0.32% of kept text early / late with no eviction (1,641 + 448 extra yes/no items, ~+90% yes/no exposure);
  the extqa replay takes the late extqa share from 0.50% to 2.19% (804 items); mixedqa unchanged (1.450% / 3.804%); mixed
  yes/no deliveries −2 to −3% late because the added late text displaces some natural documents per row.
- Budget: q1 adds ~+0.3% of all kept text (MC), q1 + these two lanes ~+1.25% (late relaid share ~4.6% -> ~8%); lane
  arithmetic from run 149 (~0.0004 BPB per 1% of stream share) prices that at about +0.0005 BPB.

### Package builder and four-hour candidate f0 (CPU only; nothing uploaded or submitted)

- `support/build_pkg153.sh` + `support/pkg/` = run 152 speed4-pkg's `build_pkg152.sh`, `package_152b.py`, `package_150c.py`,
  `package_150.py` with the `R153_` prefix added to the freezer (outputs in `artifacts/`, work in /dev/shm). Regression: the
  152c source (2de6ff1f) with `152-c.env` rebuilds the submitted package byte for byte (train.py e07a4050…,
  `artifacts/submission-regr152c-20261102-01`).
- **f0** = `support/f0-4h.env` (152-c.env with R151_POOL_MAX 16384, nothing else) on source e6bfb864 (every R153 switch unset):
  `artifacts/submission-f0-20261102-01/` (train.py 884,458 B, sha256 31d865f4…; all builder checks pass, 12-update CPU main
  identical for source+env and package; frozen switches differ from 152c's package only in R151_POOL_MAX). Device evidence:
  probe c0 (same configuration at 1,800 s with the probe reserve values). Not run on the device as a package.

### q1 result (BPB) and why the next candidate is late-only

- `probe-1800-q1-01`: all phases complete; 2,013 updates (c0 2,038), charged 1,796.7 s; **val_bpb 0.827689 (+0.0292 vs c0)**:
  fails the predeclared BPB criterion (<= c0 + 0.0010). **CORE 0.212769 (−0.0258 vs c0)**, broad and untargeted
  (`artifacts/core-q1-vs-c0.txt`: LAMBADA −0.087, SQuAD −0.085, operators −0.086, wikidata −0.070, HellaSwag −0.049/−0.058,
  Dyck −0.071; BoolQ +0.084, OBQA +0.011): the signature of a generally weaker model. **Rejected.** Checkpoint pruned with a
  receipt (`artifacts/final-pt-sha256-probe-1800-q1-01.txt`); no traces taken (trajectory-confounded).
- Cause (`support/stream_diff.py`, CPU): c0's and q1's streams first differ at batch 4, row 6 (q1 places one mixed session
  earlier); every later row is the same natural text shifted. Updates 0-3 have identical losses, update 4 differs by 0.0004,
  update 10 is 8.2846 vs 8.0957, and q1's warmup lands in a different regime (skip weights at update 100: 1.62 vs 0.79)
  that stays ~0.07-0.10 nats behind for the whole run. Every other 1,800 s probe on record (fm3p, fm3pa, 151p, 152c package,
  c0; different streams and numerics) sits at 8.09-8.11 at update 10 with skip weights ~0.79, so this is an early-warmup
  bifurcation triggered by a stream shift, not an effect of the MC content (<0.3% of kept text early).
- Consequence: a change that perturbs the early stream risks this bifurcation in any run, four-hour runs included, and
  makes probe comparisons trajectory lotteries. `R153_LATE_ONLY` (patch section 11) delays every run-153 change to the late
  phase: before progress 0.75 the stream is the parent's bit for bit, so the warmup is the known-good one and the paired
  comparison measures only the late-phase change (where the format effects are expected anyway).

### Source 8f6af37b = 2de6ff1f + `patch_qa153.py` sections 1-11

- `R153_LATE_ONLY=1`: new kinds held early without touching the dedupe state (mcqa in its mixed pool, wider-extraction
  bundles "mcx" in the MC replay bank, far-end yes/no session items in their pools), multi-answer items ("mcm") keep the
  parent's early treatment and are skipped late, the yes/no session builder and the redraw run only late, and the mixed
  weights switch to `R153_MIXED_LATE` at the late start.
- CPU checks: under c0.env and q1.env the source reproduces 2de6ff1f's (ed064aed…) and eedb77b4's (e2c3c016…) 400-batch
  hashes; under q2.env rank 0's batches 1-1000 of a 1,200-batch replay ending at progress 0.9 (late start at batch 1000) hash
  identically to c0's at every 100-batch checkpoint and differ only after.

### Predeclared candidate `probe-1800-q2-01` (`support/q2.env`: c0.env + every run-153 change, late only)

- Mechanism (audit `artifacts/audit/q2late-probe.json`, rank 0): early phase identical to c0; late: extqa 0.50% -> 2.22% of
  kept text (809 early items replayed), MC letters 0.15% -> 1.50% (633 bundles replayed, incl. 325 first seen late), i.i.d.
  yes/no sessions 1.83% (1,738 banked far-end items, P(yes) = supply share), mcqa 215 items, mixedqa 3.76% (c0 3.80%),
  mixed yes/no −3.5% (displacement). Late reformatted share ~4.5% -> ~9.4%.
- Device check: losses equal to c0's up to the late start (update ~1,530), then diverging.
- Outcome vs c0 (paired, identical trajectory to 0.75): composite change (0.974·ΔBPB − 1.367·ΔCORE) < 0, with BPB <= c0 +
  0.0025 (the doubled late dose costs BPB by the lane arithmetic); readouts: SQuAD, CoQA, BoolQ (with traces: P(pred yes),
  accuracy), CSQA, ARC-C, OBQA (traces: soft p_gold, letter-copy rates); protected HellaSwag, PIQA, Winogrande, Dyck.

### Z `probe-1800-q2-01` (source 8f6af37b, env `support/q2.env` 075a1e10): **PASS**

- All phases complete (rc 0): 2,024 updates (c0 2,038), charged 1,791.3 s, over_budget False, HBM allocated peak 19.34 GiB.
- Device check of the design: logged losses equal to c0's to four decimals at every logged update through 1,000; from ~1,100
  ±0.001 (the LR schedule follows charged time, and q2's updates are a few ms slower), same regime (no bifurcation);
  late phase at progress 0.7518 with the audited banks (mcqa 563, yes/no session items 1,725, MC replay 627, extqa 801).
- **val_bpb 0.799543 (+0.0010 vs c0; ~+0.0003 of it from 14 fewer updates). CORE 0.252098 (+0.0135 vs c0, the best 1,800 s
  probe CORE on record). Composite change 0.974·ΔBPB − 1.367·ΔCORE = −0.0175: pass.** Per task (`artifacts/core-q2-vs-c0.txt`):
  BoolQ **+0.168** centered (−0.130 -> +0.038), CoQA +0.010, OBQA +0.013, ARC-E +0.012, ARC-C +0.001, SQuAD +0.001, CSQA
  −0.024 (anti-transfers from probe to four hours); protected all up or flat: Dyck +0.010, PIQA +0.010, Winogrande +0.024,
  HellaSwag +0.0005/+0.0004; others: LSAT +0.033, operators +0.024, cs_algorithms +0.021, COPA +0.020, wikidata −0.014,
  jeopardy −0.009, LAMBADA −0.005.
- Reading: the paired design removes the warmup lottery, so the difference is the late-phase change plus the late-phase
  trajectory noise (single tasks of a few hundred items still move by ±0.02 by chance: ARC-C, Winogrande, LSAT, COPA). BoolQ's +0.17 is the predicted mechanism (c0 under-predicted "yes", 0.43 vs gold 0.62; traces below).

- Traces of q2 vs c0 (same 8,539 items; `artifacts/traces-q2-mech.txt`, `artifacts/traces-q2-vs-c0-paired.txt`):
  - **BoolQ: P(pred yes) 0.430 -> 0.629 (gold 0.622); accuracy 0.571 -> 0.635 (paired +0.064 ± 0.008; soft p_gold +0.028,
    z +10)**, above always-yes (0.622). Previous-answer coupling appears (accuracy 0.681 when gold = previous shot's answer
    vs 0.582 otherwise; c0 0.577 / 0.564), the four-hour failure mode to watch.
  - ARC-E: accuracy +0.009, soft p_gold +0.0052 (z +4.1). ARC-C flat (z −0.1). OBQA accuracy +0.010, soft −0.0026 (z −1.4).
  - CSQA: accuracy 0.237 -> 0.218 (soft z −2.2); the shot-letter coupling reversed into anti-copying (P(pred = shots'
    majority letter) 0.290 -> 0.148 vs gold 0.332; P(pred = last shot's letter) 0.314 -> 0.259) - the late i.i.d.-letter
    sessions at ten times the dose remove the copy prior, and CSQA's gold letters correlate with the shots (C is 40%). At four hours the anti-copying d22x model had the best CSQA content signal (0.72) and accuracy (0.433).

### Four-hour candidate f2 (CPU only; nothing uploaded or submitted)

- `support/f2-4h.env` = f0-4h.env + q2's late-only switches (identical to q2.env except the two probe-reserve values). Package `artifacts/submission-f2-20261102-01/` on source 8f6af37b: train.py 893,723 B, sha256 595c0334…; all builder checks
  pass; 12-update CPU main identical for source+env and package; frozen switches differ from f0's only in the ten run-153 /
  yes/no-lane switches.
- Four-hour audit (`artifacts/audit/f2-4h.json`, rank 0, 18,000 batches to progress 0.98): early phase identical to f0 by
  construction; late: extqa 1.96%, MC letters 1.51%, yes/no sessions 1.03%, mixedqa 4.16% of kept text; 6,511 extqa items and
  4,985 MC bundles replayed, 2,234 mcqa items, 14,072 far-end yes/no items held (pools bounded at 4,096 per answer); no bank
  over its bound before the late start except the yes/no session pools (oldest out).

### Predeclared `probe-1800-q3a-01` (`support/q3a.env` = q2.env with R151_LANE_CAPS_LATE mixedqa 0.0435 -> 0.06)

- Mechanism (audit `artifacts/audit/q3a-probe.json`): early identical to c0/q2; late mixedqa 3.76% -> 5.08% of kept text
  (qa2short 2,191 -> 2,994, mixed yes/no 924 -> 1,085, mcqa 215 -> 293), other late lanes unchanged; late reformatted share
  9.4% -> 10.8%.
- Against q2 (identical to the late start): composite change < 0 with BPB <= q2 + 0.0015 -> f3 (= f2 + the cap) becomes the
  four-hour candidate; otherwise f2 stays.

### Z `probe-1800-q3a-01` (source 8f6af37b, env `support/q3a.env` cecc5cb6): not better than q2

- All phases complete (rc 0): 2,028 updates, charged 1,799.4 s, over_budget False; losses equal to c0's to the late start
  (progress 0.7504, same banks as q2). **val_bpb 0.799251 (q2 0.799543), CORE 0.240982 (+0.0024 vs c0, −0.0111 vs q2)**:
  composite vs q2 +0.0149 -> the predeclared rule keeps f2 (`artifacts/core-q3a-vs-c0-q2.txt`). Against q2: CoQA +0.004,
  OBQA +0.003, PIQA +0.004, SQuAD +0.001; BoolQ −0.041, CSQA −0.019, Winograd −0.037, LSAT −0.044, cs_algorithms −0.026,
  operators −0.024, Dyck −0.018. Traces (`artifacts/traces-q3a-mech.txt`, `traces-q3a-vs-c0-paired.txt`): BoolQ P(yes)
  0.633, accuracy 0.619 (soft z +14.6 vs c0), ARC-E soft z +5.6, CSQA anti-copying stronger (P(pred = majority) 0.114).
- Reading: q2 and q3a share everything to the late start, so their difference (−0.011) is the cap plus the late-phase
  trajectory noise; the small tasks that moved most (Winograd 273 items, LSAT 230, COPA 100) carry most of it. The effects
  common to both late-only runs against c0 are the robust ones: BoolQ +0.17 / +0.13, CoQA +0.010 / +0.015, OBQA +0.013 /
  +0.016, PIQA +0.010 / +0.014, ARC-E +0.012 / +0.005, ARC-C +0.001 / +0.003, SQuAD +0.001 / +0.002; CSQA −0.024 / −0.042,
  wikidata −0.014 / −0.022, jeopardy −0.009 / −0.011 (knowledge-recall tasks displaced by the doubled late QA format). Checkpoint pruned with a receipt (scored, not the winner).

### - four-hour `full-14400-f2-20261102-01-01` (package f2, train.py 595c0334, on the user's order)

- All phases complete (rc 0; `artifacts/attempts/full-14400-f2-20261102-01-01/`): **17,473 updates** in the 14,400 s
  charge (0.78-0.82 s/update; run 148: 15,257, run 119 fp8x2ng-01: 16,644), HBM 19.244 / 21.973 GiB peak, 0 OOMs, recovered
  512 MiB alloc retries only at startup, losses at warmup equal to the 152c package run's (8.1065 at update 10). The packer
  ran as audited: early mixedqa 1.449% / MC 0.170-0.180% of kept text with the run-153 items only banked (at progress 0.75:
  mcqa 4,479, mcx 2,688, yes/no 14,132, replay bank 4,997); late (progress 0.85) mixedqa 1.76%, MC 0.39%, 3,271 MC bundles
  and 4,270 extqa items replayed. Late EMA 133 samples from 0.9; n-gram store load 0.9995.
- **val_bpb 0.695879** (local public, 316 s of 1,200), **CORE 0.358563** (`artifacts/core-f2-4h-vs-r119-r148.txt`):
  against run 119 fp8x2ng-01 (our official `sub-411229e3`, local 0.711528 / 0.352222) −0.0156 BPB, +0.0063 CORE; against
  run 148 best-a-full-01 (local 0.702143 / 0.345925, same stack line without run 151-153) −0.0063 BPB, +0.0127 CORE.
- Per task (centered) against run 148: CSQA +0.080, BoolQ +0.032, CoQA +0.019, ARC-C +0.013, SQuAD +0.008, OBQA +0.005,
  ARC-E +0.033, wikidata +0.017, HellaSwag +0.010 / zero-shot +0.016, PIQA +0.005, Winogrande −0.005; **Dyck −0.122 (0.838
  vs 0.960)**, LSAT +0.087 and cs_algorithms +0.073 (small tasks). Targets sum +0.157 against run 119, protected −0.137
  (Dyck −0.148 of it).
- Reading: the four-hour gain is in the target tasks the late QA/MC changes address: CSQA anti-transferred from the probe
  as predicted (probe −0.02, four-hour +0.08), BoolQ and CoQA kept their sign. Dyck at four hours is still 0.12 below run
  148 although the bank bound is 16384; the probe-scale Dyck recovery (0.624 -> 0.887) did not carry fully to four hours,
  and Dyck alone costs ~0.0055 CORE against run 148's value. Mechanism not established (run 148's stack predates the 151
  lanes and bank; one four-hour sample each).
- Composite under the date withheld fit (0.97425493·BPB − 1.36721737·CORE − 0.12145863): local values 0.066271; with run
  119's local -> official offsets (−0.0034 BPB, +0.0014 CORE) ~0.0610, against `sub-411229e3` 0.084921 and third place
  `Them Bones` 0.056430 (gap ~0.005). The fit constants move with the field; these are estimates, not official results.
- Board at API lastUpdated date withheld (`artifacts/leaderboard-20261103-01.json`; the date withheld fit still holds,
  maximum residual 2.5e-9 over 10 entries): `Next Token` `sub-b5954ad5` (0.682533 / 0.378509, composite 0.025999) moved to
  third, `Them Bones` fourth (0.056430), our `sub-411229e3` fifth (0.084920). The f2 estimate (~0.061) would be fifth,
  0.0046 behind fourth; third would need CORE ~0.386 at f2's estimated official BPB. 152c's `sub-313ef7c0` is not listed
  (not better than `sub-411229e3`, or not yet scored).
- Checkpoint kept (four-hour winner): `final.pt` 210,716,915,343 B, sha256 in `artifacts/final-pt-sha256-full-14400-f2-20261102-01-01.txt`. Not uploaded, not submitted, not pushed.

## Summary and recommendation ( ~)

| Attempt (1,800 s, 64 ranks LNC2, seed 42) | source / env | updates | val_bpb | CORE | Dyck | BoolQ | CSQA | ARC-C | OBQA | SQuAD | CoQA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 152 package run of the submitted 152c (bank 65536) | 152c package | 2,083 | 0.795734 | 0.233619 | 0.624 | +0.003 | 0.008 | 0.098 | 0.115 | 0.488 | 0.174 |
| c0 = 152c + bank 16384 (f0's configuration) | 2de6ff1f / c0 | 2,038 | 0.798497 | 0.238607 | 0.887 | −0.130 | 0.046 | 0.131 | 0.123 | 0.480 | 0.168 |
| q1 = c0 + MC levers from step 0 (rejected) | eedb77b4 / q1 | 2,013 | 0.827689 | 0.212769 | 0.816 | −0.046 | 0.045 | 0.072 | 0.133 | 0.395 | 0.136 |
| **q2 = c0 + every QA/MC lever, late only (f2's configuration)** | 8f6af37b / q2 | 2,024 | 0.799543 | **0.252098** | 0.897 | +0.038 | 0.022 | 0.132 | 0.136 | 0.481 | 0.178 |
| q3a = q2 + late mixedqa cap 6% | 8f6af37b / q3a | 2,028 | 0.799251 | 0.240982 | 0.879 | −0.003 | 0.004 | 0.134 | 0.139 | 0.482 | 0.182 |

(Centered CORE task scores; per-task tables in `artifacts/core-*.txt`.)

**Recommendation and what is running.** The strongest supported candidate is **f2** = 152c + R151_POOL_MAX 16384 + every
run-153 QA/MC packing change, late only: package `artifacts/submission-f2-20261102-01/` (train.py 893,723 B, sha256
595c0334…, inference.py 8f310afc…), source `train.py` 8f6af37b + `support/f2-4h.env`. Its probe twin q2 (same switches, probe
reserve values) gave CORE 0.252098 against 0.238607 for c0 (f0's configuration) and 0.233619 for the submitted 152c's package
run, at val_bpb 0.799543 (c0 0.798497, 152c 0.795734 with 3% more updates). **On the user's explicit order (time withheld) its
four-hour run `full-14400-f2-20261102-01-01` started at time withheld** (`support/run_full_pkg.sh`, the frozen package's own
code, 14,400 s, both scorers). **Result (date withheld): val_bpb 0.695879, CORE 0.358563** (above; best local
four-hour BPB and CORE on record). Package `artifacts/submission-f2-20261102-01/` is the submission candidate; submission
remains the user's decision. Not pushed, not submitted.

**Risks and open items.**
- Probe evidence only. Late-phase trajectory noise between two late-only probes that share everything to progress 0.75 is
  ~±0.01 CORE (q2 vs q3a), so q2's +0.0135 over c0 is ~1-1.5 noise units; the robust part (both runs) is BoolQ, CoQA, OBQA,
  PIQA, ARC-E up; CSQA, wikidata, jeopardy down.
- BoolQ: the probe failure was a "no" prior (fixed: P(yes) 0.43 -> 0.63); the four-hour failure is previous-answer copying,
  which the q2/q3a traces show rising (0.68 vs 0.58). The four-hour BoolQ gain may be smaller.
- CSQA: the 10x late i.i.d.-letter dose turns shot-letter copying into anti-copying; probe CSQA falls; four-hour CSQA
  anti-transfers (the anti-copying d22x model had the best four-hour CSQA), so the four-hour sign is open.
- Dyck: the bank-bound fix is worth +0.26 Dyck at 1,800 s; at four hours it pays only if the 65536 bound hurt 152c's
  four-hour Dyck too (152c's official per-task result is not visible; run 148's four-hour Dyck was 0.96).
- Budget: the late reformatted share doubles (~4.5% -> ~9.4% of late kept text; ~+1.2% of all text); BPB cost +0.0010 at
  1,800 s.
- Early-warmup bifurcation (q1): any change that shifts the early stream can send a run into a worse regime; f2 is
  late-only, so its warmup is f0's bit for bit, but f0 itself (POOL_MAX 16384) has only the probe's warmup as evidence
  (identical to 151p-01's and 152c's first 300 batches).
- Compliance: every new item is the shard text's own (selection, masking of options, reordering, repetition); keys are the
  documents' own letters, rotations relabel with the key following its option; the yes/no session answers follow the
  supply's own yes share (R153_YN_NATP, no CORE-derived clamp); nothing from CORE enters training (the traces are analysis).

**Checks run.** CPU: patch default-off equivalence (stream hashes), late-only early-stream identity (1,000 batches), lane
audits at 1,800 s and four-hour horizons, package builds with the builder's AST/config/CPU-main checks (152c regression
byte-identical), `prepare.py check` on the root train.py (`make check`, with the runtime-deps path) and on run 153's
train.py/inference.py and the f2 package (all pass), `ruff` clean on the new support scripts (the inherited source and the
copied package builders carry the same E741 names as runs 151/152). `runner.py validate` fails on the known ledger gap
("Run folders and ledger IDs must match": the ledger stops at run 86).

## : official crash of 152c, Dyck at four hours, CORE / BPB gap (user's order , five hours)

### Official crash `USER_TRAINING_CRASHED ... nrt_tensor_allocate Failed to allocate nrt tensor UNNAMED` (CPU forensics of our logs)

- In every run of the 152c line, the loop exit allocates **1,038,090,240 B per rank** (= 55 Muon chunks x 9,437,184 bf16
  = all 22 layers' matrices, 10 x 1536² per layer) and the first attempt **fails on 63 of 64 ranks**
  (`TDRV:dmem_alloc_internal ... (1038090240 bytes)`, then the official message text `NRT:nrt_tensor_allocate Failed to
  allocate nrt tensor UNNAMED`); locally the allocator's retry recovered it. f2 four-hour: time withheld launch -> time withheld,
  i.e. at the end of training, before the fp8 encode / late EMA / store / save, so a failure there leaves no checkpoint.
- Present in: 152c and 152d package runs, run 153 probes c0/q1/q2/q3a, f2 four-hour (63 each). Absent in: 152a, every
  run 151 and run 150 attempt, run 148 four-hour, run 119 fp8x2ng-01 (the last upload that scored officially; its only
  failures are the recoverable 512 MiB startup retries, which 148 and f2 share).
- Cause: 152c's `R152_OPT_GATHER_W=1` makes the Muon weight all-gather land in the stale fp32 live buffer, so
  `materialize_live150()` must `clone()` the gathered bf16 weights before casting them into the live buffer they overlap,
  at the fullest point of the run; before 152c the gathered weights lived in the gradient buffer and the copy needed no
  allocation. Official clock time withheld on date withheld is consistent with the end of training of 152c (`sub-313ef7c0`, submitted
  ~time withheld) if the official run started ~time withheld (start time not visible here).
- **Fix (patch_qa153.py section 12; source 497674dc):** at the loop exit only, the copy goes into a bf16 view of the dead
  Muon gradient buffer (`grads_buf`, 2.42 GB fp32 per rank; `publish_masters` already all-gathers into it right after),
  after a device synchronize; refused (old clone) if the view would overlap the source or destination. Training is
  untouched. CPU unit test `support/test_end153.py`: scratch path == clone path bit for bit, refusals correct.
- **Package `artifacts/submission-f2s-20261103-01/`** (f2's env on source 497674dc): train.py 894,944 B sha256
  ee50c6ca…, inference.py 8f310afc…; frozen switches identical to f2's; 12-update CPU losses and host-table hash identical
  to f2's (builder checks pass). Expected official training identical to f2's four-hour run (val_bpb 0.695879, CORE
  0.358563 locally) with no end-of-loop allocation.

### Dyck at four hours (device traces, read-only)

- Paired four-hour traces (`artifacts/traces-f2-vs-r148-4h-dyck-wino.txt`, `support/dyck_pair.py`): Dyck f2 0.838 vs
  r148 0.960 (140 items only r148 right, 18 only f2 right) and vs r119 0.986 (157 / 9). 152 of f2's 162 errors are the
  right number of closers with a wrong bracket type, typically repeating the previous closer (gold `> > ]` -> `> > >`,
  `> )` -> `) )`); accuracy by gold length 1/2/3 tokens f2 0.88/0.86/0.76, r148 0.99/0.96/0.92. Winograd and Winogrande:
  f2 == r148 (0.659 / 0.573): their loss against run 119 predates runs 151-153.
- 1800 s probes do not show the four-hour loss (probe Dyck 148 0.901, 150 0.885-0.894, 151p 0.881, c0 0.887, q2 0.897). Confound in run 153's earlier attribution: every low-Dyck probe (151-nm 0.526, 152a 0.617, 152c 0.624) was a frozen
  PACKAGE run with POOL_MAX 65536, every good one a SOURCE run with 16384; f2's four-hour is a package run with 16384. Scoring path ruled out (152c's checkpoint through the source code: identical 0.624).

### Predeclared `pkgcheck-1800-f2s-probe-20261103-01-01` (frozen f2s package, probe-reserve copy)

- Copy `artifacts/pkgtest-f2s-probe-20261103-01` (train.py 2332fd87…: f2s + `R119_HOSTMEM_RESERVE='100'`,
  `R119_NGRAM_BUILD_AT='0.83'` in the frozen table, q2's probe values), launcher `support/run_pkgcheck.sh` (run 152's,
  ids changed), BUDGET=1800, both scorers, 64 ranks LNC2, seed 42, same data order as q2 (package numerics part from the
  source after a few updates, as in runs 151/152).
- Crash fix PASS iff all phases complete (rc 0), the `(153) loop exit: live copy via the dead gradient buffer` line is
  printed and no `(1038090240 bytes)` failure appears; otherwise the fix fails and f2s is not a candidate.
- Dyck (package with bound 16384 at 1800 s): <= 0.70 -> the frozen package's training path itself lowers Dyck (package
  vs source becomes the lead); >= 0.85 -> the bound explained the probe-scale loss and the four-hour loss has another
  cause. CORE is read against q2 (0.252098) as a package replicate (late-only design noise ~±0.01).
- Store ruled out: the f2 checkpoint scored by a diagnostic copy with store v2.1 off (`ready()` False at both mixing sites)
  gives the identical Dyck predictions on all 1,000 items (0.838).

### Package builder bug: every run-150..153 package trained on a different stream (found , CPU)

- CPU stream hashes (`support/stream_hash.py`, rank 0, 1,200 batches to progress 0.9): the f2s package (no env) and
  source 497674dc + f2-4h.env each reproduce themselves exactly but never agree; per-row hashes
  (`support/stream_rows_dump.py`) part at batch 4, row 4, where source+env lays a bracket item (`Input: ( < > ... Output:
  ) ...`) and the package an ordinary document. Every module-level constant is identical (`support/cfg_dump.py`, 627).
- Cause: the builder's dead-code fold (`support/pkg/package_152b.py fold_consts`) treats any name assigned once whose value
  is `[]` or `{}` as a falsy constant. `_DROPPED_SPANS: list = []` is filled at run time by R119_BRACKET_ALL (bracket spans of
  the documents the selection drops), so `if _DROPPED_SPANS: spans += _DROPPED_SPANS; _DROPPED_SPANS.clear()` was deleted:
  every package lost those bracket items (and appended to the list for the whole run without draining it). Affected:
  every 151/152 package (151-nm, 151-safe, 152a/c/d: submitted 152c `sub-313ef7c0`), f0/f2/f3/f2s and the f2 four-hour run. Not affected: run 119's packages (older builder; `sub-411229e3`), and every source run (148 four-hour, all probes). The package-only low Dyck (151-nm 0.526, 152a 0.617, 152c 0.624 vs 0.85-0.90 in source probes) and f2's four-hour
  0.838 vs r148's source-run 0.960 follow; run 153's attribution of the probe Dyck loss to R151_POOL_MAX was confounded with
  it. The loss traces of runs 151/152 that "part from the source at update 4" are this stream change (f2s vs q2: losses
  equal at updates 0-3, part at 4), not package numerics.
- Fix: `fold_consts` excludes names mutated in place (method calls .append/.extend/.clear/..., item assignment). With the
  fix only true config containers fold (COUNT_ORDERS, OM_ORDERS, GCM_ORDERS, SPD2_RNB, XOLT_SKIP, COUNT_SLOTS).
- **Package `artifacts/submission-f2b-20261103-01/`** (f2-4h.env on source 497674dc, fixed builder): train.py 895,045 B
  sha256 c061135f…, inference.py 8f310afc…; builder checks pass; **CPU stream identical to source+env at every 100-batch
  checkpoint through 1,200 batches (final 1056e4d8…)**. Gate script `support/submission_gate.sh` (size, full-size stream
  equality, no fold on mutated containers, device run complete with no allocation failure after update 10, HBM reserved
  peak <= 21.98 GiB, device run of the same bytes).
- `pkgcheck-1800-f2s-probe-20261103-01-01` (bugged stream) was stopped at ~update 400 (time withheld, SIGTERM, rc 1, phase
  training; kept as stopped evidence) in favour of the f2b check.

### Predeclared `pkgcheck-1800-f2b-probe-20261103-01-01` (launched )

- Copy `artifacts/pkgtest-f2b-probe-20261103-01` (train.py cc46fb05…: f2b + q2's two probe-reserve values), BUDGET=1800,
  both scorers. Its stream is q2's (same switches; probe-reserve values do not touch the stream).
- Crash fix PASS iff all phases complete, the `(153) loop exit` line is printed and no allocation failure after update 10.
- Stream fix: losses equal to q2's at updates 0-40 (q2's 9.8405 at update 4, 8.0957 at 10) -> the package reproduces the
  validated source run; Dyck >= 0.85 expected (q2 0.897). CORE read against q2 0.252098 (equal if the device is
  deterministic run to run).
- Device confirmation of the stream fix (time withheld): the f2b package run's logged losses equal q2's (source 8f6af37b + q2.env)
  at every logged update 0-100 (10.3976 ... 9.8405 at 4 ... 3.9342 at 100); the bugged f2s package had parted at update 4.

### Predeclared four-hour run `full-14400-f2b-20261103-01-01` (user's order ~ Z: launch once the best combination is ready)

- Package `artifacts/submission-f2b-20261103-01` (train.py c061135f…, inference.py 8f310afc…) via `support/run_full_pkg.sh`,
  14,400 s, 64 ranks LNC2, seed 42, both scorers; started by a waiter only if the f2b probe completes with rc 0, prints the
  loop-exit copy line, has no device allocation failure after update 10 and a reserved HBM peak <= 21.98 GiB.
- Why this combination: it is f2 (best local four-hour, 0.695879 / 0.358563) with the two defects removed (end-of-loop
  990 MiB allocation; the lost R119_BRACKET_ALL bracket items), and nothing untested at four hours. The other levers found
  today are each ~-0.001 BPB, late-acting, and cannot be decided by probes (WD x0.75, LR constants: portal results pending;
  bitwise speed: not yet built; late bracket replay R153_BRACKET_LATE: built, CPU only).
- Expectation: training up to the bracket items identical to the source configuration q2's at four hours; val_bpb ~0.695-0.697
  local (f2 0.695879 +- ~0.001); Dyck back toward source-run four-hour values (148: 0.960; 119: 0.986) => CORE ~0.364-0.366
  local (f2 + 0.0055..0.0067); no end-of-loop `(1038090240 bytes)` failure. CORE 0.38 and val_bpb 0.685 are NOT expected
  from this run (see `artifacts/helpers/core-gap-analysis.md`, `bpb-gap-analysis.md`).

### Source f8c56185 = 2de6ff1f + `patch_qa153.py` sections 1-13 (CPU)

- Section 13 `R153_BRACKET_LATE=k` (+ `R153_BRACKET_LATE_DELAY`, default 8 reader batches): from R151_LATE_FROM each new
  bracket item gets k extra repeats, in both packers. A first version keyed to BRACKET_DELAY/2 and patched into the intact
  packer only did nothing (hash equal with the switch on); fixed. Stream hashes (`artifacts/checks-20261103/`): switch off
  == 497674dc / f2's source+env at every checkpoint through 1,200 batches; switch on equal through batch 1,000 (late start
  at ~1,001) and different after. f2b (package of 497674dc) is unaffected. Not used in any device run yet.

### -05:5xZ `pkgcheck-1800-f2b-probe-20261103-01-01` (frozen f2b package, probe-reserve copy): crash fix and stream fix PASS

- Losses equal to q2's (source) at every logged update 0-1,110; from ~1,115 (LR leaves 1.0: the cooldown follows charged
  wall-clock progress, so step-time differences change the LR per step) they differ in the 3rd-4th decimal. 2,023
  updates (q2 2,024), training 1,656 s; **val_bpb 0.799686 (q2 0.799543)**.
- Loop exit: `(153) loop exit: live copy via the dead gradient buffer (1,038,090,240 B, no allocation)`; **no
  `(1038090240 bytes)` failure** (q2: 63 of 64 ranks); every later phase (fp8 encode, late EMA 4 samples, store build,
  export, save, public BPB) completed. The only allocation failures are 131 recovered 512 MiB segment refills (same as f2's
  four-hour run; run 119's officially scored run had 382, 66 after update 10). The gate's allocation criterion was
  corrected to "no failed size other than 512 MiB segment refills" (the earlier "none after update 10" would refuse run 119).
- cs_algorithms shows no bugged-vs-source effect at 1800 s (bugged packages 0.413-0.426, source 0.406-0.432), so the
  four-hour forecast for f2b is Dyck +~0.12 (+0.0055 CORE) with the rest as f2.
- **CORE 0.250382** (q2 0.252098; `artifacts/core-f2b-probe-vs-q2.txt`): Dyck 0.881 (q2 0.897; bugged packages 0.53-0.62),
  every task within the late-phase divergence of two runs that share the stream (largest: BoolQ −0.030, LSAT +0.022,
  Winogrande −0.017). Records `artifacts/attempts/pkgcheck-1800-f2b-probe-20261103-01-01/` (stopped f2s attempt:
  `artifacts/attempts/pkgcheck-1800-f2s-probe-20261103-01-01/`). Checkpoint kept until after the four-hour run.

### four-hour `full-14400-f2b-20261103-01-01` started (waiter: probe checks passed; reserved peak 21.973 GiB)

### Next four-hour run (user's order ~ Z: launch a better run right after f2b's results), predeclared before them

- Source 56dddcb3 = 2de6ff1f + `patch_qa153.py` sections 1-14 (section 14: `R153_WD_MULT`, default 1, `0.0299 * 1.0 ==
  0.0299`). Candidates (fixed builder, gate-checked before launch):
  - **f4** = f2-4h.env + `R153_BRACKET_LATE='2'` (late bracket replay; CPU stream equal to f2's to the late start);
  - **f4w** = f4 + `R153_WD_MULT='0.75'` (Muon WD 0.0299 -> 0.022425).
- Rule: f4 if f2b's four-hour Dyck < 0.97; WD x0.75 (f4w) only if run 141's official result (`sub-69569500`, WD x0.75 on
  maxcore-04) shows lower BPB without a crash (WD x0.5 with MATRIX_LR x0.75 diverged officially, sub-dfabca33, and this
  stack's backbone matmuls are fp8, so larger weights carry a saturation risk); if Dyck >= 0.97 and no portal evidence, f4
  (low risk). The run is launched by script right after f2b's CORE is written, after the gate's CPU checks pass.
- **Withdrawn (~time withheld, user's order):** no preparation of the next run before f2b's results; the next candidate is to come
  from f2b's results, per-example traces and an analysis of the top three entries (goal: composite < 0.025, i.e. val_bpb
  < 0.685 and CORE > 0.38). The f4/f4w builds were stopped and their unchecked outputs moved out of `artifacts/`;
  `support/f4-4h.env`, `support/f4w-4h.env` and source 56dddcb3 (sections 13-14 default off) remain, unused.

### Result `full-14400-f2b-20261103-01-01` (-~): crash fix PASS at four hours; worse than f2 on both metrics

- All phases complete; 17,470 updates (f2 17,473); training 14,022.6 s, charged 14,163.2 s (local end phases 140.6 s of the
  ~381 s reserve; on the organizers' ~0.85 GB/s disk ~+118 s more). Loop exit: `live copy via the dead gradient buffer
  (1,038,090,240 B, no allocation)`, **0 failures of that size** (f2: 63 of 64 ranks); only the 132 512 MiB startup refills.
- **val_bpb 0.699419 (f2 0.695879, +0.0035); CORE 0.354626 (f2 0.358563, −0.0039)** (`artifacts/core-f2b-4h-vs-f2.txt`):
  Dyck 0.838 -> 0.972 (+0.134, as predicted), but CSQA −0.070, CoQA −0.043, LSAT −0.044, repeat_copy −0.06 (2 items),
  ARC-E −0.014, cs_algorithms −0.019; ARC-C +0.022, Winogrande +0.028, LAMBADA +0.024. Local composite 0.0751 vs f2 0.0663.
- Reading: restoring R119_BRACKET_ALL's bracket items fixes Dyck but costs held-out BPB (bracket tokens displace natural
  text) and, in this sample, most other tasks (n = 1 per arm: CSQA's four-hour swing alone is ~0.07 between runs). The
  "bug" stream is the better four-hour stream. CPU: source 56dddcb3 + f2-4h.env + `R119_BRACKET_ALL=0` reproduces f2's
  (bugged-package) stream exactly over 1,200 batches (final c053470c...), so f2's stream can be run deliberately.

### Trace analysis (f2b all 22 tasks, r148 and r119 all 22; `support/core_headroom.py`, `trace_mech.py`)

- Span/LM tasks: the dominant error is a wrong first token with different content (r148: Jeopardy 0.67 of items, LAMBADA
  0.51, CoQA 0.50, wikidata 0.41, SQuAD 0.27): knowledge/comprehension, BPB-bound. Format-only classes are small (CoQA
  case-only 0.042-0.050, space/punct 0.033-0.037; SQuAD "starts later in the gold" 0.030, "drops the article" 0.020, "number
  vs word" 0.029; Jeopardy case-only 0.032-0.042): about +0.013 CORE if every one were fixed.
- MC position priors give nothing (cross-fitted removal changes accuracy by −0.06..+0.01); near-miss shares 0.01-0.10.
- **CSQA is letter copying from the shots:** r148 P(pred == last shot's letter) 0.424 vs P(gold == last) 0.276, pick
  rate rising from 0.022 (letter shown 0 times) to 0.669 (5 times); 307 of 721 errors copy the last shot (upper bound 0.661
  accuracy vs 0.410). f2b: copy 0.337, 242 of 711 errors (upper bound 0.616 vs 0.418), C over-picked (0.52 vs 0.40 gold). This is the largest recipe-addressable item (up to ~+0.011-0.014 CORE).
- BoolQ (f2b) says yes 0.536 vs gold 0.622.

### Source 03b67eea = 2de6ff1f + `patch_qa153.py` sections 1-15; predeclared four-hour `full-14400-f5-20261103-01-01`

- Section 15 `R153_QAMC=f` (BORDERLINE: cross-document distractors; user's green light "I talked with AWS", flagged for the
  organizers' review): from the late start a hash-selected fraction f of the (cap-surplus) qa2short items becomes a keyed
  item: its own passage/question, its own answer, three same-shape answers (number/capitalised/lower case, word count <= 4)
  from other documents' qa2short items (bounded bank; none equal to/containing/contained in the gold or in the question),
  all four rotations, through the letter sessions (i.i.d. letters, letter or option-text form) as lane "qamc" under a
  required late cap. CPU: off == f2's stream (c053470c...) through 1,200 batches; on (f 0.1, cap 1.5%) == f2's through the
  late start (batch 1,000) and different after (846cb22d...); qamc share 1.4995% of late kept text (natural MC lane:
  269,788 late chars vs qamc 196,200); samples in `artifacts/checks-20261103/qamc-samples.txt`.
- **f5** (`support/f5-4h.env` = f2-4h.env with `R119_BRACKET_ALL='0'`, `R151_LANE_CAPS_LATE='mixedqa:0.0435,qamc:0.015'`,
  `R153_QAMC='0.1'`): f2's exact stream to the late start (bit for bit, deterministic device; the time-based cooldown
  diverges from mid-run), crash fix, QA-built MC practice late. No probe (four-hour CSQA, the target, is at chance at
  1800 s; stream safety is CPU-proven); launched by a gated script (package stream == 846cb22d..., fold check).
- Expectation: BPB ~f2 + ~0.0006 (1.5% more late reformatted text); CSQA letter copying down (traces), CSQA and the MC
  letter task up; target CORE >= f2's 0.3586 + 0.005. Decision: keep the lane if CORE rises by > 0.003 at BPB <= f2 +
  0.0015, read with paired f2/f5 traces.

### Submission candidate f2r (CPU-checked; no new device run needed for its training behaviour)

- `artifacts/submission-f2r-20261103-01/` = `support/f2r-4h.env` (f2-4h.env with `R119_BRACKET_ALL='0'`) on source 03b67eea
  (sections 13-15 off): train.py 895,347 B sha256 954ba31a..., inference.py 8f310afc...; builder checks pass; fold check
  clean; **package stream == f2's four-hour stream over 1,200 batches (final c053470c...)**. With the deterministic device
  this trains as f2 did (0.695879 / 0.358563 locally) up to the time-based cooldown divergence, and its loop exit takes
  the no-allocation path validated in the f2b probe and four-hour run.

### Four web reviews and the f6 candidate ( Z; CPU only)

- Reviews (Opus agents, web + repo): `artifacts/helpers/web-mc-commonsense.md`, `web-reading-qa.md`, `web-symbolic.md`,
  `web-cross-task.md`; merged plan `artifacts/helpers/next-run-plan-20261103.md`. Common conclusion: layout levers add about
  +0.005 to +0.015 CORE over the 22 tasks; 0.381 also needs about −0.01 BPB; the four-hour gains came from removing answer
  biases, and extra late format dose is saturated (q3a < q2). BoolQ copying is real within each gold class (f2: P(yes)
  0.248 vs 0.410 for gold no after a no/yes shot; 0.647 vs 0.758 for gold yes).
- Source e5b36575 = 2de6ff1f + `patch_qa153.py` sections 1-18 (all new switches default off):
  - 16 `R153_HOWTO_LATE` / `R153_HOWTO_FRAC`: late repeats of how-to/tutorial documents (2.65% of documents, 3.3% of
    characters on shard 01234), hash-selected fraction;
  - 17 `R153_MCL_MAX_LATE`: late letter sessions up to n items (same items);
  - 18 `R153_BRACKET_ALL_LATE`: R119_BRACKET_ALL's dropped-document bracket items from the late start only.
- CPU stream checks (1,200 batches to 0.9): f5's env on 43c0ec2d and e5b36575 == f5's stream (846cb22d); f5 + BRACKET_ALL=1 +
  BRACKET_ALL_LATE=1 == f5 through batch 1,000, different after; sections 16-18 off == unchanged.
- Late composition (200 late batches, rank 0): arithmetic replay +30.6k chars (+0.24% of late text); how-to repeats 52
  documents (FRAC 0.5); R153_BRACKET_LATE alone touched only 12 bracket documents (too small with BRACKET_ALL=0, hence 18).
- **f6** (`support/f6-4h.env` = f5-4h.env + `R119_BRACKET_ALL='1'`, `R153_BRACKET_ALL_LATE='1'`, `R153_BRACKET_LATE='2'`,
  `R153_QA_REPLAY='extqa,arith'`, `R153_HOWTO_LATE='1'`, `R153_HOWTO_FRAC='0.25'`, `R153_MCL_MAX_LATE='14'`): f2's stream to
  the late start. Final choice after f5's result (qamc kept only if f5 is not worse than f2 beyond noise).
- Package `artifacts/submission-f6-20261103-01/` (f6-4h.env on e5b36575, fixed builder): train.py 898,887 B sha256 266729ea...;
  builder checks pass; fold check clean; **package stream == source+env (final 5ed76410...)**, equal to f5's/f2's through the
  late start. Late composition (200 late batches): 88 bracket documents with late repeats (vs 12 without BRACKET_ALL_LATE),
  19 how-to repeats, arithmetic +33k chars. Checks in `artifacts/checks-20261103/`.

### Architecture reviews and source 69655f15 (sections 1-19), ~

- Reviews `artifacts/helpers/arch-backbone.md`, `arch-memory.md`, `arch-optim.md` (web + repo, CPU): no lever near −0.01 BPB in
  the time left; combined −0.004 to −0.008 at best. Selection and schedule in `artifacts/helpers/next-run-plan-20261103.md`.
- Section 19 `R153_ROW_LR_FLOOR=f` (default 0): the host-table rows' Adam step uses max(lrm, f). Off: the parent's
  expression. Probe config `support/rlf.env` (q2.env + 0.4) / `rlf-probe.env`: paired with q2 until lrm < 0.4.

### FINAL stacked four-hour candidate (user's order ~ Z: one stacked run with every improvement)

- **f7** (`support/f7-4h.env` = f6 + `R153_ROW_LR_FLOOR='0.4'`): f2's stream to the late start + crash fix + qamc + late
  BRACKET_ALL items (+2 repeats) + late arithmetic replay + late how-to repeats (quarter) + letter sessions <= 14 late + row
  LR floor 0.4. Package `artifacts/submission-f7-20261103-01/` train.py 899,063 B sha256 e73b458f...; stream == 5ed76410...
  (= f6's source+env); fold check clean. **f7n** = the same without qamc: train.py 897,193 B sha256 9da803b0...; stream ==
  2457f21e... (= f6n's source+env). Device-check copies `artifacts/pkgtest-f7{,n}-probe-date withheld-01`.
- Predeclared rule (`support/final_run.sh`, running): f7 if f5's CORE >= 0.356563 and val_bpb <= 0.697379, else f7n; then a
  1800 s package device check (complete rc 0, loop-exit copy line, no failed allocation other than 512 MiB refills,
  reserved peak <= 21.98 GiB, val_bpb <= 0.8025, CORE written); then the four-hour run of the chosen package.
- Single-table estimate given to the user (local): val_bpb ~0.6965 (0.6952-0.6974), CORE ~0.371 (0.361-0.381), composite
  ~0.050 (best 0.035); expected official ~0.045 (best ~0.030) vs 3rd place 0.0260 and 4th 0.0564.

### Result `full-14400-f5-20261103-01-01` (-): best four-hour CORE; the QA-built MC lane kept

- All phases complete (rc 0); losses equal to f2's at every logged update to 8,860 (deterministic device, same stream), then
  the time-based cooldown divergence; late-phase training loss −0.0059 vs f2 (375 logged steps). Loop exit via the dead
  gradient buffer (no allocation). 9,767 qamc bundles built in the late phase.
- **val_bpb 0.696252 (f2 0.695879, +0.0004); CORE 0.361754 (f2 0.358563, +0.0032)**; local composite 0.0623 (f2 0.0663)
  (`artifacts/core-f5-4h-vs-f2.txt`): CSQA +0.033, BoolQ +0.026, SQuAD +0.013, ARC-C +0.010, PIQA +0.014, Winogrande +0.044,
  Winograd +0.029, Dyck +0.029; CoQA −0.038 (0.28-0.32 across four-hour runs; f2 the high one), OBQA −0.019, repeat_copy
  −0.06 (2 items), COPA −0.02.
- Traces (CSQA, BoolQ, CoQA, Dyck; `out/full/full-14400-f5-20261103-01-01/traces-182699eb`): CSQA accuracy 0.473 -> 0.500
  (151 vs 119 flips); the letter distribution now follows the golds (D 0.087 -> 0.182 vs 0.192), accuracy when the gold is not
  the last shot's letter 0.419 -> 0.451, last-shot copying 0.378 -> 0.364. BoolQ 0.692 -> 0.702 (yes rate 0.58 -> 0.69 vs gold
  0.62). Dyck 0.838 -> 0.867.
- Decision (predeclared rule, and the user's order to stack everything): the final run is **f7** (with qamc). Its first
  device check attempt `pkgcheck-1800-f7-probe-20261103-01-01` was refused by the launch guard (/mnt below 400 GiB; nothing
  ran); three scored probe checkpoints are pruned with receipts and the check runs as attempt 02, then the four-hour run.
- **Final candidate changed to f7b** (user ~time withheld Z: make f7 better; the queued f7 check was withdrawn before it started):
  `support/f7b-4h.env` = f7 with `R153_QAMC='0.2'` and the qamc late cap 2.5% (f5: the lane worked, CSQA 0.473 -> 0.500,
  BPB +0.0004, 38% of CSQA errors still last-shot copies; at 1.5% the lane was cap-bound). CPU: qamc 2.48% of late kept
  text (1,876 bundles vs 971), natural MC lane unchanged; package `artifacts/submission-f7b-20261103-01/` train.py 899,063 B,
  **stream == source+env (bef586a1...)**, fold check clean, size 902,316 B. A first gate refusal was a gate bug (an empty
  fold-check line counted as content; fixed). Device check `pkgcheck-1800-f7b-probe-20261103-01-01` started time withheld;
  the four-hour run `full-14400-f7b-20261103-01-01` follows if it passes (`support/final_run_f7b.sh`).
- f5 full traces (`out/full/full-14400-f5-20261103-01-01/traces-7953abf0`; headroom `artifacts/core-headroom-f5-4h.txt`):
  no new large fixable class; Dyck's remaining errors are wrong closers (the late bracket items target them).
- Device check `pkgcheck-1800-f7b-probe-20261103-01-01` (time withheld Z): all phases complete, loop exit via the dead gradient
  buffer, 2,036 updates, **val_bpb 0.798370** (q2 0.799543, f2b check 0.799686), **CORE 0.249611** (q2 0.252098; probe-scale
  noise ±0.01): CSQA +0.185 centered (0.022 -> 0.208: the doubled QA-built MC practice teaches letter answering early),
  BoolQ −0.084, PIQA −0.034, Dyck −0.108 (f2's stream has the bracket items only late). Gate passed.
- Four-hour `full-14400-f7b-20261103-01-01` started time withheld and was **killed at time withheld (rc 143, phase training)**: the
  Claude session whose background task had exec'ed the runner ended. No training happened; records kept
  (`artifacts/attempts/full-14400-f7b-20261103-01-01/`).
- **Attempt `full-14400-f7b-20261103-01-02`** on the user's order, launched detached (setsid/nohup, own session), package
  checksums re-verified: started time withheld.
