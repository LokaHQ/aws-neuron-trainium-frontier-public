# BPB gap analysis: from f2 (local 0.695879) toward official 0.685

date withheld ~time withheld. This is CPU-only desk analysis: I read reports, logs and JSON and ran no device work, training or scorers. Paths are relative to the repository root. `R` means `autoresearch/runs/`.

## 0. Numbers first

| Quantity | Value | Source |
|---|---|---|
| f2 four-hour result | val_bpb **0.695879**, CORE 0.358563, **17,473 updates**, 18.32 B tokens, charged 14,161.4 s of 14,400 | `R153-qapack-152/report.md:269-277`; `R153-qapack-152/out/full/full-14400-f2-20261102-01-01/train.log:5600-5608` |
| f2 HBM peak, rank 0 | allocated 19.244 GiB, reserved 21.949 GiB; 2 recovered retries; 0 OOMs | same train.log:3302 |
| f2 host | 16 heads x 201,326,592 rows x 64 = 206.16 B fp8 table params; /dev/shm 344 GB; MemAvailable ~950 GB; max RSS 439 GB | train.log:272-274, 5383 and the `time` block |
| f2 n-gram store | 268.0 M of 268.4 M slots (load 0.9995); **474.8 M candidates offered** for those slots; 30.0 B tokens counted; in-run fit **0.67558 -> 0.67102 (-0.0046)**, 3.5% hit positions at 93.9% right | train.log:5595 |
| f2 checkpoint | 210,716,915,343 B; non-parameter 1,072,955,648 B (cap 1,073,741,824: 0.79 MB headroom) | train.log:267; report :295 |
| Local -> official BPB offset (7 pairs) | **mean -0.0001, median -0.0001, sd 0.0018**; range -0.0034 to +0.0018 | §1 |
| Local -> official CORE offset (7 pairs) | **mean -0.0041, sd 0.0042** | §1 |
| f2 expected official | BPB **0.6958 +/- 0.0018** (all pairs); **0.6925** if fp8x2ng's -0.0034 is structural (one pair) | §1 |
| Gap to 0.685 | **-0.0075 (optimistic offset) to -0.0108 (central offset)** in BPB | |
| Update-count scaling | **-0.029 BPB per doubling of updates** (range -0.020 to -0.033); 1 % of step time ~ 0.0004 BPB | §2 |
| Composite fit (date withheld, still valid at date withheld) | 0.97425493·BPB − 1.36721737·CORE − 0.12145863; f2 local 0.0663, official estimate 0.061-0.072 | `R153-qapack-152/report.md:287-292` |
| Time left | Reservation ends date withheld, about 30 h from now: **2 four-hour local runs plus probes, or 3 with no probes**. The portal is unlimited, but its turnaround is slow: sub-313ef7c0 was still not on the board after 9 h | AGENTS.md:82 |

**Verdict up front:** official 0.685 is **not reachable on the evidence**. Every measured, unspent lever adds up to about **-0.003 to -0.006** (central about -0.004). With f2's own official draw, that gives roughly **0.689-0.693** official (0.6875 at the optimistic end). Reaching 0.685 would need either the optimistic -0.0034 offset to repeat **and** every lever below to land at its upper bound, or a new lever as big as store v2 or the 16-head tables (-0.005 to -0.008). No such lever is in our records.

## 1. Local vs official offset

| Run / attempt | local BPB | official BPB | Δ BPB (off − loc) | Δ CORE | Source |
|---|---|---|---|---|---|
| 31 | — | — | −0.0012 | −0.0015 | `R55-hostmem-77b/report.md:63` (quotes run 31's offsets) |
| 46 `sub-84847d08` | 0.731434 | 0.733276 | +0.0018 | −0.0048 | `R55-hostmem-77b/report.md:63` |
| 92 `sub-ffee0d51` | 0.715222 | 0.7151 (4 dp) | −0.0001 | n/a | `R92-engram-unet-87/artifacts/official-submission-20261026-01.json` |
| 99 | — | — | within 0.0006 | −0.0104 | `R103-layouts-noom-97/report.md:53` |
| 103 `sub-2a469d4b` | 0.715926 | 0.715791 | −0.0001 | −0.0025 | `R103-layouts-noom-97/artifacts/official-submission-20261026-01.json` |
| 119 maxcore-02 `sub-58984305` | — | 0.720360 | +0.0008 | −0.0090 | `R119-autodata-103/artifacts/official-submission-20261029-05.json` (`maxcore02_gap`) |
| 119 maxcore-04 `sub-38a38700` | 0.718506 | 0.720008 | +0.0015 | −0.0022 | same file |
| **119 fp8x2ng-01 `sub-411229e3`** | 0.711528 | 0.708085 | **−0.0034** | +0.0014 | `R148-best-147/report.md:10,82` |

- No other pair exists. The 128-145 blind uploads have no local twin, and 152c (`sub-313ef7c0`) has no official result yet (`R152-speed-151/artifacts/official-submission-20261102-01.json`: `official_result: null`).
- **The BPB offset is centred on zero, with sd 0.0018.** The only pair on our current line (fp8 tables plus n-gram store) is the −0.0034 outlier. One sample cannot tell a structural effect from noise.
  - Plausible structural sources: faster official hardware giving more updates (−0.0034 = +8.5 % updates on the −0.029 line), or table and store effects. Plausible noise source: trajectory noise of ±0.001-0.002 (`R152-speed-151/report.md:172`).
- **CORE is lower officially, by about 0.004 on average.** In the composite that costs about +0.0057.
- **Recommendation: submit the f2 package now** (`R153-qapack-152/artifacts/submission-f2-20261102-01/`).
  - It is the only measurement that resolves the offset for this line.
  - Its estimated composite (0.061-0.072) beats our board entry (0.084920).
  - Its HBM (19.24/21.95 GiB) is below fp8x2ng's officially proven 19.61/21.93 (`R151-stack-150/report.md:97-105`).

## 2. Update-count scaling on this stack

| Evidence | Δ updates | Δ BPB | Implied slope (per doubling) | Source |
|---|---|---|---|---|
| Probe q2 (2,024 upd, 0.799543) -> four-hour f2 (17,473, 0.695879), same config | x8.63 | −0.1037 | **0.0333** | `R153-qapack-152/report.md:213,275` |
| Probe best-a-01 (1,762, 0.807377) -> four-hour best-a-full-01 (15,250, 0.702143) | x8.65 | −0.1052 | **0.0338** | `R148-best-147/report.md` (Results) |
| Probe fp8x2ng-01 (1,920, 0.808921) -> four-hour (16,644, 0.711528) | x8.67 | −0.0974 | **0.0313** | `R146-xolt3-hm8-119/artifacts/research/scaling.md:140` |
| 1800 s 151p-01 (2,031) vs fm3pa-03 (1,849), bitwise speedup only | +9.8 % | −0.0053 | 0.039 (line predicted −0.0039) | `R151-stack-150/report.md:63-70` |
| 1800 s 152c (2,083) vs 152a (2,020), bitwise speedup only | +3.1 % | −0.0024 | 0.054 (line predicted −0.0013; the rest is trajectory noise) | `R152-speed-151/report.md:161-172` |
| Four-hour 148 (15,250) -> f2 (17,473) | +14.6 % | −0.0063 | ≤0.032 (also store v2.1 −0.001 exp., QA/MC +0.0010, anneal +0.0005; residual −0.0008) | `R153-qapack-152/report.md:276-277` |

- **I use −0.029 per doubling as the central slope.** This is the repo's line value (`R150-fast-148/report.md`, MTP section; `R151-stack-150/report.md:70`).
- **The local slope at the 4 h end is probably lower: about 0.020-0.024.**
  - A power law L∞ + A·U^−α with α 0.3-0.5 puts the marginal slope at U = 17.5k at 0.55-0.71 of the 1800->14400 s average (0.031-0.034).
  - The 148 -> f2 decomposition fits 0.029 slightly better than 0.020, so I keep 0.020-0.033 as the range.

| Step-time change | Updates | Four-hour Δ BPB, central (0.020 / 0.033) |
|---|---|---|
| −3 % | +3.1 % | −0.0013 (−0.0009 / −0.0015) |
| **−5 %** | +5.3 % | **−0.0021** (−0.0015 / −0.0024) |
| **−10 %** | +11.1 % | **−0.0044** (−0.0030 / −0.0050) |
| −15 % | +17.6 % | −0.0068 (−0.0047 / −0.0077) |
| Needed for −0.011 from updates alone | **+30 % updates = −23 % step time** | not plausible (below) |

**Is speed headroom left? Little.** The 152 profile at 0.80 s puts device idle at only 92 ms/update (11.6 %) (`R152-speed-151/report.md:36-43,96-131`). Named residuals:
- systematic +10-15 ms late forward start on logical cores 2/3 (worth 5-10 ms);
- 7.2 ms RS-pack cat;
- 20.7 ms update-boundary `.cpu()` of 2 x 16 MiB;
- 8.8 ms hm8-code H2D.

The compiled wgrad already runs within 5 % of the TensorE floor (:103-105). A realistic 1-day gain is 1.5-3 % (−0.0006 to −0.0013).

**Unused budget.** Training stopped with 399 s of charge left (train.log, last step line). Finalization took about 160 s locally (charged 14,161.4). The reserve (15 s checkpoint + 336 s hm8 + 45 s n-gram; `R153-qapack-152/train.py:180,24179-24185,23637`) is sized for the organizers' 0.85 GB/s disk (run 80): 210 GB / 0.85 ≈ 248 s plus encode and EMA. That leaves a real margin of only about 80-110 s. Trimming it buys at most about +100 updates (−0.0002), and an over-budget official run is unrecoverable. **Not worth it.**

## 3. Lineage of the four-hour gains (local, unless marked)

| Step | Four-hour BPB | Δ | Attributed lever(s), measured magnitude |
|---|---|---|---|
| run 48 vs no memory | — | **−0.033** | first 34.4 B host tables (only clean with/without; `scaling.md` §5) |
| 103 (`sub-2a469d4b`) | 0.715926 (off. 0.715791) | — | reference |
| 119 maxcore-04 | 0.718506 | +0.0026 | CORE lanes (BPB cost; CORE +0.04) |
| 119 d22x-04-01 | 0.715719 | | 22 blocks, 34.4 B bf16 tables |
| **119 fp8x2ng-01** | **0.711528** (off. 0.708085) | −0.0042 vs d22x | fp8 2x tables (68.7 B) about −0.0031 (lane-confounded upper bound); store v1 −0.0011 (ablation 0.712663); 16,644 updates (`R146-xolt3-hm8-119/report.md:24-40`) |
| official one-constant variants on the maxcore bases | | | **SCALAR_LR x0.5 −0.0045** (140), **WD x0.5 −0.0023** (128), MATRIX_LR x0.75 −0.0017 / −0.0015 (129 / 137), floor 0 ~0 (130) |
| **148 best-a-full-01** | **0.702143** | −0.0094 vs fp8x2ng | store v2 **−0.0053** (re-score of fp8x2ng with the v2 store: 0.706215, `R148-best-147/report.md:32`); **16 x 3·2^26 hm8 tables about −0.0078 at matched updates** (= −0.0094 + 0.0053 − 0.0037 update deficit; screens h16r3l −0.024 loss, `:45`); 15,250 updates (−8.4 %, +0.0037) |
| **153 f2** | **0.695879** | −0.0063 vs 148 | **+14.6 % updates (0.91 -> 0.80 s): −0.0057**; store v2.1 overfill + prev gate: expected −0.0012, but the in-run fit gain is unchanged (−0.0047 in 148 -> −0.0046 in f2); QA/MC late packing **+0.0010** (q2 vs c0); format anneal +0.0003; mcspan removed |

**Saturation status:**

| Lever | Status | Evidence | Remaining headroom |
|---|---|---|---|
| Host tables, rows | saturated | −0.0015 per row doubling at 4 h (range 0-0.003; `scaling.md:121-146`); h16r4 (16 x 2^28) vs h16r3l: −0.025 vs −0.024 loss, i.e. ~−0.001, +5.3 % dt (`R148-best-147/report.md:41-46`) | ≤ −0.001, with a 277 GB checkpoint at the 278 GB proven limit and RAM at 82 GB MemAvailable before DONTFORK. **Not worth it.** |
| Host tables, heads > 16 | saturated on the composite | heads 9-16 gave 81 % of the 24-head gain; 24 heads cost 15 % of updates and CORE (runs 111, 115) | 16 -> 24: about −0.002 matched, about +0.006 from lost updates. **Negative.** |
| n-gram store, 1 GiB | **capacity-bound** | load 0.9995; 475 M candidates for 268 M slots; proxy ceiling for 1 GiB designs −0.004 to −0.009 (`store.md` §2); measured −0.0046 | about −0.0005 to −0.001 from gate refinement (oracle mixer was −0.0077 vs −0.0053 on the 119 base, `R148-best-147/report.md:33`; prev gate and overfill have since taken part of that). More bytes are prohibited. |
| Output-side tables (Them Bones' design) | tested, no gain | XOLT v3: −0.0015 nats matched for +12.6 % step (run 146) | none on evidence |
| GCM long-context memory / MTP / offset softcap | tested, no gain | runs 147, 150, 151 (memory notes) | none |
| Backbone width | tuned | w1024 +0.034 (149); 2048x10 +0.02 (101) | none |
| Sequence length | fixed by the scorer | `prepare.py:1147` defaults `--seq-len 1024`; non-overlapping 1024-token rows | none (longer training context cannot help the scored rows) |
| Batch size | HBM-bound | 512 k tokens worse (52); batch 32 does not fit at 22 blocks | none at runtime |
| Tail EMA / checkpoint averaging | small | matrix EMA −0.00024 (121); late EMA already on (133 samples, blend 0.65) | ~0 |
| Speed | nearly saturated | 11.6 % idle; screens resolve only ±3 ms | −0.0006 to −0.0013 |
| **Late optimizer constants** | **not saturated** | WD x0.5 (−0.0023 official) **is not in f2** (f2 package `train.py:121` `WEIGHT_DECAY = 0.0299`); several blind results are unread (§5, L2) | −0.001 to −0.003 |
| Host-table optimizer (row LR, beta1) | **untested on hm8** | switch exists (`R153-qapack-152/train.py:407-408`, `R97_ROW_LR_MULT`, `R97_ROW_BETA1`); the table LR follows the backbone lrm down to 0.05 (train.log:274 "lr 0.132583 x lrm") | unknown, speculative 0 to −0.002 |

## 4. What the competitors' numbers say

Leaderboard, API lastUpdated date withheld (`R153-qapack-152/artifacts/leaderboard-20261103-01.json`):

| Team | BPB | CORE | params | ckpt | ckpt − params |
|---|---|---|---|---|---|
| Them Bones | 0.669357 | 0.346862 | 146.5 B | 156.9 GB | 10.38 GB (7.27 B bf16 output blocks + 0.71 B fp32 backbone + 0.98 GB stored) |
| Bagers | 0.678974 | 0.378904 | 213.7 B | 217.8 GB | 4.16 GB |
| Next Token | 0.682533 | 0.378509 | **78.4 B** | 80.4 GB | 1.95 GB |
| shiv | 0.682944 | 0.387010 | 117.0 B | 120.8 GB | 3.83 GB |
| Eldrun | 0.689823 | 0.321264 | 86.5 B | 93.5 GB | 6.97 GB |
| **us (f2, local)** | **0.695879** | 0.358563 | **207.0 B** | **210.7 GB** | 3.7 GB-class |

1. **The gap does not come from table size.** We already have the second-largest table set (206 B fp8, equal to Bagers' 213.7 B). Next Token (78 B) and shiv (117 B) are 0.013 better with a third to a half of our parameters. Every team holds its non-parameter bytes at the backbone plus at most 1 GiB, so nobody has more stored data than we do.
2. **The table slopes agree across teams, and they are small.**
   - Next Token 11.5 B -> 78.4 B: 0.6948 -> 0.6825, about −0.0045 per doubling.
   - Bagers 104 B bf16 -> 213.7 B fp8: 0.6886 -> 0.6841, −0.0045.
   - Ours: −0.0015 per row doubling (`leaders.md` §0.2; `scaling.md` §5).
   - Everyone has reached the flat part, so more tables are not the leaders' lever either.
3. **The leaders' recent gains came at constant parameter counts, so they are recipe or backbone gains.**
   - Bagers sub-429f0f77 -> sub-a00e2e21: −0.0136 BPB and +0.035 CORE at the same 104 B, with +0.38 GB of non-parameter bytes (store or dtype).
   - Bagers then −0.0053 more at constant 213.7 B (sub-d7ad6232 -> sub-d3b2b9ac).
   - Them Bones' last −0.036 came from output-side bf16 blocks (`leaders.md` §0.1). Our port of those blocks gave nothing (run 146), probably because our 16 input heads, nine of them order 2-3 (orders `[2,2,4,4,3,3,3,10,5,5,2,2,3,3,3,3]`, train.log:274), already carry the bigram and skip statistics.
4. **So their BPB comes from the backbone and training side, which the API does not expose.**
   - Candidates: tokens per second (our 1.31 M tok/s on an 871 M backbone at ~11.6 % idle is already efficient), optimizer and recipe, and backbone architecture.
   - We have no observable handle on it in 30 h. Matching them would mean a new backbone recipe validated at four hours, and the time left does not allow that.

## 5. Ranked levers (expected official four-hour Δ BPB against f2)

Composite weights: −0.001 BPB = −0.00097 composite; +0.001 CORE = −0.00137 composite. A backbone-compute gain (more updates) also carries about +1.1 CORE per BPB point (`reports/BPB CORE and training practices.md:46`). Table, store and constant changes carry none, or carry noise.

### L1. Read the pending official results already on the portal (zero device time)

- **Mechanism:** about 13 four-hour official experiments were submitted with no result recorded locally.
  - Base sub-38a38700 (maxcore-04):
    - WD x0.75 `sub-69569500` (141);
    - MATRIX_LR x0.6 `sub-eaf4b433` (142);
    - LR pair `sub-3f3a20d1` (143);
    - SCALAR_LR x0.25 `sub-d5371c68` (144);
    - scalar warmup `sub-65ada55f` (131);
    - beta2 in the cooldown `sub-b81a89ae` (132);
    - z-loss `sub-597188d3` (133);
    - V/O init `sub-12423788` (134);
    - label smoothing `sub-4b19870e` (135);
    - BOS drop `sub-278d2858` (136).
  - Other bases: 145 (sub-d69332f7 + SCALAR_LR x0.5), 139 retry `sub-82c029db`, and 152c `sub-313ef7c0`.
  - Records: `R1{31..45}-*/artifacts/official-submission-*.json`, all "Awaiting".
- **Evidence:** the portal shows BPB and CORE per submission (memory note portal-shows-bpb-only, updated date withheld). Official noise is about ±0.0008 BPB (`R143-lrpair-140/report.md` decision rule).
- **Expected:** information only; it selects which of L2/L4 to stack. The prior from the four positive one-constant results (−0.0015 to −0.0045 each) suggests 1-2 more positives at about −0.001 to −0.002.
- **Risk:** none. **Test:** the collaborator reads "My Submissions". This is the cheapest step in the plan.

### L2. Weight decay x0.75 on f2 (late optimizer constant)

- **Mechanism:** Muon matrix decay `lr·WD·w` (`R153-qapack-152/train.py:198,21790`). The literature reading puts it 3-4x too strong at four hours (`reports/BPB CORE and training practices.md:58-66`).
- **Evidence (official):**
  - WD x0.5 alone: −0.0023 BPB, CORE −0.0025 (128 `sub-ef8024d5`).
  - **WD x0.5 together with MATRIX_LR x0.75 diverged (NaN)** (137 `sub-dfabca33`, `R137-optstack-119/report.md:34`). f2 carries MATRIX_LR x0.75 and SCALAR_LR x0.5, so take **x0.75**, not x0.5. Run 141 (x0.75 on maxcore-04) is pending: read it first (L1).
- **Expected:** **−0.001 to −0.002** BPB; CORE −0.003 ± 0.012 (noise); composite about ±0.
- **Risk:**
  - HBM 0, host 0, compliance 0.
  - Divergence: low at x0.75, real at x0.5 (stop at the first NaN; the run's checks catch it).
  - Late-acting, so probes cannot decide it (`reports/Experiment plan to date withheld.md`): **four-hour only**.
- **Test:**
  - Portal blind package: one line in the f2 package's `train.py:121` (`WEIGHT_DECAY = 0.022425`) via `R119-autodata-103/support/package_variant.py` `build_edits`. That costs no local device time.
  - Or a local four-hour run with that one constant changed.

### L3. Bitwise speed: −2 to −3 % step

- **Mechanism:** more updates in 14,400 s.
- **Remaining named items** (`R152-speed-151/report.md:96-122`):
  - logical-core 2/3 late forward start (+10-15 ms: the `wte` cast moved to the post-step window, expected 5-10 ms);
  - bucket-major Muon grads_buf (removes the 7.2 ms RS cat);
  - hm8 code dedupe before H2D (8.8 ms);
  - the 20.7 ms boundary `.cpu()`.
- **Evidence:** every 1 % of step time so far has bought about 0.0004 BPB at four hours (§2). 152c's −2.6 % bought −0.0024 at 1800 s.
- **Expected:** **−0.0006 to −0.0013** BPB, plus about +0.001 CORE (the compute channel); composite −0.002 to −0.003.
- **Risk:** low if no new device buffers. Recheck `hbm1 mem` against 19.34/21.97 GiB; MIX_KEEP's +1.03 GiB crashed an official run (`R151-stack-150/report.md:95-109`).
- **Test:** 250-update screens resolve only ±3 ms, so judge by **1800 s package runs on update counts** (152's method; 2,083 updates is the 152c reference), then fold into the next four-hour package.

### L4. LR constants from the pending results

- **Mechanism:** MATRIX_LR x0.6 (142) or SCALAR_LR x0.25 (144). Switches: `R119_MATRIX_LR_MULT` and `R119_SCALAR_LR_MULT` (`R153-qapack-152/train.py:23377-23378`; f2 env: 0.75 / 0.5).
- **Evidence:** SCALAR_LR x0.5 gave the largest official one-constant gain on record, −0.0045 (140). MATRIX_LR x0.75 gave −0.0017 twice. Optimum horizon theory says LR* falls with tokens.
- **Expected:** 0 to −0.002, conditional on L1 showing a positive. CORE about noise.
- **Risk:** HBM 0; mild divergence risk at lower LR (none seen).
- **Test:** portal blind on the f2 package, one constant each, the same way as L2. Stack L2 and L4 only after each has scored alone (no failed-parent stacking).

### L5. Host-table row LR / beta1 (speculative, probe-testable)

- **Mechanism:** the 206 B rows learn with Adam at lr 0.1326 x the backbone lrm, which decays to 0.05 (train.log:274). The decay may starve rarely-hit rows late in the run.
- **Switches:** `R97_ROW_LR_MULT` and `R97_ROW_BETA1` (`R153-qapack-152/train.py:405-408`). Both are untested on the hm8 or fp8 line; the only trace is run 93's comment. Caveat: the comment at `:398-400` says run_control refuses `R97_*` variables in timed runs. Check that before use, or rename the switch.
- **Evidence:** none on this stack. The tables are worth 0.144 BPB of model dependence (fp8x2ng ablation).
- **Expected:** 0 to −0.002 (wide); CORE about 0.
- **Risk:**
  - HBM 0.
  - Host CPU: the apply runs at 150 ms on owner threads, unchanged.
  - Compliance: unchanged, since the update rule is free.
- **Test:** 1800 s probe pair of ROW_LR_MULT 1.5 vs c0 (`R153-qapack-152/support/c0.env`). Probe resolution is about ±0.001, and the late-run effect may be under-read. Take it to four hours only if the probe shows ≤ −0.0015.

### L6. Store gate refinement (small, scorer-only test)

- **Mechanism:** the gate is G[count-class, agree, pmax, prev] (`R153-qapack-152/train.py:16981-17000,17059-17062,17379-17392`). Options: finer pmax/entropy buckets, and a per-order or longer-context second probe from the same bytes.
- **Evidence:** oracle mixer −0.0077 vs −0.0053 on the v2 table (`R148-best-147/report.md:33`). The prev gate and overfill already took part of this; the f2 fit gain is −0.0046.
- **Expected:** **−0.0003 to −0.001.** CORE 0 (store v1 changed 0 of 91,037 CORE decisions).
- **Risk:**
  - HBM 0 (CPU gate plus one gather).
  - Stored bytes: f2 is 0.79 MB under the cap, so gate tensors must fit.
  - Compliance: fit in-run on permitted shards (already so).
- **Test:** CPU fit on f2's `final.pt` store plus a BPB-scorer-only device re-score, about 6 min, no training. Only the in-run fit counts for a submission, so this is a measurement, not a package.

### Not recommended

| Lever | Reason |
|---|---|
| 4x rows (16 x 2^28) | ≤ −0.001; 277 GB checkpoint at the 278 GB proven limit; 1.4 TB RAM |
| More heads | CORE and update cost exceed the BPB gain (111, 115) |
| XOLT / output tables, GCM, MTP, offset softcap | measured no gain (146, 147, 150, 151) |
| Dropping QA/MC lanes for BPB | about −0.001 to −0.002 BPB at roughly 0.0004 per 1 % of stream share (`R153-qapack-152/report.md:155`), but −0.01 to −0.03 CORE: composite worse by 0.01+ |
| Width, sequence length, batch | §3 table |
| Cutting the finalization reserve | §2: at most −0.0002, with an unrecoverable over-budget risk |

## 6. Reachability

**Rough expected official BPB by plan:**

| Plan (in the ~30 h left) | Expected official BPB | Composite effect |
|---|---|---|
| f2 as is | 0.6958 central (0.6925 if the fp8 offset repeats); ±0.0018 offset noise | 0.061-0.072 |
| f2 + L3 (speed −2.5 %) | −0.0011 | −0.002 |
| + L2 (WD x0.75), if 141 positive | −0.0015 | about 0 |
| + L4 (one LR constant), if positive | −0.0010 | about 0 |
| + L5 / L6 | −0.0010 combined | about 0 |
| **All levers, central** | **about 0.691 (0.6875 optimistic, 0.694 pessimistic)** | |

- **0.685 needs the optimistic offset (−0.0034) plus about −0.0075 from levers.** The levers sum to about −0.0045 central and about −0.007 at their upper bounds, so 0.685 is reachable only if everything lands at the top of its range at once. I put that at **under 10 %**.
- **Device schedule.** About 30 h covers two local four-hour runs.
  1. A **speed-stack package run** first: 1800 s, judged by updates.
  2. **One four-hour run** of f2 + speed + the best L1 constant.
  3. The portal carries the one-constant L2/L4 variants in parallel on the unchanged f2 package. Their turnaround is uncertain (> 9 h observed), so only uploads made by about date withheld are likely to return in time.
- **Better composite use of the effort.** In the composite, −0.011 BPB equals +0.0078 CORE. f2 at 0.685 BPB and the same CORE (0.3586) would score 0.0556, the same as reaching CORE about 0.366 at f2's BPB. Dyck alone lost 0.0055 CORE against run 148 (`R153-qapack-152/report.md:282-286`). CORE-side fixes are likely the cheaper path to the next rank. They are outside this BPB brief.
