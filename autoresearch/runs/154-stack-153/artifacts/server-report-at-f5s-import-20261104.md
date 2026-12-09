# Run 154: next-round stack on run 153's f5r (official-budget save, train+inference synergy, training and CORE levers)

## Idea

Session 89da461a (the collaborating session, date withheld from ~time withheld). The user's order: reach val_bpb <= 0.68 and CORE >= 0.38
(top three; the board's third place is at composite 0.0260 under composite = 0.97425·BPB − 1.36722·CORE − 0.12146),
exploring in particular how train.py and inference.py can work together, plus training-side and inference-side ideas,
with sub-agents for idea generation. The official four-hour runs must write their checkpoint inside the 14,400 s charged
budget (AWS: f5 `sub-3cabeb85` "was stopped at the 14,400 s charged budget before it wrote a checkpoint"). Last official submission: date withheld ~time withheld (4 h before time withheld PM local time on date withheld); device capacity to ~date withheld.

Parent: run 153's f5r = source `train.py` 099c1124 (= 2de6ff1f + `153-qapack-152/support/patches/patch_qa153.py` sections
1-23) with `support/base-f5r-4h.env` (copy of 153's `support/f5r-4h.env`); `inference.py` 8f310afc. Local four-hour
evidence for the training stream: f5 `full-14400-f5-20261103-01-01` (val_bpb 0.696252, CORE 0.361754; with the zero-byte
mask 0.696039). f5r passed AWS review on its second upload (date withheld ~time withheld; the first upload was rejected by review
with a truncated finding about `NgramStore2.table`; the official size check gives non-parameter bytes 1,073,009,595 of
1,073,741,824).

New changes enter as default-off switches in `support/patches/patch_154.py` applied to 099c1124; unset = 099c1124 bit for
bit.

## Inputs (CPU reviews, 2026-11-03/04)

Agent reports (CPU only) are written to `/mnt/frontier-data/frontier-tmp/154-agents/{synergy,training,inference,save,core}/`
and copied to `artifacts/helpers/` when used.

## Log

### Plan (user's order ~)

Each lever is first checked on its own as cheaply as possible: a scoring-only pass on f5's four-hour checkpoint for
inference-side levers, a paired late-only 1800 s probe for training-side levers, a CPU proof for the save path. Every
lever that passes its predeclared criterion goes into **one stacked four-hour run**, which becomes the upload candidate:
gated package with stream check, fold check and a device package check.

### Source 6566e97c = 099c1124 + `support/patches/patch_train154.py` (training agent; all switches default off)

- Sections A-D: `R154_ROW_LATE` (host rows' LR floor only after the warmup), `R154_WD_LATE` (Muon weight decay ~ lr² in
  the cooldown), `R154_ADAM_COOL` (AdamW groups cool down over the last fraction), `R154_GROW` (+`_AT`, `_STEP`,
  `_SEED`: progressive depth, blocks a-b bypassed in training forwards until the join, then re-drawn data-free from the
  parent's init law and trained by gradients only; scoring always runs every block).
- CPU (agent): unit tests 28/28; builder-style CPU main on f5's env with every switch unset identical to 099c1124
  (parameter and host-table hashes); late knobs identical to the parent until the cooldown; growth join exact on a
  depth-8 model. Report: `/mnt/frontier-data/frontier-tmp/154-agents/training/REPORT.md`.
- Launcher `support/run_probe.sh` = run 153's with run id 154, envs in `support/envs/`, and a checkpoint-free screen mode
  for labels ending in `-screen` (14,400 s schedule, `R149_SCREEN_STEPS` required, no scorers).

### Predeclared device queue A (after the scoring-only f5 dump pass)

Control for every paired probe: run 153's `pkgcheck-1800-f7b-probe-20261103-01-01` (val_bpb 0.798370, CORE 0.249611;
`support/envs/f7bp.env` = its 112 frozen switches).
1. `screen-14400-f7b-g411-screen-01` (`R154_GROW=4-11`, join at update 300, 600 updates). PASS iff no error, join line
   printed, median dt over updates 50-299 <= 0.65 s, dt over 350-599 within ±1.5% of 0.80-0.81 s, reserved HBM <= 21.98 GiB,
   mean loss over 301-320 <= mean over 280-299 + 0.03. (The queue's automatic gate for step 2 is looser: complete, join
   line, median dt <= 0.70 s; the full criteria are read by hand.)
2. `probe-1800-f7bp-g411-01` (growth joined at progress 0.3). PASS iff val_bpb <= 0.796370, CORE >= 0.239611, >= 2,200
   updates, all phases complete, no allocation failure other than 512 MiB refills; DROP if val_bpb > 0.797870; in between
   rerun once with `R154_GROW=2-11`.
3. `probe-1800-f7bp-late3-01` (`R154_ROW_LATE=1`, `R154_WD_LATE=sq`, `R154_ADAM_COOL=0.3` together: disjoint late-only
   knobs, run as one probe to save device time). Losses must equal the control's before progress 0.5 (~update 1,110). PASS iff val_bpb <= 0.797770 and CORE >= 0.241611. Pass -> all three join the stack; fail -> none (no time to bisect).

### Agent findings ( - 11-04 ; reports in /mnt/frontier-data/frontier-tmp/154-agents/*/REPORT.md)

- **Inference agent:** one scoring-only dump pass plus CPU evaluators and confirmation scripts, all built and CPU-tested. Estimates: run-length store gate C4a −0.0004, model-aware gate −0.0003..−0.0015, cache −0.0005..−0.002 with CORE risk. **User decision (time withheld): skip the cache entirely** (team rule: copy/cache experiments stay deleted).
- **Synergy agent:** exact CPU replica of f5's scoring forward (fits on training shard 03333, val descriptive). Every
  inference-side lever is ~0: store gate refits +0.0001..−0.00004 (C4a −0.00002 ± 0.00003, oracle −0.00107), cache
  −0.00005, pointer +0.00006, temperature 0, logit-lens mixtures ~0. 99.6% of the remaining val nats are at store-miss
  positions without exploitable in-window repeats. The one large number, two-model ensembles (f5 + f7b −0.0119 BPB;
  multiple-choice CORE +0.007..+0.008 for independent pairs), is out of reach in one four-hour run: a fork costs each branch
  half its remaining compute (+0.020 BPB at progress 0.25, +0.0056 at 0.75), and a fork keeps little diversity (f2 + f5:
  CORE +0.0008). **Consequence: the queued f5 dump pass was dropped (time withheld).**
- **Training agent:** no training lever near 1.5x. Built: progressive depth `R154_GROW` (+10% updates, E[Δcomp] −0.0025,
  P 0.35) and three late-only optimizer knobs (E −0.0002..−0.0004 each). Device tests are in queue A (above).
- **CORE agent:** the ten knowledge tasks follow backbone compute, not total BPB. Their CORE share stayed 0.1735-0.1800
  over every four-hour run from 0.7185 to 0.6947: table/store BPB buys ~0.35 CORE per BPB, same-recipe training ~1.04.
  0.38 therefore needs ~−0.0135 BPB of backbone-type gain (~+38% backbone compute) on top of ~+0.004 of format items. Five
  tiny tasks (LSAT-AR, COPA, repeat_copy, operators, Winograd) swing a four-hour CORE by ±0.005: f7b − f5 = −0.0045 overall
  but +0.0007 on the other 17 tasks, at −0.0015 BPB. Built: `R154_CASE_LATE` (late answers' common first words in lower
  case; no tokens added; CORE +0.0003..+0.0017, P 0.55) and a "fact" promotion class (only if p1 moves the knowledge tasks).

### Decisions for the stacked candidate (predeclared ~)

- **Base = f7b's recipe** (`153-qapack-152/support/f7b-4h.env`, which every queue-A probe is paired with), plus f5r's
  zero-byte mask and save fix (`R153_ZB_MASK`, `R153_SAVE_PROBE_GB`, or the streamed save once proven). Reason: on the 17
  stable tasks f7b ≥ f5 with −0.0015 BPB; its CORE deficit is tiny-task noise.
- **Joins the stack if it passes:** `R154_GROW` (queue A probe rule), the late trio (queue A rule).
- **Joins without its own probe:** `R154_CASE_LATE=0.75`. It is late-only and adds no tokens; it is judged afterwards from the
  four-hour traces by the CORE agent's rule R4 (CoQA capital-first errors <= .033 of items vs f5's .043; CoQA >= f5 − .005;
  SQuAD and Jeopardy case-only errors each up by at most .003).
- **p1** (promo idea 1, in flight) joins only by rule R2, written before its result: ΔBPB <= +0.0015, Δ(knowledge-task CORE)
  >= +0.0015, and LAMBADA + HellaSwag + HellaSwag-0 + Winogrande centered sum >= +0.015, against the f7b check.
- Combined source = 099c1124 + `patch_train154.py` (A-D) + `patch_core154.py` (24-25), CPU-proven before use.

### Source 0354cd02 = 6566e97c + `support/patches/patch_core154.py` (sections 24-25, default off)

CPU stream check (`artifacts/checks/stream-0354cd02-*.out`; rank 0, 1,200 batches to progress 0.9, f7b's env): every
switch off == f7b's own stream (final bef586a1...); `R154_CASE_LATE=0.75` == f7b's through batch 1,000 (late start ~1,001),
different after (final 931e0e7f..., = the CORE agent's prototype hash). Queue A's probes run on this source.

### Copy-initialized depth growth (user's decision ~ Z: "Build it, flag for review")

- Target set by the user: composite 0.026. With CORE tracking backbone compute (CORE agent), that needs ~1.4-1.5x effective
  backbone efficiency. The only lever class with published gains of that size is depth up-scaling by copying trained
  blocks (G_stack, Du et al. year withheld; MIDAS). Fresh-init growth (section D) gives ~+10% updates.
- **Compliance flag (to be stated in the package and the submission note):** copied blocks start from other blocks'
  trained weights, not from a data-free initialization. Every value still comes only from the initialization plus
  gradients of the model's own output loss (no counts or statistics; not stored data by AWS's quick test). Borderline: the
  user approved building, testing and submitting it with the flag for the organizers' review.
- The training agent builds section E (`R154_GROW_INIT=fresh|copy|copy0`, `R154_GROW_MAP`) on source 0354cd02. Queue A was
  re-armed (time withheld): growth screen (fresh) -> growth probe (fresh, the copy variant's control) -> copy screen + copy probe as
  soon as the copy source is installed and its env files exist -> late-trio probe.

### Streamed save (save agent) and run 154's packaging scripts ( Z)

- Save agent: `R154_STREAM_SAVE` (`/mnt/frontier-data/frontier-tmp/154-agents/save/`, report there). The tables freeze near
  the end and stream to `final.pt.partial` in the background while the backbone keeps training; the stop reserve falls to
  ~132 s. Against f5r: backbone +469 s (+3.4% updates) at 0.57 GB/s, +893 s at 0.3 GB/s; planning speed capped at 0.5 GB/s
  (tolerates a true rate down to 0.30 GB/s even when the startup probe reads 2.5 GB/s, f5's failure mode); startup self-test
  falls back to f5r's behaviour; live fail-safe. CPU-tested on 099c1124. The patch applies to 0354cd02 (13 anchors);
  the agent is re-running its suite on that combination (section relabelled 26).
- Run 154 copies of run 153's packaging scripts: `support/pkg/` with `R154_` added to `PREFIXES`, `build_pkg154.sh`
  (packages in this run's `artifacts/`), `run_pkgcheck.sh`, `run_full_pkg.sh`, `submission_gate.sh`, `stream_hash.py`,
  `verify_corpus.py`, `evaluate_core.sh`.

### Overnight plan and decision rules (user: "Go ahead ... I may go to bed", ~; written before any growth result)

Control for every 1800 s comparison: run 153's f7b package check (val_bpb 0.798370, CORE 0.249611). Composite change
Δc = 0.974·ΔBPB − 1.367·ΔCORE.
1. **Growth.**
   - Fresh probe `probe-1800-f7bp-g411-01` PASS iff val_bpb <= 0.796370 and CORE >= 0.239611 (training agent's rule).
   - Copy probe `probe-1800-f7bp-g411c-01`: the same absolute rule.
   - If both pass, the stack takes the one with the lower Δc (copy preferred on a tie within 0.001).
   - If neither passes, there is no growth in the stack.
   - The four-hour join point follows the growth-literature agent's recommendation (default 0.3).
   - Copy growth carries the compliance flag in the package docstring and the submission note.
2. **Late trio** `probe-1800-f7bp-late3-01`: PASS iff val_bpb <= 0.797770 and CORE >= 0.241611, with losses equal to the
   control's before progress 0.5.
3. **p1:** rule R2 (above).
4. **Always in the stack:** f7b's recipe (`153-qapack-152/support/f7b-4h.env`), `R153_ZB_MASK=1`,
   `R153_SAVE_PROBE_GB=8`, `R154_CASE_LATE=0.75`, and `R154_STREAM_SAVE=1` if the save agent's re-test on the combined
   source passes.
5. **Package.**
   - `support/build_pkg154.sh`, then `support/submission_gate.sh` CPU part: package stream == source + env.
   - Then one 1800 s package device check with `R154_FREEZE_AT=0.80` (the streamed-save device check: freeze line, 16
     table lines, final.pt complete within budget, finite val_bpb, within the allowance).
   - Then the four-hour run of the package, launched detached.
   - Upload is the user's action: the package path and sha256 are reported in the morning.

### Source 15c00e3c = 0354cd02 + `support/patches/patch_save154_s26.py` (section 26 `R154_STREAM_SAVE`, default off), installed

Save agent's CPU suite on the combination (`artifacts/checks/save-s26-cpu-compare.txt`; logs in
`/mnt/frontier-data/frontier-tmp/154-agents/save/s26/`), 16 of 16 PASS:
- writer and assembly, with throttled-disk and ENOSPC fail-safes;
- startup self-test and its fallback;
- frozen gathers bitwise equal to the native C++ gathers;
- all switches off == 0354cd02 (losses, host-table hash, saved checkpoint entries);
- switch on == base until the freeze;
- `R154_ROW_LATE` a no-op after the freeze and unchanged before it;
- `R154_GROW` with streaming: same freeze plan, file equals a plain save;
- two-rank gloo run. The data stream is untouched (no packer code changed). Queue A's probes use this source.

### Growth literature study (; `/mnt/frontier-data/frontier-tmp/154-agents/growth-lit/REPORT.md`)

Official G_stack code (prts) read: whole-model repetition with every per-layer tensor cloned, optimizer reset, LR
re-warm; MIDAS (no code): middle-block duplication. Recommendation for our architecture:
- bypass 4-11, copy mapping slot <- source {time withheld, time withheld, time withheld, time withheld, time withheld, time withheld, time withheld, 11:3};
- every per-block tensor copied; copies' Muon state zeroed, the originals' state kept;
- no LR re-warm, no noise; single join at 0.25. Expected at our growth factor (~1.57) and ~18B tokens: −0.005..+0.005 BPB, CORE the interesting signal (MIDAS's
reading-comprehension bias). The fresh-growth probe env's join was moved 0.3 -> 0.25 before launch (time withheld), so the
fresh and copy probes join at the same point. Probe criteria unchanged.

### Source d864d9a8 = 15c00e3c + `support/patches/patch_grow_copy154.py` (section E, default off), installed

- `R154_GROW_INIT=fresh|copy|copy0`, `R154_GROW_MAP` (default MIDAS Eq. 1 on the active blocks; 4-11:
  {time withheld, time withheld, time withheld, time withheld, time withheld, time withheld, time withheld, 11:3}), `R154_GROW_OPT=zero|copy`, `R154_GROW_REWARM`, `R154_GROW_NOISE`,
  `R154_GROW_DEC` (a bypassed non-XSA decoder still adds its U-net skip, which allows cuts past block 11),
  `R154_GROW_LOG`.
- At the join the masters move by one fp32 all-gather into the dead gradient buffer, so each owner writes exactly its own
  target slices. Stage 1 uses the existing NKI kernels. The docstring carries the compliance flag (BORDERLINE: copied
  blocks start from trained weights).
- CPU (training agent, `/mnt/frontier-data/frontier-tmp/154-agents/training/logs/`): unit tests all pass:
  - default off and `fresh` bitwise equal to 15c00e3c;
  - `copy` targets equal their sources;
  - `copy0` and `fresh` joins are function-preserving, including DEC cuts;
  - 4-rank owner writes each target element once;
  - CPU main with growth `fresh` identical to 15c00e3c.
- Cuts (κ = 1 throughput arithmetic, join 0.25): 4-11 (14 active blocks, +8.5% updates, −0.0034); 3-15 with DEC
  (9 active, +17.3%, −0.0067); 3-18 with DEC (6 active, +25.3%, −0.0094). Any gain beyond that must come from the copied
  features themselves (κ > 1).

### Queue B (replaces queue A at , after its fresh screen); late-trio probe moved to the next round

Order: fresh screen (running) -> `screen-14400-f7b-g411c-screen-01` -> `screen-14400-f7b-g315c-screen-01` ->
`probe-1800-f7bp-g411c-01` -> `probe-1800-f7bp-g315c-01` -> `probe-1800-f7bp-g411-01` (fresh, join 0.25). Each probe runs only if
its screen completed with a join line and a stage-1 median dt <= 0.70 s (0.60 s for 3-15).

Predeclared (training agent, before results):
- Screens PASS iff no error; join line on every rank; median dt over 50-299 <= 0.65 s (<= 0.53 s for 3-15); dt over
  350-599 within ±1.5% of 0.80-0.81 s; reserved HBM <= 21.98 GiB; mean loss 380-399 <= mean 280-299; no grow-rms value
  above 10x its stage-1 value.
- `f7bp-g411c` PASS iff val_bpb <= 0.796370, CORE >= 0.239611, >= 2,180 updates.
- `f7bp-g315c` PASS iff val_bpb <= 0.795370, CORE >= 0.239611, >= 2,350 updates.
- `f7bp-g411` (fresh) PASS iff val_bpb <= 0.796370, CORE >= 0.239611.
- Stack: the passing growth variant with the lowest Δc vs the f7b check (copy preferred within 0.001).

### Z: both growth screens fail on the device at the first backward (mechanics, not a growth result)

- `screen-14400-f7b-g411-screen-01` (fresh 4-11, source 15c00e3c) and `screen-14400-f7b-g411c-screen-01` (copy 4-11,
  source d864d9a8) failed on every rank before update 0 completed, with
  `RuntimeError: (92) _MixNormW expects GRAD_ACC_FUSED, a decoder block and no pending gradient for x`
  (train.py ~2914, in the fused mix-norm backward). Status `training`, rc 1; no checkpoint.
- Reading: in stage 1 the bypassed encoder blocks push the unchanged stream as their U-net skip, so the decoders' fused
  mix-norm sees an x with a pending gradient, which run 92's fused path forbids. The CPU tests never take the fused path.
  `screen-14400-f7b-g315c-screen-01` was stopped in preflight; queue B was stopped.
- Meanwhile `probe-1800-f7bp-late3-01` (no growth; source d864d9a8, all growth switches off) runs from time withheld. The training
  agent is fixing the growth path (memory-neutral; HBM reserved peak 21.973 of 21.98 GiB). The growth screens rerun after
  the fix.

### Source b4b10d08 = d864d9a8 + `support/patches/patch_grow_fix154.py` (section F), installed ; queue C

- Cause (training agent): in stage 1 the bypassed encoders push the unchanged stream, so block 3's output is both the
  skip of decoders 12-18 and decoder 12's input. The fused scheme keeps one pending skip gradient per tensor: decoders
  18..13 overwrote each other's entries, then decoder 12 raised. The DEC variant would have lost gradients silently
  (max relative error 0.29 in emulation).
- Fix: in stage-1 training forwards, a decoder whose skip owner is bypassed adds its skip eagerly through autograd and
  runs its mix-norm without a skip. The function is unchanged up to bf16 rounding; after the join every decoder is back on
  the fused path.
- CPU emulation of the fused path (`tests/fused_emul154.py` in the agent's folder): no growth: fused == eager exactly; old
  source reproduces the device error; fixed source: gradients equal eager, nothing left pending, every skip weight gets
  a gradient; copy join completes. Default off and `fresh` CPU main identical to d864d9a8 / 15c00e3c.
- **Device proof of default-off equivalence:** `probe-1800-f7bp-late3-01` (source d864d9a8, growth off, late trio on)
  logged losses identical to the f7b check at every logged update through 1,100, parting at 1,110, where the cooldown
  begins and the late knobs act.
- Queue C (after the late-trio probe): screens attempt 02 (copy 4-11, copy 3-date withheld, fresh 4-11), then the copy probes
  for passing screens, then the fresh probe only if neither copy probe passes its predeclared rule.
- time withheld disk: 368 GB free before the late-trio checkpoint. Pruned under the standing rule (scored with both scorers, not
  winners; receipts in each run's `artifacts/final-pt-sha256-*.txt`): 153's p0 and p1 package checks, 151's
  `pkgcheck-1200-151-nm-1200-20261102-01-01` and `probe-1800-151p-01`. Kept: 151-final and 152d package checks (CORE
  never written; kept for a scoring retry), q2 (best 1800 s CORE), the f7b check (pairing control), f5 and f7b four-hour.
- `support/make_stack_env.sh NAME GROWTH LATE3` composes the stacked four-hour env: f7b-4h.env + `R153_ZB_MASK`,
  `R153_SAVE_PROBE_GB`, `R154_STREAM_SAVE`, `R154_CASE_LATE=0.75` + growth (none / fresh411 / copy411 / copy315, join
  0.25) + optionally the late trio. Dry-run package build of `stack-c411` (copy 4-11, no late trio) started time withheld to test
  the builder with the R154 switches.
- **`probe-1800-f7bp-late3-01` (time withheld Z): FAIL.** val_bpb 0.798684 (control 0.798370, +0.0003; rule <= 0.797770); CORE
  0.250413 (+0.0008, noise; `artifacts/core-late3-vs-f7b-check.txt`); 2,010+ updates. Losses identical to the control
  through update 1,100. The late trio stays out of the stack.
- Builder: the package's CPU check uses a depth-5 toy model, on which a frozen `R154_GROW=4-11` is invalid (the guard
  raised in both the source+env and package runs; the package text itself had the five R154 switches frozen correctly).
  `build_pkg154.sh` now takes `BUILD_XB_DEPTH` (22 for growth packages) and `BUILD_THREADS` (8 while device screens run). The depth-5 dry run was moved to `/mnt/frontier-data/frontier-tmp/154-agents/failed-builds/`; c411 is rebuilding.

### `screen-14400-f7b-g411c-screen-02` (copy 4-11, join at update 300, source b4b10d08; Z): mechanics PASS

- Complete, rc 0, no traceback. Join line: `R154_GROW_INIT=copy OPT=zero NOISE=0.0 REWARM=0/joined: blocks 4-11 joined
  at update 300 as copies` (rank 0 owns none of the target slices). After the join the per-slot stream RMS of slots 4-11
  (14.4, 23.7, 28, 23.6, 22.7, 30.7, 33, 19.5 at update 350) mirrors their sources 12-18 and 3 at the join (10.1, 19.3, 23.2,
  21, 21.2, 29.3, 32.9 / 12), so the copies are written and active. No RMS blow-up.
- Step time:
  - stage 1 median 0.64 s, mean 0.649 (rule <= 0.65 s);
  - after the join 0.78-0.83 s per ordinary update, i.e. the parent's pace;
  - one join step of 10.25 s (all-gather plus first-use compiles);
  - the grow-rms logging steps every 50 updates cost 1-2.2 s;
  - so the 350-599 mean is 0.874 s. The "within ±1.5%" rule fails on the mean only because of these one-off and
    diagnostic steps; ordinary steps meet it. The four-hour package has `R154_GROW_LOG` off.
- HBM reserved peak 20.127 GiB (parent 21.973); no device allocation failure of any size.
- Loss: mean over 280-299 3.2430, over 380-399 3.1627 (rule met: no lasting spike; update 300 3.2336, 310 3.2312).
- Against the full-depth parent (the f7b check, same stream and schedule before the cooldown), using window-averaged
  losses at matched charged time (budget − remaining_time):

  | Charged time | Grown − parent loss |
  |---|---|
  | 61 s | −0.254 |
  | 125 s | −0.097 |
  | 198 s (join) | −0.055 |
  | 240-401 s (after the join) | +0.010, +0.019, −0.066, +0.003, −0.042 (mean −0.015; window noise ±0.04) |

  At matched updates the grown model is behind (+0.03..+0.047 in stage 1, +0.022 by update 550). So the shallow stage
  buys learning per second, and the copy join keeps the grown model level with or slightly ahead of the parent at equal
  wall-clock.

### `screen-14400-f7b-g315c-screen-02` (copy 3-15 with DEC, join at update 300; Z): mechanics PASS

- Complete, rc 0, no traceback, join line `blocks 3-15 joined at update 300 as copies`.
- Step time: stage-1 median 0.53 s (rule <= 0.53 s; 35% below the parent); one 3.08 s join step; 0.78-0.84 s ordinary
  updates after the join.
- HBM reserved peak 17.592 GiB; no device allocation failure.
- Loss: mean over 280-299 3.2818, over 380-399 3.1976.
- Stream RMS: slots 15-16 rose to 141/144 after the join (slot 16 was 12.5 at the join, so the strict "<= 10x the
  stage-1 value" rule is exceeded at slot 16). They then settled steadily (130/132, 128/122, 117/108, 118/109 at updates
  400-550), while every other slot grew at the same rate as in the 4-11 run: a transient from 13 new residual writers,
  not a divergence. Read as a pass on the rule's intent; recorded as a deviation.
- Against the parent at matched charged time (window-averaged losses):
  - stage 1: −0.446, −0.399, −0.176, −0.118 (50-129 s);
  - join (158 s): −0.117;
  - after the join: −0.082, −0.013, −0.066, −0.075, −0.035 (mean −0.054; the 4-11 copy over the same points: mean −0.027).
- The deeper cut keeps a larger lead at equal wall-clock.

### Package `artifacts/submission-c411-20261104-01/` (stack c411: f7b recipe + mask + reserve probe + streamed save + case 0.75 + copy 4-11 @0.25)

- train.py 64462ce9...; built from source b4b10d08 with `BUILD_XB_DEPTH=22`. The CPU main (depth 22, 12 updates) has
  identical losses and host-table hash for source+env and package.
- Gate CPU part: size 948,000 B; stream package == source+env over 1,200 batches; fold check clean. Package stream final
  931e0e7f... = f7b's stream with `R154_CASE_LATE=0.75` (growth, save, mask and probe switches do not touch the data path).
- Device part pending: the package check. A c315 package is building.

### `screen-14400-f7b-g411-screen-02` (fresh 4-11, join at update 300; Z): mechanics PASS

Complete, rc 0, join line, stage-1 median 0.63 s, HBM reserved peak 20.080 GiB. Against the parent at matched charged
time:
- stage 1: −0.254, −0.223, −0.097, −0.059, −0.054;
- after the join: +0.016, +0.032, −0.028, +0.042, +0.013 (mean +0.015).

Summary of the three screens (mean post-join difference against the parent at equal wall-clock): fresh 4-11 +0.015,
copy 4-11 −0.027, copy 3-15 −0.054. Copying, not the shallow stage alone, turns the stage-1 speed into a lead. Queue C then started `probe-1800-f7bp-g411c-01` (time withheld), followed by `probe-1800-f7bp-g315c-01`.

### Predeclared: growth choice, package check, four-hour run (written , before any growth probe result)

- `support/choose_growth.py` applies the rules above to the three growth probes and prints the chosen stack:
  - the passing copy variant with the lowest Δc;
  - fresh only if it passes and beats the best copy by more than 0.001;
  - otherwise no growth.
- Run automatically after queue C (`/mnt/frontier-data/frontier-tmp/154-agents/chain_pkgcheck.sh`): a device-check copy
  of the chosen package (`support/make_pkgtest.py`: + `R119_HOSTMEM_RESERVE=100`, `R119_NGRAM_BUILD_AT=0.83`,
  `R153_SAVE_FIXED=0`, `R153_SAVE_SAFETY=0.5`, `R154_FREEZE_AT=0.80`), then `pkgcheck-1800-<stack>-probe-date withheld-01-01`
  with both scorers.
- Package check PASS iff all of:
  - all phases complete, rc 0;
  - the growth join line is printed;
  - the streamed-save freeze line is printed, with drain + encode <= 20 s and all 16 table records written;
  - median step over the 100 updates after the freeze within +2% of the 100 before;
  - final.pt exists with over_budget False and charged < 1800 s; it loads (mmap) and the pinned BPB scorer returns a finite
    val_bpb within the allowance;
  - no device allocation failure other than 512 MiB refills; reserved HBM <= 21.98 GiB.
- The four-hour run of the package (`support/run_full_pkg.sh`) is launched **by hand** by this session after reviewing
  the check (no automatic 14,400 s queue).

### `probe-1800-f7bp-g411c-01` (copy 4-11, join at progress 0.25, source b4b10d08; Z): **FAIL** (rule: no copy 4-11 in the stack)

- **val_bpb 0.798733** (control 0.798370, +0.0004; limit 0.796370), **CORE 0.246378** (control 0.249611, −0.0032;
  floor 0.239611); 2,180 updates (control 2,030, +7.4%); charged 1,793.2 s, over_budget False; all phases complete.
- Join at update 711, 0 master elements written on rank 0 as designed (copies, optimizer state zeroed).
- Matched charged time (remaining_time pairing): stage-1 losses below the parent's; after the join the difference is
  within single-batch noise (bins of 200 updates: −0.04 .. +0.04, last bin −0.009). The extra updates are used up by the
  weaker 14-block stage 1, so nothing is left at the end.
- CORE groups (`artifacts/core-g411c-vs-f7b-check.txt`): K10 +0.0017, RC3 +0.0008, F4 −0.0023 (CSQA −0.075), T5 −0.0034
  (tiny-task noise). The CORE agent's four-hour transfer estimate is Δcomposite −0.0014, below the probe rule's resolution;
  the predeclared absolute rule decides: FAIL.

### decision (before the c315 result): fresh 4-11 probe skipped; the no-growth package is the fallback

- The fresh 4-11 screen was +0.015 against the parent at matched charged time. Copy 4-11's screen was −0.027 and its probe
  still came out +0.0004. The fresh probe has no realistic path to its −0.002 limit, so its device hour goes to the
  package check instead.
- Queue C (pid 2160197) was stopped while its c315 probe kept running (flock and run_probe children untouched).
  `154-agents/finish_queue_c.sh` waits for that probe, applies the same c315 rule (val_bpb <= 0.795370, CORE >= 0.239611,
  updates >= 2,350) and writes "queue C done".
- `154-agents/chain2_pkgcheck.sh` replaces `chain_pkgcheck.sh`. It makes the same predeclared choice, and with CHOICE none
  it checks the no-growth package `artifacts/submission-none-20261104-01`. That package's env is
  `support/envs/stack-none-4h.env`: f7b + mask + reserve probe + streamed save + case 0.75. The check runs only after the
  package's CPU gate passes (size, stream == source+env, mutated containers, final stream 931e0e7f).
- Both the c315 and no-growth checks use the same package-check criteria (above), less the join line for no growth.

### Package `artifacts/submission-none-20261104-01/` (stack none: f7b recipe + mask + reserve probe + streamed save + case 0.75; no growth)

- Built time withheld from source b4b10d08 with `support/envs/stack-none-4h.env` (`support/build_pkg154.sh`, CPU check at the
  default depth 5); train.py 8ace1fb2, frozen R154 switches {R154_CASE_LATE 0.75, R154_STREAM_SAVE 1}.
- CPU gate (`artifacts/checks/gate-none-cpu-20261104.txt`): size 947,695 B PASS; package stream == source+env over 1,200
  batches PASS; mutated-container tests PASS; final stream **931e0e7f**, identical to c411's and c315's (= f7b + case
  folding; growth does not touch data).
- The gate's device-run lines refer to `probe-1800-f7bp-late3-01`, a different source, so "train.py differs" is expected
  there. The package's own device run is the package check.

### `probe-1800-f7bp-g315c-01` (copy 3-15 with DEC, join at progress 0.25; Z): FAIL by the BPB rule, best CORE-group signal

- **val_bpb 0.798703** (control 0.798370, +0.0003; limit 0.795370), **CORE 0.249950** (+0.0003); 2,330 updates (+14.8%);
  charged 1,797.8 s, over_budget False; joined at update 863 (copies, 0 master elements written on rank 0).
- Matched charged time after the join: within single-batch noise (bins −0.017..+0.041).
- CORE groups (`artifacts/core-g315c-vs-f7b-check.txt`): **K10 +0.0046** (the CORE agent's paired noise ~±0.001),
  **RC3 +0.0028**, F4 −0.0055, T5 −0.0015. The CORE agent's four-hour transfer estimate is **Δcomposite −0.0054**, the
  largest of any run-154 arm.
- This matches the growth-literature study, written before any result: MIDAS reports downstream gains on reading
  comprehension at equal or slightly worse loss. The study's advice was "a CORE shift is the interesting signal; judge
  only after mixing, preferably at four hours".
- Choice (`support/choose_growth.py`): CHOICE none (no arm passes the BPB rule). The no-growth package goes first.
- chain2 stopped on its own case-sensitive grep ("Package size" vs the gate's "package size"). The package check
  `pkgcheck-1800-none-probe-20261104-01-01` was launched by hand at time withheld with the same command
  (`154-agents/pkgcheck_none.sh`).

### Predeclared (before any four-hour result): two four-hour runs, none then c315, as a matched pair

1. `full-14400-none-...` of `submission-none-20261104-01`, by hand after its package check passes. This is the
   predeclared candidate and the four-hour proof of the streamed save.
2. `full-14400-c315-...` of `submission-c315-20261104-01` (copy 3-15 + DEC, join 0.25). It differs from (1) only by
   growth (same final stream 931e0e7f). Precondition: CPU join check of the package (`154-agents/cpu_join_c315.sh`:
   package vs source+env at depth 22 with the join forced at update 6; losses, join line and host-table hash equal).
3. Decision between the two:
   - c315 is the better upload iff its local Δcomposite (0.974·ΔBPB − 1.367·ΔCORE vs run 1) <= −0.002 and its K10
     sum >= run 1's.
   - Otherwise the no-growth run is the better upload.
   - Copy growth stays flagged as compliance-borderline in its submission note; uploading either or both is the user's
     call.

### CPU join check of the c315 package ( Z; `artifacts/checks/cpu-join-c315-20261104.txt`): PASS

- Setup: package (scratch copy + `R154_GROW_STEP=6`) vs source b4b10d08 + `stack-c315-4h.env` + `R154_GROW_STEP=6`;
  the builder's CPU main at depth 22, width 1024, 12 updates.
- Both print "blocks 3-15 joined at update 6 as copies (136,314,880 master elements written on rank 0)".
- Per-step losses are identical at every logged step (0-4 and 10, the latter after the join). The host-table hash after
  the last update is identical (845bd444…).
- The script printed "JOIN CHECK FAIL" only because its own threshold wanted >= 10 step lines, while the runner logs 6
  (0-4, 10). The builder's threshold is 6. The trailing traceback is the expected "No tail EMA samples" refusal of a
  12-update run.

### `pkgcheck-1800-none-probe-20261104-01-01` (no-growth package check, Z): **PASS** on every predeclared criterion

- **val_bpb 0.797617** (f7b check 0.798370, −0.0008: streamed save + mask), **CORE 0.250068** (+0.0005); 2,060 updates
  (f7b check 2,030). CORE groups: `artifacts/core-pkgcheck-none-vs-f7b-check.txt`.
- Phases and budget:
  - all phases complete, rc 0;
  - final.pt 210,716,917,443 B; over_budget False; charged 1,683.5 s;
  - non-parameter bytes 1,072,955,648 (+ 262,144 overhead) within 1 GiB.
- Streamed save:
  - save probe 2.428 GB/s; planned rate capped at 0.5 GB/s (the official disk); stop reserve 160 s -> 132 s;
  - freeze after update 1,790 at 1,441.3 s, with drain 0.17 s + encode 13.17 s = 13.3 s (limit 20 s);
  - 16/16 tables written, 206.2 GB in 186.5 s locally (1.1 GB/s);
  - final.pt waited 0.0 s for the stream; tail 4.56 GB in 2.8 s;
  - mean step over the 10 logged steps before the freeze 0.802 s, after it 0.780 s (limit +2%).
- Memory:
  - allocation failures: all 257 are 536,870,912 B refills at startup;
  - reserved HBM peak 21.973 GiB (limit 21.98).
- **Four-hour run `full-14400-none-20261104-01-01` launched by hand at time withheld** (`154-agents/full_none.sh` ->
  `support/run_full_pkg.sh submission-none-date withheld-01 01`, detached, under the device lock, both scorers).
- time withheld Z: losses equal to f7b's four-hour run (`153 full-14400-f7b-date withheld-01-02`) at updates 100/200/300 (3.9924,
  3.4084, 3.1840), as expected before the late phase.
- Pruned the scored, failed probe checkpoints of `probe-1800-f7bp-late3-01` and `probe-1800-f7bp-g411c-01`
  (210,716,915,343 B each; receipts `artifacts/final-pt-sha256-<attempt>.txt`); 956 GB free.

### Z: user's order, G_stack first ("I told you to make it work the G_stack")

- The user chose "stop it, run G_stack now". The no-growth run `full-14400-none-20261104-01-01` was stopped at time withheld at
  about update 1,600 by SIGTERM to its timeout group. It is recorded as phase training, rc 1; no checkpoint.
- Its package (`submission-none-20261104-01`) keeps its CPU gate and its 1800 s device check (0.797617 / 0.250068), so
  it stays uploadable.
- **Four-hour run of G_stack copy 3-15 (`submission-c315-20261104-01`, train.py 66918b5b) launched by hand at
  time withheld** (`154-agents/full_c315.sh`, detached, under the device lock, both scorers).
- Reference for its result: f7b's four-hour run 0.694749 / 0.357219 (identical source path up to growth and the late
  phase). The predeclared pair rule (Δcomposite <= −0.002, K10 >= reference) is applied against f7b's four-hour run. The no-growth four-hour is no longer available.

### Z: user stop; f5r official crash; f5rm; G_stack paper check

- `full-14400-c315-20261104-01-01` was stopped on the user's order at time withheld, 30 s after launch, before training: SIGTERM
  to its timeout group, rc 1, no checkpoint. A relaunch takes attempt 02.
- **Official f5r failure** (user, ~time withheld): `USER_TRAINING_CRASHED ... RuntimeError: No tail EMA samples; refuse an
  unaveraged result`. AWS: "allow 400 seconds at the end ... the cutoff time is measured differently on the server".
  - Mechanism: the late EMA samples from progress 0.9 (elapsed / 14,400). The R153 save probe sets the stop reserve to
    120 + 1.3 × 210.7 GB / speed. So a probed disk below ~0.21 GB/s stops the loop before 0.9, and finalize refuses.
- **f5rm package** (`153-qapack-152/artifacts/submission-f5rm-20261104-01/`, train.py 05ee8659, zip aaf69f79; README there):
  - +400 s end margin after the probe, broadcast from rank 0 over the gloo control group;
  - EMA start = min(0.9, planned stop − 0.07); n-gram build = min(0.95, planned stop − 0.03);
  - fallback to the live weights instead of the refusal.
  - CPU main (12 updates) identical to f5r in losses and host-table hash. f5r reproduces the refusal; f5rm completes and
    writes final.pt (`154-agents/f5rm/`).
- Device smoke test `pkgcheck-900-f5rm-smoke-20261104-01-01` (exact copy, 900 s budget so the 796 s reserve stops
  training after ~100 s; BPB only), started time withheld.
- **Paper check** (agent, verified against arXiv 2405.15319 and prts bf6f774): c315 matches every evidence-backed G_stack
  choice as closely as the architecture allows (Rc 85.7% vs 87% for "all"; g 2.44 within 2-4; d ~7B within the tested
  5-10B; one-hop; grown at peak LR).
  - prts's 3,000-step re-warm and fresh AdamW are side effects of rebuilding the optimizer, not paper findings.
  - `R154_GROW_OPT=fresh` behaves as `zero`. REWARM scope all would recompile the AdamW LRs.
  - 3-16/3-17 lower Rc.
  - The paper-like screen `screen-14400-f7b-gp-screen-01` (3-17, REWARM all 200, NOISE 0.2) was stopped during
    compilation for those reasons.
  - **User's choice: c315 unchanged** for the four-hour run, rebuilt with the end-margin fix.

### Z: G_stack four-hour run (f7b recipe) running; f5-recipe G_stack package building

- **`full-14400-c315m-20261104-01-01`** (package `submission-c315m-20261104-01`, train.py 111fd416, source daaa409c =
  b4b10d08 + section 27 by the margin agent) launched time withheld; training started time withheld.
  - Stage 1 at 0.53 s per update; losses equal to the c315 probe at updates 50 and 100.
  - Stream plan: freeze 13,287 s, backbone stop 13,868 s.
  - Anchor: reserve 531.9 s agreed over ranks; EMA start 0.883; n-gram build 0.921.
- Its CPU gate (`154-agents/gate_c315m.log`): size 951,567 B, stream == source+env, final 931e0e7f. The f5rm smoke
  test `pkgcheck-1800-f5rm-smoke2-20261104-01-01` completed (EMA 14 samples, charged 1,166.1 s, over_budget False).
- Loss vs f5's four-hour run at matched charged time (300 s windows), during stage 1: −0.19, −0.05, then +0.02..+0.06
  from 600 s to 3,000 s. The 9-block model falls behind the 22-block one after ~10 min despite 52% more updates.
- User (time withheld): "compare with f5, that's our model". The stack base f7b was this session's time withheld choice, not the
  user's.
- Building `submission-f5g-20261104-01` (`support/envs/stack-f5g-4h.env` = f5r-4h.env + copy 3-15 + streamed save +
  section 27). The user chose to finish the f7b-recipe run first; f5g's four-hour run follows (~time withheld).

### Result `full-14400-c315m-20261104-01-01` (G_stack copy 3-15 on the f7b recipe + streamed save + section 27; Z): **G_stack does not help at four hours**

- **val_bpb 0.695735, CORE 0.355314**; local composite 0.0706.
  - f5: 0.696252 / 0.361754, composite 0.0623. f7b: 0.694749 / 0.357219, composite 0.0670.
  - BPB vs f5 −0.0005 (−0.0003 with f5's mask); vs f7b +0.0010 (+0.0012 with the mask).
  - G_stack's run gave ~530 s of full-model training to the 400 s margin and the streamed-save stop. Like-for-like BPB
    ≈ f7b: neutral.
- CORE groups (`artifacts/core-c315m-4h-vs-f5-f7b.txt`), G_stack minus f5 / minus f7b:
  - K10 −0.0018 / −0.0014;
  - RC3 −0.0024 / −0.0012 (CoQA +0.030 / +0.026 from case folding; BoolQ −0.067 / −0.046);
  - F4 +0.0015 / −0.0008;
  - T5 −0.0038 / +0.0014;
  - 17 stable tasks −0.0026 / −0.0033.
  - The probe's K10 +0.0046 did not carry over to four hours.
- Mechanics, all as planned:
  - ~19,520 updates; join at update 6,738 (charged 3,600 s); spike +0.15 recovered in ~3 min;
  - training-loss lead over f7b −0.011 to −0.026 after 6,000 s, not reflected in held-out BPB;
  - tables froze at 13,288.3 s and streamed 16/16 in 188.5 s; final.pt waited 0.0 s;
  - EMA 147 samples (start 0.883); charged 13,887.6 s (512 s spare); over_budget False.
- Decision: no G_stack in an upload. The f5-recipe G_stack four-hour (`submission-f5g-20261104-01`, gated) is NOT
  launched. User time withheld Z: "after the CORE do not launch any other job". The device is idle.

### Z: the user's single four-hour run, f5e (f5 recipe + QA/MC late package at 0.60, same dose + case folding)

- The user rejected blind uploads and the trace agent: "focus on one good run that will bring us in top 3 ... start
  that on 4h run". G_stack is excluded on the four-hour evidence above.
- Env `support/envs/stack-f5e-4h.env` = `153-qapack-152/support/f5r-4h.env` with:
  - R151_LATE_FROM 0.75 -> 0.60. This moves the late caps, the extra repeats and the MC/QA replay start; the LR
    multiplier at the start becomes ~0.55 instead of ~0.30.
  - Late caps mixedqa 0.0435 -> 0.0326 and qamc 0.015 -> 0.0094, so the total share of kept text is unchanged:
    mixedqa 1.45% × F + cap × (1 − F) = 2.18%; qamc 0.375%.
  - R153_REPLAY_SPAN 0.15 -> 0.30, so the bounded replay banks release over 0.60-0.90 and still end at 0.90.
  - The extra repeats (R151_LATE_REPEATS 1) are an integer switch, so their dose rises 1.6×.
  - Plus R154_CASE_LATE 0.75 (CoQA +0.03 in `full-14400-c315m`), the streamed save and section 27.
- Predeclared reading: compared with f5's four-hour run (0.696252 / 0.361754) on composite, the 17 stable tasks and
  the K10/RC3/F4 groups. Delivered late shares are checked in the r151/r153 log lines.
- Chain `154-agents/f5e_chain.sh`: build -> CPU gate (size, stream == source+env, mutated containers) ->
  `support/run_full_pkg.sh submission-f5e-date withheld-01 01` under the device lock.
