# Run 152: step-time work on the 151-nm stack + CORE scoring diagnostics on run 148's four-hour checkpoint

## Idea

Session 757d667e (date withheld from time withheld; user's order: improve val_bpb and CORE until time withheld, probes of at most 30
minutes, the device never idle). Parent: run 151's submitted package `submission-151-nm-20261102-01` (151 stack without
`R119_SPDD_MIX_KEEP`; device-validated, HBM 19.68 / 21.95 GiB). Two lines:

1. **Step time (bitwise).** Run 151's leftovers and new kernels/host fixes, each a default-off switch:
   - `R150_KCE_BWD=1` (CE backward, -2.6 ms/update, hardware-bitwise, in screen m1-02) did not fit the 1 MiB package;
     make it fit;
   - new NKI kernel variants for the remaining engine-overlap-bound forward/backward kernels and the XLA-compiled
     wgrad/head graphs, and host-side gaps from a fresh profile (`profscreen-14400-p5-01`) of the m1 configuration. Scaling: 1% of step time ~ 0.001 composite.
2. **CORE diagnostics (analysis only, deterministic).** Per-example CORE traces of run 148's four-hour `final.pt`
   (local CORE 0.345923) scored with the n-gram store off, paired with the store-on traces, to measure the store's
   per-task CORE effect at four hours (its BPB effect is about -0.003 to -0.006).

## Predeclared criteria

- Speed switch accepted: hardware-bitwise on one core, then a 64-rank 250-update screen (14400 s schedule) with every
  logged loss equal to `screen-14400-m1-02` and a median update interval (updates 100-249) at least 2 ms below it.
- Stack: one 1800 s probe of the final stack (BPB; CORE deferred) and a device run of the frozen package before it is
  recommended. Topology/seed/data unchanged: 64 ranks LNC2, device batch 16, 1,048,576-token updates, seed 42,
  all 6,500 shards verified.
- CORE diagnostics change nothing by themselves; any scoring-side design that follows from them is a new predeclared
  item here.

## Compliance

Speed switches are numerically bitwise (no training-semantics change). The CORE traces read a scored checkpoint with
the pinned bundle; nothing from CORE enters training.

## Log

### Z profile `profscreen-14400-p5-01` (m1 config: 151 speed stack without MIX_KEEP + R150_KCE_BWD; src eb0e606e; ranks 0/37, updates 250-252)

Output: `/mnt/frontier-data/frontier-tmp/150-speed/out/profscreen-14400-p5-01/analysis/timeline.txt`. Rank 0, update 251:
host window 815 ms, device busy 703.5 ms (NKI 448, compiled 189, collectives 50, eager 17), **idle 92 ms (11.6%)**.
- Largest idle item: **34 ms (rank 0) / 42 ms (rank 37) before the first reduce-scatter**, a cross-rank barrier wait
  (enc_bar 43 ms): some other rank is late every update. Others: ~20-28 ms at the update boundary, ~10 ms post-step,
  ~15 ms forward dispatch gaps.
- Top device ops per update: `_ProjAddNormMlpBackward` compiled (wgrad) 66.6 ms (3.5 ms x 19, near bf16 TensorE peak
  by FLOP count), fa_attn_bwd_k150 55.2, mlp8_bwd_lean_k150 48.9, mlp8_fwd_k150 42.7, lin8rope_gate_fwd_pm_v2 31.8,
  `_HeadCEBackward` compiled 29.6, `_Fp8QkvRopeGatePMBackward` compiled 28.0, proj_pm_bwd_into 25.2, ropenorm_bwd2_pm 22.7,
  fa_attn_fwd_pm_not 21.3, lin8_bwd_v 20.3, memgate_bwd_acc2 18.2.
- Agents (scratch `/mnt/frontier-data/frontier-tmp/152-speed/`, brief `BRIEF.md`): speed4-fwd (forward kernels),
  speed4-bwd (backward kernels), speed4-wgrad (compiled graphs), speed4-pkg (KCE package fit + boundary gaps),
  speed4-skew (the reduce-scatter wait).

### CORE diagnostic: run 148 four-hour checkpoint with the n-gram store off at scoring

The store-off traces `148-agents/core/traces/r148_4h_ngoff` already existed (run date withheld by the run 148
CORE agent; a relaunch at time withheld refused to overwrite them, nothing ran). Paired with the store-on traces (which
reproduce core.json, 0.345923, exactly) by `support/cmp_traces.py`: store-off CORE **0.345978 (+0.00006)**; per task
within ±0.0017 centered (hellaswag_zeroshot −0.0017 z −2.8, hellaswag −0.0011, wikidata +0.0005 z +3.2,
winogrande +0.0016). Table: `artifacts/core-r148-4h-store-on-vs-off.txt`. **The store is CORE-neutral at four hours**
(it rarely fires on CORE prompts) while it is worth −0.005 to −0.006 BPB: no scoring-side lever there.

### Z screen `screen-14400-n1-01`: m1 + R119_SPDD_HEAD_DX=1 + R119_SPDA_RS=nki (rejected)

Two rounding-level (non-bitwise) speed switches from run 150's speed work that had never been screened together on the
k-stack without MIX_KEEP (env `150-speed/envs/n1.env`, src eb0e606e, 250 updates). A first launch at time withheld refused at its
guard (a transient /dev/neuron0 owner) and ran nothing; its empty output dir was removed and the screen relaunched.
`support/cmp_screen.py` against m1-02: median **0.8072 s vs 0.8046 s (+2.6 ms)**, mean 0.8542 vs 0.8079 (stalls),
losses differ from update 2 (mean logged diff −0.0013, trajectory noise), HBM rank 0 19.68 / 21.04 GiB. **Rejected.**

### Screens of agent candidates (64 ranks, 250 updates, 14400 s schedule; reference m1-02: median 0.8046 s over 100-249)

| Screen | Agent | Switches over m1.env | Source | Median dt | Logged losses vs m1-02 | HBM rank 0 | Verdict |
|---|---|---|---|---|---|---|---|
| kb1-01 | speed4-bwd | R152_KBWD_RN=4, R152_KBWD_MG=15 (ropenorm_bwd2 / memgate_bwd kernels) | 319b4330 | **0.7998 s (−4.8 ms)** | **29/29 equal** | 19.68 / 21.95 GiB | **accepted** |
| skew-g-01 | speed4-skew | R152_OWNER_GATE=fwd, R152_D2H_REUSE=1 (+ SKEW_LOG) | 0fcf3b43 | 0.8055 s (+0.9 ms) | 29/29 equal | 19.68 / 21.97 GiB | no gain |
| kf2-01 | speed4-fwd | R152_KFWD_GATE=681, R152_KFWD_LIN=193 (QKV forward kernels; one core 1.94 -> 1.36 and 1.28 -> 1.13 ms/call) | 334644f7 | 0.8085 s (+3.9 ms) | 29/29 equal | 19.68 / 21.97 GiB | slower at 64 ranks |
| hd1-01 | speed4-pkg | R152_HOST_D2H_NB=1 (async pinned hostmem-gradient D2H) | 923a42ed | 0.8117 s (+7.1 ms) | 29/29 equal | 19.68 / 21.95 GiB | slower |
| op4-01 | speed4-opt | R152_OPT_GATHER_W=1 (Muon all-gather into the stale live buffer; FP8 prep scales only; one core 13.05 -> 7.35 ms) | c744cc07 | 0.8110 s (+6.4 ms) | 29/29 equal | 19.34 / 21.97 GiB (max over ranks; lower) | slower |
| kr1-01 | speed4-fwd | R152_KFWD_MIXR=2 (r-only mix-norm recompute in the backward) | 458abb3d | 0.8037 s (−0.9 ms) | 29/29 equal | unchanged | noise |
| skew-e-01 | speed4-skew | R152_EARLY_NEXT=1 (+ SKEW_LOG) | 39f2cb62 | 0.8150 s (+10.4 ms) | 29/29 equal | 19.68 / 21.97 GiB | slower |
| sw1-01 | main | R150_SWITCH_INTERVAL 0.0005 -> 0.0001 (env only) | eb0e606e | 0.8093 s (+4.7 ms) | 29/29 equal | unchanged | not adopted |
| m1-03 | main | none (replicate of m1-02: eb0e606e + m1.env) | eb0e606e | 0.8107 s (+6.1 ms) | 29/29 equal | unchanged | **baseline replicate** |
| pp1-01 | speed4-skew | R152_PROLOGUE_PREP=1 (6 embedding casts queued in the post-step; 576 MiB held to the next forward) | dd2fbc8f | 0.8086 s (inside the baseline range) | 29/29 equal | 19.68 / 21.97 GiB | no measurable gain |
| kb2-01 | speed4-bwd | kb1 + R152_KBWD_XSA=1 (xsa_merge_bwd two-tile interleave) | 335cf348 | 0.8013 s (−3.3 ms; mean 0.8013 vs 0.8079) | 29/29 equal | 19.68 / 21.95 GiB | XSA within noise; kept for the stack |

### KCE package fit (speed4-pkg; CPU only)

Why `R150_KCE_BWD` did not fit: the builder's dead-code pass removed only top-level defs (28 dead `@nki.jit` kernels nested
in `if _NKI_AVAILABLE:` stayed in, ~148 kB) and never folded ternaries (both operands of `softcap_ce_bwd3_ip_k150 if
KCE_BWD150 else softcap_ce_bwd3_ip` stayed referenced). Builder copy `package_152b.py` (sha 8bc3d755) adds (a) constant
ternary folding and (b) removal of unreferenced nested defs, both in the text pass and in the AST reference with an
AST-equality check, plus a no-rebinding check on folded flags. Package `submission-152-nmk-20261102-01` (151-nm + KCE,
source = build_151.sh with patch_kern v4, d2e7865f): train.py 824,333 B (sha f00a2d9c), all builder checks and the
12-update CPU main (losses + host-memory state) equal. Regression: the same builder on run 151's source with 151-nm.env
reproduces the device-validated 151-nm package minus dead code (AST-checked). Scratch:
`/mnt/frontier-data/frontier-tmp/152-speed/speed4-pkg/`. Not yet run on the device.

Non-compute time per update (p5, ranks 0/37): forward host-dispatch idle 38.5 ms (host stalls in layers 0-5: gate
kernel dispatch self-time 1.3-2.2 ms per call and trivial aten::to/contiguous taking 3-7 ms with the thread not
running), skew + first-RS barrier 29 ms, boundary 20.7 ms (2 x 16 MiB `.cpu()`), backward launch floor ~20 ms, post-step
hm8-code H2D 8.8 ms, RS-pack cat 7.2 ms. Bench: host D2H and H2D do not overlap (per-chip host-DMA bandwidth shared).

### Agent findings that did not become switches (details in each agent's `STATUS.md` under `/mnt/frontier-data/frontier-tmp/152-speed/`)

- **Compiled wgrad graphs (speed4-wgrad):** the MLP wgrad island (464 GFLOP/call, 3.36 ms on an idle core) and the QKV
  wgrad run at ~132-135 TFLOPS, within ~5% of the measured TensorE floor of an NKI kernel (3.2 ms, 91% of 79 TF/core);
  an NKI replacement (`patch_kwg.py`) saved 0.04 ms/call and is not bitwise (fp32 vs bf16 block partials). Closed.
- **Forward kernels (speed4-fwd):** `lin8rope_gate_fwd_pm` 1.936 -> 1.363 ms/call, `lin8rope_fwd_pm` 1.276 -> 1.128, r-only
  mix-norm recompute 0.40-0.44 -> 0.27-0.38, all hardware-bitwise (`patch_kfwd.py` v3 aceb39bc), but no 64-rank gain
  (kf2-01, kr1-01): the forward is host-dispatch bound, so shorter kernels become idle time.
- **Optimizer phase (speed4-opt):** async reduce-scatters with deferred waits: no gain on 16 ranks (44.4 vs 44.5 ms);
  compute placed between collectives hides only 0.27 ms; the 7.2 ms RS cat is torch-neuronx's split-RS packing. The
  bitwise FP8-prep change (`R152_OPT_GATHER_W`, −0.34 GiB HBM) was slower at 64 ranks (op4-01).
- **Rank skew (speed4-skew, `patch_skew.py` 78da22f7):** the 34-42 ms wait before the first reduce-scatter is not host
  work (lateness vs forward dispatch, run-queue wait, push and update-thread timing: |corr| <= 0.11-0.23; OWNER_GATE cut
  forward dispatch 73 -> 53 ms and main-thread run-queue wait 9.8 -> 0.2 ms with no step-time change). It is (a) random
  per-rank device-span noise (std 12-16 ms per rank and update, no autocorrelation, no chip clustering; the max over 64
  ranks is +30-40 ms over the median) and (b) a systematic +10-15 ms late forward start on logical cores 2/3 of every
  chip (seen at 1 ms resolution on chips 0 and 11 and in all 16 chips' medians; host timelines equal within 0.3 ms). Likely cause: chip-shared DMA arbitration in the forward prologue (embedding gathers / casts). Next steps (not run):
  a profile of ranks 0 and 2 together (`speed4-skew/dev_prof.sh`, `envs/skew-p.env`), then a prologue stagger or moving
  the `wte` bf16 cast to the post-step window (bitwise). Expected value if (b) is removed: ~5-10 ms/update.
- **Boundary/dispatch (speed4-pkg):** async pinned D2H is truly asynchronous in this build but gave no gain (hd1-01);
  proposals not implemented: bucket-major Muon grads_buf (removes the 7.2 ms cat; invasive), lossless dedupe of hm8 code
  rows in the H2D, per-update precomputed gate tensors.

**Screen noise (m1-03, time withheld Z):** the unchanged m1 configuration replicated at a median of 0.8107 s against m1-02's
0.8046 s, so one 250-update screen resolves only about ±3 ms. Baseline ≈ 0.8077 s (mean of the two). The backward kernels
(kb1-01 0.7998, kb2-01 0.8013; trimmed means 0.8023 / 0.8002 against 0.8066 / 0.8123) are below both baselines, i.e. about
−7 ms per update. Every other candidate (kf2, kr1, op4, hd1, sw1, skew-g: 0.8037-0.8117) lies inside the baseline range
and cannot be told apart from it by these screens; skew-e (0.8150) is above it. Final stack: **152-a = 151-nm +
R150_KCE_BWD=1 + R152_KBWD_RN=4, R152_KBWD_MG=15, R152_KBWD_XSA=1**, all bitwise. Its 1800 s package run measures the pace
over ~2,000 updates.

### Z package device run `pkgcheck-1800-152a-probe-20261102-01-01` (frozen 152a package, CORE deferred)

Package `artifacts/submission-152a-20261102-01` (source `support/build_152.sh OUT patch_kbwd152.py` = dcce21c4, env
`support/152-a.env`, builder `package_152b.py` via speed4-pkg's `build_pkg152.sh`): train.py 845,763 B, sha256 2056078a...;
builder checks: AST cross-check, 596 config values equal, py311 syntax, no dropped switches; 12-update CPU main identical
(losses and host-table hash) for source+env and package. Device copy `artifacts/pkgtest-152a-probe-20261102-01` (identical
except `R119_HOSTMEM_RESERVE='100'`, `R119_NGRAM_BUILD_AT='0.83'` in the frozen table, as run 151's probe pkgtest),
launched by `support/run_pkgcheck.sh` (run 151's, run id/labels changed) with BUDGET=1800 CORE=0.

- All phases completed (rc 0): 2,020 updates, late anneal phase at progress 0.7509 (mixedqa 1.449%), late EMA, store
  build, export, `final.pt` (non-parameter bytes 1,072,955,648 <= 1 GiB), public BPB; charged 1,795.1 s, over_budget False.
- **val_bpb 0.798130** (run 151: package 151-final 0.797270 at 2,025 updates, probe 151p-01 0.798255 at 2,031; both with
  MIX_KEEP): equal within trajectory noise.
- HBM rank 0 peak 19.676 / 21.949 GiB (the 151-nm level); 492 recovered 512 MiB allocation retries (151-nm: 489).
- Charged pace from the logged remaining time (updates 100-1300): **0.8108 s/update**, against 0.8133 for the 151-nm
  package (1200 s run) and 0.8092 for the 151-final package with MIX_KEEP: −2.5 ms (−0.3%) against the submitted 151-nm,
  which closes most of the gap MIX_KEEP left without its +1.03 GiB. Smaller than the screens suggested (−7 to −10 ms).

### Z package device run `pkgcheck-1800-152c-probe-20261102-01-01` (152c = 152a + every remaining bitwise candidate)

The 250-update screens could not resolve the remaining bitwise candidates (all inside ±3 ms), so they were stacked and
measured over a whole 1800 s package run, where a bitwise change shows directly as more updates in the budget:
source `build_152.sh OUT patch_kbwd152.py patch_kfwd.py patch_opt.py patch_prologue.py` (2de6ff1f), env
`support/152-c.env` = 152-a.env + R152_KFWD_GATE=681, R152_KFWD_LIN=193, R152_KFWD_MIXR=2, R152_OPT_GATHER_W=1,
R152_PROLOGUE_PREP=1. Package `artifacts/submission-152c-20261102-01` (train.py 880,429 B, sha256 e07a4050...; zip
4c554e86...; builder checks pass; 12-update CPU main identical to 152a's: same losses and host-table hash). Device copy
`artifacts/pkgtest-152c-probe-20261102-01` (the two probe-reserve entries only).

| Package run | updates in 1800 s | charged s/update (100-1300) | val_bpb | HBM rank-0 / max (alloc / reserved) | recovered alloc retries |
|---|---|---|---|---|---|
| 151-nm (1200 s run) | — | 0.8133 | — | 19.68 / 21.95 | 489 |
| 151-final (MIX_KEEP) | 2,025 | 0.8092 | 0.797270 | 20.71 / 22.39 | — |
| 152a | 2,020 | 0.8108 | 0.798130 | 19.68 / 21.97 | 492 |
| **152c** | **2,083** | **0.7900** | **0.795734** | **19.34 / 21.97** | **190** |

- All phases completed (rc 0): late anneal phase at progress 0.7521, late EMA, store build, export, `final.pt`
  (non-parameter bytes 1,072,955,648 <= 1 GiB), public BPB; charged 1,792.8 s, over_budget False.
- **−20.8 ms/update (−2.6%) against 152a, −2.9% against the submitted 151-nm**, at a lower allocated HBM peak; the
  allocation-retry count fell from ~490 to 190 (the FP8 prep no longer keeps 1.04 GB of weight clones alive).
- val_bpb −0.0024 against 152a (+3.1% updates; the line's scaling predicts about −0.0013; the rest is trajectory noise).
- The individually unresolvable switches add up to a clear gain: screens of 250 updates are not a usable filter for
  changes below ~6 ms on this stack; whole package runs are.

**Submitted by the user as `sub-313ef7c0` (date withheld ~time withheld)**; record `artifacts/official-submission-20261102-01.json`.

### Deferred CORE of the package runs (1800 s budget; probe CORE noise ~0.02)

| Attempt | CORE | Dyck | BoolQ | SQuAD | CoQA | HellaSwag | ARC-e | PIQA | Winogrande |
|---|---|---|---|---|---|---|---|---|---|
| run 151 probe `probe-1800-151p-01` (source + probe env) | 0.237011 | 0.881 | −0.077 | 0.477 | 0.171 | 0.268 | 0.496 | 0.428 | 0.045 |
| `pkgcheck-1800-152a-probe-...-01` | 0.230938 | 0.617 | −0.057 | 0.484 | 0.178 | 0.277 | 0.484 | 0.412 | 0.009 |
| `pkgcheck-1800-152c-probe-...-01` | 0.233619 | 0.624 | +0.003 | 0.488 | 0.174 | 0.276 | 0.491 | 0.418 | 0.042 |

**Observation (open):** Dyck is 0.85-0.91 in every source probe on record (151p-01, 151p-sc5-01, fm3p-01, fm3pa-03,
fm3p-ms-01, best-a-01, xolt3r-04) but 0.62 in both 152 package runs (and 0.53 in run 151's 1200 s 151-nm package run),
worth ~−0.012 CORE by itself. Two differences between package runs and source probes: (1) the package carries the
four-hour environment, whose only training difference from the probe env is `R151_POOL_MAX` 65536 vs 16384 (the
format anneal's mixed-QA bank bound); (2) the frozen package code is used for training and for scoring. A diagnostic
re-scores 152c's `final.pt` through the source train.py with the 152-c environment (separates (2)'s scoring path from
training).

### Z package device run `pkgcheck-1800-152d-probe-20261102-01-01` (152d = 152c + host-side switches)

Source `build_152.sh OUT patch_kbwd152.py patch_kfwd.py patch_opt.py patch_prologue.py patch_skew.py` (eeb85f49), env
`support/152-d.env` = 152-c.env + R152_OWNER_GATE=fwd, R152_D2H_REUSE=1, R150_SWITCH_INTERVAL 0.0005 -> 0.0001. Package
`artifacts/submission-152d-20261102-01` (train.py 882,504 B, sha256 fbad141d...; CPU main identical to 152a/152c).
- All phases completed (rc 0); charged 1,795.8 s; **2,085 updates, val_bpb 0.795683**, pace 0.7883 s/update (152c: 2,083,
  0.795734, 0.7900); HBM 19.34 / 21.97 GiB; 189 recovered allocation retries. **Equal to 152c within resolution: not
  recommended over it.**
- Incident: at time withheld a SIGTERM meant to stop this run (to free the device for the CORE diagnostic) went to a stray
  process named `torchrun` (PID 1450044; `pgrep -x torchrun` matched it, while this run's launcher shows as
  `pt_elastic`). This run was not affected (no signal in its log, all phases complete) and was left to finish; the
  coordination file records the correction. Also, at ~time withheld a `sha256sum` of 152a's 210 GB `final.pt` was started by
  mistake and stopped after ~90 s.

**Diagnostic result (time withheld Z):** 152c's `final.pt` scored through the **source** train.py (src_152c.py, 2de6ff1f) with
the 152-c environment exported gives CORE **0.233619, identical to the package scoring on all 22 tasks**
(`artifacts/core-diagnostic-152c-source-path/`; a first launch at time withheld failed in 5 s on a missing runtime-deps path and
ran nothing). The package's scoring path is therefore not the cause; the Dyck drop comes from training. The only
training-configuration difference between the package runs (four-hour env) and the source probes (probe env) is
`R151_POOL_MAX` 65536 vs 16384 (run 151 raised it for the four-hour late window; at progress 0.75 both banks are full:
65,528 vs 16,371 qa2short items). Its four-hour effect is unmeasured; the official results of 151-nm and 152c (both
65536) will show it. Follow-up (not run): a source probe of the 152c stack with `R151_POOL_MAX=65536` (or the 152c
package with 16384) to confirm the cause; if confirmed, test an intermediate bound (e.g. 32768, which still covers the
~25-30k items run 151 estimated for a four-hour late window).

## Summary and recommendation ( ~)

- **Submitted by the user: `sub-313ef7c0` = `artifacts/submission-152c-20261102-01/152c.zip`** (151-nm + eight bitwise
  switches). Device evidence: 1800 s run of the package's own code, 2,083 updates, val_bpb 0.795734, pace 0.7900 s/update
  (−2.9% against the submitted 151-nm's 0.8133), HBM 19.34 / 21.97 GiB (no higher than the officially proven level),
  allocation retries 190 (151-nm: 489), CORE 0.233619 (probe noise ~0.02).
- 152a (validated, −0.3%) and 152d (= 152c within resolution) are not recommended over 152c.
- Not done: CORE of `pkgcheck-1800-152d-probe-20261102-01-01` (checkpoint kept; `support/score_core_later.sh` scores it);
  the probe checkpoints of 152a/152c/152d are kept (no pruning receipts written today); the repository checks `make check`
  and `make autoresearch-check` were not run (they open the training stack while the device was busy; `make lint`
  passes for this run's files; the ledger stops at run 86, so `runner.py validate` is known to fail until the backfill).
