# Training-side levers next to architecture: optimizer, schedule, numerics, tokens, compute

This is a CPU-only desk study: I read our sources, reports and logs, plus web sources from year withheld-year withheld. Nothing ran on the device, and no training or scoring ran.
`R` = `autoresearch/runs/`; `T` = `R153-qapack-152/train.py` (the f2/f6 source); `L` = f2's four-hour log `R153-qapack-152/out/full/full-14400-f2-20261102-01-01/train.log`. All BPB deltas are expected **four-hour** deltas against f2 (local 0.695879, CORE 0.358563, 17,473 updates).

## 0. Bottom line

- **No training-side lever in our record or in the year withheld-year withheld literature is worth −0.01 at our scale and horizon.**
  - The realistic total for what fits before date withheld is **−0.001 to −0.004** (central about −0.002).
  - The leaders' 0.669-0.683 cannot be explained by optimizer settings alone. The bpb-gap and top-three analyses place it in backbone recipe or architecture we cannot observe.
- **Anvil is already the year withheld speedrun optimizer.**
  - modded-nanogpt record 92 (date withheld) lists "ANVIL optimizer" with sampled softmax, hashed n-gram tables and FP8 MLPs ([README](https://github.com/KellerJordan/modded-nanogpt)).
  - Our `_anvil_tensor_core` (T:21754-21791) has the same pieces: the twin rails 0.85/0.98 with weight 0.4385 engaging at 514 (T:21740-21744), the six-map whitening cascade (T:21730-21737), the NorMuon low-rank equalizer (T:21780-21786), cautious weight decay gated by the slow rail (T:21789-21790) and the `max(1, rows/cols)^0.5` shape scaling (T:21788).
  - So NorMuon, Polar Express-style polynomials, CWD and momentum warmup are **all in already**. Their measured gains do not come again.
- **One real difference from upstream Anvil turned up.** Upstream couples weight decay to the **square** of the LR. Ours is linear: lr·WD (§2, lever 4).
- **Best single bet for the final four-hour run:** `R153_WD_MULT=0.75` (env-only, already in the source at T:198) on top of whichever package is final.
  - Expected −0.001 to −0.002 BPB.
  - Condition: the pending official result of run 141 (`sub-69569500`, WD ×0.75 on maxcore-04) is not negative. Details in §3.

## 1. What we run now (verified in code and log)

| Item | Value | Where |
|---|---|---|
| Matrix optimizer | Anvil (Muon family): 6 polynomial maps, NorMuon equalizer β2 0.9, twin momentum rails, cautious WD | T:21730-21791 |
| Matrix LR | 0.04375 × `R119_MATRIX_LR_MULT` 0.75 = **0.0328** | T:195, T:23377; f6-4h.env |
| Matrix WD | **0.0299**, applied as `effective_lr · WD · w · aligned`, i.e. **linear in lr**. `R153_WD_MULT` is unset in f2/f2r/f5/f6 | T:198, T:21790 |
| AdamW groups | embed lr 0.5625, betas (0.8, 0.995), wd 2.99e-4; head 0.0075, (0.8, 0.96), wd 2.99e-3; scalars 0.25×0.5, (0.9, 0.95); aux 0.0625, (0.9, 0.95); eps 1e-10 | T:193-197, T:21188-21199 |
| Env LR multipliers available | `R119_MATRIX_LR_MULT`, `R119_SCALAR_LR_MULT`, `R151_EMBED_LR_MULT`, `R151_HEAD_LR_MULT`, `R151_AUX_LR_MULT`, `R151_VE_LR_MULT`, `R153_WD_MULT` | T:23377-23383, T:198 |
| Schedule | 20-step warmup, constant, then **1−sqrt** (not linear) over the last 50 % of the charged budget, floor 0.02, quantized to 32 levels | T:638-654, T:23309-23322 |
| Where the LR actually ends | **lrm 0.051**: progress is elapsed / 14,400 s (T:27495), but training stops about 400 s early for the finalization reserve (T:27284-27290, T:27479-27487). The cooldown therefore reaches only t ≈ 0.945, and the 32-level grid holds 1/32 of the shape from t 0.91 onward | L:5399-5403 (`lrm 0.051`, `remaining_time 399s`) |
| Momentum | rail β 0.85 → 0.93 over 240 updates, back to 0.85 over the estimated final 50 | T:23326-23331 |
| Late EMA | start 0.9, half-life 0.02 of the budget, period 10, blend 0.65; 133 samples in f2 | T:23086-23100, L:5594 |
| Host-table rows | Adam (0.8, 0.995) at lr 0.1326 × lrm (also ends at 0.051 × lr) | T:387-408, T:15982 |
| Numerics | bf16 compute; FP8 e4m3 for the MLP fwd+dgrad, QKV fwd+dgrad and the embedding one-hot bwd; **wgrad, out-projection and head are bf16**; Muon grads reduce-scatter in fp32 | T:577-579, 600-630 |
| Loss shaping | logit softcap 10 (tuned: C 30 cost +0.0053) | T:184-191 |
| Batch / shape | 64 × 16 × 1024 = 1,048,576 tokens per update, no gradient accumulation | T:165-171 |
| HBM (f2, rank 0) | allocated peak 19.244 GiB, reserved peak 21.949 GiB | L:3302 |

Timescale arithmetic (f2):
- Per-update decay ηλ = 0.0328 × 0.0299 = 9.8e-4 for square matrices, so τ ≈ **1,020 updates = 5.8 % of the run**.
- Tall matrices (MLP up, ×2 shape scale) have τ ≈ 510 updates (2.9 %).
- The cautious mask lengthens both, plausibly about ×2.
- The Power Lines AdamW optimum, interpolated to about 40 TPP, is about 0.15 of the run ([arXiv 2505.13738](https://arxiv.org/html/2505.13738v2)). That points to slightly less decay, not to a large change.

## 2. Ranked levers

| # | Lever | Mechanism and evidence | Our state | Expected 4 h ΔBPB | Risk (divergence / HBM / step) | CORE | Effort | Test |
|---|---|---|---|---|---|---|---|---|
| **1** | **Matrix WD ×0.75** (`R153_WD_MULT=0.75`) | Our official WD ×0.5 alone on maxcore02: **−0.0023** (128, `sub-ef8024d5`). Theory: [Wang & Aitchison year withheld](https://arxiv.org/abs/2405.13698) (optimal timescale is fixed in epochs, so λ falls with data) and [Power Lines](https://arxiv.org/html/2505.13738v2) (τ_opt ∝ TPP^−0.52); [Semenov et al. year withheld](https://arxiv.org/html/2509.01440v1) find smaller WD better for longer runs | WD 0.0299 at MATRIX_LR ×0.75, so lr·WD is already 0.75× the original (T:198, T:21790) | **−0.001 to −0.002** | Divergence low to moderate (below). HBM 0, step 0 | Small risk: [Singh et al. 2023](https://arxiv.org/abs/2311.08360) find L2 regularisation keeps in-context learning from fading. Official CORE at WD ×0.5 was −0.0025 (noise ±0.012) | none (env) | four-hour only. WD acts late ([D'Angelo et al.](https://arxiv.org/abs/2310.04415)), so a probe cannot decide it. Read `sub-69569500` first |
| **2** | **Bitwise speed (−2 to −3 % step)** | −0.029 BPB per doubling of updates, i.e. ~0.0004 per 1 % of step. Named items in `R152-speed-151/report.md:96-122`: late forward start on logical cores 2/3 (10-15 ms), RS-pack cat 7.2 ms, boundary `.cpu()` 20.7 ms, hm8 code H2D 8.8 ms | 0.78-0.80 s per update; 11.6 % device idle (`R152` profile) | **−0.0006 to −0.0013**, plus ~+0.001 CORE (compute channel) | Bitwise, so no divergence. HBM: any new buffer must be rechecked against 19.24/21.95 GiB (MIX_KEEP's +1.03 GiB crashed an official run) | + (small) | medium to high (kernel and host work) | 1800 s package run judged by update count (screens resolve only ±3 ms) |
| **3** | **One LR constant from the pending blind results**: SCALAR_LR ×0.25 (144) or MATRIX_LR ×0.6 (142) | Our official one-constant gains: SCALAR_LR ×0.5 −0.0045 (140), MATRIX_LR ×0.75 −0.0017/−0.0015 (129/137). LR* falls with horizon, LR* ∝ D^−0.32 or steeper ([Bjorck et al.](https://arxiv.org/html/2409.19913v3)) | f2 has ×0.75 / ×0.5 (f6-4h.env) | **0 to −0.0015**, only if the pending result is positive | Lower LR is the stabilising direction. HBM 0, step 0 | ~0 (noise) | none (env) | Portal result only. **Do not stack with lever 1** in the final run unless both scored alone (no stacking of untested pairs; 137 NaN) |
| **4** | **WD tied to the LR schedule (decay ∝ lr², as upstream Anvil)** | Upstream `track_1_short/optim/anvil.py` sets `eff_wd = wd_mul·weight_decay·lr` and then multiplies it by the per-matrix eff_lr, so decay scales as lr². Its Adam groups do the same with a cautious mask ([anvil.py](https://github.com/KellerJordan/modded-nanogpt/tree/master/track_1_short/optim)). Record 43 "Cautious Weight Decay w/ schedule tied to LR": 2.313 → 2.284 min (−1.25 %, CWD and schedule together; README). [Correction of Decoupled Weight Decay (arXiv 2512.08217)](https://arxiv.org/abs/2512.08217) argues for λ ∝ γ² from steady-state norms (no numbers in the abstract) | Ours is linear: `effective_lr·WEIGHT_DECAY` (T:21790; the docstring T:21759 says it "retains the control's coefficient"). In the cooldown our decay falls as lrm; upstream's falls as lrm² | **−0.0005 to −0.0015**, sign uncertain | Changes only the last 50 % (lower decay late), so the early dynamics stay bitwise f2's. Divergence risk lower than a global WD cut. HBM 0. Step 0 (one more multiply in the compiled core; lr is already a runtime tensor) | Same CORE caveat as lever 1, but milder | low (3-5 lines + CPU equivalence check; new compile) | four-hour only. **An alternative to lever 1, not an addition** |
| **5** | **AdamW β2 raised in the cooldown** (head 0.96 and scalars 0.95 → 0.99) | [Dremov et al. year withheld](https://arxiv.org/pdf/2508.01483): cooldown β1/β2 move the result as much as the cooldown shape. Higher β2 "consistent improvements"; the secondary summary says very large β2 (~0.9999) was best ([arXiv 2512.18373](https://arxiv.org/pdf/2512.18373)). I could not read primary numbers | Port exists for v16 (R132, `sub-b81a89ae`, result pending); **not in the 153 source** | **−0.0003 to −0.0015** | HBM 0, step ~0. Divergence ~0 (raising β2 only damps) | ~0 | medium (re-port `port132.py` into the packed small-group AdamW) | Portal result first. Otherwise a four-hour run |
| **6** | **Host-table row optimizer: row LR ×1.5, or rows exempt from the cooldown** | Rows are sparse. A row seen late gets lr 0.1326 × 0.05, so late-visited rows barely move. The tables carry most of our BPB (fp8x2ng ablation: 0.144). This mirrors `OM_COOLDOWN=False` (T:560) for the OM rows. No external evidence at our scale | `R97_ROW_LR_MULT` / `R97_ROW_BETA1` exist (T:405-408), but run_control **refuses `R97_*` in timed runs** (T:399-401): needs a rename | **0 to −0.002** (wide) | HBM 0. Host CPU unchanged (same apply). Divergence: rows are Adam-bounded; fp8 table range checked by `HOSTMEM_FP8_LIMIT` (T:14740) | ~0 (the tables are CORE-neutral) | low (rename the switch, CPU check) | **Probe-testable**: 1800 s pair vs c0, same stream (R153_LATE_ONLY style). Promote only at ≤ −0.0015 |
| 7 | Schedule horizon fix: normalise the cooldown to the actual stop point (budget − reserve), so the last ~500 updates reach the floor instead of 0.051 | [Straight to Zero (Bergsma et al., ICLR year withheld)](https://arxiv.org/abs/2502.15938): decay to zero beats 10× decay, more so at high TPP. Semenov: 0.01× beats 0.1× | Ends at 0.051 (L:5403). Official floor 0 gave −0.0001 (130); probe floor 0.08 gave −0.0008 (121). So the end LR is flat around 0.02-0.08 | **0 ± 0.0005** | none | 0 | low | Not worth a slot. The measured floor insensitivity covers it |
| 8 | FP8 for wgrad / out-projection / head GEMMs | trn2 FP8 TensorE throughput is ~2× bf16. The compiled wgrad is 66.6 ms/update and near the bf16 peak (`R152-speed-151/report.md:36-43`). The speedrun moved MLP down-proj and backward to FP8 (records 84, 89, 90). DeepSeek-V3 trains wgrad in FP8 with 1×128 tile scales ([arXiv 2412.19437](https://arxiv.org/abs/2412.19437)). [Fishman et al. year withheld](https://arxiv.org/abs/2409.12517): FP8 instabilities appear only late in long runs (SwiGLU outliers; we use ReLU-family MLPs) | wgrad, proj and head are bf16 (T:577-579) | −0.001 to −0.002 if −3 to −5 % step and quality-neutral | Quality risk over 18 B tokens. New kernels (HBM for scales ~0) | ± | **high** (new NKI kernels plus numerics checks: days) | **Not feasible before 11-04** |

### Not recommended (evidence says ~0 or negative here)

| Lever | Reason |
|---|---|
| NorMuon / AdaMuon / Polar Express / CWD as "new" | Already in Anvil. NorMuon's "11.31 % over Muon at 1.1B" ([arXiv 2510.05491](https://arxiv.org/abs/2510.05491)) and CWD ([arXiv 2510.12402](https://arxiv.org/abs/2510.12402)) are banked. AdaMuon's element-wise second moment overlaps the NorMuon equalizer |
| "Muon is Scalable" RMS matching (0.2·√max(A,B)) / MuonClip | RMS matching exists to reuse AdamW LRs. Our LRs are tuned directly. MuonClip (Kimi K2) caps QK logits, and we already have QK RMSNorm fused into the QKV GEMM (T:583-586) |
| Z-loss | Softcap 10 and QK-norm already bound the logits. Z-loss is a stabiliser with no BPB gain reported at ~1B (PaLM, OLMo 2). Pending `sub-597188d3` |
| Label smoothing | Mis-calibrates the very probabilities BPB scores. Pending `sub-4b19870e`; prior +BPB |
| Document masking / BOS-aligned packing | Measured +0.004 (run 96) and +0.0165 (best-fit, probe). The eval reads stream windows without BOS ([Barbero et al.](https://arxiv.org/html/2504.02732v4)) |
| BOS drop | ~0.03 % of tokens; pending `sub-278d2858`; expected ~0 |
| Length / window curriculum | The scorer fixes 1024-token windows (`prepare.py`). The speedrun's seq-len and window schedules (config `TRAINING_STAGES`) save attention FLOPs at 2-3k context. Ours is ~11 % of device time (attention fwd+bwd ~76 of 703 ms), so the ceiling is a few % of early-phase time. That needs new kernel shapes and compiles, and risks the eval-geometry mismatch |
| Batch warmup (small early) | Run 52: 512 k batches are worse, because per-step overhead does not halve on our stack. Merrill et al.'s 43 % fewer steps ([arXiv 2505.23971](https://arxiv.org/abs/2505.23971)) saves serial steps, not tokens/s |
| Late batch ramp to 2 M | Theory supports it (B_crit ∝ D^0.5; Muon tolerates large batches). But it needs gradient accumulation, with HBM and RS plumbing under the cap, and the only gain is run 28's +5 % tok/s over ~40 % of the run (≤ −0.0008). Four-hour only, high effort |
| Upstream speedrun schedule constants (linear 0.80 cooldown, LR floor 0.30; [config.py](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/config.py), [schedule.py](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/schedule.py)) | Tuned for ~1,140 steps. Our 0.50 fraction was re-derived twice (T:640-647). Our floor is flat (121, 130). Linear vs 1−sqrt: the shape gap is small and our 1−sqrt was tuned (Hägele et al. [arXiv 2405.18392](https://arxiv.org/abs/2405.18392); Dremov) |
| EMA / LAWA / schedule-free on top of the decay | WSM ([arXiv 2507.17634](https://arxiv.org/html/2507.17634v1)): no gain from combining merging with decay. Run 121 matrix EMA −0.00024. The late EMA is already on |
| Adam every other step (speedrun record 39, −1.2 % time) | Our AdamW tables are ZeRO-sharded NKI kernels that are not on the profile's top list. The gain is ≤ 1 %, and it changes training semantics, so a four-hour run would be needed |
| MTP, offset softcap, XOLT, GCM | Measured neutral or negative (150, 146, 147) |

### Divergence analysis for levers 1 and 4

- The one official NaN was MATRIX_LR ×0.75 **with** WD ×0.5 (137 `sub-dfabca33`). WD ×0.5 alone at MATRIX_LR ×1 finished positive (128).
- For Muon-like updates with decoupled decay, the steady-state weight norm scales as √(η/λ), and the decay timescale as 1/(ηλ). Relative to the original recipe:

| Setting | η×, λ× | norm √(η/λ) | timescale 1/(ηλ) | Outcome |
|---|---|---|---|---|
| original (maxcore02) | 1, 1 | 1.00 | 1.00 | ok |
| WD ×0.5 (128) | 1, 0.5 | 1.41 | 2.00 | ok, −0.0023 |
| MLR ×0.75 + WD ×0.5 (137) | 0.75, 0.5 | 1.22 | **2.67** | **NaN** |
| f2 now | 0.75, 1 | 0.87 | 1.33 | ok |
| **f2 + WD ×0.75 (lever 1)** | 0.75, 0.75 | **1.00** | **1.78** | inside the completed range |

- Norm growth does not explain the NaN: 128 had the larger norm and finished. A long decay timescale might; the NaN case has the longest. A random numerical event fits too.
- **f2 + WD ×0.75 restores exactly the original equilibrium norm, and its timescale lies between two completed official runs.** That is the main reason I rank it first.
- Lever 4 lowers decay only after progress 0.5. At its end the timescale is about 20× longer than now, a regime with no record on our line. That is another reason not to stack 4 with 1.

## 3. Feasibility and the single best bet

- **Window.** The device is busy until ~time withheld, and the reservation ends date withheld: ~15 h.
  - A four-hour run plus finalization and both scorers takes ~5 h. An 1800 s probe with scoring takes ~1 h.
  - So the window holds: one probe, plus one four-hour run, plus one more four-hour run if nothing slips.
  - Realistically: **at most one optimizer experiment and the final four-hour run.**
- **What can be decided without the device.** The portal results of 131-136 and 141-144 decide levers 1, 3 and 5 for free. Whoever has portal access should read "My Submissions" before time withheld. Every lever except 2 and 6 is late-acting, so probes cannot decide them.
- **Best single bet:** `R153_WD_MULT=0.75` (env-only) on the final package (f6, or f2r per the plan).
  - Expected −0.0015 ± 0.0015 BPB. CORE expected −0.002 ± 0.012 (noise).
  - Condition 1: `sub-69569500` (141) must not be negative; if it is unread, the 128 evidence plus the norm table above still favour it.
  - Condition 2: the final package's own stream and CORE changes have been read first, so the WD change is not confounded with the f5/f6 lane changes. If the final run must be the submission and cannot absorb a crash, run it without the WD change. That is the zero-risk choice, and it costs the −0.0015.
  - Predeclare the decision rule: BPB at least 0.0008 better and CORE not more than 0.006 worse than f2/f6.
- **If one probe slot is free before the final run:** spend it on lever 6 (row LR, after renaming the `R97_` switch). It is the only untested training-side lever a probe can read. Promote it only at ≤ −0.0015 at matched updates.
- **If a positive result arrives for 142 or 144, do not add it to WD ×0.75 in the same final run.** Pick the larger one-constant official gain.
- **Honest expectation for the final run:** f2-class 0.694-0.696 local. Reaching ~0.686 is **not** achievable from training-side levers in this window. The −0.01 target would need lever-sized gains comparable to store v2 or the 16 tables, and the record and the literature offer none for optimizer or schedule changes at a ~1B backbone tuned this hard.

## Sources

- modded-nanogpt: [README record table](https://github.com/KellerJordan/modded-nanogpt) (records 26, 36, 38, 39, 41-43, 46, 48, 50, 53, 72, 84, 89, 90, 92), [track_1_short/config.py](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/config.py), [schedule.py](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/schedule.py), [optim/anvil.py](https://github.com/KellerJordan/modded-nanogpt/tree/master/track_1_short/optim), all read date withheld.
- Optimizers: [NorMuon, arXiv 2510.05491](https://arxiv.org/abs/2510.05491); [Cautious Weight Decay, arXiv 2510.12402](https://arxiv.org/abs/2510.12402); [Correction of Decoupled Weight Decay, arXiv 2512.08217](https://arxiv.org/abs/2512.08217).
- Weight decay and schedules: [Wang & Aitchison, ICML year withheld](https://arxiv.org/abs/2405.13698); [Power Lines, arXiv 2505.13738](https://arxiv.org/html/2505.13738v2); [Semenov et al., arXiv 2509.01440](https://arxiv.org/html/2509.01440v1); [D'Angelo et al., arXiv 2310.04415](https://arxiv.org/abs/2310.04415); [Straight to Zero, arXiv 2502.15938](https://arxiv.org/abs/2502.15938); [Dremov et al., arXiv 2508.01483](https://arxiv.org/pdf/2508.01483) and the summary in [arXiv 2512.18373](https://arxiv.org/pdf/2512.18373); [Hägele et al., arXiv 2405.18392](https://arxiv.org/abs/2405.18392); [WSM, arXiv 2507.17634](https://arxiv.org/html/2507.17634v1).
- Batch size: [Merrill et al., arXiv 2505.23971](https://arxiv.org/abs/2505.23971); [Bjorck et al., arXiv 2409.19913](https://arxiv.org/html/2409.19913v3).
- FP8: [Fishman et al., arXiv 2409.12517](https://arxiv.org/abs/2409.12517); [DeepSeek-V3, arXiv 2412.19437](https://arxiv.org/abs/2412.19437).
- Other: [Singh et al. 2023, arXiv 2311.08360](https://arxiv.org/abs/2311.08360); [Barbero et al., arXiv 2504.02732](https://arxiv.org/html/2504.02732v4).
- Read only via search summaries, not the primary text: the Dremov β2 numbers, and the CWD Muon tables.
- Repo: `R153-qapack-152/artifacts/helpers/bpb-gap-analysis.md`, `top3-analysis-20261103.md`; reports R121, R128-R137, R140-R145, R150-R152; `reports/BPB CORE and training practices.md`; `research_notes/BPB CORE and training practices/bpb_model_optimizer.md`.
