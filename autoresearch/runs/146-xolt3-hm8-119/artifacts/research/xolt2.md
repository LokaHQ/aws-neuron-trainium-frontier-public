# XOLT v2: why our output logit tables failed, and a fixed build

Author: engineering sub-agent (CPU only; no device job, no driver run). Build: `taskmix/patch_xolt2.py`, which writes
`train_xolt2.py` (on train_fp8n 06efdf34, sha256 **21b16a57**) and `train_xolt2h.py` (the same patch on train_hm8 54585c46,
sha256 **87eba35f**). Tests: `taskmix/test_xolt2.py`. Simulators: `taskmix/xolt2_sim/` (`sim_row.py`, `sim_xolt.py`,
`sim_late.py`; results `rownoisy.jsonl`, `row.jsonl`, `waveA.jsonl`, `lateA.jsonl`).

## 0. Bottom line

1. **XOLT1 failed because of its optimizer, not because of fp8.**
   - Per-element AdamW moves every logit of a hit row by about the LR per update, however small its gradient. That is sign-SGD behaviour.
   - It fits frequent rows fast, which is the early gain seen on the device.
   - On rows with few hits it produces a growing sawtooth: steady drift down, then a jump when the token occurs.
   - At real sample scale, on a row with 5 hits per update, Adam 0.002 is neutral at update 400 and **+0.013 nats** worse by update 1899. Adam 0.02 is **+0.076** worse.
   - This matches the device record: LR 0.002 helped at updates 100-299 (−0.008) and hurt from about 300 (+0.005). LR 0.02 diverged.
2. **OLT failed for three reasons:**
   - hashed keys: each row mixes thousands of unrelated contexts;
   - a constant full mean step every update (PSCALE=1, LR 1), whose noise never decays. In the sim, the same step on an exact key still costs **+0.012..+0.030** on a 5-hits/update row;
   - an in-place **bf16** table, which rounds small updates away.
3. **fp8 e4m3 rows and fp8 dlogits·2²¹ are harmless for an SGD-trained table:** ≤ 1e-4 nats in every simulation (entries stay small, absmax < ~3). bf16 rows would double the 512 MiB receive buffer and every exchange. **So the kernels stay unchanged.**
4. **The fix is row-wise SGD on the softmax gradient with a per-row running-mean step:**
   - `w_r -= lr·lrm·Σ_hits dz / (n0 + max(C_r, hits_r))`, with `C_r = min(C_r + hits_r, HCAP)` (defaults lr 1, n0 1, HCAP 512).
   - In the realistic simulation regime it is the only rule that **never hurts any row**, and the fastest of the safe rules.
   - It has no optimizer state beyond 32768 counts, so it saves 128 MiB per rank against XOLT1.
5. **Device-ready:**
   - The kernels are sha-identical to XOLT1's, which passed the full-size 64-rank kernel test on date withheld.
   - The new device code is two small XLA graphs plus one all-reduce.
   - Estimated cost: about 677 MiB per rank of HBM and about +110-115 ms per update (+13%).
   - **Skip tables are not built:** with unchanged kernels each one needs its own 512 MiB buffer, which would run out of memory.
6. **A new risk to watch (hypothesis, not tested):**
   - A context-free bigram table memorises the bigrams of the *training mixture*, re-laid and taskmix lanes included, and applies them to natural validation text.
   - That fits XOLT1's train-loss gap (about +0.005) being much smaller than its val gap (+0.017), and its damage on general-LM CORE tasks.
   - The probe should compare the train-loss gain with the val-BPB gain.

## 1. Evidence from the device logs

- **XOLT1 (lanes4, train_xolt4 6b1d1e90), 64 ranks, train loss against the d22w control at the same update.** The lanes differ, so read this coarsely.

  | LR | 0-99 | 100-199 | 200-299 | 300-399 | 400-799 | val BPB | updates |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 0.002 | −0.003 | −0.008 | −0.007 | +0.005 | +0.005..+0.007 | 0.8258 (control ~0.809) | 1750 vs 1925-1993 |
  | 0.02 | −0.014 | +0.072 | +0.178 | +0.248 (stopped) | | | |

  At LR 0.02 the health trace showed skip weights going negative by update 200 (backbone damage).
- **XOLT1 memory:** allocated peak 20.40 GiB and reserved 22.25 GiB, against 19.61 / 21.93 for the controls (d22z, fp8x2ng). The 804 MiB per rank was predicted exactly.
- **XOLT1 step cost:** 1750 updates against 1925 for fp8x2ng-01 (−9%); the kernels measured 107 ms per update.
- **OLT (v31):** helped below about 600 updates (−0.01), hurt later (+0.006), val 0.8219 against 0.8099.

## 2. Simulations (CPU; TORCH_DEVICE_BACKEND_AUTOLOAD=0, ≤ 32 threads)

### 2.1 Why the sample scale matters

At the real 1,048,576 positions per update, the median position's row gets **377 hits per update**. Only 9% of position mass sits in rows with fewer than 10 hits per update, and in a 30-minute probe 95% of positions use rows with more than 1e4 total hits.

A full-vocabulary joint simulation on the CPU (4096 positions per update) is 256× noisier per row. So I built `sim_row.py`:

- One table row at a time, with its **real** hits per update: 38.5k, 4k, 398, 40 and 5.
- The hits are split over the row's top 64 preceding tokens by real frequency.
- **Fresh** targets are drawn each update from smoothed trigram "truth" distributions counted on 48M tokens of training shards 00100-00199.
- The expected CE is computed exactly.
- The per-position fp8 rounding of dz·128 is emulated exactly.
- There are 1900 updates with the run's lrm schedule.

Two backbone error models:

- **noisy (closest to a trained backbone):** `log b = log q + s_t(σ·ε_ctx + δ)`. Here ε_ctx is per-context log noise that no per-row table can fix, and δ = ±0.5 on 2% of tokens is a shared bias that a table can fix. The scale s_t falls from 1 to 0.5 over the run.
- **leak (early-training-like):** `b = λ_t q + (1 − λ_t)·p_unigram`, with λ_t going from 0.6 to 0.9. This is a large, shared, log-ratio residual.

### 2.2 Results (ΔCE nats against no table, at update 1899, with update 400 in brackets)

Noisy backbone, the late regime:

| rule | 38.5k hits/upd | 4k | 398 | 40 | 5 |
|---|---:|---:|---:|---:|---:|
| Adam 0.02, fp8 (XOLT1 diverged run) | −0.0043 (−0.0146) | −0.0052 | −0.0035 | +0.0003 | **+0.0764** (+0.0883) |
| Adam 0.002, fp8 (XOLT1 probe) | −0.0045 (−0.0155) | −0.0056 | −0.0050 | −0.0032 | **+0.0132** (+0.0012) |
| mean, lr 1 (OLT step, exact key) | −0.0032 | −0.0038 | −0.0046 | −0.0041 | **+0.0125** (+0.0297) |
| mean, lr 0.3 | −0.0023 | −0.0027 | −0.0034 | −0.0038 | +0.0054 |
| plain SGD (per-hit step 2.5e-5) | −0.0032 | −0.0020 | −0.0005 | −0.0006 | −0.0000 |
| update-EMA, T = 16 | −0.0011 | −0.0017 | −0.0018 | −0.0027 | −0.0023 |
| **cap, H = 512 (default)** | −0.0032 | −0.0038 | **−0.0043** | **−0.0033** | **−0.0019** |
| cap, H = 2048 | −0.0032 | −0.0038 | −0.0030 | −0.0023 | −0.0010 |
| cap, H = 2048, fp8 rows + grads | −0.0032 | −0.0037 | −0.0029 | −0.0023 | −0.0010 |

Leak backbone, the early regime: Adam fits fastest, at −0.047..−0.064 on frequent rows. The cap rules reach −0.030 / −0.032, and cumulative 1/count (`ema1_cum`) only −0.001..−0.004 (it freezes rows).

On the 5-hits/update row, Adam 0.02 is +0.074 and the mean step +0.001. The cap rules stay negative on every row. Dropping the lrm multiplier helped slightly here (cap 2048: −0.0318 against −0.0297). This is the "help early" phase seen on the device.

Joint full-vocabulary simulation (`sim_xolt.py`: learned 3-token MLP backbone, softcap 10, 4096 positions per update; stopped at update 200-400 for CPU budget):

- fp8 forward/grad against fp32: identical (master − forward ≤ 1e-4).
- Post-softcap placement was −0.072 against −0.045 for pre-softcap with the same rule. But the backbone is weak there (loss about 6.8). This is weak evidence.

Late simulation (`sim_late.py`, fixed interpolated-trigram backbone, update-EMA T100 with fp8): −0.0057 overall but **+0.012 on novel bigrams**. Even SGD on a small sample over-penalises unseen continuations. At real scale the sample is 256× larger, so this effect is much smaller.

### 2.3 Diagnosis per candidate

| Candidate | Verdict |
|---|---|
| Per-element Adam moving every logit of a hit row by about LR | **Main cause of XOLT1's failure.** Rows with few hits get growing damage (+0.013 at lr 0.002, +0.076 at 0.02); frequent rows gain fast early. Same signature as on the device. |
| fp8 e4m3 forward rows | **Not a cause** for SGD tables: ≤ 1e-4 nats. Adam tables are larger (absmax 1.7-4.3 in the sim, up to the ±32 clamp on the device), so fp8 error grows with them. |
| fp8 dlogits·2²¹ (underflow of p < 7.6e-6) | **Not a cause:** ≤ 1e-4. SGD pushes on such tokens are negligible anyway. Under Adam, underflow sets the floor where the push-down stops. |
| Hashing collisions (OLT) | **Cause** (rows average the residuals of about 4,500 contexts, per-batch mixtures, noise), by construction; not simulated separately. |
| Constant per-update mean step (OLT PSCALE=1, LR 1) | **Cause:** its noise never decays. +0.012..+0.030 on rare rows, even with exact keys. |
| bf16 in-place table (OLT) | Contributes (updates below half an ulp are lost); the fp32 master fixes it. |
| Softcap interaction | Secondary. Post-softcap looked better only in the weak-backbone sim, and it needs new CE kernels, so it is left for phase 2. |
| lrm schedule / warmup | Minor: the cooldown helps averaging, and no-lrm was slightly better in the leak regime. Kept on. |
| 1/count step freezes rows | **Confirmed:** cumulative 1/count is 10-30× slower than the capped rule. Fixed by the cap: the per-hit step never goes below 1/512. |
| Train-mixture (lanes) bigrams applied to val | **Hypothesis**, consistent with XOLT1's small train gap against its large val gap. Mitigation would be a lane mask on table gradients, which needs per-token lane tags from the loader. |

## 3. Design (patch_xolt2.py)

**Default off.** With R119_XOLT unset the build is bitwise train_fp8n:

- the GPTConfig field `xolt_rows = 0` is popped from the saved and logged config, like fp8h's own fields;
- loss, gradients, eval logits, state_dict keys, config dict and the static submission warnings are identical (T1);
- `main()` on a tiny CPU config gives bitwise-equal losses for every update while the wall-clock lrm histories agree (T4).

**Table:**

- Exact previous-token table, 32768 × 32768, zero-initialised.
- Position t adds row `idx[t]` before the softcap.
- Vocab-parallel: each rank owns 512 columns (fp32 master, bf16 fetch copy, fp32 gradient block) and a 32768-entry hit-count state.

**Kernels:**

- Unchanged: `train_v33`'s v4 block is sha-checked (7ba8411e).
- They are called exactly as XOLT1 calls them: fetch with bf16 table → fp8 rows; add into the bf16 logits; take dz·2²¹ → fp8; exchange plus scatter into the fp32 block (agg fp32, fence 1).

**Update (after the optimizer step):**

1. The exchange and scatter give `g` = the mean-loss gradient.
2. `hits_r`: at the top of the update the rank's ids go to the host (64 KB), are counted with `torch.bincount` there, and are summed with `dist.all_reduce` over a dedicated gloo group.
3. On the host, in float64: `C_r ← min(β·C_r + hits_r, HCAP)`, and the per-row step `lr·lrm·W·N / (n0 + max(C_r, hits_r))`. The step goes to the device (128 KB).
4. Four plain eager device ops: `w.sub_(g[:R] * step[:, None])`, clamp ±32, the bf16 copy, and the gradient zeroed.

There is no torch.compile on the XOLT path. The first build compiled the update into one XLA graph; it failed in neuronx-cc (INTERNAL_ERROR IJXL901) at update 0 of the first device screen. That graph mutated a view of an input in place (`g_full[:R].mul_`, then `g_full.zero_()`). The device test of the eager version passes: error 0 against the CPU reference, deterministic, **3.65 ms per update**. A frequent row (more than 512 hits in an update) takes the plain mean step `lr·mean(dz)`; a rare row averages its last about 512 hits.

**Scoring:**

- `xolt_weight` is a registered bf16 parameter [32768, 32768], 2 GiB in final.pt.
- `load_for_eval` adopts it from the memory-mapped checkpoint. The eager tail adds `table[idx]` before the softcap, then the ngram1 store mixes in.
- Causal and stateless: the table is a function of the position's own input token.

**n-gram fit:** fit batches capture the table-augmented per-token NLL (`loss_rows` of the fused CE).

**Export:**

- `R119_XOLT_EXPORT=fwd` (default) saves bf16 of the fp8 rows the forward saw.
- `master` saves bf16 of the fp32 master.
- The export is collective and charged, and runs before rank 0's n-gram build, with a 30 s reserve.

**Switches:**

| Switch | Default | Meaning |
|---|---|---|
| `R119_XOLT` | off | `=1` turns the table on |
| `R119_XOLT_RULE` | ema | ema, sqrt or const |
| `R119_XOLT_LR` | 1.0 | step numerator |
| `R119_XOLT_N0` | 1 | prior hit count |
| `R119_XOLT_T` | 0 | update-EMA window of C_r; 0 = cumulative |
| `R119_XOLT_HCAP` | 512 | cap of C_r in hits |
| `R119_XOLT_LRM` | 1 | multiply the step by lrm |
| `R119_XOLT_CLAMP` | 32 | master clamp |
| `R119_XOLT_EXPORT` | fwd | fwd or master |
| `R119_XOLT_SCREEN_STEPS` | 0 | LR screen: stop after N updates and exit **without a checkpoint** |
| `R119_XOLT_FENCE`, `_CHUNKS`, `_V4`, `_FP8`, `_RESERVE` | as XOLT1 | |

**Compliance:**

- The table starts at zero and changes only through gradients of the model's own next-token loss, backpropagated through the model's output, inside the timed run. It is eligible trained parameters: 2 GiB credited by `prepare.checkpoint_size_report` (T5).
- The hit counts are optimizer state and are never saved.
- No stored data is added; the n-gram store's ≤ 1 GiB is unchanged.
- Shards 00000-06499 only.

**HBM and time per rank:**

- Memory: master 64 MiB, bf16 copy 32 MiB, gradient 64 MiB, rbuf 512 MiB, ids 4 MiB, counts 0.25 MiB, about **677 MiB** in total (XOLT1 had 804).
- Estimated on fp8n: about 20.3 GiB allocated and about 22.1-22.25 GiB reserved peak. XOLT1 ran at 22.25 GiB reserved without OOM.
- Time: about 107 ms of kernels plus 3.65 ms for counts, all-reduce, step and apply (measured on the device, 2 ranks), so **about 111-115 ms per update** (0.85 → about 0.965 s). That is about 1750 updates per 30 minutes and about 14,700 per 4 h, against 16,640.

**Skip tables (R119_XOLT_SKIP): refused.**

- With unchanged kernels each extra table needs its own 512 MiB rbuf and its own exchange (+0.7 GiB and +100 ms per table), which would run out of memory.
- The cheap design is phase 2: every table's gradient at a position equals dz, so one backward exchange can serve K tables. It needs (a) a gather-sum fetch that adds K rows on the owner before the fp8 cast, and (b) the scatter run K times with K id lists over the same received buffer.
- Cost would be about +160 MiB per table per rank and about +15-25 ms per table. Both kernels are new and would need a 64-rank kernel test.

**Post-softcap placement: not built.** It needs a CE path over `softcap(z) + r`: an in-place cap of the raw logits, the CE at cap ≈ ∞, and the backbone gradient times `1 − (c/10)²` from saved values. That costs a new kernel variant plus about 1 GiB of HBM, which does not fit.

## 4. CPU tests (`test_xolt2.py`; run with `source xolt2_sim/cpuenv.sh`)

- **T1 off-identity:** loss, gradients, eval logits, state_dict keys, the saved config dict and prepare's static warnings, all bitwise or equal.
- **T2 world 1:**
  - the training head with a random table matches dense autograd of the scoring model (loss, backbone gradients, the table gradient block with max error 0);
  - hit counts equal the bincount;
  - the closed form of the ema step, the two-update EMA, the hcap rule, the sqrt and const rules;
  - repeated updates lower the loss.
- **T3 world 4 over gloo with fp8 emulation:**
  - rows equal `fp8(bf16(table))[ids]`;
  - the gradient block equals the sum over ranks of `fp8(dz·gscale)·coef`;
  - all-reduced counts equal the global bincount;
  - the SGD closed form holds per column block, every rank applies the same per-row step, and the export assembles the table.
- **T4 off `main()`:** losses equal train_fp8n's (and train_hm8's for xolt2h) for every step until the wall-clock lrm histories differ (100 updates).
- **T5 `main()` with R119_XOLT=1 and the n-gram store:**
  - export → final.pt → `load_for_eval`;
  - `xolt_weight` is a registered parameter, fp8-exact, `xolt_updates == steps`;
  - scoring equals `softcap(raw + table[idx])`;
  - causal and batch-independent with the mixture on;
  - `checkpoint_size_report` credits the 2 GiB as parameters, and non-parameter bytes stay within 1 GiB.
- **T6:** `R119_XOLT_SCREEN_STEPS=25` exits cleanly after 25 updates without a checkpoint.

Results: see section 8 (both builds).

## 5. Device steps for the main session

0. **Update-path device test (done: ALL PASS on 87eba35f, 3.65 ms per update).** `taskmix/xolt2_devtest.py`, with 2 ranks and the build given by `XB_SRC` / `XB_SHA`. Its docstring has the command; `XB_CPU=1` gives a CPU dry run. Its `sync()` bug is fixed.
1. **Kernel test: none required.** The kernel block is byte-identical to XOLT1's, which passed `xolt_ktest.sh` in full at 64 ranks (fence 1, fp32 block) at time withheld. Rerun `/mnt/frontier-data/autodata-analysis/xolt_ktest.sh fence1` only for extra assurance.
2. **What the 64-rank screen checks beyond that test:** the gloo group at 64 ranks, the D2H of `idx` each update, and the whole step. Check that its train.log has:
   - the `xolt2: ... MiB per rank | row SGD rule ema lr 1.0 ... hcap 512.0` line;
   - `hbm1 mem update 0/1/10/100`: expect about 20.3 / ≤ 22.3 GiB;
   - `xolt: updates N | block absmax ...` every 100 updates: absmax ≲ 5, rms ≲ 0.1, mean near 0;
   - dt about 0.96 s.
3. **300-update LR screen** (train loss only; the screen writes no checkpoint, so the probe runner's eval-public step will fail as expected). Compare the mean train loss over updates 100-199 and 200-299 with `probe-1800-fp8x2ng-01/train.log` at the same updates (same seed, data and lrm):

   ```
   B="R119_HOSTMEM_FP8=1 R119_HOSTMEM_ROWS_MULT=2 R119_NGRAM=1 R119_NGRAM_FIT_START=0.80 R119_XOLT=1 R119_XOLT_SCREEN_STEPS=300"
   RUN_ENV="$B R119_XOLT_LR=1.0 R119_XOLT_HCAP=512" bash /mnt/frontier-data/autodata-analysis/gen_run.sh probe xolt2 21b16a57 xolt2_scr_lr1_h512 01
   RUN_ENV="$B R119_XOLT_LR=2.0 R119_XOLT_HCAP=512" bash /mnt/frontier-data/autodata-analysis/gen_run.sh probe xolt2 21b16a57 xolt2_scr_lr2_h512 01
   RUN_ENV="$B R119_XOLT_LR=1.0 R119_XOLT_HCAP=128" bash /mnt/frontier-data/autodata-analysis/gen_run.sh probe xolt2 21b16a57 xolt2_scr_lr1_h128 01
   ```

   Decision rule:
   - Pick the best mean delta over 200-299.
   - Prefer LR 1 / HCAP 512 if the candidates are within 0.002: screens favour aggressive settings, as both OLT and XOLT1 showed.
   - Reject any run whose delta over 200-299 is worse than over 100-199 by more than 0.003 (the late-hurt signature).
4. **30-minute probe** (BPB only via gen_run probe; compare with fp8x2ng-01 0.808920, 1925 updates):

   ```
   RUN_ENV="R119_HOSTMEM_FP8=1 R119_HOSTMEM_ROWS_MULT=2 R119_NGRAM=1 R119_NGRAM_FIT_START=0.80 R119_XOLT=1 R119_XOLT_LR=1.0 R119_XOLT_HCAP=512" \
     bash /mnt/frontier-data/autodata-analysis/gen_run.sh probe xolt2 21b16a57 xolt2_lr1_h512 01
   ```

   For the hm8 stack, use `gen_run.sh probe xolt2h 87eba35f ...` with hm8's own RUN_ENV plus the same `R119_XOLT_*` switches. Check that gen_run's hash list accepts the run directory's current train.py; its copy logic is unchanged.

   Watch for:
   - the train-loss delta trend over 1000-1700 (it should stay ≤ 0);
   - the val BPB delta against the late train-loss delta. If val is much worse than train, that points to the lane-mixture hypothesis.

## 6. Expected gain and risks

**Expected gain:**

| Run | Expected BPB against its control |
|---|---|
| 30-min probe | +0.002 to −0.006 |
| 4 h | −0.003 to −0.012 |

- These include about 9-12% fewer updates.
- Them Bones' full previous-token block gave −0.018 at 4 h on a model without our hashed bigram-style input heads, so part of it overlaps with what we already have.
- The simulation gains are relative only; their absolute size depends on the backbone error model.

**Risks:**

- **Lane-mixture memorisation** (section 2.3). Mitigation: mask the lane positions out of the table gradient (needs per-token tags from the loader), or a smaller LR.
- **HBM headroom** of about 0.0-0.2 GiB reserved: the same as XOLT1, which ran.
- **Step time** +13%.
- **Screens are biased toward aggressive steps**, because early in training the table's residual is large.
- **Pre-softcap saturation** for entries pushing past ±10 (clamp 32).
- **CPU tests cover numerics, not device timing or memory.**
- **4 h behaviour is unmeasured:** XOLT1's damage grew over time.

## 7. Files

| File | What it is |
|---|---|
| `taskmix/patch_xolt2.py` | the patch: `[SRC] [DST]`, defaults train_fp8n → train_xolt2 |
| `taskmix/train_xolt2.py` | 21b16a57 |
| `taskmix/train_xolt2h.py` | 87eba35f |
| `taskmix/test_xolt2.py` | `XOLT2_SRC` / `XOLT2_BASE` env for the hm8 stack; `--main` for T4-T6, `--screen` for T1-T3 + T6 |
| `taskmix/xolt2_devtest.py` | 2-rank device test of the update path |
| `taskmix/xolt2_sim/cpuenv.sh` | sets TORCH_DEVICE_BACKEND_AUTOLOAD=0 |
| `taskmix/xolt2_sim/tok_data.py` | tokenises shards 00100-00199 and 06499 |
| `taskmix/xolt2_sim/sim_row.py`, `sim_xolt.py`, `sim_late.py` | the simulators |
| `taskmix/xolt2_sim/*.jsonl` | simulation results |

## 8. Test results (CPU, TORCH_DEVICE_BACKEND_AUTOLOAD=0)

**Builds 21b16a57 (fp8n) and 87eba35f (hm8), after the compile fix:**

- **T1, T2, T3 and T6: ALL PASS.**
- T1 compares the static submission warnings with file names stripped. The hm8 base already carries `forbidden call: __import__()`, and xolt2h inherits it unchanged. **Check it before any submission.**
- T6's stats line was `xolt: updates 25 | block absmax 1.230 rms 0.0010 mean +0.0000 | rows hit 8783`.

**Builds fffb2ef9 / ca0e6dd5, before the fix (same export, load and scoring code):**

- **T4 PASS on both:** bitwise losses for 100-110 updates with an equal lrm history; the saved model_config is identical.
- **T5 PASS on both** (1177 s, 556-573 updates):
  - `xolt_weight` is a registered parameter, fp8-exact, absmax 2.5;
  - checkpoint 2,268,340,745 B, of which 2,266,235,408 B are parameters and 2,105,337 B non-parameter;
  - scoring error 0 against `softcap(raw + table[idx])`;
  - causal and batch-independent with the n-gram mixture on (difference 0);
  - the table changes the logits (max 1.3-1.4).

**Device:**

- `xolt2_devtest.py` on 87eba35f: **ALL PASS**, 3.65 ms per update (run by the main session).
- The first 64-rank screen on ca0e6dd5 failed at update 0 in the compiled `xolt_sgd` graph (neuronx-cc IJXL901). That led to the fix above.
