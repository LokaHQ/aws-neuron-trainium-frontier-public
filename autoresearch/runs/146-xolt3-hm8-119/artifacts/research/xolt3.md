# XOLT v3: the full output-side stack (integrator notes, )

Build: `taskmix/patch_xolt3.py` on `train_xolt2h.py` 87eba35f (XOLT v2 on hm8) writes `train_xolt3h.py`. Tests: `taskmix/test_xolt3.py`. The kernels come from the fetch / scatter agents' files when both exist, otherwise from the draft `taskmix/xolt3_kernel_src.py`. The ctx selection comes from the ctx agent's `taskmix/xolt3_ctx.py`.

## Tables

All tables are zero-initialised, gradient-trained, and summed into the raw logits before the softcap.

| Switch | Key at position t (predicting t+1) | Rows |
|---|---|---|
| `R119_XOLT_PREV=1` | token t | 32768 |
| `R119_XOLT_SKIP=2,3,4` | token t−1 / t−2 / t−3 (none for t < d−1) | 32768 each |
| `R119_XOLT_CTX=n` | the selected exact order-2 context (token t−1, token t) | n |

The ctx contexts are the n most frequent over all ranks' batches of updates 0..`R119_XOLT_CTX_FREEZE`−1 (default 200), merged exactly and then frozen. Unselected contexts add nothing. The int32 key list (4n bytes) is stored data: the buffer `xolt_host.keys`.

The whole stack is switched on by `R119_XOLT=1 R119_XOLT_V3=1`. With `R119_XOLT_V3` unset the build is bitwise train_xolt2h, which T1 and T4 check.

## Device path (per rank: this rank's 512 columns of every table)

- **Memory:**
  - fp32 masters `[R_tot + 128, 512]`. Row R_tot is the "no key" row (zero, step 0); the 127 rows above are the scatter's duplicate scratch.
  - The fetch reads the masters directly (`R119_XOLT_FETCH=fp32`, the default) or an optional bf16 copy.
  - No gradient blocks.
- **(A) `olt_fetch_sum_rows`** (fetch agent): the in-kernel all-gather of the [K, N] ids, then per position fp8(fp32 sum of the K rows). There is one all_to_all, with one table's volume, into v2's 512 MiB rbuf.
- **(B) / (C)** are v2's add / take kernels, unchanged.
- **(D) `olt_exchange_scatter_apply`** (scatter agent): one exchange, then each table's duplicate-merged rows added straight into the masters. Each row is scaled by its precomputed step, which is gathered in-kernel by row id.
- **Host path** (the fix for v2's +210 ms):
  - `XOLT3Trainer.stage()` runs right after `next(train_loader)`, where the loop already blocks on its own H2D and synchronize.
  - It does the next update's key ids for every table (from the loader's CPU batch), the ctx observe / freeze, the global counts (gloo all-reduce), every row's step, and two H2D copies (ids [K, N] and step [R_tot+128, 1]).
  - Inside an update the XOLT path only queues kernels: no D2H, no H2D, no host wait.
- **Step rule** (row SGD, v2's rule per table with its own hits): `s_r = lr_kind·lrm / (n0 + max(C_r, hits_r))` with `C_r = min(C_r + hits_r, HCAP_kind)`.
  - Defaults: lr 1, n0 1, HCAP 512 for every kind, lrm coupling on.
  - Tuning switches: `R119_XOLT_LR_SKIP`, `R119_XOLT_LR_CTX`, `R119_XOLT_HCAP_SKIP`, `R119_XOLT_HCAP_CTX`, `R119_XOLT_LRM`.

## Scoring (host-side)

- **Storage:** `xolt_host` is a module whose `_apply` is a no-op (like `NgramStore`). It holds `weight [R_tot + 1, V]` bf16 (trained parameters; the last row is the zero no-key row) and `keys int32 [n]`.
- **No device copy, no dtype conversion:** `load_for_eval` adopts the memory-mapped checkpoint tensors, so the 64 scoring ranks share the page cache.
- **Per forward and batch row:**
  1. one host `index_select` of the K×T bf16 rows;
  2. one H2D;
  3. the fp32 sum over tables on the logits' device, added before the softcap;
  4. then the n-gram mixture.
- **Measured on this host** (K = 5, T = 1024, 8 threads): gather about 70 ms. The bf16 → fp32 conversion is about 100 ms on the CPU, so it is done after the H2D.
- **Estimated eval-public:** 2048 forwards × (70 ms gather + about 25 ms H2D of 320 MB) ≈ +195 s on top of about 307 s, i.e. about 500 s against the 1200 s limit.
- **CORE:** about 0.3 MB of host reads per scored position per rank. The 64 ranks share host memory bandwidth, so expect +20-60 s for a few-million-position CORE pass.

## Budgets for the full stack (prev + skip 2,3,4 + ctx 90,736)

- **R_tot:** 221,808 rows.
- **HBM per rank:** masters 433 MiB + rbuf 512 MiB + ids_g 20 MiB + ids / step 1 MiB, about 0.97 GiB. That is +0.29 GiB over v2's 677 MiB (v2 measured alloc 20.27 / reserved 22.125 GiB on hm8).
- **Stored data:**
  - ctx keys 362,944 B;
  - the 4 h run's non-parameter bytes 1,072,956,032;
  - prepare's margin 262,144;
  - total 1,073,581,120 ≤ 1,073,741,824 (160 KB spare).
  - A startup check raises if the n-gram store plus ctx keys would exceed the allowance.
- **final.pt:** +13.6 GiB of bf16 parameters (the stack plus the zero row). The export reserve scales with R_tot (30 s per 32768 rows).
- **ms per update** (estimate; see the kernel agents' notes for measured numbers):
  - v2-equivalent with the host fix: about +110-120 ms (kernels 107 ms);
  - each extra table: about +10-15 ms of gather plus about +40-50 ms of scatter RMW;
  - full stack (5 tables): about +330-360 ms.

## Scatter (D) and layout options

- **`R119_XOLT_SCATTER=legacy`** (default): the scatter agent's binding K-pass kernel. It is safe and slow, about 40-50 ms per table.
- **`R119_XOLT_SCATTER=planned`**: the one-pass `olt_exchange_scatter_apply_planned` with a host plan built in `stage()`:
  1. a gloo all_gather of every rank's [K, N] global ids (320 KB per rank at K=5);
  2. exact global counts from those ids (this replaces the counts all-reduce);
  3. the agent's native C++ `xolt3_plan_native`: **42 ms at full size**, against 288 ms for the numpy version;
  4. the plan H2D (48 MiB);
  5. `pstep = step[ptgt]` gathered on the device.
- Plan tensors are passed in the kernel's argument order (`XOLT3_PLAN_KEYS = spent, pent, ptgt, pstep, pkeep`). The device buffers are allocated from the first plan.
- **`R119_XOLT_LAYOUT=interleaved`**: global row = Kt·tok + slot for the Kt token tables (prev, skip2, skip3, skip4), ctx rows after. It is a pure id mapping, saved as `xolt_layout` and used consistently by stage, steps, export and scoring. It lets the planner form 4-row spans (one gather serving prev / t−1 / t−2 / t−3 entries) and matches the fetch agent's interleaving idea.
- **No cross-kernel overlap:** a NeuronCore runs one program at a time, so the exchange+scatter cannot run concurrently with the optimizer step, and the fetch-sum cannot overlap the forward. The plan must be uploaded at the sync-free `stage()` point, so it is built synchronously there, overlapping the device tail of the previous update. Native planner 42 ms plus bincount about 25 ms plus the gather and H2D: about 80-120 ms of host time against about 80-100 ms of device tail, so mostly hidden.

## Projected ms per update, full stack (K=5)

| Component | ms |
|---|---|
| fetch-sum | 44-46 (fp32 masters; about 31 with the fetch agent's interleaved gather) |
| add / take | about 10.5 |
| planned scatter | about 78-94 (agent's model) |
| host path | mostly hidden |
| **total** | **about 120-150 ms over the 0.87 s base (+14-17%)** |

For comparison, the legacy scatter totals about 280-330 ms, and v2 measured +210 because of host stalls that are now removed.

## Tests (test_xolt3.py): ALL PASS

- **T1:**
  - `R119_XOLT_V3` unset gives xolt2h bitwise: loss, gradients, eval logits, state_dict keys, saved config;
  - static warnings unchanged (only hm8's known `__import__`);
  - xolt2 mode is identical in both builds.
- **T2** (world 1, layouts stacked and interleaved):
  - key rows: skip shifts, causal ctx lookup, no key at row start;
  - the training head equals dense autograd (loss exact, backbone gradients);
  - scatter-apply equals the closed form `master − s_hit·Σ_hits dz` per table row (max error 3.6e-7), with per-kind lr, cap and n0;
  - the cap engages on the second update; repeated updates lower the loss.
- **T3** (world 4 over gloo, fp8 emulation; legacy+stacked and planned+interleaved):
  - ctx keys identical on every rank and equal to the exact global top-n;
  - exchanged rows = fp8(Σ_k table[id_k]);
  - scatter-apply equals the dense reference. In the planned case this goes through `xolt3_plan` and `xolt3_apply_plan_cpu`.
- **T4:** off-mode `main()` per-step losses equal xolt2h's while the lrm histories agree (24 logged steps).
- **T5** (`main()` with prev + skip2 + ctx 512 + the n-gram store, 1447 s):
  - ctx frozen in-run at update 10;
  - `xolt_host.weight [R_tot+1, V]` is a parameter and stays on the host; `xolt_host.keys` int32 sorted buffer;
  - `checkpoint_size_report`: 4,449,446,919 B checkpoint, 4,447,339,024 B parameters, 2,107,895 B non-parameter;
  - scoring = softcap(raw + Σ rows) with error 0;
  - causal and batch-independent with the n-gram mixture on.
- **T6:** `R119_XOLT_SCREEN_STEPS=20` exits cleanly with the stack: `xolt3: updates 20 | prev absmax 1.102 … | ctx … | ctx frozen True`.

## Current build (9e3e51dc) and probe configuration

Embedded: fetch `xolt3_k_fetch.py` 974b71ad (acc=3 interleaved), scatter `xolt3_k_scatter.py` 2fa719b9 (planned v2: span gathers, packed int32 plans, native C++ planner), ctx `xolt3_ctx.py` 8d6c9760. Every module is embedded at train.py module level, never through an exec'd namespace.

- **`R119_XOLT_LAYOUT=interleaved`**: with prev first, the fetch calls `xolt3_fetch_sum(..., acc=3, shifts=(0, d−1, …))`. The staged ids satisfy `xolt3_check_interleaved` (tested).
- **`R119_XOLT_FETCH`**: defaults to a bf16 copy under acc=3, otherwise fp32. The copy is refreshed by one eager pass per update. Override with `R119_XOLT_FETCH` / `R119_XOLT_FETCH_ACC`.
- **`R119_XOLT_PLAN_TCAP`**:
  - `tight`: proxy plan at the first update (65% ctx hits), used × 1.05, fixed for the run;
  - `span,plain`: explicit;
  - `""`: `xolt3_capacity`, which always fits.
  - An overflowing update falls back to the legacy kernel for that update.
- **HBM** (full stack, bf16 copy): about 1.2 GiB per rank (+0.52 GiB over v2). `R119_XOLT_FETCH=fp32` saves 217 MiB.
- **Projected device time:** about 110-120 ms per update over the 0.87 s base (fetch acc3 40-43, add/take 10.5, planned tight 55-60, copy refresh 2). The host stage is mostly hidden.

Probe RUN_ENV (hm8 env plus):

```
R119_XOLT=1 R119_XOLT_V3=1 R119_XOLT_SKIP=2,3,4 R119_XOLT_CTX=90736 R119_XOLT_LAYOUT=interleaved R119_XOLT_SCATTER=planned R119_XOLT_PLAN_TCAP=tight
```
