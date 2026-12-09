# Run 82: Run 75 with fused NKI block kernels

## Idea

On date withheld the user asked for experiment 82: run 75's model, data and schedule (the official rank-2 entry, `sub-b34e061a-rq1`) with large fused ("mega") NKI kernels for the forward and backward passes, to cut the update time and train more tokens in the fixed budget, iterating with short device runs. The parent source is the exact submitted run 75 `train.py` (`b68fea87…`, device batch 16, 1,048,576-token updates), not the canonical batch-32 file. The [plan](artifacts/experiment-plan.json) pins hashes, topology, numerical bounds and the decision criterion.

## Hypothesis

Fusing the residual glue and adjacent GEMMs into fewer kernels keeps intermediates in SBUF and removes launches, so at unchanged (bitwise) numerics the update gets faster. Falsifier: no fused kernel beats the chain it replaces on the device.

## Changes

Kept (all bitwise equal to the replaced code on the device):

- `proj_addnorm_pm_fwd` (`MEGA_POST`): head merge + out-projection + `r2 = r + a` + RMSNorm in one kernel; `a` never leaves SBUF. `_ProjAddNormMlp` runs it and the FP8 MLP as one autograd unit on the 16 non-XSA blocks; its backward runs the replaced units' kernels in their autograd order.
- `DIRECT_WGRAD`: each Muon weight gradient is copied into its packed reduce-scatter view by the backward that produces it (73 of 76 matrices). The 2.15 GB buffer is no longer zeroed and AccumulateGrad no longer adds into it; only the three XSA projection views and the last chunk's pad are zeroed, and `sync_gradients` fails if a direct gradient was not written.

In the source but off, pending a device measurement: `BACKGROUND_THREAD_NICE` (renice the host-memory update and loader threads) and `CONTROL_ASYNC` (control flags reduced on a CPU gloo group and read one update later; not bitwise, since the schedule then reads the previous update's progress).

Measured and rejected: `mix_lin8rope_fwd_pm` (mix-norm fused into the FP8 QKV + RoPE kernel; `MEGA_PRE = False`), `mlp8_bwd_an`/`mlp8_bwd_an2` (add-norm backward fused into the FP8 MLP dgrad; removed) and `mlp8_fwd_y_dt` (MLP transposes on the DMA engines; removed).

Support: [probe82.sh](support/probe82.sh) (unscored, checkpoint-free 262-update probes through [profile_wrapper.py](support/profile_wrapper.py), optional rank-0 runtime profile and all-rank boundary timestamps), [check_fused.py](support/check_fused.py) (one-core bitwise checks and pipelined timing), [kernel_profile82.py](support/kernel_profile82.py) (per-engine device profiles), [bench_d2h.py](support/bench_d2h.py), [bench_transpose.py](support/bench_transpose.py), [remote.py](support/remote.py) (SSM staging).

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

All on the date withheld host (`i-REDACTED`), 64 LNC2 ranks, seed 42, all 6,500 shards verified, 262 updates; median of the 232 unprofiled updates 20–258, boundary to boundary. Evidence: [local-checks.json](artifacts/local-checks.json).

**Attempt:**

- **base-profile-01** — Source: run 75 submitted, `b68fea87`; Median update: 734.4 ms; Δ: —; p10 / p90: 723.9 / 748.8; Logged losses vs base: —
- **post1-profile-01** — Source: + proj/add-norm fusion, `5eeb89b3`; Median update: 729.2 ms; Δ: −5.2 ms; p10 / p90: 719.5 / 744.1; Logged losses vs base: identical
- **post2-profile-01** — Source: + direct weight gradients, `a56f1763`; Median update: 724.5 ms; Δ: −9.9 ms (−1.35%); p10 / p90: 714.8 / 739.8; Logged losses vs base: identical (31 of 31)

Baseline per-update breakdown (rank 0): device busy 660 ms, idle 48 ms, 471 executions. MLP backward 154.5 ms (compiled weight gradients 72.7, `mlp8_bwd_lean` 61.2, `mlp8_hidden` 20.6); attention 105 ms (`fa_attn_bwd_pm2` 53.5, `ropenorm_bwd2_pm` 26.9, forward 18.4); QKV 88 ms; `mlp8_fwd_y` 55.5 ms; residual glue 41.8 ms plus 9.4 ms of AccumulateGrad adds; head 51 ms; communication and optimizer ~70 ms; launch gaps 18.5 ms; step boundary ~30 ms.

Single-core fused-kernel checks, pipelined device time per call (20 queued calls per sync):

**Fused kernel:**

- **`proj_addnorm_pm_fwd`** — Replaces: `proj_pm_fwd` + `add_norm_fwd`; Bitwise: yes; Chain: 1.044 ms; Fused: 0.658 ms
- **`mix_lin8rope_fwd_pm`** — Replaces: `mix_norm_fwd` + `lin8rope_fwd_pm` (plain / U-skip / VE); Bitwise: yes; Chain: 1.84–1.90 ms; Fused: 1.78–2.16 ms
- **`mlp8_bwd_an`, `an2`** — Replaces: `mlp8_bwd_lean` + `add_norm_bwd3` (sync-timed); Bitwise: yes; Chain: 4.01 ms; Fused: 4.87, 4.57 ms
- **`mlp8_fwd_y_dt`** — Replaces: `mlp8_fwd_y`; Bitwise: yes; Chain: 2.71 ms; Fused: 3.61 ms

Per-engine device profiles (one core, ms): `mlp8_fwd_y` total 2.68, TensorE 2.33, ScalarE 1.78, VectorE 1.04; `mlp8_bwd_lean` 3.02 / 2.00 / 1.87 / 1.59; `fa_attn_bwd_pm2` 2.75 / 2.57 / 2.27 / 2.23; `lin8rope_fwd_pm` 1.28 / 1.15 / 1.12 / 0.95; `lin8_bwd_v` 1.18 / 1.09 / 1.02 / 0.96; `proj_pm_bwd` 1.29 / 1.22 / 0.28 / 0.15; `ropenorm_bwd2_pm` 1.24 with VectorE 1.06 and no TensorE. A TensorE transpose of the [16,384 × 4,608] MLP tile costs 0.30 ms of TensorE; the same transpose on HWDGE DMA costs 1.12 ms of DMA.

Scheduling probes (all-rank update timestamps; candidates differ from post2 only in the named flags). "Clean" excludes updates over 1.5 s:

**Attempt:**

- **post2-profile-01 / post2-skew-01 / post2-stall-01** — Flags on top of post2: none (same source, three runs); Median: 724.5 / 726.1 / 726.2; Mean: 733.2 / 786.7 / 808.1; Clean mean: 725.8 / 726.7 / 726.3; Updates > 1.5 s: 4 / 12 / 15
- **post3-skew-01** — Flags on top of post2: host-memory and loader threads at nice 10; Median: 717.9; Mean: 771.2; Clean mean: 719.2; Updates > 1.5 s: 12
- **post6-skew-01** — Flags on top of post2: `CONTROL_ASYNC`; Median: 722.8; Mean: 760.8; Clean mean: 723.4; Updates > 1.5 s: 7
- **post5-skew-01 / post5-stall-01** — Flags on top of post2: host-memory thread at nice 10 + `CONTROL_ASYNC`; Median: 715.6 / 715.6; Mean: 842.5 / 821.9; Clean mean: 715.5 / 716.8; Updates > 1.5 s: 20 / 18

The ~2.4 s updates are not caused by these flags: the identical post2 source gave 4, 12 and 15 of them across the session. A timing trace of the training thread on all ranks (`STALL_TRACE`) puts them inside `HostMemory.gather`'s device copy, i.e. the device finishing late on every rank, never in the CPU row lookup or the update-thread wait. Every probe, including run 75's own source, logs 349–513 failed 512 MiB HBM allocations (`TDRV:dmem_alloc_internal ... occupied 23.6 GB of 25.8 GB`) that the allocator recovers from by flushing and retrying; when a retry is expensive all ranks wait ~2.4 s at the next collective. Run 59's four-hour log shows no such updates after warmup in ~1,900 sampled updates, so they appear concentrated in the first few hundred updates that short probes consist of.

### Four-hour run (full-14400-03)

Launched date withheld on the user's order with the post5 source (`3ab513db`: `MEGA_POST`, `DIRECT_WGRAD`, host-memory update thread at nice 10, `CONTROL_ASYNC`), after `full-14400-01`/`-02` were refused by the device guard (the collaborator-session checks held `/dev/neuron0`; no training). Completed with both scorers ([record](artifacts/full-14400-03.json); small evidence files SHA256-verified locally, the 72 GB checkpoint retained on the server).

**14400 s:**

- **Updates** — Run 82: **19,732**; Run 59 (local, 4 h): 19,073; Run 75 (official): —
- **Steady update time** — Run 82: ~724 ms; Run 59 (local, 4 h): ~750 ms; Run 75 (official): —
- **Public BPB** — Run 82: **0.724990**; Run 59 (local, 4 h): 0.730645; Run 75 (official): 0.728846 (official scale)
- **CORE** — Run 82: 0.289201; Run 59 (local, 4 h): 0.291201; Run 75 (official): 0.302580

The speed gain held over four hours (+3.5% updates against run 59). Local and official BPB are separate measurements: with run 59's local-to-official offset (+0.0034, one data point) run 82 would be ~0.7284 officially. CORE is 0.013 below run 75's official value; no local run 75 control exists on this host to separate variance from a real effect of `CONTROL_ASYNC` (the only non-bitwise change). The user continued on this source (run 87).

Step-boundary analysis: the 16 MB host-memory gradient copy itself takes 1.68 ms in isolation (any destination); in training the boundary idles the device ~30 ms across that copy, the control all-reduce (8 ms on rank 0, waiting for peers), lazy allocations and the first launches. Across all 64 ranks (post2-skew-01) the update boundaries spread by 9.7 ms median (p90 14.9, max 27.7) with no persistently slow rank (median lag per rank 2.9–5.4 ms).

## Analysis

The big kernels already keep TensorE 87–94% active, and their vector and scalar engines are close behind, so a glue epilogue lengthens them unless the host kernel has idle engine capacity. Only the bf16 out-projection has it (ScalarE/VectorE well below TensorE), which is why `proj_addnorm_pm_fwd` is the one fusion that pays (0.39 ms per call, ~5 ms per update). Monolithic per-block kernels are also capped by SBUF: the FP8 MLP weights alone occupy ~110 KB of 192 KB per partition, so the weights of a whole block cannot stay resident.

The remaining large pool is device idle (~48 ms per update on rank 0), much of it waiting at two collectives per update for the slowest rank under random ~10 ms host jitter. The direct gradient writes removed ~5 ms of device work besides the fusion.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 3 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

Fused kernels, direct gradient writes, the host-memory renice and the asynchronous control channel gave +3.5% updates in a four-hour run (19,732 against run 59's 19,073), local BPB 0.724990 and CORE 0.289201. The kernel and gradient changes are bitwise; the control channel is not. Deeper fusion of the FP8 and attention kernels does not pay on this hardware as implemented. No scored run; a longer run needs the user's order.

## Next Ideas

- Probe `BACKGROUND_THREAD_NICE = 10` and `CONTROL_ASYNC` with all-rank boundary timestamps (post3), once run 83's four-hour control frees the device.
- Add-norm backward inside `proj_pm_bwd` (TensorE-bound with idle ScalarE/VectorE), which needs a per-program row split of its weight gradient.
- XSA merge + projection + add-norm in one forward kernel for the three XSA blocks.
