# 86-depth22-b16: trainer implementation notes (CPU only, )

Source: `train.py` is rendered from the exact submitted run-75 package (`autoresearch/runs/83-control-75/train.py`,
sha256 `b68fea87f8a4d0a7ac4ac0950da4be0cfb64810f9c851a565f44355c3bab0648`) by `support/render_candidate.py`
(28 anchored edits, each anchor occurring exactly once; the renderer refuses a changed parent and never overwrites).
`inference.py` is byte-identical to the parent's. Rendered sha256: see `artifacts/local-checks.json`
(`train_py_sha256`) and the renderer's JSON line. The levers follow `artifacts/design-2026-10-21.md` sections 2-3. No NKI kernel body, data selection, host memory, schedule, EMA, inference contract or checkpoint payload changed;
the eager (CPU / scoring) path reads none of the new switches.

## Switches (module constants next to the other feature flags)

| constant | default | lever |
|---|---|---|
| `DEPTH` | 22 (was 19) | the 22-block model |
| `DROP_DEAD_V` | True | (ii-a) `_FastAttentionPM` saves no `v3` |
| `ATTN_BWD_V_ARG` | `"none"` | what the attention backward passes for the unread `v`: `None`, or `"k3"` (an unread tensor) if the launcher rejects `None` |
| `FP8_PREP_GROUPS` | 4 | (v-a) weight-copy cache regrouped into the backward in ceil(22 / 4) = 6-layer groups; 1 = today's cache lifecycle, byte for byte |
| `MUON_MIXED_PLAN` | True | (iv) mixed-unit four-slot Muon owner chunks when whole parameters would need a doubled chunk |
| `HEAD_ROW_BLOCK` | 4096 | (i) chunked LM head (0 = today's unblocked head) |
| `HEAD_BLOCK_VIEWS` | True | head row blocks as views with a storage offset (False: a 12.6 MB copy per block) |
| `NORM_RECOMPUTE` | True | (iii) `_Fp8QkvRopePM` / `_Fp8Mlp` save `(r, rstd)` and recompute `bf16(r * rstd)` |
| `STARTUP_SELF_CHECKS` | True | rank-0 exactness checks before update 0 (device only, printed, never raised) |
| `MEMORY_TRACE` | True | per-rank allocator JSONL + rank-0 max-over-ranks lines (device only) |

Every switch is read at call time, so a device probe can bisect by editing one constant; `SWITCHES_OFF` in
`support/check_candidate.py` is the all-off set that reproduces the parent's Function paths on the CPU stubs.

## Edits, by function

| where | change | why |
|---|---|---|
| imports | `import json` | the memory trace's JSONL rows |
| constants | `DEPTH = 22`; the switch block above | the 22-block model; bisectable levers |
| `_norm_apply(r, rstd)` (new, after `norm`) | `(r.float() * rstd).to(r.dtype)` | the glue kernels' `h = bf16(r * rstd)` from their saved `r` and `rstd` (lever iii) |
| `CausalSelfAttention.forward` / `eager_forward` | new keyword `normed_from=None`, threaded to the NKI branch; `_Fp8QkvRopePM.apply(..., cos2d, sin2d, r, rstd)` (two extra args only when `ATTN_PM`) | hands the glue norm's `(r, rstd)` to the FP8 QKV Function (lever iii) |
| `_MixNorm.forward` / `backward` | returns `r, h, rstd`; backward takes an ignored `drstd` | `rstd` is already computed and saved; exposing it costs nothing (lever iii) |
| `_AddNorm.forward` / `backward` | returns `r2, h2, rstd`; backward takes an ignored `drstd` | same (lever iii) |
| `_head_loss_sum`, `_head_gemms`, `_head_norm_bwd`, `_head_row_block`, `_head_rows` (new) | block-sum loss; the two head GEMMs of `_head_bwd` on a block (fp32 outputs); `_head_bwd`'s fp32 RMSNorm backward unchanged over the full `[N, C]`; the block size rule (`HEAD_ROW_BLOCK` when it tiles the rows, else 0); view-or-copy of a kernel operand block | the chunked head's glue (lever i) |
| `_HeadCE.forward` | with a block size: `head_ce_fwd[2]` per `HEAD_ROW_BLOCK` rows, `loss = sum of block sums / N`, saves `t32, cat(lse), x, weight` (no logits); block size 0 keeps the parent's code | the `[N, V]` bf16 logits (1.07 GB) are never kept (lever i) |
| `_HeadCE.backward` | recomputes `xn, wT` (same `head_prep` graph), per block: `head_ce_fwd` -> `softcap_ce_bwd3` -> `head_gemms`, `dw` accumulated in fp32, `dxn` rows collected, then `head_norm_bwd` once | `dz` (1.07 GB) and the head temporaries exist per block only; `logits/dz/dxn` are row-local, only `dw`'s and the loss scalar's fp32 summation order changes (lever i) |
| `refresh_fp8_preps` | calls `_fp8_prep_register(blocks)` | the backward needs each parameter's layer index for the regrouped cache (lever v-a) |
| `_FP8_PREP_LAYERS`, `_FP8_PREP_BLOCKS`, `_fp8_prep_regroup`, `_fp8_prep_register`, `_fp8_prep_group_layers`, `_fp8_prep_build_group`, `_fp8_prep_entry` (new) | the registry; `FP8_PREP_GROUPS > 1`; ceil(L / groups)-layer groups; a group build = `_fp8_prep_all` on the subset (one compiled launch per group size: `_compiled("fp8_prep_group{n}", ...)`), replacing the cache; an entry lookup that rebuilds the parameter's group when missing (returns None only if nothing can be built, the callers then prep the single layer as the forward would) | the 1.04 GB weight-copy cache is alive for one 6-layer group (0.28 GB) during the backward instead of all 22 layers (lever v-a) |
| `_Fp8Mlp.forward` / `backward` | new input `rstd=None`; saves `(resid, rstd)` instead of `x` when given (materialises `x = _norm_apply(resid, rstd)` through the compiled `norm_apply` graph before the unchanged `mlp8_hidden` / `mlp8_bwd_lean` / `_COMPILED_FP8_BWD` calls); saves `(w1, w2)` instead of `(w1b, w2b, sc)` when regrouping and fetches them through `_fp8_prep_entry(w1)`; returns a 5th `None` | levers iii and v-a |
| `_fp8_lin_bwd_n`, `_ve_qkv_wgrad_n`, `_COMPILED_LIN8_BWD_N`, `_COMPILED_VEQKV_WGRAD_N` (new) | the QKV weight-gradient graphs on `_norm_apply(r, rstd)` instead of the saved `x` (the norm-apply fuses into the GEMM input: one Dynamo graph, no extra launch) | lever iii |
| `_ProjPM.forward` / `backward` | saves the fp32 `weight` instead of its bf16 copy when regrouping; backward fetches the copy through `_fp8_prep_entry` (falls back to `weight.to(bf16)`) | lever v-a |
| `_Fp8QkvRopePM.forward` / `backward` | new inputs `r=None, rstd=None`; saves `(r, rstd)` instead of `x` when given and `w` instead of `(wb, sc)` when regrouping; backward uses `_COMPILED_LIN8_BWD_N(g, r, rstd)` / `_COMPILED_VEQKV_WGRAD_N(g, r, rstd, ve, lam32, wb)`; returns two extra `None`s (their true gradient flows through `_AddNorm` / `_MixNorm` as today) | levers iii and v-a |
| `_FastAttentionPM.forward` / `backward` | with `DROP_DEAD_V`: saves `(q3, k3, o, lse, qT, kT, vT)`; backward passes `None` (or `k3`) as `v` | `fa_attn_bwd_pm2` / `fa_attn_bwd_pm` never read `v` (they load `vT`): 50.3 MB per non-XSA layer was dead (lever ii-a) |
| `Block.forward_glue` | unpacks `rstd` / `rstd2`; passes `normed_from=(r, rstd)` and `rstd2` when `NORM_RECOMPUTE` | lever iii |
| `GPT.forward` | refreshes the FP8 preps on every training forward when regrouping (not only when `fp8_stale`); clears `_FP8_PREP_CACHE` after the block loop, before the head, when regrouping | the regrouped cache is rebuilt by the backward; with gradient accumulation later micro-steps would otherwise prep per layer (lever v-a) |
| `install_compiled_islands` | compiles `_fp8_lin_bwd_n` and `_ve_qkv_wgrad_n` next to their originals | lever iii |
| `_anvil_seg_core`, `_muon_owner_step_mixed` (new, after `_anvil_owner_core`) | one `_anvil_tensor_core` call per unit-shaped segment on views of the flat master (`_compiled("anvil_owner_{k}x{rows}x{cols}", ...)` per signature), then one `COMM_DTYPE` cast of the chunk | lever iv |
| `_muon_plan_mixed`, `_muon_chunk_types` (new, before `PackedAnvilAdamW`) | the design study's `plan_mixed` on `_setup_muon`'s `(group, param, split, unit)` list: `[big \| single]` pairs, `[big \| t.q] [t.k t.v t'.q t'.k] [t'.v \| big]` triples, homogeneous tail; returns None unless the chunk is exactly four smallest-unit slots and fits the ranks | lever iv |
| `PackedAnvilAdamW._setup_muon` | after the homogeneous planner, when it needed `multiple > 1` and `MUON_MIXED_PLAN`: `_setup_muon_mixed` if the mixed plan applies; otherwise the parent's code continues unchanged (19 blocks: `multiple == 1`, byte-identical log line) | lever iv |
| `PackedAnvilAdamW._setup_muon_mixed` (new) | flat `live` / `grads_buf` at the plan's slot offsets (a split parameter's units consecutive, so `param.data` and `param.grad` stay single contiguous views), flat fp32 `master`, per-segment `velocity[2, k, *unit]` / `second[k, *cols]`, `tail_pad` from the tail chunk; `publish_masters`, `sync_gradients`, `zero_grad`, `_setup_tables`, the table all-gather aliasing and `save_checkpoint` unchanged | 22 blocks: `88 matrices in 55 chunks of 9437184 elements over 64 ranks` (was 37 chunks of 14155776): `grads_buf` 3.62 -> 2.42 GB (lever iv) |
| `PackedAnvilAdamW.step` | `if "segments" in mu: out = _muon_owner_step_mixed(mu)` before the unchanged homogeneous branch | lever iv |
| `_selfcheck_line`, `_startup_self_checks` (new, before `main`) | see below | the probe's exactness evidence |
| `_MemoryTrace` (new) | see below | the probe's memory evidence |
| `main` | `_startup_self_checks(model, device, rank, device_batch * SEQ_LEN)` and `memtrace = _MemoryTrace(out_dir, rank, device, distributed)` before the loop; `memtrace.point(step, "forward" / "backward" / "step")` after the forward, the backward and `optimizer.step()`; `memtrace.after_update(step)` after the control all-reduce (before the bad-loss raise) | the probe |

## Startup self-checks (rank 0, device only, before update 0)

Each check prints one `selfcheck <name>: k=v ...` line and never raises (a failure prints `failed=<repr>`):

- `selfcheck head_chunked: rows=16384 row_block=4096 views=True dx_bitwise=<bool> dx_max_abs_diff=<f> dw_max_rel_diff=<f> dw_mismatches=<n> loss_abs_diff=<f> loss_old=<f> loss_new=<f>`
  (the unblocked head vs the row-blocked head on the training row count of synthetic bf16 tokens and the real
  `lm_head.weight`; dx bitwise expected, dw / loss fp32-order only). If the row-block kernel launch rejects the
  storage-offset views, a `note=row-block views rejected, HEAD_BLOCK_VIEWS=False` line precedes it and the switch is
  flipped to the copy fallback for the run.
- `selfcheck attention_dead_v: heads=192 drop_dead_v=True v_arg=none mismatches_v_none=<n|error:...> mismatches_v_k3=<n|error:...>`
  (`fa_attn_bwd_pm2` with `v=None` and `v=k3` against `v=v3` on one layer's shapes; 0 expected). If `None` is
  rejected and `k3` is bitwise, `ATTN_BWD_V_ARG` is flipped to `"k3"` with a `note=` line.
- `selfcheck norm_recompute: rows=16384 h_mismatches=<n> h_max_abs_diff=<f> h2_mismatches=<n> h2_max_abs_diff=<f>`
  (`_compiled("norm_apply")(r, rstd)` against `mix_norm_fwd`'s `h` and `add_norm_fwd`'s `h2`; 0 expected).
- `selfcheck fp8_prep_regroup: groups=4 group_layers=[0, 1, 2, 3, 4, 5] entries=18 group_vs_all_mismatches=<n> group_vs_single_mismatches=<n>`
  (layer 0's regrouped entries against the all-layers refresh and the per-layer compiled preps; 0 expected).

Extra compile cost on rank 0: the unblocked head at 16384 rows (`head_ce_fwd`, `softcap_ce_bwd3`, `head_bwd`,
`head_loss`: the parent's shapes, not reused) and the 4096-row head graphs (reused by training). Memory transient:
about 3 GB before any activation exists. `STARTUP_SELF_CHECKS = False` skips all of it.

## Memory trace (device only)

`<out_dir>/memory-rank<RR>.jsonl`, one JSON row per line: `{"rank", "update", "phase", "monotonic", "allocated",
"reserved", "peak"}` from `torch.neuron.memory_allocated()`, `memory_reserved()`, `max_memory_allocated()` (a
missing call writes `null` plus a `note`). Rows: update 0 after `forward`, `backward` and `step`; `peak_reset` after
update 0 (`reset_peak_memory_stats()`, so compile-time scratch is excluded from the running peak); `running_peak`
at updates 1, 5, 20 and 100. At those updates every rank joins one MAX all-reduce of `[allocated, reserved, peak]`
(MiB, fp32) and rank 0 prints `memory: update <n> max over ranks allocated <x> GiB reserved <y> GiB peak <z> GiB`.

## CPU checks (`support/check_candidate.py` -> `artifacts/local-checks.json`)

RESULTS_PLACEHOLDER

Notes on the checks' construction:

- The NKI Function paths are reached on the CPU by loading the trainer with every `device.type == "neuron"` gate
  neutralized and the kernels replaced by indexable torch stand-ins (deterministic, row-local, same contracts;
  `fa_attn_bwd_pm2`'s stand-in never reads `v`, like the kernel). The parent is run through the same stand-ins, so
  "bitwise vs the parent" compares the two sources' glue code, not kernel numerics.
- The chain test calls `Block.forward_glue` as `GPT.forward` sequences it (skip pairs, the U-shared VE table on
  layers 0 and 3, the FP8 refresh before and the cache clear after the block loop replicated from `GPT.forward`).
- The 64-instance optimizer check drives the real `PackedAnvilAdamW` (`__init__`, `zero_grad`, `sync_gradients`,
  `set_schedule`, `step`) of both sources in one process with `_dp_world_rank` patched per instance and the two
  collectives mocked: the reduce-scatter is completed as a rank-ordered fp32 sum / 64 (position-independent, so
  bitwise plan-independent), the all-gather after every owner's update, replaying the trainer's post-wait
  `live.copy_` line; `publish_masters` is not driven (the fp32 masters are compared through the layout instead).
- The chunked-head check runs the real `_HeadCE` of both sources in fp32 for the pass criterion: CPU bf16 GEMMs
  round every row-block partial to bf16 before the `.float()` (rel 4e-3), unlike the compiled device graphs that
  accumulate in fp32 (run 42 measured 4.9e-7 for the same pattern); the bf16 run is reported as information
  (logits, dz and dx bitwise there too).
- `support/design_numbers.py` (the design study's reference script) had one `l` variable renamed to `line` so that
  `make lint` (E741) passes; no other change.

## Not testable on the CPU (device probe evidence needed)

- Whether the NKI launcher accepts `None` for the unread `v` and storage-offset row-block views for the head
  kernels (both auto-fall back at startup with a printed note), the compiled `norm_apply` rounding against the
  kernels' `tensor_scalar` output, and the compiled `(dz.t() @ xn).float()` block partials keeping fp32
  accumulation: all four are settled by the self-check lines before update 0.
- The in-place Anvil update through views of the flat master inside a Neuron-compiled graph (`_anvil_seg_core`
  on `master[a:b].view(k, *unit)`) and its per-segment graphs; the CPU run executes the same code eagerly.
- The actual per-rank peak, the step time (+10-26 ms per update estimated for levers i, iii, v-a; the smaller
  Muon collectives may return some) and the one-time compile cost of the new shapes.
- `torch.neuron.*` memory statistics themselves (the trace class is exercised with a fake API on the CPU).
