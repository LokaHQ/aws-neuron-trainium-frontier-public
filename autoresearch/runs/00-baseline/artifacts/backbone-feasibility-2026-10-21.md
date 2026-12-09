# Experiment 84 feasibility: bigger dense backbone on the run-75 trainer (CPU, read-only)

Date: date withheld. Scope: CPU analysis of the submitted run-75 trainer only. Nothing ran on a Neuron
device, no torchrun, nothing written into the repository. All line numbers refer to
`/tmp/claude-1000/-home-ubuntu-aws-neuron-trainium-frontier/1ca0cc9c-08ec-4030-a5c8-ccfd28008e8b/scratchpad/pkg75/train.py`
(9,648 lines, sha256 `b68fea87…` per `pkg75/manifest.json`). That copy differs from
`autoresearch/runs/75-hostmem-4gram/train.py` only in the launch-env block (lines 32-39), the batch
constants (`DEVICE_BATCH_SIZE`/`TOTAL_BATCH_SIZE` = 16 / 1,048,576 here; the repository file carries
32 / 2,097,152 at its lines 61-62, since it lacks the env block) and the frozen eval dtype (254-255, 9074). The numbers below use the
packaged values (device batch 16, 1,048,576 tokens per update, 64 ranks, seq 1024, vocab 32768).

Files in this directory:

- `compute_feasibility.py`: the script; imports the trainer with `importlib`, builds each backbone with
  the trainer's own `build_config`/`GPT`, runs the trainer's own packer `PackedAnvilAdamW._setup_muon`
  (through `GPT.setup_optimizer`) with `_dp_world_rank` patched to a 64-rank world, and evaluates the
  HBM budget model of section 2.
- `feasibility_numbers.json`: every number in this document, machine-readable.
- `run.log`: the script's full output, including the trainer's own `packed muon:` log lines.

Environment: `/home/ubuntu/workspace/native_venv` (Python 3.12.3, torch 2.11.0+cpu, `nki` importable so
the kernels are *defined* but never traced; `torch_neuronx` present but never used). `prepare.py` imports
`tiktoken`, which that venv lacks; the script substitutes an empty stub module for any missing
`prepare.py` import before loading the trainer (nothing from those modules is called). The import
executes only module-level definitions (`main()` is never called); `HOSTMEM_EXTERNAL` is set to `True`
exactly as `main()` does at 9373-9374, so `GPT()` builds no 68.7 GB host tables. Wall time about 40 s.

Legend: **[computed]** = produced by the source's own functions on CPU; **[measured]** = quoted from a
run report in the repository; **[estimate]** = derived here with stated assumptions.

---

## 1. Dense parameter counts and packed-Muon chunking [computed]

Functions that produced them: `build_config(depth, n_embd)` (7991-8012; asserts `n_embd % HEAD_DIM == 0`,
`n_head = n_embd // 128`), `GPT.__init__` (7598-7638: wte, `n_layer` blocks, lm_head, 3 value-embedding
tables, 2 n-gram tables, block scales, smear gate), `GPT.setup_optimizer` (7711-7776: one Muon spec per
block matrix, `c_qkv` with split 3, grouped by unit shape), `PackedAnvilAdamW.__init__` (8511-8528) ->
`_setup_muon` (8534-8619; the `packed muon:` line is 8618) and `_setup_tables` (8623-8656; the
`zero tables:` line is 8656). "Tables" are the seven `[32768, C]` AdamW tables (wte, lm_head, 3 VE,
2 n-gram); "scalars" are `block_scales` (2 per layer), 12 VE lambdas and the smear gate (C).

| backbone | heads | params total | block (Muon) matrices | tables | scalars |
|---|---|---|---|---|---|
| 19x1536 (run 75) | 12 | 800,589,362 | 448,266,240 | 352,321,536 | 1,586 |
| 20x1536 | 12 | 824,182,324 | 471,859,200 | 352,321,536 | 1,588 |
| 22x1536 | 12 | 871,368,248 | 519,045,120 | 352,321,536 | 1,592 |
| 24x1536 | 12 | 918,554,172 | 566,231,040 | 352,321,536 | 1,596 |
| 19x1792 | 14 | 1,021,183,794 | 610,140,160 | 411,041,792 | 1,842 |
| 20x1792 | 14 | 1,053,296,436 | 642,252,800 | 411,041,792 | 1,844 |
| 22x1792 | 14 | 1,117,521,720 | 706,478,080 | 411,041,792 | 1,848 |
| 19x2048 (extra, see 3.5) | 16 | 1,266,681,906 | 796,917,760 | 469,762,048 | 2,098 |

Cross-checks: the 19x1536 log line reproduced on CPU is byte-identical to the training log's
`packed muon: 76 matrices in 64 chunks of 7077888 elements over 64 ranks`; 24x1536 = 918,554,172
matches the prior note; the 1.812 -> 3.624 GB buffer step and the 47.92% padding at 20 layers match the
prior "packing cliff" note. Those three notes are therefore confirmed by the source.

Packing (world 64; `chunk = largest matrix x multiple`, the smallest multiple in 1..`MUON_CHUNK_MAX_MULTIPLE`=4
whose plan needs <= 64 chunks, 8550-8572; one unit shape per chunk; ranks beyond `count` own nothing but
still hold every buffer sized `world * chunk`):

| backbone | matrices | multiple | chunk elems | chunks | idle ranks | tail pad elems | `grads_buf` fp32 (64 x chunk) | `grads_buf` padding | `live` fp32 (count x chunk) | `live` padding | owner state |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 19x1536 | 76 | 1 | 7,077,888 | 64 | 0 | 4,718,592 | 1.812 GB | 1.04% | 1.812 GB | 1.04% | 0.127 GB |
| 20x1536 | 80 | 2 | 14,155,776 | 34 | 30 | 9,437,184 | 3.624 GB | 47.92% | 1.925 GB | 1.96% | 0.255 GB |
| 22x1536 | 88 | 2 | 14,155,776 | 37 | 27 | 4,718,592 | 3.624 GB | 42.71% | 2.095 GB | 0.90% | 0.255 GB |
| 24x1536 | 96 | 2 | 14,155,776 | 40 | 24 | 0 | 3.624 GB | 37.50% | 2.265 GB | 0.00% | 0.255 GB |
| 19x1792 | 76 | 1 | 9,633,792 | 64 | 0 | 6,422,528 | 2.466 GB | 1.04% | 2.466 GB | 1.04% | 0.173 GB |
| 20x1792 | 80 | 2 | 19,267,584 | 34 | 30 | 12,845,056 | 4.933 GB | 47.92% | 2.620 GB | 1.96% | 0.347 GB |
| 22x1792 | 88 | 2 | 19,267,584 | 37 | 27 | 6,422,528 | 4.933 GB | 42.71% | 2.852 GB | 0.90% | 0.347 GB |
| 19x2048 | 76 | 1 | 12,582,912 | 64 | 0 | 8,388,608 | 3.221 GB | 1.04% | 3.221 GB | 1.04% | 0.227 GB |

Unit plans (from the log lines in `run.log`): at 19x1536 each chunk holds one `c_fc` (4608x1536), one
MLP `c_proj` (1536x4608) or one `c_qkv` (3 units of 1536x1536), and the 19 attention `c_proj` pack three
per chunk (6 chunks) plus one chunk with one matrix and two pad units: 19+19+19+6+1 = 64. At 22x1536 the
multiple-2 chunks hold two of each large matrix (11+11+11 chunks) and six attention `c_proj` per chunk
(3 chunks of 6, one of 4 with 2 pad units): 37. The "packing cliff" is therefore structural: above 19
layers the one-matrix plan needs 20+20+20+7 = 67 > 64 chunks, so `chunk` doubles, and every rank's
`grads_buf` (allocated `world * chunk` at 8590) doubles regardless of how many chunks are real.

Per-rank buffers implied by the packing (all on device, allocated once in `_setup_muon`/`_setup_tables`):

- `live` fp32 `count * chunk` (8576): the block matrices themselves; every `param.data` is a view (8582).
- `grads_buf` fp32 `world * chunk` (8591): persistent reduce-scatter input holding every matrix `.grad`
  as a view (8591-8596, zeroed each `zero_grad` 8687). Its bf16 view hosts the weight all-gather
  output `gathered` (8603-8604) and, in its spare half, the ZeRO table all-gather buffer when it fits
  (8658-8666): it fits for every backbone above (`64 * chunk` bf16 slots >= 7 x 32768 x C), so no separate
  table gather buffer is allocated (checked by storage identity in the script).
- Owner state (8611-8616): `master` (chunk fp32), `velocity` (2 x chunk fp32), `second` (small), plus
  `grad` (chunk fp32, 8600) and `idle_out` (chunk bf16, 8604): 4.5 x chunk x 4 B.
- ZeRO tables (8641-8646): 7 tables x 512 rows x C fp32 for `master`, `m`, `v` and the fp32 grad shard:
  0.088 GB at C=1536, 0.103 GB at 1792; the full fp32 table replicas (7 x [32768, C] = 1.409 GB at 1536,
  1.644 GB at 1792) are re-materialised every step by `_unpack_tables` (8454-8457, called from `step` at 8796-8799).

---

## 2. HBM budget per logical core (LNC2 rank) [estimate, calibrated]

Capacity: the task states "23.4 GB of 24 GB" in use at 19x1536, batch 16. Run 41's smoke-02 log
reports the core as 25.8 GB (= 24 GiB) and run 35's report says "42 peaks at 23.7 of 24 GiB per core"
[measured], so the unit of the 23.4 figure is ambiguous (GB vs GiB). The tables below give both readings
(A: 23.4 is decimal GB, B: 23.4 is GiB = 25.13 GB) and a pessimistic variant C in which the calibrated
residual scales with the activation/head part instead of being constant.

### 2.1 Items and where they come from

N = device batch x 1024 tokens per rank, C = width, H = C/128 heads, V = 32768, L = layers. Bytes:

| item | formula | source lines |
|---|---|---|
| Muon `live` fp32 | count x chunk x 4 | 8576 |
| Muon `grads_buf` fp32 | 64 x chunk x 4 | 8590 |
| Muon owner state | 4.5 x chunk x 4 | 8600-8616 |
| table params fp32 replicas | 7 x V x C x 4 | 8454-8457, 8796-8799 |
| ZeRO table state + grad shard | 4 x 7 x (V/64) x C x 4 | 8641-8646 |
| weight-copy cache ("FP8 cached copies") | L x 20 C^2 (bf16 copies of qkv, fc, proj, attn-proj + scales) | 3788-3811; freed before sync and rebuilt by the next forward, 9478-9479 |
| hostmem gather leaves | 2 x N x 512 x 2 (+ one `.grad`) | 7327-7329 |
| per-layer saved activations | 12 x N x C x 2 + N x (2H+2) x 4 + N x H x 4 | r (`_MixNorm` 1287), h/q/k/rstd (`_Fp8QkvRopePM` 5946), v/o/qT/kT/vT/lse (`_FastAttentionPM` 6001), r2 (`_AddNorm` 1326), h2 (`_Fp8Mlp` 3823/3826), block output (next layer's `x`) |
| XSA layers (3) | + N x C x 2 + C^2 x 2 each | merged y and bf16 weight saved by the compiled proj, 541-545 |
| VE layers (first 3) | + N x C x 2 each | `ve + ng` sum saved, 7843 / 5946 |
| globals | 6 x N x C x 2 | x0, three raw VE rows, ng, padded mem, 7798-7832 |
| head logits bf16 `[N, V]` | N x V x 2 | saved at 2583 (the "1 GiB" at batch 16) |
| head dz bf16 `[N, V]` | N x V x 2 | `softcap_ce_bwd3` output at 2590, alive with logits |
| head backward temporaries | 3 x N x C x 4 + V x C x 6 | `_head_bwd` 2551-2572, `_head_prep` 2536-2539 |
| residual | calibrated | runtime/kernel scratch, allocator rounding, backward temporaries not listed |

Notes on the "FP8 cached copies": the kernels take bf16 weight copies plus per-tensor scales
(`_fp8_lin_prep` 4008-4011, `_fp8_mlp_prep` 3752-3756) and quantise to e4m3 on chip, so the cache is
bf16-sized (47.2 MB per layer at 1536; "~0.9 GB" at 19 layers, 9477). With `MLP_RECOMPUTE_HIDDEN` the
`[N, 3C]` hidden `r` is not kept (2.87 GB at batch 16, 19 layers, per 180-183 and 3203-3205).
`ATTN_BWD_PSUM` changes accumulator placement, not HBM. The peak is modelled at the start of the
backward (head backward), when every layer's saved set, the logits and dz coexist.

### 2.2 Reference breakdown, 19x1536 at device batch 16 (reading A, GB)

| GB | item |
|---|---|
| 11.523 | layer activations, 19 x 0.606 (12 x 50.3 MB `[16384, 1536]` bf16 + rstd/lse) |
| 2.304 | calibrated residual (A) |
| 1.812 | Muon `live` fp32 |
| 1.812 | Muon `grads_buf` fp32 |
| 1.409 | table params fp32 replicas |
| 1.074 | head logits bf16 |
| 1.074 | head dz bf16 |
| 0.897 | weight-copy cache |
| 0.604 | head backward temporaries |
| 0.302 | globals (x0, VE rows, ng, mem) |
| 0.165 | XSA layers extra |
| 0.151 | VE layers extra |
| 0.127 | Muon owner state |
| 0.088 | ZeRO table state |
| 0.050 | hostmem leaves |
| 0.008 | loader sets, EMA shards, cos/sin, control |
| **23.400** | total (calibrated to the measurement) |

So at batch 16 the saved activations are about half the core, the two Muon fp32 buffers 15%, the fp32
table replicas 6%, the head logits+dz 9%, the weight-copy cache 4%.

### 2.3 Totals (GiB, against 24 GiB per core)

A = constant residual 2.30 GB (23.4 read as GB); B = constant residual 4.03 GB (23.4 read as GiB);
C = reading B with the residual proportional to the transient part (factor 1.271 on activations + head).

| backbone | A @B16 | B @B16 | C @B16 | A @B8 | B @B8 | C @B8 |
|---|---|---|---|---|---|---|
| 19x1536 | 21.79 | **23.40** | **23.40** | 14.98 | 16.59 | 14.75 |
| 20x1536 | 24.31 | 25.92 | 26.07 | 17.22 | 18.83 | 17.07 |
| 22x1536 | 25.69 | 27.30 | 27.75 | 18.03 | 19.64 | 18.03 |
| 24x1536 | 27.06 | 28.67 | 29.44 | 18.84 | 20.45 | 18.99 |
| 19x1792 | 25.57 | 27.18 | 27.71 | 17.79 | 19.40 | 17.84 |
| 20x1792 | 28.89 | 30.50 | 31.21 | 20.79 | 22.39 | 20.92 |
| 22x1792 | 30.54 | 32.15 | 33.22 | 21.78 | 23.39 | 22.09 |
| 19x2048 | 29.59 | 31.20 | 32.27 | 20.85 | 22.45 | 21.17 |

Per-item breakdowns for 22x1536@B16, 22x1536@B8 and 24x1536@B8 are in `run.log`; the delta drivers are:
+1.81 GB `grads_buf` (cliff, any depth 20-24 at width 1536), +0.11/+0.28/+0.45 GB `live`, +0.13 GB owner
state, +0.05/+0.14/+0.24 GB weight-copy cache, and +0.61 GB of activations per extra layer at batch 16
(0.30 GB at batch 8). Device batch 8 halves the activation, head and global items (14.9 GB -> 7.5 GB at
19x1536) and leaves the persistent ~6.2-8.9 GB untouched.

### 2.4 Conclusions of the budget

- Device batch 16: only the reference fits. 20x1536 exceeds 24 GiB by 0.3-2.1 GiB and 22x1536 by
  1.7-3.8 GiB under every reading; the Muon cliff alone (+1.69 GiB) eats the 0.6 GiB headroom. This agrees
  with the measurements: 41 smoke-02 (20 blocks, batch 16) OOM'd at "24.3 of 25.8 GB" when the 1 GiB
  logits were requested, and 35 found 42 "peaks at 23.7 of 24 GiB" [measured].
- Device batch 8 x 2: 20x1536, 22x1536 and 24x1536 fit with 3.5-6.9 GiB of margin under all three
  readings (22x1536: 18.0-19.6 GiB). 41 smoke-03 (20 blocks, 8x2) failed to allocate the 3.62 GB pack
  [measured], but in that source the pack was a fresh per-step allocation; the run-75 source allocates it
  once in `_setup_muon` before any activation exists, precisely because "a fresh 1.81 GB pack failed with
  17.3 GB free" (8588-8590). Fragmentation of the remaining space is the residual risk a probe must show.
- Width 1792 would fit memory-wise only at batch 8 (17.8-19.4 GiB at 19 layers), and 20-22x1792 and
  19x2048 are marginal (20.8-23.4 GiB), but 1792 is unsupported by the kernels (section 3) and 2048
  needs the FP8 scale change (3.5), so none of them is a candidate for 84.
- Biggest items at batch 16, in order: saved activations (12 `[N, C]` bf16 tensors per layer, of which
  qT/kT/vT are three transposed copies kept for the attention backward), the two Muon fp32 buffers, head
  logits + dz (2.15 GB), fp32 table replicas, weight-copy cache.
- Levers not recommended here but sized: `MUON_GRAD_DTYPE = bfloat16` halves `grads_buf` (-1.81 GB at
  multiple 2) but 218-222 records an on-device divergence with bf16 at 16 blocks; a mixed-unit layout
  (second reduce-scatter family for the 1536x1536 units at chunk 2,359,296) gives 1.81 + 0.60 instead of
  3.62 GB, i.e. the 1.208 GB of the prior note, but touches `_setup_muon`, `sync_gradients`, `step` and
  `publish_masters`; dropping qT/kT/vT saves 3 x 50 MB per layer at batch 16 (3.3 GB at 22 layers) but
  the attention backward kernels take them as inputs (5243); a chunked head would save ~2 GB
  (`HEAD_BWD_ROW_BLOCK` 2548 only blocks the GEMMs, the logits are saved whole at 2583). Even all of
  these together are needed to get 22x1536 under 24 GiB at batch 16, so batch 8 x 2 is the realistic path.

---

## 3. Why width 1792 gives NaN in the first update [computed from code]

### 3.1 Root cause: the FP8/PM NKI kernels tile their free dimension in 512-column blocks with floor division

At C = 1792: C = 3 x 512 + 256, the MLP hidden H = 3C = 5376 = 10 x 512 + 256, the QKV width N3 = 5376. Every FP8 GEMM kernel computes its output in `range(width // 512)` blocks, so the last 256 columns are
never computed, while the SBUF tiles are declared at full width and stored at full width. Concrete sites:

- `mlp8_fwd_y` (the active MLP forward with `MLP_RECOMPUTE_HIDDEN`, 3038): `r = nl.ndarray((128, H))`
  at 3127, filled only by `for nb in range(H // 512)` at 3128 (10 blocks = 5120 of 5376 columns);
  `a = square(r)` at 3164 and the second GEMM contract over all `HB // 2 = 21` block pairs at 3181, so
  the 256 uninitialised hidden columns contaminate every output column; `ys` (3178) is filled by
  `for jb in range(C // 512)` at 3179 (3 blocks = 1536 of 1792 columns) and stored full-width to
  `y[m0:m0+128, 0:C]` at 3197. Same pattern in `mlp8_fwd` (2963, 3015), `mlp8_hidden` (3263; the
  recomputed `r` in the backward), `mlp8_fwd_lean` (3375, 3427), `mlp8_bwd` (3527, 3582) and the active
  `mlp8_bwd_lean` (3682, 3735).
- `lin8rope_fwd_pm` (the active QKV path: `QKV_FP8` + `QKV_ROPE_FUSED` + `ATTN_PM`, 530-532, 4813):
  `for nb in range(N3 // 512)` at 4892 writes columns 0-5119 of the `[N, 3C]` tile; columns 5120-5375
  are the value slices of heads 12 and 13, which the PM store at 4910 copies to `v_hbm` uninitialised. The non-PM `lin8rope_fwd` has a trace-time guard `_qkv4_kernel_assert(N3 % 512 == 0 and C % D == 0,
  "unsupported width")` at 4584; the PM kernel that actually runs has only the `T % 256` assert (4832),
  so the width error is silent.
- Linear FP8 helpers: `lin8_fwd` 3903 (`N // 512`), `lin8_bwd` 3991, `lin8_bwd_v` 4102 (`K // 512`),
  `lin8ve_*` 4216/4326/4477.
- Fused attention out-projection (`PROJ_FUSED`, 541-542): `proj_pm_fwd` 5820 (`C // 512`, 256 output
  columns unwritten, full-width store), `proj_pm_bwd` 5871 (dgrad) and 5888 (`dW` columns 1536-1791
  never written -> garbage weight gradient -> Muon update of `c_proj`).

Uninitialised SBUF/HBM reads produce arbitrary bit patterns (frequently NaN/Inf in bf16/fp32), so the
first forward's loss is NaN or Inf; `main` trips `bad loss` at 9540. This matches "returned a NaN
loss in the first update". Widths the kernels support are multiples of 512 (1024, 1536, 2048, 2560);
1792 is not, and there is no 512-aligned width between 1536 and 2048.

### 3.2 Latent second cause: the static x6 FP8 input scale

Comment 2862-2864: "the MLP input is RMS-normed, so |x| <= sqrt(C) and a static x6 scale bounds it by
6 * sqrt(1536) = 235 < 240 (e4m3 max)". Constants `_M8_X_SCALE = 6.0` (2870), `_L8_X_SCALE = 6.0`
(3848) and the literal `6.0` in the scale pairs returned by `_fp8_mlp_prep` (3756) and `_fp8_lin_prep`
(4011, 4122). At 1792: 6 x sqrt(1792) = 254.0 > 240; at 2048: 271.5 > 240. A normed row whose energy
concentrates (>= 89% in one channel at 1792) overflows e4m3 to Inf. Improbable at initialisation, not
bounded during training; any width above 1600 needs `5.0` (5 x sqrt(2048) = 226) in all five places.

### 3.3 Checked and not suspects

- Head count 14: `CausalSelfAttention.__init__` assert 488 holds; `C % D == 0` holds; the attention
  kernels run per head (`fa_attn_fwd_pm` 5024, `per = BH // npr` = 112 at batch 16, 56 at batch 8); no
  4-head grouping assumption survives in the PM path (`_QR_G = 2` at 4383/4534 groups tokens, not heads).
- Host-memory assertion `heads * dim <= n_embd` (7268 and 7624): 8 x 64 = 512 <= 1792.
- Learning-rate scalings `(n_embd / 768) ** -0.5` (7275 host tables, 7728 embeddings/head/VE): continuous,
  0.7071 at 1536 -> 0.6547 at 1792; a different recipe, not a NaN source.
- OrthoInit (7657-7665): `orthogonal_` on `[5376, 1792]` and the three `[1792, 1792]` slices is fine.
- Compact embedding backward `embedding_bwd8` (6202-6228): `n_dchunks = ceil(D / 512)` with
  `csz = min(512, D - c*512)` handles a 256-column tail correctly; EMB_COMPACT_VOCAB is width-independent.
- Head kernel `head_ce_fwd` (2453-2470): contraction blocks `KB = C // 128` = 14 exactly; V blocks of 2048.
- Residual-glue kernels (`mix_norm_*`, `add_norm_*`, `norm_smear_*`): only `N % 128` asserts (815, 899,
  973, 1025, 1119, 1214, 1263) and `T % 128`; width enters the SBUF footprint (609-616: "at 1536 they
  grow 1.5x"), so 1792 risks a compile/allocation failure, not NaN.
- `_FastAttentionPM` logit-bound assert `scale * d <= 60` (5997) is width-independent (17.0).

---

## 4. Gradient accumulation and activation checkpointing in the trainer [computed from code]

Gradient accumulation is implemented: `resolve_batch` (9329-9337) returns `grad_accum_steps =
global_tokens // (B x 1024 x 64)` (2 at device batch 8); the loop runs the micro-batches and divides the
loss (9465-9474); `GPT.fp8_stale` (7595-7597, 7784, 9479/9487) rebuilds the weight copies once per
update and reuses them across micro-steps; the loader's two device buffer sets plus `use_batch`
(9264-9272, 9322-9326) re-select each micro-batch's compact ids; `--compile-only` exercises it (9400-9412).

But host memory forbids it: `main` raises `ValueError("host memory needs one micro-batch per optimizer
update")` at 9424-9426. `HostMemory` identifies batch j with step j (docstring 7245-7248; push comment 7388): `gather` waits
on `_applied < j - lag` with j the published-batch index (7360-7365), `push(step)` reads one leaf
`mem[step % 2].grad` and requires exactly two pending key sets (7383-7395), and the shared-memory
layouts `grads.bf16 [S, W, B*T*K, d]` / `index.i64` are sized by `entries = B*T*K` per update (7274,
7288-7291, consumed by `_update` 7460-7535). Run 75's recipe therefore cannot run at device batch 8
without extending `HostMemory`; the non-hostmem model (`HOSTMEM_HEADS = ()`, "restores 42 exactly", 137)
can.

Per-update overhead of 8 x 2 [measured elsewhere, estimate for 84]: 27-depth24-fast (24x1024) measured
0.51 s at 8x2 against 0.44 s at batch 16 (+16%); 41 (19x1536 at 8x2) took 0.79 s where 42 (batch 16 plus
kernel work) took 0.71 s (+11%, an upper bound that includes 42's other speedups). Mechanism: twice the
device executions per update (42 report line 51: 468 device executions per update; ~95 us each per the comment at 512),
half-size token tiles per kernel program, two `mem` gathers per update; unchanged per update are the
weight-copy rebuild, the optimizer step and the collectives (which move 2x the bytes at chunk multiple 2:
3.62 GB fp32 reduce-scatter input and 1.81 GB bf16 all-gather per rank, unmeasured extra time of order
10-20 ms). The 8192-row weight-gradient GEMMs are not a penalty (3759-3762: two 8192-row calls beat one
16384-row call).

Activation checkpointing: none. No `torch.utils.checkpoint` anywhere; the only recomputation is the
kernel-level `MLP_RECOMPUTE_HIDDEN` (3833 recomputes `r` with `mlp8_hidden`, saving 2.87 GB at batch
16 / 19 layers / width 1536) and the attention backward's own recomputation of the softmax inside
`fa_attn_bwd_pm2` (standard flash). Run 60's "attention replay" (non-reentrant checkpoint of the attention
branch, which brought a synthetic 22-block peak to 16.1 GB) lives only in run 60's source, not in 75.

---

## 5. Recommendation for experiment 84

**Configuration: 22 blocks x 1536, device batch 8 with 2 micro-batches per update (1,048,576 tokens
per update unchanged), host memory kept, width/kernels unchanged.** Memory estimate 18.0-19.6 GiB of
24 GiB (section 2.3); packing `88 matrices in 37 chunks of 14155776 elements` (section 1). 24x1536 fits
the same change set (18.8-20.5 GiB) but costs another ~8% per update; 20x1536 pays the same packing cliff
for a smaller gain. Width 1792 is excluded (section 3); 2048 is marginal on memory at batch 8 (20.9-22.5
GiB) and needs the FP8 scale change, not a fewest-changes candidate.

Expected throughput [estimate]: 0.734 s x (1.12..1.16 depth factor, the head/embedding/optimizer parts
do not scale with depth) x (1.11..1.16 batch-8 penalty) = 0.91-0.99 s per update, i.e. about
14,500-15,700 updates and 15-16.5 B tokens in the charged 14,310 s (14,400 minus the 75 + 15 s reserves,
9432, 169 and 79), against ~19,500 updates / 20.4 B tokens for run 75. The experiment trades ~25% of the
tokens for +16% block parameters; the four-hour comparison, not the probe, decides that.

Exact source changes (fewest that make the configuration run):

1. `DEPTH = 19` -> `22` (line 65). `build_config` (7991) takes it as the default; U-skip pairs become
   `(22-1)//2 = 10` (7835), VE tables sit on layers 0-2 and 19-21 (490-497), XSA on 19-21 (489). No change
   to `load_for_eval` (9072-9098 rebuilds from the checkpoint's `model_config`).
2. `DEVICE_BATCH_SIZE = 16` -> `8` (line 69), or launch with `--device-batch-size 8` (9341);
   `TOTAL_BATCH_SIZE` stays 1,048,576 so `resolve_batch` yields `grad_accum_steps = 2`.
3. `HostMemory` multi-micro-batch support: delete the guard at 9424-9426; give `HostMemory.__init__`
   (7256) a `micro_batches` argument from `grad_accum_steps` (constructed at 9431); size `entries` and the
   `grads.bf16`/`index.i64` layouts per update (`micro x B x T x K`, 7274, 7288-7291); keep one device
   leaf per batch in flight (`_mems` 7327-7329, indexed by batch parity over `2 x micro`); in `gather`
   (7355-7381) derive the update index as `j // micro` for the staleness wait (7360-7365); in `push`
   (7383-7395) concatenate the micro leaves' `.grad` into the slot and the pending key sets into one
   update (the pending-length check becomes `2 x micro`). `_update` (7460-7535) and the aggregation are
   unchanged since they work on `entries`. The forward already receives `mem` per micro-batch (9472).
4. Nothing else: `MUON_CHUNK_MAX_MULTIPLE = 4` (199) already lets the packer pick multiple 2; every
   kernel shape assert holds at N = 8192 (`T % 256` 4832, `n_tiles % 4` 6213, head `n_sb = per // 2048` 2476,
   `BH // 2` 5039, `B // 2` 5802, `N % 128` everywhere, `WGRAD_ROW_BLOCK` 3762).

Minimal-change fallback if the HostMemory extension is not wanted for the first probe: items 1-2 plus
`HOSTMEM_HEADS = ()` (144). That measures fit and step time of the 22-block backbone with no new code
(the host leaves are 25 MB, so the memory conclusion transfers), but it is not run 75's recipe and must
not be scored as experiment 84's answer.

What the 600 s bring-up probe must verify (all 64 ranks, LNC2, seed 42, all 6,500 shards, real data):

1. Startup log lines: `num_params=871,368,248`, `micro_tokens=524,288 grad_accum_steps=2`,
   `packed muon: 88 matrices in 37 chunks of 14155776 elements over 64 ranks`, `zero tables: 7 x
   (32768, 1536) -> 512 rows per rank`, `hostmem: 8 heads x [67108864, 64]` with the micro-batch count.
2. Allocation: `_setup_muon` obtains the 3.62 GB `grads_buf` and 2.10 GB `live` before the first forward;
   the first update completes through the head backward (0.5 GiB logits + 0.5 GiB dz at batch 8), the
   first optimizer step and the weight-copy rebuild of update 2 with zero NRT/DEVICE allocation failures
   on any rank (41's smokes and 60's attempts failed on single ranks). Record the per-rank peak allocated
   bytes (the run-60 allocator instrumentation or `torch_neuronx` memory stats) and compare with the
   18.0-19.6 GiB estimate; a peak above ~21 GiB means the four-hour run has no margin for fragmentation.
3. Step time: median over charged updates 20-100 (the budget clock restarts at the fifth boundary,
   9500-9510) <= ~1.0 s, and the device-executions-per-update count against 42's 468 (two micro-steps
   should roughly double the kernel launches, not more).
4. Numerics: finite losses, no `bad loss` trip (9540), the `update 20` / `update 100` losses in the
   neighbourhood of run 75's at the same update counts (data order differs at batch 8, so not bitwise;
   warmup is 20 steps, 234), and `hostmem.report()` every 100 steps (9553-9554) showing rows/owner about
   twice run 75's, no "host-memory order broken" (7365) and the update thread keeping up (`wait` small).
5. Shutdown inside the clock: `hostmem.drain()` (9568), EMA finalize, `publish_masters`, checkpoint with
   the 68.7 GB host tables inside the 75 s reserve (169), then the checksum-verified handoff and both
   pinned scorers on the probe checkpoint per the repository rules (the loader rebuilds the 22-block
   model from `model_config`).
6. Negative checks: no change to `prepare.py`, data pipeline or scorers; width stays 1536 so no kernel
   recompiles beyond the new N = 8192 shapes (expect a full first-step compile, excluded by the 1800 s
   startup allowance cap).

What this analysis does not establish: actual device memory at the new shape (the residual is
calibrated, not measured), the real step time, allocator fragmentation over 14,400 s, and whether
+16% depth beats -25% tokens at four hours.
