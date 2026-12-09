# Backbone architecture levers for the last four-hour run (, CPU-only desk study)

Goal from the brief: about −0.01 four-hour val BPB (0.696 → ~0.686) from the backbone without losing CORE. Method: read run 153's `train.py`, the reports of runs 08-153, the memory notes and the two research-note sets, then
checked the web (the modded-nanogpt records and their source, PR #169, FoX, Gated Attention, p-RoPE, Canon layers). No device, training, scorer or torchrun process was used. `R` means `autoresearch/runs/`.

**Verdict up front.** No backbone lever with public evidence is worth −0.01 at our scale and horizon. The best three are
cheap and memory-neutral or close to it: a partial key offset, a backout with an initial value that can actually move,
and a head-wise output gate on a few layers. Together they are worth about **−0.002 to −0.003 central**, and at most
about −0.005. Only the first can be both built and confirmed before the final four-hour run. **Best single bet: L1,
the partial key offset, done inside the attention kernels so it needs no extra HBM.**

## 0. What the backbone already has (run 153 `train.py`, f2 / f6 configuration)

| Feature | State in run 153 | Where |
|---|---|---|
| QK-norm | yes: weightless RMSNorm after RoPE, fixed gain `QK_SOFTMAX_GAIN` 1.5 (scale 1.5/√128) | `train.py:217`, `:1012` |
| RoPE | full head dim (64 pairs), half-split, **base 100,000** | `:824`, `:21132` |
| Head dim / heads | 128 × 12, MHA (no GQA) | `:165`, `:962` |
| MLP | ReLU², 3× (4608), fp8, hidden recomputed in backward | `:900-946`, `:582` |
| Residual | x0 mix `s0·x + s1·x0` per block (raw, unnormalised), U-net skips with learned weights | `:16088`, `:279`, `:21346` |
| Embeddings | untied `wte` / `lm_head`; 3 value tables shared U-wise (layers 0-2 and 19-21); smear on the embedding | `:20978`, `:965-974`, `:836` |
| XSA | last 3 layers (bracketed: 3 is best) | `:216` |
| Logits | `10·tanh(z/10)` (bracketed; offset variant tested in 150) | `:191` |
| Attention mask | plain causal; DOC_MASK kernels exist but are off (`doc_mask: False`) | `:1121`, train.log:721 |
| Not present | key offset / KV shift, attention output gate, backout, forget gate, partial RoPE, GQA | grep of `train.py` |

Memory budget: f2 rank 0 peaks at **19.244 GiB allocated / 21.949 GiB reserved** of ~24 GiB, with retries 2 and OOMs 0
(train.log `hbm1 mem update 100`). One official run crashed from +1.03 GiB (MIX_KEEP), and run 123's all-layer gate
died at update 2 from about +1 GiB. One saved bf16 activation the size of the residual stream, [16, 1024, 1536], is
**50 MB per layer**, which is 1.1 GB over 22 layers. Any lever that saves one extra such tensor in every layer is
therefore out.

Conversions used below:
- ΔBPB ≈ 0.3 × Δnats/token. This assumes ~4.7 bytes per token, from final train loss ÷ val BPB.
- +1 % step time ≈ +0.0004 BPB (`bpb-gap-analysis.md` §2).
- Speedrun gains are at 124 M parameters and under 1 B tokens. They shrink at 0.87 B parameters and 18 B tokens: a 1 %
  wall-clock record is worth at most −0.0004 here.

## 1. Ranked levers

Ranked by expected gain per unit of (risk × effort) under our constraints: HBM, NKI and about 8 h of device time.

| # | Lever | Have it? | Expected 4 h ΔBPB (central, range) | HBM | Step time | Effort / risk (Neuron) | CORE | Test |
|---|---|---|---|---|---|---|---|---|
| **L1** | **Partial key offset**: keys shift one token forward on half the dims | no | **−0.0010** (−0.0003 to −0.0025) | **0** in-kernel; +50 MB per layer at torch level | ~+0.1-0.3 % | medium / low-medium: DMA offsets in the attention fwd and bwd kernels in use, plus an eager torch shift | likely + (copy and in-context tasks) | 600 s screen of losses at matched updates, then an 1800 s probe |
| **L2** | **Backout with a live init**: subtract λ·x(2/3 depth) before the final norm | no (run 100's λ never moved) | **−0.0007** (0 to −0.0015) | ~0-50 MB (one tensor) | ~+0.1 % | low / low: torch glue in front of the head, plus a config flag | ~0 | 600 s screen |
| **L3** | **Head-wise SDPA output gate** `2σ(W·h[:12])` on 2-4 layers only | no (run 123: all layers, OOM) | **−0.0006** (0 to −0.0015) | +50 MB per gated layer (torch); 0 if fused into the proj kernel | +0.3-0.8 % (eager ops) | low at 2-4 layers; high if fused / medium (HBM) | 0 to + | 1800 s probe |
| L4 | **Forget gate (FoX)**: data-dependent decay bias `c_i − c_j` on the scores | no | −0.0015 (−0.0005 to −0.003) | ~0 ([B,H,T] fp32) | +1-3 % | **high / high**: new fwd and bwd NKI attention math in 3 kernel variants | + (short-context downstream +0.5 avg in the paper) | 600 s screen, then an 1800 s probe; **not in time** |
| L5 | **Narrow QK 128 → 96** (speed lever) | no (run 13 was padded, with no speed-up) | ~0 (−0.002 to +0.002): −3 to −4 % step against a quality cost | **−1 GB** (helps) | −3 to −4 % | **very high / high**: fused QKV + rope/norm epilogue, attention contraction 96 | − to 0 | 1800 s probe; **not in time** |
| L6 | Partial RoPE (pairs 32-63 at zero frequency) | no | ~0 (±0.0005) | 0 | 0 | trivial: cos/sin tables only, plus a config flag | ~0 | only as L1's companion |
| L7 | Intra-document masking (kernels exist) | switch only (`R97`/96) | ≥0 net | **+3.3 GB** (the doc path keeps Q^T/K^T/V^T; no HBM_ATTN_T) | +3.6 % (3.91 → 5.25 ms per attention call) | rejected: HBM | ? | none |

Sum of L1 + L2 + L3: **−0.0023 central, −0.0055 upper**, if they add up, which is not tested. That is well short of −0.01.

### L1. Partial key offset (best single bet)

- **Mechanism.** For the "stationary" dims S of each head, use k′[t, S] = k[t−1, S]; the other dims keep k[t].
  - For head dim 128, the speedrun uses S = dims 32-63 and 96-127. Those are the upper halves of the two half-split
    RoPE blocks, so S = rotary pairs 32-63 in our layout.
  - With this, a query matching key t effectively matches the token **before** t. A single layer can then do induction
    (copy "what followed the previous occurrence") without a previous-token head.
- **Evidence.**
  - modded-nanogpt record 49, [PR #169](https://github.com/KellerJordan/modded-nanogpt/pull/169), date withheld: 131.2 s →
    128.8 s, bundled with four small changes. The key offset is credited with most of it: a cut of about 50 steps,
    or ~2.5-3 % of steps.
    - Ablations: all dims was worse than stationary dims only; a subset of heads was worse; every layer gave the
      lowest loss, but the record kept it on the long-window layers for speed.
    - It survives in the current record: record 90 fuses "QK norm/RoPE/KeyOffset" into one kernel
      ([source](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/model/attention.py)).
  - Independent support for a key/value shift: FoX "Pro" ablation, 360 M parameters, 7.5 B tokens. Removing the
    data-dependent KV-shift costs +0.18 ppl (6.62 → 6.80, +2.7 % ppl ≈ +0.027 nats), measured at 16 k context, so
    expect less at 1024 ([arXiv 2503.02130](https://arxiv.org/html/2503.02130v2), Table 3).
  - KV Shifting Attention reports gains up to >10 B parameters ([arXiv 2411.19574](https://arxiv.org/abs/2411.19574)).
- **What we already have.**
  - Smear blends the previous token into the embedding only, which gives layer 0 some previous-token access.
  - The hashed tables give n-gram identity, not in-context copying.
  - So L1 overlaps only partly. The speedrun gained from key offset on top of smear (records 34 and 49).
- **RoPE compatibility.**
  - Our base 100,000 puts pairs 32-63 at wavelengths of 2π·100000^(i/64) ≥ ~2 k tokens, so they are nearly stationary
    over 1024 tokens already.
  - Shifting a rotated key only offsets its relative position by one, so L1 works **without** changing the RoPE tables.
  - Keep L6 off so the test changes one thing.
- **Expected for us:** −0.001 central. The speedrun's ~2.5 % step equivalent maps to −0.0010 on our update slope. The
  FoX ablation suggests more is possible, but that was at long context.
- **HBM: 0 if done in the kernels.**
  - With `R119_HBM_ATTN_T=1` (f2 / f6), `_FastAttentionPM` saves q3/k3/v3, the same tensors the QKV kernel's backward
    keeps, and rebuilds the transposes in backward (`train.py:12957-12993`).
  - A torch-level `k′ = shift(k)` would save a second 50 MB tensor per layer: 1.1 GB on all 22 layers, which is the run 123
    failure mode. Torch level is acceptable only on ≤4 layers (+0.2 GB).
- **Neuron implementation** (k3 is natural row order in HBM, [BH, S, D]):
  1. Forward (`fa_attn_fwd_pm_not` / `fa_attn_fwd_k150`): load the S columns of K from row t−1, a DMA access pattern with
     a −1 row offset, and use zeros for row 0. The speedrun keeps k[0]; zero avoids an accumulate in backward.
  2. Backward (`fa_attn_bwd_k150` mode 3 / `fa_attn_bwd_pm2_t`):
     - rebuild K^T with the same shifted load;
     - store the S columns of dK′ at row t−1, and zero row T−1 of dK in S. The XSA merge and the QKV/ropenorm backward are unchanged, because they see unshifted k and the true dk.
  3. Eager / scoring path (`CausalSelfAttention.eager_forward`, sdpa): `k[..., 1:, S] = k[..., :-1, S]; k[..., 0, S] = 0`
     after QK-norm/RoPE.
     - Gate it on a saved `GPTConfig.key_offset` (layer set), so scoring never reads the environment.
     - Check bitwise identity when off.
  4. CPU validation: `nki.simulate` of both kernels against an fp64 reference, as run 96's `sim_attn96.py` did.
     - Use run 96's device guard (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`, block torch_neuronx). Native-venv checks opened
       /dev/neuron0 on date withheld; see the memory note.
- **Step time:** two DMA patterns per K load instead of one, about +1-3 % of the ~86 ms of attention kernels, so
  ≲ +0.3 % of the step.
- **CORE:** induction and copy help repeat_copy_logic, dyck, lambada, squad / coqa-style reading. Expect 0 to + (an
  inference, not measured).
- **Test.**
  - 600 s screen against the f6 control, comparing losses at matched updates. Induction forms early, and the speedrun
    saw the effect within 1,800 steps of 124 M.
  - Pass rule: ≤ −0.004 loss at updates 400-600, with step time within +0.5 %.
  - Then an 1800 s probe (BPB noise ±0.001-0.002).

### L2. Backout with an initial value that moves

- **Mechanism:** `x_final ← x_final − λ·x_mid`, with x_mid the residual after block ⌊2L/3⌋ (block 14 of 22), before the
  final norm and the LM head.
- **Evidence.**
  - modded-nanogpt record 40 (2.447 → 2.358 min, bundled with hyperparameter tuning); its track 2 record describes it as
    "skip from 2/3 point to pre-lm_head".
  - The current record folds a −0.5 backout coefficient into its MUDD output mix (`bs_init[1, 1] = -0.5 / scale`).
  - nanochat starts λ at 0.2.
- **Our history.**
  - Run 100 (`R100_BACKOUT`) used λ = 0.25 × raw, with raw starting at 0 at a slow rate.
  - Its health lines show backout −0.0008 at step 0 and −0.0005 at step 100 (`R100-nativelay-backout-99/out/short/prof100-0*/train.log`).
  - The 1800 s probes have no recorded BPB. **The mechanism was never really switched on.**
  - New angle: start λ at 0.2-0.5, trained in the AUX_SCALAR group. Run 124 showed that SCALAR_LR from zero moves too
    fast; here the start is nonzero and the rate is the slow aux rate.
- **HBM:** ~0, since x_mid is one tensor and is probably already alive as a saved block input. **Step:** one axpy, plus
  an extra gradient add into block 14.
- **Effort: low.** It is torch glue in front of `compiled_head` / `_SoftcapCE` and the eager head (`train.py:21430-21445`),
  plus a config flag. It needs no NKI work.
- **Expected:** −0.0007 (0 to −0.0015). **CORE:** ~0.
- **Test:** 600 s screen at matched updates. Because it is cheap, it is the natural second variant of the same screen
  window.

### L3. Head-wise output gate on a few layers

- **Mechanism:** y_h ← 2σ(W_h·h[:12])·y_h before the out-projection. W starts at zero, so the gate starts at 1.
- **Evidence.**
  - Qwen Gated Attention ([arXiv 2505.06708](https://arxiv.org/html/2505.06708)): head-wise G1 −0.234 ppl and MMLU
    +1.26 at 15 B MoE / 400 B tokens; element-wise at 1.7 B / 400 B: 7.499 → 7.404.
  - FoX Pro ablation: removing the output gate costs +0.24 ppl at 360 M (Table 3).
  - Speedrun record 28 (−0.2 %). The current record gates only 2 of 11 layers (`ATTN_GATE_LAYERS = (3, 10)`).
- **Ours.** Run 123 gated all 19 layers and OOMed at update 2: +50 MB saved per layer, and rank 49 could not get 1 GiB
  (`R123-attngate-103/report.md`).
- **New angle:** 2-4 layers only (+0.1-0.2 GB), or zero HBM by applying g inside `proj_pm_fwd` / `_ProjAddNormMlp` on
  load. The fused route needs dg = per-head row sums of y ⊙ (dout·W_h) in the proj backward, which is high effort.
- **Expected:** −0.0006. A gate on a few layers gets only part of the all-layer effect, and XSA plus QK-norm already
  remove most of the sink and outlier behaviour that the gate fixes. **Step:** +0.3-0.8 % for the eager ops on the
  gated layers.
- **HBM risk:** low at ≤ 4 layers. Check `hbm1 mem` against f2's 19.24 / 21.95 GiB.
- **Test:** an 1800 s probe. The effect is small, so a 600 s screen will not resolve it.

### L4. Forget gate (FoX), the best evidence but not in time

- **Mechanism:**
  - f_t = σ(w_h·x_t + b_h) per head;
  - scores get D_ij = c_i − c_j with c = cumsum log f;
  - softmax(QKᵀ + D)V.
- **Evidence** ([arXiv 2503.02130](https://arxiv.org/html/2503.02130v2)): 760 M / 48 B tokens / 16 k context:
  - Transformer Pro 24.12 → FoX Pro 23.04 Wikitext ppl;
  - short-context average 50.39 → 50.88;
  - at 360 M, removing the forget gate on top of RoPE costs +0.19 ppl.
  - Most of the gain is at long context.
- **Relevance at 1024:** it could act as a learned soft document boundary, since our rows pack several documents and
  doc masking is off.
- **On trn2:** the bias is a per-partition scalar plus a free-dim row add per score tile. The backward needs row and
  column sums of dS, plus a cumsum backward in torch.
- **Cost and verdict:** HBM negligible, about +1-3 % step. That is **two new NKI kernel bodies in three variants plus
  parity** work, which does not fit before time withheld. It is the candidate for after the reservation, if the work continues.

### L5. Narrow QK (96), a speed lever we cannot build in time

- **Speed estimate.** Q and K are 4.7 M of the 23.6 M matrix parameters per block. QK96 removes 25 % of them plus 25 %
  of the QKᵀ FLOPs, which is about −5 % of block FLOPs or **−3 to −4 % step** (−0.0013 to −0.0016 BPB). It also frees
  ~1 GB of HBM.
- **Quality cost.** Run 13 (QK96 / V128, padded to 128 so with no speed gain, 9 blocks) measured +0.0031 BPB at 1800 s
  (0.84428 vs 0.84121). The speedrun took QK 128 → 96 only together with fused kernels (record 90), and 64-dim QK came
  in under sampled softmax (record 92).
- **Net:** about zero, at very high kernel cost (lin8rope epilogue, ropenorm backward, attention kernels at contraction
  96). Not recommended now.

### L6 / L7. Partial RoPE and doc masking

- **Partial RoPE.** Barbero et al. ([arXiv 2410.06205](https://arxiv.org/html/2410.06205v1)), Gemma 2B at 8 k context:
  0.75-RoPE Wiki 4.4627 → 4.4414 (−0.5 % ppl). At base 100,000 and 1024 tokens our upper pairs are already nearly
  stationary, so expect ~0.
  - Zero cost: cos/sin tables only.
  - Pitfall: the tables are non-persistent buffers built at construction (`train.py:21132`), so the switch must be a
    saved config field.
- **Doc masking.**
  - Its kernels exist (96).
  - Run 96's four-hour (with output memory) scored 0.716845 vs run 92's 0.715222. That is confounded, but shows no gain.
  - The masked path is incompatible with HBM_ATTN_T: it saves Q^T/K^T/V^T, 3 × 50 MB per layer = **+3.3 GB**
    (`train.py:12965`).
  - Rejected.

### Considered and not recommended

| Lever | Reason |
|---|---|
| GQA / MLA (an HBM lever) | Frees K/V activations, but hostmem injects 16 heads × 64 into the v columns and value embeddings mix into full-width v (`train.py:226-235`, `:965`). It is invasive, carries a quality cost, and needs a kernel rewrite |
| Asymmetric logit rescale (record 54) | 23σ((z+5)/7.5) = 11.5·tanh((z+5)/15) + const, which is a softcap with an offset and a temperature. Offset tested neutral in 150; cap bracketed at 10 |
| SwiGLU instead of ReLU², MLP ratio | No fixed-FLOP evidence that SwiGLU beats ReLU² (the speedrun keeps ReLU²); run 60's bundle failed; 4× MLP costs ~+20 % step |
| Hyper-connections / MUDD / DCMHA | Speedrun records 73, 81 and 85 (−0.7 %, −3.1 %, −3.7 %), but activation memory goes up and run 08's MUDD port failed; high effort |
| Learnable XSA, VE gates, value residual | Runs 09, 10 and 124 failed (124 diverged at SCALAR_LR) |
| Untied value embeddings (record 63, −0.3 %) | 3 more 32768 × 1536 tables in HBM, for ≤ −0.0002 |
| Differential attention, nGPT | −6-12 % and +60-80 % throughput respectively (architecture.md (`../../../../../research_notes/SLM%20pretraining%20ideas%20for%20Trainium/architecture.md`; local artifact)) |
| Canon layers ([arXiv 2512.17351](https://arxiv.org/abs/2512.17351)) | Canon-AC costs +5.8 % fwd/bwd even in H100 kernels; smear and the hashed tables already cover local mixing; the 1.3 B real-data gains sit inside 2-4 % seed variance |
| Depth, width, MoE, MTP, z-loss, heads | Already measured (89, 90, 101, 149, 104-117, 150) or pending blind (133) |

## 2. Feasibility (honest)

**Clock.**
- Now about time withheld. The device is busy until ~time withheld, and the reservation ends date withheld.
- The final four-hour run needs 14,400 s plus ~25 min of start and finalisation, plus scoring. It must therefore start
  by about **time withheld Z**.
- That leaves **~9.5 h of device time**: one 600 s screen pair plus one 1800 s probe pair, with compile and scoring, and
  then the four-hour run.

**What −0.01 needs.** Ten times the central value of the best lever here. Public evidence at our scale does not support
it.
- The leaders' edge sits on the backbone and training side.
- Our MFU is already high: ~6.9 PFLOP/s of 6ND on 16 Trn2 chips, with 11.6 % idle.
- So the edge is unlikely to be a missing block trick worth 0.01. More likely it is data, recipe or optimizer, which
  `bpb-gap-analysis.md` §4 says the API does not expose.

**Recommended plan.**
1. **Today on the CPU** (no device):
   - implement L1 in the in-use attention kernels and the eager path, with a config flag;
   - check it with `nki.simulate` under run 96's guard;
   - implement L2 in torch;
   - write both checks: off = bitwise, on = an fp64 reference.
2. **~time withheld Z:** device parity fixture, then one 600 s screen pair, f6 + L1 and f6 + L2, against f6's control, comparing
   losses at matched updates.
3. **If L1 passes:** an 1800 s probe. Confirm BPB ≤ control − 0.001 and `hbm1 mem` ≤ 19.3 / 22.0 GiB.
4. **Final four-hour:** f6 + L1 (+ L2 only if L2 passed its own screen; no stacking of untested parts).
5. **If the kernel work is not ready by time withheld Z:** fall back to L2 alone, or L1 at torch level on 4 mid layers (+0.2 GB). Do not attempt L3-L5.

**Expected outcome:** −0.001 central (−0.0025 at best) from L1, and up to about −0.002 with L2. That is within official
offset noise (±0.0018) and does not reach 0.686.

**Best single change: L1 (partial key offset, in-kernel, memory-neutral). Best pair: L1 + L2 (backout started at λ = 0.2).**

## Sources

- modded-nanogpt records and source: [README](https://github.com/KellerJordan/modded-nanogpt), [gpt.py](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/model/gpt.py), [attention.py](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/model/attention.py), [PR #169 partial key offset](https://github.com/KellerJordan/modded-nanogpt/pull/169)
- Forgetting Transformer (FoX): [arXiv 2503.02130](https://arxiv.org/html/2503.02130v2)
- KV Shifting Attention: [arXiv 2411.19574](https://arxiv.org/abs/2411.19574)
- Gated Attention: [arXiv 2505.06708](https://arxiv.org/html/2505.06708)
- p-RoPE ("Round and Round We Go"): [arXiv 2410.06205](https://arxiv.org/html/2410.06205v1)
- Canon layers: [arXiv 2512.17351](https://arxiv.org/abs/2512.17351)
- Repo: `R153-qapack-152/train.py` (lines cited), `R123-attngate-103/report.md`, `R124-valres-103/report.md`, `R13-narrow-qk/report.md`, `R100-nativelay-backout-99/out/short/*/train.log`, `R96-outmem-93/out/full/full-14400-01/` and `artifacts/docmask-sim-20261024.json`, `R153-qapack-152/artifacts/helpers/bpb-gap-analysis.md`, `research_notes/*/architecture.md`, `research_notes/*/bpb_model_optimizer.md`
