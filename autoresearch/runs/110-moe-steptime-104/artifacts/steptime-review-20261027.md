# Run 104 step-time review: where the 0.86 s update goes and how to get it below 0.80 s

Date: date withheld. This was a read-only analysis: no device access, no source or evidence changes.

**What was analysed.** `train.py` sha256 `669ee78e…`. It is byte-identical to the probed source in `probe-1800-03/source-records/train.py`.

**Model.**
- Backbone: 15 blocks × 1536 width, 12 heads.
- MLP: 4 top-1 experts of 1536→2048→1536 per block, one expert per rank.
- Expert parallelism (EP4): the 4 LNC2 ranks of one Trainium2 chip. Expert data parallelism: 16 replica groups (DP16).
- Capacity: 18,432 received rows per expert, 4,608 per source rank. Dispatch mode `fused`.
- 8 host-memory heads. Device batch 16 × 1024 tokens.

**Path shorthand.**
- `R104` = `autoresearch/runs/104-moe-ep4-92`.
- `S104` = `/mnt/frontier-data/frontier-attempts/104-moe-ep4-92`. The `R104/out/probe/*` entries are symlinks into `S104/probe/`.
- The diagnostic files `S104/phasetime-*`, `S104/layertime-*` and `S104/phasemem-*` exist only on server storage, not under `R104`.
- Line numbers refer to `R104/train.py` unless another file is named.

**Caveat on the run report.** `R104/report.md` (timestamp withheld) predates the fused layer, the 15×2048 configuration and all probes. The coordination file says an updated report was merged to GitHub (PR #79), but this checkout cannot fetch, so that report was not read. The evidence used here is:
- the server outputs;
- `R104/artifacts/experiment-plan.json`;
- `$COORDINATION_FILE`, lines 573, 582, 584, 593 and 597.

**"Measured"** below means a number recorded in a file. **"Estimate"** means my arithmetic from those numbers.

---

## Summary

1. **Update time.**
   - The relayed 0.863 s equals the sum of the compile-26 diagnostic phases: 250.2 + 470.1 + 71.1 + 65.2 + 7.2 = 863.8 ms.
   - probe-1800-03 logged a median of 0.85 s and a mean of 0.856 s.
   - The dense 1536×19 run 101 probe logs 0.79 s (median), and its profiled update is 786 ms.

2. **The MoE layers cost about 20 ms each, so about 300 ms per update.** Source: an unfenced 6-layer chain on the device.
   - All-to-all: 60 per update at 1.42–1.64 ms each, about 85–98 ms.
   - Expert kernels: about 102–110 ms.
   - Routing/plan/gather/gate glue: about 90–120 ms. This glue is the largest MoE-specific cost.

3. **Against the dense model, the deficit is in the forward pass and the optimizer/sync phases.**
   - Forward: +61 ms.
   - Optimizer: +37–39 ms, fenced.
   - Gradient sync: +9 to +32 ms, fenced (+15–24 against the dense median).
   - Routing-bias update: +7 ms.
   - The backward is about equal. Having 4 fewer blocks than the dense model pays for the MoE backward.

4. **There is no device profile of run 104.** Per-op costs in context, idle gaps and rank skew at the 60 intra-update synchronizations are unmeasured.

5. **Concrete findings.**
   - The shared Muon optimizer runs 20 real owner chunks padded to 64. Its reduce-scatter (1.81 GB fp32) and all-gather (906 MB) are therefore 69% padding. The same 1.81 GB buffer is what failed to allocate 108 times during finalization of probe-1800-03.
   - The expert weight-gradient GEMM falls back to the slower single-GEMM path, because 18,432 rows is not a multiple of the 8,192-row block size.
   - The chunked head re-transposes the 32768×1536 head weight 8 times per update.
   - The expert kernels re-transpose and re-convert their weights to FP8 on every call. Run 35 identified this cost and it is still present.
   - The expert forward reads a 56.6 MB slab of zeros per layer as its "residual".
   - MoE blocks skip the existing, bitwise-equal fused proj+add-norm kernel.

6. **Projected outcome.**
   - The low-effort, mostly bitwise items (C1–C8) should save roughly 35–45 ms, to about 0.81–0.82 s.
   - Getting below 0.80 s most likely also needs one of: the HBM-gated memory-for-time trades (C11), pre-transposed FP8 weights (C9), or NKI kernels for the MoE glue (C12).
   - C12 is the largest single lever (−35 to −85 ms; alone ≈ 0.77–0.82 s) and the most effort. Combined with C1–C11 it gives ≈ 0.70–0.77 s.

---

## 1. Measured time budget of a run 104 update

### 1.1 Update time

| Measure | Value | Source |
|---|---|---|
| probe-1800-03 logged `dt` (every 10th update, updates ≥ 20) | n = 193; median 0.85 s, mean 0.856 s, p10 0.85, p90 0.87, min 0.84, max 0.91 | `S104/probe/probe-1800-03/train.log`. dt runs from t0 (12708) until after `synchronize`, `record_step_boundary` and `hostmem.push` (12739–12743); printed at 12824–12832 |
| Same probe | 1,946 updates, 2,040.5 M tokens; update 0 took 162.9 s (compile) | same log, line 726 and the final summary |
| compile-26 (same source): fenced phase sum of a warmed compile-only update | 863.8 ms (iter2), 894.1 ms (iter1) | `S104/phasetime-compile-26` |
| Step-time history, same model (15×1536, 2048 hidden, fused) | f9 `c0866d1c`: 964.1 ms<br>f10 `0705a7ac`: 905.8–907.3 ms (batched routing stats)<br>f14 `5e074115`: 1261.0 ms (router logits inside the plan/gather graph, ~30 ms per call)<br>f16 `cba684e5`: 0.86 s (probe-1800-02)<br>f18 `669ee78e`: 0.85 s (probe-1800-03) | 300 s screens: median rank-0 boundary interval in `S104/probe/screen-300-0{3..7}/screen/rank00.json`. Probes: logged dt. Hashes: `experiment-plan.json` `source_history` |

**Training is run-to-run deterministic.** probe-1800-02 and probe-1800-03 differ only in the drop-gate constant. Both log identical losses at updates 20, 100, 300, 500 and 700 (6.5722, 3.9632, 3.1794, 3.1205, 2.9907) and identical `moe_gate` statistics.

### 1.2 Phase split (measured, compile-only diagnostic)

How these numbers were produced (`RUN104_PHASE_TIME`; train.py 498–517; loop at 12620–12646):
- Rank 0 calls `torch.neuron.synchronize()` at every phase boundary, so each phase starts with an empty device queue.
- Inputs are synthetic all-zero tokens with a device-resident zero `mem`: no loader and no host-memory gather.
- The loader-built compact vocabularies `_EMB_COMPACT` and `_NGRAM_COMPACT` are unset (8890–8905, 12482–12514). The embedding and n-gram gradients therefore use the full 32,768-row one-hot kernels instead of the compact kernels used in training. **The compile-only backward overstates the training embedding backward.**
- iter3 is the per-layer-fenced iteration (forward 440.0, backward 737.9) and is excluded.

| Phase (code) | compile-26 iter1 | compile-26 iter2 | compile-24/25 (f15/f16) | compile-18..20 (f10–f12) |
|---|---|---|---|---|
| forward (model call incl. `refresh_fp8_preps` 9661–9663, loss) | 258.85 | **250.24** | 249.71–264.73 | 278.1–286.8 |
| backward (`loss.backward`) | 467.08 | **470.13** | 466.85–470.59 | 484.2–491.2 |
| gradient sync (`MoEPackedAnvilAdamW.sync_gradients` 10930–10933) | 61.54 | **71.09** | 51.36–74.63 | 52.6–67.7 |
| optimizer (`step` 10935–10937) | 63.70 | **65.18** | 62.0–63.5 | 63.4–65.3 |
| routing bias (`GPT.update_routing_bias` 9514–9552) | 42.88 (first use) | **7.17** | 6.99–7.57 | 6.2–9.4 |
| sum | 894.1 | **863.8** | | |

### 1.3 Per-layer split (measured, fenced at every MoE boundary; attribution only)

Source: `S104/layertime-compile-26`, produced by the `layer_time` function at 813–827, which is called inside `_MoeFused` (1068, 1088, 1098, 1108) and by hooks (12619, 12631). The segment sums equal the iter3 totals. Fencing inflates the forward from 250 to 430 ms and the backward from 470 to 740 ms, so use these only for proportions.

| Segment | Sum (ms) | Per layer (ms) |
|---|---|---|
| Backbone forward (MixNorm, Engram gate, FP8 QKV+RoPE, attention, out-projection, AddNorm), blocks 0–14 | 182.5 | 8.8–14.9 (block 0: 23.7, incl. embeddings and FP8 weight refresh) |
| MoE forward, 15 layers | 225.4 | 13.0–20.4 |
| Head forward + loss (4 chunks) | 22.6 | |
| Head backward (incl. recompute) | 78.1 | |
| MoE backward | 272.9 | 14.9–22.6 |
| Backbone backward (blocks 14..0) | 301.8 | 18.3–22.8 |
| Embedding backward (mem grad → wte grad; full-vocab kernels here) | 81.4 | |
| Tail | 6.1 | |

The MoE share is 52% of the fenced forward and 37% of the fenced backward.

### 1.4 MoE layer components (measured, isolated micro-benchmarks)

Harness: `R104/support/probe_layer_memory104.py`, run on 64 ranks at production shapes.
- Per-call timings use `timed()`: the median of 5 calls, each fenced with synchronize, after one warm call (lines 53–64).
- Chain timings run N stacked layers forward+backward with a single fence (645–654).
- Logs are in `S104/probe/<name>/probe.log`.

| Component (per layer, per call) | ms | Source | Notes |
|---|---|---|---|
| **Fused MoE layer, forward+backward, 6-layer chain (unfenced)** | **20.0–21.6** | chain-02 (time withheld) | fused-05/06: 21.2–21.4; layermem-fused-02/03: 20.2–20.5. The plan (`fused_moe_layer`) records: eager layer 95, `torch.utils.checkpoint` 122, fused with eager islands 38.6, fused with compiled islands 21.6 |
| Router logits island (3 fp32 matmuls on bf16-exact parts + softmax) | 0.55–0.61 | logits-01, prevar-03 | eager fp32 linear 0.958; one compiled matmul 0.533 (fp32) / 0.336 (bf16). A single compiled matmul rounds its inputs to bf16 (max abs error 0.0131, layermem-plan-01), which flips near-tie routes; hence the 3-part trick |
| Plan from logits (argmax, matmul scan, dest/slots) | 0.849 | prevar-03 | compiled matmul scan alone 0.674 (layermem-plan-01) |
| Dispatch gather 18432×1536 (clamp + mask) | 0.417–0.472 | gather-01 | cat + index_select 1.362; plain 16384-row copy 0.371 |
| Pre island (older source, eager router) | 2.501 | budget-02 | before the logits split |
| **All-to-all 18432×1536 bf16** (EP4, intra-chip; 4 per layer) | **1.42–1.64** | overlap-01, budget-02, layermem-parts-01..03 | |
| Expert FP8 forward (`mlp8_fwd_y`) | 2.13–2.60 | parts, budget-02, overlap-01 (2.331) | |
| Post island (gather + gate) | 1.797 | budget-02 | the current `post_res` also adds the residual |
| bwd_pre island (dgate, dlogits, dx_router, dw_router, gather of g·gate into slots) | 2.47 | budget-02 | |
| Expert backward (hidden recompute + FP8 dgrad + bf16 wgrad + 2 direct-grad copies) | 4.68 | budget-02 | FP8 MLP fwd+bwd: 6.81–7.07 (parts) |
| bwd_post island (gather back + dx_router) | 1.581 | budget-02 | |
| Async all-to-all overlapped with an expert kernel | 3.491 vs sequential 3.479 (a2a 1.424, kernel 2.331) | overlap-01 | **no overlap** |
| Old per-layer routing stats (15 layers) | record 11.26, boundary update 23.58 | stats-01 | replaced by batching in f10 (−58 ms on the screen) |

Sum check, using budget-02 values with today's logits island:
- forward ≈ 0.6 + ~1.4 + 1.46 + 2.6 + 1.46 + 1.8 ≈ 9.3 ms;
- backward ≈ 2.47 + 1.46 + 4.68 + 1.46 + 1.58 ≈ 11.65 ms;
- total ≈ 21 ms, against 20.0 ms in the chain.

### 1.5 Attribution of the update (estimate)

| Bucket | ms/update | Basis |
|---|---|---|
| MoE all-to-all, 60 per update | 85–98 | 60 × 1.42–1.64 |
| MoE expert kernels (forward, hidden recompute, FP8 dgrad, bf16 wgrad, grad copies) | 102–110 | 15 × (2.1–2.6 + 4.68) |
| MoE glue (router logits, plan, 4 gathers, gate, residual, router backward) | 90–120 | 15 × (chain 20.0 − a2a − expert), or 15 × the budget-02 island sum |
| **All 15 MoE layers** | **≈ 300 (290–330)** | chain-02 × 15 |
| Backbone forward + embeddings + FP8 weight refresh + head forward | ≈ 100–130 | 250 − 15 × (7.8–9.9) |
| Backbone backward + head backward (4-chunk recompute) + embeddings backward | ≈ 290 in compile-only; lower in training (compact embedding kernels) | 470 − 15 × 11.65 |
| Gradient sync | 52–71 (fenced) | §1.2 |
| Optimizer | 62–65 (fenced; likely 40–50 of device time, see §2) | §1.2 |
| Routing-bias update | ≈ 7 (fenced) | §1.2 |
| Training-only work (batch H2D copies, late EMA, boundary fsync, hostmem push) against compile-only extras (5 fences, full-vocab embedding backward) | net ≈ −9 | training dt 855 vs phase sum 863.8 |

**Host memory is off the critical path at 0.855 s** (probe-1800-03, train.log lines 727–974):
- The loader thread's gather takes about 30 ms per batch, and `wait` is 0.0 ms in all 20 reports.
- The update thread spends 113–133 ms aggregating and 510–525 ms applying per update. Its busy max is 695–778 ms (1006 once, at update 98).

**HBM is tight** (compile-26, rank 0, GiB; `S104/phasemem-compile-26.rank0`; rank 45 is similar):
- Forward: 15.90 allocated, 17.04 peak. Backward peak: 18.58. Reserved: 22.22 at gradient sync and optimizer.
- probe-1800-03 logged 108 failed device allocations of 1,811,939,328 bytes between time withheld and time withheld, during finalization.
- That size is exactly 64 × 7,077,888 × 4 B: the fp32 `full` buffer allocated by the shared optimizer's `publish_masters` (10866, called at 12860). The run still completed and scored.

---

## 2. Comparison with the dense 1536×19 reference (run 101)

**Dense sources.**
- `autoresearch/runs/101-speed-100/artifacts/speed-baseline-20261025.md`.
- `/mnt/frontier-data/frontier-attempts/101-speed-100/short/prof101-01/analysis/summary.json` and `update-times.txt`: a rank-0 runtime profile of updates 250–255, run 100 source at 1536×19.
- `/mnt/frontier-data/frontier-attempts/101-speed-100/probe/probe-1800-03/train.log`.

The dense column below is the wall span per phase from the profile segments. The MoE column is fenced and compile-only, so the MoE sync/optimizer/routing deltas are upper bounds.

| Phase | Run 104 (compile-26 iter2) | Dense run 101, prof101-01 (6 updates) | Δ (MoE − dense) |
|---|---|---|---|
| Forward | 250.2 | 183.8–193.4 (~189) | **+57 to +66** |
| Backward | 470.1 (compile-only, full-vocab embedding backward) | 464.2–481.6 (~477) | −12 to +6 (training backward likely lower) |
| Gradient sync | 61.5–71.1 | 38.8–52.7 (~47) | **+9 to +32** |
| Optimizer | 63.7–65.2 | 26.0–27.0 | **+37 to +39** (fenced) |
| Routing bias | 7.2 | 0 | +7 |
| Update | 855 (dt mean) / 863.8 (phase sum) | 786.2 (median of 351 unprofiled updates); probe dt median 0.79 s, mean 0.787 s | **+69 to +78** |

### Per-component comparison

All dense numbers are per update from the profile's `top` list, divided by the profile's 6 updates (estimates where marked).

**MLP side.**
- The dense MLP inside `_ProjAddNormMlp` costs per layer:
  - `mlp8_fwd_y` 2.93 ms (281.3/6/16);
  - compiled wgrad 3.74 ms;
  - `mlp8_bwd_lean` 3.23 ms;
  - `mlp8_hidden` 1.09 ms;
  - direct-grad copies 0.24 ms.
- So the dense MLP is ≈ 11.2 ms per layer at 16,384 rows × 4,608 hidden, about 210 ms per update over 19 layers.
- The MoE layer is ≈ 20 ms at 18,432 rows × 2,048 hidden. Its expert kernels alone (6.8–7.3 ms) do about 50% of the dense MLP's FLOPs in about 63% of its time.
- Net MLP side: ≈ +90 ms per update for the MoE (15 × 20 vs 19 × 11.2).

**Attention side.**
- Dense non-MLP block cost ≈ (148.5 + 386.5)/19 − 11.2 ≈ 17 ms per block (fwd ≈ 4.9, bwd ≈ 12.2).
- With 4 fewer blocks, the MoE saves ≈ 68 ms (estimate).

**Missing fusions.** The MoE blocks bypass the dense fused post block (comment at 9346–9347). They run `_ProjPM` then `_AddNorm`, while dense non-XSA blocks run one `proj_addnorm_pm_fwd` (0.73 ms/layer in the dense profile). They also lack run 93/101's fused Engram-gate QKV (C8).

**Head.**
- Dense: forward 16.2 ms + backward 41.9 ms (device busy).
- Run 104 (fenced): forward 22.6 ms + backward 78.1 ms. The chunked head (`HEAD_CHUNKS = 4`, line 94; 3966–4011) recomputes the logits GEMM and re-runs `_head_prep` 8 times.

**Embedding backward.**
- Dense, training with compact kernels: 30.3 ms.
- Run 104, compile-only full-vocab: 81.4 ms (fenced). Not comparable.

**Gradient sync.**
- Dense: 7 table reduce-scatters of 50,331,648 fp32 elements at 2.36 ms each, plus the Muon reduce-scatter of 452,984,832 fp32 elements, priced at 3 × 3.97 ms + one 2.36 ms remainder ≈ 14.3 ms.
- Run 104, shared optimizer: the same table and Muon sizes, but **only 20 of the 64 Muon chunks are real** (log: "30 matrices in 20 chunks of 7077888 elements over 64 ranks"). The dense model has 76 matrices in 64 real chunks.
- Run 104 adds the expert Muon reduce-scatter over DP16: 16 × 6,291,456 fp32 elements = 403 MB.

**Optimizer.**
- Dense: owner core 4.4 + all-gather 12.8–13.8 + small AdamW 0.8 + live copy and unpack 7.7 ms.
- Run 104 runs two packed optimizers in sequence (10935–10937). The expert child adds, on every rank:
  - a second owner core over 2 units of 1536×2048;
  - a guard snapshot and commit;
  - an all-gather of 201 MB over DP16;
  - a live copy of 94.4 M elements.
- Expected extra ≈ 10–13 ms of device work. The fenced extra is 37–39 ms, so roughly 20 ms of the fenced optimizer is probably host latency after the phase fence (unverified, §4).

**Step counts are not comparable.** probe-1800-03 ran 1,946 updates against 1,828 for run 101's probe-1800-03, but the startup estimates differ (274.8 s vs 360.4 s) and `training_seconds` includes finalization (12869). Use the per-update times instead.

---

## 3. Candidate optimizations

### 3.0 Already tried: do not repeat

| Idea | Recorded outcome | Evidence |
|---|---|---|
| Async all-to-all overlapped with expert kernels | No overlap: 3.491 ms vs 3.479 ms sequential | `S104/probe/overlap-01/probe.log` |
| Reducing launch count | "launch count is not the limiter" (colleague's statement; no artifact found locally) | coordination lines 582, 593 |
| index_add dispatch/combine | 11.2–11.6 ms per call → replaced by row gathers | layermem-parts-01..03 |
| argsort / cumsum plan | argsort 3.1–3.9 ms (×4); cumsum 7.0–7.2 ms eager, 16.0 ms compiled → matmul-scan plan, 0.674 ms compiled | parts, layermem-plan-01 |
| Eager MoE layer / `torch.utils.checkpoint` | 95 / 122 ms per layer forward+backward → fused custom Function at ~20 ms | experiment-plan `fused_moe_layer`, chain-02 |
| Router logits in the same graph as the plan/gather | ~30 ms per call (prevar-02, views-01); screen-300-07 ran at 1.26 s/step → separate logits island (0.6 ms) | prevar-02, views-01, screen-300-07 |
| Single compiled router matmul (inputs rounded to bf16) | Route flips (max abs error 0.0131) → fp32 three-part trick (`_router_parts`, 901–913) | layermem-plan-01, logits-01 |
| cat + index_select gather | 1.362 ms → clamp + mask, 0.417 ms (done, `_gather_rows` 916–924) | gather-01 |
| Per-layer routing statistics | 11.3 + 23.6 ms → batched (`_stack_moe_state` 986–1000); screen went 964 → 906 ms | stats-01, screen-300-03/04 |
| FP8 weight-gradient GEMMs (dense MLP, campaign 1) | Faster standalone, **no whole-step gain** | `git show 8c9d971f:autoresearch/FACTS.json`, key `fp8_wgrad_20260928` |
| Expert widths 4608 / 3072 (19 blocks); 2048 at 19 blocks | HBM allocation failures (compile-02/03/04) → 15 blocks | experiment-plan `hidden2048_selection`, `fused_moe_layer` |

**Already in place:** the FP8 expert forward and dgrad (double-row), the hidden-activation recompute (`MLP_RECOMPUTE_HIDDEN`, 328; 4 layers save it, 830), the compiled logits island, the clamp-mask gathers, and the batched routing statistics.

### 3.1 Ranked list (ordered by expected saving per unit of effort and risk)

Effort: XS < S < M < L < XL. "Bitwise" means the training trajectory should stay identical, checkable against probe-1800-03 up to the start of the wall-clock cooldown (train.py 384–401).

| # | Item | Expected saving (ms/update) | Effort | Numerics | HBM |
|---|---|---|---|---|---|
| C1 | Shared Muon owner chunks of one 1536×1536 unit | −12 to −18 | S–M | bitwise (per-unit math unchanged) | −0.5 GB; fixes the finalization allocations |
| C2 | Head: transposed bf16 weight prepared once per update | −6 to −11 | S | bitwise | +100 MB |
| C3 | Expert wgrad row blocks that divide 18,432 | 0 to −8 (measure first) | XS | fp32 partial sums (same scheme as the dense path) | 0 |
| C4 | `proj_addnorm_pm_fwd` for the 12 non-XSA MoE blocks | −2.5 to −4 | S | bitwise (kernel docstring, 7507) | −48 MB transient |
| C5 | Router backward without materialized dx_router | −4 to −6 | S | ≤ 1 bf16 ulp in dx | −48 MB transient |
| C6 | Routing-bias update as one graph; counts in the existing small all-reduce | −1 to −5 | S | bitwise | 0 |
| C7 | Expert forward without the zero residual slab | 0 to −2 | S | bitwise (except signed zeros) | −56.6 MB per call read |
| C8 | Fused Engram gate + FP8 QKV (port from 93/101) | ≈ −4 | M | v rel 1.8e-3 | 0 |
| C9 | FP8 weights pre-transposed once per update (experts, then QKV) | −3 to −10 | M | bitwise achievable | −95 MB if the bf16 copies are dropped |
| C10 | Feed the FP8 prep from the bf16 all-gather; skip the fp32 live copy | −4 to −7 | M | bitwise; medium risk | 0 |
| C11 | Memory-for-time: save more expert hidden activations; un-chunk the head | −3 to −4, and −15 to −18 | XS code, HBM-gated | bitwise / head bounds | +0.5 GB; +1–1.5 GiB |
| C12 | NKI kernels for the MoE glue (gathers, gate, residual, router) | −35 to −85 | L–XL | bitwise gathers; rounding in fused math | −0.1–0.3 GB transient |
| C13 | FP8 dispatch payload | −10 to −12 | L | changes dW1 (FP8 x in wgrad) | −405 MiB |
| C14 | Capacity 18,432 → 17,408 | ≈ −12 | XS | **model change** (more drops) | −5% of slabs |
| C15 | Interleaved MoE (~8 of 15 blocks) | −80 to −100 | M | **model change** | −0.6 GB |
| C16 | Replicated experts per rank, no all-to-all | −60 to −100 | XL | same model semantics | **+~2 GB** |

### 3.2 Details

**C1. Shared Muon owner chunks of one unit.**
- **Mechanism.** `_setup_muon` (10517–10601) sizes chunks by the largest whole parameter: QKV = 3 units = 7,077,888 elements (10527, 10534). It never splits a parameter across chunks (10542–10547). The shared group therefore has 20 real chunks, but all of these use 64 × 7,077,888 elements:
  - `grads_buf` (10571);
  - the reduce-scatter (10717);
  - the all-gather into a world × chunk view (10585, 10825);
  - `publish_masters` (10866).

  That is 69% zero padding. 20 ranks run a 3-unit owner core while 44 ranks own nothing.
- **Change.** Allow a parameter whose size is a multiple of the unit to span consecutive unit-sized chunks: chunk = 2,359,296 elements, giving 60 chunks on 64 ranks.
- **Saving.**
  - Reduce-scatter: 452,984,832 → 150,994,944 fp32 elements. The dense profile prices the same 452,984,832-element reduce-scatter at ≈ 14.3 ms, so ≈ −9 ms.
  - All-gather: 906 → 302 MB. At the dense rate of ≈ 8.2 ms/GB (13.2 ms for 1.61 GB), ≈ −5 ms.
  - Owner core: 3 units → 1 unit (dense owner core 4.4 ms), ≈ −3 ms.
  - Guard snapshot and commit, ≈ −0.5 to −1 ms.
  - Total −12 to −18 ms.
- **HBM.**
  - `grads_buf` shrinks by 1.21 GB.
  - The table all-gather no longer fits in the buffer's spare half (10640–10648) and needs its own 705 MB, so the net is ≈ −0.5 GB.
  - The finalization buffer falls from 1.81 GB to 0.60 GB, which addresses the 108 allocation failures at the end of probe-1800-03.
- **Risks.** The Anvil state is per unit (master/velocity/second, 10592–10598), so the math is unchanged. The packing, padding and direct-gradient invariants must be rechecked, and the owner-rank mapping changes (fresh runs only).
- **Validation.**
  - CPU: extend `support/check_optimizer104.py`.
  - Device: an identical loss trajectory, compile-only sync and optimizer phases, then a 300 s screen.

**C2. Head weight prepared once per update.**
- **Mechanism.** `_HeadCEChunked` calls `_head_prep` (3907–3910) 4 times in forward (3984) and 4 times in backward (4003). Each call re-casts and transposes the 32768×1536 fp32 head weight (`weight.to(x.dtype).t().contiguous()`), reading 201 MB and writing 100 MB. `_head_bwd` also casts the full weight per chunk (3936).
- **Change.** Compute `wT` once in forward and save it (100 MB bf16). Reuse it in the backward recompute and use `wT.t()` for the dgrad. Optionally accumulate dW inside the compiled backward instead of 3 fp32 adds of 201 MB (4010).
- **Saving.** The one compiled region inside the dense head forward ("Region 3/0 < _HeadCEOM", most likely the same prep) costs ≈ 1.65 ms per update, and the fenced 104 head forward is +6.4 ms over the dense one. Expected −6 to −11 ms (estimate; per-call cost unmeasured in 104).
- **Risks.** Bitwise; +100 MB held through the backward.
- **Validation.** CPU parity of loss/dx/dW, the native head-chunk bounds, and an identical trajectory.

**C3. Expert weight-gradient row blocks.**
- **Mechanism.** `_fp8_mlp_bwd` (5184–5196) contracts in 8,192-row blocks only when rows % 8192 == 0 (condition at 5187). The expert slab has 18,432 rows, so every expert wgrad runs as one 18,432-row GEMM pair.
- **Why it matters.** The 8,192 block size was chosen because, at 16,384 rows, the single pair measured 4.74 ms against 2 × 1.84 ms (comment at 5178–5181, "42 capture-07"), a 22% gain.
- **Change.** Use 9,216 or 6,144 for the expert path.
- **Saving.** If the gain transfers to the 18432 × (1536, 2048) shape, ≈ 0.4–0.5 ms per layer → up to −8 ms. Unmeasured at this shape.
- **Risks.** fp32 partial sums: not bitwise against today, but the same scheme the dense path uses.
- **Validation.** The probe `budget` variant (`bwd_expert_fp8`) with both block sizes; the same-kernel bounds in `support/check_native104.py`.

**C4. Fused proj + add-norm for MoE blocks.**
- **Mechanism.** Non-XSA MoE blocks run `_ProjPM` (1443–1444) and then `_AddNorm` (9354; 2691–2704). `proj_addnorm_pm_fwd` (7505–7516) produces the same r2, h2 and rstd in one kernel, documented as bitwise equal (7507). Its backward is the same `add_norm_bwd3` + `proj_pm_bwd` pair the MoE blocks already run.
- **Change.** Add a `_ProjAddNorm` autograd function: `_ProjAddNormMlp` (7586–7614) without the MLP.
- **Saving.** One launch and one 48 MB write+read of `a` per block: ≈ 0.2–0.3 ms × 12 ≈ −2.5 to −4 ms.
- **Validation.** Bitwise CPU/native parity and an identical trajectory.

**C5. Cheaper router backward.**
- **Mechanism.** `bwd_pre` (967–978) writes `dx_router` [16384×1536] bf16, and `bwd_post` (981–983) reads it back.
- **Change.** Return `dlogits` [16384×4] fp32 from `bwd_pre` and form `dlogits @ W` inside `bwd_post`.
- **Saving.** 96 MB of traffic and one graph output per layer: ≈ 0.3–0.4 ms × 15 ≈ −4 to −6 ms.
- **Risks.** Rounding of dx changes by up to about one bf16 ulp; the in-graph cast may fold, as noted at 946–947.
- **Validation.** The CPU gradient reference in `support/check_moe104.py`, the native bounds, and a screen.

**C6. Routing-bias update.**
- **Mechanism.** Each update, `GPT.update_routing_bias` (9514–9552) runs about 20 eager ops, one 64-rank all-reduce of a [15,2,4] tensor, and an eager `_router_parts` over the stacked router weights. Fenced cost: 7.0–7.6 ms.
- **Change.** Compile the arithmetic into one graph. Append the 120 counts to the shared optimizer's small-gradient all-reduce (10718–10727); the counts are final once the forward ends.
- **Saving.** −1 to −5 ms. The device-side work is small kernels; the host latency is only partly hidden.
- **Risks.** The counts are integers held in fp32 (< 2^24), so the sums are exact: bitwise.

**C7. Residual-free expert forward.**
- **Mechanism.** `_moe_expert_forward` passes `_moe_zeros(received)` (1028, 1030). `mlp8_fwd_y` and `mlp8_fwd` load it per 128-row tile and add it (4528–4531, 4608–4615): 56.6 MB of zeros read per layer forward.
- **Change.** A kernel variant without the residual input.
- **Saving.** 0 to −2 ms; the DMA may already overlap with TensorE.

**C8. Fused Engram gate + FP8 QKV.**
- **Mechanism.** Run 104 runs `_EngramGate` and then `_Fp8QkvRopePM` (9741–9747). Run 93 fused the gate into `lin8rope_gate_fwd_pm` and `memgate_bwd_g3`; run 101 carries the result (`101-speed-100/train.py` class at 2348, call at 975–990).
- **Scope.** Only gated blocks with a constant value-mix lambda: blocks 3–11 here. Blocks 12–14 have learnable value-embedding lambdas and keep the separate gate, as in 101.
- **Saving.** Run 93's device check measured forward 2.489 → 2.303 ms and backward 1.601 → 1.363 ms per block (`/mnt/frontier-data/frontier-attempts/93-rowopt-fused-92/checks/fused93-01.json`): −0.42 × 9 ≈ −4 ms.
- **Risks.** v differs (rel 1.8e-3); dmem and the gate partials are bitwise. Porting the kernels is medium effort.

**C9. Pre-transposed FP8 weights.**
- **Mechanism.** Every `mlp8` call DMA-loads the bf16 weights and transposes and converts them to FP8 on TensorE/ScalarE, in both LNC programs: `mlp8_fwd_y` 4474–4522, `mlp8_hidden`, and `mlp8_bwd_lean`. `_FP8_PREP_CACHE` (5199–5230) caches only the bf16 casts and the scales. Run 35 measured a 0.945 ms fixed cost per expert forward+backward at hidden 4,608 and named this fix as its next step (`35-moe4/report.md`, lines 36 and 75).
- **Change.** Produce the FP8 transposed layouts once per update and add kernel variants that load them. Then do the same for the `lin8` QKV kernels.
- **Saving.** ≈ 0.2–0.4 ms per MoE layer → −3 to −6 ms; the QKV kernels add a similar amount. Total −3 to −10 ms.
- **Risks.** Bitwise is achievable with the same scale and rounding. The FP8 copies (94 MB for the experts) can replace the bf16 copies (189 MB).

**C10. Avoid bf16 → fp32 → bf16 per update.**
- **Mechanism.** The weights are fp32 masters (`Linear` casts an f32 weight to the input dtype). `live` is fp32 holding bf16-rounded values (10557). Each update copies the bf16 all-gather into fp32 `live` (10849): 141.6 M shared + 94.4 M expert elements. The next forward's `refresh_fp8_preps` (5214–5230) then reads them back to make bf16 copies.
- **Change.** Feed the FP8 prep from the bf16 all-gather buffer, and keep the fp32 copy only where a parameter is read directly.
- **Saving.** ≈ 1.4 GB of copies plus half the prep reads: −4 to −7 ms.
- **Risks.** Medium:
  - parameters are read directly in places, e.g. the XSA blocks' `compiled_proj(y, self.c_proj.weight)` (1446–1447), and in the EMA and checkpoint paths;
  - the all-gather output aliases `grads_buf` and is overwritten by the next backward.

**C11. Memory-for-time trades, funded by C1, C9 and C13.**
- **Save more hidden activations.** Raise `MOE_SAVE_HIDDEN_LAYERS` (830) from 4 to about 11. Each layer skips `mlp8_hidden` (≈ 0.5–0.6 ms; 116 GFLOP FP8) for +72 MiB: −3 to −4 ms for +0.5 GB.
- **Un-chunk the head.** `HEAD_CHUNKS` (94) 4 → 1 removes the logits recompute (the dense `head_ce_fwd` costs 14.4 ms per update) and the dW adds: −15 to −18 ms beyond C2. It retains 1 GiB of bf16 logits (logits are bf16, per `head_ce_fwd`'s docstring) plus ≈ 0.5 GiB more at the head backward. Only viable with ≥ 1.5 GiB of measured headroom.

**C12. NKI kernels for the MoE glue.**
- **Mechanism.** Replace the compiled islands (927–983) with NKI kernels that use indirect-DMA row gathers (the embedding kernels already gather rows):
  - (a) `post_res`: gather by dest, gate and residual in one pass;
  - (b) `bwd_pre`: dgate, dlogits, dw_router and the slot gather of g·gate in one pass;
  - (c) `bwd_post`: gather plus `dlogits @ W`;
  - (d) `pre`: plan plus dispatch gather;
  - (e) router logits in the (proj-)add-norm epilogue, in fp32 via the three-part trick.
- **Saving.**
  - The glue costs ≈ 6.5–8 ms per layer against an HBM-traffic floor of ≈ 1.5–2.5 ms. Traffic per call: ≈ 190 MB `post_res`, ≈ 300 MB `bwd_pre`, ≈ 145 MB `bwd_post`, ≈ 105 MB `pre`.
  - Compiled graphs here move about 260 GB/s: copy_16384 takes 0.371 ms for 96 MB.
  - Expected −35 to −85 ms.
- **Risks.** High effort and compile time. Gathers are bitwise; fused arithmetic changes rounding. All kernels must pass the same-kernel bounds (rel-L2 0.01, scaled-max 0.05).

**C13. FP8 dispatch payload.**
- **Mechanism.** The expert kernels quantize their input with a static ×6 scale (4543–4544), valid because the input is RMS-normed.
- **Change.** Quantize `sent` at the source and send FP8 (or a 1-byte view). This halves the dispatch bytes and the saved `received` (54 → 27 MiB per layer). It needs FP8-input kernel variants.
- **Numerics.** The bf16 wgrad dW1 = dhᵀx would then read dequantized FP8 x.
- **Saving.** If all-to-all time scales with bytes, −0.7 ms × 15 ≈ −10 to −12 ms, plus −405 MiB of HBM.
- **Risks.**
  - dW1 numerics: needs the FP8-vs-unquantized bounds (0.10/0.15) plus a learning screen.
  - Backend support for an FP8 or uint8 all-to-all is unverified.
  - The other three all-to-alls (y, dy, dx) need bf16 for the residual and the bf16 wgrad.

**C14. Lower capacity.**
- **Change.** 18,432 → 17,408 rows per expert (4,352 per source).
- **Saving.** About 1/18 of the all-to-all, expert and slab glue cost: ≈ −12 ms.
- **Cost.** Drops currently run at 1.0% mean and 2.6% for the worst layer at update 1800 (probe-1800-03, line 962), and would rise. This is a model change; the drop gate is now at 5%.

**C15. Interleaved MoE.**
- **Change.** Keep MoE in about 8 of the 15 blocks and give the others a dense 2048-hidden MLP on the fused `_ProjAddNormMlp` path.
- **Effect.** Active compute is unchanged. It removes about 7 × (5.8 ms all-to-all + 7 ms glue) and swaps 18,432-row slabs for 16,384-row fused MLPs: −80 to −100 ms.
- **Cost.** Fewer conditional parameters. This is a new experiment that needs its own probe.

**C16. Replicated experts.**
- **Mechanism.** Every rank holds all 4 experts. The per-source cap of 4,608 is already today's admission rule, so the model semantics are unchanged. All 60 all-to-alls disappear, and dispatch and combine can fuse into a grouped expert kernel.
- **Costs.**
  - HBM: about +2 GB for the bf16 weights, the prep copies and a 4× expert fp32 gradient buffer.
  - Sync: expert reduce-scatter and all-gather over 64 ranks with 4× the data, +10 to +14 ms.
  - Compute: four 4,608-row GEMMs or one grouped kernel; run 35's fixed-cost lesson applies.
- **Saving.** −60 to −100 ms, if the memory can be found.

**Two ideas from the request that the evidence does not support.**
- *Overlapping the shared-gradient sync with the expert backward* is unlikely to help on this runtime. Async collectives did not overlap with kernels (overlap-01). Reduce-scatter and all-gather overlap is untested (§4).
- *"FP8 expert GEMMs"*: the forward and dgrad are already FP8, and FP8 wgrad showed no whole-step gain in campaign 1.

### 3.3 Projected path to below 0.80 s (estimate)

1. **C1–C8** (about 1–2 days, mostly bitwise): −35 to −45 ms most likely (range −25 to −55) → **≈ 0.81–0.82 s**.
2. **Plus C9–C11**: −50 to −75 ms → **≈ 0.78–0.80 s**. The head part of C11 depends on headroom freed by C1, C9 or C13.
3. **Plus C12**: ≈ 0.70–0.77 s. C5 is part of the glue, so C12's increment after C5 is a little smaller.
4. **Constraint at those speeds: the host-memory update thread.** It has to apply each update within about one step (2-step staleness, line 290). It averages 520 ms of apply time, with a busy max of up to 778 ms. Watch the `wait` field in the hostmem report.
5. C14–C16 change the model or need memory that is not available today.

---

## 4. Open questions that need a device measurement

1. **A real profile of run 104.** Use run 101's `support/profile_wrapper.py` + `analyze_profile.py` with PROFILE=1, PROFILE_FIRST=250, PROFILE_ACTIVE=6 and BOUNDARY_ALL=1. It would give device busy/idle per phase, per-op device times in context (islands, all-to-alls, expert kernels, both optimizer children), host-blocking points and rank skew. Every per-op attribution in §1.5 is an estimate until this exists.
2. **All-to-all cost model.** Time against rows per rank (4,608 / 9,216 / 18,432), against dtype (bf16 vs a 1-byte view), and with uneven splits using a zero self-split, if the backend allows it. Is the cost fixed or proportional to bandwidth? This decides C13, C14 and a skip-the-self-slice variant.
3. **Expert wgrad blocking.** Single 18,432-row pair against 2 × 9,216 or 3 × 6,144 blocks (C3).
4. **True optimizer and sync device time.** The unfenced device time of each child (shared and expert), and whether `Work.wait()` blocks the host on this backend. The fenced 62–71 ms may be partly host latency (affects C1, C6, C10).
5. **Reduce-scatter/all-gather overlap.** Only the all-to-all with an FP8 kernel was tested.
6. **HBM headroom after C1/C2.** Peak allocated and reserved, including finalization, to see which C11 trades fit.
7. **Host-memory margin at shorter steps.** Below about 0.78 s, `wait` must stay 0.
8. **Real training backward against compile-only.** The compact embedding kernels make the training backward lower; the profile in (1) answers this.
9. **Fixed cost of the `mlp8` kernels at hidden 2,048.** The share spent on weight prep versus GEMM decides the value of C9.
10. **Rank skew at the 60 intra-update all-to-all synchronizations.** The dense profile showed 8.6 ms of skew at its first collective.
11. **FP8 dispatch accuracy (C13).** Accuracy against the FP8-vs-unquantized bounds, and a learning screen.

**Validation tools for every item.**
- CPU: `R104/support/check_moe104.py`, `check_optimizer104.py`, `check_router_memory104.py`.
- Device numerics: `check_native104.py` (unchanged bounds).
- Device speed: `probe_layer_memory104.py` (budget/parts/chain variants); compile-only RUN104_PHASE_TIME / RUN104_PHASE_REPEAT; `screen300104.py` for the real dt.
- Bitwise items: an identical loss and `moe_gate` trajectory against probe-1800-03 until the wall-clock cooldown starts.
