# Run 41: Wider and deeper model: 19 blocks at width 1536

## Idea

Spend the four-hour budget on a larger model. [33-bigram-ve](../33-bigram-ve/report.md) has about 168M non-table parameters and trains on 43.7B tokens in four hours, about 260 tokens per parameter. Every leaderboard entry above us has 0.71–0.78B parameters ([standing](../../AGENTS.md#public-leaderboard)). Earlier size decisions were made at 1800 s, which favours small models. [27-depth24-fast](../27-depth24-fast/report.md) tied on BPB at 1800 s while learning 0.027–0.034 nats more per token. This run grows width as well as depth, so the extra capacity comes mostly from larger GEMMs rather than more sequential blocks. It is idea 1 of the user's four-idea plan of date withheld, tested as a 1800 s probe against 33 by his decision.

## Hypothesis

At 19 blocks × 1536 (12 heads of 128, MLP hidden 4608), the model has 448M non-table and 801M total parameters. Its per-token gain outweighs a step time of roughly 2.2–2.5× at 1800 s. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 33 `probe-1800-01`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058;
- CORE at least 0.200378 (33 minus 0.005).

The falsifiers are a device OOM or compile failure, a logged loss above 7.5 at update 20, or a miss on either bound. The 1800 s budget is biased against capacity, so a failure here does not settle the four-hour question.

## Changes

- `DEPTH = 19` and `N_EMBD = 1536`; every table becomes [32768, 1536]. The plan proposed 20 blocks, but the 64-rank compile smokes ran out of device memory twice (see Results). 19 is the deepest width-1536 model whose 114 orthogonalized matrices fit one Muon chunk per rank. AdamW table and head learning rates follow the existing `(n_embd / 768) ** -0.5` rule (×0.816 against 33). The matrix LR, schedule, batch and everything else are 33's.
- 27-depth24-fast's Muon chunk-multiple search (`MUON_CHUNK_MAX_MULTIPLE = 4`). At 19 blocks it selects one 7,077,888-element matrix per chunk, 64 chunks in all.
- Device batch 8 with 2 accumulation steps. The optimizer batch stays at 1,048,576 tokens, and autograd sums the two micro-step gradients of loss / 2.
- NKI kernel changes that width 1536 requires. A static audit of every kernel found them before any device run:
  - **Transpose groups.** TensorE transposes now go in groups of at most 8 blocks with a tail group. The 8-block loops in `mlp8_fwd`, `mlp8_bwd`, `lin8_bwd` and `lin8ve_bwd` silently dropped 4 of 36 blocks at MLP/QKV width 4608.
  - **PSUM tiles.** Every [128, KB, 128] PSUM transpose tile is split into tiles of at most 2 KiB (one bank). At KB = 12 they were 3 KiB.
  - **`proj_pm_bwd`.** Its weight gradient now accumulates one 512-column block per pass. That needs 6 PSUM banks instead of 18 of the 8 available, and every element keeps the same accumulation order.
  - **FP8 input scale.** The static scale goes from ×7 to ×6, with its coupled descales, because 7·√1536 = 274 exceeds the e4m3 maximum of 240.
- At width 1024 the first three kernel changes reproduce 33's arithmetic; only the FP8 scale changes numerics. [check_candidate.py](support/check_candidate.py) regenerates `train.py` from 33's source and its CHANGES list and verifies the result on CPU. [device_check_width.py](support/device_check_width.py) compares the full training forward and backward on one device core with a CPU fp32 reference, at both 33's shape (calibration) and 41's.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`probe-1800-01` was launched on timestamp withheld by the user session, on the user's order, after devcheck-05 and smoke-04. It completed training and both trusted scorers. Against 33 `probe-1800-01`:

**1800 s:**

- **Updates** — 41 (19 × 1536): 2,237; 33 (control): 5,163
- **Step time (median)** — 41 (19 × 1536): 0.79 s; 33 (control): 0.34 s
- **BPB** — 41 (19 × 1536): 0.821572; 33 (control): 0.821058
- **CORE** — 41 (19 × 1536): 0.192636; 33 (control): 0.205378

The BPB bound fails by 0.0005 and the CORE bound by 0.0077. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [transfer](artifacts/probe-1800-01-transfer.json) (50 files verified over SSM tunnels). Single seed 42.

![Training loss and sampled step time](artifacts/probe-1800-01-training.png)

The single-core [device checks](artifacts/device-checks.json) compare the full training forward and backward with CPU fp32, at 33's shape (calibration) and 41's:

- **Loss.** Agrees to 3e-5.
- **Dense families.** Every matrix, table, embedding and head gradient family stays within 1.0–1.2× of 33's device error.
- **Depth-dependent compiled graphs.** Both pass; `_pack_chunks` is bitwise equal.
- **Scalar family.** This family misses its predeclared bound: `ve_lambdas` on layers 0 and 1 reach 0.33 relative L2, against 0.02–0.10 for 33.

That bound is kept, not loosened. Each lambda gradient is an inner product over 2.4M terms whose cosine is 1e-4 to 5e-4 ([cancellation script](support/lambda_cancellation.py)). The observed error relative to the operands' norms matches the 0.12/√n expected from ordinary FP8/bf16 rounding, at both widths. The interpretation is a measurement artifact, not a kernel defect; this is a judgement recorded with the failed check.

The 64-rank `--compile-only` [smokes](support/smoke.sh) read no data and write no checkpoint:

- **smoke-01** died in its own preflight: `neuron-ls | head` under `pipefail`. No device work ran.
- **smoke-02** was 20 blocks at device batch 16. It ran out of device memory with about 24.3 of 25.8 GB allocated, when the 1 GiB [16,384 × 32,768] fused-head logits were requested.
- **smoke-03** was 20 blocks at device batch 8 × 2. It failed to allocate the 3.62 GB fp32 packed-Muon reduce-scatter input, which is world × 14,155,776 elements and 47% zero padding with two-matrix chunks.

Hence 19 blocks with one-matrix chunks; smoke-04 passed.

## Analysis

Per update, the larger model learns clearly more. On identical batches the logged training loss is 0.05–0.13 nats below 33 from update 150 to 1,000. That is 3–4× the per-update gain of [27-depth24-fast](../27-depth24-fast/report.md). Per charged second, 41 starts behind (+0.8 nats at 60 s) and catches up by about 840 s. Over the last 470 s it sits 0.02–0.05 below 33 at matched time. BPB ends level: 41 got 2.3× fewer updates and still matched 33.

The CORE deficit is concentrated in one task:

- **CommonsenseQA.** It falls from 0.238 to 0.038 centered (accuracy 39.1% → 23.0%), which is −0.0091 of the −0.0127 aggregate. With 1,221 questions the evaluation's own sampling error is only ±1.3% accuracy, so this is a real difference between the two checkpoints. Across all scored 1800 s probes, though, CommonsenseQA ranges from +0.013 to +0.238, and 33's value is the highest any probe has scored.
- **Without CommonsenseQA and BoolQ.** BoolQ swung the other way, +0.148. Without both tasks 41 is 0.011 below 33, spread thinly over SQuAD, COPA, Dyck and the operator tasks. That is what a larger model that has seen only 2.3B tokens would show.

The [profile capture](support/profile41.sh) of updates 250–255 measured 783 ms per update. That is 720 ms of device work and 61 ms (7.8%) idle:

- **Idle time.** Most of it came from the host blocking ~240 ms per micro-step on the batch copy.
- **Gradient accumulation.** It doubled every per-call fixed cost.
- **The biggest kernels** were `mlp8_bwd` (76 ms), the bf16 MLP weight gradients (69 ms), `mlp8_fwd` (59 ms) and attention backward (54 ms).

[42-width1536-fast](../42-width1536-fast/report.md) works on those costs.

## Conclusion

**Ledger decision:** `pending`.

Criterion failed on both bounds. 41 does not replace 33 as the 1800 s probe parent. The per-update learning gain is large and still growing at the end of the probe, so the four-hour question is open: this probe does not settle it. By the user's decision, the next step is throughput work on this model (42) rather than a four-hour run.

## Next Ideas

- 42: step-time work on this model (kernels, idle time, communication), then its own 1800 s probe.
- A four-hour run of the faster version, if the user orders one.
