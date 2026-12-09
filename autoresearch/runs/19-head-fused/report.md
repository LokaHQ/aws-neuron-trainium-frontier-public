# Run 19: Fused NKI LM head forward and streaming CE backward

## Idea

User-directed LM head work. The [17 profile](../17-comm-pack/artifacts/profile-01-breakdown.txt) puts the head at ~45 ms of a ~232 ms step: compiled head GEMM 10.9 ms (~65% of bf16 peak), CE forward 3.9 ms re-reading 1 GiB of logits, CE backward 10.4 ms, and head backward 24.5 ms including the out-projection backwards. Rendered on [18-async-loader](../18-async-loader/report.md) (user-selected parent); the matched control is its `probe-600-01`.

## Hypothesis

Overlapping the CE forward epilogue with the head GEMM, and a CE backward whose working set fits SBUF, saves 8–12 ms/step (at least 3% more updates) with numerics unchanged at bf16 rounding. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- `head_ce_fwd`: x^T blocks of 2048 tokens and W^T blocks of 2048 vocab stay resident in SBUF. TensorE accumulates 8 K-tiles into one PSUM bank per 512 columns. VectorE stores the bf16 logits; ScalarE computes exp-form softcap and row-sum exp, all with one activation table. The target term is a compiled gather.
- `softcap_ce_bwd2`: 2048-column chunks with exp-only ScalarE and two VectorE passes, plus the same target scatter fix-up. The previous kernel held ~256 KB/partition of fp32 tiles per row tile, over SBUF.
- The head backward (dgrad, wgrad, RMSNorm backward) is one compiled graph. Scoring stays eager and unchanged.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-600-04`; the ledger owns the numbers. Against 18: 2,740 vs 2,640 updates (+3.8%), BPB 0.870514 vs 0.876031 (−0.0055), CORE 0.159150 vs 0.151994 (+0.0072). This is the best 600s result of the campaign on both scores.

![Training loss and sampled step time](artifacts/probe-600-04-training.png)

## Analysis

Attempts 01–03 stopped before any scored training and remain on the server as evidence. The [plan's prelaunch revisions](artifacts/experiment-plan.json) record why:
- Attempt 01: the hardware tracer rejected VectorE `tensor_scalar` divide.
- Attempt 02: the neuronx-cc backend rejected `power`.
- Attempt 03: the reciprocal-form kernels were VectorE-bound and slower than the parent (16.8 and 17.8 ms).

The shipped kernels were selected using a CPU compile gate on the exact torch_neuronx path (`support/compile_check.py`), standalone single-core profiles (`support/kernel_profile.sh`) and on-device numerics (`support/device_check.py`). See the [local checks](artifacts/local-checks.json). In training, the [profile breakdown](artifacts/profile-04-breakdown.txt) shows head forward 8.6 ms (was 14.8) and CE backward 8.4 ms (was 10.4), with the profiled step at 210.5 ms. The BPB and CORE gains exceed what +3.8% tokens alone usually buys. The fused forward evaluates the softcap in tanh form in fp32 from PSUM rather than from bf16 logits, which could contribute. Single seed 42; not separated. [Record](artifacts/probe-600-04.json), [analysis](artifacts/probe-600-04-analysis.json) and [transfer](artifacts/probe-600-04-transfer.json) (45 files verified).

## Conclusion

**Ledger decision:** `pending`.

Criterion passed; 19 is the campaign parent. Ledger decision stays pending until four-hour validation.

## Next Ideas

[20-kernel-trim](../20-kernel-trim/report.md) applies compact embedding gradients and hoisted FP8 preps. FP8 head forward/dgrad remains a separate precision experiment.
