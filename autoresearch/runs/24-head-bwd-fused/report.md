# Run 24: Fused head backward (CE gradient + input-gradient GEMM)

## Idea

On parent [23-proj-fused](../23-proj-fused/report.md). The head backward cost about 28 ms per update: the CE gradient kernel (8.4 ms, bound by ScalarE, VectorE and DMA while TensorE idles), then one XLA graph for the input gradient, weight gradient and RMSNorm backward (19.9 ms).

## Hypothesis

Moving the input-gradient GEMM into the CE gradient kernel's idle TensorE saves about 6 ms per update (one-core A/B 25.65 → 19.59 ms). Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- `head_ce_bwd_dx` computes dz exactly as `softcap_ce_bwd3`, transposes each dz tile on TensorE and multiplies it by the streamed bf16 head weight into fp32 dxn accumulators in SBUF (8 token tiles × 1024 vocab rows per block).
- The GEMM uses the dense dz; the kernel returns each target's correction `delta`, and XLA adds `delta * W[target]` before the RMSNorm backward. XLA keeps the weight gradient.
- The forward prep graph also returns the bf16 head weight for the backward.
- [Device check](support/device_check_head.py): dz and dW bitwise vs production, dx within bf16 rounding ([local checks](artifacts/local-checks.json)).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `full`.

Both trusted scorers completed for `probe-600-01`; the ledger owns the numbers. Against 23: 2,924 vs 2,851 updates (+2.6%), BPB 0.868354 vs 0.869302 (−0.0009), CORE 0.155767 vs 0.162513 (−0.0067).

![Training loss and sampled step time](artifacts/probe-600-01-training.png)

### Four-hour validation

`full-14400-01` completed training, BPB and all 22 CORE tasks: 71,877 updates (75.4B tokens, ~0.200 s per update for the whole run), BPB 0.809087 and CORE 0.204059. The batch-32 [00-baseline](../00-baseline/report.md) four-hour control scored BPB 0.807847 and CORE 0.205588 with 31,447 updates (65.9B tokens, 0.450 s per update). 24 processes 12.5% more tokens per second but ends 0.0012 BPB and 0.0015 CORE behind. Interpretation, not measured: the 1M-token batch of 01-batch16, chosen for short budgets, learns less per token over four hours than the baseline's 2M-token batch; the kernels themselves are numerically neutral. [Record](artifacts/full-14400-01.json), [analysis](artifacts/full-14400-01-analysis.json) and [transfer](artifacts/full-14400-01-transfer.json) (54 files verified).

![Four-hour training loss and sampled step time](artifacts/full-14400-01-training.png)

## Analysis

Steady state is about 5.4 ms per update faster than 23 (sampled windows 200.5 vs 205.9 ms over updates 50–1900), close to the one-core A/B (−6.1 ms). Training loss tracks 23 within noise and BPB is the best 600s result so far. CORE fell 0.0067, outside the declared 0.005 allowance. The gradient path is unchanged except the head input gradient at bf16 rounding (dz and dW bitwise in the device check), so the drop is plausibly CORE noise at 600s (earlier probes with similar BPB ranged 0.149–0.163); this is an interpretation, not a measurement. [Record](artifacts/probe-600-01.json), [analysis](artifacts/probe-600-01-analysis.json) and [transfer](artifacts/probe-600-01-transfer.json) (42 files verified). Single seed 42.

## Conclusion

**Ledger decision:** `pending`.

Throughput and BPB passed; CORE missed its allowance, so the predeclared criterion failed. On date withheld the user ordered a 14400s validation of this unchanged source with both scorers (`full-14400-01`, see the [plan](artifacts/experiment-plan.json)). At four hours it is slightly behind 00-baseline on both metrics; no KEEP. [28-depth16-batch32](../28-depth16-batch32/report.md) returns to the 2M-token batch on the 16-block 26 source.

## Next Ideas

MLP FP8 forward without per-tile activation transposes; launch consolidation; NKI head weight gradient; sparse embedding backward.
