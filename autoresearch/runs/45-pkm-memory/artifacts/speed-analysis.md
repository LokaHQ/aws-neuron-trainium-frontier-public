> Cancelled by the user after probe01. No phase timing, native fast-candidate test or speed rerun occurred. Retained as unexecuted preparation.

# 9B product-key memory: speed investigation

The first1800-second probe uses8,995,210,284 parameters,64 ranks/LNC2 and1,048,576 tokens/update. It completed71 updates and74,448,896 tokens, with last logged EMA loss4.6193 and steady sampled25.68–25.82s/update. Finalization stayed inside the budget:1746.6 charged seconds; checkpoint18,800,994,618 bytes. Both learning scores remain pending at this preparation stage.

## What is measured and what is still a hypothesis

Only the total step time is measured so far. Phase times below deliberately remain unassigned until the unchanged-source, full64-rank timing diagnostic runs after both scorers and the original checkpoint handoff. Logical access counts do not establish physical HBM traffic or elapsed time.

| Phase | Work per rank/update from source | Timing evidence | Prepared action |
| --- | --- | --- | --- |
| Routing | 32 blocks of512 tokens;2 heads over2048/4096 keys | Pending phase capture | Measure forward/backward before changing selection |
| Request/answer exchange | Global1,048,576-token request set;64MiB each for IDs, scores, local pooled outputs, upstream columns and full score gradients | Pending phase capture | Retain collective semantics; assess measured share |
| Lookup forward/backward | 128 blocks of8192 global tokens,16 selected rows/token,16 local columns | Pending phase capture | Retain full work and bank; measure graph/dispatch cost |
| Table gradient | 16,777,216 requests,131,072 serial128-request iterations; source tile logically broadcast over128 matching rows | Pending phase/kernel capture | One-zero FP32 TensorE grouping, regular source loads and8-way inner unroll |
| Table AdamW | 134,217,728 localfp32 parameters and moments;256 sliced graph calls | Pending phase/kernel capture | One full-bank NKI update with bounded dynamic tiling |
| Backbone/loader | Unchanged selected33 backbone and data semantics | Pending phase capture; historical33 step~0.34s is contextual only | Keep architecture/data fixed |

Two particular hypotheses need evidence: the broadcast/scatter instruction sequence may dominate; alternatively repeated in-place mutations of tensor views may cause costly storage updates. The profiler will distinguish these. Do not attribute25.7s to either without its timing/trace.

## Fixed comparison

[The predeclared speed plan](speed-plan-01.json) retains all9B parameters, all requests,fp32 gradient/moment accumulation, one DP averaging, one timestep increment, the1800-second schedule and all original numerical bounds. Sparse-only AdamW updates would change moment decay for untouched rows and are excluded.

The [CPU preparation checks](speed-cpu-checks-01.json) verify duplicate grouping against independent index_add and fused optimizer algebra against torch.optim.AdamW, including zero-gradient moment decay. These are not native precision, aliasing or speed proof. Native component checks will include cancellation, repeated IDs, the full row count and full134M-element optimizer shard. A matched unfenced full64-rank step median must improve by at least20% before the fresh1800-second probe02 launches.

Probe02 remains the same PKM architecture rendered from exact33; probe01 is not promoted as an architectural parent.

## Public API provenance

AWS documents that [DMA read-modify-write requires unique indices](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.dma_compute.html), so duplicate grouping remains necessary. [Tensor Engine matmul](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html) supportsfp32 inputs/accumulation and a one-zero operand hint. Installed NKI0.5 signatures and matching local source were inspected. Neuron Explorer is release-2.31-7-gf88ee07; capture/view CLI help was read before preparing capture commands.
