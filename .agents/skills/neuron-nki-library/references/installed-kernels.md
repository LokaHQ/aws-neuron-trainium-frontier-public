# NKI Library kernel discovery

This is a portable shortlist of NKI Library kernel families and the questions to
answer before adapting one. It does not assert that any module is installed in a
particular environment. NKI 0.5 and the NKI Library are versioned independently;
resolve the selected installation's package root, source revision and callable
signatures before using any entry below.

The paths are relative to an `nkilib` package root. They are search hints rather
than a compatibility promise. A module's presence, an upstream example or a
successful import does not prove that its selected mode compiles or performs well
on the target hardware.

| Need | Candidate module and entry | Integration questions |
|---|---|---|
| Prefill attention | `core.attention.attention_cte.attention_cte` | Q/K/V layouts, causal mask, scale, GQA, optional prefix state, context parallelism |
| Decode attention | `core.attention.attention_tkg.attention_tkg` | Config, explicit output/buffer manager, active/prior KV, mask, RoPE, paged cache |
| QKV projection/fusion | `core.qkv.qkv.qkv` | Weight layout, normalization, RoPE, cache update and output buffer |
| MLP | `core.mlp.mlp.mlp` | Gate/up/down weights, activation, normalization, mode selection and quantization |
| Decode output projection | `core.output_projection.output_projection_tkg.output_projection_tkg` | Input layout, weight/scales, output location and LNC grid |
| RoPE | `core.embeddings.rope.RoPE` / `RoPE_sbuf` | HBM versus SBUF entry, position/cos/sin layouts and sharding |
| RMSNorm plus quantization | `core.rmsnorm.rmsnorm_quant.rmsnorm_quant_kernel` | `RmsNormQuantKernelArgs`, epsilon, scales, dtype and packing |
| MoE decode | `core.moe.moe_tkg.moe_tkg.moe_tkg` | Expert routing, all/selective-expert mode, affinity scaling, quantization and collectives |
| Router top-K | `core.router_topk.router_topk.router_topk` | Layout enums, explicit mutable output buffers, top-k semantics and normalization |
| Fused decode attention block | `experimental.transformer.attention_block_tkg.attention_block_tkg` | RMSNorm/QKV/RoPE/cache/attention/projection contract; experimental API |
| Multi-layer decode | `experimental.transformer.transformer_tkg.transformer_tkg` | Per-layer weights/caches, collectives, residual buffers and experimental API |

## Inspect a candidate

Resolve the package root from the selected Python environment and search the
installed code without guessing an import:

```bash
python3 .agents/skills/neuron-nki-library/scripts/inspect-library.py \
  --query '^core/attention/attention_tkg.py$' --doc-chars 3000
```

Read the emitted source path, relevant config/helper classes and the corresponding
PyTorch reference module. Check required positional and keyword arguments, output
ownership, default activation and mode selection directly in the selected source;
do not assume a decode kernel accepts only Q/K/V tensors or that a CTE/TKG default
matches the caller. Read assertions and memory requirements for the chosen
configuration rather than transferring limits between modules.

## Upstream comparison

Use the [AWS source repository](https://github.com/aws-neuron/nki-library) to explore
new patterns and record a commit when comparing or copying source. The
[NKI Library release notes](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/release-notes/components/nki-lib.html)
document API changes across releases; the NKI version alone does not establish the
library revision. Changes include added parameters and renamed helpers, so resolve
the selected source contract and use keyword arguments rather than copying an
upstream positional call. Prefer the source's own tests and reference implementation
over a cached wrapper. Experimental and core status are routing signals, not measured
performance guarantees.
