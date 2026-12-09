---
name: neuron-nki-library
description: |
  Find, assess and integrate AWS NKI Library kernels or reuse their implementation patterns. Use for NKI Library inference kernels, prefill/decode attention, fused projections, normalization, MLP or MoE; verify installed signatures and hardware support before adapting upstream examples.
---

# Use the NKI Library

Use standalone NKI 0.5 public APIs and follow repository instructions. Work in
the environment selected for the task and verify that the NKI Library package
or source tree is actually available there before relying on it. Library
discovery and source inspection require no hardware jobs or environment
changes. Prefer the selected build's source and callable contract over a
cached inventory. The [upstream repository](https://github.com/aws-neuron/nki-library)
and [official kernel index](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/library/api/index.html)
are discovery and comparison sources; `main` is mutable and may differ from a
bundled release.

## Find a suitable kernel

Establish the operation, model semantics, shapes, dtype, layout, buffers and
target hardware. For inference, distinguish context encoding/prefill (CTE)
from token generation/decode (TKG), then specify active tokens, cache length,
head grouping, cache layout and update ownership. Use the
[kernel discovery reference](references/installed-kernels.md) for likely
candidates, then inspect the full current source and caller/reference.

When the repository helper is available, run it from the repository root:

```bash
python3 .agents/skills/neuron-nki-library/scripts/inspect-library.py \
  --query 'core/(attention|qkv|mlp|output_projection)/' --doc-chars 1000
```

This read-only helper records module/distribution ownership, paths, source
hashes, public top-level symbols and declared signatures without importing
kernel modules. It supports `--root /path/to/nkilib` for an extracted source
tree. AST presence does not prove successful import, compilation or execution.
Read config classes, enums, assertions and PyTorch references before
constructing a call. Use keyword arguments; upstream releases can insert
parameters or rename helper classes.

## Choose and validate an integration

Compare the candidate's complete contract with the caller: mask/softmax
semantics, normalization epsilon, activation, output dtype, quantization or
scales, weight packing, LNC/SPMD grid, sharding and collectives. Prefill and
decode APIs are not interchangeable. Check generation-specific instructions;
a shipped kernel or MX feature is not proof that every mode supports every
target. Account for live SBUF/PSUM and layout-conversion costs.

Choose direct reuse when the contract fits. Adapt a small pattern when it
differs, or retain custom code when adaptation costs outweigh the benefit.
Installed modules can depend on library configs, buffer managers and helpers;
do not paste just an entry function or mutate site-packages. Keep
source/revision/hash and licenses when adapting code. Cached utilities under
the writing skill are optional historical examples, not the authoritative
selected library.

Inference-oriented kernels often provide only forward paths; training requires
a compatible backward implementation. Standard causal attention may differ
from a caller's self-excluding attention. Work in a candidate copy.

Validate a minimal adapter against the appropriate CPU/PyTorch reference,
including representative tails, masks, cache updates and numerical
tolerances. Then use `neuron-nki-debugging` for authorized device
compilation/parity and `neuron-nki-profiling`/`neuron-nki-profile-querying` for
matched measurements. Separate prefill latency, decode latency, throughput,
memory and end-to-end costs. Report the selected symbol, contract fit/gaps,
provenance, integration decision and actual verification. Do not claim speed
from source inspection or library membership.
