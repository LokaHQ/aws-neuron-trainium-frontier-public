---
name: neuron-nki-writing
description: |
  Write or modify NKI kernels for this repository: translate operations, change tiling, or add shapes and dtypes. Use for kernel implementation; use debugging for compiler failures and profiling for measured performance.
argument-hint: "[operation, PyTorch/Numpy code, or existing kernel file]"
---

# Write or modify NKI kernels

This skill targets standalone NKI 0.5. Read
[current constraints](references/nki-language-constraint.md) before
implementation. Use installed public signatures, matching AWS documentation
and working project patterns together; investigate conflicts. A historical
successful run validates its exercised configuration, not every branch or
optimality. Cached references and NKI Library examples have mixed vintage and
are not a validated NKI 0.5 library.

For hardware execution, follow repository instructions and the environment
guidance in `neuron-nki-debugging`. Preserve the caller's launch topology and
shared-device availability. Identify shape, layout, dtype, numerical
tolerance and integration point. For an existing kernel, inspect its caller
before changing the implementation. Keep a known-good candidate intact and
implement changes in a separate copy.

Start with clear tiling and explicit ISA destinations. Tile partition and free
axes within the selected instruction's limits and total live memory budget.
Handle tails explicitly; assert supported shapes when a kernel intentionally
excludes them. Initialize accumulators before reading them. Prefer
`nl.static_range` for new static loops; existing `affine_range` does not need
speculative replacement.

Utilities such as ceil division or buffer managers are optional. Prefer
existing compatible helpers when they simplify the code; do not inline entire
cached libraries or change numerical algorithms merely to satisfy a template.
Preserve licenses. DMA sizes, fusion and buffering are optimization
hypotheses to measure, not universal correctness rules.

When library reuse may fit, consult `neuron-nki-library` before writing an
adapter or copying cached helpers. Use the smallest relevant reference:

- [Matmul accumulation and common operations](references/common-patterns.md)
- [Performance basics](references/performance-basics.md)
- [Indexing](references/indexing-patterns.md): cached patterns; verify signatures and
  hardware support before adapting them
- [Template](references/kernel-template.md): optional scaffolding, not required style

Compare against a CPU reference over representative shapes, tails and
precision. CPU NKI simulation checks logic and cannot establish device
scheduling, memory capacity or speed. Use it if available, then authorized
device compilation and parity when needed. A speed claim requires a matched
hardware comparison via `neuron-nki-profiling`, including warmup,
synchronization and variability. Report which checks actually ran and
remaining limitations. Consult `neuron-nki-debugging` for failures.
