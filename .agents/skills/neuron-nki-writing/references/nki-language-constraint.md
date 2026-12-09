# NKI 0.5 constraints for this repository

For environment/execution details use [debugging](../../neuron-nki-debugging/SKILL.md).
These rules separate
API requirements from performance hypotheses; deprecated does not mean removed.

- Import standalone `nki`, `nki.language as nl`, `nki.isa as nisa`. Verify public
  installed signatures and supply explicit ISA destinations. Do not infer that
  every `nl` convenience operation has been removed from old examples.
- Partition axis is leftmost and instruction tiles must satisfy the target's
  limits. For ordinary unpacked Trn2 matmul, stationary is `[K,M]`, moving `[K,N]`,
  and result `[M,N]`; K/M <=128 and N <=512. Whole-matrix K can be larger via
  tiling. Packed FP8/performance modes have separate layouts; inspect the installed
  `nc_matmul` contract and working packed trainer kernels before adapting them.
- Allocate on-chip tiles within aggregate live capacity. Copy PSUM results to SBUF
  before DMA to HBM. A legal individual tile does not prove a whole kernel fits.
- `nc_matmul(accumulate=False)` overwrites the destination; `True` adds to its prior
  value. For an uninitialized PSUM K loop, explicitly use `accumulate=(k > 0)`.
  The installed default is `None`; do not depend on implicit accumulation without
  checking its documented context. See [common patterns](common-patterns.md).
- `static_range`, `affine_range`, and `sequential_range` describe fully unrolled
  static iteration in this build. The latter two are deprecated compatibility
  APIs, not distinct parallel/sequential scheduling controls. Prefer static_range
  for new code; use dynamic_range when a supported device loop is needed.
- `nisa.activation(dst=..., op=nl.rsqrt, data=...)` is valid and used in the sealed
  trainer. NKI 0.5's experimental `nl.rsqrt` uses a different execution path;
  choose by buffer/precision/throughput needs, not a blanket replacement rule.
- `tensor_reduce` accepts `negate` and `keepdims` in this installed build. Confirm
  supported axes, buffers and destination shape in the instruction documentation;
  reducing the partition axis is not an ordinary free-axis reduction.
- `reshape` preserves element count. DMA transpose destination shape/rank must
  match the permutation. Removed dynamic-copy APIs are not templates for new code.
- Instruction availability depends on generation. NKI 0.5 tensor indirection for
  on-chip compute documented for NCv4 must not be assumed available on Trn2/NCv3.

Static shape assertions and plain ceil division are allowed when appropriate.
Utility wrappers and minimum DMA payloads are not mandatory correctness rules.

Primary sources: [migration](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/migration/index.html),
[matmul](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/api/generated/nki.isa.nc_matmul.html),
[static range](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/api/generated/nki.language.static_range.html),
[reduction](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/api/generated/nki.isa.tensor_reduce.html).
Installed API inspection and sealed source references are recorded in the audit result.
