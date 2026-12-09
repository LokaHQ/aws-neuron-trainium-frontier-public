---
name: neuron-nki-debugging
description: |
  Diagnose and fix NKI compilation failures, unsupported operations, memory errors and device parity failures. Use for kernel debugging; preserve the selected runtime and launch configuration.
argument-hint: "[kernel file]"
---

# Debug NKI kernels

## Selected environment and execution

Use the environment explicitly selected for the task. Activate it according to
that environment's documented setup, then check `command -v neuronx-cc` and
the installed NKI package or public signatures. Do not infer compiler or
runtime versions from NKI alone. Respect an explicitly selected alternative
environment, and do not assume that a tool is available merely because it is
available in another checkout.

Documentation and inspection work does not require device execution or package
changes. For authorized device jobs, inspect device visibility, processes and
the launch configuration first. Preserve target, LNC/grid and core
assignment; do not impose LNC1, core 0 or arbitrary agent assignments. Core
visibility is not a reservation. Use unique outputs and stop only processes
created by this workflow.

## Diagnose and verify

Capture the exact error, kernel source, inputs, installed package versions,
launch command and relevant compile artifacts. Preserve the original failing
candidate.

Classify the failure: Python/metaprogramming, API signature, shape/layout,
instruction restriction, resource limit, integration or numerical mismatch.
Check the installed signature and a matching current AWS reference before
applying a migration rule. Reduce to the smallest reproducer and change one
cause at a time.

Use references on demand; cached code and flag examples need version checking:

- [Error codes](references/compiler-error-codes.md) and
  [verification failures](references/ncc-verification-errors.md)
- [Type/operation failures](references/ncc-type-operation-errors.md)
- [Memory/resource failures](references/ncc-memory-resource-errors.md)
- [Compile artifacts](references/compiler-artifacts.md)
- [Compiler flags](references/compiler-flags.md): check installed CLI help before use

Start with source and CPU checks. When device verification is needed and
authorized, activate the selected environment, check compiler PATH and
available resources, then use a unique output directory and a bounded run.
Retain logs for timeout/failure. Do not overwrite existing compiler flags,
change LNC/grid semantics, wipe caches or kill other jobs to obtain a passing
result. Diagnose missing tools instead of installing into a shared environment
automatically.

Verify the reproducer and representative parity cases after a fix. Device
compilation success does not prove numerical correctness. Report the root
cause, minimal change, commands and actual checks, plus unresolved integration
or performance questions.
