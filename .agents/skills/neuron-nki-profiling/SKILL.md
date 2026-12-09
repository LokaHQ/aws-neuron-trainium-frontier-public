---
name: neuron-nki-profiling
description: |
  Capture NEFF/NTFF traces and execution metrics for an authorized NKI kernel benchmark. Use for profile generation; use profile-querying for existing trace analysis.
argument-hint: "[kernel file]"
---

# Capture NKI kernel profiles

Follow repository hardware instructions and `neuron-nki-debugging` for the
selected environment. Work toward the standalone NKI 0.5 target, but verify
the installed compiler, Explorer and target hardware before a capture.
Existing profiles can be analyzed without rerunning the kernel. For new
captures, establish the candidate, inputs/dtype, target hardware, LNC/grid,
warmup, measured executions and output path. Keep these matched for
before/after comparisons.

Check `command -v neuronx-cc`, `command -v neuron-explorer`, and installed CLI
help in the selected environment. Do not silently install tools or substitute
incompatible capture commands from cached documentation.

For an authorized capture, inspect shared-device usage and use a dedicated
output directory. Apply only supported debug/profile flags, setting required
environment variables before framework/runtime initialization. Extra tracing
can change overhead; retain capture settings and distinguish trace time from
benchmark latency. Never force LNC1/core 0 or assume a single visible core
prevents contention.

Use the installed `neuron-explorer capture --help` and `view --help` for actual
syntax. Keep source, exact command, shapes, package versions, timing units,
NEFF and NTFF provenance together. Confirm that the trace corresponds to the
intended binary; filename similarity alone is insufficient.

When retained compile artifacts require source attribution, the repository's
optional helper can be used as an aid:

```bash
python3 .agents/skills/neuron-nki-profiling/scripts/identify-neffs.py /path/to/output
```

It requires retained compile artifacts. Native compilation may have no HLO;
UNKNOWN is expected in that case. A named lookup must identify exactly one
binary, otherwise select a verified path explicitly. This helper does not
prove NEFF/NTFF pairing.

Ingest with supported CLI options and consult
`neuron-explorer-profile-schema` for field names and units. Do not assume
summary JSON contains a `latency` field. Use
`neuron-nki-profile-querying` for analysis. Missing DMA/source tables limit the
questions a trace can answer; diagnose capture settings before requesting a
new run. Report measured distributions and limitations, without treating one
trace as proof of end-to-end training speed or optimality.
