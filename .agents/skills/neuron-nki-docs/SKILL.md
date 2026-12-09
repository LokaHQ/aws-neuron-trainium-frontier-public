---
name: neuron-nki-docs
description: |
  Look up NKI APIs, compiler error codes, hardware constraints and migration guidance. Resolve installed-version questions using public signatures and official AWS documentation.
argument-hint: "[query or API name]"
context: fork
---

# NKI documentation lookup

The skills target standalone NKI 0.5. Determine whether the question concerns
a symbol, error, hardware generation, migration or performance. Use public
signatures from the selected environment and version-matched AWS
documentation. Record package versions, target hardware and source URLs when
they affect the answer; do not infer compiler or runtime versions from NKI
alone.

Search the cached indices to locate relevant material, then read only the
matching page. These snapshots include old APIs and are not guaranteed
current:

- [Symbol lookup](references/indices/symbol-lookup.md)
- [Task routing](references/indices/task-routing.md)
- [Contents](references/indices/hierarchical-toc.md)
- [Compiler errors](references/debugging/error-codes-index.md)

Check cached examples against installed signatures before recommending them.
For explicit `nisa` operations, verify whether the current contract requires a
destination or other keyword arguments; do not reproduce a cached example
without checking its signature. Older migration pages explain history rather
than setting today's version target. Cross-check working patterns in the
current project code when engine selection, accumulation or launch integration
matters. Cite the exact official page supporting material claims; state
uncertainty or a conflict rather than guessing. Avoid importing private NKI
modules or starting hardware work just to answer a documentation question.

Primary sources for the NKI 0.5 target include the [NKI migration
guide](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/migration/index.html),
[release notes](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/release-notes/components/nki.html),
[API reference](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/api/index.html)
and [CPU simulator documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/guides/nki_simulator.html).
