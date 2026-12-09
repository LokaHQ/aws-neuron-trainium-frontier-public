---
name: neuron-nki-profile-querying
description: |
  Query existing Neuron Explorer profile tables with SQL or Python, identify kernel bottlenecks and compare measured traces. Use for profile analysis and source attribution.
argument-hint: "[neff-path] [ntff-path]"
---

# Query and analyze existing profiles

These skills target NKI 0.5; profile schemas follow the selected Explorer version
independently. Follow repository instructions. Existing profile analysis requires no device
job; do not start captures or mutate a shared environment merely to inspect a
trace. Use an analysis environment with the needed tools. Identify the exact
NEFF, NTFF, source, capture settings, profile revision and target hardware.
Reuse an existing profile when it can answer the question; new device
captures use `neuron-nki-profiling`. Never choose the first NEFF or an
unverified `@latest` directory.

Check installed `neuron-explorer` help and fetch its matching schema using
`neuron-explorer-profile-schema`. Inspect tables, columns, units and row
counts before writing queries. Pin an explicit parquet directory; the
following needs DuckDB in the selected analysis environment and does not
launch device work:

```python
from pathlib import Path
import duckdb

profile_dir = Path('/path/to/verified/profile-revision')
summary = duckdb.read_parquet(str(profile_dir / 'Summary.parquet'))
print(summary.columns)
print(summary.limit(5).fetchall())
```

For the Explorer API, use the installed version's endpoint and response
contract. Start it only if needed, bind to loopback, wait for health with a
bounded deadline and retain the process handle. Reuse only a verified
compatible service; on a port conflict select another supported port. Stop
only the process created by this workflow.

Answer the requested question with the smallest useful analysis: latency or
engine activity, then the relevant bounds or source-level investigation.
Empty DMA tables do not uniquely prove DGE notifications were disabled;
inspect trace coverage, settings and schema. Missing source attribution
limits localization. State that limitation and do not fabricate a source line
or silently recapture.

Load deeper references only when their analysis is needed. Cached SQL, field
names, units, constants and examples must be reconciled with the actual schema
and target:

- [Bounds and assumptions](references/performance-bounds.md)
- [Worked comparison](references/example-bounds-analysis.md)
- [DMA efficiency](references/investigations/dma_efficiency.md)
- [Redundant DMA](references/investigations/redundant_dma_transfers.md)
- [Tensor Engine efficiency](references/investigations/te_inefficiency.md)
- [Transpose work](references/investigations/redundant_te_transposes.md)

Do not add overlapping engine times as if they were elapsed latency.
Distinguish critical-path evidence from utilization and theoretical bounds.
Compare matched workloads and trace windows; report queries, units, measured
change, assumptions and actionable hypotheses. Kernel-level improvement
requires end-to-end validation before a training-speed claim.
