---
name: neuron-explorer-profile-schema
description: |
  Fetch and interpret the profile schema matching Neuron Explorer. Use for table, column, unit and source-attribution questions before writing profile queries.
argument-hint: ""
---

# Neuron Explorer profile schema

This workflow reads schema data and requires no hardware execution. Do not
install or update shared tools merely to inspect a schema.

From the repository root, capture the raw schema stream and CLI version:

```bash
neuron-explorer --version
neuron-explorer --show-profile-schema > /path/to/audit/profile-schema-stream.yaml
python3 .agents/skills/neuron-explorer-profile-schema/scripts/write_profile_schema_to_separate_yaml_files.py \
  --input /path/to/audit/profile-schema-stream.yaml --out /path/to/audit/schema
```

Use a fresh output directory. Retain the raw stream and CLI version with the
parsed files. The repository helper handles the CLI's concatenated stream
heuristically; it is not a general YAML parser. Inspect warnings, ensure the
expected tables were emitted and compare a disputed field with the original
stream. Literal `---` in field content can confuse splitting; use the raw
stream or a YAML-aware parser when needed.

Search only relevant tables and fields, for example:

```bash
rg -n 'matmul|source_line|field_unit|timestamp' /path/to/audit/schema
```

For ingested parquet, inspect available columns or the actual `SchemaFields`
table if present. Verify units, requiredness, enum values and time origin
before interpreting a number or join. Distinguish instruction metadata, event
intervals and summary aggregates. Check profile coverage separately; a schema
describes possible fields, not which trace data was captured.

Report the exact field/table, meaning, unit, source and installed Explorer
version. Route SQL or performance analysis to
`neuron-nki-profile-querying`; route new captures to `neuron-nki-profiling`.
Avoid substituting old JSON or schema assumptions when the installed tool is
unavailable.
