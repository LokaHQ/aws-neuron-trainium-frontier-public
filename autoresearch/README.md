# AutoResearch

AutoResearch is the experiment workspace and interactive graph for the Trainium
Frontier project. It brings together model source ancestry, measured BPB/CORE
results, research reports and supporting evidence. The canonical ledger contains
159 experiments. The UI reads these records; it does not launch training jobs.

## Current baseline

The working baseline is **run 154, F5S-safe** (`154-stack-153`), the latest
recorded successful official entry, `sub-5ca7a442`: **BPB 0.6999219493 / CORE
0.3554522540**. The selected recipe is the frozen
`submission-f5ssafe-20261104-01` package.

- [Run report](runs/154-stack-153/report.md)
- [Frozen training source](runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/train.py)
- [Inference adapter](runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/inference.py)
- [Recorded official result](runs/154-stack-153/artifacts/official-public-result-20261105.json)

The public result confirms the submission ID and scores; its association with the
frozen package retains the recorded user-reported provenance. Full settings and
validation details are in [Current baseline](AGENTS.md#current-baseline).

## Publication and provenance

The archive preserves all canonical experiments, including negative and incomplete
results. Reports, training plots, scorer outputs, configurations and source
snapshots carry the research evidence. Browser screenshots, raw assistant/session
transcripts and server housekeeping records are excluded.

Canonical `source_sha256` values identify the published source files. When comments
or an argument-help message were anonymized, the ledger's
`publication.original_source_sha256` records the previous source identity.
Historical measurements and execution receipts keep their original hashes;
sanitized packages are not byte-identical to the original uploads. Large local
`out/` artifacts are not included in this repository.

## Official leaderboard

- [Leaderboard UI](https://d3n62br6wsx257.cloudfront.net/)
- [Leaderboard API (JSON)](https://v9bq52h2rk.execute-api.us-east-2.amazonaws.com/v1/leaderboard)

Refresh the local snapshot and submission mapping with:

```bash
make research ARGS=leaderboard
```

## Repository layout

```text
autoresearch/
├── AGENTS.md                  # Baseline, experiment structure and research protocol
├── README.md
├── runner.py                  # status / validate / graph / best / leaderboard / ui
├── ui.py                      # Loopback web server and file polling
├── report-template.md         # Uniform research report format
├── runs.jsonl                 # Canonical experiment ledger, schema 8
├── train.py                   # Reference training entry point
├── runs/
│   └── <run-id>/
│       ├── train.py            # Hash-pinned training source
│       ├── inference.py        # Same-model checkpoint adapter
│       ├── report.md           # Research explanation and evidence links
│       ├── metrics.json        # Generated from the ledger
│       ├── artifacts/          # Figures, measurements and source evidence
│       ├── support/            # Run-specific helpers and checks
│       └── out/                # Local execution output, when available
├── graph/
│   ├── graph.json              # Validated graph projection, schema 6
│   └── leaderboard.json        # Official snapshot and submission-to-run mapping
└── ui/                         # React / TypeScript / Vite application
```

Each experiment has one canonical directory and ledger entry. Both `artifacts/`
and `support/` are required; `.gitkeep` retains empty directories. Large runtime
outputs and checkpoints stay outside Git. `metrics.json` and `graph.json` are
generated from the ledger and source evidence.

The [report template](report-template.md) defines seven sections: Idea,
Hypothesis, Changes, Results, Analysis, Conclusion and Next Ideas. Reports include
ledger status, analysis stage and selection decision. Measurements belong in the
ledger; reports explain their meaning and link the underlying evidence.

## Start the local UI

From the repository root:

```bash
make research-ui
```

Requires Python 3.11+, Node 22.12+ or a supported newer LTS, and Corepack/Yarn.
The command prepares missing frontend dependencies, builds the UI when needed,
validates the graph and opens [localhost:8765](http://localhost:8765).
Dependency setup requires network access the first time. Use the local development
checkout for this setup.

The server binds to loopback and watches workspace inputs every second. The UI
refreshes the graph every 1.5 seconds. Invalid or incomplete edits retain the last
valid snapshot with a visible notice. Stop the server with Ctrl+C.

```bash
make research-ui ARGS='--port 8766 --no-open'
python3 autoresearch/ui.py
python3 autoresearch/runner.py ui
```

For frontend development, keep the Python server running on port 8765 and run
`corepack yarn --cwd autoresearch/ui dev`; Vite proxies `/api` to the server.

## Read and maintain the graph

**Canvas** uses the Orbital layout: source families sit around the reference root,
with related experiments arranged in circular groups. Positions are computed
automatically. Pan, zoom, use the minimap, or select a family to inspect it.

**Timeline** uses a left-to-right ELK layout with experiment labels, metrics and
source connections. Solid lines identify the first recorded source parent;
dashed lines identify additional sources. Ancestry describes source lineage;
each training run starts from fresh initialization.

Both views support:

- Search by experiment name or ID and filter by execution/selection state.
- Switch between 600-, 1800- and 14400-second training budgets.
- Open a run's report, budget-specific results, diagnostics, source and artifacts.
- Select an edge to compare configuration changes and compatible metric deltas.
- Trace ancestors, fit the selected connections, and highlight the best path when
  comparable normalized full-run scores are available.
- Switch between light and dark themes; the theme persists in browser storage.

The header presents BPB, CORE and composite for the mapped official leaderboard
entry. The leaderboard panel compares official entries and local four-hour
estimates. Local and official results are labeled separately. A measured local
pair takes precedence in a run's budget view; a verified official pair can supply
its four-hour display when a local pair is unavailable. Missing measurements
remain unmeasured. Incompatible evaluation protocols are not assigned a delta.

CORE displays as a decimal: a recorded `66 %` is shown as `0.6600`. Source units
and values remain intact in the ledger. Raw BPB and CORE are never averaged.
Official composite scoring combines equally weighted normalized metrics. Local
normalized-score ranking requires compatible full-run BPB, CORE and their
recorded normalized scores; estimates are labeled explicitly.

## Results at each training budget

One graph node represents one source/configuration experiment. Ledger schema 8
keeps separate `budget_results` entries for 600, 1800 and 14400 seconds:

```json
"budget_results": {"600": null, "1800": null, "14400": null}
```

Each measured entry records its attempt ID, schedule kind, metric objects and
evidence paths. Metric objects include `value`, `unit`, `stage`, `budget_seconds`
and `evaluator`. BPB uses `bits/byte`; CORE retains its recorded source unit.
Missing scores stay null.

Use `standalone` for a completed schedule at the selected budget or `full_prefix`
for a matching checkpoint from a full schedule. Keep compilation, training,
finalization and evaluation costs explicit. A measurement at one budget does not
fill another budget's entry. The UI renders the budget table directly from these
records.

Reports support local inline figures with captions and full-size links. Place
figures in the run's `artifacts/` directory, reference them relative to `report.md`,
and identify their data source, axes, units and uncertainty. Supported formats are
PNG, JPEG, WebP, GIF and SVG. Remote image embeds are excluded; SVG artifacts are
served with a sandbox policy.

## Research protocol

Experiments use fresh seed 42, all 6,500 permitted training shards (00000–06499),
the full 64-rank LNC2 allocation and fixed numerical checks. Every produced
checkpoint requires trusted public BPB and full 22-task CORE evaluation.

The protocol defines 600-second systems checks, 1800-second learning/integration
probes and 14400-second full validation. Declare the exact source, matched
control, schedule, success criterion and costs before execution. A probe result
remains provisional; full-run selection requires completed evaluation and verified
source/evidence attribution.

Keep each experiment's implementation, helpers and evidence together. Verify
transferred file sizes and SHA256 hashes, retain attempt-specific measurements,
then regenerate and validate the graph. See the [research rules](AGENTS.md),
[run protocol](AGENTS.md#run-protocol), [handoff procedure](AGENTS.md#local-run-handoff)
and [command reference](../docs/commands.md).

## Local checks

```bash
make lint
make check
make autoresearch-check
make research ARGS=status
make research ARGS=graph
make research ARGS=validate
corepack yarn --cwd autoresearch/ui build
```

The frontend uses [React Flow](https://reactflow.dev/learn/customization/custom-nodes),
[ELK](https://eclipse.dev/elk/reference/algorithms/org-eclipse-elk-layered.html)
and [Vite](https://vite.dev/guide/).
