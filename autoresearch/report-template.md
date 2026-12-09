# Run <number>: <experiment title>

<!-- Fixed sibling layout: train.py, inference.py, report.md, generated metrics.json,
     artifacts/ (figures/evidence) and support/ (helper/probe scripts).
     Always create both directories with .gitkeep, including before execution.
     Use the canonical run number and exactly these seven level-two sections.
     Optional level-three headings may organize longer sections. Put execution
     and submission observations in Results, validation/compliance/handoff evidence
     in Analysis, and proposed follow-ups in Next Ideas. Distinguish historical
     observations from current conclusions. -->

## Idea

Describe the mechanism, source ancestry and matched comparison control. Keep structured settings and numeric measurements in the ledger.

## Hypothesis

State a prediction, falsifier, prerequisites and cost. Follow the [campaign protocol](AGENTS.md#run-protocol): seed 42, selected budget (10 minutes, 30 minutes or four hours), matched control, primary criterion and parity tolerances. Correctness checks belong within that tier. When copying to `runs/<id>/report.md`, change the link to `../../AGENTS.md#run-protocol`. Distinguish equivalent computation from a learning change; small measured gains qualify without a seed sweep.

## Changes

Explain exactly what changes and why. The UI derives configuration deltas from ledger settings.

For horizon-dependent settings, describe the probe and intended four-hour schedule, units, warmup, cooldown/decay, final LR and optimizer tails. Explicitly map time/step/token settings before full execution; do not blindly scale all settings or peak LR. State whether the control is a completed short schedule or a matching full-schedule prefix. For a combined candidate, identify the provisionally accepted changes and working parent.

## Results

**Ledger status:** `<status>`. **Analysis stage:** `<analysis_stage>`.

Copy these values from this run's ledger record; they describe the canonical
record, not every historical attempt or submitted variant discussed below.

Not run. Numeric metric tables are rendered from the ledger, never maintained manually here.
Describe comparisons in prose or labeled lists and link the original measurements.

Every produced checkpoint requires both trusted public validation BPB and CORE,
including 10-minute and 30-minute probes. Record both evaluator outputs, protocol,
bundle SHA256 and costs. If either evaluation cannot run, state the dependency or
failure, keep its metric null and retain the checkpoint; do not describe the
experiment as completed. Download the official pinned bundle when available.

Add figures once their source data exists. Store them in this run's `artifacts/` directory and use relative Markdown image links, for example:

```md

```

PNG, JPEG, WebP, GIF and SVG render inline with captions and a link to the full-size figure. Describe the data source, axes/units and uncertainty in Analysis. Label planning diagrams as planning; do not draw measured curves for an unexecuted run.

## Analysis

Pending execution. After execution, describe attempt/source/launch/environment identity, observations, counterevidence, uncertainty and raw evidence links (for example `artifacts/probe-summary.json`). Record matching evidence paths and analysis_stage in the ledger.

Record local handoff verification for every attempt: link `artifacts/<attempt-id>-transfer.json` with the server/checkout identity, matching local run paths, transfer time and verified file sizes/SHA256 hashes. Confirm that `artifacts/`, `support/` and per-attempt `out/` were copied into this local run directory and that its metrics/report/figures were inspected in the local UI. State outstanding transfer or UI steps explicitly; preserve server artifacts until verification succeeds.

Record each budget in its own ledger `budget_results` slot with attempt ID, schedule kind, metrics and evidence paths. Preserve machine-readable evidence for each attempt/budget and its executed schedule before replacing selected metrics at that same budget; never replace another budget's measurements. Link all retained attempt evidence here. Compare speed at matched updates/shapes and learning at matched elapsed training time; report tokens/updates and separate compilation, training and evaluation costs. State that conclusions are conditional on seed 42.

## Conclusion

**Ledger decision:** `<decision>`.

Copy the selection decision from the ledger (`pending`, `keep`, `reject` or
`inconclusive`); distinguish it from a completed attempt or official submission.

Pending execution. Record KEEP / DISCARD / FAILED / INCONCLUSIVE with reasons after evidence exists; the ledger owns execution state and decision.

A passing short probe may be provisionally accepted in this report while ledger decision remains `pending`; KEEP and validated-baseline promotion require a completed, improved full run. A combined candidate needs a 30-minute integration probe before four-hour validation.

## Next Ideas

Pending evidence. Tie the next hypothesis or stopping decision to actual observations and link follow-up reports when they exist.
