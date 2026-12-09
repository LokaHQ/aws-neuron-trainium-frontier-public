# Run 63: Run 62 with content-based document selection

## Idea

[62-data-select](../62-data-select/report.md) selects training documents mostly by length: it drops documents under 100 words and half of those under 250 (33% of documents, but only 9% of words), and its textbook repeat fires on about 0.5% of documents. Official BPB is measured on unfiltered held-out shards that still contain short documents, so a length cut moves the training mix away from what BPB measures without targeting quality.

A profile of 20,480 training documents from four ranks of the full corpus ([plan](artifacts/experiment-plan.json)) showed that ClimbMix is already clean: Gopher-style junk rules flag 5.3% of documents but only 1.7% of words, and there are no exact duplicates. The remaining lever is the mix: explanatory language appears in a quarter of documents. 63 keeps 62's code and loader and replaces only the selection rule. Design chosen by the collaborator on date withheld.

## Hypothesis

Moving the mix toward explanatory text raises CORE, which counts about 1.4 times BPB on the current composite fit, while keeping short documents as a class preserves official BPB better than 62.

## Changes

- Junk is skipped: under 50 words, mean word length outside 3-10, under 80% of words containing a letter, fewer than 2 English stop words, over 30% of lines ending in an ellipsis, or over 30% duplicated lines.
- Every other document gets a score: distinct explanatory cues (for example, "is defined as", "because", "students", "equation"...) minus distinct commercial cues ("buy", "free shipping", "subscribe", "cookies"...). Score 1 or more is always kept; score 0 is kept for a fixed 75% (first BLAKE2b byte of the text below 192); a negative score for a fixed 50% (below 128).
- No length cut beyond the junk rule and no repeats. Model, optimizer, schedule, loader, inference and launch are 62's.
- [CPU checks](artifacts/local-checks.json) on a 20,480-document sample from the mounted full-corpus cache: 85.0% of documents and 91.8% of words kept, deterministic, no repeats. A literal-key prefilter gave scores identical to a plain search of every pattern in the sampled check and cuts selection to 0.072 s per 128 documents; the loader produces a 16 x 1024 batch in 0.056 s against a 0.74 s step. `prepare.py check` passes with 46's launch command.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Latest [date withheld official observation](artifacts/official-result-20261017-01.json): **sub-f7d027c2 SCORED**, BPB **0.734008430**, CORE **0.275952568**. Both metrics are worse than the original run62 submission (BPB0.731585909 / CORE0.289873385). These are official held-out scores; local budget measurements and checkpoint-handoff status are unchanged.

Official submission `sub-f7d027c2` maps to this run in the [colleague-confirmed submission map](../62-data-select/artifacts/official-submission-mapping-20261016.json), supplied by the user on date withheld. Its reported date withheld platform status was **QUEUED**; this is a status snapshot, separate from local training/evaluation results. Submitted source bytes were not independently downloaded; the mapping provenance is the colleague’s report.

No local device-training result is recorded. The colleague confirms official code submission `sub-f7d027c2`, queued in the supplied snapshot.

## Analysis

The latest verified server snapshot contains the final source, server report, plan, completed CPU check result and server ledger. The earlier preparation snapshot and its [local verification](artifacts/pull63-20261016-01-verification.json) remain preserved. Earlier source/report/helper bytes and the provisional local ledger row were retained before reconciliation.

The selected training SHA256 is `b705b8de5681310d63942383291ccf79f4cba31d3ef29abd16ce12a5c36de000`. The CPU result pins this exact source and reports 20,480 sampled documents across ranks0/17/33/50; 85.04% of documents and91.84% of words retained; deterministic selection; no repeats; and120 loader batches checked. These are server CPU observations, not a full-corpus scan or device-training evidence. Local static/project checks are separate from those retrieved measurements.

The imported plan retains stale inherited fields: `parent_provenance` refers to an earlier43/44 lineage, averaging half-life says0.02 although63 inherits62's actual0.05 default, and the original launch deadline is earlier than this candidate's creation. Its current `control`, source hashes and intended differences identify62. These fields are preserved as received, not used to authorize a launch. The original server ledger's `created_at_source` also names date withheld; the local row uses its actual date withheld predeclaration timestamp. That preparation import did not verify an official submission or local training result; the later colleague-supplied mapping above identifies the official submission independently.

The date withheld Mac handoff preserves 12 checksum-verified server files from commit `5cc265cc62e3`. This imports prepared sources and records, without launching training or assigning measured scores. Existing local report/evidence conflicts remain preserved; original server bytes are in the receipt’s immutable snapshot paths.

## Conclusion

**Ledger decision:** `pending`.

Preparation and CPU checks are recorded locally. Official submission `sub-f7d027c2` is mapped from the colleague’s report and is now SCORED, worse than original run62 on both metrics. Local training, BPB and CORE remain unmeasured; this mapping work launched or submitted nothing.

## Next Ideas

Pending evidence.
