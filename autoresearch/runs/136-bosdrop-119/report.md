# Run 136: Dropping a quarter of the stream's BOS separators, on the maxcore02 configuration

## Idea

Plan item A15 of the experiment plan (`../../../reports/Experiment%20plan%20to%20Nov%204.md`; server reference, absent from this local snapshot) (a "strange" one-shot), on [run 119](../119-autodata-103/report.md)'s source `f0bf1ecf` (`train_v14.py`) under its maxcore02 configuration. Matched probe control: 119 `probe-1800-relaid-maxcore02-01` (2,091 updates, val BPB 0.811920, CORE 0.2246).

## Hypothesis

Declared in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): attempt `probe-1800-bosdrop025-01` (`run_probe.sh bosdrop025 0.25`), 1,800 s and both pinned scorers. Pass: val BPB ≤ 0.811120 at a similar update count and CORE ≥ 0.2146 (probe CORE can only veto); otherwise the line closes.

Compliance is unchanged from runs 103 and 119: only some of our own separators are removed; no text added, no fitted values.

## Changes

### Implementation

[support/port136.py](support/port136.py) writes `train.py` from the parent with three anchored edits and one switch. `R136_BOS_DROP=p` makes the contiguous stream packer (`_stream_rows`) leave out the BOS before a fixed, hash-chosen fraction `p` of the ordinary documents (those prepare's reader returned and `_select_documents` kept, plus their verbatim textbook and Q&A repeats). A dropped document follows the previous one with no separator, as in a plain concatenation. The choice is a BLAKE2b hash of the document's own text, independent of seed, rank and order. Re-laid layout documents always keep their BOS, and so does the stream's first document. The source refuses the switch together with `R119_INTACT` or `R97_BESTFIT` (maxcore02 uses neither). Unset, the source behaves exactly as run 119's. The probe uses `p = 0.25` (label `bosdrop025`); [support/run_probe.sh](support/run_probe.sh) sets maxcore02's R119_* switches, exactly `package_119.MAXCORE02_ENV`.

Why: the CORE evaluator cuts about 27% of prompts from the left (almost always for SQuAD, BoolQ and language identification), so those prompts lose their BOS and first few-shot examples; the public BPB scorer also cuts its BOS-joined stream into 1,024-token windows that mostly start mid-document. Models use the first token or BOS as an attention sink (Xiao et al. 2023, arXiv:2309.17453).

Effect on the loss: the training loss is a plain mean over every target; BOS targets are not excluded. Each dropped BOS removes one "predict BOS" target, and the next document's first token becomes an ordinary target predicted from the previous document's text. The BPB scorer gives BOS targets zero bytes. About 0.03% of stream tokens are removed, so a small effect is expected. Rows stay 16 × 1,024 with the one-token overlap; the stream shifts after the first dropped BOS, so batches differ from the control's from the first update.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Pending.

## Analysis

### Validation evidence

[support/check_136.py](support/check_136.py) passed on CPU through the device guard ([artifacts/local-checks.json](artifacts/local-checks.json)), with the source's own `_stream_rows`, prepare's tokenizer and reader, one rank, maxcore02:

- **Source:** the port of the parent is exact; `inference.py` is run 119's.
- **Unset:** 40 batches bit for bit the parent's (inputs, targets, epoch, compact and n-gram ids).
- **0.25:** the parent's token stream with exactly the hash-predicted BOS removed (0 mismatches), nothing else changed; ordinary documents lost 197 of 796 BOS (24.8%), layout documents 0 of 83; the first document kept its BOS; shapes and the row overlap unchanged.
- **Loader:** about 0.31 s per batch for the parent, the unset source and the probe alike, on a busy host (training step ~0.77 s).
- The runner's switches, prepare's submission check and ruff pass. No device evidence yet.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

## Conclusion

**Ledger decision:** `pending`.

Server preparation imported with original provenance; no device attempt recorded.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
