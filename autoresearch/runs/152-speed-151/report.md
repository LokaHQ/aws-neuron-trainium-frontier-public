# Run 152: Bitwise speed stack and CORE diagnostics

## Idea

Recover the complete server experiment into its matching local directory. Parent: [151-stack-150](../151-stack-150/report.md). The original [server report](artifacts/server-report-20261105.md) retains the mechanism and full chronology.

## Hypothesis

The server report preserves the original hypothesis, declared comparison rule and compliance discussion. This handoff changes no model arithmetic or execution authority.

## Changes

The canonical train.py and inference.py are copied byte-for-byte from the selected 152c upload. Original server run152 had no root entry points; all other variants retain their original paths. Sources, settings, packages, attempt outputs and prior checks are preserved with exact hashes. Existing checkpoint files and compiler scratch remain server-side under the prior exclusion.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

### Recovered execution evidence

Recovered 3 terminal/status snapshots with exact source variants and raw outputs. [Import analysis](artifacts/import-analysis-20261105.json) preserves every observed status, scorer result and source identity. These are server measurements, not new local executions. Existing canonical preparation/upload sources and selected budget slots are retained; measurements of a different package are not assigned to them. Earlier preparation-only statements below describe the historical local state.

- `pkgcheck-1800-152a-probe-20261102-01-01`: BPB 0.7981301749720695; CORE 0.2309377843770524; controller phase `complete-core-deferred`, exit 0.
- `pkgcheck-1800-152c-probe-20261102-01-01`: BPB 0.7957335706197646; CORE 0.23361942581830303; controller phase `complete-core-deferred`, exit 0.
- `pkgcheck-1800-152d-probe-20261102-01-01`: BPB 0.7956829701062152; CORE None; controller phase `complete-core-deferred`, exit 0.

Selected frozen 152c official upload source. Server probe BPB 0.795734 / CORE 0.233619; exact probe settings differ from upload. Submission sub-313ef7c0 is colleague-reported. These are recovered server observations; this import performed no training or scoring. Detailed attempt evidence is retained in out/ and the immutable archive. Budget slots remain unselected until the complete source/scorer/attempt audit; a failed criterion is not a successful controller validation.

## Analysis

[Size/SHA256 transfer receipt](artifacts/source-transfer-20261105-new-runs.json), [immutable server snapshot](artifacts/repository-evidence-20261105-new-runs.json), [original server report](artifacts/server-report-20261105.md). Canonical source provenance and executed probe variants remain distinct. Official submission observations retain their original reported provenance; no portal refresh occurred during this handoff.

## Conclusion

**Ledger decision:** `pending`.

Source and evidence recovered locally. No KEEP, parent promotion or new job is implied.

## Next Ideas

Use the original predeclared decision and exact attempt evidence to decide subsequent authorized work. Retain the server originals and historical variants.
