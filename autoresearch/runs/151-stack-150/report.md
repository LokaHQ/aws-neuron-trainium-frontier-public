# Run 151: Speed stack and format anneal, submission package import

## Idea

Import the prepared server package on the user's date withheld order and submit the recommended `151-nm` candidate. Source ancestry is run 150 FM3, with additional speed changes and format annealing. The [original server report](artifacts/server-report-20261102-01.md) preserves its full rationale and failed alternatives.

## Hypothesis

More updates within four hours and late format annealing may improve joint BPB/CORE. The selected package removes MIX_KEEP to reduce HBM to the level observed on successful official entries. This is a combined, provisional candidate; a four-hour score is required to assess it.

## Changes

Canonical source and all prepared packages retain their server bytes. Submit only [151-nm.zip](artifacts/submission-151-nm-20261102-01/151-nm.zip), containing [train.py](artifacts/submission-151-nm-20261102-01/train.py) and [inference.py](artifacts/submission-151-nm-20261102-01/inference.py). The [manifest](artifacts/submission-151-nm-20261102-01/manifest.json) pins source, environment and upload hashes. Full 64 ranks/LNC2, fresh seed42, bf16 training, fp32 inference, 1024 sequence length and all 6500 permitted shards are retained. The [launch command](artifacts/submission-151-nm-20261102-01/launch-command.txt) uses the package's frozen four-hour defaults.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

### Recovered execution evidence

Recovered 5 terminal/status snapshots with exact source variants and raw outputs. [Import analysis](artifacts/import-analysis-20261105.json) preserves every observed status, scorer result and source identity. These are server measurements, not new local executions. Existing canonical preparation/upload sources and selected budget slots are retained; measurements of a different package are not assigned to them. Earlier preparation-only statements below describe the historical local state.

- `pkgcheck-1200-151-nm-1200-20261102-01-01`: BPB 0.8241083028812192; CORE 0.20708681235260773; controller phase `complete-core-deferred`, exit 0.
- `pkgcheck-1800-151-final-probe-20261102-01-01`: BPB 0.7972704788373818; CORE None; controller phase `complete-core-deferred`, exit 0.
- `probe-1800-151p-01`: BPB 0.7982548821711644; CORE 0.23701088781174073; controller phase `complete`, exit 0.
- `probe-1800-151p-sc5-01`: BPB 0.8007049429270743; CORE 0.2320827877297223; controller phase `complete-core-deferred`, exit 0.

The source probe's [summary](artifacts/probe-summary-20261102-01.json) records BPB 0.798254882 / CORE 0.237010888. Its [raw CORE output](artifacts/attempts/probe-1800-151p-01/core.json) differs slightly from the server report's rounded CORE claim; raw evidence takes precedence. This source probe includes MIX_KEEP and is distinct from the selected upload. The package device test used a 1200s copy with two reserve/build-point overrides; training, store export, checkpoint save and public BPB completed. Its CORE evaluation was still active at initial export. No four-hour result for this exact package is claimed.

## Analysis

The [transfer receipt](artifacts/submission-import-20261102-01-transfer.json) verifies 328 server files, preserving immutable source/record snapshots. Submission packages, support and small evidence are local; approximately 210.7GB checkpoints and large sidecars remain on the server, exceeding available local space. This is a package import, not a completed checkpoint handoff. The [CPU verification](artifacts/submission-151-nm-20261102-01/checks/local-verification.json) passes 445 primitive configuration comparisons, official static checks and active-store/FP8-host fp32 inference causality, batch independence and state preservation. CPU checks execute no NKI kernels.

## Conclusion

**Ledger decision:** `pending`.

INCONCLUSIVE. Neither file input was populated. No submission ID exists. Commit/push are deferred to preserve the user's requested submission-first order. No local device job was launched or queued.

## Next Ideas

Complete the two file selections in the open submission form, submit once, record the official receipt, then commit/push the scoped package and records. Do not submit the older MIX_KEEP variants. Keep checkpoints and all server evidence.
