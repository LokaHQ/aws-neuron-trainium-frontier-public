# Run 159: F5safe, t2x and gstack submission packages

## Idea

Retain the three server-prepared four-hour upload candidates in one canonical experiment. The primary source here is the exact f5safe attempt-02 package; t2x and gstack remain separate frozen packages with their own manifests. No upload was performed by this handoff.

## Hypothesis

The f5safe package prioritizes the existing recipe and corrected rolling save. The t2x variant doubles learned-table capacity; gstack adds layer growth. Their expected benefits, timing tradeoffs and prior evidence are retained in the original server report. These exact packages have CPU evidence, without exact-package device scores.

## Changes

All server files were received without modifying their bytes. Package attempt 01 is retained as historical failed build evidence. Latest attempt 02 packages contain the following ZIPs and extracted upload files:

- [f5safe.zip](artifacts/submission-f5safe-20261105-02/f5safe.zip), [train.py](artifacts/submission-f5safe-20261105-02/train.py), [inference.py](artifacts/submission-f5safe-20261105-02/inference.py).
- [t2x.zip](artifacts/submission-t2x-20261105-02/t2x.zip), [train.py](artifacts/submission-t2x-20261105-02/train.py), [inference.py](artifacts/submission-t2x-20261105-02/inference.py).
- [gstack.zip](artifacts/submission-gstack-20261105-02/gstack.zip), [train.py](artifacts/submission-gstack-20261105-02/train.py), [inference.py](artifacts/submission-gstack-20261105-02/inference.py).

The original [server report](artifacts/server-report-20261105.md) preserves the full variant matrix, CPU gate observations, attempt history and disk-speed schedule estimates. Run 158's failed layouts were excluded by the server builder.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

All 53 original run files passed local size/SHA256 verification. ZIP CRCs pass; each archive contains exactly train.py and inference.py, byte-identical to its extracted package. Local ZIP SHA256 values match the original report: f5safe 1d41b802038da285ad9affd1190ff0ea1c8ad6d6ed8876c90059197eabcbc9d1; t2x 711529c89ae909eea83dfdeff2af170016ee9bf4307ec2f2395b45cc2cef6156; gstack 79e3e2bc3078bdffe02a66be9f3a852f743108df59bcfa9c4afc80aae61bdcac. No measured BPB/CORE is assigned to these packages.

## Analysis

[Complete handoff audit](artifacts/handoff-audit-20261105.json), [compressed inventory manifest](artifacts/server-inventory-package-20261105.json), [launch command](artifacts/launch-command.txt), [local package checks](artifacts/local-package-integrity-20261105.json). Reproduce full local checksum coverage with `.venv/bin/python autoresearch/runs/159-queue3-154/support/verify_handoff.py`.

[Transfer receipt](artifacts/source-transfer-20261105-159-first.json), [immutable server archive](artifacts/repository-evidence-20261105-159-first.json), [original server report](artifacts/server-report-20261105.md). Imported CPU logs describe earlier server checks. Local verification establishes file integrity, syntax and package structure, not native performance or successful four-hour execution. Existing checkpoints remain on the server under the prior checkpoint exclusion.

## Conclusion

**Ledger decision:** `pending`.

All three latest submission packages are available locally. This retrieval performs no training, queueing, submission or push.

## Next Ideas

Use the frozen attempt-02 files for any separately authorized upload. Assess official results against the exact package hash and retain all variant provenance.
