# Run 145: Run 138's upload with SCALAR_LR x0.5 (blind package)

## Idea

Import the server-prepared experiment and preserve its source, packages and reported results. Parent: [138-lanegains-137](../138-lanegains-137/report.md).

On date withheld the public board listed run 138's `sub-d69332f7` as the team's entry ([snapshot](../138-lanegains-137/artifacts/leaderboard-20261101-01.json)): BPB 0.718994, CORE 0.346753, composite 0.104939 (rank 4/10; −0.0080 against `sub-38a38700`). Separately, run 140's `SCALAR_LR` x0.5 on `sub-38a38700` (`sub-e2fa2e01`) gave the largest BPB gain of any single constant: −0.004468, with CORE −0.003269 (within noise).

The two changes worked on different scores: the gains-only lanes added CORE (+0.0088 against `MATRIX_LR` x0.75 alone, `sub-50f81947`), and the scalar learning rate lowered BPB. This run adds `SCALAR_LR` x0.5 to 138's frozen configuration. Both parts scored on the portal, so this is not failed-parent stacking. The collaborator asked on date withheld (~time withheld) for submissions derived from the night's results to be ready in the morning.

Expected, not measured: BPB near 0.7145 (138's 0.718994 minus about 0.0045) and CORE near 0.343 (138's minus 140's −0.0033), a composite near 0.0995 on the date withheld fit. Run 143 (`sub-3f3a20d1`, the LR pair without the lanes) and its local replay `full-14400-lrpair-01` measure whether the scalar gain survives next to `MATRIX_LR` x0.75.

## Hypothesis

The original hypothesis, declared criteria, compliance and CPU evidence are retained below. This handoff authorizes no execution or submission.

## Changes

### Implementation

- [train.py](train.py) is `train_lanes4.py` `14971a54`, as in run 138. [inference.py](inference.py) is run 103's.
- [package_145.py](support/package_145.py) is run 138's builder with `R119_SCALAR_LR_MULT=0.5` added to the frozen table. In lanes4 that read scales `SCALAR_LR` (0.25 → 0.125), as in the d22x configuration.

### Package

[submission-20261101-03.zip](artifacts/submission-20261101-03.zip) (201,924 bytes, sha256 `29f20c15…`), train.py `c62a0f7b…`, [receipt](artifacts/queue-package-20261101-03.json). Prepared, not submitted.

Decision rule: against `sub-d69332f7`'s portal BPB, ≥ 0.0008 lower is positive, ≥ 0.0008 higher is negative, anything between is inconclusive. A CORE change below ~0.012 is within single-run noise. The board composite decides whether it replaces the team entry.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

No completed local device attempt was recovered for this experiment. Official results, if present in the receipts below, are shown separately by the graph. Reported portal observations retain their original provenance; this handoff did not access the portal.

No official submission receipt exists; this is preparation only.

## Analysis

### CPU validation

[check_145.py](support/check_145.py) ([receipt](artifacts/local-checks-submission-20261101-03.json)), all passed:

**Check:**

- **source** — Result: train.py is lanes4 `14971a54`; inference.py is run 103's
- **base** — Result: under maxcore-04's switches, lanes4's batches equal v16's for 60 batches; all 227 shared constants equal
- **gains** — Result: the nine gains-only switches change 56 of 60 batches
- **parity** — Result: the package under contradicting values of every frozen switch gives the same 60 batches as lanes4 under `ENV`
- **constants** — Result: `MATRIX_LR` 0.04375 x 0.75, `SCALAR_LR` 0.125, `DEPTH` 19, the gains-only lane values, memory hashing and speed switches off
- **diff** — Result: only the frozen table and 98 redirected reads
- **vs138** — Result: against 138's uploaded train.py (`1c9a5bd4`), the only changed line is the frozen table (with its tag), and its table is 138's plus `SCALAR_LR_MULT: 0.5`
- **loader** — Result: 0.12 s per 16 x 1,024 batch on one rank

The first check run ([receipt](artifacts/local-checks-submission-20261101-03-attempt1-failed.json)) failed only the new vs138 check, which expected the tag on its own line. It shares the table's line. The check now parses both tables and requires that exactly the one key was added. The package is unchanged.

The lane switches equal run 138's, so 138's first-365-shard audit ([result](../138-lanegains-137/artifacts/audit-first-shards-20261031-01.json)) covers this stream: a learning rate does not change the batches.

### Limitations

- Blind. The scalar change and the lanes have not run together. The lanes4 19-block device path ran officially only in `sub-d69332f7`.
- If 143 (`sub-3f3a20d1`) shows that the scalar gain does not survive next to `MATRIX_LR` x0.75, this package's expected gain shrinks accordingly.
- Model, checkpoint and inference are run 103's; run 103's four-hour checkpoint stands in for scorer compatibility, scoring time and stored data, as for `sub-d69332f7`.

### Rules compliance

The training text is permitted-shard text with fixed labels, reordered and filtered, as in run 138. No generated answers and no CORE content. The model, trained parameters and the 1 GiB stored-data receipt are run 103's. Hyperparameters were chosen by experiment (portal scores of our own uploads).

[Verified transfer](artifacts/source-transfer-20261101-01.json), [immutable source/evidence archive](artifacts/repository-evidence-20261101-01.json), [import analysis](artifacts/import-analysis-20261101-01.json), [original server report](artifacts/server-report-20261101-01.md). Sources and packages were preserved byte-for-byte. Checkpoints remain on the server by the user's order. Imported CPU receipts describe prior checks, not newly performed device verification.

## Conclusion

**Ledger decision:** `pending`.

Results-only handoff. No local KEEP, baseline promotion or queued job is implied.

## Next Ideas

Use the retained declared criteria and measured results for the next decision. New training or submissions require their own authority.
