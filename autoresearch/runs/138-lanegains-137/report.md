# Run 138: Maxcore-04 with matrix LR x0.75 and the gains-only lane switches (blind package)

## Idea

Import the server-prepared experiment and preserve its source, packages and reported results. Parent: [137-optstack-119](../137-optstack-119/report.md).

On date withheld the collaborator ordered ("yes, build that package") a blind upload that combines what has scored on top of the maxcore-04 configuration (run 119's `sub-38a38700`, official BPB 0.720008, CORE 0.341636, the team's board entry, rank 4/10, [board](../119-autodata-103/artifacts/leaderboard-20261031-01.json)):

- Run 137's `MATRIX_LR` x0.75 (`sub-50f81947`: official BPB 0.718530, −0.0015 against `sub-38a38700`; CORE −0.0037, within noise). Run 137's second arm, which also halved the weight decay, crashed on the official run with a NaN loss, so weight decay stays at 0.0299.
- The nine lane switches of the other session's gains-only line (`/mnt/frontier-data/autodata-analysis/xolt_probe.sh`), chosen there from the per-task CORE of its 22-block lanes probes and of `full-14400-d22x-04-01`. They are: `ANS_CASE=2` (lower-case only; it fixes maxcore-04's capitalised "The" in 154 SQuAD answers), `ANS_SPAN=2`, `ANS_SPAN_KEEP=112`, `ANS_TRIM`, `ANS_STOP` (SQuAD +0.035 on both lanes probes), `BRACKET_NEST` (Dyck +0.086 at four hours), and `MC_LETTERSESS`, `MC_ALLROT`, `MC_LETTER_IID` (CSQA +0.073 at four hours).
- The d22x switches behind its losses stay off: yes/no sessions (BoolQ −0.195), the convqa lane (CoQA −0.136), the `BVALID_MIX` family (CS-algorithms −0.067), mcspan (its 13-gram audit is open), `CAUSAL`, `REPEAT_WIDE` and `ANS_LOWERFIRST`.

The model is maxcore-04's 19 x 1536, with no memory hashing, depth-22 plan, HBM or speed switches, so the checkpoint, inference and stored data are run 103's.

## Hypothesis

The original hypothesis, declared criteria, compliance and CPU evidence are retained below. This handoff authorizes no execution or submission.

### Acceptance criteria

Decision rule (against `sub-38a38700`): board composite lower is positive. The BPB part is judged with the ±0.0008 rule; a CORE change below ~0.012 is within single-run noise.

## Changes

### Implementation

- [train.py](train.py) is `train_lanes4.py` `14971a54` (the other session's current lanes source; every addition since v16 is default-off). [inference.py](inference.py) is run 103's (`8f310afc`).
- [package_138.py](support/package_138.py) freezes every `R119_*` read to one constant table (`ENV`: `package_119.MAXCORE04_ENV`, the nine switches, `R119_MATRIX_LR_MULT=0.75`) with run 119's `freeze_reads`, checks prepare's submission rule with the launch command, and writes the zip and receipt.

### Package

[submission-20261031-01.zip](artifacts/submission-20261031-01.zip) (201,908 bytes, sha256 `3a2b12b7…`), train.py `1c9a5bd4…`, [receipt](artifacts/queue-package-20261031-01.json). The collaborator submitted it on date withheld as `sub-d69332f7` ([record](artifacts/official-submission-20261031-01.json)). Official result: BPB 0.718994, CORE 0.346753 (see [Official result](#official-result)).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

### Official result

Read from the public leaderboard API on date withheld, where it replaced `sub-38a38700` as the team's entry ([snapshot](artifacts/leaderboard-20261101-01.json), lastUpdated time withheld; board rank 4/10, composite 0.104939); the collaborator has not yet confirmed it from the portal ([record](artifacts/official-submission-20261031-01.json)):

- **`sub-d69332f7` (this run)** — BPB: 0.718994; CORE: 0.346753; Composite (date withheld fit): 0.104939
- **`sub-38a38700` (reference)** — BPB: 0.720008; CORE: 0.341636; Composite (date withheld fit): 0.112922
- **difference** — BPB: -0.001014; CORE: +0.005116; Composite (date withheld fit): -0.007983

BPB verdict under the predeclared rule: **positive**. Board composite: better than the reference (-0.0080; lower is better). The CORE difference is within single-run noise (~0.012).

Against run 137's `sub-50f81947` (`MATRIX_LR` x0.75 alone on the same base: BPB 0.718530, CORE 0.337959), the gains-only lanes' own effect is BPB +0.000464 (inconclusive) and CORE +0.008794 (just inside single-run noise, in the predicted direction). This entry is the new base for stacking.

No completed local device attempt was recovered for this experiment. Official results, if present in the receipts below, are shown separately by the graph. Reported portal observations retain their original provenance; this handoff did not access the portal.

- [official-submission-20261031-01.json](artifacts/official-submission-20261031-01.json)

## Analysis

### CPU validation

[check_138.py](support/check_138.py) ([receipt](artifacts/local-checks-submission-20261031-01.json)), all passed:

**Check:**

- **source** — Result: train.py is lanes4 `14971a54`; inference.py is run 103's
- **base** — Result: under maxcore-04's switches, lanes4's batches equal v16 `7cd4167d`'s (sub-38a38700's canonical source) for 60 batches; all 227 shared constants equal; 90 new constants, off by default
- **gains** — Result: the nine switches change 56 of 60 batches
- **parity** — Result: the package under contradicting values of every frozen switch (plus `R119_MASK`, `R119_DEPTH=22` and six more) gives the same 60 batches as lanes4 under `ENV`
- **constants** — Result: `ANS_*`, `BRACKET_NEST`, `MC_*` as declared; `MATRIX_LR` 0.04375 x 0.75; `DEPTH` 19; memory hashing, HBM and speed switches off
- **diff** — Result: only the frozen table and 98 redirected reads
- **loader** — Result: 0.102 s per 16 x 1,024 batch on one rank (step ~0.79 s)

The first-365-shard audit ([audit_first_shards.py](support/audit_first_shards.py): run 119's with this train.py and 20 processes; [result](artifacts/audit-first-shards-20261031-01.json)) passed: training shards only, 1,024-token rows, lanes within caps, re-laid share 6.42% (maxcore-04: 6.4%), 128 nested bracket spans and 268 answer-span edits in 120 batches. The same 10 qa2 items share a 13-gram with the CORE bundle as in maxcore-04's audit (encyclopedic web text, no CORE question/answer pairs). The audit's document-level extractors do not run the letter-session planner, so its multiple-choice letter counts (A 75, B 111, C 58, D 39) cover only the per-document items.

### Limitations

- Blind. No device run of lanes4 at 19 blocks exists. The lane switches were measured only on the 22-block model, and the three changes have never run together.
- lanes4 contains default-off device code (memory hashing, HBM and speed kernels, the 22-block Muon plan). The CPU checks cover the data stream and the constants, not the device path. At 19 blocks the mixed-unit Muon plan is not taken, because whole-matrix chunks fit the 64 ranks.
- `MATRIX_LR` is 0.032812499999999994 (0.04375 x 0.75 in float64), against `sub-50f81947`'s literal 0.0328125; the two are equal in fp32.

### Rules compliance

The training text is permitted-shard text with fixed labels, reordered and filtered, as in `sub-38a38700`. No generated answers and no CORE content. Selection and fitting happen inside the run. The model, trained parameters and the 1 GiB stored-data receipt are run 103's.

[Verified transfer](artifacts/source-transfer-20261101-01.json), [immutable source/evidence archive](artifacts/repository-evidence-20261101-01.json), [import analysis](artifacts/import-analysis-20261101-01.json), [original server report](artifacts/server-report-20261101-01.md). Sources and packages were preserved byte-for-byte. Checkpoints remain on the server by the user's order. Imported CPU receipts describe prior checks, not newly performed device verification.

## Conclusion

**Ledger decision:** `pending`.

Results-only handoff. No local KEEP, baseline promotion or queued job is implied.

## Next Ideas

Use the retained declared criteria and measured results for the next decision. New training or submissions require their own authority.
