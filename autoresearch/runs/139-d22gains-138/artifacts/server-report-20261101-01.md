# The d22x model with the gains-only lanes (blind package)

## Idea

Run 119's `full-14400-d22x-04-01` is the best four-hour BPB measured: 0.715719, against maxcore-04's 0.718506 (−0.0028). It runs 22 x 1536 blocks, xor memory hashing over spans of 7, `MATRIX_LR` x0.75, scalar LR x0.5, and the other session's HBM and speed switches (16,720 updates at 0.850 s). Its CORE was 0.334010, 0.0098 below maxcore-04. Its losses came on BoolQ (−0.195), CoQA (−0.136) and CS-algorithms (−0.067), the tasks whose layouts d22x changed (yes/no sessions, convqa, the `BVALID_MIX` family). Its other layout changes gained: LSAT +0.098, Dyck +0.086, CSQA +0.073, SQuAD +0.018.

On date withheld the collaborator ordered ("Go along with everything!") the blind upload of d22x's model with the gains-only lane line instead of d22x's lanes. The gains-only line is the other session's `xolt_probe.sh`, and its lane switches equal run 138's (maxcore-04 + the nine gains-only switches, `sub-d69332f7`). The package is that probe's configuration without `R119_XOLT`.

Expected, not measured: d22x's BPB (official ~0.717 at maxcore-04's local-to-official gap) with CORE nearer maxcore-04's (~0.34). That would give a composite near 0.104 on the date withheld board fit, against `sub-38a38700`'s 0.112922.

## Source

- train.py (`train.py`; local artifact) is `train_lanes4.py` `14971a54`, as in run 138. inference.py (`inference.py`; local artifact) is run 103's; it loads train.py's `load_for_eval`, so the frozen table also governs scoring.
- package_139.py (`support/package_139.py`; local artifact) freezes every `R119_*` read to `ENV`: `xolt_probe.sh`'s common and D22X lines, with `R119_MASK` empty and no XOLT.

## Checks (CPU only)

check_139.py (`support/check_139.py`; local artifact) (receipt (`artifacts/local-checks-submission-20261031-02.json`; local artifact)), all passed:

| Check | Result |
|---|---|
| source | train.py is lanes4 `14971a54`; d22x's source is lanes12 `b5f4f60b`; inference.py is run 103's |
| provenance | `ENV` equals `xolt_probe.sh`'s common + D22X lines without XOLT (53 switches); `D22X_ENV` equals `d22x_full.sh`'s line |
| base | under d22x's switches, lanes4's batches equal lanes12's for 60 batches; all 305 shared constants equal; lanes4 adds 12 lane constants, off by default |
| parity | the package under contradicting values of every frozen switch, with d22x's dropped lane switches set on, gives the same 60 batches as lanes4 under `ENV` |
| constants | `DEPTH` 22, `MATRIX_LR` 0.04375 x 0.75, `SCALAR_LR` 0.125, xor hashing over spans, HBM and speed switches on; the gains-only lane values; d22x's `CAUSAL`, `REPEAT_WIDE`, `ANS_LOWERFIRST`, `BVALID_MIX`, yes/no sessions, convqa and mcspan off |
| diff | only the frozen table and 98 redirected reads |
| loader | 0.193 s per 16 x 1,024 batch on one rank (step ~0.85 s) |

The lane switches are identical to run 138's, so run 138's first-365-shard audit (result (`../138-lanegains-137/artifacts/audit-first-shards-20261031-01.json`; local artifact)) covers this stream: training shards only, re-laid share 6.42%, and the same 10 encyclopedic qa2 13-gram overlaps as maxcore-04's audit.

Stored data (receipt (`artifacts/stored-data-full-14400-d22x-04-01.json`; local artifact), from `00-baseline/support/stored_data_check_2026_10_24.py` on d22x's final.pt):

| Item | Bytes |
|---|---|
| file | 72,205,262,501 |
| parameters | 72,205,082,132 |
| buffer: `hostmem_canon_ids` (int32, from the tokenizer only) | 131,072 |
| other | 49,297 |
| non-parameter total (allowance 1,073,741,824) | 180,369 (fits) |

d22x's CORE took 775 s of the 3,600 s limit.

## Package

submission-20261031-02.zip (`artifacts/submission-20261031-02.zip`; local artifact) (202,021 bytes, sha256 `0e9dcc61…`), train.py `10602de4…`, receipt (`artifacts/queue-package-20261031-02.json`; local artifact). The collaborator submitted it on date withheld as `sub-e08c10aa` (record (`artifacts/official-submission-20261031-02.json`; local artifact)). The official run failed on the platform's side (`INFRA_NEURON_DRIVER`: the Neuron runtime could not start), before any training; see [Official result](#official-result).

Decision rule: board composite against `sub-38a38700` (and against `sub-d69332f7` once scored); lower is positive.

## Limitations

- Blind. This exact configuration has run on the device only with XOLT added (the `probe-1800-xolt4g-*` probes). Its model ran four hours in d22x, on lanes12, and lanes4 ran the same model in `probe-1800-d22z-04-02` (BPB 0.809267, CORE 0.2409, rc 0).
- The CORE recovery on BoolQ, CoQA and CS-algorithms is assumed, not measured.
- 22 blocks make about 10% fewer updates than maxcore-04 at the same budget (16,720 against 18,518).

## Compliance

The training text is permitted-shard text with fixed labels, reordered and filtered, as in run 138: no generated answers and no CORE content. Memory rows are gradient-trained parameters as in run 103. The one buffer is the tokenizer-derived canonical id table (128 KB), counted as stored data. Hyperparameters were chosen by experiment.

## Official result

Reported by the collaborator on date withheld from the portal (record (`artifacts/official-submission-20261031-02.json`; local artifact)): `sub-e08c10aa` failed with `INFRA_NEURON_DRIVER: The Neuron runtime could not start: Failed to initialize Neuron Runtime`.

The Neuron runtime failed to initialize on the scoring host, so the run stopped before training. The error is the platform's infrastructure class (`INFRA_*`), not a training failure (`USER_TRAINING_CRASHED`, as for `sub-dfabca33`). No BPB or CORE exists, and the failure says nothing about the package. The collaborator resubmitted the same archive (sha256 `0e9dcc61…`, re-verified) on date withheld as `sub-82c029db` (record (`artifacts/official-submission-20261031-02-retry1.json`; local artifact)); official result pending.
