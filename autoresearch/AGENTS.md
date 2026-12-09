# Phase 2 research rules

## Experiment structure

- One canonical `runs/<id>/` directory and one ledger/dashboard entry per experiment. Keep source, inference, report, support and artifacts together.
- Experiment numbers are sequential and shared by every session (ours and the collaborator's). Take the lowest unused number above the highest existing `runs/<id>` and ledger id; check `ls autoresearch/runs`, `runs.jsonl` and `$COORDINATION_FILE` first, and announce the number you take there before creating the directory. Do not skip or reuse a number, and do not take a later number while an earlier one is reserved: a queued idea that holds a number runs under it or is explicitly released in the coordination file first. Never rename a run that is executing or recorded.
- Fix that experiment in place. Use unique `out/<stage>/<attempt>/` identities and source hashes; never overwrite outputs or create repair experiments, nested attempt trees, separate preparation folders or live aliases.
- Keep checks in the matching `support/`. Do not add files at the `autoresearch/` root, including tests, receipt verifiers or migration/alias registries.
- `runs.jsonl` owns measurements and decisions. Generated graph/metrics are derived. Preserve prior measurements in `attempt_history` and source snapshots unless the user explicitly requests deletion.
- Keep progress and results out of this file, Put experiment evidence in its report/artifacts and durable decisions in run reports. The campaign queue is [research-queue.json](runs/00-baseline/artifacts/research-queue.json).
- Preserve unrelated edits, especially `graph/layout.json`; never stage or transfer another user's layout changes.

## Fixed constraints

- Do not modify `prepare.py`, tokenizer, dataset/splits, data pipeline, trusted evaluators or scoring functions.
- Train from fresh initialization with seed42 on provided training data only. No pretrained weights, held-out training, answer shortcuts or hidden adaptation.
- Before every training run, verify the mounted corpus and all 6,500 readable shards00000–06499. Shards06500–06542 are evaluation-only. A fixed time budget does not imply every training shard is consumed.
- Use the full 64-rank `trn2.48xlarge` allocation. Set runtime LNC2 and compiler `--logical-nc-config=2` consistently. Never overlap or preempt device jobs.
- Never loosen numerical checks after observing failures. Preserve actual failed evidence and distinguish CPU checks from native device proof.
- Do not install packages, wipe caches, reboot, store credentials or weaken access controls. Notify the user only when human login is required.

## Run protocol

- Predeclare mechanism, exact selected parent/source hashes, topology, seed, data order, budget, schedule, numerical bounds, cost and decision criterion before execution.
- Budgets are600s for equivalent implementation changes,1800s for learning/architecture/precision changes, and14400s for full validation. Do not shorten work or reduce model/corpus/topology to obtain a pass.
- Call `prepare.record_step_boundary(step)` exactly once per completed optimizer update. The first five updates have the official startup allowance, capped at1800s; excess compilation and subsequent work are charged.
- Charge index construction, calibration, serialization and finalization to the selected budget. Preserve the declared schedule horizon when reserving finalization time.
- Every produced checkpoint requires both pinned public BPB and full22-task CORE evaluation at sequence length1024. Missing scores remain null and incomplete; retain checkpoints for an authorized evaluation retry.
- Inference must be causal, stateless, batch-independent, state-preserving and expose the official worker contract. Register parameters/buffers and return full32768-token logits. No hidden work in `load_for_eval()`.
- Submissions score in fp32 (the evaluation protocol), for inference only: training stays bf16 and its arithmetic is unchanged. A submitted source freezes fp32 as a constant that only `load_for_eval` and the scoring forward read (every activation, matmul and the logits in fp32, no environment switch; the training `main` must keep `COMPUTE_DTYPE` bf16, and 57's `compute_dtype_for` change does not satisfy that because training calls it too), and is checked against the CORE time limit and the official worker contract before submission. Measured on the 46 checkpoint ([57](runs/57-inference-precision/report.md)): CORE +0.00097, BPB −0.00003, CORE time 613 s of 3600 s. Do not choose a softcap, temperature or other constant by looking at CORE results.
- Preserve the checkpoint payload contract and fixed1GiB non-parameter allowance. Sidecars must not bypass the allowance.
- **Official rules clarification (AWS; [full text and application](../docs/official-rules-clarification.md)), binding on every run and submission:**
  - Eligible trained parameters start without training-data information and change only through gradients of the model's own output loss backpropagated through the model, inside the timed run. CPU/row-wise updates and full-size first steps are allowed; eligible size is unlimited. Count/statistic-initialized tensors remain stored data even after gradients; tables trained only on their own predictions are stored data too. Registration as `nn.Parameter` is not sufficient.
  - Report checkpoint bytes minus eligible trained-parameter bytes separately; it must be at most `1 << 30`, including stored tensors, buffers, metadata and overhead. `prepare.checkpoint_size_report()` alone does not establish eligibility.
  - AWS confirmed run 80's 206 GB saved count tables are non-compliant. Discarded host-memory count scratch is allowed; saved count-derived structures count toward the 1 GiB. Gradient-trained rows indexed by counts are unlimited only when their own initialization and updates meet the trained-parameter definition.
  - Only shards00000–06499 may be used for any timed work, including fitting and held-out estimates. Training text must come from these shards; filtering, reordering, repetition, truncation, masking and fixed labels/separators are allowed. Generated exercises, computed answers and other authored training text are forbidden external data.
  - CORE content (examples, prompts, answers and derivatives) must never enter training data. CORE scores on our own models may be used to choose designs; the earlier blanket ban on CORE-informed design selection is superseded.
  - Fitting inside the timed budget, including after the final optimizer step, is allowed on permitted data. No fitted values from outside the run may be loaded or embedded; experiment-selected hyperparameters are allowed. Charge fitting and finalization to the budget.
- Every plan has a compliance section: initialization/update provenance and eligible bytes for each large tensor, remaining checkpoint bytes, fitted-value timing/shards, hyperparameter provenance and training-text sources. A run without it is not prepared; a run above the stored-data allowance is not submitted.
- CORE limit is3600s. Use the unchanged evaluator and [pinned bundle](core-bundle.json). Keep distributed worker thread limits separate from single-process public evaluation defaults.
- Select a new parent only when its declared BPB/CORE criterion, unchanged validation and checksum/UI handoff pass. Re-render later candidates against that exact source; never stack failed candidates. Probes remain provisional; fresh14400s and confirmed joint scoring are required for KEEP.
- No automatic full-run queue, push or submission.

## Local run handoff

Unless the user explicitly orders deletion, export every stopped attempt's source/support/records/outputs/checkpoints/required sidecars to its matching local run. Copy the driver log before export.

Use the existing `00-baseline/support/export_control.py` and `receive_via_ssm.py`; verify every file size/SHA, preserve immutable originals/conflicts and clean up only owned HTTP servers/tunnels. Record measurements once against the actual attempt and budget after both scorers complete. Refresh and validate the graph, inspect the local UI and loaded figures, then commit only scoped changes.

Run `make lint`, `make check` and `make autoresearch-check`, plus relevant per-run checks. Report performed checks and unmeasured hardware evidence honestly.

## Current baseline

The working baseline is **run 154, F5S-safe** (`154-stack-153`), the latest
recorded successful official entry, `sub-5ca7a442`: **BPB 0.6999219493 / CORE
0.3554522540**. Use its frozen `submission-f5ssafe-20261104-01` package for
source ancestry and reproduction. The canonical run 154 trainer preserves the
earlier F5S variant; the frozen F5S-safe package is the selected recipe.

| Setting | Selected working recipe |
| --- | --- |
| Run | `154-stack-153` |
| Variant | `F5S-safe` |
| Source | `runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/train.py` |
| Inference | `runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/inference.py` |
| Seed | `42` |
| Target server | `trn2.48xlarge` |

The selected frozen trainer is retained byte-for-byte; its SHA256 is
`aa41568067c7c7185c28245999d62025a1a94d84fff4c1076159f116f485045f`.
[Official result](runs/154-stack-153/artifacts/official-public-result-20261105.json),
[package/submission association](runs/154-stack-153/artifacts/official-submission-20261104-f5ssafe-01.json),
[package review](runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/checks/review.md).
The public response verifies ID and scores; uploaded-byte association remains
user-reported, and this exact package has no separate local four-hour score pair.

The best completed canonical local quality reference is
[run 153 F5](runs/153-qapack-152/report.md): BPB **0.6962517893** / CORE
**0.3617537295** from its complete four-hour attempt and both pinned scorers.
Its original official upload failed checkpoint finalization. Recovered run 156
variants improve BPB alone but do not establish a better combined baseline;
runs157–159 are not validated successors. Compare future work against the
selected F5S-safe recipe and keep local and official results separately attributed.
This documentation update authorizes no execution, queue, push or submission.

## Reference baseline

| Setting | Value |
| --- | --- |
| Run | `00-baseline` |
| Source | `runs/00-baseline/train.py` |
| Inference | `runs/00-baseline/inference.py` |
| Seed | `42` |
| Target server | `trn2.48xlarge` |

Run 00 is the original reference for the historical ledger, graph ancestry root,
CPU fixtures and baseline utility scripts. Its identity and measurements remain
preserved. Runs31 and33 were historical validated/probe parents, and run87 was a
later historical working parent; they are superseded by F5S-safe for new recipe
comparisons. The graph's structural `baseline` field continues to identify
run 00; the current working recipe is specified above.

## Current server environment

Configure your own hardware using the [environment and access guide](../docs/instance-access.md).
Run reports and environment receipts describe measured configurations; they do not
establish a currently available server.

## Public leaderboard

See the [official leaderboard UI and API](README.md#official-leaderboard).
