# Run 97: Scaled output memory and re-laid shard text

## Idea

Run 93's backbone plus scaled gradient-trained output memory and rearranged permitted shard text under fixed labels. The user ordered official submission on date withheld and explicitly waived the pending organizer confirmation about fixed labels.

## Hypothesis

More long-context output-memory rows and repeated bracket, recall, phrase and Q&A layouts could improve BPB and CORE. The requested local targets were BPB <= 0.69 and CORE >= 0.31.

## Changes

The submitted source is identical to completed `full-14400-01`: train SHA256 `0b95fb15576605ae475ec70ebb2a8b03ec9340e1bdd9e8b7016896a2caef8c2b`, inference SHA256 `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Training remains bf16 and inference uses frozen fp32. Full 64-rank LNC2 launch, seed 42, batch 16 / 1,048,576 tokens, all 6,500 permitted shards, 14,400-second budget. Output memory has 1,006,632,960 rows x 64, orders 12/16/24/32. Canonical token IDs and document masking are off. Immediate architecture parent is run 93, implementation derived from run 96; the graph records architecture parent run 93; implementation base run 96 is retained in settings.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Local full run completed with public BPB **0.7164137141** and full 22-task CORE **0.3006046458**. Public evaluation took 297.30 seconds; CORE wall time was 1,182.80 seconds, within the 3,600-second limit. Checkpoint bytes 201,777,532,880, eligible parameter bytes 200,770,854,204, remaining stored/overhead bytes 1,006,678,676, headroom 67,063,148 under the 1 GiB allowance. Eligibility follows independent initialization and output-loss gradients; count scratch is discarded, and saved tags count as stored data.

Official **sub-9b081824** accepted at **time withheld local time on date withheld**, pipeline triggered, then **UPLOAD_PENDING → REVIEWING → QUEUED**. Automated review passed; organizer execution and official scores remain pending. Both uploaded files match measured source hashes. No additional local device execution.

Evidence:

- [Experiment plan](artifacts/experiment-plan.json)
- [Original local checks](artifacts/local-checks.json)
- [Checksum-verified full-run evidence](artifacts/full-14400-01-evidence-20261024.json)
- [Prepared upload and CPU contract checks](artifacts/official-20261024-01.json)
- [Upload package](artifacts/submission-20261024-01.zip)
- [Official receipt](artifacts/official-submission-20261024-01.json)
- Submission confirmation
- Queued status
- [Public leaderboard snapshot](artifacts/leaderboard-20261024-01.json)

### Official failure and retry

First submission **sub-9b081824** is **FAILED**, `USER_TRAINING_CRASHED`: rank 0 exited -7, SIGBUS, with no Python traceback. This identifies the terminating signal; infrastructure or shared-memory exhaustion is not established by the portal. The user requested an identical retry, suspecting organizer infrastructure. **sub-2811e48b**, submitted **time withheld local time**, passed review and is **EXECUTING**. Canonical, original upload snapshot and ZIP were reverified bytewise equal; no source/launch changes or new device execution.

### Retry failure

**sub-2811e48b is FAILED**, same `USER_TRAINING_CRASHED` / SIGBUS / exit -7 as the first attempt, now rank **37**, PID 4035297; no Python traceback. Both official score fields remain unmeasured. Repetition on identical source raises suspicion of a recurring runner resource mismatch. Shared-memory capacity is the leading unconfirmed hypothesis: the local launcher documents roughly 880 GB demand and checks >=800 GB free; the successful local host had 1000 GiB tmpfs. Uploaded train.py maps sparse shared files under `/dev/shm` without the launcher capacity check. Actual organizer capacity, usage, cgroup events and crash stack are needed to establish the cause. No third submission or source modification was made.

## Analysis

The local targets were not met. Against run 92's local 0.7152222221 / 0.2998467202, BPB is worse by 0.0011914920 and CORE improves by 0.0007579256. These local scores do not establish the official outcome. The public board still displays run 75 at rank 5/10 in the timestamp withheld snapshot.

Run-specific CPU checks passed, including claimed-row training/export parity and exact provenance of rearranged text. A disposable six-block CPU fixture passed nonzero memory/tag checkpoint round-trip, fp32 linear/logit checks, causality, batch independence, determinism and worker metadata. `make lint`, `make check`, the baseline static check and baseline CPU Phase 2 checks passed. `make autoresearch-check` and full graph regeneration remain blocked by pre-existing run-folder/ledger mismatches; unrelated experiments and graph layout were preserved. The submitted run has one canonical ledger row and submission mapping. Historical device logs include allocation retry errors despite completed training and scorers.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [official-failure-20261024-01.json](artifacts/official-failure-20261024-01.json)
- [official-failure-20261024-01.txt](artifacts/official-failure-20261024-01.txt)
- [official-submission-20261024-02.json](artifacts/official-submission-20261024-02.json)
- [official-failure-20261024-02.json](artifacts/official-failure-20261024-02.json)
- [official-failure-20261024-02.txt](artifacts/official-failure-20261024-02.txt)

## Conclusion

**Ledger decision:** `inconclusive`.

Both original sub-9b081824 and identical retry sub-2811e48b passed review and subsequently failed during training with SIGBUS. No official scores or parent promotion. Root cause remains unconfirmed; obtain runner capacity/usage and crash logs before another attempt.

## Next Ideas

Obtain the organizer worker's shared-memory capacity/usage, applicable cgroup memory events, and pre-crash training logs or backtrace. A diagnostic launch could add PYTHONFAULTHANDLER=1 and capacity logging; no changed source, new experiment or submission is authorized by this status report.
