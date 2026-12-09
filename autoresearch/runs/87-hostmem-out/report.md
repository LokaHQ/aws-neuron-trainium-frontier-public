# Run 87: Run 82 with gated host memory in every block

## Idea

The user asked on date withheld for a high-impact experiment on run 82, aimed at the leader's gap and at a compliant route toward run 80's n-gram gain. Run 75's host-memory rows (8 hashed n-gram heads of 67,108,864 × 64, zero-initialized, gradient-trained) reach the network only through the attention values of blocks 0–2; making the tables larger (runs 55, 79) gave almost nothing, so the hypothesis is that the injection path, not the size, limits them. Number 87 because the collaborating session holds 83–86. The [plan](artifacts/experiment-plan.json) pins hashes, variants and the criterion.

## Hypothesis

Letting every block read the memory rows through its own learned gain lowers loss at matched updates below run 82 and lowers four-hour BPB below run 82's 0.724990, outweighing its step-time cost.

## Changes

- 87a (`HOSTMEM_OUT`, off): the rows are also added to the residual stream after the last block, before the final norm and LM head, ungated.
- **87c (`HOSTMEM_ALL_LAYERS`, on):** blocks 3–18 each get a zero-initialized scalar gain `mem_gain`; blocks without a value embedding mix `v + g·mem` through their QKV kernel's value-embedding path (λ = [1, g]), blocks 16–18 add `g·mem` to their value embedding. Blocks 0–2 are unchanged. At g = 0 the model equals run 82 ([check_87c.py](support/check_87c.py), [local checks](artifacts/local-checks.json): logits `torch.equal`; on device the logged loss matches run 82 at updates 10 and 30). +16 parameters; stored data unchanged.
- Everything else is run 82's `3ab513db` source and launch. Support: [probe87.sh](support/probe87.sh), [run_control.sh](support/run_control.sh), [evaluate_core.sh](support/evaluate_core.sh).

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

900-update probes on the date withheld host, identical seed, data order and schedule; logged training loss at matched updates against run 82's `post5-long-01`:

**Updates:**

- **100–300** — 87a − 82: −0.0451 (lower 20/20); 87c − 82: −0.0226 (lower 20/20)
- **300–600** — 87a − 82: −0.0051 (lower 26/30); 87c − 82: −0.0254 (lower 30/30)
- **600–900** — 87a − 82: +0.0044 (lower 4/30); 87c − 82: **−0.0336 (lower 30/30)**

Median update after update 300: 87a 716 ms, 87c 739 ms (+3.2%, from the value-embedding kernel variants on 13 more blocks); run 82's probe was disturbed by another session's device checks. `full-14400-01` (87c, `52454414`) started date withheld; training and both scorers subsequently completed (results below).

### Official submission

The user ordered submission of run 87. The authenticated portal accepted **`sub-01e484d0`** at **time withheld local time** (timestamp withheld), confirmed “pipeline triggered”, and showed **REVIEWING**. Official BPB and CORE were pending at submission; final scores are recorded below. [Receipt](artifacts/official-submission-20261022-02.json), confirmation, status, [package](artifacts/submission-20261022-02.zip) and [preparation checks](artifacts/official-20261022-02.json) preserve the exact upload. The source is canonical 87c `52454414…`, unchanged, with inference `8f310afc…`; full 64-rank LNC2 launch, seed 42, batch 16 / 1,048,576 tokens, and inference-only fp32 are already in this source.

`make autoresearch-check` (including lint/check), `check_87c.py`, exact source/package hashes, checkpoint round-trip and official CPU inference validation passed. The first preparation fixture masked memory-gain gradients with zero-initialized output projections; its [failure record](artifacts/preparation-failure-20261022-01.json) and output remain preserved, and the corrected fixture passed in package 02. Only package 02 was submitted. No new device job or completed local four-hour scores, full-size fp32 CORE timing, or local checkpoint handoff was established by this submission. Existing run 57 timing is historical and does not prove run 87's expanded memory path meets the CORE limit.

Run 87's ledger settings had inherited run 75's official ID/scores. Those fields were removed from run 87 and preserved verbatim in the submission receipt; the new ID/status is separate from local budget measurements, which were null at submission and are now populated from local evidence below. Reproduce preparation checks with `uv run --locked python autoresearch/runs/87-hostmem-out/support/prepare_submission.py <unused-attempt-name>`; the helper preserves existing outputs.

### Verified final results

**Measurement:**

- **Local full-14400-01** — BPB (lower): 0.7149203765; CORE (higher): 0.2918525491
- **Official sub-01e484d0** — BPB (lower): 0.7122125924; CORE (higher): 0.2870777689

Local training completed 19,059 updates, median sampled 740 ms/update; full 64-rank LNC2, all 6,500 permitted shards verified before launch. The pinned full 22-task CORE used 634.06 evaluation seconds plus 57.57 compile seconds; public evaluation took 235.59 seconds. Checkpoint: 71,921,865,823 bytes, reported non-parameter bytes 31,575. Eligibility follows the plan's zero initialization and output-loss gradient provenance, separately from byte accounting.

The completed checkpoint and full logs remain on the server. This update received nine small evidence files with exact server/local size and SHA256 checks; the complete checkpoint handoff is pending. No KEEP or validated-parent promotion is recorded. Earlier submission-time “pending” statements above describe the historical observation.

[Current board snapshot](artifacts/leaderboard-20261022-01.json) and [standing/composite receipt](artifacts/leaderboard-standing-20261022-01.json) retain the refreshed public comparison.

## Analysis

The ungated pre-head path learns n-gram statistics fast but cannot be turned down once the backbone has learned them, so its early gain reverses. Per-block gains let each block choose how much memory to read, and the advantage grows rather than fades within 900 updates. A training-loss lead of 0.034 nats/token is roughly 0.01 BPB at this point; 900 updates are under 5% of a four-hour run.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [full-14400-01.json](artifacts/full-14400-01.json)
- [full-14400-01-evidence-20261022.json](artifacts/full-14400-01-evidence-20261022.json)
- [official-result-20261022-01.json](artifacts/official-result-20261022-01.json)

## Conclusion

**Ledger decision:** `inconclusive`.

87c completed both local and official scoring. Locally BPB improved 0.010069 and CORE improved 0.002652 against run 82. Officially, versus run 75, BPB improved 0.016633 while CORE fell 0.015502; run 75 remains the public entry (rank 4/10 at the timestamp withheld snapshot). No joint official improvement or parent promotion. 87a remains rejected.

## Next Ideas

Run 89 is now training locally; decide the next experiment after its result. The historical list (count-like row optimizer, low-order heads, weight-decay horizon scaling, LR scaling, leader-size 1-byte tables, speed items, local run 75 control) is in the [campaign queue](../00-baseline/artifacts/research-queue.json).
