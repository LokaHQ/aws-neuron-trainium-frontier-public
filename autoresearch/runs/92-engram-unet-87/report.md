# Run 92: Engram context gates and learned U-net skip weights on run 87

## Idea

Run 87c plus per-token Engram-style memory context gates and learned U-net skip weights. The user authorized the fresh four-hour run, then official submission on date withheld. The experiment plan pins source and compliance provenance.

## Hypothesis

Context gates suppress irrelevant or collided memory rows; learned skip weights improve decoder reuse. The declared local criterion was BPB below run 87 (0.714920), with CORE compared against 0.291853.

## Changes

Exact canonical source `0eb640c3eb530e37b1b09cb228866b3875c2622d6b2c0a9a401b09b09767fe7f` and inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Nineteen blocks, width 1536, 8 x 67,108,864 x 64 zero-initialized gradient-trained host rows; per-token gates and skip weights enabled, residual normalization disabled, gradient guard enabled with Anvil step bound 4.0. Fresh seed 42, 64 LNC2 ranks, batch 16 / 1,048,576 tokens, 6,500 permitted shards. No submission source edits. Training remains bf16; scoring uses fp32. Parameter eligibility follows model output-loss gradients; byte accounting separately reports 35,631 non-parameter bytes.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Local `full-14400-01` completed timestamp withheld after training and both pinned scorers. **BPB 0.7152222221 / CORE 0.2998467202**; 18,220 consecutive optimizer boundaries, median sampled update 0.78 s, charged-time estimate 14,377.9 s of 14,400. Public eval 266.04 s of 1,200; CORE 668.13 eval + 61.50 compile seconds, wall 729.63 s, all 22 tasks and 64 workers. Checkpoint 71,921,870,939 bytes, 35,631 reported non-parameter bytes, within allowance.

Official **sub-d669de8e** accepted at **time withheld local time on date withheld**, pipeline triggered, **REVIEWING**. Official scores pending. CPU checks cover live gains/gates/skip gradients, checkpoint round-trip, fp32 linears/logits, official inference behavior and worker metadata; check_92, lint, root check, baseline check and check_phase2 pass. Full autoresearch-check is blocked by concurrent run directories absent from the local ledger; unrelated experiments remain untouched.

Evidence:

- [experiment-plan.json](artifacts/experiment-plan.json)
- [local-checks.json](artifacts/local-checks.json)
- [full-14400-01.json](artifacts/full-14400-01.json)
- [full-14400-01-evidence-20261023.json](artifacts/full-14400-01-evidence-20261023.json)
- [full-14400-01-logs-20261023.json](artifacts/full-14400-01-logs-20261023.json)
- [official-20261023-01.json](artifacts/official-20261023-01.json)
- [submission-20261023-01.zip](artifacts/submission-20261023-01.zip)
- [official-submission-20261023-01.json](artifacts/official-submission-20261023-01.json)
- official-submitted-20261023-01.png.withheld.md
- official-status-20261023-01.png.withheld.md
- [leaderboard-20261023-01.json](artifacts/leaderboard-20261023-01.json)
- [leaderboard-standing-20261023-01.json](artifacts/leaderboard-standing-20261023-01.json)

### Official retry

The first submission **sub-d669de8e** is **INFRA_FAILED**: `INFRA_NEURON_DRIVER: The Neuron runtime could not start: Failed to initialize Neuron Runtime`. The portal offers no requeue control. On the user's explicit retry order, the original validated upload snapshot was submitted unchanged as **sub-a4b008eb** at **time withheld local time**, pipeline triggered, **REVIEWING**. Canonical/source-snapshot/ZIP bytes were reverified equal. This is accepted for review; QUEUED, execution and scoring have not been observed. Original receipts and measurements remain intact.

- [official-failure-20261023-01.json](artifacts/official-failure-20261023-01.json)
- [official-failure-20261023-01.txt](artifacts/official-failure-20261023-01.txt)
- official-failure-20261023-01.png.withheld.md
- [official-submission-20261023-02.json](artifacts/official-submission-20261023-02.json)
- official-submitted-20261023-02.png.withheld.md
- official-status-20261023-02.png

## Analysis

Against local run 87, BPB is 0.000302 worse and CORE 0.007994 higher; the strict BPB criterion was not met. A descriptive fit of the timestamp withheld public board places these local scores at composite 0.138367, ahead of current third's 0.146715, behind second's 0.110644. This is an estimate if local scores repeat; organizer retraining and future board changes can change it. Current official team rank remains 4/10, run 75.

Twelve raw evidence/log files were copied through the existing authenticated SSM export helper and verified by exact SHA256 and size. Allocation-retry errors appear in training logs despite successful completion and both scorers; they are not evidence of a clean allocation trace. No new local device execution, parent promotion, push or recurring monitor.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `inconclusive`.

Submitted exactly the completed Run 92 source on the user's order; after an infrastructure failure, identical-source retry sub-a4b008eb is REVIEWING. Official result pending; research decision remains inconclusive and checkpoint handoff incomplete.

## Next Ideas

Wait for official review, execution and scoring; any new local experiment or submission requires the user's order. Existing server device work was left untouched.
