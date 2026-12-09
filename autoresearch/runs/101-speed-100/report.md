# Run 101: 2048x10 backbone with stacked native training lanes

## Idea

Use run 100's implementation as explicitly selected by the user, with a 2048-wide, ten-block backbone and increased native training-lane supply. Run 100 remains rejected; this source lineage is not a validated-parent promotion.

## Hypothesis

More backbone width and more verbatim native-layout examples may improve quality within the four-hour budget. The completed run improves on run 100 but trails run 99 on both metrics. Multiple changes prevent attributing the difference to one mechanism.

## Changes

The exact canonical training source is SHA256 `6df895c1800ba2c8e97ce22621232346f381019fbca814a81c7acaccb66576aa`; inference is `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Width and depth default to 1536 and 19, so this submission explicitly supplies `R101_WIDTH=2048 R101_DEPTH=10`. The remaining selected source defaults are quota scale 2, up to three disjoint spans per document, and harvest 6000 shards by four row groups. Training stays BF16; inference uses fixed FP32. Full topology is 64 LNC2 ranks, seed 42, context 1024 and 1,048,576 tokens/update.

Compliance: backbone and learned-memory rows initialize independently of training statistics and update through model output-loss gradients. OM tags are stored data; the plan budgets 1,006,632,960 tag bytes plus small metadata/buffers under 1 GiB. The final checkpoint is 103,347,688,849 bytes. The scorer reports 1,006,662,417 non-parameter bytes, below 1 GiB by 67,079,407 bytes; this accounting does not independently establish parameter eligibility. Training and harvest text use only shards 00000–06499; no CORE content enters training. Inherited fixed-label wording still lacks AWS confirmation, as recorded in the existing plan; no organizer approval is claimed.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

**Completed date withheld; rejected by the declared comparison against run 99.**

**Execution:**

- **Official `sub-0d22fd76` — SCORED** — BPB (lower is better): 0.7334791086768498; CORE (higher is better): 0.2860201123061156
- **Local `full-14400-01`** — BPB (lower is better): 0.7359634531534254; CORE (higher is better): 0.2859054449599095

Local training completed 17,377 consecutive updates (18,221,105,152 tokens), 64 LNC2 ranks, seed 42 and 2048x10 shape. Training ran time withheld–time withheld; both scorers and the controller finished successfully at time withheld / time withheld local time. Charged time estimate is 14,249.9 s of 14,400 s. All 22 pinned CORE tasks completed: 731.48 s evaluation plus 88.36 s compilation; BPB evaluation took 214.03 s. Recoverable NRT allocation errors appear in the training log; the controller and both scorers exited zero.

Sixteen four-hour result/log files were pulled with server/local SHA256 and size checks. Source/inference hashes match the uploaded source. On the user's explicit results-and-evidence-only choice, all four checkpoints stay on the server (411,509,652,502 bytes total); the full-run checkpoint is 103,347,688,849 bytes. No new device execution was launched.

The complete results-only transfer contains **491 files / 619,118,774 bytes**, covering all three 1,800 s probes, four short profile attempts, the four-hour run, source/support snapshots and raw server records. All files passed size/SHA256 verification. Raw files are retained in the ignored `out/` tree; tracked inventories and score receipts preserve their provenance. All four checkpoints are explicitly omitted and retained on the server.

**Earlier shape probe:**

- **`probe-1800-01`** — Shape: 1024x26; BPB: 0.831786107; CORE: 0.184593702
- **`probe-1800-02`** — Shape: 2048x10; BPB: 0.836176049; CORE: 0.192076694
- **`probe-1800-03`** — Shape: 1536x19; BPB: 0.826005639; CORE: 0.194630459

These probes used source `74192b3d…`, before the final stacked lane changes in `6df895c1…`; they are not matched controls for the final four-hour source. The profile attempts, including failed attempts, are preserved with their original statuses and files. No new profile analysis or device work was performed during this pull.

The submission helper passed a disposable CPU fixture with nonzero backout and host/OM rows: checkpoint round-trip equality, FP32 linear inputs/outputs and logits, causality, batch independence, determinism and official worker metadata. `prepare.py check`, `make lint` and `make check` passed. `make autoresearch-check` passed after regenerating the graph to include the new artifacts. All layout checks also passed (a PyTorch scalar-conversion warning in the fixture was non-fatal). These checks establish CPU contract behavior, not full-size device scoring.

The requested ten-minute watch was stopped early on the user's subsequent order. The last observed official state remained EXECUTING. The job was not cancelled and no recurring automation was created.

Evidence:
- [Complete verified inventory and checkpoint exclusions](artifacts/results-inventory-20261026-01.json)
- [Three exact probe score records](artifacts/probe-results-20261026-01.json)
- [Complete results transfer receipt](artifacts/full-14400-01-transfer.json)
- [Local four-hour results, criterion and paired task comparison](artifacts/full-14400-01.json)
- [Verified raw evidence manifest](artifacts/full-14400-01-evidence-20261026.json)
- [Official SCORED result](artifacts/official-result-20261026-01.json)
- [Monitor receipt](artifacts/official-monitor-20261026-01.json)
- Execution confirmed
- Queued status
- [Public leaderboard snapshot](artifacts/leaderboard-20261026-01.json)
- [experiment-plan.json](artifacts/experiment-plan.json)
- [local-checks.json](artifacts/local-checks.json)
- [official-20261026-01.json](artifacts/official-20261026-01.json)
- [official-submission-20261026-01.json](artifacts/official-submission-20261026-01.json)
- [submission-20261026-01.zip](artifacts/submission-20261026-01.zip)
- [submission-preflight-export-20261026-01.json](artifacts/submission-preflight-export-20261026-01.json)
- official-submitted-20261026-01.png
- official-status-20261026-01.png

## Analysis

Submission uses the exact running source; the only launch overrides are the model dimensions and LNC2. The server preflight files were exported read-only and their sizes/SHA256 hashes verified. The local run and organizer retraining are separate executions. Official minus local is −0.002484344 BPB / +0.000114667 CORE. Local versus run 99 is +0.018375675 BPB / −0.016928668 CORE; the declared `0.984*BPB - 1.448*CORE` comparison worsens by 0.042594376. Official run 101 also trails official run 99 on both metrics. The executions are independent retrainings, so this difference is not scorer parity on one checkpoint. No KEEP or parent promotion.

Reproduce package validation with `uv run --locked python autoresearch/runs/101-speed-100/support/prepare_submission.py official-date withheld-02 --in-progress` using a fresh package identity while the matching server preflight is present. Official launch command:

```bash
R101_WIDTH=2048 R101_DEPTH=10 NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py
```

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 4 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Both executions completed and scored. Run 101 improves on run 100 but fails its declared comparison against run 99. Checkpoints remain on the server by the user's explicit choice.

## Next Ideas

Results and evidence are retained locally; checkpoints remain on the server by request. Any additional experiment, retry or submission requires the user's order; no autonomous queue is created.
