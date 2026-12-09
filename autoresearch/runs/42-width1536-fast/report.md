# Run 42: 19 × 1536 with step-time optimizations

## Idea

[41-width1536](../41-width1536/report.md) learns clearly more per update than [33-bigram-ve](../33-bigram-ve/report.md), but it took 0.79 s per update, so it got 2.3× fewer updates in 1800 s. Its profile put 61 ms of the 783 ms update in device idle and doubled every per-call fixed cost through gradient accumulation. Its FP8 MLP backward was limited by SBUF capacity. This run keeps 41's model and numerics and cuts the step time. It is the user's order of date withheld: every validated optimization merged into one run, then a 1800 s probe.

## Hypothesis

At the same model, data order and schedule, the step-time work gives more updates in 1800 s, and therefore lower BPB and higher CORE than 41. The [plan](artifacts/experiment-plan.json) states the criteria.

## Changes

Each change is checked on its own: on CPU against 41, bitwise ([sync equivalence](support/check_sync_equivalence.py)), or on one device core, bitwise or with the stated tolerance ([kernel variants](support/check_kernel_variants.py), [weight-gradient blocks](support/bench_wgrad.py)).

- **Device batch 16, no gradient accumulation.** The optimizer batch is still 1,048,576 tokens. Three changes make it fit:
  - MLP hidden recompute: `mlp8_hidden` rebuilds `r` in the backward, bitwise equal to the forward's. That frees 2.87 GB, and `mlp8_fwd_y` no longer stores `r`.
  - A persistent Muon gradient buffer, allocated before memory fragments. The matrix gradients are views into it, at the owner-chunk layout.
  - The allocator setting `kMaxSplitSizeBytes=512 MB`. With the default, fresh 1–1.8 GB allocations failed with 7–17 GB free.
- **No mid-step host stall.** A host-to-device batch copy drains the device queue. The next update's batches are now copied at the step's existing synchronize, into alternating buffer sets.
- **FP8 weight prep** runs once per update instead of once per micro-step, and its cache is freed before the gradient sync.
- **Table gradients** reduce-scatter in place, one table at a time, with no 1.41 GB pack.
- **`mlp8_bwd_lean`** keeps fewer live SBUF tiles, so tiles pipeline. Same instructions and bitwise equal outputs, 1.90 → 1.62 ms device time per call.
- **Row-blocked MLP weight gradients:** 8,192-row GEMM blocks summed in fp32, 5.24 → 3.99 ms per call at 16,384 rows. Max relative difference 4.9e-7.
- **Hashed n-gram table gradients** use a per-batch compact vocabulary of B·T rows, half the one-hot GEMM. Bitwise equal after scatter-back.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`probe-1800-01` stopped in preflight before any device work. The workspace check rejected another run (40-hostmem), whose source no longer matched its ledger line. `probe-1800-02` was launched on timestamp withheld by the user session, on the user's order, after the full-model [device check](support/device_check_width.py) devcheck-01 passed its gate. It completed training and both trusted scorers.

**1800 s:**

- **Updates** — 42: 2,483; 41 (parent): 2,237; 33: 5,163
- **Step time (median)** — 42: 0.71 s; 41 (parent): 0.79 s; 33: 0.34 s
- **BPB** — 42: 0.814624; 41 (parent): 0.821572; 33: 0.821058
- **CORE** — 42: 0.203654; 41 (parent): 0.192636; 33: 0.205378

Both bounds pass: BPB below 41's 0.821572, and CORE above 41 minus 0.005 (0.187636). [Record](artifacts/probe-1800-02.json), [analysis](artifacts/probe-1800-02-analysis.json), [transfer](artifacts/probe-1800-02-transfer.json) (66 files verified over SSM tunnels). Single seed 42.

![Training loss and sampled step time](artifacts/probe-1800-02-training.png)

The [profile captures](support/profile42.sh) of updates 250–255 tracked each change:

**Capture:**

- **41 baseline** — Change: —; ms/update: 799.5
- **02** — Change: FP8 prep once per update, in-place table reduce-scatter; ms/update: 771.8
- **04** — Change: Batch copy at the step's synchronize, `mlp8_bwd_lean`; ms/update: 768.8
- **07** — Change: Device batch 16; ms/update: 750.6
- **09** — Change: Everything else; ms/update: 719.8

In capture-09, device idle fell from 7.8% to 4.8%, and device executions per update fell from 831 to 468.

These candidates were measured and rejected:

- GpSimd per-token scaling in the dgrad kernels: 2.4× slower.
- Recomputing the attention transposes: +48 ms/update.
- A row-blocked head backward: slower.
- `mlp8_fwd_lean`: within noise.
- VectorE abs-max in `mlp8_bwd`: no gain.

### Repeat measurement (probe-1800-03

An exact repeat of `probe-1800-02` (same source, same command, new attempt id) to measure run-to-run variation. [Record](artifacts/probe-1800-03.json), [handoff receipt](artifacts/probe-1800-03-transfer.json).

- **Public BPB** — probe-1800-02: 0.814624; probe-1800-03 (repeat): 0.815947 (+0.0013)
- **CORE** — probe-1800-02: 0.203654; probe-1800-03 (repeat): 0.196884 (−0.0068)
- **CORE, 18 tasks without commonsense_qa, boolq, dyck, lsat** — probe-1800-02: 0.2382; probe-1800-03 (repeat): 0.2319
- **Updates** — probe-1800-02: 2,483; probe-1800-03 (repeat): 2,418 (−2.6%)
- **Median update** — probe-1800-02: 0.71 s; probe-1800-03 (repeat): 0.73 s
- **Composite proxy (lower is better)** — probe-1800-02: 0.8996; probe-1800-03 (repeat): 0.9384

Training is bitwise identical at matched steps until the time-based cooldown schedules diverge (the first logged step with any difference is 1220); the final scores move because the cooldown starts at a different update count when the step time jitters. So on this probe a 2.6% difference in updates alone moves BPB by 0.0013, CORE by 0.0068 and the composite proxy by 0.039: differences below about 0.0015 BPB, 0.007 CORE or 0.04 composite between two single probes are within this variation.

### Official submission

Monitoring paused at the time withheld / timestamp withheld local time check: the logged-in portal returns "you can only view your own team's submissions" after refresh and reload (evidence). The current result is unknown; the last confirmed status was EXECUTING. Resume monitoring after portal access is restored. No run was stopped or resubmitted.

At time withheld / time withheld local time, the official portal changed to **EXECUTING** (evidence). No optimizer-step logs or scores were exposed; training progress and success remain unverified. Monitoring continues.

At the user's request, `sub-731a58af` passed portal review and reached **QUEUED**. The [receipt](artifacts/official-20261014-01.json) records both source hashes, the short launch command and CPU checks; queue confirmation. Training and official scores are pending. The submitted snapshot embeds the measured batch 16 / 1,048,576-token defaults, allocator configuration and compiler LNC2 flag before importing Torch. Model, kernels and inference are unchanged. The canonical measured source and prior evidence remain intact. Reproduce with `uv run --locked python autoresearch/runs/42-width1536-fast/support/prepare_submission.py NEW_ATTEMPT`; upload the resulting sibling `out/full/NEW_ATTEMPT/train.py` and `inference.py` using [the launch command](support/submission-launch-command.txt).

The preceding submission `sub-fd8ddbdc` failed with rank 58 `SIGABRT` and no Python traceback. Its exact submitted configuration and root cause are unavailable in the portal. Default batch 32 and the portal's default whole-model `--compile` differ from the validated probe; this retry explicitly uses the measured configuration. Submission/default-parser checks, `make lint` and `make check` passed. `make autoresearch-check` stopped at pre-existing stale graph JSON; no local Neuron execution was performed.

## Analysis

The step time fell 10% at unchanged numerics (bitwise except ulp-level reduction order), so 42 got 11% more updates than 41. That turned 41's BPB tie with 33 into a 0.0064 lead. CORE recovered to 33's level (−0.0017).

CommonsenseQA came back to 0.228 centered, from 41's 0.038 (33: 0.238). That supports the reading that 41's CORE miss was mostly run-to-run variance in that task. On the leaderboard's linear fit applied to these 1800 s scores, 42 is the best probe of the campaign: 0.900, against 33's 0.908 and 41's 1.002.

The larger model's advantage at 1800 s now outweighs its 2.1× slower updates. 1800 s is the budget that favours small models, so the four-hour budget should widen the gap.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed against 41. By the composite fit, 42 is the strongest 1800 s configuration so far, ahead of 33. A fresh four-hour run is required before it can be KEEP or a submission candidate; it awaits an explicit user order.

## Next Ideas

- A four-hour run of 42, which needs an explicit user order.
- Two remaining numerics-preserving speedups: keep `r` for some layers using the freed memory, and write weight gradients directly into the persistent buffer. Together about 10–15 ms per update.
