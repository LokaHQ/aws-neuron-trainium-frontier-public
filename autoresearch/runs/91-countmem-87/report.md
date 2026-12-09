# Run 91: Run 81's count memory on run 87c

## Idea

Combine two memory mechanisms in one run:
- **Run 81's count memory.** [Run 81](../81-count-memory-1gib/report.md) keeps exact n-gram counts of orders 6, 8 and 12 in host shared memory while it trains and discards them afterwards. After the last update it compacts them into 940 MB of saved int32 tables, under the 1 GiB stored-data allowance. Each order's continuation and count is read through a zero-initialised, gradient-trained host-memory head. 81 was submitted as `sub-ac09248f`, last observed under review on date withheld, and has never been measured locally.
- **The collaborating session's run 87 (variant 87c).** It adds run 82's fused kernels, and its hashed host-memory rows feed every block's values through 16 zero-initialised gains. It scored BPB 0.714920 and CORE 0.291853 locally at 14400 s, the best local four-hour result so far.

This experiment is the pure union of the two: a clean three-way merge of both trainers over run 75's canonical source. 87c's gated blocks see only the hashed heads, and the count heads reach layers 0–2 only, as in 81.

It was prepared on date withheld under the collaborator's autonomous-continuation authorization, with the number claimed in the coordination file. The [candidate review](../00-baseline/artifacts/candidates-2026-10-22.md) ranks it first, because BPB gains are reliable at our level while single-run CORE varies by about 0.004. The [plan](artifacts/experiment-plan.json) pins hashes, topology, schedule, gates, the reserve rule, costs, the compliance section and the decision criterion.

## Hypothesis

Exact long-context continuations with a confidence count add information that the hashed tables cannot hold.

- **Prediction:** four-hour BPB at least 0.006 below 87's 0.714920, with CORE within 0.008 of 87's 0.291853.
- **Falsifier:** BPB above 0.708920 or CORE below 0.283853.
- **Prior:** uncapped run 80 gained −0.057 BPB officially, and 81's proxy kept about a third of the uncapped gain at its size.

A gate probe comes first. It runs 1800 s, bounded at 400 updates and matched to 87c's 900-update probe `allc-long-01`. A fresh four-hour run with both pinned scorers follows, with seed 42 and all 6,500 training shards (campaign protocol (`../../AGENTS.md#run-protocol`; local file, retained in the original server snapshot)). Four-hour runs decide memory changes.

## Changes

[support/render_candidate.py](support/render_candidate.py) uses only the standard library:
- It verifies the three pinned inputs: 87 `52454414…`, 75 `0a87bcc3…` and 81 `a5973f01…`.
- It runs `git merge-file -p --diff3`, which gives zero conflicts and merge hash `a8f37633…`.
- It then applies four anchored edits, each matching exactly once.

Only one edit changes computation. The gated blocks receive `F.pad(mem[..., :n_hashed], (0, mem.shape[-1] - n_hashed))`, where `n_hashed = len(hostmem_spec) * hostmem_dim` covers 512 of the 704 memory dimensions. Layers 0–2 keep the whole vector. The other three edits are comments: the docstring, a note on `HOSTMEM_ALL_LAYERS`, and a reserve note that also corrects run 80's mislabelled "82" comment. `train.py` is `e0f4eb3b…`, and `inference.py` is byte-identical to that of runs 75–87.

This source keeps 81's 600 s host-memory reserve (615 s with the checkpoint reserve) and serves the gate probe only. The four-hour source will set the reserve to max(120, 2 × (compaction + save seconds)), rounded up to 30 s, under a new hash. The probe measures the compaction; the save time is taken from 87's measured 62.4 s for 71.9 GB.

The [launcher](support/run_control.sh) and [waiter](support/wait_and_launch.sh) repeat 87's exact 64-rank LNC2 launch in our house style:
- a 30-minute device-idle rule;
- at least 620 GB of `/dev/shm` free, since peak use is about 564 GB;
- an optional `NUM_STEPS` for the probe;
- both pinned scorers through [support/evaluate_core.sh](support/evaluate_core.sh).

[support/check_candidate.py](support/check_candidate.py) holds 81's CPU checks plus render, configuration, union and fp32-inference checks, and writes `artifacts/local-checks.json`. It disables torch's backend autoload and refuses to start while any process holds a Neuron device.

[support/prepare_submission.py](support/prepare_submission.py) packages the canonical source for upload, using only the standard library. It refuses until `artifacts/local-checks.json` has passed for these exact files. It then writes the zip and a `prepared_not_submitted` receipt that lists the device evidence existing at packaging time. It uploads nothing.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Not run: no CPU checks and no device attempt yet. Three things block a launch:
- `artifacts/local-checks.json` does not exist, so the launch guard refuses.
- The run has no ledger row yet. It needs run 87's row, which is merged on GitHub `main` but not yet in this checkout.
- The collaborating session holds the device for its run-90 probes (date withheld).

Any checkpoint the probe produces, and the four-hour checkpoint, will be scored with both pinned scorers.

## Analysis

Pending execution. The gate probe must reproduce `allc-long-01`'s losses at updates 0–2 (10.3988, 10.3617 and 10.2808), because the memory is exactly zero for the first three batches. It must also:
- reach an update-20 loss of at most 7.5 and keep every loss finite;
- keep the median update time at or below 0.81 s, against 87c's 0.74 s;
- keep `/dev/shm` peak at or below 600 GB;
- log the compaction's duration and the kept and dropped entries per order.

The four-hour run is compared with 87's `full-14400-01`. The comparison includes the fraction of order-12 entries dropped at 19–20B training tokens, against 81's sizing for 15B.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

## Conclusion

**Ledger decision:** `pending`.

Pending execution. Prepared, not launched.

## Next Ideas

Pending evidence. If the union helps, the next step is to let the gated blocks see the count heads too. If it does not, the compact tables can be resized from the measured kept and dropped counts.

The collaborating session's [run 92](../92-engram-unet-87/report.md) adds an Engram-style context gate and learned U-net skip weights to 87c. Its four-hour run (source `0eb640c3…`) finished date withheld. It scored BPB 0.715222, level with 87, and CORE 0.299847, 0.008 higher, within about 1.4 SD of two-run noise. If 92 becomes the parent, the same union can be rendered onto 92's source. A scratch check (date withheld, standard library and `git merge-file` only) shows what that takes:
- The three-way merge (ours 92, base 75, theirs 81) has one conflict, where both sides add `GPTConfig` fields at the same place. Keeping both sides' fields resolves it.
- Each of this run's four anchors occurs exactly once in the result.
- One more edit is needed. 92's gate reads the unpadded memory (`mem_k`, with one gate per 64-dimension head) instead of `mem_all`. To keep the count heads out of the gated blocks, it must take only the hashed heads' 512 dimensions.

That would be a new experiment with its own source hash. It needs this run's CPU checks to pass first, and 92's result.
