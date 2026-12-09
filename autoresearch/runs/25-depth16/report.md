# Run 25: Deeper model: 16 transformer blocks

## Idea

Scale the model in depth. The parent `06-norm-restore` has 9 transformer blocks (94.4M block parameters, 195.0M total). The official training budget is four hours, and the 00-baseline controls at 600s, 1800s and 14400s trace a curve that is already flat at the full budget. A power-law fit through those three points leaves only about 0.018 BPB of data-limited gap at 14400s, so most of the remaining loss is limited by model size rather than tokens. This candidate adds 7 identical blocks (16 blocks, 167.8M block parameters, 268.4M total) and changes nothing else. The matched control is the retained parent's `06-norm-restore/probe-1800-01`.

## Hypothesis

At a matched 1800s budget, the deeper model reaches lower loss per token, which outweighs its 1.4-1.6x slower updates (predicted 4,300-5,000 updates against 6,908). Compute-optimal heuristics of 20-40 training tokens per parameter put the best block size near 130-190M parameters at 1800s; the parent trains on about 77 tokens per block parameter.

The falsifiers are an out-of-memory or compile failure, NaN or instability, BPB not strictly better, or CORE below the parent. The extra cost is about 50 minutes of device time, a 1.07 GB checkpoint (0.78 GB for the parent) and a proportionally longer CORE evaluation. A pass stays provisional; KEEP needs fresh 14400s validation, where the advantage is expected to grow.

## Changes

- `DEPTH = 9` becomes `DEPTH = 16`. This is the only source change, and `inference.py` is byte-identical to the parent. The checkpoint's `model_config` carries `n_layer=16`, so the unchanged adapter rebuilds the deeper model.
- Depth-dependent structure follows from the parent's existing generic code: 7 U-net skip pairs (4 in the parent), value embeddings on the first and last block, XSA on the last three blocks (13-15), and per-block residual scales.
- The Anvil matrix groups grow to 64, 16 and 16 matrices. At 64 ranks each rank still orthogonalizes one matrix per group, as in the parent, so the optimizer's per-rank Newton-Schulz work does not grow.
- Learning rates, batch geometry (16 sequences per rank, 1,048,576 tokens per update), warmup, the 0.5 cooldown, late averaging, norm restoration, checkpoint reserve and data order are unchanged. The schedule is fractional in charged time, so it maps to 900s/7200s cooldown starts at the probe/full horizons without per-step settings.
- The [plan](artifacts/experiment-plan.json) predeclares the parent hashes, bounds, costs and launch window. The [CPU checks](artifacts/local-checks.json) cover the one-line source diff, configuration, parameter counts, block layout, optimizer groups, a finite forward/backward pass, and a checkpoint round trip through the real adapter within the size rule. They are not device evidence; peak device memory, compile time and step time are unmeasured.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-1800-01`; the ledger owns the numbers. Against `06-norm-restore/probe-1800-01`: 4,910 vs 6,908 updates (-29%), BPB 0.832866 vs 0.841206 (-0.0083) and CORE 0.174500 vs 0.182742 (-0.0082). The predeclared criterion required strictly lower BPB and CORE of at least 0.182742. BPB passed and CORE failed, so the criterion failed.

![Logged EMA loss and step time against charged time, 25 vs 06](artifacts/probe-1800-01-training.svg)

## Analysis

- **Throughput.** The steady-state update took 0.363 s against 0.256 s (1.41x for 1.78x the block parameters). Startup took 157 s against 138 s, inside the allowance. Training used 1,785.6 charged seconds and 5.15B tokens. Device-memory counters peaked at 22.0 GiB per training rank and 22.95 GiB on one rank, near the roughly 24 GiB of an LNC2 logical core. These were read from Neuron sysfs during training with [the snapshot script](support/memory_snapshot.py) into [this record](artifacts/probe-1800-01-device-memory.json).
- **Learning per update.** Before either cooldown, at matched updates on identical batches (steps 2,000-2,400), the logged EMA training loss is 0.034 nats lower than 06, and the gap widens with training. At matched charged time, 25 trails early (+0.10 nats at 100-200 s), draws level near 600 s and stays 0.01-0.015 nats lower through the cooldown (figure).
- **BPB.** The -0.0083 change is the largest 1800 s change in the campaign. Runs 07-16, excluding the failed 11, ranged from -0.0010 to +0.0048 against the same parent.
- **CORE.** CORE is the mean of 22 centered task scores. Three small or high-variance tasks account for the whole decline: COPA -0.100 (100 examples), BoolQ -0.112 and Dyck languages -0.039 together contribute -0.0114. The other 19 tasks net +0.0032, and 13 of 22 tasks improved. Large-sample tasks rose: HellaSwag +0.013 (zero-shot +0.012), PIQA +0.017, ARC-Easy +0.015, LAMBADA +0.012 and Winogrande +0.021. Against eleven 9-block 1800 s CORE files on the server, 25's HellaSwag sits at z +4.2 and COPA at z -2.7. The parent's CORE is the second highest of the sixteen 9-block 1800 s results in the ledger (mean 0.17781, SD 0.00389), and 25 is 0.85 SD below that mean. This is an interpretation of single-seed evidence; it does not change the criterion outcome.
- **Evidence.** [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json) and [transfer](artifacts/probe-1800-01-transfer.json) (47 files checksum-verified over same-host loopback with the existing helpers). Single seed 42, probe-only.

## Conclusion

**Ledger decision:** `pending`.

The predeclared criterion failed on CORE, so 25 is not a selectable parent, nothing stacks on it, and 06 remains the retained parent. The BPB gain and the per-task pattern fit the hypothesis that model size is the binding constraint. However, this probe cannot establish that under the campaign's CORE rule. Adopting a 16-block model needs a user decision or stronger evidence, ideally a fresh 14400s validation, where a rough scaling projection puts the advantage at roughly twice the 1800 s BPB gain.

## Next Ideas

- [26-depth16-fast](../26-depth16-fast/report.md): the same 16-block model on the 23-proj-fused kernels (parent 23, control this run). It provides implementation, throughput and memory evidence plus an independent CORE draw. It is not selectable as a parent without a user decision.
- A user-authorized 14400s validation of the 16-block model on the fast kernels, compared with `24-head-bwd-fused/full-14400-01` (9 blocks).
- Deeper models (20-32 blocks) on the fast kernels need two changes: a larger packed-communication owner chunk (above 19 blocks the plan exceeds 64 ranks) and, given the memory peak above, probably device batch 8 with two accumulation steps.
- Future CORE criteria could account for the measured 1800 s spread (SD 0.0039 over 16 runs), but only if declared before launch.
