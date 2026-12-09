# Run 26: 16 blocks on the 23-proj-fused kernels

## Idea

Run the 16-block model of [25-depth16](../25-depth16/report.md) on the faster implementation lineage. 25 changed only `DEPTH` on the 06-norm-restore source. Against 06 it gained 0.0083 BPB, the largest 1800 s gain in the campaign, but failed its strict CORE criterion: three small tasks (COPA, BoolQ, Dyck) fell while large-sample tasks rose. The kernel campaign 17-23 replaced the communication, loader, head, embedding and projection paths with numerically equivalent implementations and measured about 26% more updates at 9 blocks. This candidate is the [23-proj-fused](../23-proj-fused/report.md) source with `DEPTH = 16`, so its model, data order and schedule match 25 exactly and only the implementation differs. The parent is 23, the last kernel parent whose criterion passed. 24-head-bwd-fused is not used because its CORE criterion failed. The matched control is `25-depth16/probe-1800-01`.

Because 25 failed its criterion, the depth change itself is not an accepted parent change. This run therefore cannot be selected as a parent without an explicit user decision. Its purpose is evidence, not promotion:

- the throughput and device memory of the 16-block model on the fast kernels;
- a second, independently compiled CORE/BPB draw for that model;
- readiness for a 14400 s validation, if the user authorizes one.

## Hypothesis

The 17-23 implementation changes keep their speedup per block at depth 16 and leave the learning curve unchanged, so the same model completes clearly more updates in 1800 s at equal or lower loss. Predeclared criterion against `25-depth16/probe-1800-01`, following the campaign's style for equivalent implementation changes:

- at least 5,401 optimizer updates (10% more than 25's 4,910);
- BPB below 0.834866 (25's value plus 0.002);
- CORE at or above 0.169500 (25's value minus 0.005).

The [plan](artifacts/experiment-plan.json) fixes these bounds before launch. For reference only, the report also compares against 06 (BPB 0.841206, CORE 0.182742).

The falsifiers are compile or memory failure, a packed-communication plan error at 54 owner chunks, NaN or loss divergence from 25's curve, fewer than 5,401 updates, or a quality bound miss.

## Changes

- `DEPTH = 9` becomes `DEPTH = 16` in the 23-proj-fused source. This is the only source change; `inference.py` is byte-identical to 23's and 25's.
- The configuration, parameter names and shapes and the seed-42 initialization match 25. The [CPU checks](artifacts/local-checks.json) assert this.
- The packed owner-chunk Muon communication grows from 30 to 54 chunks of 3,145,728 elements, which still fits within 64 ranks. The CPU check builds the trainer's own `PackedAnvilAdamW` as rank 0 of 64. The trainer's plan supports at most 19 blocks without a chunk-size change.
- The batch geometry, schedule, learning rates, late averaging, norm restoration and checkpoint reserve are unchanged.
- Repair after `probe-1800-01` (below): packed Muon gradients are reduce-scattered in fp32 (`MUON_GRAD_DTYPE`) instead of bf16. Table gradients already were, and weights still all-gather in bf16. This matches the gradient precision of the unpacked optimizer used by 06 and 25. The [plan](artifacts/experiment-plan.json) records both source hashes, and the CPU checks assert the exact repaired source.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`probe-1800-02` (the repaired source) completed with both trusted scorers; the ledger owns the numbers. Against `25-depth16/probe-1800-01`: 5,727 vs 4,910 updates (+16.6%), BPB 0.824763 vs 0.832866 (-0.0081) and CORE 0.199783 vs 0.174500 (+0.0253). All three predeclared bounds pass: at least 5,401 updates, BPB below 0.834866 and CORE of at least 0.169500. For reference, the retained parent 06 scored BPB 0.841206 and CORE 0.182742, so this is 0.0165 BPB and 0.0170 CORE better.

![Logged EMA loss and step time against charged time, 26 vs 25](artifacts/probe-1800-02-training.svg)

`probe-1800-01` (the original source) was stopped by the operator at update 1,365 before any checkpoint. See its [status](artifacts/probe-1800-01-status.json) and [transfer receipt](artifacts/probe-1800-01-transfer.json) (38 files verified). Its loss diverged from 25 from update 5 (9.997 vs 8.245 at update 10).

## Analysis

- **Throughput.** The steady-state update took 0.310 s against 25's 0.363 s, and startup took 136 s. Training used 1,793.2 charged seconds and 6.01B tokens.
- **Learning per update.** On identical batches the logged training loss sits 0.007-0.009 nats below 25 from update 400 on. The 17-23 implementation therefore improves learning per update as well as speed, consistent with 19-head-fused's 600 s gain, which was larger than its throughput gain.
- **CORE.** 16 of 22 tasks beat 25 and 18 of 22 beat 06. The small tasks that sank 25 rebounded: COPA 0.300, BoolQ -0.097 and Winograd 0.275. HellaSwag rose to 0.2509 (25: 0.2286; 06: 0.2156). This is the highest 1800 s CORE in the campaign; the sixteen 9-block results average 0.1778 with SD 0.0039.
- **Diagnosis of the first attempt.** The [diagnosis](artifacts/probe-1800-01-diagnosis.json) used unscored 21-update captures without checkpoints, single-core device checks, CPU emulation and an in-run dump, all driven by scripts in `support/`.
  - Bisection: turning off `PACKED_COMM` alone restored 25's trajectory.
  - Cleared: the compiled FP8 preps and packing, packed-view reads, live-buffer copies, and the reduce-scatter and all-gather (cross-checked on all 64 ranks).
  - Cause: at optimizer step 4, layer 11's attention output projection got an update of norm 6,728 from owner rank 51. An eager replay of the same inputs gives 0.196. The near-rank-1 gradient let the Anvil Newton-Schulz maps amplify the bf16 rounding of the packed gradient sum, and the device iteration diverged.
  - Fix: fp32 Muon-gradient reduce-scatter restored the control trajectory at an unchanged step time.
- **Evidence.** [Record](artifacts/probe-1800-02.json), [analysis](artifacts/probe-1800-02-analysis.json) and [transfer](artifacts/probe-1800-02-transfer.json) (54 files checksum-verified over same-host loopback with the existing helpers). Single seed 42, probe-only.

## Conclusion

**Ledger decision:** `pending`.

The repaired 16-block model on the 17-23 kernels passes its predeclared criterion and is the strongest 1800 s result so far, on both metrics. Because the depth idea failed 25's strict CORE rule, adopting it as the parent needs an explicit user decision. A fresh 14400 s validation against `24-head-bwd-fused/full-14400-01` (9 blocks, BPB 0.80909, CORE 0.20406) is the natural next step. The bf16 Muon-gradient reduce-scatter in the 9-block 17-24 lineage carries the same failure mode, even though it did not diverge there.

## Next Ideas

- A user-authorized 14400 s validation of this source (same attempt protocol), compared with 24-full and 00-baseline full.
- [27-depth24-fast](../27-depth24-fast/report.md): 24 blocks on this source at device batch 8, to fit the 1800 s size trend before choosing the 4-hour depth.
- One ablation of fp32 Muon gradients on the 9-block fast lineage at 1800 s, to see whether bf16 gradients cost quality there.
