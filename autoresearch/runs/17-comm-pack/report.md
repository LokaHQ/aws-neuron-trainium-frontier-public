# Run 17: Owner-chunk bf16 communication

## Idea

A rank-0 profile of the parent `06-norm-restore` ([breakdown](../06-norm-restore/artifacts/profile-01-breakdown.txt)) showed ~41 ms of every ~262 ms step in serialized collectives and gradient packing. The Muon reduce-scatter and all-gather move fp32 groups padded to 64 slots, although only 9 or 36 matrices exist per shape group (72% of the 1.88 GB per direction is zero padding). Three 32768×1024 vocab tables were all-reduced in fp32 and updated by a replicated AdamW, with a blocking host-to-device scalar copy per table per step. The matched control is 06's own fresh 600s attempt `probe-600-01`, scored with both trusted evaluators.

## Hypothesis

Removing the padding and halving bytes cuts step time by at least 10% without material quality change. Predeclared in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol): BPB strictly below the control with at least 2% more updates, and CORE not below the control minus 0.005 (single-seed 600s allowance). Falsifier: failure, NaN, or either criterion.

## Changes

- The 54 Muon matrices are packed into 30 owner chunks of 3,145,728 elements (9 c_fc, 9 MLP projection, 9 QKV, 3×3 attention projection), one per rank. One bf16 reduce-scatter and one bf16 all-gather run per step. Each owner keeps fp32 master, rails and second moments for its chunk and runs one Anvil core.
- The vocab tables (wte, lm_head, value embedding) are ZeRO-1 row-sharded on LateGroupEMA's partition. Gradients use an fp32 reduce-scatter, kept fp32 because per-element AdamW would turn bf16 cancellation into sign flips. AdamW updates the owned rows with device-side bias correction, and weights are all-gathered in bf16.
- Live weights are bf16-rounded copies of the fp32 masters; the forward already casts them to bf16. LateGroupEMA samples the exact masters. Exact fp32 masters are all-gathered into the model before the checkpoint.
- Batch, schedule, data, model and inference are unchanged. Topology is 64-rank LNC2, seed 42, all 6,500 shards verified.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-600-01`; the ledger owns the numbers. Against 06's 600s control: 2,630 vs 2,260 updates (+16.4%), BPB 0.875454 vs 0.876985, CORE 0.149241 vs 0.153509 (−0.0043, inside the predeclared −0.005 allowance).

![Training loss and sampled step time](artifacts/probe-600-01-training.png)

## Analysis

[Attempt record](artifacts/probe-600-01.json), [log analysis](artifacts/probe-600-01-analysis.json) and [transfer receipt](artifacts/probe-600-01-transfer.json) (42 files, sizes/SHA256 verified over SSM tunnels) are linked. The [profile breakdown](artifacts/profile-01-breakdown.txt) comes from a separate, unscored 40-update capture run before the scored attempt. The profiled step fell from 261.8 to 231.8 ms and collectives from ~41 to ~12 ms. A 5–17 ms device-idle wait before the first collective of each step remains, with rank 0 early.

[CPU parity](artifacts/local-checks.json) on 4 Gloo ranks with exact dyadic gradients: fp32 packed Muon weights match the parent bit for bit, tables and small groups agree to 5e-7, and ranks agree. Early training losses diverge from 06 after step 3 (step 30: 6.100 vs 6.032), consistent with bf16 gradient averaging perturbing a chaotic early phase. The final BPB is better and CORE is lower within the allowance. Single seed 42; CORE at 600s has no repeat interval, so the CORE drop is not separable from noise at this budget.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed; provisionally selected as the parent for the 600s throughput campaign. Ledger decision stays pending: KEEP requires fresh 14,400s validation with joint scoring.

## Next Ideas

[18-async-loader](../18-async-loader/report.md) moves loader work off the training thread and removes per-step host syncs. The LM head (~45 ms/step) is next in 19. A multi-rank profile is needed to explain the remaining pre-collective wait.
