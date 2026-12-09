# Run 35: Four-expert top-1 MoE MLPs in nine of 19 blocks at width 1536

## Idea

Add parameters without adding per-token compute, on the best 1800 s probe so far. [42-width1536-fast](../42-width1536-fast/report.md) is the parent. The MLP of blocks 1, 3..., 17 becomes four relu² experts of the dense shape behind a Switch-style fp32 top-1 router; the other ten blocks stay dense. The model grows from 800.6M to 1,182.9M parameters with 800.6M active per token. This is the user's order of date withheld: the first-place entry holds a very large parameter count, so test whether MoE capacity pays on 42.

The experiment was first built on 31 at 16 blocks. That 31-based bring-up (01, [receipt](artifacts/bringup-01-devcheck-receipt.json) and [summary](artifacts/bringup-01-summary.json) kept) failed its single-core device checks. It is repaired in place on the 42 source; the old source is in Git history.

## Hypothesis

The experts learn enough more per update to pay for slower updates (device batch 8 × 2 accumulation, per-expert call overhead, 12.5% capacity padding), at 1800 s and more at four hours. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 42 `probe-1800-02` with both trusted scorers, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.814624;
- CORE at least 0.198654 (42 minus 0.005).

The falsifiers include a logged loss above 7.5 at update 20 and a sustained token-drop fraction above 5%.

## Changes

- `MOE_EXPERTS = 4` in `MOE_LAYERS` = blocks 1, 3..., 17; `MOE_CAPACITY = 1.125` (2,304 rows per expert at 8,192 tokens per micro-step). Top-1 picks the first maximal logit; the gate is its softmax probability.
- Training dispatches tokens into fixed-capacity expert batches in token order with an exact prefix count; overflow tokens keep only the residual. Dispatch, combine and backward are gathers. Experts run 42's unchanged FP8 MLP kernels, hidden recompute included.
- Switch balance loss 0.01 and z-loss 1e-3 enter only the router-logit gradient. Router AdamW, no weight decay, lr 3e-5 (see Results: 0.0075 collapsed the routing).
- Scoring runs every expert on every token and selects with `torch.where`: no capacity, causal, batch-independent.
- Device batch 8 × 2 accumulation. The MoE weights need a Muon owner-chunk multiple of 2 (59 chunks of 14,155,776 elements): the persistent fp32 gradient buffer grows by 1.7 GiB and the live weights by 1.4 GiB, which does not fit at batch 16 (42 peaks at 23.7 of 24 GiB per core).
- Dense blocks and expert 0 start bitwise equal to 42 (CPU check); the other experts and the routers are drawn after 42's parameters.

CPU checks: [local-checks.json](artifacts/local-checks.json), written by [check_candidate.py](support/check_candidate.py) on the server (full model, CPU only, stand-in kernels; not device evidence).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Device bring-up on date withheld, single core, unscored, by [device_check_moe.py](support/device_check_moe.py):

- **[bring-up 02](artifacts/bringup-02-devcheck-receipt.json) failed one gate.** Route, kernels (all-real rows, rows bitwise equal to the production dense shape), prep and bench passed. The layer item missed its predeclared same-kernel bound (grad_h 0.0177, grad_w1 0.0109 against 0.01) because the reference used a CPU fp32 gate while the device router runs at reduced precision. Its FP8-bound errors were 0.04–0.06, against 0.47 in bring-up 01.
- **[bring-up 03](artifacts/bringup-03-devcheck-receipt.json) passed all items** with the reference fixed to use the device router's own gate and the bound unchanged: same-kernel gradient errors about 1e-5. The 64-rank compile-only smoke passed (sampled device memory 21.7 GiB; memory-watch.json (`out/smoke/smoke-01/memory-watch.json`; local artifact)).
- The root cause of bring-up 01's 0.42 input-gradient error was not isolated. Its kernel test had its zero rows at the end of the batch (rows 4096–5119), so it could not see a defect there; the 42-based source with all-real rows passes. 01's gates differed from 02/03's in three recorded ways (see the plan's `recorded_changes_vs_bringup_01`).
- [Single-call timing](artifacts/bench-calls-01.json): one FP8 expert call costs 0.945 ms fixed plus 0.60 µs per row (forward alone 0.36 ms plus 0.20 µs per row). A dense MLP at 8,192 rows takes 5.84 ms forward and backward; a MoE layer takes 12.58 ms: 9.83 ms in four expert calls and 2.75 ms of routing, dispatch and combine.

**probe-1800-01 (stopped at update ~35).** Router lr was 0.0075. The step time was 0.92–0.95 s. The routing collapsed within four updates (top-expert share 1.000, 72% of tokens dropped, z-loss 24.5) and the loss rose from 9.83 at update 4 to 14.56 at update 20, which is the declared falsifier. [Step log](artifacts/probe-1800-01-steps.txt). Cause: Adam moves every router weight by about the learning rate per step, so a logit shifts by about lr × Σ|h| (≈ 0.8 × 1536 for the RMS-normed input), about 9 per step at 0.0075. The router lr is now 3e-5 (about 0.04 per step).

probe-1800-02 stopped in preflight (the validator rejected an evidence path under the `out/` symlink); no device work ran.

**probe-1800-03 (router lr 3e-5), launched timestamp withheld by the user session on the user's order.** It trained from fresh seed 42 on all 6,500 shards at 64 LNC2 ranks, with both trusted scorers complete. The routing stayed healthy throughout: top-expert share 0.27–0.31 (balanced is 0.25), balance loss 1.000–1.003, dropped tokens 1.3% at update 20 and 0.0% from about update 500, zero slot errors. [Record](artifacts/probe-1800-03-analysis.json), [transfer](artifacts/probe-1800-03-transfer.json) (59 files and the 4.4 GB archive verified over SSM tunnels), [training figure](artifacts/probe-1800-03-training.svg).

**1800 s:**

- **Updates** — 35 (MoE): 1,917; 42 (parent): 2,483; 33: 5,163
- **Step time (median)** — 35 (MoE): 0.93 s; 42 (parent): 0.71 s; 33: 0.34 s
- **BPB** — 35 (MoE): 0.823721; 42 (parent): 0.814624; 33: 0.821058
- **CORE** — 35 (MoE): 0.184717; 42 (parent): 0.203654; 33: 0.205378
- **Composite estimate*** — 35 (MoE): 1.066; 42 (parent): 0.900; 33: 0.908

\*3.16521·BPB − 7.23909·CORE − 0.20406 (the leaderboard fit, `AGENTS.md`); an estimate, not an official score.

Both predeclared bounds fail: BPB is 0.0091 above 42's, and CORE is 0.0190 below it (the bound was 0.198654). Single seed 42. The checkpoint is 4,731,442,883 bytes (1,182,850,610 parameters, within the allowance); CORE took 413 s.

**Limitation: this probe was charged more than 1,800 s.** The trainer's estimate is 1,854.3 s (42: 1,788.6 s), because the checkpoint finalization took about 65 s against the 15 s reserve (`CHECKPOINT_RESERVE_SECONDS`). `record_control.py` therefore refuses to record it as an 1800 s result (`charged_seconds_est <= budget`), and the budget slot is left unrecorded; the scores above are kept here and in `attempt_history` as non-conforming evidence. The overrun gave the MoE about 3% more updates than a conforming run, so it cannot explain the loss.

## Analysis

At equal updates the MoE learned more early: the logged loss was 0.047 nats below 42's at update 500 (3.104 vs 3.151) and 0.137 below 33's. Later equal-update comparisons are not valid, because the cooldown follows the wall clock: the MoE reached a learning-rate multiplier of 0.85 at update 990 while 42 was still at 1.0.

At 1800 s that did not pay for the cost. The 0.93 s update (42: 0.71 s, which also uses device batch 16 without accumulation) gave 23% fewer updates. Per layer and micro-step, one MoE layer costs 12.58 ms against 5.84 ms for the dense MLP, and [bench-calls-01](artifacts/bench-calls-01.json) separates it: each expert call has 0.945 ms of fixed cost (weight transposes and FP8 conversion in the kernels, launches), paid four times per layer, and about 2.75 ms goes to routing, dispatch and combine.

CORE fell more than BPB. Against 42 the largest per-task drops are CommonsenseQA (−0.16, 0.068 against 0.228), BoolQ (−0.085, to −0.252), Winograd (−0.073) and HellaSwag (−0.028); COPA (+0.040), OpenBookQA (+0.016) and language identification (+0.015) rose. CORE without BoolQ is 0.2055 against 42's 0.2213, so BoolQ variance does not explain the miss. CommonsenseQA and BoolQ both swung by more than 0.1 between earlier single-seed runs, so the per-task drops carry large noise.

The extra 382M expert parameters carry 3/4 of their weights idle per token, and 1800 s is too short for them to be trained.

## Conclusion

**Ledger decision:** `pending`.

Criterion failed on both BPB and CORE against 42; the MoE is not a new probe parent. This 1800 s probe cannot show whether MoE helps at four hours, where the early per-update gain could widen and the step cost matters less. A fresh four-hour run needs an explicit user order. Before any further MoE run the checkpoint reserve has to cover the real finalization time (about 65 s here).

## Next Ideas

- Raise `CHECKPOINT_RESERVE_SECONDS` to cover the 4.7 GB checkpoint's finalization (about 65 s) so a probe stays within its budget.
- Remove the per-call fixed cost: store the expert FP8 weights pre-transposed once per update so the forward, hidden-recompute and backward kernels skip their weight transposes and conversions. It also speeds the ten dense layers.
- Group the four expert calls into one kernel launch and one weight-gradient launch.
- Expert parallelism or sharded experts for a much larger total parameter count; replicated experts cost 9 bytes of device memory per parameter.
