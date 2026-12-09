# Run 84: Run 75's package with all memory heads sharing ASCII case

## Idea

Rebuild [run 78](../78-hostmem-case-all/report.md)'s mechanism on the official rank-2 entry, [run 75](../75-hostmem-4gram/report.md) (`sub-b34e061a-rq1`, BPB 0.728845630 / CORE 0.302579932), whose exact submitted package is the control [83](../83-control-75/report.md). All eight host-memory heads hash canonical token IDs that share exact ASCII byte case, so case variants of a word pool their gradient updates into one learned row at unchanged capacity. Run 77, the half-head version on run 62, failed in the organizer's run with `bad loss detected: 10.397`; run 78 was prepared on run 62 and never executed. Prepared on date withheld under the collaborator's autonomous-continuation authorization; number 84 was claimed in the coordination file. The [plan](artifacts/experiment-plan.json) pins hashes, topology, schedule, budgets, costs, the compliance section and the gates.

## Hypothesis

Pooling case variants gives the 2/3/4-gram memory rows more useful updates within four hours and improves held-out BPB and/or CORE against the matched control 83 at unchanged learned capacity. Falsifier: a higher composite than 83 on the local fit, or CORE below 83 by more than noise (0.007). Prerequisite: a 600 s probe that does not reproduce run 77's failure. The trainer's guard stops when any rank sees a NaN or a loss above 100 and prints rank 0's loss, so run 77's message means another rank blew up in the first updates while rank 0 was still near its initial loss; the probe keeps every rank's log. Budget: 600 s probe with both scorers, then 14400 s; seed 42; [campaign protocol](../../AGENTS.md#run-protocol).

## Changes

[support/render_candidate.py](support/render_candidate.py) applies run 78's exact edits to the run 75 package bytes (`b68fea87…`): `HOSTMEM_CASE_HEADS = (0, 1, 2, 3, 4, 5, 6, 7)`, the embedded SHA-checked 32,768-entry map generated from the SHA-verified fixed tokenizer (exact ASCII lowercase equivalence; spaces, punctuation, digits, boundaries, non-ASCII and special IDs stay exact), `hostmem_rows` hashing canonical IDs for the selected heads in both the training loader and the scoring path, and `HostKeyMap`, a persistent int32 CPU buffer `hostmem_keys.ids` of 131,072 bytes counted under the non-parameter allowance. Everything else is the package: dense model, kernels, optimizer, schedule, run 62's data selection, inference and the frozen inference-only fp32.

CPU evidence: [local-checks.json](artifacts/local-checks.json) from run 78's [check script](support/check_candidate.py) (vocabulary classes, causal hashing, parent isolation against the run 75 package, the three-update asynchronous host pipeline and the 64-rank shared-array simulation against dense Adam), and [local-checks-main.json](artifacts/local-checks-main.json) from [check_main_cpu.py](support/check_main_cpu.py), a two-rank CPU end-to-end training of the unchanged `main()` with the case map on real permitted shards (tiny model), recording every logged loss, finiteness, learning progress and the key map in the checkpoint. The [launcher](support/run_control.sh) is run 83's with a 600 s budget; [wait_and_launch.sh](support/wait_and_launch.sh) applies the device-sharing policy.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Not run. The probe and the full run each produce a checkpoint scored with both pinned scorers; results go to the matching ledger slots.

## Analysis

Pending execution. For the probe: every rank's loss finiteness, the update-20 and update-100 losses against 83's 6.6179 and 4.0186 (same data order), hostmem order and timing, both scores. For the full run: BPB, CORE and per-task CORE against 83's four-hour attempt on the local composite fit.

## Conclusion

**Ledger decision:** `pending`.

Pending execution.

## Next Ideas

Pending evidence. If the probe reproduces run 77's failure, the rank-level logs decide between a key-range fault and a pooled-update overflow before any further case-sharing work.
