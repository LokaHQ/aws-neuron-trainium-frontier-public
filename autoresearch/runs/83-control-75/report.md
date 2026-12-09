# Run 83: Local four-hour control of run 75's submitted source

## Idea

On date withheld the collaborator agreed to a plan for the remaining capacity block whose first device slot is a control: run the exact trainer the organizer scored as our rank-2 entry, [run 75](../75-hostmem-4gram/report.md) (`sub-b34e061a-rq1`, BPB 0.728845630 / CORE 0.302579932), for the full 14400 s on the date withheld host with both pinned scorers. The source is the submitted package's `train.py` (`b68fea87…`, device batch 16, 1,048,576-token updates, in-source allocator and LNC2 settings, frozen inference-only fp32), not the canonical batch-32 file; run 82's `base-profile-01` already executed these bytes on this host for 262 updates at a 734 ms median. The [plan](artifacts/experiment-plan.json) pins hashes, topology, schedule, costs, the compliance section and the decision criterion.

We have official numbers for run 75 but no local checkpoint of it. Local-to-official offsets have varied between runs (46: +0.0018 BPB / −0.0048 CORE; 31: −0.0012 / −0.0015), and the planned candidates (a larger dense backbone, memory addressing at fixed capacity) need a matched four-hour comparison on this machine rather than a comparison against organizer scores. The control also yields per-task CORE scores for design selection, which the date withheld clarification allows, and tests the training, scoring and handoff pipeline end to end on the fresh host.

## Hypothesis

The control reproduces the official entry locally: training completes inside the charged budget with a compliant checkpoint, local BPB and CORE fall within the previously observed offsets of the official values, and the median update time matches 734 ms. Falsifier: a failed attempt, an unscorable checkpoint, or local scores more than 0.01 BPB or 0.015 CORE from the official ones, which would mean the local pipeline cannot stand in for the organizer's. Prerequisites: a free device after run 82's probes, a passing workspace validation (currently blocked by run 82's missing ledger row), the verified 6,500-shard corpus and at least 500 GB free in `/dev/shm`. Cost: about 4.5 h of the shared device, 344 GB of host memory during training and about 72 GB of checkpoint storage. Protocol: [campaign protocol](../../AGENTS.md#run-protocol), seed 42, four-hour budget, standalone schedule.

## Changes

None against the submitted package. [support/check_candidate.py](support/check_candidate.py) verifies that `train.py` and `inference.py` are byte-identical to the files in run 75's [submission ZIP](../75-hostmem-4gram/artifacts/submission-20261017-01.zip), that the only differences from canonical run 75 are the known packaging edits, and that `prepare.py check` passes with the official launch command; it writes [local-checks.json](artifacts/local-checks.json). [support/run_control.sh](support/run_control.sh) is run 59's launcher adapted to this run: preflight log, graph and workspace validation, corpus verification, hash and device-idle guards, the host-memory `/dev/shm` root, training with the package's own batch settings passed explicitly, then public BPB and [CORE](support/evaluate_core.sh) with the pinned bundle. It posts CLAIM and DONE lines to the shared coordination file. Its preflight uses [validate_workspace.py](support/validate_workspace.py), which runs the repository validation and, only when sibling run folders lack a ledger row (run 82 at preparation time), repeats the full validation on a copy without those folders and records the exclusion. [wait_and_launch.sh](support/wait_and_launch.sh) arms the launch: it waits until no process holds a Neuron device, then starts the launcher in a detached tmux session.

Horizon settings are the package's: 20 warmup updates, cooldown over the final 50% of the charged budget to a 2% floor, late EMA from 90% with a 5% half-life, 90 s of finalization reserve. The optional 1800 s probe slot uses the same source and launcher; the four-hour run is the deliverable.

## Results

**Ledger status:** `interrupted`. **Analysis stage:** `smoke`.

**Attempt `full-14400-01` was interrupted at update 941; no checkpoint, BPB or CORE exists.** It launched at time withheld on date withheld, 60 s after run 82's probe released the device, with the filtered preflight validation, the 6,500-shard corpus check and all guards passing. First-step compilation took 244.68 s, the charged clock reset at update 4, and the logged update time was 0.73 s (median over 93 logged rows from update 20, range 0.71-0.76). Losses were 6.6179 at update 20, 4.0186 at 100, 3.0385 at 500 and 2.8192 at 900; the first two are identical to run 82's `base-profile-01` of the same source bytes on this host. At time withheld the user's session posted a stop notice giving run 82 device priority by the user's order and sent SIGTERM; torchrun exited with signal 15 at time withheld in the training phase. The [attempt record](artifacts/full-14400-01.json) preserves the launch identity, measurements, the coordination lines and the trainer's exit evidence; the raw attempt outputs stay under `out/full/full-14400-01` on the instance-store mount, and the host-memory shared memory was released by the launcher's exit trap. The 14400 ledger slot remains null.

## Analysis

The 941 completed updates establish three things and nothing more: the submitted package trains on this host at the 734 ms update time run 82 measured; its loss trajectory is deterministic for this seed and data order (identical to run 82's profile at matched updates); and the launcher, the filtered preflight validation, the guards and the coordination posts work end to end. The stop was external, so it says nothing about the recipe. A relaunch must use the new identity `full-14400-02`, after an explicit order and a device window agreed with the user, because the stop notice asks for no waiter until then.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

INTERRUPTED (attempt 01, external stop at update 941); the control measurement is still owed. As a control this run changes no parent; it fixes the local four-hour reference that experiments 84 and 85 are compared against.

## Next Ideas

Pending evidence. The agreed queue continues with a larger dense backbone on this recipe (84) and memory addressing at fixed capacity (85); both are compared against this attempt at the same budget.
