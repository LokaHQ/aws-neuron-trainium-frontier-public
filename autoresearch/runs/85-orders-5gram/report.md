# Run 85: Run 75's package with two 5-gram memory heads

## Idea

[Run 75](../75-hostmem-4gram/report.md)'s two 4-gram host-memory heads produced the largest official CORE gain among the memory variants, +0.0127 over run 62 at −0.0027 BPB. This candidate extends the memory's context once more on the exact submitted package of that entry (the control [83](../83-control-75/report.md)): the two remaining trigram heads (6 and 7) become 5-gram heads with fresh seeded multipliers, so the eight heads cover orders 2, 2, 4, 4, 3, 3, 5, 5 at unchanged rows, values, parameters and host work per step. Prepared on date withheld under the collaborator's autonomous-continuation authorization; number 85 was claimed in the coordination file. The [plan](artifacts/experiment-plan.json) pins hashes, topology, schedule, costs, the compliance section and the decision criterion.

## Hypothesis

Longer memory contexts that the on-device bigram tables cannot see raise CORE and lower BPB against the matched control 83 at unchanged capacity, as the 4-gram heads did. Falsifier: a higher composite than 83 on the local fit, or CORE below 83 by more than noise (0.007). Prior evidence is weak: the date withheld overnight screen measured about −0.002 matched-update loss for orders 2,2,3,3,4,4,5,5 at 1800 s, and run 79's CORE regression changed rows and multipliers at the same time. Budget: 14400 s with both pinned scorers, seed 42; [campaign protocol](../../AGENTS.md#run-protocol).

## Changes

One statement: `HOSTMEM_HEADS` heads 6 and 7 become five-multiplier tuples drawn by `random.Random(85).randrange(prime // 8, prime)`; everything else is the run 75 package byte for byte. [support/check_candidate.py](support/check_candidate.py) (run 75's checks) verifies that the source is the parent plus that one edit, that inference, configuration and device-side optimizer groups equal the parent's apart from the hash specification, that every host-memory row matches a brute-force recomputation for all eight heads, that the schedule is unchanged, and that `prepare.py check` passes with the official launch command; results in [local-checks.json](artifacts/local-checks.json). The [launcher](support/run_control.sh) and [waiter](support/wait_and_launch.sh) are run 84's under this run's name.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Not run. The four-hour checkpoint will be scored with both pinned scorers and recorded in the 14400 slot.

## Analysis

Pending execution. Compare BPB, CORE and per-task CORE with 83's four-hour attempt on the local composite fit; the update-20 loss should match 83's apart from the memory keys.

## Conclusion

**Ledger decision:** `pending`.

Pending execution.

## Next Ideas

Pending evidence. If 5-gram heads help, a skip-gram key (t−2, t) is the next cheap addressing change; if they hurt, the 4-gram pair stays the longest useful context at this row count.
