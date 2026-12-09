# Run 59: 46 with a longer late-EMA half-life

## Idea

Use a longer late-EMA half-life on the best four-hour configuration, [46-hostmem-rows67m](../46-hostmem-rows67m/report.md) (19 x 1536 with 34B host-memory parameters; official BPB 0.733447, CORE 0.286725, 2nd in the original report's leaderboard snapshot):

a half-life of 5% of the budget instead of 2%, from [54-ema-halflife05](../54-ema-halflife05/report.md) (BPB 0.820843 vs 33's 0.821058, inside the 0.0013 noise). `58-hostmem-tuned` combined it with a 1.25x matrix rate and diverged at update 20 because of the rate. The EMA alone only changes the saved weights, so training is 46's bitwise. Agreed by the collaborator and the user on date withheld.

## Hypothesis

At 14400 s the longer averaging lowers BPB against 46's `full-14400-01` without losing CORE. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.731434 (46's local four-hour BPB);
- CORE at least 0.277555 (46 - 0.01);
- loss at update 20 at most 7.5 (expected: 46's 6.6393 exactly).

## Changes

- `LateGroupEMA` half-life default 0.05 (46: 0.02).
- Everything else is 46's source, run control and launch, including the allocator setting and the 2**26-row host memory.
- CPU checks in [local-checks.json](artifacts/local-checks.json).

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Official submission `sub-e10ca616` maps to this run in the [colleague-confirmed submission map](../62-data-select/artifacts/official-submission-mapping-20261016.json), supplied by the user on date withheld. Its reported platform status is **SCORED**; this is a status snapshot, separate from local training/evaluation results. The supplied BPB is0.7340 (rounded); “rejected” is the colleague’s decision label. Existing local metrics and decision are retained.

`full-14400-01`: criterion passed. Its [record](artifacts/full-14400-01.json), [analysis](artifacts/full-14400-01-analysis.json), [training curve](artifacts/full-14400-01-training.svg) and checksum-verified [transfer](artifacts/full-14400-01-transfer.json) are exported. The collaborator submitted it as `sub-e10ca616`; the supplied platform snapshot reports it scored at rounded BPB0.7340.

**14400 s:**

- **Public BPB** — 59: **0.730645**; 46 `full-14400-01`: 0.731434; Bound: below 0.731434
- **CORE** — 59: 0.291201; 46 `full-14400-01`: 0.287555; Bound: at least 0.277555
- **Composite estimate (time withheld fit)** — 59: 0.3498; 46 `full-14400-01`: 0.3649; Bound: —
- **Updates** — 59: 19,073; 46 `full-14400-01`: 18,639; Bound: —
- **Median step** — 59: 0.74 s; 46 `full-14400-01`: 0.75 s; Bound: —
- **Loss at update 20** — 59: 6.6393; 46 `full-14400-01`: 6.6393; Bound: at most 7.5

Checkpoint `final.pt`: 71,921,860,960 bytes, sha256 `734d9ad06ebabd13811ea8eaef46b86fa2bd069a748709120ad26c8dce3942f8`.

## Analysis

date withheld reconciliation: the imported report originally listed run46 as18,638 updates; its canonical record and ledger say18,639. The table and update difference now use that record. terminal source/evidence receipt reverified the server checkpoint SHA256 above and copied the stopped-run logs. The checkpoint was omitted from this information-only transfer; it is not present in this local checkout. The export exclusion reason describes the combined storage limit (59 plus 61 require 212.85 GB, versus about 107 GB free), rather than run 59 individually exceeding available space.

The trainer prints a hard-coded `half_life_fraction=0.02` in its summary. Executed source sets `LateGroupEMA`'s default to `0.05` and constructs it without an override; the printed value is stale logging. Raw logs and the previous result record remain unchanged.

Local backup scope: source and evidence snapshot for run 62's ancestry. This copy contains no run 59 checkpoint. The original server report and its prior transfer record are preserved in the backup metadata; the background reference to run 58 is plain text because that run is outside the copied scope.

The loss matched 46 exactly through update 5,000. After that the time-based schedule diverged slightly, because 59's steps ran a little faster (0.74 s vs 0.75 s median). 59 finished with +434 updates (+2.3%), and its logged loss at matched updates was 0.003-0.006 higher, since its learning rate was still slightly higher at the same update.

The gain therefore cannot be attributed to the EMA alone. An exact 1800 s repeat showed that a 2.6% difference in updates moves BPB by about 0.0013, which is comparable to 59's -0.0008. CORE +0.0036 is inside the 0.0068 single-run noise. The result is a pass by the predeclared rule, and a tie on the evidence.

## Conclusion

**Ledger decision:** `pending`.

Criterion passed: 59 is the best local four-hour result, and the collaborator submitted it. The EMA change is safe at four hours, but its effect is not resolved against update-count jitter.

## Next Ideas

- The colleague reports official BPB0.7340 for `sub-e10ca616`; obtain the complete official CORE/composite before comparing organizer results.
- Separating the EMA from the update count needs a matched-update comparison (a fixed step budget), not another time-budgeted run.
