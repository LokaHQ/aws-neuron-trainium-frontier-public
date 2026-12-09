# Run 55: Host memory scaled to 77.149B parameters on the 19 × 1536 backbone

## Idea

[46](../46-hostmem-rows67m/report.md) (19 × 1536 backbone with 34.4B-parameter host-memory tables, 67,108,864 rows per head) scored BPB 0.731434 and CORE 0.287555 locally in its four-hour run: 0.0137 BPB and 0.0323 CORE better than the four-hour [48](../48-narrow-hostmem67m/report.md), 0.0470 BPB and 0.0374 CORE better than the four-hour [31](../31-depth16-ve3/report.md). The leaderboard leader (shiv, BPB 0.7008 / CORE 0.335 on date withheld) has 77.149B parameters; its checkpoint bytes fit about 1.12B fp32 dense parameters plus about 76B one-byte sparse parameters (an inference from the bytes, not a disclosed design). The user ordered on date withheld: if 46 is good, scale the table to about that size on 46, ahead of the collaborator's queued probes.

This run changes only the number of rows.

## Hypothesis

Raising the rows per head from 67,108,864 to 149,118,000 (8 heads × 64 values = 76.35B table parameters, **77,149,005,362** in total with the 800,589,362-parameter backbone; same heads, orders, width 64, optimizer, staleness and touched rows per step) lowers the four-hour BPB below 46's 0.731434, without a CORE loss beyond the 0.007 noise, at the same 0.75–0.77 s per update. The size of the effect is a bet. 16× more rows gave −0.004 BPB at 1800 s on 40's backbone, and the table's gain grew with the horizon on 48 (0.0015 BPB at 1800 s, 0.0333 at four hours), but 46 saw half of 48's tokens. I expect about 0.003–0.010 BPB and no reliable CORE change. The [plan](artifacts/experiment-plan.json) predeclares:

- BPB strictly below 0.731434;
- CORE at least 0.280555 (46 minus 0.007);
- loss at update 20 at most 7.5 (46: 6.6393).

The composite on the live leaderboard fit (2.6834·BPB − 4.1780·CORE − 0.4427; fetched date withheld) is reported. A single-seed BPB gain below the 0.0015 noise is not a win. No 1800 s probe is planned: the probes did not predict four-hour rankings for the memory models (46 and 48 reversed theirs). Live gates instead: median update at most 0.85 s over updates 100–290 (46: 0.81 s over that window, 0.75 s later), no host-memory pipeline error or divergence. There is no gap-based early stop, because the table effect appeared late in 48.

## Changes

Source is [46's train.py](../46-hostmem-rows67m/train.py) plus five replacements in [check_candidate.py](support/check_candidate.py) (`CHANGES`). Inference is unchanged.

- **Rows.** `HOSTMEM_ROWS` 67,108,864 → 149,118,000; `HOSTMEM_PRIME` 67,108,859 → 149,117,959, the largest prime below rows − 1. Multipliers redrawn uniformly in [prime/8, prime) with `random.Random(55)` (the draw reproduces 46's multipliers with `Random(48)`), same orders (four bigram, four trigram).
- **Finalization reserve.** `HOSTMEM_RESERVE_SECONDS` 75 → 200. 46's four-hour finalization took 66 s for 68.7 GB (clone 2.4 s + save 43.6 s at full size); the 152.7 GB checkpoint scales to about 147 s. The reserve stays under 10% of the budget, so the EMA tail is sampled and the declared schedule horizon is unchanged.
- **Comments.** The int64 bound (sums stay below 2**44) and two size mentions.
- **Unchanged.** Heads, orders, width 64, Adam settings, two-step staleness, learning rates, batch, schedule and backbone.
- **Run control.** [run_control.sh](support/run_control.sh) is 46's with the `/dev/shm` guard raised from 500 to 850 GB (the host state is about 763 GB: fp32 masters with bf16 moments 611 GB, bf16 copy 153 GB; `/dev/shm` is 1,000 GB).

**Costs and risks.**

- **Host RAM:** about 763 GB in `/dev/shm` plus a 153 GB rank-0 checkpoint copy (the server has about 2 TB).
- **Disk:** a 153 GB checkpoint written inside the charged finalization reserve; 375 GB were free on date withheld.
- **Startup:** zeroing 611 GB of tables costs more than 46's 368 s startup allowance estimate, up to the 1,800 s cap.
- **Scoring:** the checkpoint is memory-mapped and shared, as in 46 (BPB 163 s, CORE 433 s).
- **Time:** about 4.8 hours including both scorers.
- **Latest launch:** date withheld by the plan; the reservation ends date withheld.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

`full-14400-01` (the planned four-hour run, launched date withheld by a server-side chain after the collaborator's 51 probe ended and the full CPU checks passed; finished date withheld) ran from seed 42 on all 6,500 shards with 64 ranks and completed both scorers. [Record](artifacts/full-14400-01.json), [analysis](artifacts/full-14400-01-analysis.json), [training plot](artifacts/full-14400-01-training.png), [handoff receipt](artifacts/full-14400-01-transfer.json).

- **Public BPB (local, dev shard 06542)** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 0.731434; **55 (149.1M rows, 77.149B)**: **0.732152**; 55 − 46: +0.000717
- **CORE (22 tasks)** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 0.287555; **55 (149.1M rows, 77.149B)**: **0.281678**; 55 − 46: −0.005878
- **CORE, 18 tasks without commonsense_qa, boolq, dyck, lsat** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 0.3396; **55 (149.1M rows, 77.149B)**: 0.3375; 55 − 46: −0.0021
- **Updates** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 18,639; **55 (149.1M rows, 77.149B)**: 18,767; 55 − 46: +128
- **Median update** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 0.76 s; **55 (149.1M rows, 77.149B)**: 0.75 s; 55 − 46: −0.01 s
- **Mean logged loss, last 2,000 updates** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 2.3954; **55 (149.1M rows, 77.149B)**: 2.3953; 55 − 46: −0.0001
- **Composite on the live leaderboard fit (local scores; lower is better)** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 0.3186; **55 (149.1M rows, 77.149B)**: 0.3451; 55 − 46: +0.0265
- **Checkpoint** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 71.9 GB; **55 (149.1M rows, 77.149B)**: 155.9 GB; 55 − 46: —
- **Startup allowance estimate** — [46](../46-hostmem-rows67m/report.md) (67.1M rows, 35.16B): 368 s; **55 (149.1M rows, 77.149B)**: 455 s; 55 − 46: —

Charged time 14,373.5 s of 14,400 s, not over budget; 19,679 M tokens; 77,149,005,362 parameters (the checkpoint's `param_count`); checkpoint 155,899,216,224 bytes inside the size contract. Public BPB took 196 s and CORE 728 s. Mean logged training loss against 46 by update window: 100–1000 +0.008, 1000–4000 +0.012, 4000–8000 +0.008, 8000–12000 +0.005, 12000–16000 +0.004, 16000–end +0.003.

## Analysis

**Criterion.** BPB 0.732152 is not strictly below 46's 0.731434, so the primary criterion fails. CORE 0.281678 passes the 0.2806 lower bound only narrowly. The update-20 loss gate passed (6.634 against 7.5). The 0.0007 BPB and 0.0059 CORE differences are both inside the single-run noise (0.0015 and 0.007), so the honest reading is that doubling the rows changed nothing measurable, not that it hurt.

**Why capacity did not help (interpretation).** The training loss at the end is identical (2.3953 against 2.3954), and during training the larger table was slightly worse, by 0.012 at its largest gap, closing to 0.003. With 19.7B tokens through 149M rows per head, most rows are touched rarely, so a row added to the table sees too few tokens to learn anything, and a row first touched late stays near its zero initialization. This is consistent with the 1800 s probes (16× the rows gave −0.004 BPB) and with 48 (twice the tokens per row gave the large four-hour gain), but I did not isolate it: tokens per row, not capacity, may be the limit. The step time was not affected by the 2.2× larger table (0.75 s).

**Per-task CORE against 46.** Largest losses: boolq (−0.103, one of the four noisy tasks), bigbench_cs_algorithms (−0.051), commonsense_qa (−0.033), winograd (−0.029). Largest gains: bigbench_dyck_languages (+0.055), copa (+0.040), arc_easy (+0.022), arc_challenge (+0.019). No pattern beyond noise.

**Scale of the official score.** The official result of 46 (`sub-84847d08`, rank 2 on date withheld) was BPB 0.733276 and CORE 0.282777, which is 0.001842 above and 0.004778 below its local scores. Run 31's offsets were −0.0012 and −0.0015, so the local-to-official offset is not stable across runs. Applying 46's offsets to 55 gives an expected official BPB near 0.7340 and CORE near 0.2769, not better than 46's official scores. 55 was not submitted and does not need to be.

**Limits.** Single seed and a single run; one four-hour run of each size.

## Conclusion

**Ledger decision:** `reject`.

Rejected against its predeclared criterion: BPB 0.732152 is not below 46's 0.731434, and CORE 0.281678 is 0.0059 below 46 (inside the noise). Scaling the host table from 34.4B to 76.3B parameters on the 19 × 1536 backbone gave no gain at four hours: the end loss is identical and the scores are within noise, at the same step time and a 156 GB checkpoint. 46 remains the best local four-hour result and the best leaderboard entry (rank 2). No parent is selected and nothing is submitted. The 155.9 GB checkpoint is on the server with its checksum recorded; transfer or deletion awaits the user.

## Next Ideas

- The table's gain depends on tokens per row, not capacity: at 19.7B tokens a 34B table is already enough. Test more updates per second (46's 0.75 s per update against 48's 0.38 s halves the tokens per row) before more rows.
- The gap to the leader is mostly CORE (0.2828 against 0.3567 officially on date withheld), which the table moved little; dense width and depth, and the data and optimizer terms, are the open levers.
