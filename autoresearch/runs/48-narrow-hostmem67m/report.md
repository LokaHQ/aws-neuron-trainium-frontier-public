# Run 48: Narrow fast backbone with 67.1M-row host memory

## Idea

Two findings from the last night's probes. First, [46](../46-hostmem-rows67m/report.md) showed that 16× more rows lower the loss further than [43](../43-width1536-hostmem/report.md) at no step-time cost. Second, on the wide 19 × 1536 backbone every memory variant (44, 48 and [47](../47-hostmem-gated/report.md)) has a lower CORE than [42](../42-width1536-fast/report.md) by 0.011 to 0.021, and at the leaderboard's weighting (0.001 CORE is worth 0.0019 BPB) that outweighs the BPB gain. On the narrow fast backbone, [40](../40-hostmem/report.md) (2.15B memory, 4.19M rows) lowered BPB by 0.0043 with CORE flat (0.2050 against 0.2054) and has the best 18-task CORE of any memory run. This run combines them: 40's recipe with the big table. Nothing about the leader's method is public.

## Hypothesis

40 with 67,108,864 rows per head (8 heads × 64 = 34.4B table parameters, 34.76B in total) lowers BPB by at least 0.003 against 40 with CORE not more than 0.005 below 40, at a median update of at most 0.45 s (40: 0.38 s). The [plan](artifacts/experiment-plan.json) predeclares: BPB at most 0.813748, CORE at least 0.200028, loss at update 20 at most 7.5. The composite proxy is reported (40: 0.8984; 31: 0.8956; 42: 0.8996). Early screen against 40's mean logged loss (100–300: 3.5768, 300–600: 3.2211, 600–1000: 3.0392, 1000–2000: 2.9257): stop if the 600–1000 gap is not at least 0.005 lower, or on divergence, OOM, a pipeline error or a median update above 0.45 s.

## Changes

Source is [40's train.py](../40-hostmem/train.py) plus five replacements appended to the `CHANGES` of [check_candidate.py](support/check_candidate.py): rows 67,108,864 and prime 67,108,859 with the multipliers of 48, `HostEmbedding` and the CPU-side lookup so the scoring tables stay in host memory, and a 75 s finalization reserve. Everything else is 40's.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

[CPU checks](artifacts/local-checks.json) passed (source, hash, model, exchange, checkpoint, main, contract at full size: 34.76B parameters, a 70.3 GB checkpoint inside the size cap).

`probe-1800-01` ran fresh from seed 42 on all 6,500 shards with 64 ranks and completed both scorers. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [handoff receipt](artifacts/probe-1800-01-transfer.json).

- **Public BPB** — 33 (no memory): 0.821058; 40 (4.19M rows): 0.816748; **56 (67.1M rows)**: **0.815232**; 42 (wide, no memory): 0.814624
- **CORE** — 33 (no memory): 0.205378; 40 (4.19M rows): 0.205028; **56 (67.1M rows)**: 0.198566; 42 (wide, no memory): 0.203654
- **CORE, 18 tasks without commonsense_qa, boolq, dyck, lsat** — 33 (no memory): 0.2433; 40 (4.19M rows): 0.2454; **56 (67.1M rows)**: 0.2371; 42 (wide, no memory): 0.2382
- **Updates** — 33 (no memory): 5,163; 40 (4.19M rows): 4,582; **56 (67.1M rows)**: 4,403; 42 (wide, no memory): 2,483
- **Median update** — 33 (no memory): 0.34 s; 40 (4.19M rows): 0.38 s; **56 (67.1M rows)**: 0.38 s; 42 (wide, no memory): 0.71 s
- **Composite proxy (lower is better)** — 33 (no memory): 0.9085; 40 (4.19M rows): 0.8984; **56 (67.1M rows)**: 0.9277; 42 (wide, no memory): 0.8996

Charged time 1,780.4 s of 1,800 s; EMA tail sampled; 70,330,117,532-byte checkpoint. Mean logged training loss against 40 at matched updates: 100–300 −0.010, 300–600 −0.013, 600–1000 −0.012, 1000–2000 −0.009, 2000–3000 −0.012, 3000–4400 −0.011.

`full-14400-01` (fresh 14400 s validation, launched date withheld by the user's explicit order, not a criterion-driven escalation) ran from seed 42 on all 6,500 shards with 64 ranks and completed both scorers. [Record](artifacts/full-14400-01.json), [analysis](artifacts/full-14400-01-analysis.json), [training plot](artifacts/full-14400-01-training.png), [handoff receipt](artifacts/full-14400-01-transfer.json).

- **Public BPB (local, dev shard 06542)** — 31 (narrow, no memory, 14400 s): 0.778463; **48 (14400 s)**: **0.745171**; Difference: −0.033292
- **CORE (22 tasks)** — 31 (narrow, no memory, 14400 s): 0.250173; **48 (14400 s)**: **0.255280**; Difference: +0.005108
- **CORE, 18 tasks without commonsense_qa, boolq, dyck, lsat** — 31 (narrow, no memory, 14400 s): 0.2901; **48 (14400 s)**: 0.3027; Difference: +0.0126
- **Updates** — 31 (narrow, no memory, 14400 s): 43,927; **48 (14400 s)**: 36,893; Difference: −7,034
- **Median update** — 31 (narrow, no memory, 14400 s): 0.32 s; **48 (14400 s)**: 0.38 s; Difference: +0.06 s
- **Last 2,000 updates, mean logged loss** — 31 (narrow, no memory, 14400 s): 2.531; **48 (14400 s)**: 2.427; Difference: −0.104
- **Composite proxy (stale date withheld fit, local scores; lower is better)** — 31 (narrow, no memory, 14400 s): 0.5584; **48 (14400 s)**: 0.4399; Difference: −0.1185

Charged time 14,376.5 s of 14,400 s, not over budget; 38,685 M tokens against 31's 46,061 M; checkpoint 70,330,117,532 bytes (34.76B parameters), SHA256 `c9c66668baaaa4aec86914cb880d41dda5df542e8487b5cad4fb1ba891a9357d` on the server. Public BPB took 142 s and CORE 446 s. Mean logged training loss against 31 at matched updates: 100–1000 −0.056, 1000–4000 −0.058, 4000–8000 −0.065, 8000–16000 −0.082, 16000–20000 −0.108, 20000–28000 −0.148 (inflated by the earlier cooldown of the shorter run).

## Analysis

### Provenance notes

> Renumbered on date withheld (was `56-narrow-hostmem67m`): experiments without a score were removed and the scored ones renumbered. Bare run numbers in the prose below use the numbering before that date; links and ids are updated. Mapping: renumbering-2026-10-14.md.

**Criterion.** BPB 0.815232 is 0.0015 below 40 and misses the −0.003 bound (at most 0.813748). CORE 0.198566 is 0.0065 below 40 and misses its bound (at least 0.200028). The probe fails on both, though the median update stayed at 0.38 s and the loss gap held.

**The rows lower the loss steadily but BPB moves only partly.** The training loss was 0.009 to 0.013 lower than 40's in every window from update 100 to the end, at unchanged step time. That loss gap is worth about 0.0034 BPB at the training-stream ratio, and the held-out BPB gain was 0.0015, so about half of it transferred (as in 48). It makes 56 0.0058 better than 33 (no memory) but only level with 42 (0.0006 behind).

**CORE.** The 18-task CORE without the four noisiest tasks is 0.2371 against 40's 0.2454 and 42's 0.2382. Single-run CORE differences near 0.01 are within the run-to-run noise: 41 and 42, the same architecture with an 11% difference in updates, differ by 0.011 (0.1926 and 0.2037). The loss in CORE therefore cannot be attributed to the table with confidence, and it moves the composite proxy from 0.8984 (40) to 0.9277.

**Limits.** Single seed; one 1800 s probe; most rows are touched few times in 4.6B tokens.

**Four-hour result.** The table's effect does grow with the horizon. At 1800 s a loss gap of 0.011 against 40 gave 0.0015 BPB; at 14400 s the loss gap against 31 is 0.104 over the last 2,000 updates and the held-out gain is 0.0333 BPB, which is the full transfer at about 0.32 BPB per nat (derived from 31's own end loss and BPB). This is larger than my forecast before the run (at most 0.01 BPB), which rested on the 1800 s transfer of about one half. The BPB gain is far outside the measured single-run noise (0.0015). The CORE gain of 0.0051 is inside the CORE noise (0.007) taken alone. The 18-task CORE (+0.0126) and the per-task movement point the same way: the largest gains against 31 are knowledge-recall tasks (bigbench_qa_wikidata +0.093, jeopardy +0.044, bigbench_cs_algorithms +0.043, bigbench_repeat_copy_logic +0.031) and the largest losses are commonsense_qa (−0.152, one of the four noisy tasks), winograd (−0.051), squad (−0.018) and coqa (−0.014). A 34B-row n-gram table plausibly helps recall, but this is one seed and one run.

**Scale of the official score.** For 31 the official scores were 0.001158 BPB and 0.001503 CORE below the local ones. Applying the same offsets to 48 gives an expected official BPB near 0.744 and CORE near 0.2538. That is an estimate from one run, not a measurement; 48 has not been submitted.

**Limits of the four-hour result.** One seed, one 14400 s run against one four-hour control of a different, smaller step time (0.32 s against 0.38 s, 7,034 fewer updates). The comparison is with 31 (no memory); it is not a controlled ablation of the table on the same backbone. Whether the table, not the 40-recipe changes, accounts for the whole gain follows from the 1800 s comparison against 40 only at the loss level.

## Conclusion

**Ledger decision:** `pending`.

The 1800 s probe was rejected: BPB 0.815232 and CORE 0.198566, both below their predeclared bounds, and 48 is not a selected parent on that basis. The user then ordered a fresh 14400 s validation, which finished on date withheld: **local BPB 0.745171 and CORE 0.255280**, 0.0333 BPB better and 0.0051 CORE higher than the four-hour 31 (0.778463 / 0.250173). Decision is left to the user (no parent selected, nothing submitted). The 70.3 GB checkpoint is on the server with its checksum recorded; transfer or deletion awaits the user.

## Next Ideas

- The first-touch step of the memory rows is the one optimizer knob that has not been tested (57 (run removed date withheld), 58 (run removed date withheld)).
- Four hours answered the horizon question: the table's effect grew from 0.0015 BPB (1800 s) to 0.0333 BPB. Open: the same table on the wide 42 backbone at four hours, and a larger table (2^27 rows per head, about 69B).
