# Run 46: 19 × 1536 with host-memory tables at 67.1M rows per head

## Idea

The leaderboard leader (shiv, BPB 0.693301, CORE 0.311728) reports 77.149B parameters in an 80.517 GB checkpoint. Its previous entry had 37.149B parameters in 40.517 GB. Both entries carry the same 3.368 GB over one byte per parameter, so the checkpoint bytes fit about 1.12B fp32 dense parameters plus about 36B (now about 76B) one-byte sparse parameters. This is an inference from the bytes, not a disclosed design. The +40B step moved the leader by about -0.022 BPB and +0.028 CORE. See the [date withheld analysis](../00-baseline/artifacts/leaderboard-analysis-2026-10-13.md).

Our host-memory tables are far smaller and collision-limited: [40](../40-hostmem/report.md) and [43](../43-width1536-hostmem/report.md) use 8 tables of 4,194,304 rows (33.5M rows, 2.15B parameters). 40 lowered BPB by 0.0043 against 33. On 42's wide backbone, 44's memory gain faded to about zero by update 1000 and it failed both bounds. [45](../45-pkm-memory/report.md)'s exact dense AdamW over 8.6B parameters cost 25.7 s per update, so step cost must depend on the rows touched per step, not on the table size. 40's pipeline already has that property: it applies Adam to touched rows only.

This run changes only the number of rows.

## Hypothesis

Raising the rows per head from 4,194,304 to 67,108,864 (8 heads × 64 values = 34.4B parameters, 16× the rows) removes enough hash collisions that the memory keeps lowering the loss on the 19 × 1536 backbone, at about the same step time, because the touched rows per step are unchanged. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 42 `probe-1800-02` (same bounds as 44), with the comparison to 44 `probe-1800-01` reported:

- BPB strictly below 0.814624;
- CORE at least 0.198654;
- loss at update 20 at most 7.5.

Diagnostics, reported but not gating: updates against 42 (2,483) and 44 (2,195), and the training-loss gap against both at updates 100, 500, 1000 and 2000. Live gate on the probe: a median update of at most 0.76 s over updates 100–290, otherwise the run is stopped and recorded.

## Changes

Source is [44's train.py](../43-width1536-hostmem/train.py) plus the six replacements in [check_candidate.py](support/check_candidate.py) (`CHANGES`). Inference is unchanged.

- **Rows.** `HOSTMEM_ROWS` 4,194,304 → 67,108,864; `HOSTMEM_PRIME` 4,194,301 → 67,108,859, the largest prime below 2²⁶ − 1.
- **Hash multipliers.** Redrawn uniformly in [prime/8, prime) with `random.Random(48)`, one tuple per head (four bigram, four trigram). Scaling the old multipliers would leave only every 16th row used.
- **Host-resident scoring tables.** The 68.7 GB bf16 tables cannot sit on every scoring rank. `HostEmbedding` ignores `model.to(device)`, so the memory-mapped checkpoint tensors stay in host memory, the 64 workers share one page cache, and `hostmem_lookup` gathers on the CPU and moves only the `[B, T, 512]` result.
- **Finalization reserve.** `HOSTMEM_RESERVE_SECONDS` 25 → 75, because rank 0 copies and writes 68.7 GB inside the charged clock (full-size CPU round trip: copy 2.4 s, save 43.6 s). The declared 1800 s schedule horizon is unchanged. The reserve must stay under 10% of the budget, otherwise training stops before the EMA tail and finalization refuses.
- **Host RAM.** About 344 GB of `/dev/shm`: fp32 masters with bf16 moments 275 GB and the bf16 copy 69 GB. The checkpoint adds a 69 GB rank-0 copy and the page cache.
- **Unchanged.** Heads, orders, width 64, Adam settings, two-step staleness, learning rates, batch, schedule and backbone.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

[CPU checks](artifacts/local-checks.json) passed at full size: 35,160,327,730 parameters, a 71.9 GB checkpoint inside the size cap, exact logits after the save and load round trip (save 43.6 s, load 7.2 s).

`capture-01` (an unscored 420 s run) failed by design, see [its record](artifacts/capture-01-failure.json). The 150 s reserve it started with ended training at about 60% of the budget, before the EMA tail, so finalization refused with "No tail EMA samples". It showed a 253.7 s startup and no host-memory pipeline error. No separate capture followed; the reserve was set to 75 s and the probe's first updates served as the step-time gate.

`probe-1800-01` ran fresh from seed 42 on all 6,500 shards with 64 ranks and completed both scorers. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [handoff receipt](artifacts/probe-1800-01-transfer.json).

- **Public BPB** — 42: **0.814624**; 44 (4.19M rows): 0.823059; **48 (67.1M rows)**: 0.819078
- **CORE** — 42: **0.203654**; 44 (4.19M rows): 0.184858; **48 (67.1M rows)**: 0.192110
- **Updates** — 42: 2,483; 44 (4.19M rows): 2,195; **48 (67.1M rows)**: 2,121
- **Median update** — 42: 0.71 s; 44 (4.19M rows): 0.80 s; **48 (67.1M rows)**: 0.79 s (0.81 s over updates 100–290)
- **Loss at update 20** — 42: n/a; 44 (4.19M rows): 6.6367; **48 (67.1M rows)**: 6.6393
- **Parameters** — 42: 0.80B; 44 (4.19M rows): 2.95B; **48 (67.1M rows)**: 35.16B

Charged time was 1,781.9 s of 1,800 s with a 15 s + 75 s finalization reserve. The EMA tail was sampled (13 samples). The 71,921,860,960-byte checkpoint passed the size contract. Public BPB scoring took 168 s and CORE took 529 s (limit 3,600 s), so a 72 GB host-resident table scores comfortably.

Mean logged training loss by update window (single-batch losses averaged):

**Updates:**

- **100–300** — 42: 3.5553; 44: 3.5296; 48: 3.5308; 48 − 44: +0.001
- **300–600** — 42: 3.1572; 44: 3.1470; 48: 3.1403; 48 − 44: −0.007
- **600–1000** — 42: 2.9665; 44: 2.9649; 48: 2.9518; 48 − 44: −0.013
- **1000–1300** — 42: 2.9055; 44: 2.8929; 48: 2.8759; 48 − 44: −0.017
- **1300–1700** — 42: 2.7859; 44: 2.7700; 48: 2.7524; 48 − 44: −0.018
- **1700–2100** — 42: 2.7111; 44: 2.7056; 48: 2.6873; 48 − 44: −0.018

Host pipeline on rank 0, mean over updates 98–2098: aggregate 97 ms, Adam apply 245 ms, worst owner busy 385 ms, gather 540 ms on its own thread, wait 37 ms, about 77,000 rows per owner per update.

`full-14400-01` (fresh 14400 s validation, launched date withheld by the user's explicit order, not a criterion-driven escalation) ran from seed 42 on all 6,500 shards with 64 ranks and completed both scorers (finished time withheld). [Record](artifacts/full-14400-01.json), [analysis](artifacts/full-14400-01-analysis.json), [training plot](artifacts/full-14400-01-training.png), [handoff receipt](artifacts/full-14400-01-transfer.json).

- **Public BPB (local, dev shard 06542)** — 31 (narrow, no memory): 0.778463; [48](../48-narrow-hostmem67m/report.md) (narrow + 34.4B table): 0.745171; **46 (wide + 34.4B table)**: **0.731434**; 46 − 48: −0.013736
- **CORE (22 tasks)** — 31 (narrow, no memory): 0.250173; [48](../48-narrow-hostmem67m/report.md) (narrow + 34.4B table): 0.255280; **46 (wide + 34.4B table)**: **0.287555**; 46 − 48: +0.032275
- **CORE, 18 tasks without commonsense_qa, boolq, dyck, lsat** — 31 (narrow, no memory): 0.2901; [48](../48-narrow-hostmem67m/report.md) (narrow + 34.4B table): 0.3027; **46 (wide + 34.4B table)**: 0.3396; 46 − 48: +0.0369
- **Updates** — 31 (narrow, no memory): 43,927; [48](../48-narrow-hostmem67m/report.md) (narrow + 34.4B table): 36,893; **46 (wide + 34.4B table)**: 18,639; 46 − 48: −18,254
- **Median update** — 31 (narrow, no memory): 0.32 s; [48](../48-narrow-hostmem67m/report.md) (narrow + 34.4B table): 0.38 s; **46 (wide + 34.4B table)**: 0.76 s; 46 − 48: +0.38 s
- **Mean logged loss, last 2,000 updates** — 31 (narrow, no memory): 2.531; [48](../48-narrow-hostmem67m/report.md) (narrow + 34.4B table): 2.427; **46 (wide + 34.4B table)**: 2.395; 46 − 48: −0.032
- **Composite proxy (stale date withheld fit, local scores; lower is better)** — 31 (narrow, no memory): 0.5584; [48](../48-narrow-hostmem67m/report.md) (narrow + 34.4B table): 0.4399; **46 (wide + 34.4B table)**: 0.2345; 46 − 48: −0.2054

Charged time 14,377.6 s of 14,400 s, not over budget; 19,544 M tokens against 48's 38,685 M; 35,160,327,730 parameters; checkpoint 71,921,860,960 bytes, SHA256 `121a11ad1b0fc024e78fa57dc908db0744428c429bafac69273757c8e6112ecf` on the server. Public BPB took 163 s and CORE 433 s. Mean logged training loss against 48 at the same share of the time budget (windows of 1,000 updates): 10% 2.796 vs 2.791, 25% 2.676 vs 2.710, 50% 2.620 vs 2.635, 75% 2.472 vs 2.524, 90% 2.403 vs 2.458, end 2.386 vs 2.430.

## Analysis

### Provenance notes

> Renumbered on date withheld (was `48-hostmem-rows67m`): experiments without a score were removed and the scored ones renumbered. Bare run numbers in the prose below use the numbering before that date; links and ids are updated. Mapping: renumbering-2026-10-14.md.

**Criterion.** BPB 0.819078 is not below 0.814624 and CORE 0.192110 is below 0.198654, so the probe fails both bounds and the step-time gate (0.81 s against 0.76 s). The update-20 loss passed.

**The rows helped.** Against 44, which differs only in table rows, 48 lowers BPB by 0.0040 and raises CORE by 0.0073 (CORE within its noise), at the same step time. The training loss gap against 44 grew from 0 at the start to −0.018 and stayed there from about update 1300, where 44's gain against 42 had faded. So the larger tables kept paying, as hypothesized. The gain on the held-out shard (−0.0040 BPB) was smaller than the loss gap would suggest (about −0.005 to −0.006).

**Why it still loses to 42 at 1800 s.** 48 completed 15% fewer updates (0.79 s against 0.71 s per update). The memory's gain does not pay for that in 30 minutes. CORE is 0.0115 below 42: commonsense_qa (−0.141) and bigbench_dyck_languages (−0.085) account for −0.0103 of it, and the other 20 tasks average −0.0014, but the bound is on the aggregate and it failed. These two tasks are the noisiest in the suite.

**Where the 0.08 s goes.** The host pipeline is not the bottleneck: the worst owner is busy 385 ms of a 790 ms step and the wait is 37 ms. The extra time against 42 is not attributed. Candidates are the main-thread gather and device copies, and CPU contention (load average about 140 on 192 vCPUs); neither has been measured.

**Limits.** Single seed, one 1800 s probe, and one CORE evaluation. The probe understates rare-row learning. This run does not test the four-hour behaviour; the expectation that tables gain more with 8× the tokens is untested.

**Four-hour result.** The wide backbone with the same table beats 48 on both metrics: BPB by 0.0137 (outside the 0.0015 single-run noise) and CORE by 0.0323 (about four times the 0.007 CORE noise), with half the updates and tokens. The loss gap at the end (−0.032) was the one forecast from the cooldown stage before the run finished; the BPB gap per nat is larger than the 0.32 BPB/nat that 31 and 48 implied, which is a reason not to extrapolate loss gaps across backbones. The CORE gain against 48 is broad rather than concentrated: the largest per-task gains are winograd (+0.139), squad (+0.092), boolq (+0.091, one of the four noisy tasks) and hellaswag (+0.065); the largest losses are agi_eval_lsat_ar (−0.033), bigbench_dyck_languages (−0.027) and bigbench_operators (−0.019). Against 31 the largest gains are boolq, bigbench_qa_wikidata (+0.095), hellaswag and winograd, and the loss is commonsense_qa (−0.137).

**What is and is not established.** There is still no four-hour run of 42 without memory on our server (the official four-hour run of 42 is on the organizers' side), so the effect of the table on the wide backbone is not isolated: 46's gain over 48 can come from the backbone alone. The 1800 s probes at the same configuration put 46 below 42 on CORE (0.1921 against 0.2037, whose repeat gave 0.1969); the four-hour order reverses the 1800 s ranking of 48 and 46, which means 1800 s probes do not predict the four-hour ranking for these models. Single seed, single run.

**Scale of the official score.** Applying run 31's official-minus-local offsets gives an expected official BPB near 0.7303 and CORE near 0.2861. This is an estimate, not a measurement; official scores remain pending.

## Conclusion

**Ledger decision:** `pending`.

The 1800 s probe was rejected: BPB 0.819078 (+0.0045 against 42), CORE 0.192110 (−0.0115 against 42), both criteria failed. The user then ordered a fresh 14400 s validation, which finished on date withheld: **local BPB 0.731434 and CORE 0.287555**, 0.0137 BPB better and 0.0323 CORE higher than the four-hour 48 and 0.0470 BPB better and 0.0374 CORE higher than the four-hour 31. It is the best local four-hour result in this repository. No parent is selected. The user ordered official submission on date withheld (local time); the portal confirmed `sub-84847d08` and triggered the pipeline. Review/queue status is unavailable because My Submissions returns "you can only view your own team's submissions". The 71.9 GB checkpoint is on the server with its checksum recorded; transfer or deletion awaits the user.

## Next Ideas

- Remove the 0.08 s per-update overhead against 42 (profile the main-thread gather, device copies and CPU contention). At 42's step time this run would complete about 2,480 updates, and its loss advantage over 42 is unchanged.
- Double the rows again (2²⁷ per head, about 69B parameters, about 690 GB of host RAM) or add 4-gram heads, as separate single-change tests, only if a four-hour run is ordered; the 1800 s probe cannot resolve the rare-row effect.
- The four-hour run of this source is done (BPB 0.731434, CORE 0.287555). Next on the same backbone: the table scaled to about 77B parameters (about 149M rows per head, prime row count), which needs about 760 GB of `/dev/shm`, a 153 GB checkpoint and a longer finalization reserve, and must start by date withheld.
