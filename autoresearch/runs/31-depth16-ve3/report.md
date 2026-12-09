# Run 31: Three value-embedding tables at 16 blocks

## Idea

Value embeddings are extra token tables mixed into the attention values. Every run here used one table, inherited from the 9-block model, so in [26-depth16-fast](../26-depth16-fast/report.md) only layers 0 and 15 receive one. modded-nanogpt uses three tables on the first and last three layers.

## Hypothesis

More token-identity capacity in the values lowers BPB and raises CORE at 1800s for a small throughput cost. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- `VALUE_EMBEDS = 1` becomes `3` in 26's source: tables on layers 0–2 and 13–15, table i shared by layer i and layer 13+i. Nothing else changes.
- Two more [32768, 1024] tables (+67.1M parameters) join the existing ZeRO-sharded AdamW table group.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Both trusted scorers completed for `probe-1800-01`; the ledger owns the numbers. Against 26 `probe-1800-02`: 5,479 vs 5,727 updates (−4.3%), BPB 0.822358 vs 0.824763 (−0.0024) and CORE 0.208543 vs 0.199783 (+0.0088). Both predeclared bounds pass. For reference, the four-hour 00-baseline scored BPB 0.807847 and CORE 0.205588.

![Training loss and sampled step time](artifacts/probe-1800-01-training.png)

### Four-hour validation

`full-14400-01` completed training, BPB and all 22 CORE tasks: 43,927 updates (46.1B tokens, 0.32 s per update), BPB 0.778463 and CORE 0.250173. The batch-32 [00-baseline](../00-baseline/report.md) four-hour control scored BPB 0.807847 and CORE 0.205588 with 31,447 updates (65.9B tokens); [24-head-bwd-fused](../24-head-bwd-fused/report.md) scored 0.809087 and 0.204059 with 71,877 updates (75.4B tokens). Against 00-baseline: BPB −0.0294 and CORE +0.0446 on 30% fewer tokens. CORE rises on 18 of 22 tasks, most on BoolQ (+0.150), SQuAD (+0.129), Winograd (+0.117) and CommonsenseQA (+0.105); AGIEval LSAT-AR (−0.087), repeat-copy logic (−0.031), operators and language identification fall. Public BPB took time withheld and CORE 250 s. [Record](artifacts/full-14400-01.json), [analysis](artifacts/full-14400-01-analysis.json) and [transfer](artifacts/full-14400-01-transfer.json) (48 files verified). Single seed 42.

![Four-hour training loss and sampled step time](artifacts/full-14400-01-training.png)

### Public leaderboard

This source was submitted on timestamp withheld (`sub-5f8bb060`, team The Optimal Batch @ Loka). The official Round 2 [leaderboard](https://d3n62br6wsx257.cloudfront.net/) (updated time withheld on date withheld) scores it at BPB 0.777305, CORE 0.248670 and composite 0.456134 (lower is better), ranking 6th of 8. That is a 1,342,201,814-byte checkpoint with 335,545,388 parameters. Our self-scored BPB, 0.778463, came from the public dev shard; the official BPB uses held-out reserved shards, so a gap of 0.0012 is expected. Our CORE was 0.0015 above the official figure. The top entries have 0.71–0.78B parameters, and first place has 37.1B. [Snapshot](artifacts/leaderboard-2026-10-13.json).

## Analysis

The two extra lookups and table gradients cost about 11 ms per update (325 vs 314 ms). On identical batches the logged loss stays 0.016–0.04 below 26 from the first hundred updates to the end of the cooldown, so the gain is not an early-training transient. This is the best 1800s result in the campaign on both metrics, and its CORE exceeds the four-hour baseline's; BPB remains 0.0145 behind that baseline. [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [transfer](artifacts/probe-1800-01-transfer.json). Single seed 42.

## Conclusion

**Ledger decision:** `keep`.

Criterion passed. 31 is the strongest 1800s source. On date withheld the user ordered a 14400s validation of this unchanged source (`full-14400-01`, see the [plan](artifacts/experiment-plan.json)); it beats the 00-baseline four-hour control on both metrics and became our first leaderboard submission (rank 6 of 8 on date withheld; see above). KEEP: the user selected 31 as the new parent.

## Next Ideas

- 32: a learned copy head (CPLM, modded-nanogpt PR #379) on this source.
- Throughput work on this source at 0.32 s per update: batch the three value-embedding lookups and gradients, and profile 16 blocks.
