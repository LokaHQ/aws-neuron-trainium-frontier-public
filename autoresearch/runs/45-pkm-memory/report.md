# Run 45: Large product-key memory on the selected16-block parent

## Idea

Test hidden-state content addressing from [Meta's Memory Layers at Scale](https://arxiv.org/html/2412.09764) with an8.59B learned value bank. The exact parent is [33-bigram-ve](../33-bigram-ve/report.md); failed45 is not a parent. The user authorized larger sizes after seeing45's BPB/CORE results.

## Hypothesis

Learned product keys improve the usefulness of sparse capacity within a fresh1800-second probe. Numerical bounds are fixed in the [plan](artifacts/experiment-plan.json) before device execution.

## Changes

Add one residual before block8 of the16×1024 model. Two query heads select the top8 product keys each from2048×4096 slots. A shared1024-wide value bank is pooled with per-head softmax weights and passed through a SwiLU projection. Per-token RMS normalization preserves causal, independent scoring; there is no batch normalization, corpus index or adaptive inference state.

Training partitions value columns across64 ranks. Ranks gather row requests, pool local columns and exchange the answers. Backward returns column gradients and sums score gradients across column owners. Local value AdamW divides its summed gradient by64 exactly once; the inherited replicated backbone optimizer keeps its original averaging. Values use fp32 masters/moments and bf16 forward/saved representations. Query/keys use AdamW; the two projection matrices use the existing matrix optimizer. Zero value initialization and a private initialization generator preserve the shared parent weights and initial logits.

**Parameter group:**

- **Parent backbone** — Unique parameters: 402,654,252
- **Query, product keys and projections** — Unique parameters: 2,621,440
- **Learned value bank** — Unique parameters: 8,589,934,592
- **Total** — Unique parameters: **8,995,210,284**

Each training rank owns134,217,728 value parameters. Scoring uses a consolidated bf16 table in each independent worker; value parameters alone occupy17.18GB. Production memory capacity remains a required device gate. A90-second finalization reserve charges column gathering and serialization to the1800-second budget while keeping the same cooldown horizon. Full6500-shard inventory, seed42, sequence1024 and batch1,048,576 tokens remain fixed.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `none`.

[CPU/Gloo checks](artifacts/local-checks.json) passed before native validation. All native launch gates passed; see [integration evidence](artifacts/native-integration-06-summary.json). The full64-rank fresh1800-second probe completed naturally, including both scorers, at2026-10-13T time withheld. The user's subsequent stop instruction cancelled further evaluation, profiling and the speed rerun. The time withheld stop check found no remaining owned workers; no termination was needed.

**Measurement:**

- **Unique parameters** — Result: 8,995,210,284
- **Completed updates** — Result: 71
- **Training tokens** — Result: 74,448,896
- **Sampled steady step time** — Result: ~25.69s
- **Last logged EMA loss (step70)** — Result: 4.6193
- **Charged time including checkpoint** — Result: 1746.6s
- **Public BPB (lower better)** — Result: 1.3766715493921478
- **Full22-task CORE (higher better)** — Result: -0.006088256288509505
- **Checkpoint bytes** — Result: 18,800,994,618

Both quality criteria fail. This run received about73 times fewer updates than33, so it does not isolate the learning value of product-key addressing. The implementation is unsuitable for the fixed training budget. No profiling or fast-kernel device evidence was collected. CPU-only speed drafts are preserved without promotion.

## Analysis

### Provenance notes

> Renumbered on date withheld (was `46-pkm-memory`): experiments without a score were removed and the scored ones renumbered. Bare run numbers in the prose below use the numbering before that date; links and ids are updated. Mapping: renumbering-2026-10-14.md.

This changes both addressing and capacity, as explicitly requested. Comparison with33 estimates the combined benefit and cost; it does not isolate a size-only effect. Sparse retrieval avoids evaluating all8.59B values, but gathering requests, routing, value traffic, optimizer state and checkpoint finalization still cost time and memory. The leader's77.149B reported count does not establish its architecture or active compute.

## Conclusion

**Ledger decision:** `pending`.

Reject the present implementation. No further46 device work or probe02 is authorized after the user's cancellation. Preserve the completed scores, source, checkpoint and evidence; complete only their export/handoff.

## Next Ideas

Hold the prepared47 PEER path and remaining device queue. Recommend a size-only expansion of successful40-hostmem: double rows4,194,304→8,388,608, retain8heads×64 retrieved values and its original integration/optimizer semantics. Total parameters would be4,697,621,548. The0.38s step time belongs to original40; expanded-table speed and scores are unmeasured. This is a proposal, not a launched experiment. Failed44/45 are not parents. An efficient modest-expert MoE is a subsequent alternative after dispatch/native timing gates.
