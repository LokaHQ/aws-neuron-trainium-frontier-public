# Run 47: Context-gated projected residual of the 35B host memory

## Idea

49 (run removed date withheld) showed that longer contexts add nothing over [46](../46-hostmem-rows67m/report.md) at matched updates, so the way the memory enters the network is the next variable. 48 only adds the memory rows to the attention values of the first three blocks. [44](../44-engram-gated/report.md) tested a context-gated, projected residual (an Engram-style branch) on a 2.15B table with the value path removed and failed against [40](../40-hostmem/report.md), but at that size most rows are frequent. With 67M rows per head most rows are rare and noisy, which is where a gate conditioned on the hidden state should help. Nothing about the leader's method is public; this tests one hypothesis.

## Hypothesis

Adding 45's branch (an identity-initialized key projection, a zero-initialized value projection, a sigmoid gate from the hidden state, after block 2) on top of 48's value injection lowers the training loss below 48 at matched updates and improves BPB by at least 0.003. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 48 `probe-1800-01` (BPB 0.819078, CORE 0.192110):

- BPB at most 0.816078;
- CORE at least 0.187110;
- loss at update 20 at most 7.5.

Early screen: the mean logged loss over updates 600–1000 must be at least 0.005 below 48's 2.9518, otherwise the run is stopped and recorded as interrupted by its own rule. A median update above 0.90 s over updates 100–290 also stops it. 42's 0.814624 / 0.203654 is reported as a second comparison.

## Changes

Source is [48's train.py](../46-hostmem-rows67m/train.py) plus ten replacements in [check_candidate.py](support/check_candidate.py) (`CHANGES`): 45's `_engram_branch` and `EngramGate`, `ENGRAM_LAYERS = (2,)`, `ENGRAM_PROJECTION_LR = 0.001`, the optimizer group (AdamW, betas (0.9, 0.95), no weight decay), the residual after block 2, and the compiled-island install and uninstall. 48's value injection is kept. There are 2 new 1536 × 512 matrices (1,572,864 parameters). Inference is unchanged. Table, rows, heads (orders 2,2,2,2,3,3,3,3), host pipeline, schedule and a 75 s finalization reserve are 48's.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

[CPU checks](artifacts/local-checks.json) passed with the full-size load and round trip skipped (`--skip-full`; sizes and format are 48's). Three harness constants needed changes for the extra parameters and the 6-block main check (parameter-set comparison, engram group, engram layers (1, 4) in the tiny model).

Attempt `probe-1800-01` (45's identity-initialized value projection) diverged: loss 11.90 at update 20 (gate at most 7.5), 17.06 at update 60 and about 18 at update 100, against 4.76 at update 60 in 48; no NaN. It was stopped at update 160 with no checkpoint. See [the failure record](artifacts/probe-1800-01-failure.json). Cause not isolated; the hypothesis is that the raw memory rows enter the residual stream unnormalized. Attempt `probe-1800-02` zero-initializes the value projection so the branch starts off and the model equals 48 at initialization.

Attempt `probe-1800-02` (zero-initialized value projection, two branches) crashed after update 1 with a device out-of-memory on rank 46 (a 1 GiB allocation failed with 22.29 GB allocated and the largest free block 100 MB), see [its record](artifacts/probe-1800-02-failure.json). Two branches put the run at the HBM limit. Attempt `probe-1800-03` keeps the zero-initialized value projection and uses one branch after block 2, as 45 did.

`probe-1800-03` (one gated branch after block 2, zero-initialized value projection) ran fresh from seed 42 on all 6,500 shards with 64 ranks and completed both scorers. [Record](artifacts/probe-1800-03.json), [analysis](artifacts/probe-1800-03-analysis.json), [handoff receipt](artifacts/probe-1800-03-transfer.json).

- **Public BPB** — 42 (no memory): 0.814624; 48 (no gate): 0.819078; **50 attempt 3**: **0.814397**
- **CORE** — 42 (no memory): **0.203654**; 48 (no gate): 0.192110; **50 attempt 3**: 0.182221
- **CORE, 18 tasks without commonsense_qa, boolq, dyck, lsat** — 42 (no memory): 0.2382; 48 (no gate): 0.2273; **50 attempt 3**: 0.2274
- **Updates** — 42 (no memory): 2,483; 48 (no gate): 2,121; **50 attempt 3**: 2,164
- **Median update** — 42 (no memory): 0.71 s; 48 (no gate): 0.79 s; **50 attempt 3**: 0.77 s
- **Composite proxy (lower is better)** — 42 (no memory): 0.8996; 48 (no gate): 0.9718; **50 attempt 3**: 1.0102

Charged time 1,783.9 s of 1,800 s; EMA tail sampled; 71,928,152,919-byte checkpoint; public BPB took 173.5 s and CORE 530 s. Mean logged training loss against 48 at matched updates: 100–300 +0.001, 300–600 −0.008, 600–1000 −0.010, 1000–1300 −0.010, 1300–1700 −0.009, 1700–2100 −0.011 ([analysis](artifacts/probe-1800-03-analysis.json)).

## Analysis

### Provenance notes

> Renumbered on date withheld (was `50-hostmem-gated`): experiments without a score were removed and the scored ones renumbered. Bare run numbers in the prose below use the numbering before that date; links and ids are updated. Mapping: renumbering-2026-10-14.md.

**Criterion.** BPB 0.814397 is 0.00468 below 48 and passes its bound (at most 0.816078). CORE 0.182221 is below its bound (0.187110), so the probe fails the criterion. It is the first memory run to match 42's BPB (0.0002 lower, with 319 fewer updates).

**The gate works on loss, not on CORE.** The gated residual lowered the training loss by about 0.010 against 48 from update 600 on, and that carried to BPB (−0.0047). CORE fell by 0.0099 against 48 and 0.0214 against 42. The biggest per-task drops against 42 are commonsense_qa (−0.150), boolq (−0.140), winograd (−0.139), dyck (−0.057) and winogrande (−0.043). These are the commonsense and language-understanding tasks, and the loss is not limited to the two noisiest ones: the 18-task mean without commonsense_qa, boolq, dyck and lsat is 0.2274 against 0.2382 for 42.

**Composite.** At the leaderboard weighting (0.001 CORE = 0.0019 BPB) the CORE loss costs 0.111 against a BPB gain of 0.0006, so every memory variant on the wide backbone (44, 48, 50) is worse on the composite proxy than 42, which has no memory. The 1800 s CORE also tracks the update count (31, 33, 40 at 4.6–5.5k updates have the best CORE), so these comparisons favour the narrow fast backbone.

**Attempts.** Attempt 01 diverged at update 20 (loss 11.90, about 18 by update 100) with 45's identity-initialized value projection, see [its record](artifacts/probe-1800-01-failure.json). Attempt 02 (zero-initialized value projection, two branches) crashed after update 1 with a device out-of-memory on rank 46, see [its record](artifacts/probe-1800-02-failure.json). Attempt 03 is the only one that completed.

**Limits.** Single seed; one 1800 s probe; CORE noise from a few tasks is large.

## Conclusion

**Ledger decision:** `reject`.

Rejected: BPB passes (0.814397) and CORE fails (0.182221 against a bound of 0.187110). On the composite proxy it is worse than 48 and 42. 50 is not a selected parent. The 71.9 GB checkpoint is on the server with its checksum recorded; the handoff is partial.

## Next Ideas

- Memory variants should be judged on the composite proxy and the 18-task CORE, not on BPB alone.
- Test the big table on the narrow fast backbone, where memory kept CORE flat ([48](../48-narrow-hostmem67m/report.md)).
