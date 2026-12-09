# Run 44: Context-gated projected host memory on the successful memory model

## Idea

Test the context-aware retrieval/fusion part of [Engram](https://arxiv.org/html/2601.07372v1) while holding the lookup table size fixed. The exact parent is [40-hostmem](../40-hostmem/report.md), whose 1800 s probe passed. Failed 44 is not a parent.

## Hypothesis

A hidden-state-conditioned gate and learned projection make the same 2.15B learned table parameters more useful for both BPB and CORE. Criterion: BPB below 0.816747722244569 and CORE at least 0.2030282046766987 (40 minus 0.002). Fresh seed42, all6500 shards, full64-rank LNC2, 1800 charged seconds, both unchanged pinned scorers. Numerical bounds are in the [plan](artifacts/experiment-plan.json).

## Changes

40's raw padded vector injected into attention values at layers0–2 is replaced by a residual branch before block2. It projects the 512-wide memory into a key and value; RMS-normalized hidden/key alignment produces a scalar sigmoid gate. Two deterministic padded-identity matrices preserve the control RNG stream and zero-memory initial logits. Their AdamW rate is0.001×width scaling, no decay. Existing table update pipeline, hashes, staleness, NKI kernels, data order, schedule and batch stay fixed. This isolates a gated integration mechanism, not the paper's convolution or tokenizer projection.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

The fresh1800-second probe completed on timestamp withheld, including both pinned scorers. Native gate parity and the64-rank synthetic optimizer smoke passed before training. All58 stopped checkpoint/source/evidence files have a [checksum-verified local handoff](artifacts/probe-1800-01-transfer.json).

**Metric:**

- **Parameters** — 40 parent: 2,550,137,900; 45 gated memory: 2,551,186,476; Change: +1,048,576
- **BPB, lower is better** — 40 parent: 0.816747722244569; 45 gated memory: 0.8173306899556635; Change: +0.0005829677110945
- **CORE, higher is better** — 40 parent: 0.2050282046766987; 45 gated memory: 0.19955039564974897; Change: −0.00547780902694972
- **Completed updates** — 40 parent: 4,582; 45 gated memory: 4,296; Change: −286 (−6.24%)
- **Median sampled post-startup step** — 40 parent: 0.38s; 45 gated memory: 0.38s; Change: Similar rounded median

45 trained on4,504,682,496 tokens. Charged time including serialization was1766.9s, within1800s; training/pre-save clock1760.0s. Last logged EMA loss was2.6514 at step4290. Public BPB scoring took136.37s; CORE took265.67s plus16.36s explicit compilation. Both exited successfully. The checkpoint is5,909,802,398 bytes and passes the official size allowance.

[CPU checks](artifacts/local-checks.json) passed; [native gate parity](artifacts/device-checks-01.json) measured output relL2 0.00320 and gradient errors0.00309–0.00430 against fixed0.02/0.03 bounds. The [64-rank smoke](artifacts/smoke-01-summary.json) completed in199.09 wall seconds without a checkpoint.

![Original training loss and sampled step time](artifacts/probe-1800-01-training.svg)

## Analysis

### Provenance notes

> Renumbered on date withheld (was `45-engram-gated`): experiments without a score were removed and the scored ones renumbered. Bare run numbers in the prose below use the numbering before that date; links and ids are updated. Mapping: renumbering-2026-10-14.md.

Both quality criteria fail. Similar rounded steady-step medians conceal fewer total updates and transient slow steps. The early loss advantage at update20 (6.6782 versus6.7302) did not predict the final scores. This single probe cannot separate the effects of gating, projection and changing where memory enters the model.

CORE's largest centered drops include LSAT analytical reasoning−0.11413, SQuAD−0.04532 and operators−0.03333. BoolQ improved+0.08852 and CommonsenseQA+0.06450; excluding those two, the other20 tasks average−0.01368. This is broader than the two noisy multiple-choice tasks. A single seed remains provisional; the declared decision still fails.


### Recorded evidence

- [probe-1800-01.json](artifacts/probe-1800-01.json)
- [probe-1800-01-analysis.json](artifacts/probe-1800-01-analysis.json)

## Conclusion

**Ledger decision:** `reject`.

Reject this gated integration variant as a new parent. These results do not justify scaling45's tables. Preserve the checkpoint, both scores and verified handoff. No automatic four-hour run.

## Next Ideas

After this probe and handoff, test Meta Memory Layers/product-key retrieval, PEER, UltraMemV2 and grouped/sharded MoE as sequential1800 s probes under the user's order.
