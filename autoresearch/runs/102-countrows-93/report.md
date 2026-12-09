# Run 102: Count-speed rows for the host memory on run 93's model

## Idea

The three leading entries store 86–146B parameters at about one byte each, and their BPB improved by 0.02–0.04 while their size stayed nearly constant (shiv 0.694 to 0.673 at 117B; Them Bones 0.710 to 0.672 at 139–146B). [Run 99](../99-ctxqa-98/) is in the same size class (about 100B one-byte table values) at BPB 0.718, more rows never helped us ([55](../55-hostmem-77b/report.md), [79](../79-hostmem-4gram-77b/report.md)), and run 80's count tables (non-compliant) reached 0.6719 officially. AWS allows any update rule for trained parameters, including full-size first steps and row-wise updates. Our host-memory rows learn through Adam at the global, decaying learning rate, so a context seen a few times barely moves its row.

Run 93's source (`f892dfc3…`, the model of runs 94 and 96) already carries a predeclared "count" row optimizer that was never run on the device: each touched row moves to the running average of its own update directions, `w ← w + (−κ·u − w)/n`, with `u` the row's per-row bias-corrected Adam direction and `n` its visit count. The first visit is a full-size step.

## Hypothesis

With count-speed rows the hashed heads (orders 2–4) learn rarely seen contexts from their first visits, lowering loss at matched updates. Falsifier: the count arm's mean logged loss over updates 1,500–1,999 is not at least 0.003 below the default arm's. The 1/n step may instead slow frequently visited rows as the backbone changes.

## Changes

None to the source: `train.py` and `inference.py` are run 93's files byte for byte. The two arms differ only by the probe switch `R93_ROWOPT` (`global`, the default, against `count` with `R93_COUNT_KAPPA` at its default 1.0). [support/check_rowopt102.py](support/check_rowopt102.py) (run 93's check pointed at this source) passed for all three row optimizers on the CPU. [support/probe102.sh](support/probe102.sh) is run 93's probe launcher with this run's paths and coordination label: the trainer runs unchanged under `profile_wrapper.py` with `save_checkpoint` a no-op, so no checkpoint is written and no scorer is owed. The plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both probes ran on date withheld with 64 LNC2 ranks, seed 42 and all 6,500 permitted shards verified. Each made 2,000 updates on the four-hour schedule horizon and ended with the expected finalize refusal and no checkpoint (records: [artifacts/short-attempts-20261026.json](artifacts/short-attempts-20261026.json), [artifacts/compare-count-01.txt](artifacts/compare-count-01.txt)).

**Updates:**

- **0–499** — `global-01`: 4.2969; `count-01`: 4.3057; count − global: +0.0088
- **500–999** — `global-01`: 2.9166; `count-01`: 2.9243; count − global: +0.0077
- **1,000–1,499** — `global-01`: 2.7914; `count-01`: 2.7954; count − global: +0.0040
- **1,500–1,999** — `global-01`: 2.7219; `count-01`: 2.7249; count − global: **+0.0030**

Mean logged loss per window. In the decision window the paired difference is +0.00303 (SE 0.00029 over 50 logged updates); it is +0.0027 over updates 1,500–1,749 and +0.0034 over 1,750–1,999. Both arms ran at a median 0.76 s per update, with no non-finite loss.

## Analysis

The count rule is worse in every window. The gap narrowed from +0.009 to +0.003 over the first 1,500 updates and then stopped narrowing. Full-size first steps on the hashed heads (orders 2–4, mostly frequent contexts) bring no early gain: the jump to |w| ≈ κ on a row's first visit costs at the start, and the 1/n step of frequently visited rows gives no late payoff within 2,000 updates. This tests count-speed learning only for the input-side hashed heads. The output memory of runs 96–101 already writes a claimed row with a full-size first Adam step towards its target's code.

## Conclusion

**Ledger decision:** `reject`.

Negative by the predeclared criterion (at least +0.003): the count row optimizer at κ = 1 is rejected for the hashed heads, and no four-hour run follows. The default global-clock Adam stays.

## Next Ideas

The early windows were not better, so a smaller κ is not indicated by this result. Whether faster learning helps long, rarely repeated contexts is a question for the output memory, and run 103 first measures whether that memory pays at four hours at all.
