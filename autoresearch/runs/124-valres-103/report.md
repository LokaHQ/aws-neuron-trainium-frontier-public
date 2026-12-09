# Run 124: Value residual from block 0's values

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 3 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; server reference, absent from this local snapshot): ResFormer's value residual ([arXiv:2410.17897](https://arxiv.org/abs/2410.17897)). At 468M parameters and 20B tokens, its zero-shot average rose from 40.6 to 42.3.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): one 1,800 s probe, `vres-01`, against 114 `probe-1800-ctl-01`.

It passes when all three hold:

- the composite change is at most −0.005;
- it runs at least 2,180 updates;
- the health lines are clean at updates 300 and 500.

## Changes

### Implementation

[support/port124.py](support/port124.py) writes `train.py` from run 103's source. With `R124_VALUE_RESIDUAL=1`, the model computes V1 = norm(x0)·W_vᵀ once per forward. W_v is the value rows of block 0's fused QKV weight, so V1 is block 0's raw value projection.

- **The residual:** every later block adds λ_l·V1 to its value input, through the value-embedding and memory path that the fused QKV kernels already carry.
- **λ:** starts at zero and trains with the value-mix lambdas.
- **Gradients:** the weight is detached in this read. Block 0's QKV gradient is the fused kernel's direct write, so V1 passes gradients only to x0 and λ.
- **Config:** `GPTConfig.value_residual` stores the setting.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**`vres-01`: strongly negative. All three criteria fail.**

Attempt `probe-1800-vres-01` ran on date withheld from time withheld to time withheld with phase `complete`.

- **114 `probe-1800-ctl-01`** — Updates: 2,226; Loss at 10 / 100 / 300 / 500 / 2000: 8.021 / 4.009 / 3.187 / 3.040 / 2.577; Val BPB: 0.806055; CORE: 0.2020
- **124 `probe-1800-vres-01`** — Updates: 2,105; Loss at 10 / 100 / 300 / 500 / 2000: 10.059 / 4.961 / 3.447 / 3.240 / 2.699; Val BPB: 0.848258; CORE: 0.1601
- **Change** — Updates: −5.4%; Loss at 10 / 100 / 300 / 500 / 2000: —; Val BPB: +0.0422; CORE: −0.0419

- **Criteria.** The composite change is +0.1021, against at most −0.005 required. The run made 2,105 updates, against at least 2,180 (0.81 s per update, against 0.76). Loss is +0.26 at update 300 and +0.20 at update 500.
- **Where it goes wrong.** Loss matches the control at update 1, as expected from zero-initialized gains. By update 10 it is already 2.0 nats behind, and it never recovers.
- **Likely cause.** The gains move too fast. They train at `SCALAR_LR` 0.25, and AdamW steps of that size from zero take λ to O(0.1–1) within a few updates. That adds block 0's unnormalized values into every block's value input at once.
- **Next.** Not retried tonight. A retry would need a much lower gain learning rate or a small fixed λ, and it would still pay the ~6% step-time cost of the extra value projection and adds.

Checkpoint: `out/probe/probe-1800-vres-01/final.pt` (sha256 prefix `1bd2d8d5f9d595d6`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.

## Analysis

### Validation evidence

[support/check_124.py](support/check_124.py) passed at date withheld; the result is in [artifacts/local-checks.json](artifacts/local-checks.json). It ran small CPU models with and without host memory.

- **Residual off:** bitwise run 103's logits and loss.
- **Zero λ:** bitwise the identity.
- **Gradients:** λ gets gradients on every block that mixes values, and block 0's QKV gradient is unchanged.
- **Optimizer:** λ sits in the value-mix scalar group.
- **Reload:** a checkpoint reload gives the same logits.
- **Tooling:** prepare's submission check and ruff pass.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-vres-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-vres-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-vres-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-vres-01/executed-control.sh` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-vres-01/eval-public.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-vres-01/core.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-vres-01/core-provenance.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-vres-01/core-status.json` (local output; also retained in the immutable archive)

Selected probe: `probe-1800-vres-01`, BPB 0.8482584414709301, CORE 0.1600887652456754. Both pinned scorers completed all 22 CORE tasks. Other attempts remain in the import analysis.

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Scored probe misses its declared criterion; both pinned scorer results and server evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
