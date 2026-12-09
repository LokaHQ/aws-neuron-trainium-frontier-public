# Run 123: Head-wise attention output gate

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 4 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; server reference, absent from this local snapshot): Qwen's gated attention ([arXiv:2505.06708](https://arxiv.org/abs/2505.06708)). At 1.7B parameters and 400B tokens it lowered PPL from 7.499 to 7.404, and it removes most of the attention to the first token.

## Hypothesis

The plan was declared before any device run, in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): one 1,800 s probe, `gate12-01`, against 114 `probe-1800-ctl-01`.

It passes when all three hold:

- the composite change is at most −0.005;
- it runs at least 2,180 updates;
- the health lines are clean at updates 300 and 500.

## Changes

### Implementation

[support/port123.py](support/port123.py) writes `train.py` from run 103's source. With `R123_ATTN_GATE=1`, every attention block multiplies head h's SDPA output by 2·sigmoid(x[..., :12]·W[h]).

- **Inputs:** x is the block's normed attention input, and W has shape [n_head, 12].
- **Initialization:** W starts at zero, so the gate starts at 1 and the model starts as run 103's.
- **Training:** W trains in the aux-scalar AdamW group.
- **Placement:** the gate comes before exclusive self-attention and the output projection.
- **Paths:** it runs on the PM training kernels' output, permuted to the PM position layout, and on the sdpa scoring path.
- **Config:** `GPTConfig.attn_gate` stores the setting, so scoring reads the config, never the environment.

## Results

**Ledger status:** `failed`. **Analysis stage:** `probe`.

**`gate12-01`: no result. The run ran out of device memory at update 2.**

Attempt `probe-1800-gate12-01` started at time withheld on date withheld and stopped at time withheld with phase `training` and exit code 1.

- **What failed.** Rank 49 could not allocate 1 GiB. The allocator's out-of-memory recovery (shelf cleanup, then cache drain) failed. At peak, 22.2 GB of the 25.8 GB of HBM was allocated. 5.4 GB was free in total, but the largest free cached block was 0.25 GB. A runtime assertion then aborted the rank, and torchrun stopped the other ranks.
- **This is not the usual retried failure.** Run 103's probes log hundreds of failed 512 MiB allocations that the allocator recovers from (661 in the 114 control). This attempt hit an unrecoverable one.
- **Likely cause.** The gate adds one extra activation per block. The gated output `y*g` is about 50 MB per block per rank at device batch 16, and it is saved next to the attention output. That is enough to push run 103's memory past what the allocator can recover.
- **Next.** Not retried tonight: the runner queue is fixed through 0140, and then comes 119's overnight slot. A retry needs a memory-neutral form, for example gating fewer blocks, or folding the gate into a kernel that saves only `y` and `g`.

No checkpoint was written.

## Analysis

### Validation evidence

[support/check_123.py](support/check_123.py) passed at date withheld; the result is in [artifacts/local-checks.json](artifacts/local-checks.json).

- **Gate off:** run 103's parameters, and bitwise its logits and loss on a small CPU model.
- **Gate on:** the zero gate is bitwise the identity, gradients reach every block's gate, and the gate matches its formula.
- **PM layout:** the PM-layout gate equals the natural-layout gate, bitwise.
- **Optimizer:** the gate weights sit in the aux-scalar group.
- **Reload:** a checkpoint reload gives the same logits.
- **Tooling:** prepare's submission check and ruff pass.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

Imported attempt evidence:

- `out/probe/probe-1800-gate12-01/status.json` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-gate12-01/train.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-gate12-01/preflight.log` (local output; also retained in the immutable archive)
- `out/probe/probe-1800-gate12-01/executed-control.sh` (local output; also retained in the immutable archive)

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Probe failed before checkpoint/scoring; original server sources and failure evidence imported.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
