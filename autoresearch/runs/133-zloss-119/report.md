# Run 133: Auxiliary z-loss probe on the maxcore02 configuration

## Idea

A one-shot probe (plan item A11) of the PaLM z-loss on top of [run 119](../119-autodata-103/report.md)'s source under its maxcore02 configuration. The literature reports a stabilizer, not a BPB gain at our scale, so the probe asks only whether it costs or buys anything at 1,800 s.

## Hypothesis

Declared before any device run in [artifacts/experiment-plan.json](artifacts/experiment-plan.json): attempt `probe-1800-zloss1e4-01` (`run_probe.sh zloss1e4 1e-4`), against 119 `probe-1800-relaid-maxcore02-01` (2,091 updates, val BPB 0.811920, CORE 0.2246). Pass: val BPB ≤ 0.81112 at a similar update count and CORE ≥ 0.2146 (probe CORE can only veto); otherwise the z-loss line closes.

Compliance is unchanged from runs 103 and 119: no new tensor, no fitted values; c from PaLM.

## Changes

### Implementation

[support/port133.py](support/port133.py) writes `train.py` from run 119's source `f0bf1ecf` (`train_v14.py`) with one switch: `R133_ZLOSS = c` makes the training loss `CE + c · mean(lse²)`, where `lse` is the log-partition of the softcapped logits (`10 · tanh(z / 10)`), the same logits whose softmax the CE uses, averaged over the same tokens (the fused head takes a plain mean over every token; no target is ignored on this path).

No device kernel changes. `head_ce_fwd` already returns `lse`; the forward adds the term in a small compiled helper. The backward passes `lse − log1p(2c · lse)` to the unchanged `softcap_ce_bwd3`, whose `p = exp(s − lse)` then becomes `(1 + 2c · lse) · p`: exactly the z-loss gradient added to the CE gradient (the argument stays positive because `lse ≥ log 32768 − 10 = 0.40`). Both fused heads (`_HeadCE`, `_HeadCEOM`) get the change; every other head path with targets refuses a non-zero switch.

Evaluation is untouched: scoring calls `model(x)` without targets, and `inference.py` is run 119's byte for byte. The logged loss, the number the bad-loss check (NaN or > 100) sees, is `CE + c · mean(lse²)`: about +0.01 to +0.04 at c = 1e-4, so training-loss comparisons with the control carry that offset. Unset, loss and gradients match run 119's bit for bit. [support/run_probe.sh](support/run_probe.sh) sets maxcore02's R119_* switches (exactly `package_119.MAXCORE02_ENV`) and `R133_ZLOSS`.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Pending.

## Analysis

### Validation evidence

[support/check_133.py](support/check_133.py) passed on CPU ([artifacts/local-checks.json](artifacts/local-checks.json)): the port of the parent, run 119's `inference.py`, the runner's switches, prepare's submission check and ruff, plus a numeric test of the real `_HeadCE` on tiny tensors (`softcap_ce_bwd3` in NKI's CPU simulator, `head_ce_fwd` replaced by a float64 reference):

- **Unset:** loss, dz, dx and dw bitwise the parent's.
- **Set:** the loss equals CE + c · mean(lse²) by hand; the kernel's dz equals the float64 gradient of that loss to within bf16 rounding (99.9% of elements within half an ulp) at c = 1e-4 and 0.05.
- **Output-memory head:** `_HeadCEOM` gives the same result.

During preparation, `nki.simulate`'s target auto-detection ran `neuron-ls`, which opened `/dev/neuron0` briefly (a read-only query) while run 128 trained; the check now sets `NEURON_PLATFORM_TARGET_OVERRIDE=trn2` and was re-run under strace with zero device opens. Run 128 was unaffected. The device path was not run.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

## Conclusion

**Ledger decision:** `pending`.

Server preparation imported with original provenance; no device attempt recorded.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
