# 135-lsmooth-119: label smoothing on the training cross-entropy, 1,800 s probe on maxcore02

Plan item A14, one of the "strange" ideas the collaborator asked to try on date withheld. There is no primary evidence that label smoothing helps single-epoch LM pretraining, and BPB rewards calibrated probabilities, so the prior is a small BPB loss. It runs on run 119 (`../119-autodata-103/report.md`; local artifact)'s source `f0bf1ecf` (`train_v14.py`) under the maxcore02 configuration. Control: 119 `probe-1800-relaid-maxcore02-01`.

## Change

support/port135.py (`support/port135.py`; local artifact) writes `train.py` from the parent with 8 anchored edits and one switch, `R135_LABEL_SMOOTH = eps`. Default 0 is the parent's behaviour (every new branch skipped). With the switch on, the training loss becomes `(1 - eps) CE + eps mean_v(-log p_v)`, i.e. `CE + eps (c_target - mean_v c_v)` per token on the same softcapped logits, averaged over all 16,384 tokens per rank with weight 1 each, the mean the parent's fused head uses (that head has no ignored targets or per-token weights).

- **Where:** only the fused training head (`_HeadCE`; `_HeadCEOM` too). Evaluation, BPB scoring and `inference.py` never reach it: scoring calls `model(x)` without targets. Every other head path with targets refuses a non-zero switch.
- **Forward:** `mean_v c_v` comes from the bf16 logits that `head_ce_fwd` already materializes, in 2,048-row blocks.
- **Backward:** no kernel change. `softcap_ce_bwd3` is called with `gscale (1 - eps)` and `lse + log(1 - eps)`, giving `gscale (p - (1 - eps) onehot)(1 - t²)`; the dense remainder `-gscale eps / V (1 - t²)` is added from the saved logits one 2,048-row block at a time, just before that block's head GEMMs, so no second full `[N, V]` buffer joins `logits` and `dz` at the backward peak.
- **Logging:** the `loss` column and the bad-loss check (unchanged) see the smoothed loss, at most `eps (log V + 2 cap)` ≈ 0.3 above the plain CE. Rank 0 also prints `ls step NNNNN | ce X` lines with the plain CE (same EMA and bias correction), comparable with the control's losses.

## Checks

support/check_135.py (`support/check_135.py`; local artifact) passed on CPU through the guard (artifacts/local-checks.json (`artifacts/local-checks.json`; local artifact)), using the real `_HeadCE`, `head_ce_fwd` as a float64 reference and the unchanged `softcap_ce_bwd3` in `nki.simulate`, with row blocks lowered to 64 rows:

- **Unset:** loss, `dz`, `dx` and `dw` bitwise the parent's.
- **Set (eps 0.01 and 0.2):** the loss equals float64 `F.cross_entropy(..., label_smoothing=eps)`; the `dz` the GEMMs read is within the two-rounding bound of the float64 gradient on every element; `dw` within 0.3% of float64; one and four blocks give bitwise equal loss, `dz` and `dx`; the output-memory path matches.
- The source and inference identity, the runner's maxcore02 switches, prepare's submission check and ruff.

An earlier run of this check opened `/dev/neuron0` through `nki.simulate`'s target auto-detection (`neuron-ls`) while run 128 trained; the guard killed it. The check now sets `NEURON_PLATFORM_TARGET_OVERRIDE=trn2` before any NKI import. Run 128 continued normally.

Not checked on the device: speed (estimate +1-2% per update) and memory (estimate about +0.33 GB at the head-backward peak, against about 0.6 GiB modelled headroom; an out-of-memory failure would show within the first updates).

## Plan

Declared in artifacts/experiment-plan.json (`artifacts/experiment-plan.json`; local artifact): `support/run_probe.sh lsmooth001 0.01` for attempt `probe-1800-lsmooth001-01`, against 119 `probe-1800-relaid-maxcore02-01` (2,091 updates, val BPB 0.811920, CORE 0.2246). Pass: val BPB ≤ 0.811120 at a similar update count, CORE ≥ 0.2146 (probe CORE can only veto); otherwise closed at this eps.

Compliance is unchanged from runs 103 and 119: no new tensors, no fitted values, the same training text, untouched evaluators.

## Results

Pending.
