# 131-scalarwarm-119: learning-rate warmup for the scalar groups, 1,800 s probe on maxcore02

Run 119 (`../119-autodata-103/report.md`; local artifact)'s source `f0bf1ecf` under its maxcore02 configuration, with one change to the optimizer schedule (plan item A1): the two scalar AdamW groups get a longer warmup than the rest of the model.

## Change

support/port131.py (`support/port131.py`; local artifact) writes `train.py` from `/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py` (`f0bf1ecf`) with 6 anchored edits behind one switch, `R131_SCALAR_WARMUP=K`. When it is set, the learning rate of the `SCALAR_LR` group (0.25: `block_scales`, `ve_lambdas`, `mem_gain`) and of the `AUX_SCALAR_LR` group (0.0625: smear gate, `mem_ctx`, skip weights, OM gains) is multiplied by `min(1, (step + 1) / K)` during their first K updates, on top of `lr_multiplier` (so the scalars also keep the normal 20-update warmup and the cooldown). The embedding, head, value-embedding and Muon groups are unchanged. With the switch unset or 0, no group gets the `scalar_warmup` key, so the source runs run 119's code path bit for bit.

The 64-rank run's `PackedAnvilAdamW` updates these groups through `_small_step` → `_small_adamw_dev`, which derives the learning rate on the device as `lrm × initial_lr` from one shared tensor and never reads `group["lr"]`. The warmup is therefore applied on the device: a wrapper `_small_adamw_dev_warm` scales `lrm` by `clamp((t + 1) / K, max=1)` from the group's own update counter and calls the parent's `_small_adamw_dev` unchanged; no per-step host-to-device copy; the factor is exactly 1.0 from `t = K − 1` on. The single-process `AnvilAdamW` applies the same factor to its host learning rate.

Why: several probes on this architecture went unstable within 300 updates (negative s0/s1 minima in the health lines), and run 124's new gain diverged at the scalar rate; Wortsman et al. 2023 and OLMo 2 tie early instabilities like these to early steps that are too large.

## Checks

support/check_131.py (`support/check_131.py`; local artifact) ran on the CPU through the device guard and passed (artifacts/local-checks.json (`artifacts/local-checks.json`; local artifact)):

- `train.py` is the port of the parent; `inference.py` is run 119's.
- The switch reads 0 unset and 200 at 200; only the two scalar groups get the key.
- `PackedAnvilAdamW._small_step` with a constant unit gradient: at every update 0-500 the scalar and aux groups move by `base × lr_multiplier(s) × min(1, (s + 1)/200)` and an unmarked group by `base × lr_multiplier(s)`, within 1e-6 relative; with the switch off every update equals the parent's bitwise. `AnvilAdamW` agrees and is bitwise the parent's when off.
- The runner exports exactly `package_119.MAXCORE02_ENV` plus the switch; prepare's submission check and ruff pass.

Not checked: the Neuron compile of the new small graph, and the device run.

## Plan

Declared in artifacts/experiment-plan.json (`artifacts/experiment-plan.json`; local artifact). One attempt, `probe-1800-scalarwarm200-01` (`support/run_probe.sh scalarwarm200 200`: `R131_SCALAR_WARMUP=200` plus the maxcore02 switches; 1,800 s, then both pinned scorers), against 119 `probe-1800-relaid-maxcore02-01` (2,091 updates, val BPB 0.811920, CORE 0.2246).

- **Pass:** val BPB ≤ 0.811120 at a similar update count, and CORE ≥ 0.2146 (probe CORE can only veto).
- **Also read:** the health-line s0/s1 minima and the losses at updates 100, 300, 500 and 1000.

Compliance is unchanged from runs 103 and 119: no new tensors, no fitted values, the same training text.

## Results

Pending.
