# Run 146: Them Bones-style output tables (XOLT v3) on run 119's best stack

## Why this run exists

Run 119 (`119-autodata-103`) grew from data selection into the whole BPB/CORE campaign of date withheld. On date withheld the collaborator asked for a new run that captures the current state and the next steps. Run 146 starts from run 119's best four-hour stack and carries the next lever: Them Bones-style exact output-side logit tables. Run 119's report and artifacts remain the record of everything measured before this.

The source in `train.py` (sha256 `dba375c7`) is the last XOLT v3 build, `train_xolt3h.py` (e34861d0), with one redundant `import torch.distributed as dist` removed from the embedded context module so ruff passes. It is **work in progress**: the integrator was adding the capacity fix when the host hung, and the CPU tests have not been rerun on this exact hash. Treat it as the starting point to repair, not as a validated parent.

## Where we stand

| Entry | val BPB | CORE | Composite | Notes |
|---|---|---|---|---|
| **Official Loka entry `sub-d69332f7`** (run 138 (`../138-lanegains-137/report.md`; local artifact): maxcore-04 + `MATRIX_LR` ×0.75 + run 119's gains-only lanes) | 0.718994 | 0.346753 | 0.104938 | rank 4/10 (API date withheld) |
| Previous entry `sub-38a38700` (run 119 maxcore-04) | 0.720008 | 0.341636 | 0.112922 | |
| **Best local 4 h: `full-14400-fp8x2ng-01`** (run 119, not submitted) | **0.711528** | **0.352222** | **0.090187** | would still be rank 4, 0.0148 ahead of the entry |
| Them Bones `sub-79f6f670` | 0.668979 | 0.340019 | 0.065418 | rank 3 |
| Bagers `sub-d7ad6232` | 0.684076 | 0.373910 | 0.033789 | rank 2 |
| shiv `sub-0b3faebd` | 0.682944 | 0.387010 | 0.014775 | rank 1 |

Composite uses the board fit recorded in AGENTS.md (`../../AGENTS.md#public-leaderboard`; local artifact): 0.97425493·BPB − 1.36721737·CORE − 0.12145863. Run 119's notes and the research reports used an older descriptive fit (0.979868751·BPB − 1.447862275·CORE), which ranks the same way. Runs 137–145 (another session) package blind uploads on the maxcore-04 base, using run 119's lanes; they are a separate line from this run.

## What run 119 established (the parts this run builds on)

**Best four-hour stack (`fp8x2ng`, build `train_fp8n` 06efdf34):**
- **Backbone:** 22×1536, 871 M parameters, about 16,644 updates in 4 h.
- **Host tables:** 8 hashed heads × 2^27 rows × 64 dims, gradient-trained and zero-initialised, 68.7 B parameters, stored as fp8 e4m3 in the checkpoint.
- **n-gram store:** 1 GiB output-side store (orders 6, 8, 12, 16, 24), counted in-run from shards 00000–06499.
- **Data:** the "gains-only" CORE lanes.

**Ablations on the 4 h checkpoint, scored with the same pinned public-BPB scorer:**

| Variant | val BPB |
|---|---|
| Official | 0.711528 |
| n-gram store off | 0.712663 |
| Store and host tables off | 0.857010 |
| d22x 4 h (1× bf16 tables), official | 0.715719 |
| d22x 4 h, tables off | 0.840188 |

- The 1 GiB store is worth **−0.0011 BPB** and changes **0 of 91,037** CORE decisions.
- Doubling the input-table rows bought only **about −0.003 BPB**, about the same per doubling as for Them Bones and Bagers (leaders.md (`artifacts/research/leaders.md`; local artifact), scaling.md (`artifacts/research/scaling.md`; local artifact)).

**hm8 memory layout (`train_hm8` 54585c46):**
- int8 host rows with a row scale, one-byte optimizer moments, and moments in private memory.
- Probe `probe-1800-hm8x2ng-01`: BPB 0.809499 against 0.808921 for fp8x2ng, about parity, but `/dev/shm` drops from about 785 GB to **184 GB**.
- That matters for submission: the official runner retrains `train.py`, and its proven `/dev/shm` is about 763 GB.
- `train_hm8` triggers prepare's static warning `forbidden call: __import__()`, which must be fixed before any submission.

**CORE (core.md (`artifacts/research/core.md`; local artifact)):**
- The lanes are nearly exhausted: about +0.002 to +0.007 remains.
- Re-enabling `mcspan` could add +0.001 to +0.005, because fp8x2ng copies letters from the few-shot examples.
  - Before any submission it needs the collaborator's OK as a new construction lane and the open 13-gram audit.
- Dropping `BVALID`/`BVALID_MID` is worth about +0.0007; the lane only pushes cs_algorithms toward "Valid".
- Beyond that, CORE has to come from general model quality.

## The mechanism: XOLT v3, the Them Bones output stack

Leaderboard forensics (leaders.md (`artifacts/research/leaders.md`; local artifact)) attribute about −0.036 of Them Bones' BPB to bf16 full-vocabulary logit tables:

| Piece | Their gain |
|---|---|
| ~90,735 count-selected exact contexts | −0.013 |
| A full 32768² previous-token table | −0.018 |
| Three more 32768² blocks, most likely skip tables keyed by tokens t−2..t−4 | −0.0055 |

XOLT v3 implements the same structure:

- **Tables:**
  - previous-token table and skip tables t−2, t−3, t−4, each 32768 × 32768;
  - 90,736 exact order-2 context rows, keys chosen in-run by count and frozen at update 200;
  - together 221,808 × 32768 = 7.27 B parameters.
  - All rows are zero-initialised and trained only by row SGD on the next-token loss: a running mean over the last 512 hits, 128 for context rows.
  - Each position's rows are summed into the raw logits before the softcap.
- **Layout:** interleaved, so the global row of token table slot k is 4·tok + k; context row c sits at 4·32768 + c; one zero "no key" row follows.
- **Fetch kernel** (`xolt3_k_fetch.py`, mode `acc=3`, from a bf16 copy): one wide gather plus one context gather per tile, summed in PSUM, then a single all_to_all of one table's volume.
- **Scatter kernel** (`xolt3_k_scatter.py`, `olt_exchange_scatter_apply_planned`): one exchange; a host plan from the C++ planner (34 ms) groups entries by 128-row block; one-hot PSUM merge; one read-modify-write with the SGD step fused in. There is no gradient block.
- **Host path:** all host work for update u+1 runs at the next-batch fetch point, so nothing inside an update waits on host–device copies.
- **Scoring:** the tables are mmapped on the host, the K rows are gathered and summed there, then one copy to the device per forward. Estimated eval-public time is about 500 s, against the 1,200 s limit.

### Device evidence

| Item | Result |
|---|---|
| Fetch, 64 ranks, full shapes | bitwise vs reference; K5 interleaved bf16 **49.2 ms**; stacked K5 54.0 ms; K1 30.9 ms (v4 31.0) |
| Scatter planned "tight", 64 ranks, K5 | exchange bitwise, master error 2.3e-5 (tolerance 1.8e-4), deterministic, **59.5 ms**; K1 46.6 ms |
| Scatter **legacy** kernel | **never run on the device** (its 64-rank test was stopped early) |
| XOLT v2 screen (previous-token table only, LR 1, cap 512) | loss −0.0042 at updates 10–100, about 0 at 100–300; +200 ms/update from host round-trips (fixed in v3) |
| XOLT v3 probe `probe-1800-xolt3h-full-01` (cde399a3) | loss vs P1 −0.029 at update 10, −0.017 at 10–50, −0.0008 at 50–100, +0.0015 at 100–150; **+100–110 ms/update (+13%)**; HBM reserved 22.14 GiB (limit ~22.6), 0 OOM |

**The probe did not finish.** At the context freeze (update 200) every plan overflowed the static capacity of (928, 552), which had been sized at update 1 from a proxy. The run fell back to the legacy scatter. That kernel compiled mid-run (charged time), and update 200 never completed: most likely a device hang inside the legacy collective kernel. The probe was stopped at time withheld. Tearing down 64 ranks stuck in a device kernel flooded the Neuron driver and runtime logs, and the host stopped responding at about time withheld. It was rebooted at time withheld. Evidence: probe `train.log` lines 4422–4427, and `journalctl -b -1 -k` from time withheld to time withheld (`neuron_log_dump`, `ncdev_nc_pid_state_dump`, `cores busy`, `Missed N kernel messages`). After the reboot, `neuron-ls` shows all 16 devices healthy. The reboot wiped `/tmp`, including the coordination log, the scratchpad and agent outputs.

### Open quality question

Like XOLT v1 and v2, the token tables help early and the backbone catches up by about update 100. Whether the context rows (from update 200) and the four-hour horizon turn that into a lasting gain is the unanswered question this run must settle. Them Bones measured its gains on four-hour submissions, so a 30-minute probe may understate them.

## Compliance

| Tensor or data | Provenance | Bytes |
|---|---|---|
| XOLT tables `xolt_weight` [221,808, 32768] bf16 | zero-init, row SGD on the model's own loss gradient, in-run | ~14.5 GB, eligible parameters |
| Context keys `xolt_ctx_keys` int32 [90,736] | count-derived in-run from the trainer's own batches, shards 00000–06499 | 362,944 B of stored data |
| n-gram store | count-derived in-run | 1,072,956,032 B |
| Stored data total | store + context keys | about 523 KB under the 1 GiB cap (startup check refuses to exceed it) |
| Host tables (hm8) | zero-init, gradient-trained, exported as fp8 | 68.7 GB, eligible parameters |

No CORE content or CORE statistics enter training. The context selection and the n-gram counting run inside the timed budget. Scoring is causal, stateless and batch-independent (CPU test T5 on 9e3e51dc, max error 0).

## Next steps

| # | Step | Expected gain | Device cost | Gate / who decides |
|---|---|---|---|---|
| 1 | **Make XOLT v3 safe.** Size the planned capacity from real post-freeze context ids with a ≥1.2× margin, or use the always-fitting bound. Replace the legacy fallback with a clean stop, or keep it only after its 64-rank device test passes. Warm every kernel, including the post-freeze shapes, before update 5. Log capacity use every 100 updates. Rerun `test_xolt3.py` T1–T6. | prerequisite | CPU only | must pass before any device run |
| 2 | 64-rank scatter device test of the fixed configuration (and of the legacy kernel if kept) | prerequisite | ~15 min | ALL PASS |
| 3 | **One 30-min XOLT v3 probe** on the fixed build, BPB only, against P1 (0.809499) | −0.003 to −0.012 at 4 h (30 min may understate) | ~45 min | go to 4 h only if BPB beats P1 at fewer updates, or train loss holds a lead after update 300 |
| 4 | Faster fetch: trimmed last tile and fp8 fetch copy (`t8=1`, built, simulator 53/53, not device-tested) | −5 to −12 ms/update | ~20 min devtest | decide on the extra fp8 rounding with the probe numbers |
| 5 | 4 h run: XOLT v3 + hm8 + n-gram store + gains lanes, BPB + CORE | target BPB < 0.705 | ~4.5 h | **the collaborator's explicit order** |
| 6 | Ask AWS for the runner's limits (RAM, `/dev/shm`, disk at the checkpoint path, cores) before submitting anything above about 763 GB of `/dev/shm`; hm8 needs 184 GB | risk removal | none | the collaborator |
| 7 | CORE lanes: re-enable `mcspan`, drop `BVALID`/`BVALID_MID` | +0.002 to +0.006 CORE | rides on the next 4 h | `mcspan` needs the collaborator's OK and the 13-gram audit before submission |
| 8 | n-gram store v2 (store.md (`artifacts/research/store.md`; local artifact)): count unseen permitted text, order 12, top-1, 4-byte entries, confidence-aware gate | −0.004 to −0.007 | one probe | check the "held-out training" wording first |
| 9 | More host-table heads (12–16) on hm8 | about −0.0045 at matched updates | one probe each | only if step time stays within +0.03 s |
| 10 | Fix `train_hm8`'s `__import__()` static warning; rerun `check_submission` | required to submit | CPU | before any submission |

Every four-hour run needs its own order, recorded in `/mnt/frontier-data/the collaborator-queue/ORDER-119-FULL` or a new `ORDER-146-FULL`.

## Files

- `train.py`: XOLT v3 work in progress (`train_xolt3h.py` e34861d0 minus one redundant import, dba375c7). `inference.py` is copied from run 119 and imports this run's `train.py`.
- Parent source: run 119 `artifacts/sources/` (`../119-autodata-103/artifacts/sources/`; local artifact) holds `train_fp8n-06efdf34.py` (the fp8x2ng-01 4 h source), `train_hm8-54585c46.py` (the hm8 parity probe source), run 119's `gen_run.sh` and `SHA256SUMS`. `support/parent/fp8x2ng-01.env` is the parent's full switch line and launch command.
- `support/`: run 119's runners and scorer drivers with the run id changed to 146 (`run_probe_nocore.sh`, `run_probe.sh`, `run_full.sh`, `evaluate_core.sh`, `verify_corpus.py`, `run_traces.sh`, `core_traces.py`), plus the ablation tools `make_variant.py` and `ablate.sh`.
- `support/xolt3/`: build and kernel sources and tests.
  - Patches and modules: `patch_xolt3.py`, `patch_hm8.py`, `patch_ngram1.py`, `patch_fp8host.py`, `xolt3_k_fetch.py` (974b71ad), `xolt3_k_scatter.py` (2fa719b9), `xolt3_ctx.py` (8d6c9760).
  - Device tests and CPU tests: `xolt3_k_fetch_devtest.py`, `xolt3_k_scatter_devtest.py`, `xolt3_ctx_test.py`, `test_xolt3.py`, `xolt2_devtest.py`.
  - `gen_run.119.sh`: run 119's driver, kept for provenance; it still targets run 119's paths.
- `artifacts/research/`: the six research reports from 2026-10-31/11-01 (`leaders`, `core`, `scaling`, `store`, `xolt2`, `xolt3`), the three XOLT v3 kernel/context notes (`xolt3_fetch`, `xolt3_scatter`, `xolt3_ctx`), and the merged leaderboard submissions (`all-submissions-merged.json`).
- `artifacts/source-sha256.txt`: hashes of every file above.
- Evidence that stays in run 119: `out/full/full-14400-fp8x2ng-01` (checkpoint, scores), `out/probe/probe-1800-hm8x2ng-01`, `out/probe/probe-1800-xolt3h-full-01` (the hung probe's log), the ablation results in `/mnt/frontier-data/autodata-analysis/ablate/results.log`, and the CORE traces in `/mnt/frontier-data/autodata-analysis/traces/`.
