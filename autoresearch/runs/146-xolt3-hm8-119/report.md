# Run 146: Them Bones-style output tables (XOLT v3) on run 119's best stack

## Idea

Run 119 (`119-autodata-103`) grew from data selection into the whole BPB/CORE campaign of date withheld. On date withheld the collaborator asked for a new run that captures the current state and the next steps. Run 146 starts from run 119's best four-hour stack and carries the next lever: Them Bones-style exact output-side logit tables. Run 119's report and artifacts remain the record of everything measured before this.

The source in `train.py` (sha256 `dba375c7`) is the last XOLT v3 build, `train_xolt3h.py` (e34861d0), with one redundant `import torch.distributed as dist` removed from the embedded context module so ruff passes. It was **work in progress** when this report was first written. The date withheld recovery (below) repaired it in place to `26a34bd9`, which ran on the device. The WIP and parent sources are kept in `artifacts/sources/`.

## Hypothesis

The original server hypothesis and declared criteria are preserved below. Parent: [119-autodata-103](../119-autodata-103/report.md).

### Original quality question

Like XOLT v1 and v2, the token tables help early and the backbone catches up by about update 100. Whether the context rows (from update 200) and the four-hour horizon turn that into a lasting gain is the unanswered question this run must settle. Them Bones measured its gains on four-hour submissions, so a 30-minute probe may understate them.

## Changes

### The mechanism: XOLT v3, the Them Bones output stack

Leaderboard forensics ([leaders.md](artifacts/research/leaders.md)) attribute about −0.036 of Them Bones' BPB to bf16 full-vocabulary logit tables:

**Piece:**

- **~90,735 count-selected exact contexts** — Their gain: −0.013
- **A full 32768² previous-token table** — Their gain: −0.018
- **Three more 32768² blocks, most likely skip tables keyed by tokens t−2..t−4** — Their gain: −0.0055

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

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

XOLT repaired and scored: probe BPB0.826559 / CORE0.240406; four-hour gate NO-GO.

### Device evidence

**Item:**

- **Fetch, 64 ranks, full shapes** — Result: bitwise vs reference; K5 interleaved bf16 **49.2 ms**; stacked K5 54.0 ms; K1 30.9 ms (v4 31.0)
- **Scatter planned "tight", 64 ranks, K5** — Result: exchange bitwise, master error 2.3e-5 (tolerance 1.8e-4), deterministic, **59.5 ms**; K1 46.6 ms
- Scatter **legacy** kernel — Result: **never run on the device** (its 64-rank test was stopped early)
- **XOLT v2 screen (previous-token table only, LR 1, cap 512)** — Result: loss −0.0042 at updates 10–100, about 0 at 100–300; +200 ms/update from host round-trips (fixed in v3)
- **XOLT v3 probe `probe-1800-xolt3h-full-01` (cde399a3)** — Result: loss vs P1 −0.029 at update 10, −0.017 at 10–50, −0.0008 at 50–100, +0.0015 at 100–150; **+100–110 ms/update (+13%)**; HBM reserved 22.14 GiB (limit ~22.6), 0 OOM

**The probe did not finish.** At the context freeze (update 200) every plan overflowed the static capacity of (928, 552), which had been sized at update 1 from a proxy. The run fell back to the legacy scatter. That kernel had never been compiled, and update 200 never completed. **Corrected date withheld (recovery audit):** at SIGTERM, rank 0 was still waiting on the compilation service for `olt_exchange_scatter_apply` (train.log line 4491), so the stall was a mid-run compile, not an established device hang. At time withheld a 64-rank scatter devtest (`/mnt/frontier-data/frontier-tmp/xolt3-scatter-oob-20261101T012355Z`) was launched while the probe's 64 workers still owned every core. Its ranks failed NRT init ("Logical Neuron Core(s) not available") with kernel state dumps. The probe was SIGTERMed at time withheld, and the host stopped responding at about time withheld. The overlapping device launch plus the 64-rank teardown is the best-supported trigger. It was rebooted at time withheld. Evidence: probe `train.log` lines 4422–4427, and `journalctl -b -1 -k` from time withheld to time withheld (`neuron_log_dump`, `ncdev_nc_pid_state_dump`, `cores busy`, `Missed N kernel messages`). After the reboot, `neuron-ls` shows all 16 devices healthy. The reboot wiped `/tmp`, including the coordination log, the scratchpad and agent outputs.

### Recovery, repair and probe (the user's handoff)


**Repairs to `train.py`, dba375c7 → `26a34bd9`:**
- **Planned-only scatter.** Every runtime path to the legacy kernel is removed. Device ranks refuse any other `R119_XOLT_SCATTER`.
- **Fixed capacity with multi-pass overflow.** The fixed capacity is `R119_XOLT_PLAN_TCAP=960,704`, preallocated at startup. An update that overflows it is split by position bisection into up to `R119_XOLT_PLAN_PASSES=3` phase-2 passes of the same kernel (`exchange=0`), and every entry lands in exactly one pass.
  - The capacity comes from a CPU replay of the parent stream (64 ranks × 213 updates), which reproduced the crashed freeze exactly. After the freeze the plain list needs 610–624 tiles per core. The crashed probe had 552, and `xolt3_capacity`'s per-core halving is not a valid bound.
- **Coordinated abort.** One gloo MAX agreement per update carries the failure flag and ± pass count, plan digest and ids digest. On a failure or a disagreement, every rank drains the device and raises before any H2D or launch of that update.
- **No late compiles.** The exchange=0 pass is compiled at update 0 with an all-pad plan (bitwise no-op), and the clamp is warmed on the zero masters.
- **Export.** The broadcasting bug is fixed: only the trained rows are written, and the no-key row stays zero bits. The shm file is `fallocate`d and every phase is agreed over gloo.
- **Scoring.** The fp32 host sum (bitwise equal to the old arithmetic) sends 128 MiB per row instead of 320 MiB.
- **Static warning.** `__import__` is removed and `prepare.py check` passes.

**Checks:**
- **CPU:**
  - `support/xolt3/test_xolt3_safety.py` 43/43, including 6 gloo failure injections;
  - `support/xolt3/test_xolt3.py` 52/52 in 2,222 s, including world-4 export → save → load with bitwise logits, causality, batch invariance and state preservation;
  - `xolt3_ctx_test.py` ALL OK;
  - the NKI simulator.
- **Device, 64 ranks LNC2, exact source** (`artifacts/devtests/`):
  - scatter devtest146 ALL PASS on 7 cases including real post-freeze and 2/3-pass splits: 60.70 ms per update, +33.23 ms per extra pass;
  - fetch devtest146 ALL PASS, bitwise, including an integrated stage → fetch → finish step: 48.27 ms.
- **Repo:** `make check`, the baseline check and `check_phase2` pass. `make lint` fails only on the untracked `99-ctxqa-98/support/check_ctxqa99.py:309`. `runner.py validate` fails because runs 82–146 have no ledger rows (the pre-existing backfill backlog).

**Probe attempts** (environment `support/xolt3r.env` dee35ab2: probe-1800-hm8x2ng-01's 61 switches + XOLT; launcher `support/run_attempt.sh`; plan `artifacts/experiment-plan.json`):

**Attempt:**

- **probe-1800-xolt3r-01** — Outcome: refused by the launch guard before training: uniform 4 KiB per core counter after the clean devtest exits, no owner
- **probe-1800-xolt3r-02** — Outcome: **freeze at update 200 completed** (same selection as the crash), every update 1 pass, ooms 0, dt 0.98–0.99 s; **exit 1 at finalization**: "No tail EMA samples" (the 338 s reserve, 203 s of it XOLT, stops an 1,800 s probe at 0.81 of its budget, before the EMA start at 0.9; no issue at 14,400 s); no checkpoint
- **probe-1800-xolt3r-03** — Outcome: refused by the guard: 2 MiB stale `tensors` counter on one core per LNC2 pair after 02's exception exit, no owner, 0 models
- **probe-1800-xolt3r-04** — Outcome: same source/env + probe-only `R97_PROBE_SAVE=1` (live weights). **Complete:** 1,456 updates, charged 1,576.3 s, final.pt 87,814,796,381 B, stored-data headroom 371,127 B (`out/.../checkpoint-size-report.json`), **public BPB 0.826559** (eval 508 s), **CORE 0.240406** (eval 1,414 s of 3,600)

**Quality** (matched-update online training loss against probe-1800-hm8x2ng-01, same batches):

**Updates:**

- **10–50** — Δ loss (nats): −0.017
- **100–200** — Δ loss (nats): +0.001 to +0.004
- **300–500** — Δ loss (nats): −0.004
- **500–700** — Δ loss (nats): −0.002
- **700–880** — Δ loss (nats): +0.002

- Over updates 300–880, with both runs at lrm 1.0, the mean is about −0.0015 nats, inside the 0.0036 spread between identical attempts 02 and 04. After update 880 the XOLT run's earlier cooldown confounds the comparison.
- Step time is +0.11 s per update (+12.6%).
- Probe 04's BPB (+0.0171 against 0.809499) is biased against XOLT, because its weights are live and unannealed (lrm 0.234, no EMA). CORE 0.2404 is about the nearest 30-min CORE, 0.2409.

**Decision: NO-GO for the conditional four-hour run** ([go-nogo](artifacts/go-nogo-full-14400-xolt3r-01.md)). The run would now run, but the context rows give no lasting matched-update gain, so the projected four-hour BPB is about 0.711–0.717 against 0.711528. Nothing supports val_bpb ≤ 0.6690.

XOLT repaired and scored: probe BPB0.826559 / CORE0.240406; four-hour gate NO-GO. Source manifests, exact execution identities, both scorer results and incomplete attempts are retained in the import analysis. Run147 has no CORE score by user order. No active four-hour result is inferred from probe metrics.

## Analysis

### Reference results

**Entry:**

- **Official Loka entry `sub-d69332f7`** ([run 138](../138-lanegains-137/report.md): maxcore-04 + `MATRIX_LR` ×0.75 + run 119's gains-only lanes) — val BPB: 0.718994; CORE: 0.346753; Composite: 0.104938; Notes: rank 4/10 (API date withheld)
- **Previous entry `sub-38a38700` (run 119 maxcore-04)** — val BPB: 0.720008; CORE: 0.341636; Composite: 0.112922; Notes: —
- **Best local 4 h: `full-14400-fp8x2ng-01`** (run 119; its frozen upload is `sub-411229e3`, already submitted; the board lists only the team best) — val BPB: **0.711528**; CORE: **0.352222**; Composite: **0.090187**; Notes: would still be rank 4, 0.0148 ahead of the entry
- **Them Bones `sub-79f6f670`** — val BPB: 0.668979; CORE: 0.340019; Composite: 0.065418; Notes: rank 3
- **Bagers `sub-d7ad6232`** — val BPB: 0.684076; CORE: 0.373910; Composite: 0.033789; Notes: rank 2
- **shiv `sub-0b3faebd`** — val BPB: 0.682944; CORE: 0.387010; Composite: 0.014775; Notes: rank 1

Composite uses the board fit recorded in [AGENTS.md](../../AGENTS.md#public-leaderboard): 0.97425493·BPB − 1.36721737·CORE − 0.12145863. Run 119's notes and the research reports used an older descriptive fit (0.979868751·BPB − 1.447862275·CORE), which ranks the same way. Runs 137–145 (another session) package blind uploads on the maxcore-04 base, using run 119's lanes; they are a separate line from this run.

### Parent evidence

**Best four-hour stack (`fp8x2ng`, build `train_fp8n` 06efdf34):**
- **Backbone:** 22×1536, 871 M parameters, about 16,644 updates in 4 h.
- **Host tables:** 8 hashed heads × 2^27 rows × 64 dims, gradient-trained and zero-initialised, 68.7 B parameters, stored as fp8 e4m3 in the checkpoint.
- **n-gram store:** 1 GiB output-side store (orders 6, 8, 12, 16, 24), counted in-run from shards 00000–06499.
- **Data:** the "gains-only" CORE lanes.

**Ablations on the 4 h checkpoint, scored with the same pinned public-BPB scorer:**

**Variant:**

- **Official** — val BPB: 0.711528
- **n-gram store off** — val BPB: 0.712663
- **Store and host tables off** — val BPB: 0.857010
- **d22x 4 h (1× bf16 tables), official** — val BPB: 0.715719
- **d22x 4 h, tables off** — val BPB: 0.840188

- The 1 GiB store is worth **−0.0011 BPB** and changes **0 of 91,037** CORE decisions.
- Doubling the input-table rows bought only **about −0.003 BPB**, about the same per doubling as for Them Bones and Bagers ([leaders.md](artifacts/research/leaders.md), [scaling.md](artifacts/research/scaling.md)).

**hm8 memory layout (`train_hm8` 54585c46):**
- int8 host rows with a row scale, one-byte optimizer moments, and moments in private memory.
- Probe `probe-1800-hm8x2ng-01`: BPB 0.809499 against 0.808921 for fp8x2ng, about parity, but `/dev/shm` drops from about 785 GB to **184 GB**.
- That matters for submission: the official runner retrains `train.py`, and its proven `/dev/shm` is about 763 GB.
- `train_hm8` triggers prepare's static warning `forbidden call: __import__()`, which must be fixed before any submission.

**CORE ([core.md](artifacts/research/core.md)):**
- The lanes are nearly exhausted: about +0.002 to +0.007 remains.
- Re-enabling `mcspan` could add +0.001 to +0.005, because fp8x2ng copies letters from the few-shot examples.
  - Before any submission it needs the collaborator's OK as a new construction lane and the open 13-gram audit.
- Dropping `BVALID`/`BVALID_MID` is worth about +0.0007; the lane only pushes cs_algorithms toward "Valid".
- Beyond that, CORE has to come from general model quality.

### Rules compliance

**Tensor or data:**

- **XOLT tables `xolt_weight` [221,808, 32768] bf16** — Provenance: zero-init, row SGD on the model's own loss gradient, in-run; Bytes: ~14.5 GB, eligible parameters
- **Context keys `xolt_ctx_keys` int32 [90,736]** — Provenance: count-derived in-run from the trainer's own batches, shards 00000–06499; Bytes: 362,944 B of stored data
- **n-gram store** — Provenance: count-derived in-run; Bytes: 1,072,956,032 B
- **Stored data total** — Provenance: store + context keys; Bytes: about 523 KB under the 1 GiB cap (startup check refuses to exceed it)
- **Host tables (hm8)** — Provenance: zero-init, gradient-trained, exported as fp8; Bytes: 68.7 GB, eligible parameters

No CORE content or CORE statistics enter training. The context selection and the n-gram counting run inside the timed budget. Scoring is causal, stateless and batch-independent (CPU test T5 on 9e3e51dc, max error 0).

### Source provenance

- `train.py`: XOLT v3 work in progress (`train_xolt3h.py` e34861d0 minus one redundant import, dba375c7). `inference.py` is copied from run 119 and imports this run's `train.py`.
- Parent source: [run 119 `artifacts/sources/`](../119-autodata-103/artifacts/sources/) holds `train_fp8n-06efdf34.py` (the fp8x2ng-01 4 h source), `train_hm8-54585c46.py` (the hm8 parity probe source), run 119's `gen_run.sh` and `SHA256SUMS`. `support/parent/fp8x2ng-01.env` is the parent's full switch line and launch command.
- `support/`: run 119's runners and scorer drivers with the run id changed to 146 (`run_probe_nocore.sh`, `run_probe.sh`, `run_full.sh`, `evaluate_core.sh`, `verify_corpus.py`, `run_traces.sh`, `core_traces.py`), plus the ablation tools `make_variant.py` and `ablate.sh`.
- `support/xolt3/`: build and kernel sources and tests.
  - Patches and modules: `patch_xolt3.py`, `patch_hm8.py`, `patch_ngram1.py`, `patch_fp8host.py`, `xolt3_k_fetch.py` (974b71ad), `xolt3_k_scatter.py` (2fa719b9), `xolt3_ctx.py` (8d6c9760).
  - Device tests and CPU tests: `xolt3_k_fetch_devtest.py`, `xolt3_k_scatter_devtest.py`, `xolt3_ctx_test.py`, `test_xolt3.py`, `xolt2_devtest.py`.
  - `gen_run.119.sh`: run 119's driver, kept for provenance; it still targets run 119's paths.
- `artifacts/research/`: the six research reports from 2026-10-31/11-01 (`leaders`, `core`, `scaling`, `store`, `xolt2`, `xolt3`), the three XOLT v3 kernel/context notes (`xolt3_fetch`, `xolt3_scatter`, `xolt3_ctx`), and the merged leaderboard submissions (`all-submissions-merged.json`).
- `artifacts/source-sha256.txt`: hashes of every file above.
- Evidence that stays in run 119: `out/full/full-14400-fp8x2ng-01` (checkpoint, scores), `out/probe/probe-1800-hm8x2ng-01`, `out/probe/probe-1800-xolt3h-full-01` (the hung probe's log), the ablation results in `/mnt/frontier-data/autodata-analysis/ablate/results.log`, and the CORE traces in `/mnt/frontier-data/autodata-analysis/traces/`.

- date withheld recovery additions:
  - `support/run_attempt.sh` (+ `run_probe.sh` / `run_full.sh`) and the environment files `support/xolt3r.env` / `support/xolt3r-probe.env`;
  - `support/xolt3/test_xolt3_safety.py`, `xolt3_k_scatter_devtest146.py`, `xolt3_k_fetch_devtest146.py`;
  - the plan `artifacts/experiment-plan.json`;
  - the go/no-go `artifacts/go-nogo-full-14400-xolt3r-01.md` and the four-hour order `artifacts/ORDER-146-FULL-20261101T024450Z.md`;
  - the device tests `artifacts/devtests/`;
  - small per-attempt records `artifacts/attempts/` (out/ is not tracked; checkpoints stay on the server);
  - sources `artifacts/sources/` (WIP dba375c7, xolt2h 87eba35f reference);
  - the leaderboard snapshot `artifacts/leaderboard-20261101-0251.json`.

[Verified transfer](artifacts/source-transfer-20261101-1815.json), [immutable archive](artifacts/repository-evidence-20261101-1815.json), [original server report](artifacts/server-report-20261101-1815.md). Checkpoints remain server-only by prior user order. Existing divergent files were preserved before canonical source reconciliation. Imported tests describe earlier server checks; this import ran no device checks.

- [import-analysis-20261101-01.json](artifacts/import-analysis-20261101-01.json)
- [import-analysis-20261101-1815.json](artifacts/import-analysis-20261101-1815.json)

## Conclusion

**Ledger decision:** `reject`.

XOLT repaired and scored: probe BPB0.826559 / CORE0.240406; four-hour gate NO-GO. This handoff adds no launch, queue, submission or parent promotion.

## Next Ideas

1. Step: Keep XOLT v3 parked on this stack: it now runs safely but adds about −0.0015 nats at matched updates for +12.6% step time; Evidence / expected: probe 04; Gate: —
2. Step: If XOLT is revisited, test a variant that cannot be redundant with the hm8 input memory (e.g. XOLT on a stack without host tables, to measure the table's own value), or cut its cost below +3%; Evidence / expected: diagnostic; Gate: new predeclared probe
3. Step: Size `R119_XOLT_RESERVE` from probe 04's measured finalization (~114 s total vs 338 s reserved) before any XOLT four-hour run; Evidence / expected: measured; Gate: before a four-hour run
4. Step: Run 119's open levers stay the realistic BPB route: n-gram store v2 (−0.004 to −0.007 est.), more hm8 heads (−0.0045 at matched updates est.), CORE lanes (+0.002 to +0.006 CORE); Evidence / expected: estimates from run 119; Gate: each its own predeclared probe and order
5.

The single conditional four-hour run under `artifacts/ORDER-146-FULL-20261101T024450Z.md` was **not used** (NO-GO). Checkpoints stay on the server, under the existing checkpoint-transfer exclusion (open item): probe 04's `final.pt`, 87.8 GB, in `out/probe/probe-1800-xolt3r-04`.

Use the recorded go/no-go and current authorized server execution for the next decision. Preserve the best official submission sub-411229e3.
