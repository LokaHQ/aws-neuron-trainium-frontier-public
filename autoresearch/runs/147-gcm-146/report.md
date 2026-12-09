# Run 147: Gradient-trained candidate memory (GCM)

## Idea

GCM probe BPB0.813391; CORE skipped by user order; candidate rejected, no four-hour run.

Run 80's saved count tables are our largest official BPB gain: −0.057, from about 200 GB of exact long-context "this context was followed by token y" entries. AWS ruled them stored data, so they are capped at 1 GiB, and at 1 GiB the gain falls to about −0.001 to −0.002 (run 94: −0.0015, the n-gram store: −0.0011). Run 94's training loss, which read the full uncapped count scratch, still led its control by about 0.025 nats at matched updates. The information is not redundant with the hm8 hashed input tables; only the stored-data cap removes it.

Run 147 keeps the information as **eligible trained parameters**. Those are unlimited in size: zero-initialised, written only by the model's own output-loss gradient, with row-wise updates and full-size first steps allowed.

- For position t and each order o (6 and 12 tokens), the context hashes to one bucket of 64 fp16 slots in each of J = 2 host tables.
- The 16 candidates are the 8 largest raw logits of each vocab half (NKI `gcm_top16`: `max8` + `nc_find_index8`, 4.6 ms per update).
- Candidate y reads slot `slot_j(y)`, a fixed hash of the token id, from each of its J buckets. Its logit gets `b = sum_o min_j entry`, added after the softcap.
- Every other token gets nothing. The candidates and their biases depend only on the position's own context and logits, so the scorer is causal, stateless and batch-independent.
- The update is the loss gradient with respect to b, applied as projected SGD on [0, BMAX]:
  - the target candidate gets `lr (1 - p'_t)`, conservative over the J entries;
  - in v2, every other candidate with `p'_k > 0.02` gets `-lr p'_k` on its argmin entry.
- Updates apply only where the context was seen before in this run. A discarded host bloom bitset is the gate, the allowed "discarded count scratch".
- Buckets are prefetched with the batch (`stage`, 12-18 ms host time, overlapped) and read on the device. Writes happen on the host after the update (about 3 ms).

## Hypothesis

The original server hypothesis and declared criteria are preserved below. Parent: [146-xolt3-hm8-119](../146-xolt3-hm8-119/report.md).

## Changes

### Implementation

- `R147_GCM*` switches.
- `gcm_top16` (NKI).
- `GCMTrainer` (host tables in `$HOSTMEM_SHM_ROOT/gcm147`, posix_fallocate + MAP_POPULATE).
- `_HeadCEGcm`, `_gcm_fwd_graph` / `_gcm_bwd_graph` (device graphs).
- Scoring: `GcmHostTable`, `gcm_score_logits` (host buckets of the memory-mapped checkpoint tensor, then device candidates).
- Export of the shared tables into `final.pt`, with a barrier before rank 0's save.
- Config fields (popped when off).
- `support/run_attempt.sh screen`: a checkpoint-free train-loss screen on the 1800 s schedule, adapted from run 146's runner.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Matched-update train loss against probe-1800-hm8x2ng-01 (same data stream, same 1800 s schedule; `support/compare_losses.py`):

**Screen:**

- **gcm-a-01** — Rule: v1: target-only writes, lr 2, bmax 8; 0-100: +0.0031; 100-200: +0.0158; 200-300: +0.0199; 300-400: +0.0211; 400-500: +0.0218; 500-600: +0.0204; 600-700: +0.0242; dt: 0.92 vs 0.87 s
- **gcm-b-01** — Rule: v2: projected gradient step on all candidates, lr 1, bmax 6; 0-100: -0.0017; 100-200: +0.0033; 200-300: +0.0011; 300-400: +0.0017; 400-500: -0.0013; 500-600: +0.0016; 600-700: +0.0016; dt: 0.915 vs 0.873 s

- **Screen A is negative.** Target-only writes never correct a boost when a context recurs with another continuation.
- **Screen B is neutral.** It averages +0.001 over updates 300-700 against a run-to-run spread of about 0.004, at +5% step time.
- **What the memory did:** at update 650, 13% (order 6) and 5.5% (order 12) of positions had a context seen before in the run, the target was among the 16 candidates 67% of the time, and the mean target bias at hits was 0.09 nats. The memory learns and is read correctly (CPU and device checks), but what it holds adds nothing the hm8 stack (input heads up to order 10) does not already predict at this horizon.

### Screen C: GCM v2 for 3,000 updates on the four-hour schedule (2^28 buckets per table)

Matched-update train loss against `full-14400-fp8x2ng-01`, whose first 800 updates match the hm8 baseline within ±0.006:

- **gcm-c-01** — 0-500: +0.0013; 500-1000: +0.0028; 1000-1500: +0.0013; 1500-2000: +0.0013; 2000-2500: +0.0000; 2500-3000: +0.0001; dt: 0.918 vs 0.857 s

- **Coverage at update 2,950** (cumulative): 21% of order-6 contexts and 10% of order-12 contexts had been seen before in the run. The target was among the candidates 75% of the time, with a mean target bias at hits of 0.13 nats.
- **Against the rule:** the predeclared rule was a lead of at least 0.01 nats, growing over updates 1,500-3,000. Screen C fails it.

### Probe D: scored probe-1800-gcm-d-01 (GCM v2, 2^26 buckets, 1800 s; CORE skipped on the user's order)

- **probe-1800-gcm-d-01, GCM on** — val_bpb: **0.813391**; updates: 1,780; EMA samples: 3
- **same checkpoint, GCM off at scoring (`R147_GCM_SCORE_OFF=1`)** — val_bpb: **0.812962**; updates: —; EMA samples: —
- **reference probe-1800-hm8x2ng-01** — val_bpb: 0.809499; updates: ~1,890; EMA samples: 6

- **The finished memory slightly hurts at evaluation:** switching it off improves BPB by 0.0004.
- **Against the reference, +0.0039 BPB:** this is GCM's cost (6% fewer updates, half the EMA samples) with no offsetting gain.
- **Checkpoint:** final.pt 107,637,696,978 B. Non-parameter bytes 1,073,007,550, within the cap.
- **Scoring time:** 333 s (on) and 293 s (off) of the 1,200 s limit.

GCM probe BPB0.813391; CORE skipped by user order; candidate rejected, no four-hour run. Source manifests, exact execution identities, both scorer results and incomplete attempts are retained in the import analysis. Run147 has no CORE score by user order. No active four-hour result is inferred from probe metrics.

## Analysis

### Rules compliance

**Tensor:**

- **`gcm_host.weight` [O·J, 2^27, 64] fp16** — Initialization and updates: zeros; changed only by the target / candidate gradient steps above (the gradient of the model's own loss with respect to the logit bias, sign- and threshold-filtered, projected to [0, BMAX]); Bytes: eligible trained parameters (64 GiB at the screen size)
- **bloom bitsets, hash salts** — Initialization and updates: the bloom is training-time scratch, never saved; the salts are fixed seeds; Bytes: 0 saved

- **Stored data:** unchanged from the parent (the n-gram store, about 1.07 GB).
- **Hyperparameters:** experiment-selected.
- **Training text:** unchanged. Shards 00000-06499 only, seed 42, 64 LNC2 ranks.
- **Scoring:** no cross-example state.

### Validation evidence

- **CPU** (`support/test_gcm.py`, ALL PASS):
  - the loss rows, lse' and dlogits equal a dense autograd reference;
  - the candidates' gradient equals dL/db;
  - the gate, the conservative update, the negative step and the cap;
  - hashing and slot maps;
  - scoring adds exactly the training biases to the same candidates and is causal.
- **Device, one process** (`support/gcm_devtest.py`, ALL PASS):
  - `gcm_top16` is exact on [16384, 32768];
  - the forward graph equals the CPU;
  - the backward graph's dx/dw match within bf16 tolerance.
- **Kernel time:** 4.6 ms. A first measurement of 254 ms included the compile.

[Verified transfer](artifacts/source-transfer-20261101-1815.json), [immutable archive](artifacts/repository-evidence-20261101-1815.json), [original server report](artifacts/server-report-20261101-1815.md). Checkpoints remain server-only by prior user order. Existing divergent files were preserved before canonical source reconciliation. Imported tests describe earlier server checks; this import ran no device checks.

- [import-analysis-20261101-1815.json](artifacts/import-analysis-20261101-1815.json)

## Conclusion

**Ledger decision:** `reject`.

### Recorded probe conclusion

Neither GCM rule improves matched-update training loss on the hm8 stack. Both cost about 5-7% step time. The 3,000-update screen stays level. The scored probe shows the finished memory adds nothing at evaluation (GCM off scores 0.0004 better) and loses 0.0039 BPB to the reference through its cost. GCM is closed: no four-hour run. Run 80's count-table gain is not recovered by a gradient-trained candidate memory: the count tables' value seems to come from exact, immediate, collision-free storage of every continuation, which a gradient-limited, top-16-gated memory cannot reproduce at this scale.

GCM probe BPB0.813391; CORE skipped by user order; candidate rejected, no four-hour run. This handoff adds no launch, queue, submission or parent promotion.

## Next Ideas

Use the recorded go/no-go and current authorized server execution for the next decision. Preserve the best official submission sub-411229e3.
