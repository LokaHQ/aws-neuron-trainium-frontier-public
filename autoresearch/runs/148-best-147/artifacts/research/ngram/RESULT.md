# Run 148 n-gram store: store v2 (ngram-agent result)

Status: final for the measured design; section 7 lists the one unmeasured option.

**Summary.** Store v2 counts one context order (12) from permitted shards the run never trains on (06499 downward),
stores 4-byte top-1 entries (268 M slots in the same 1,072,693,248 B) and mixes with a 4-value gate fitted in-run. Measured with the pinned val scorer on a derived copy of the 4 h checkpoint fp8x2ng-01 whose store was replaced by a
CPU-emulated in-run v2 build (31.2 B tokens): **val_bpb 0.706215 vs 0.711528 with the current store (-0.00531) and
0.712663 without a store (-0.00645)**; within the 1 GiB cap (headroom 734,845 B). Switches: `R119_NGRAM_V2=1` on the
current stack, plus `R119_NGRAM_BUILD_AT=0.83` for an 1800 s probe. Patch: `patch_ngram2.py` (base 83ee874d ->
d5e95aae). A 30-min probe cannot show the gain (it counts ~6 B tokens: ~-0.0015 at 4 h model quality).

## 1. Where the current store (ngram1) loses: measured

Per-position statistics of the 4 h checkpoint (fp8x2ng-01, store off) on 2,097,152 positions of held-out training shard
06499 (2048 eval-layout rows; device dump, `dump_fit.py`), with the checkpoint's own ngram1 table and weights applied on
CPU (`analyze_v2.py`):

| | value |
|---|---|
| model BPB, store off (06499) | 0.712726 (val: 0.712663) |
| ngram1 delta on 06499 | -0.00092 (val: -0.00113) |
| hit rate / top candidate right | 5.26% / 3.47% of positions |
| hits whose candidate is already the model's argmax | 73% |
| model p(y) at the right hits | 0.858 mean; > 0.5 at 88.6% of them |
| oracle bound (w = 1 exactly where the store is right, 0 elsewhere) | -0.0029 |
| longest matching order of hits (6/8/12/16/24) | 49% / 18% / 5% / 6% / 21% |

The store is built from the model's own training stream and selects by frequency, so it stores what the model has
already memorised. Even a perfect mixing rule could gain only -0.0029. Mixing-rule changes alone cannot fix it; the
content has to change. (The gate fit's ridge, 1e-3 on BPB-scale loss, also pins the per-bucket offsets near 0 in both
stores; irrelevant here, see 3.)

## 2. Design (store v2): `R119_NGRAM=1 R119_NGRAM_V2=1`

Same machinery as ngram1 (rank 0 forks the counting workers before the device exists; counting starts with the charged
clock; doorkeeper bitsets admit a pair at its 3rd occurrence; exact count maps; bucket-range merge; priority histogram;
rank 0's held-out fit batches; scoring-only mixture). Changes:

| | ngram1 (sub-411229e3) | v2 |
|---|---|---|
| source text | the training stream's own shards (00000 upward), rank 0's row groups skipped | shards 06499, 06498, ... downward: text the run never trains on (the stream reads ~365 shards from 00000) |
| orders | 6/8/12/16/24 | one: 12 |
| entry | 8 B: 32-bit tag, order, token, 8-bit p code, count bucket; 8 ways | 4 B: 15-bit fingerprint, 15-bit token, 2-bit count code (3 / 4-7 / 8-15 / 16+); 16 ways (64 B buckets) |
| slots in 1,072,693,248 B | 134 M | 268 M |
| candidates per context | top 2 | top 1, kept when > 0.5 of the context's counted mass |
| priority | log2(top count) + order weight | log2(count) (histogram threshold fills 92% of the slots) |
| mixture | chain over orders, w = sigmoid(W[order, nb]) | q = (1 - w) p_model + w onehot(cand), w = sigmoid(G[count code]) (gate `cc`, 4 values; optional `full`: G[cc, cand == argmax, p_max bin], 64 values) |
| doorkeeper bits | 5 orders x (2^37 + 2^35) = 100 GiB tmpfs | 2^39 + 2^37 = 80 GiB tmpfs |
| doorkeeper locking | one lock per order | 64 lock stripes (one lock serialised 24 workers at 7 k tok/s/worker; striped 0.5-1.1 M) |
| token cap | 20e9 | 30e9 (the measured point) |

Scoring stays causal (position t reads idx[t-11..t] and its own logits), stateless and batch-independent; q is a proper
distribution (the scorer's CE of log q is -log q(y)). The fit: LBFGS on rank 0's captured per-token NLL of its last 64
fit batches (1 M positions; R119_NGRAM_FIT_START as now), byte-weighted, about 2 s. Gate `cc` uses the existing plain
NLL capture (no new device graph); `full` adds a [3, N] capture (NLL, max log-prob, argmax) in a new compiled graph
`head_tok_nll2`, untested on the device, worth only -0.0001 (section 3), so `cc` is the default.

Compliance: the table and gate are count-derived / fitted stored data built inside the timed run from shards
00000-06499 only (the workers refuse any other shard; `R119_NGRAM_SRC_TOP` <= 6499), within the 1 GiB allowance
(section 5); nothing fitted outside the run is loaded. No val, eval-shard or CORE content anywhere. The offline builds
and dumps below are design measurements only (they choose the design and hyperparameters); none of their values enters
a run.

## 3. Measurements

### 3.1 Pinned val scorer on a derived 4 h checkpoint (the headline)

`ckpt/v2-b40-cc.pt` = a copy of `full-14400-fp8x2ng-01/final.pt` (read-only source, never modified) with `ngram.table`
and `ngram.weights` replaced by the v2 table of build40 and the cc gate fitted on the 06499 dump (all 2048 rows),
`model_config` ngram_format "v2", orders (12,), topm 1 (`make_v2_ckpt.py`, 76 s). Scored with the pinned command
(`prepare.py eval-public --device neuron --train-py ngram/train_fp8n_v2.py --checkpoint ... --batch-size 1 --seq-len
1024 --eval-tokens 2097152 --timeout-seconds 1200`; log `eval-v2-b40-cc.log`, time withheld Z under the lock, rc 0).
train_fp8n_v2.py = patch_ngram2.py applied to the checkpoint's own source train_fp8n 06efdf34 (sha256 ee090f18 when
scored; the current e42dfd82 differs only by the build-side R119_NGRAM_TIE switch and dropping ngram_format from a v1
saved config; the v2 scoring code is the same text as in train_v2.py).

| fp8x2ng-01 4 h model with | val_bpb | vs ngram1 | vs store off |
|---|---|---|---|
| store off (run 119 ablation) | 0.712663 | +0.001135 | 0 |
| ngram1 store (official local score; board 0.708085) | 0.711528 | 0 | -0.001135 |
| **store v2 (31.2 B tokens, c >= 4, 212.7 M entries, gate cc)** | **0.706215** | **-0.005313** | **-0.006449** |

eval_seconds 333.4 (limit 1200); checkpoint_size: non_param_bytes 1,073,006,979 of 1,073,741,824, headroom 734,845 B,
within_cap true. The derived copy was deleted after scoring (sha256 65589e87aef90012..., in ckpt-v2-b40-cc.sha256).

### 3.2 The v2 table (build40, CPU emulation of the in-run count)

`count_offline.py` runs the patched train.py's own `NgramCounter` / workers (no training) with
`R119_NGRAM_V2=1 R119_NGRAM_SRC_TOP=6498` (06499 kept out for the fit/test dump), 24 workers, bits 39/37:
31,167,117,469 tokens of 47,807 row groups (shards 06498 down to about 05915) in 1620 s; 505,997,136 top-1 candidates
(c >= 3, share > 0.5); the 92% fill threshold fell at c >= 4: 220,793,444 offered, 212,692,246 stored (79.3% load,
3.7% lost to 16-way bucket overflow, the lowest-priority ones); dump / merge / fill 21.5 / 41.1 / 4.1 s. Stored by count code: 4-7: 168.9 M, 8-15: 35.7 M, 16+: 8.1 M.

### 3.3 Held-out on training shard 06499 (fit on even rows, score odd rows; `analyze_v2.py`, `ridge_test.py`)

| store on the 4 h model | hits | right | delta BPB |
|---|---|---|---|
| ngram1 (checkpoint's table + weights) | 5.26% | 3.47% | -0.00092 (val -0.00113) |
| v2 build40, gate cc (4 params) | 3.49% | 94.3% of hits | -0.00632 (val -0.00645) |
| v2 build40, gate full (64 params, ridge 1e-6) | | | -0.00643 |
| v2 build40, gate full with ngram1's ridge 1e-3 | | | -0.00632 (offsets pinned at 0) |
| v2 build7 (7.0 B tokens, 41.6 M entries: probe-size count) | 1.44% | 92.6% | -0.00151 |
| v2 build40, random half of the entries (106 M) | 1.76% | | -0.00312 |
| v2 build40, random 3/4 (160 M) | 2.64% | | -0.00472 |
| v2 build40 without the 16+ entries (205 M) | | | -0.00598 |
| v2 build40, 4-7 only (169 M) | | | -0.00503 |

- The 06499 estimate predicted the val gain to within 0.0002 (ngram1: 0.0002 too).
- Gain is linear in stored entries (-0.0030 per 100 M entries): the store is capacity-bound at 1 GiB; the value per
  entry is about flat across count codes (16+: -0.0042 / 100 M, 8-15: -0.0027, 4-7: -0.0030).
- The gate: w = 0.85 / 0.78 / 0.44 for count 4-7 / 8-15 / 16+ (frequent contexts are ones the model already knows). The model-aware gate adds only -0.0001 (it lowers w where the model confidently predicts another token).
- A fit on 0.5 M positions gives the same held-out gain as on 1 M (the in-run fit slice is 1 M).
- Oracle bound of build40 (w = 1 exactly at right hits): -0.0077; the cc gate reaches 82% of it.
- Gate features beyond the count code (model agreement / max-probability bins, position in the row) add <= 0.0001 or
  overfit (`posgate.py`): the mixing rule is saturated; what is left is capacity and selection.
- Admission threshold: at 4 h the c >= 3 candidates already exceed the slots 1.9x (506 M for 268 M) and the threshold
  rises to c >= 4, so admitting count-2 pairs cannot help there (at probe scale, 41.6 M entries and 15% load, it would,
  but needs a one-bitset doorkeeper; not implemented). Top-2: top-1 precision is 94%, so a second candidate per context
  would buy little and halve the contexts stored.

## 4. Switches and patch

Apply to a copy of base/train.py (83ee874d) or a train.py derived from it (anchors are the ngram1 code; 22 anchored
edits + the eager captures, every anchor must match exactly once):

    python3 /mnt/frontier-data/frontier-tmp/148-agents/ngram/patch_ngram2.py SRC/train.py DST/train.py
    # needs ngram2_block.py next to patch_ngram2.py; on base 83ee874d the result is
    # sha256 d5e95aae42c51ab5ff84af2b3e0c5fcc5fdb23fbd8cc62d7f887610adc83252c (= ngram/train_v2.py)

Env lines (add to best-stack.env, which already has R119_NGRAM=1 and R119_NGRAM_FIT_START=0.80):

    R119_NGRAM_V2='1'
    R119_NGRAM_BUILD_AT='0.83'     # 1800 s probe only (see 6); leave unset (0.95) for 14400 s

Defaults under R119_NGRAM_V2=1 (no other line needed): R119_NGRAM_ORDERS=12, TOPM 1, R119_NGRAM_SRC_TOP=6499,
R119_NGRAM_DOM=0.5, R119_NGRAM_GATE=cc, R119_NGRAM_TIE=0, R119_NGRAM_CMIN=3, R119_NGRAM_FILL=0.92,
R119_NGRAM_WORKERS=8 (max 24),
R119_NGRAM_BITS1/2=39/37, R119_NGRAM_MAX_TOKENS=30e9, R119_NGRAM_RESERVE_SECONDS=45, R119_NGRAM_BUCKETS=16,760,832. Unset R119_NGRAM_V2: byte-identical behaviour to ngram1 (N8 check).

CPU checks (`test_ngram2.py train_v2.py`, log `test_ngram2.log`, ALL PASS; never opens /dev/neuron*):
N1 select -> build -> lookup round trip, misses miss, no zero entries; N2 log q normalised, equals the reference
(1 - w) p + w onehot to 1e-6, misses keep log_softmax; N3 causal (later tokens changed: earlier outputs bit-identical);
N4 batch-independent (bit-identical); N5 fit: reliable store gets w > 0.5 and lowers BPB, a wrong store gets w < 0.05
and costs < 1e-4; N6 the device capture graph equals the eager capture, cc capture is the plain NLL; N7 meta build +
assign adoption (load_for_eval's path), byte budget; N8 switches with and without R119_NGRAM_V2, and the saved config
carries ngram_format only under v2; N9 ngram_finalize end to end with a fit ring, both gates. `prepare.py check --train-py train_v2.py --inference-py base/inference.py`: passed.

## 5. Stored bytes

| item | bytes |
|---|---|
| v2 table int32 [16,760,832, 16] | 1,072,693,248 (ngram1's int64 [16,760,832, 8]: the same) |
| v2 gate fp32 [4, 16] | 256 (ngram1: 640) |
| other non-parameter buffers of the fp8x2ng-01 model | 262,144 |
| in-run check: tensors + 256 KiB pickle margin | 1,073,217,792 <= 1,073,741,824 (N7; the run's own check prints it) |
| measured on the derived checkpoint (prepare.checkpoint_size_report via the scorer) | non_param 1,073,006,979, headroom 734,845, within_cap true |

Any other stored data added to the 148 stack must fit in the ~0.7 MB headroom (or lower R119_NGRAM_BUCKETS: about
-0.0030 BPB per 100 M entries, i.e. per 400 MB).

## 6. Timing and reserve

- Count rate (v2 single order, striped locks, nice 10): 0.9-1.3 M tokens/s/worker on an idle host; 0.52-0.56 M with
  an hm8 64-rank screen running beside it (the realistic in-run load; ngram1's 5 orders reached about 0.18 M).
- 14,400 s: 8 workers reach the 30e9 cap at about 6,700-7,200 s (progress ~0.48); the workers then build on their own
  in the background (build40: dump/merge/fill 67 s at 24 workers; 8 workers carry 3x the per-worker volume, so
  ~200 s idle, <= ~400 s loaded), long before NGRAM_BUILD_AT 0.95. Finalize: wait ~0, lookup + fit of the 1 M fit
  positions 2.0 s (measured). Reserve unchanged (R119_NGRAM_RESERVE_SECONDS 45; total 135 s with the hm8 stack).
- 1,800 s probe: training stops at ~1,660 s (reserve 135 s), so the default BUILD_AT 0.95 is never reached and the
  whole build would be charged at finalize. With `R119_NGRAM_BUILD_AT=0.83` counting stops at ~1,494 s (about 6.4 B
  tokens), the build (build7: 15.5 s at 24 workers for 7 B tokens; ~45 s idle, <= ~100 s loaded at 8 workers) runs
  while the last ~166 s train, and finalize waits ~0. Total reserve stays 135 s (<= 170 s).
- Scoring: eval_seconds 333 (ngram1 run: 352 s wall) of 1,200; CORE: one CPU lookup + one max/gather/scatter per
  forward, as ngram1 (which passed CORE at 3,600 s).
- Host memory in-run: doorkeeper bits 80 GiB tmpfs (ngram1: 100 GiB) + count maps ~20-30 GB.

## 7. Expected gain, the probe, risks

- **14,400 s: -0.0053 BPB vs ngram1 measured on the 4 h model (expected range -0.004 to -0.006)**; -0.0064 vs no store. The store is output-side and changes nothing in training, so a 4 h run with the same model and stack gets this
  directly. Range: a stronger 148 model (larger hm8 tables) may already know more duplicated text; a slower count
  (below ~0.27 M tokens/s/worker the 30e9 cap is not reached by 0.95) gives fewer entries at -0.003 per 100 M.
- **1,800 s probe: the store cannot show its value there.** ~6.4 B tokens give a store like build7: -0.0015 on the 4 h
  model, against ngram1's -0.0013 in probe-1800-hm8x2ng-01's fit (the weaker probe model may gain somewhat more per
  hit). Expect the probe's BPB to move by about -0.0005 to -0.0015 from the store; judge v2 on section 3.1, use the probe only to check mechanics: the train.log line `(ngram1) store: {...}`
  must show tokens_counted ~6 B, threshold, stored, finalize_wait_s ~0, fit_hit_positions > 0 and
  fit_bpb_mixed < fit_bpb_model. `R119_NGRAM_WORKERS=12` or 16 would count ~1.5-2x more in a probe (the 4 h run reaches
  the 30e9 cap with 8) but takes host CPU from the CPU-bound hm8 stack; not measured.
- Risks: (1) host RAM: 80 GiB tmpfs bits beside the hm8 tables; R119_NGRAM_BITS1=38 R119_NGRAM_BITS2=36 halves it
  (more doorkeeper false admissions; not measured). (2) The fit uses rank 0's stream batches (as ngram1); if those
  were ever counted the fit would be optimistic, but v2 counts only shards >= ~05900, far from the stream.
  (3) `R119_NGRAM_GATE=full` adds an untested device graph (head_tok_nll2: max/argmax over the logits) for -0.0001:
  keep `cc`. (4) No device test of the in-run path itself (counter in the training process, capture, finalize): the
  CPU emulation runs the same worker/counter code, N9 runs ngram_finalize, and the capture graph is ngram1's unchanged;
  the probe is the device check. (5) Unmeasured option: `R119_NGRAM_TIE=0.25 R119_NGRAM_FILL=1.10` (dominance
  tie-break inside the c = 3 bin plus overfill; the threshold then admits part of the 285 M c = 3 contexts into the
  ~55 M unused / overflowed slots): by the measured slope roughly -0.0008 to -0.0012 more at 4 h, but a second 25-min
  CPU count was not possible beside the hm8 screens; leave it off unless measured.

## 8. Files (all in /mnt/frontier-data/frontier-tmp/148-agents/ngram/)

- `patch_ngram2.py` + `ngram2_block.py`: the patch; `train_v2.py` (base + patch), `train_v2.diff`;
  `train_fp8n_v2.py` (the scoring copy for the run 119 checkpoint).
- `test_ngram2.py`, `test_ngram2.log`: CPU checks.
- `count_offline.py`, `run_build.sh`, `guard_build.sh`: CPU emulation of the in-run count; `build40/`, `build7/`
  (table.npy + stats.json), `build40.log`, `build7.log`.
- `dump_fit.py`, `dump06499.npz` (2,097,152 positions of shard 06499: x, y, log p(y), max log p, argmax), `dump06499.log`.
- `analyze_v2.py`, `ridge_test.py`, `percc.py`, `capslope.py`, `posgate.py`, `select_study.py` (unused yet); outputs `an-b40-*`, `an-b7-*`, `an-zero-*`.
- `make_v2_ckpt.py`, `score.sh`, `dev_job.sh`, `model.env`; `eval-v2-b40-cc.log` (the pinned scorer's output).
