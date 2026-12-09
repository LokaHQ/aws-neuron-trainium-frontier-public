"""Phase 2 baseline, adapted for 64 LNC2 ranks (run 97: run 93 + run 96's tagged output memory scaled to ~1.0B rows over orders 12-32).

This 195,036,182-parameter model uses SmearGate, deep-layer exclusive
self-attention, OrthoInit, ReLU² MLPs, Muon+AdamW, and a compiled
``log_softmax``/NLL loss tail.  The tokenizer, data loader, evaluator and
Neuron graph boundaries are fixed by the competition contract.
"""

from __future__ import annotations

import argparse
import atexit
import bisect
import gc
import hashlib
import json
import math
import os
import queue
import random
import re
import signal
import tempfile
import threading
import time
import unicodedata
from collections import deque
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

# Proxy for process launch, captured before the heavy imports below. Used to
# align the self-managed budget clock with the runner's startup allowance.
_PROCESS_STARTED = time.monotonic()

# Run 75 launch configuration, applied before Neuron runtime imports.
os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = (
    "kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
)
os.environ["NEURON_CC_FLAGS"] = (
    os.environ.get("NEURON_CC_FLAGS", "") + " --logical-nc-config=2"
).strip()

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from prepare import _document_batches  # fixed document reader and per-rank sharding
from prepare import (
    EVAL_TIMEOUT_SECONDS,
    TOKENIZER_VOCAB_SIZE,
    TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS,
    TRAIN_STARTUP_STEPS_EXCLUDED,
    TRAIN_TIME_BUDGET_SECONDS,
    causality_check,
    ensure_tokenizer,
    evaluate_bpb,
    get_dist_info,
    print0,
    record_step_boundary,
)


# -----------------------------------------------------------------------------
# Hyperparameters

SEQ_LEN = 1024
DEPTH = 19
N_EMBD = 1536
HEAD_DIM = 128

DEVICE_BATCH_SIZE = 16
TOTAL_BATCH_SIZE = 1_048_576
TARGET_WORLD_SIZE = 64
NUM_STEPS = 1_000_000
# The official runner charges wall time only after the first five completed
# optimizer steps (the startup/compilation allowance, capped). The budget clock
# restarts at that boundary so the full charged budget is usable even when
# compilation makes the first steps slow.
MAX_TRAIN_SECONDS = TRAIN_TIME_BUDGET_SECONDS
# Final averaging/gathers and checkpoint are charged; reserve explicitly.
CHECKPOINT_RESERVE_SECONDS = 15.0
# Covers the launch -> module-import gap this process cannot observe when
# checking its startup time against the allowance cap.
STARTUP_LAUNCH_MARGIN_SECONDS = 30.0

# 10.0, bracketed by measurement. The cap is not a safety rail: on the trained model the
# RMS logit is ~15.3, 27% of logits exceed C and the peak reaches 8x it, so softcap(z) =
# C*tanh(z/C) compresses the typical logit by a quarter. It turns out that compression is
# BENEFICIAL -- loosening to C=30 cost +0.005337 of quality, tightening to C=10 gained
# -0.0010097 across two seed-42 runs, with tokens unchanged in both. Verified to hold on
# disjoint halves of public_val (-0.00085 and -0.00129) as well as end to end.
LOGIT_SOFTCAP = 10.0

EMBEDDING_LR = 0.5625
UNEMBEDDING_LR = 0.0075
MATRIX_LR = 0.04375   # (d22t) x R119_MATRIX_LR_MULT, applied after the package freeze anchor (spd3)
SCALAR_LR = 0.25   # (d22t) x R119_SCALAR_LR_MULT, applied after the package freeze anchor (spd3)
AUX_SCALAR_LR = 0.0625
WEIGHT_DECAY = 0.0299

# Frontier-positive architecture/training additions.
# BigramHash is off: leave-one-out at seed 42 measured its quality contribution at
# 0.000124 bpb -- one noise floor -- while it cost 3.19% of every step. Removing it was
# worth -0.0014694 across two runs. The table cannot be grown out of the problem either:
# it is already saturated at 261 distinct bigrams per bucket, and widening 3072 -> 65536
# costs 16.7% of the step for identical gather/scatter work. XSA, by contrast, is worth
# 0.007514 for zero parameters and stays.
USE_BIGRAM_HASH = False
BIGRAM_VOCAB_SIZE = 3072
BIGRAM_DIM = 128
# 3, not the 4 inherited from the CUDA record. Bracketed on both sides at seed 42:
# 7 is +0.0029171, 4 is the old baseline, 3 is -0.0028905 over two runs, 2 is -0.0016857,
# 0 is +0.0022527. Layer 3's XSA is ACTIVELY HARMFUL -- removing it is worth -0.002041 of
# quality on top of +1.44% tokens -- while layer 4's is worth +0.001993 and stays. Campaign
# 1 recorded "the optimum is at or below 4" and never tested below it; 4 rode through 141
# runs and five submissions untested.
XSA_LAST_N = 3
# Softmax temperature on top of 1/sqrt(head_dim); QK-norm fixes |q|,|k|, so this sets sharpness.
QK_SOFTMAX_GAIN = 1.5
# Value embeddings (modded-nanogpt): extra token tables mixed into v, U-shared across layers.
# 3 at 16 blocks: tables on layers 0-2 and 13-15 (1 reached only layers 0 and 15).
VALUE_EMBEDS = 3
# None: VE tables train in the embedding group; a float gives them their own AdamW LR.
VALUE_EMBED_LR = 0.1875
# 0: full-width tables; r > 0: [vocab, r] tables with a learned r -> n_embd projection each.
VALUE_EMBED_DIM = 0
# Hashed bigram value tables (Engram-style multi-head hashing): NGRAM_TABLES [vocab, n_embd] tables, each
# indexed by its own hash of the (previous, current) token pair. Their sum is added to the value
# embedding of the first VALUE_EMBEDS layers. Zero-initialized; trained in the value-table group.
NGRAM_TABLES = 2
NGRAM_PRIME = 32749
NGRAM_HASHES = ((31337, 27191), (30011, 19997))
# Host-memory n-gram tables (Engram-style, 40-hostmem): one [HOSTMEM_ROWS, HOSTMEM_DIM] table per head, indexed by
# (sum_j c_j * token[p - j]) mod HOSTMEM_PRIME over the head's multipliers (two: bigram (t-1, t); three: trigram
# (t-2, t-1, t)). Positions without a full window use the reserved rows HOSTMEM_ROWS-1 (no previous token) and
# HOSTMEM_ROWS-2 (trigram position 1). The rows of all heads, concatenated (head k feeds attention head k's value
# slice), are added to the bigram sum on the value embedding of the first VALUE_EMBEDS layers. Zero-initialized.
# Training keeps fp32 master tables and bf16 Adam moments in host shared memory (HostMemory); the checkpoint
# stores the tables as bf16 parameters `hostmem.{k}.weight`. An empty HOSTMEM_HEADS restores 42 exactly.
# 48-hostmem-rows67m: the same pipeline as 44 with 16x the rows per head (2**26 = 67,108,864; 8 heads x 64 values =
# 34.4B parameters; about 344 GB of /dev/shm with fp32 masters, bf16 moments and the bf16 copy). The touched rows
# per step, and so the host work, are unchanged. The prime is the largest below 2**26 - 1; the multipliers are
# uniform draws in [prime/8, prime) from random.Random(48), one tuple per head (four bigram, four trigram).
# 75 (66 on 62): the last two bigram heads become 4-gram heads (66's multipliers, random.Random(66), uniform in
# [prime/8, prime)); orders 2, 2, 4, 4, 3, 3, 3, 3. Same head count, rows and host work per step.
HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), (61200178, 38298074, 28121377, 25574369),
                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),
                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))
HOSTMEM_ROWS = 67_108_864
HOSTMEM_PRIME = 67_108_859
# 64 values per row (smoke40 02: at 128 the owner update outlasted the step even with 3 threads); the K*d memory
# vector fills the first K*d value dims of layers 0-2 (zeros pad the rest).
HOSTMEM_DIM = 64
# 87: the same host-memory rows are also added to the residual stream after the last block, right before the
# final norm and LM head (training and scoring alike), so each row receives the output loss's gradient directly
# instead of only through the values of layers 0-2. No new parameters; the rows stay zero-initialized and are
# updated only by gradients of the model's loss, so stored data and checkpoint bytes are unchanged.
HOSTMEM_OUT = False   # 87a (out-long-01): early gain, slightly worse than run 82 after ~600 updates
# 87c: every block whose attention values do not already receive the host-memory rows (layers 3-18) gets a learned
# scalar gain g (zero-initialized) and mixes v + g * mem through the value-embedding path of its QKV kernel
# (layers 16-18 add g * mem to their value embedding). At g = 0 every block computes run 82's values exactly; the
# rows keep learning through layers 0-2 and each gain learns from them. 16 new scalar parameters, nothing stored.
HOSTMEM_ALL_LAYERS = True


def _r97_flag(name: str, default: bool) -> bool:
    """(92) Training-time switch for short probes (R97_<name>=0/1); every model-changing switch is stored in GPTConfig,
    so scoring never reads the environment."""
    value = os.environ.get(f"R97_{name}")
    return default if value is None else value not in ("0", "false", "False", "")


# (92) Engram-style context gate (scalars only) on 87c's memory value path. Each block with a memory gain reads
# v + g * gate_k(t) * mem_k per memory head k, gate_k(t) = 2 sigmoid(c_k cos_k(t) + d_k) with cos_k the cosine between
# the block input's k-th 64-column group and the row of memory head k: the residual decides per token how much of the
# (possibly hash-collided) row to read. c = d = 0 at init (gate 1: run 87c's function). (c, d) and the gains train at
# AUX_SCALAR_LR (ideas-03 in run 90 saturated sigmoid scalars at SCALAR_LR); the gate reads x without a gradient into it.
# On the device: memgate_fwd / memgate_bwd NKI kernels. s0, s1 and the gains stay unbounded as in 87.
ENGRAM_GATE = _r97_flag("ENGRAM", True)
# (92) Learned U-net skip weights: r = s0 (x + w skip) + s1 x0, w a plain unbounded scalar per decoder block (init 1, as
# modded-nanogpt's skip weights), AUX_SCALAR_LR; on the device inside mix_norm_fwd_w / mix_norm_bwd4w.
SKIP_WEIGHTS = _r97_flag("SKIP_WEIGHTS", True)
# (93) Engram gate fused into the FP8 QKV kernel (lin8rope_gate_fwd_pm / memgate_bwd_g3): the gate's query is the
# block's normed attention input h (what the QKV GEMM reads; the cosine per 64-column group is scale-free) instead of
# the raw block input, and no separate gated value tensor is written. The eager/scoring path computes the same.
ENGRAM_FUSED = _r97_flag("ENGRAM_FUSED", True)
# (93) Query of the fused gate: "h" (the normed attention input) or "x" (the raw block input, run 92's query).
ENGRAM_QUERY = os.environ.get("R97_GATE_QUERY", "h")
if ENGRAM_QUERY not in ("h", "x"):
    raise ValueError(f"unknown R97_GATE_QUERY {ENGRAM_QUERY!r}")
# (92) Normalized residual mix: the forward reads (s0, s1) / ||(s0, s1)|| of each block's raw learnable, unbounded pair.
# Their ratio (stream vs x0) is free; their joint scale, which the loss barely constrains and which drifted ~+2 per
# 100 updates in eu-02 (s0 to 11.5, s1 to 10.5 by update 500; run 88's NaN mechanism), has no effect and no gradient.
# Off in the four-hour source by the user’s decision (2026-10-23): eu-03 (normalized) was level with run 87 from update
# 400 to 1,300, while eu-02 (raw) was 0.004-0.006 ahead at 300-600; the raw pair can drift (eu-02: ~11 by update 500).
NORM_SCALES = _r97_flag("NORM_SCALES", False)
MEM_NORM_EPS = 1e-6
# (92, from 89) Gradient guard: non-finite gradient values are zeroed inside the compiled optimizer graphs (Muon/Anvil
# owner core, table AdamW, small AdamW) and on the host-memory update thread; the Muon owner state and the table state
# are snapshotted and restored per matrix/table when the update turns non-finite or (Muon) moves any element by more than
# ANVIL_MAX_STEP x lr x sqrt(3) (run 89: device all-NaN Anvil output from finite inputs; blocks 0-1 c_fc spike at 5,480).
GRAD_GUARD = _r97_flag("GRAD_GUARD", False)   # (93) off: no event in run 92's 18k updates at 19 blocks; ~20 ms per update
_GUARD_BAD: dict = {}     # name -> fp32 device counter (optimizer graphs) or int (host-memory thread)


def _guarded(g: torch.Tensor, bad: torch.Tensor | None) -> torch.Tensor:
    """g with non-finite values replaced by 0, adding their count to `bad` (traced into the compiled graphs)."""
    if bad is None:
        return g
    bad.add_((~torch.isfinite(g)).sum().to(bad.dtype))
    return torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)


def _guard_counter(key: str, device) -> torch.Tensor | None:
    if not GRAD_GUARD:
        return None
    if key not in _GUARD_BAD:
        _GUARD_BAD[key] = torch.zeros((), dtype=torch.float32, device=device)
    return _GUARD_BAD[key]


def grad_guard_report(step: int, rank: int) -> None:
    for key, count in list(_GUARD_BAD.items()):
        n = int(count)
        if n:
            what = "matrix updates restored (non-finite or oversized)" if key == "muon_skip" else\
                "non-finite gradient values zeroed"
            print(f"gradguard rank {rank} step {step} {key}: {n} {what} since last report", flush=True)
        if isinstance(count, torch.Tensor):
            count.zero_()
        else:
            _GUARD_BAD[key] = 0


def _snap_fn(*ts):
    return tuple(t.clone() for t in ts)


def _commit_fn(skip, olds, news, kdims, max_step=None):
    """Per matrix k (dim kdims[i] of tensor i): keep the new values only if every tensor is finite for k and, when
    max_step is given, no element of tensor 0 moved by more than max_step."""
    ok = None
    for new, kd in zip(news, kdims):
        dims = [d for d in range(new.dim()) if d != kd]
        okk = torch.isfinite(new).all(dim=dims[-1])
        for d in reversed(dims[:-1]):
            okk = okk.all(dim=d)
        ok = okk if ok is None else ok & okk
    if max_step is not None:
        moved = (news[0] - olds[0]).abs()
        kd = kdims[0]
        dims = [d for d in range(moved.dim()) if d != kd]
        small = moved.amax(dim=dims[-1])
        for d in reversed(dims[:-1]):
            small = small.amax(dim=d)
        ok = ok & (small <= max_step)
    skip.add_((~ok).sum().to(skip.dtype))
    for old, new, kd in zip(olds, news, kdims):
        shape = [1] * new.dim()
        shape[kd] = ok.numel()
        new.copy_(torch.where(ok.view(shape), new, old))
    return news[0].reshape(-1).to(COMM_DTYPE)     # the all-gather source, rebuilt from the committed weights


def _snapshot(tensors, neuron: bool):
    """(89) Copies of an optimizer's state before its compiled update, in a separate small graph."""
    fn = _compiled("guard_snapshot", _snap_fn) if neuron else _snap_fn
    return fn(*tensors)


def _commit_or_restore(key: str, snap, tensors, kdims, neuron: bool, max_step=None):
    """(89) After the update: per matrix, restore the snapshot where any state became non-finite, in a separate
    compiled graph (on the device the Anvil core returned an all-NaN matrix from finite inputs at update 415 of
    opt03-01, while the same inputs replay finite on CPU, replay_core89.py). Returns the COMM_DTYPE copy of the
    committed weights for the all-gather (the update's own copy may hold the non-finite values)."""
    fn = _compiled(f"guard_commit_{key}", _commit_fn) if neuron else _commit_fn
    return fn(_guard_counter(key, tensors[0].device), snap, tensors, kdims, max_step)


# (92) Health trace every HEALTH_TRACE_EVERY updates on rank 0: s0/s1 ranges, largest |gain|, gate scalars, skip weights.
HEALTH_TRACE_EVERY = 100
# Pipeline depth: the gather of batch t sees the tables after every update through step t-1-HOSTMEM_STALENESS.
# Update s aggregates as soon as its gradients arrive and applies its writes between the gathers of batches
# s+HOSTMEM_STALENESS and s+HOSTMEM_STALENESS+1 on every rank (about one step of wall time at 2).
HOSTMEM_STALENESS = 2
# Gradient/index exchange slots, cycled by step (one update in flight needs two; three leave margin).
HOSTMEM_SLOTS = 3
# Adam on the touched rows only, with the value-table group's hyperparameters (lr x lrm, no weight decay);
# fp32 master rows, moments stored in bf16 (round to nearest even), the update itself computed in fp32.
HOSTMEM_BETAS = (0.8, 0.995)
HOSTMEM_EPS = 1e-10
# (93) Row optimizer (queue idea A). Every owner keeps a per-row visit counter n (fp32, unsaved optimizer scratch in
# /dev/shm; rows stay zero-initialized and change only through the model's loss gradients):
#   "global": run 87's Adam, bias-corrected with the global update count (a row first touched at update 10,000 gets an
#             uncorrected first step, ~2.8x the intended size with these betas)
#   "row":    the same Adam with per-row bias correction from n (LazyAdam-style)
#   "count":  count-like rows: w <- w + (-HOSTMEM_COUNT_KAPPA * u - w) / n with u the per-row bias-corrected Adam
#             direction, so each row is the running average of its update directions over its own visits (SGD with a
#             1/n per-row step on the loss plus ||w||^2 / (2 kappa)): rows converge like counted statistics
# (93) Probe-only: a step-bounded probe ends before the late-EMA window; with R97_PROBE_SAVE=1 its checkpoint keeps the live
# weights (no blend) so its validation BPB can be measured at matched updates. Never set in a timed run (run_control refuses
# R97_* variables).
PROBE_SAVE_NO_EMA = os.environ.get("R97_PROBE_SAVE", "0") not in ("0", "false", "False", "")
HOSTMEM_ROWOPT = os.environ.get("R97_ROWOPT", "global")   # row-01 lagged run 92 by 0.005-0.013; global-01 matched it
HOSTMEM_COUNT_KAPPA = float(os.environ.get("R97_COUNT_KAPPA", "1.0"))
# (93) Faster row learning (probes): multiplier on the host-memory row learning rate and the rows' Adam beta1
# (0 = no momentum: each visit moves the row at once). Training-only hyperparameters of the host optimizer.
HOSTMEM_LR_MULT = float(os.environ.get("R97_ROW_LR_MULT", "1.0"))
HOSTMEM_BETA1 = float(os.environ.get("R97_ROW_BETA1", str(HOSTMEM_BETAS[0])))
if HOSTMEM_ROWOPT not in ("global", "row", "count"):
    raise ValueError(f"unknown R97_ROWOPT {HOSTMEM_ROWOPT!r}")
# Unique (head, row) keys per owner-update chunk: the chunk's rows, moments and gradients stay in L2.
HOSTMEM_CHUNK = 1024
# Gloo timeout of the update thread's barriers.
HOSTMEM_TIMEOUT_SECONDS = 1800
# Extra finalization reserve when host memory is on: drain the last update, copy and write 68.7 GB of bf16 tables
# (full-size CPU round trip: clone 2.4 s + save 43.6 s; the stop rule keeps the declared schedule horizon and ends
# training this much early, so the reserve must stay below 10% of the budget for the EMA tail to be sampled).
# 80: the 206 GB of count tables are written too (about 130 s at the 1.6 GB/s measured on our server), so the reserve was 360 s.
# 82: that was too short. Run 80's official checkpoint stops after record 123 of 126 (about 261 of 278 GB written), so the
# organizers' disk writes nearer 0.85 GB/s: 278 GB take about 330 s, plus the drain, EMA finalization and table copies before
# the write. The reserve is 600 s; the stop rule then ends training at about 95.7% of the budget (LR multiplier about 0.04).
# 94: measured on bpb94-01 (800 updates, server disk): count compaction 23.4 s (cm-02: 30.4 s) plus the 73.0 GB save,
# 113 s from the end of training to the saved checkpoint; 91's rule max(120, 2 x measured), rounded up to 30 s: 240 s.
# 96: no count compaction (run 93: 75 s), but the output memory adds 537M x 64 bf16 rows (69 GB) and 537 MB of tags: a
# ~143 GB checkpoint, ~90 s at our 1.6 GB/s and ~170 s at the organizers' ~0.85 GB/s, plus the drain and table copies: 330 s
# until the probe's measured finalization says otherwise.
# 103: without the output memory the checkpoint is run 92's ~72 GB again, so run 93's 75 s (runs 92 and 93) applies.
HOSTMEM_RESERVE_SECONDS = 75.0
# Set by main() before building the training model: the tables then live in HostMemory, not in the GPT.
HOSTMEM_EXTERNAL = False
# Intra-op CPU threads per rank for the host-memory gather and update. 3 threads x 64 ranks oversubscribed the
# 192 vCPUs and slowed the step (smoke40 02: 0.51 s vs 0.44 s at 1 thread), so torchrun's 1 thread stays.
HOSTMEM_CPU_THREADS = 1
# (82) Nice level of the host-memory update thread (per-thread setpriority; 0 keeps the default). The 64 training
# threads only launch kernels, but a descheduled one delays its rank and every rank waits for it at the next
# collective; the update thread's results are ordered by barriers, not timing. The loader thread keeps the default:
# reniced too (post3-skew-01) it fell behind, and 7 of 230 updates stalled ~2.4 s waiting for a batch.
BACKGROUND_THREAD_NICE = 10
# (82) Control channel (NaN/stop flags, schedule progress) on a CPU gloo group, reduced asynchronously and read one
# update later, instead of a device all-reduce plus readback that makes every update wait for the slowest rank before
# its forward. Decisions then lag one update: the stop rule keeps two updates of margin and the schedule reads the
# progress of the previous update (not bitwise equal to run 75's schedule, which reads the current one).
CONTROL_ASYNC = True
# Device of the scoring tables at construction; load_for_eval builds them on "meta" and assigns the checkpoint's.
_HOSTMEM_BUILD_DEVICE = "cpu"
# 80: exact n-gram count memory (CountMemory). One int32 table per context order, filled online from the training
# stream by every rank (lock-free, in shared memory like the host tables). An entry packs tag(13) | next token(15) |
# count(3); a slot is addressed by a hash of the order-token context, so each context keeps one candidate next token
# with a small confidence count. Before a batch is inserted its contexts are looked up, so a lookup only ever sees
# earlier data; the lookup (candidate token, count) selects a learned row of a host-memory head (key = token * 8 + count),
# so the network learns from experience how far to trust each order. Slots per order are primes below
# 2**34 (17.18B x 4 bytes = 68.7 GB each); stored as chunks of 2**COUNT_CHUNK_BITS entries.
# 81: these scanned tables are scratch of the timed run and are NOT written to final.pt: counts built from the training
# stream are stored data (AWS rules clarification), limited to 1 GiB of non-parameter bytes. Instead the finished
# scratch tables are compacted (CountMemory.compact) into COUNT_KEEP slots per order, bucketed (COUNT_BUCKET entries per
# bucket, the highest counts win a full bucket), keeping only entries with count >= COUNT_MINS[order]. 235M int32 slots = 940 MB,
# saved as persistent buffers `countmem.{order}.table` (buffers count against the allowance in prepare's own check).
# A lookup during training returns an entry only from count COUNT_MINS[order], the same entries scoring can find. Low orders keep
# only frequent contexts (a high gate), long orders keep every repeated one: entries per slot are far more valuable at low orders.
# 96: no count features and no saved count tables (run 93's model); the count scratch serves only the output memory below.
COUNT_ORDERS = ()
COUNT_SLOTS = ()
COUNT_CHUNK_BITS = 31
COUNT_SEED = 81
COUNT_TAGS = 8191
COUNT_MINS = (3, 4, 2)
COUNT_KEEP = (85_000_000, 21_000_000, 129_000_000)
COUNT_BUCKET = 8
# 94: prediction-redundancy pruning, a cheap entropy-pruning proxy (Stolcke: keep the contexts that change the
# prediction of their shorter context). When a pair is inserted at orders above the first, the entry is flagged (bit 31,
# outside tag13 | token15 | count3) if the next-lower order's lookup at the same position passes its gate and holds the
# same candidate token: the longer context adds no information. Flagged entries are no hits during training and are
# never compacted, so the 940 MB keep informative entries and training sees the entry set scoring will have.
COUNT_PRUNE = os.environ.get("R97_COUNT_PRUNE", "1") not in ("0", "false", "False", "")
# 95: the count heads also read through the Engram gate. The gated blocks (after the first VALUE_EMBEDS) get all
# hashed + count heads' rows, each with its own per-token gate g_k * 2 sigmoid(c_k cos(h_k, m_k) + d_k); in 94 the
# count rows reached layers 0-2 only (through ng, as in 81), which stays. On the device the gated memory spans two V
# blocks (11 * 64 = 704 columns). R97_COUNT_GATE=0 is run 94's model.
COUNT_GATE = _r97_flag("COUNT_GATE", True)
# 95: train the cooldown on the entry set scoring has. In 94 training looked up the ~206 GB scratch to the end while
# scoring reads the 940 MB compaction of it (order 12 kept 129M of 548M entries): the training loss led run 92 by ~0.025
# at matched updates, the public BPB by 0.0015. Here the scratch is compacted once every rank's agreed progress reaches
# COUNT_SWITCH (collective, charged, ~40 s); from then on the loader looks up only the compact tables, exactly as
# GPT.hostmem_lookup does in scoring, and inserts nothing. The end of training reuses that compaction. 0 = compact at the
# end (94). R97_COUNT_SWITCH_STEP (probes only) switches after that update instead.
COUNT_SWITCH = float(os.environ.get("R97_COUNT_SWITCH", "0.8"))
COUNT_SWITCH_STEP = int(os.environ.get("R97_COUNT_SWITCH_STEP", "0"))
if not 0.0 <= COUNT_SWITCH < 1.0:
    raise ValueError(f"R97_COUNT_SWITCH must be in [0, 1): {COUNT_SWITCH}")
COUNT_SCAN_BLOCK = 1 << 24
# Learned rows per count head: one per (candidate token, count) pair, 2**15 tokens x 8 counts. Training spreads them over
# the host-table rows (stride prime // COUNT_KEYS) so the owner ranks share the updates evenly; the checkpoint keeps them
# compact as hostmem.{head}.weight [COUNT_KEYS, HOSTMEM_DIM].
COUNT_KEYS = 1 << 18
COUNT_KEY_MULT = 40503
# 96: output memory (OM). Two more host-memory heads, orders OM_ORDERS, of OM_SLOTS[k] * HOSTMEM_ROWS rows x HOSTMEM_DIM,
# zero-initialized and trained only by the gradient of the model's next-token loss (same owner Adam as the hashed heads).
# They do not enter the backbone: their rows m_k, times a learned scalar gain g_k (OM_GAIN_INIT), reach the logits through a
# fixed random token codebook C [vocab, OM heads * 64] of +-1/8 entries (generated from OM_CODE_SEED, never trained, not
# saved): z = lm_head(norm(x)) + C [g_1 m_1, g_2 m_2] before the softcap (the LM-head GEMM over 1536 + 128 input columns).
# A first update writes a row towards its target's code (the CE gradient's sign per coordinate is the target code's), so a
# context can be stored by one occurrence and read through a decoder that every context shares.
# Membership: each row carries an 8-bit tag of its context (OM tag hash, 1..255; 0 = free). A context whose row holds its tag
# reads and trains that row; any other reads zeros and sends no gradient (abstains). A free row is claimed (tag written) by
# a context whose scratch count entry (CountMemory over OM_ORDERS, discarded after training) has count >= OM_MINS[k], i.e.
# a context that already recurred with the same continuation. Rows are never reset or reassigned. The tags (1 byte per row,
# 537M rows = 537 MB) are stored data saved as buffers `om_tags.{k}.tags`; the rows are trained parameters.
# Host memory: claims land on random rows, so by the end nearly every 4 KB page of the OM state is allocated (640 B per row
# with the fp32 master and bf16 moments): 344 GB, plus the hashed heads' 346 GB and the OM count scratch's 137 GB, ~830 GB of
# the 1000 GB /dev/shm. (The 800-update probe bpb96-01 ran with 4 + 8 slots; 8 slots would reach ~1 TB by the end.)
# 97: run 96's full run measured the OM at -0.0023 public BPB (0.716845 on, 0.719125 off on the same checkpoint); its order-6
# gain fell to ~0.07 (unused) while order 12 rose to ~1.2, and only ~42% of the rows were claimed (the count >= 3/2 gate,
# not the capacity, limited it). So: no order 6; orders 12, 16, 24, 32 (run 80's count tables used 6/12/24); 15 x 2**26 =
# 1,006,632,960 rows, the most 8-bit tags fit beside the other stored bytes under 1 GiB (1,073,741,824); longer orders claim
# on the first recurrence (count >= 1), order 12 on the second. The OM rows keep bf16 Adam moments and a bf16 master (the
# shadow itself, 384 B per row: 387 GB) instead of 96's fp32 master (640 B per row: 644 GB would not fit /dev/shm).
# (103) Off by default: run 97's layouts on run 93's model without the output memory (R97_OM=1 restores run 97).
OM_ORDERS = (12, 16, 24, 32) if _r97_flag("OM", False) else ()
OM_SLOTS = (5, 4, 3, 3)                # x HOSTMEM_ROWS: 335,544,320 + 268,435,456 + 2 x 201,326,592 rows
OM_PRIMES = (335_544_247, 268_435_367, 201_326_519, 201_326_519)  # largest primes below rows - 64
OM_SEED = 97
OM_CODE_SEED = 9797
OM_MINS = (2, 1, 1, 1)
OM_SCRATCH_SLOTS = (8_589_934_583,) * 4   # largest prime below 2**33 (32 GiB of int32 slots per order)
# 97 (probe switch R97_CANON): Engram's tokenizer compression (arXiv:2601.07372) for the 8 hashed heads: every token id is
# replaced by the smallest id whose decoded text has the same NFKC-normalized, lowercased form before hashing (32,768 ids ->
# 26,792 classes with the pinned tokenizer), so "The"/"the" contexts share rows. Data-independent (a function of the
# tokenizer only); saved as the 128 KB int32 buffer `hostmem_canon_ids` (stored data). The OM heads keep exact ids.
CANON = _r97_flag("CANON", False)
# (e4) Hashed-memory addressing switches, default off (an unset switch keeps v19's rows exactly). Every one is stored
# in GPTConfig (hostmem_hash / hostmem_primes / hostmem_span / hostmem_span_cap / hostmem_canon_full), so scoring never
# reads the environment.
#   R119_MEM_SPAN=<heads>: span heads (H-Net-style content-defined chunks). The key of position p is the tokens since
#     the start of the current word (a token whose decoded bytes begin with whitespace, or BOS / a special token;
#     the row start when no word start is in the row yet), the last E4_SPAN_CAP of them, plus a length code
#     min(len, 2 cap) (+ 2 cap + 1 when the span was cut by the row start), plus for R119_MEM_SPAN_PREV heads the
#     previous word's last token. The word-start flags are a tokenizer-only table, saved as the 128 KB int32 buffer
#     `hostmem_wstart` (stored data, counted in the 1 GiB non-parameter allowance).
#   R119_MEM_HASH=xor: Engram's mix: h = (m_0 x[p]) ^ (m_1 x[p-1]) ^ ... over the head's order, one odd multiplier
#     vector shared by every order (random.Random(E4_XOR_SEED), m < 2**47 so each product stays below 2**63), then
#     h mod q_k with a distinct prime q_k per head. The reserved rows of the first order-1 positions are kept.
#   R119_CANON_FULL=1: canonical ids under Engram's full CompressedTokenizer normalizer (implies CANON).
E4_SPAN_CAP = 8
E4_SPAN_SEED = 1194
E4_XOR_SEED = 11904
E4_MULT_BOUND = ((1 << 63) - 1) >> 16   # every hashed value (token id, length code, previous token + 1) is < 2**16


def _e4_heads(value: str) -> tuple:
    """(e4) Sorted distinct head indices of a comma list ("" -> ()); (d22e4) takes the value, not the name."""
    v = value.strip()
    return tuple(sorted({int(t) for t in v.replace(" ", "").split(",") if t})) if v else ()


# (d22e4) the reads of these switches (E4_SPAN, E4_SPAN_PREV, E4_HASH, E4_CANON_FULL) follow d22's DEPTH read,
# after the package freeze anchor
OM_TAGS = 255
OM_GAIN_INIT = float(os.environ.get("R97_OM_GAIN", "0.5"))
OM_LR_MULT = float(os.environ.get("R97_OM_LR_MULT", "1.0"))
# The OM rows' learning rate ignores the cooldown (like a count table, a context first met late still needs a full write).
OM_COOLDOWN = _r97_flag("OM_COOLDOWN", False)
# Diagnostic only, never read from the environment: support/om_off.py scores a copy of this source with OM_OFF = True
# (the OM term dropped from the logits) to measure the memory's own contribution on a probe checkpoint.
OM_OFF = False
# 96: intra-document causal attention (Zhao et al. 2024, "Analysing The Impact of Sequence Composition on Language Model
# Pre-Training", arXiv:2402.13991). doc[b, t] = number of BOS tokens in idx[b, 0..t]; key k is visible from query q only when
# k <= q and doc[b, k] == doc[b, q] (a BOS starts its own document; positions before a row's first BOS form document 0).
# Only attention is masked: the smear gate, the hashed/OM host-memory contexts and the Engram gate still read the tokens
# before a BOS. Stored in GPTConfig.doc_mask (scoring reads the config, never the environment); training ids are computed
# on the loader thread, scoring ids on the CPU from idx (as hostmem_rows does). Training kernels: fa_attn_fwd_pm_doc /
# fa_attn_bwd_pm2_doc; eager/scoring: sdpa with the boolean [B, 1, T, T] mask.
# OFF in 97: run 96's full run lost ~0.004 public BPB to it (0.719125 with the OM off vs run 92's 0.715222).
DOC_MASK = _r97_flag("DOC_MASK", False)
# prepare.Tokenizer's "<|bos|>" id under the pinned tokenizer.pkl (checked against the tokenizer at the start of main).
DOC_BOS_ID = 32759
# FP8 (e4m3, double-row TensorE) MLP forward and dgrad in training; wgrad and scoring stay bf16.
MLP_FP8 = True
# FP8 QKV projection forward and dgrad in training; wgrad and scoring stay bf16.
QKV_FP8 = True
# Recompute the MLP hidden activation r = relu(x W1^T) in the backward (mlp8_hidden, bitwise equal to
# the forward's) instead of keeping it for every layer: 2.87 GB at device batch 16, width 1536.
MLP_RECOMPUTE_HIDDEN = True
# Fuse RoPE + QK RMSNorm into the FP8 QKV GEMM epilogue: q, k, v leave the GEMM head-major,
# the [N, 3C] qkv intermediate is never written, and the backward derives the norm gradient
# from the saved post-norm q, k.
QKV_ROPE_FUSED = True
# Partition-major layout for the training attention path's head tensors (requires QKV_ROPE_FUSED).
ATTN_PM = True
# Leaner RMSNorm backward kernels for the residual glue (mix_norm_bwd3 / add_norm_bwd3).
NORM_BWD_V3 = True
# Reduce-scatter the Muon groups' gradients straight into each rank's shard (packed .grad views).
GRAD_RS = True
# Owner-chunk communication: the 54 Muon matrices are packed into 30 equal 3M-element owner
# chunks and the three vocab tables into ZeRO-1 row shards. One reduce-scatter and one
# all-gather per family move COMM_DTYPE, replacing 64-slot fp32 groups that were 72% padding.
PACKED_COMM = True
# Owner chunks may hold up to this many of the largest Muon matrices when one per rank does not fit.
MUON_CHUNK_MAX_MULTIPLE = 4
# Batches prepared ahead by a background thread (0: synchronous, as in 17).
LOADER_PREFETCH = 4
# Embedding-table gradients over the batch's unique ids only: the loader thread maps tokens to
# a fixed compact vocabulary of EMB_COMPACT_VOCAB rows, the FP8 one-hot kernel runs at that
# size, and one row scatter restores the dense gradient. 0 disables (full-vocab kernel).
EMB_COMPACT_VOCAB = 8192
# Hashed n-gram table gradients on a per-batch compact vocabulary of B*T rows (every row of a batch's
# hashed ids fits): the full-row FP8 one-hot GEMM over 32,768 rows becomes one over 16,384 at device
# batch 16, then the rows scatter back. Same per-row sums in the same order as the full-row path.
NGRAM_COMPACT = True
# Head-merge + attention out-projection fused into one NKI kernel each way (non-XSA layers).
PROJ_FUSED = True
# 82: non-XSA blocks run proj + add-norm + FP8 MLP as one autograd unit on the fused kernels above.
MEGA_POST = True
# 82: every PM block runs mix-norm + FP8 QKV + RoPE + QK-norm as one forward kernel (_MixQkvPM). Off: bitwise
# equal but not faster (single core, pipelined: -0.06 to +0.26 ms per call; the QKV kernel has no engine slack).
MEGA_PRE = False
# Training head: fused NKI GEMM + softcapped log-sum-exp forward and a streaming CE
# backward (scoring stays eager).
HEAD_FUSED = True
COMM_DTYPE = torch.bfloat16
# Table gradients stay fp32: AdamW normalizes per element, so bf16 cancellation in the
# rank sum would flip the sign of near-zero means. Table weights still all-gather in COMM_DTYPE.
TABLE_GRAD_DTYPE = torch.float32
# Muon gradients also reduce-scatter in fp32: the Anvil maps orthogonalize near-low-rank early
# gradients and amplify bf16 rounding of the rank sum into full-rank noise; at 16 blocks one owner
# update diverged on device (26-depth16-fast probe-1800-01). Weights still all-gather in COMM_DTYPE.
MUON_GRAD_DTYPE = torch.float32
# Head merge (+XSA) fused into an FP8 out-projection that reads the PM attention output.
PROJ8_PM = False
# Embedding-table gradients (wte + value embeddings) on FP8 double-row one-hot GEMMs.
EMB_BWD_FP8 = True
# Attention backward keeps dK/dV accumulators in PSUM across query groups.
ATTN_BWD_PSUM = True
# Multi-use activation gradients (x0, U-skip sources) summed inside the mix-norm backward.
GRAD_ACC_FUSED = True
USE_SMEAR = True
USE_ORTHO_INIT = True

WARMUP_STEPS = 20
# LR cooldown over the final COOLDOWN_FRACTION of the charged budget, scheduled by
# wall clock rather than step index: the run stops on the deadline, so the final
# step count is not known when the decay has to begin.
# 0.50, re-derived twice. The original map (0.20 +0.0052, 0.35 baseline, 0.40 -0.00036,
# 0.50 +0.0029) was built under best-fit packing at 2.09 epochs with BigramHash present.
# Under the current recipe the optimum moved a long way: 0.45 beat 0.40 by -0.0006694,
# and 0.50 then beat 0.45 by -0.0002977, each across two seed-42 runs. 0.50 had been
# discarded once as "not separable" against a noise floor that later turned out to be
# 7.5x too large -- see numerical_noise_floor in FACTS.json.
COOLDOWN_FRACTION = 0.50
COOLDOWN_FLOOR = 0.02
# Every distinct learning-rate and momentum scalar is baked into a compiled optimizer
# kernel as a constant, so a value the run has never produced before costs a fresh
# compile. Snapping both schedules onto fixed grids that do not depend on run timing
# bounds the number of distinct values to COOLDOWN_LEVELS + MOMENTUM_LEVELS.
COOLDOWN_LEVELS = 32
MOMENTUM_LEVELS = 8

COMPUTE_DTYPE: torch.dtype = torch.bfloat16
# Frozen inference precision; training retains compute_dtype_for unchanged.
EVAL_COMPUTE_DTYPE = torch.float32


# -----------------------------------------------------------------------------
# Device / distributed setup

def neuron_available() -> bool:
    try:
        torch.device("neuron")
        return True
    except Exception:
        return False


def detect_device_type(requested: str = "") -> str:
    if requested:
        return requested
    return "neuron" if neuron_available() else "cpu"


def compute_dtype_for(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "neuron" else torch.float32


def init_runtime(device_type: str):
    assert device_type in {"cpu", "neuron"}
    torch.manual_seed(42)
    ddp, rank, local_rank, world_size = get_dist_info()
    if ddp and device_type == "neuron":
        dist.init_process_group("neuron")
        device = torch.device("neuron")
    elif ddp:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    else:
        device = torch.device(device_type)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return ddp, rank, local_rank, world_size, device


def cleanup_runtime() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def synchronize(device: torch.device) -> None:
    if device.type == "neuron" and hasattr(torch, "neuron"):
        torch.neuron.synchronize()


# -----------------------------------------------------------------------------
# Model

@dataclass
class GPTConfig:
    sequence_len: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int
    use_bigram_hash: bool = USE_BIGRAM_HASH
    bigram_vocab_size: int = BIGRAM_VOCAB_SIZE
    bigram_dim: int = BIGRAM_DIM
    xsa_last_n: int = XSA_LAST_N
    use_smear: bool = USE_SMEAR
    # Kept so checkpoints produced by earlier candidates remain loadable.
    use_value_residual: bool = False
    use_ortho_init: bool = USE_ORTHO_INIT
    value_embeds: int = 0
    ngram_tables: int = 0
    hostmem_heads: int = 0
    hostmem_rows: int = 0
    hostmem_dim: int = 0
    hostmem_prime: int = 0
    hostmem_spec: tuple = ()
    # (92) feature switches saved with the checkpoint
    engram_gate: bool = False
    skip_weights: bool = False
    norm_scales: bool = False
    engram_on_h: bool = False
    engram_query_x: bool = False
    count_orders: tuple = ()
    count_slots: tuple = ()
    count_chunk_bits: int = 0
    count_seed: int = 0
    count_keep: tuple = ()
    count_min: tuple = ()
    count_prune: bool = False
    count_gate: bool = False   # (95) the Engram gate also covers the count heads
    hostmem_canon: bool = False   # (97) hashed heads hash canonical token ids (CANON)
    # (96) output memory: orders, rows and hash primes per OM head, tag/slot hash seed and codebook seed
    om_orders: tuple = ()
    om_rows: tuple = ()
    om_primes: tuple = ()
    om_seed: int = 0
    om_code_seed: int = 0
    # (96) intra-document causal attention (DOC_MASK); False keeps older checkpoints' plain causal attention
    doc_mask: bool = False
    # (e4) hashed-memory addressing: "" (linear, shared prime) or "xor"; per-head primes (xor); per-head kind
    # (0 n-gram, 1 span, 2 span + previous word's last token; () = all n-gram); span cap; Engram full normalizer
    hostmem_hash: str = ""
    hostmem_primes: tuple = ()
    hostmem_span: tuple = ()
    hostmem_span_cap: int = 0
    hostmem_canon_full: bool = False


def document_ids(idx: torch.Tensor) -> torch.Tensor:
    """(96) int32 [B, T] document id of every position, on the CPU: the number of BOS tokens in idx[b, 0..t].

    Per row and causal (a prefix's ids do not depend on later tokens). Computed on the CPU, like hostmem_rows."""
    x = idx.detach().to("cpu")
    return (x == DOC_BOS_ID).to(torch.int32).cumsum(1, dtype=torch.int32)


def doc_attention_mask(doc: torch.Tensor) -> torch.Tensor:
    """(96) bool [B, 1, T, T] sdpa mask from document ids [B, T]: True where key k is visible from query q, i.e.
    k <= q and doc[b, k] == doc[b, q]."""
    t = doc.shape[1]
    causal = torch.ones(t, t, dtype=torch.bool, device=doc.device).tril()
    return ((doc[:, :, None] == doc[:, None, :]) & causal)[:, None]


def mem_width(config) -> int:
    """(96) Columns of the gathered host-memory vector: the hashed (and count) heads, then the output-memory heads."""
    return (config.hostmem_heads + len(config.om_orders)) * config.hostmem_dim


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


class Linear(nn.Linear):
    """Linear without bias that casts weight to input dtype (bf16 input, f32 weight)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(dtype=x.dtype), None)


def _mix_v(v: torch.Tensor, ve: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    lam = lam.to(v.dtype)
    return lam[0] * v + lam[1] * ve


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Verified compact half-split RoPE from the control
    do not expand it.

    `cos=[c,c]`, `sin=[s,-s]`, so one swap plus one FMA implements
    [x1*c+x2*s, x2*c-x1*s].
    """
    d = x.shape[-1] // 2
    swapped = torch.cat((x[..., d:], x[..., :d]), dim=-1)
    return x * cos + swapped * sin


class SmearGate(nn.Module):
    """Per-channel causal blend of current and previous token embeddings."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate.to(dtype=x.dtype))[None, None, :]
        x_prev = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
        return (1.0 - g) * x + g * x_prev


class BigramHashEmbedding(nn.Module):
    """Learned hashed (previous,current)-token feature from the record stack."""

    def __init__(self, bigram_vocab_size: int, bigram_dim: int, model_dim: int):
        super().__init__()
        if bigram_vocab_size < 2:
            raise ValueError("bigram_vocab_size must be >= 2")
        self.bigram_vocab_size = bigram_vocab_size
        self.embed = nn.Embedding(bigram_vocab_size, bigram_dim)
        self.proj = Linear(bigram_dim, model_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def bigram_hash(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Keep the exact integer hash used in the Parameter Golf record scripts.
        t = token_ids.to(torch.int32)
        mod = self.bigram_vocab_size - 1
        first = torch.full_like(t[..., :1], mod)
        pair = torch.bitwise_xor(36313 * t[..., 1:], 27191 * t[..., :-1]) % mod
        return torch.cat((first, pair), dim=-1).long()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Match the control: parameters stay fp32, but transformer GEMMs execute in
        # COMPUTE_DTYPE (bf16 on Neuron).  Without this cast the new projection would
        # accidentally become an fp32 matmul.
        h = self.embed(self.bigram_hash(token_ids)).to(COMPUTE_DTYPE)
        h = self.proj(h)
        return h * self.scale.to(dtype=h.dtype)


def exclusive_self_attention(y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Algebraic XSA: remove each head's component parallel to its own value.

    Both tensors are [B,H,T,D] in this Trainium implementation, so full MHA is
    simpler than the GQA-aware reshape used by the CUDA record.  No parameters.

    Written as ((y . v) / (v . v)) v rather than the equivalent y - (y . vn) vn with
    vn = normalize(v).  The two are algebraically identical, but the normalize form
    materialises a full [B,H,T,D] bf16 tensor for vn and reads it twice
    this op is
    memory-bandwidth bound, so that costs real time -- 10.37 ms against 5.666 ms
    forward+backward at the training shape, 1.83x.  Reducing onto [B,H,T,1] instead is
    also slightly MORE accurate against a float64 reference on the output and both
    gradients, because it avoids the rounding of forming and re-reading vn.  Compiling
    either form is slower and was rejected on measurement.  F.normalize clamps the norm
    at 1e-12, so the squared norm is clamped at 1e-24 to preserve the same guard.
    """
    yv = (y * v).sum(dim=-1, keepdim=True)
    vv = (v * v).sum(dim=-1, keepdim=True).clamp_min(1e-24)
    return y - (yv / vv) * v


class _Relu2(torch.autograd.Function):
    """relu(h)^2 that saves r = relu(h) and returns grad 2*r*g.

    Bit-identical forward and gradients to `F.relu(h).square()`, but inside the compiled
    MLP island it measured 10.65 vs 11.40 ms fwd+bwd per layer on device: autograd's
    version saves h and recomputes the relu mask in the backward.
    """

    @staticmethod
    def forward(ctx, h):
        r = F.relu(h)
        ctx.save_for_backward(r)
        return r * r

    @staticmethod
    def backward(ctx, grad):
        (r,) = ctx.saved_tensors
        return 2 * r * grad


class MLP(nn.Module):
    compiled_forward = None
    use_fp8 = False
    compiled_residual = None

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = Linear(3 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.compiled_forward is not None:
            return self.compiled_forward(x)
        return self.eager_forward(x)

    def eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())

    def train_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Training-island body
        the scored eager path above is untouched."""
        return self.c_proj(_Relu2.apply(self.c_fc(x)))

    def train_residual(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """`residual + MLP(x)` in one island: 10.60 vs 11.46 ms fwd+bwd per layer with the
        add left eager. It compiles, unlike the attention-side residual that ICEs."""
        return residual + self.train_forward(x)


class CausalSelfAttention(nn.Module):
    """Fused-QKV causal attention with optional deep XSA."""

    compiled_preamble = None
    use_nki_merge = False
    compiled_qkv = None
    use_fp8_qkv = False
    rope_tables = None
    compiled_proj = None

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        assert self.head_dim * self.n_head == config.n_embd
        self.use_xsa = config.xsa_last_n > 0 and layer_idx >= config.n_layer - config.xsa_last_n
        self.c_qkv = Linear(config.n_embd, config.n_embd * 3, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        n_ve, n_layer = config.value_embeds, config.n_layer
        self.ve_index = None
        if n_ve > 0 and 2 * n_ve <= n_layer:
            if layer_idx < n_ve:
                self.ve_index = layer_idx
            elif layer_idx >= n_layer - n_ve:
                self.ve_index = layer_idx - (n_layer - n_ve)
        self.ve_lambdas = nn.Parameter(torch.tensor([0.5, 0.5])) if self.ve_index is not None else None
        # 87c: learned gain of the host-memory rows in this block's values (blocks after the first VALUE_EMBEDS).
        self.mem_gain = (nn.Parameter(torch.zeros(1)) if HOSTMEM_ALL_LAYERS and config.hostmem_heads
                         and layer_idx >= n_ve else None)
        # (92) Engram gate scalars (c_k, d_k) per memory head
        # (94) gate scalars for the hashed heads only (hostmem_heads also counts the count heads); (95) for every
        # memory head when the count heads are gated too
        self.mem_ctx = (nn.Parameter(torch.zeros(2, config.hostmem_heads if config.count_gate
                                                 else len(config.hostmem_spec)))
                        if config.engram_gate and self.mem_gain is not None else None)

    def ve_lam(self):
        """(lambda_v, lambda_ve) for the value mix: the value-embedding gains, or (1, mem_gain) for a block whose
        only value input is the host memory (87c)."""
        if self.ve_lambdas is not None:
            return self.ve_lambdas
        if self.mem_ctx is not None:   # (92) the gated memory value already carries the gain
            return torch.ones(2, dtype=self.mem_gain.dtype, device=self.mem_gain.device)
        return torch.cat((torch.ones_like(self.mem_gain), self.mem_gain))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
                gate=None, doc=None):
        return self.eager_forward(x, cos, sin, ve, gate, doc)

    def eager_preamble(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):
        """Everything between the residual stream and sdpa: QKV GEMM, QK-norm, RoPE, layout.

        Split out so it can be compiled WITHOUT compiling sdpa. The whole-attention island
        is 9x slower than eager off its tuned 512/4-head shape and is disabled for that
        reason, but `F.sdpa` itself is good -- it already lowers to a flash kernel. This
        boundary keeps that kernel untouched while handing the backend the part that is
        pure dispatch and layout: a [B*T,1024]@[1024,3072] GEMM, a reshape, an RMSNorm over
        [B,T,2H,D], the RoPE swap-and-FMA, a transpose and a split. At ~95 us per device
        execution that is a lot of launches around one GEMM.
        """
        b, t, c = x.shape
        qkv = self.c_qkv(x)
        qk = qkv[..., : 2 * c].view(b, t, 2 * self.n_head, self.head_dim)
        qk = norm(apply_rotary_emb(qk, cos, sin)).transpose(1, 2)
        q, k = qk.split(self.n_head, dim=1)
        v = qkv[..., 2 * c :]
        if ve is not None:
            v = _mix_v(v, ve, self.ve_lam())
        v = v.reshape(b, t, self.n_head, self.head_dim).transpose(1, 2)
        return q, k, v

    def pm_ready(self, x: torch.Tensor) -> bool:
        """(82) True when this block takes the PM training path whose output projection can be fused
        with the add-norm and MLP (non-XSA, FP8 QKV with fused RoPE, unfused-FP8 projection)."""
        return (MEGA_POST and self.use_nki_merge and x.device.type == "neuron" and self.use_fp8_qkv
                and QKV_ROPE_FUSED and ATTN_PM and PROJ_FUSED and not PROJ8_PM and not self.use_xsa
                and self.rope_tables is not None and self.rope_tables[0].shape[0] == x.shape[1])

    def pm_qkv_ready(self, x: torch.Tensor) -> bool:
        """(82) True when this block's QKV runs the fused FP8 RoPE PM kernel (XSA blocks included)."""
        return (MEGA_PRE and self.use_nki_merge and x.device.type == "neuron" and self.use_fp8_qkv
                and QKV_ROPE_FUSED and ATTN_PM and not PROJ8_PM
                and self.rope_tables is not None and self.rope_tables[0].shape[0] == x.shape[1])

    def pm_out(self, y: torch.Tensor, v: torch.Tensor, b: int, t: int, c: int) -> torch.Tensor:
        """(82) eager_forward's PM tail (merge [+XSA] and out-projection) for blocks not fused with the MLP."""
        if PROJ_FUSED and not self.use_xsa:
            return _ProjPM.apply(y, self.c_proj.weight).view(b, t, c)
        y = _XsaMergePM.apply(y, v) if self.use_xsa else _MergePM.apply(y)
        if self.compiled_proj is not None:
            return self.compiled_proj(y, self.c_proj.weight)
        return self.c_proj(y)

    def pm_heads(self, x: torch.Tensor, ve: torch.Tensor | None = None, gate=None, doc=None) -> torch.Tensor:
        """(82) The PM attention output y [B, H, T, D] of eager_forward's PM path, before the projection.
        (93) gate: (mem [B, T, K*d], g [K], cd [2, K]) of the fused Engram gate. (96) doc: fp32 [B, T] document ids
        of the masked kernels (DOC_MASK) or None."""
        b, t, c = x.shape
        cos2d, sin2d = self.rope_tables
        q, k, v = self._qkv_pm(x, ve, gate, cos2d, sin2d)
        return _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(self.head_dim), doc)

    def _qkv_pm(self, x, ve, gate, cos2d, sin2d):
        """(93) q, k, v of the PM QKV kernel, with the Engram gate fused in when `gate` is given."""
        b, t, c = x.shape
        ve2 = None if ve is None else ve.reshape(b * t, c)
        lam = None if ve is None else self.ve_lam()
        if gate is not None:
            mem, g, cd, qx = gate
            if lam is None or not lam.requires_grad:
                return _Fp8QkvRopeGatePM.apply(x.reshape(b * t, c), self.c_qkv.weight, ve2, lam, cos2d, sin2d,
                                               mem.reshape(b * t, -1), g, cd,
                                               None if qx is None else qx.reshape(b * t, c))
            # value-embedding blocks (learnable lambda): the gated memory joins the value embedding through the
            # memgate kernel (same query; scaled by lambda_ve, as in the eager path)
            ve2 = _EngramGate.apply(x if qx is None else qx, mem, g, cd, ve).reshape(b * t, c)
        return _Fp8QkvRopePM.apply(x.reshape(b * t, c), self.c_qkv.weight, ve2, lam, cos2d, sin2d)

    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
                      gate=None, doc=None):
        """(96) doc: None (plain causal attention), fp32 [B, T] document ids on the NKI PM path, or the boolean
        [B, 1, T, T] visibility mask (doc_attention_mask) on the sdpa path."""
        # `b, t, c` are still needed by the out-projection reshape below.
        b, t, c = x.shape
        fused_pm = (self.use_nki_merge and x.device.type == "neuron" and self.use_fp8_qkv and QKV_ROPE_FUSED and ATTN_PM
                    and self.rope_tables is not None and self.rope_tables[0].shape[0] == t)
        if gate is not None and not fused_pm:
            # (93) the same gate unfused (CPU / scoring): its query is this attention's normed input x
            ve = _engram_eager(x if gate[3] is None else gate[3], gate[0], gate[1], gate[2], c, ve)
            gate = None
        if (self.use_nki_merge and x.device.type == "neuron" and self.use_fp8_qkv and QKV_ROPE_FUSED
                and self.rope_tables is not None and self.rope_tables[0].shape[0] == t):
            cos2d, sin2d = self.rope_tables
            if ATTN_PM:
                q, k, v = self._qkv_pm(x, ve, gate, cos2d, sin2d)
            else:
                q, k, v = _Fp8QkvRope.apply(x.reshape(b * t, c), self.c_qkv.weight,
                                            None if ve is None else ve.reshape(b * t, c),
                                            None if ve is None else self.ve_lam(), cos2d, sin2d)
            attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.head_dim)
            if ATTN_PM:
                y = _FastAttentionPM.apply(q, k, v, attn_scale, doc)
                if PROJ8_PM:
                    return _Proj8PM.apply(y, v if self.use_xsa else None, self.c_proj.weight)
                if PROJ_FUSED and not self.use_xsa:
                    return _ProjPM.apply(y, self.c_proj.weight).view(b, t, c)
                y = _XsaMergePM.apply(y, v) if self.use_xsa else _MergePM.apply(y)
                if self.compiled_proj is not None:
                    return self.compiled_proj(y, self.c_proj.weight)
                return self.c_proj(y)
        elif self.use_nki_merge and x.device.type == "neuron":
            if self.use_fp8_qkv and ve is not None:
                qkv = _Fp8QkvVe.apply(x.reshape(b * t, c), self.c_qkv.weight, ve.reshape(b * t, c), self.ve_lam())
            elif self.use_fp8_qkv:
                qkv = _Fp8Linear.apply(x.reshape(b * t, c), self.c_qkv.weight)
            else:
                qkv = self.compiled_qkv(x, self.c_qkv.weight).view(b * t, 3 * c)
            if ve is not None and not self.use_fp8_qkv:
                qkv = torch.cat((qkv[:, : 2 * c], _mix_v(qkv[:, 2 * c :], ve.reshape(b * t, c), self.ve_lam())), dim=1)
            if self.rope_tables is not None and self.rope_tables[0].shape[0] == t:
                cos2d, sin2d = self.rope_tables
            else:
                cos2d, sin2d = cos[0, :, 0, :].contiguous(), sin[0, :, 0, :].contiguous()
            q, k, v = _QkvRopeNorm.apply(qkv, cos2d, sin2d)
        else:
            preamble = self.compiled_preamble or self.eager_preamble
            q, k, v = preamble(x, cos, sin, ve)

        attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.head_dim)
        if self.use_nki_merge and x.device.type == "neuron":
            # Training path: custom NKI attention (scored eval keeps eager sdpa below).
            if doc is not None:
                raise NotImplementedError("(96) DOC_MASK needs the PM attention kernels (ATTN_PM, QKV_ROPE_FUSED)")
            y = _FastAttention.apply(q, k, v, attn_scale)
        elif doc is not None:
            # (96) intra-document causal attention: doc is the boolean [B, 1, T, T] mask (causal included)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=doc, scale=attn_scale)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn_scale)
        if self.use_nki_merge and y.device.type == "neuron":
            y = _XsaMerge.apply(y, v) if self.use_xsa else _Merge.apply(y)
            if self.compiled_proj is not None:
                # Same `_qkv_gemm` island as QKV: 2.27 vs 2.56 ms fwd+bwd per layer eager.
                return self.compiled_proj(y, self.c_proj.weight)
            return self.c_proj(y)
        if self.use_xsa:
            y = exclusive_self_attention(y, v)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)


# -----------------------------------------------------------------------------
# NKI residual-glue kernels (training only)
#
# The eager residual glue -- `s0*x + s1*x0`, the two RMSNorms and the residual adds -- is
# memory-bound and torch.compile ICEs on any helper that returns the residual. These
# kernels fuse each norm with the add that feeds it, forward and backward, reading every
# input once. Launched as kernel[2] to use both physical cores of an LNC=2 rank.
# Inlined so train.py stays one self-contained file; unavailable off-device.
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    _NKI_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the Neuron toolchain
    _NKI_AVAILABLE = False

if _NKI_AVAILABLE:

    RMS_EPS = 1.1920928955078125e-07  # torch.finfo(torch.float32).eps, F.rms_norm default
    P_TILE = 128

    # Slots (rows per partition) per chunk. One chunk = one DMA per tensor of
    # [128, K*D]; K*D*2 bytes contiguous per partition. Sized to keep one
    # iteration's SBUF footprint <= ~56 KB/partition so the allocator can keep
    # 2-3 iterations in flight within the 192 KB/partition SBUF.
    # Footprints below are at width 1024; at 1536 they grow 1.5x, so 42 halves the K values that
    # would otherwise exceed ~56 KB/iteration (same per-row arithmetic, smaller DMA chunks).
    K_MIX_FWD = 2        # 48 KB/iter at K=4, width 1024
    K_MIX_FWD_SKIP = 2   # 36 KB/iter
    K_ADD_FWD = 4        # 32 KB/iter
    K_ADD_BWD = 2        # 64 KB/iter at K=4, width 1024
    K_MIX_BWD = 1        # 52 KB/iter at K=2, width 1024

    # dtype of the dh*r product feeding the row dot. bf16 would use the 2x VectorE mode, but
    # measured in sim it moves coef by up to ~5% on rows where sum(dh*r) nearly cancels, which
    # breaks the per-element 1-bf16-step contract on near-zero g. Keep fp32 (bit-faithful to v1).
    _PROD_DTYPE = nl.float32

    # DMA queues (hardware DGE). Loads alternate SP/ACT, stores go on SP.
    _LOAD_ENGINES = (nisa.engine.sync, nisa.engine.scalar)
    _STORE_ENGINE = nisa.engine.sync


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def div_ceil(n, d):
        return (n + d - 1) // d


    def _program_block():
        """Return (prog_id, num_progs) for the optional 1-D SPMD grid."""
        if nl.program_ndim() != 0:
            return nl.program_id(axis=0), nl.num_programs(axes=0)
        return 0, 1


    def _block_layout(N):
        """This program's rows: [base_row, base_row + 128*T), T slots per partition."""
        prog_id, num_progs = _program_block()
        num_tiles = N // P_TILE
        per_prog = div_ceil(num_tiles, num_progs)
        first_tile = prog_id * per_prog
        # Even split (the N=32768 case): T does not depend on prog_id, so all SBUF shapes are
        # program-invariant. Uneven split falls back to v1's min() (v1 used this on device).
        T = per_prog if num_tiles % num_progs == 0 else min(per_prog, num_tiles - first_tile)
        return first_tile * P_TILE, T, prog_id, num_progs


    def _chunks(T, K):
        """Static chunk plan: (n_full, K, tail) with tail = T % K (may be 0)."""
        Kc = min(K, T)
        return T // Kc, Kc, T % Kc


    def _rows(hbm, base_row, T, slot0, kk, D):
        """HBM view [128, kk*D]: partition p <- rows base_row + p*T + slot0 .. +kk (contiguous)."""
        return hbm.ap(pattern=[[T * D, P_TILE], [1, kk * D]], offset=(base_row + slot0) * D)


    def _col(hbm, base_row, T):
        """HBM [N, 1] view [128, T]: partition p <- rows base_row + p*T .. +T."""
        return hbm.ap(pattern=[[T, P_TILE], [1, T]], offset=base_row)


    def _load(dst, src, which):
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge,
                      engine=_LOAD_ENGINES[which % 2])


    def _store(dst, src):
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=_STORE_ENGINE)


    def _load_scalars(s_hbm):
        """Broadcast fp32 s[0:2] from HBM into a [128, 2] SBUF tile (partition stride 0)."""
        s_sb = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_sb, src=s_hbm.ap(pattern=[[0, P_TILE], [1, 2]], offset=0))
        return s_sb


    def _eps_tile():
        eps_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=RMS_EPS)
        return eps_sb


    def _check_2d(name, t, N, D):
        kernel_assert(len(t.shape) == 2 and t.shape[0] == N and t.shape[1] == D,
                      f"{name} must be [{N}, {D}], got {tuple(t.shape)}")


    def _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb):
        """Per chunk: sumsq per row (ScalarE), rstd (one [128,kk] rsqrt), h = bf16(r*rstd) (VectorE 4x)."""
        for s in range(kk):
            # ScalarE square + row sum; the squared values are junk written into h (overwritten below)
            nisa.activation_reduce(dst=h_sb[0:P_TILE, s * D:(s + 1) * D], op=nl.square,
                                   data=r_sb[0:P_TILE, s * D:(s + 1) * D],
                                   reduce_op=nl.add, reduce_res=sumsq_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        nisa.activation(dst=rstd_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.rsqrt,
                        data=sumsq_all[0:P_TILE, nl.ds(slot0, kk)], scale=1.0 / D, bias=eps_sb)
        for s in range(kk):
            nisa.tensor_scalar(dst=h_sb[0:P_TILE, s * D:(s + 1) * D],
                               data=r_sb[0:P_TILE, s * D:(s + 1) * D],
                               op0=nl.multiply, operand0=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)])


    def _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, g_dtype):
        """g = rstd*dh + (r*coef + dr_in), coef = (sum_d dh*r) * rstd^3 * (-1/D), for one chunk.

        Same fp32 operation order as v1 (tmp = r*coef + dr
        g = dh*rstd + tmp). The only
        numeric difference vs v1 is the engine doing the 1024-term row sum (ScalarE here,
        VectorE in v1), i.e. fp32 summation order.
        VectorE: 1 TT (prod) + 2 small [128,kk] ops (coef) + kk STT + 1 TT.  ScalarE: 2*kk activations.
        Returns (g, scratch): g has g_dtype (fp32 g is written in place over `a`)
        scratch is the
        dead fp32 [128, kk*D] prod/w buffer, reusable by the caller.
        """
        F = kk * D
        prod = nl.ndarray((P_TILE, F), dtype=_PROD_DTYPE, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dh_sb, data2=r_sb, op=nl.multiply)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            # ScalarE: dot_s = sum_d prod  (junk elementwise output written in place)
            nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                   reduce_op=nl.add, reduce_res=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        # VectorE [128, kk]: coef = (dot * rstd^3) * (-1/D)   (in place over dot)
        nisa.tensor_tensor(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data1=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           data2=rstd3_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.multiply)
        nisa.tensor_scalar(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           op0=nl.multiply, operand0=-1.0 / D)
        a = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        w = prod  # prod slot s is dead once its row sum is taken; reuse it for w
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            # ScalarE: a = dh*rstd (fp32)
            nisa.activation(dst=a[0:P_TILE, cs], op=nl.copy, data=dh_sb[0:P_TILE, cs],
                            scale=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)])
            # VectorE: w = r*coef + dr (fp32)
            nisa.scalar_tensor_tensor(dst=w[0:P_TILE, cs], data=r_sb[0:P_TILE, cs], op0=nl.multiply,
                                      operand0=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)],
                                      op1=nl.add, operand1=dr_sb[0:P_TILE, cs])
        # VectorE: g = a + w (single rounding to g dtype)
        if g_dtype == nl.float32:
            g_sb = a
        else:
            g_sb = nl.ndarray((P_TILE, F), dtype=g_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g_sb, data1=a, data2=w, op=nl.add)
        return g_sb, w


    def _rstd_bwd_setup(rstd, base_row, T, D):
        """Load this program's rstd as [128, T] (one DMA) and precompute rstd^3 = (rstd*rstd)*rstd (v1 order)."""
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        _load(rstd_all, _col(rstd, base_row, T), 0)
        rstd3_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=rstd3_all, data1=rstd_all, data2=rstd_all, op=nl.multiply)
        nisa.tensor_tensor(dst=rstd3_all, data1=rstd3_all, data2=rstd_all, op=nl.multiply)
        dot_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        return rstd_all, rstd3_all, dot_all


    # ----------------------------------------------------------------------------
    # 1. mix_norm_fwd
    # ----------------------------------------------------------------------------
    def _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                       base_row, T, slot0, kk, D, sumsq_all, rstd_all):
        F = kk * D
        x_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(x_sb, _rows(x, base_row, T, slot0, kk, D), 0)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        if has_skip:
            skip_sb = nl.ndarray((P_TILE, F), dtype=skip.dtype, buffer=nl.sbuf)
            _load(skip_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            t_sb = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t_sb, data1=x_sb, data2=skip_sb, op=nl.add)
        else:
            t_sb = x_sb

        # ScalarE: x0s = s1 * x0 (fp32);  VectorE: r = bf16(t*s0 + x0s)   [identical to v1]
        x0s = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=x0s, op=nl.copy, data=x0_sb, scale=s_sb[0:P_TILE, 1:2])
        r_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r_sb, data=t_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1],
                                  op1=nl.add, operand1=x0s)
        _store(_rows(r_out, base_row, T, slot0, kk, D), r_sb)

        h_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h_out, base_row, T, slot0, kk, D), h_sb)


    @nki.jit
    def mix_norm_fwd(x, x0, skip, s):
        """r = bf16(s0*(x [+ skip]) + s1*x0); h = bf16(r*rstd); rstd from rounded r.

        Args:
            x: bf16 [N, D]. x0: bf16 [N, D]. skip: bf16 [N, D] or None. s: fp32 [2] (s0, s1).

        Returns:
            r: bf16 [N, D]; h: bf16 [N, D]; rstd: fp32 [N, 1].
        """
        N, D = x.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("x0", x0, N, D)
        has_skip = skip != None  # noqa: E711  (NKI requires ==/!= for None checks)
        if has_skip:
            _check_2d("skip", skip, N, D)

        r_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        h_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        s_sb = _load_scalars(s)
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)

        n_full, K, tail = _chunks(T, K_MIX_FWD_SKIP if has_skip else K_MIX_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                           base_row, T, chunk_idx * K, K, D, sumsq_all, rstd_all)
        if tail > 0:
            _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                           base_row, T, n_full * K, tail, D, sumsq_all, rstd_all)

        _store(_col(rstd_out, base_row, T), rstd_all)
        return r_out, h_out, rstd_out


    # ----------------------------------------------------------------------------
    # (92) Engram gate: context-gated memory, forward and backward (one 128-row slot per partition per iteration)
    # ----------------------------------------------------------------------------
    MG_EPS = 1e-6   # = MEM_NORM_EPS

    def _mg_stats(xs, ms, K, Dh, eps_t, cdb):
        """Per row and memory head k: score_k = <rms(x_k), rms(m_k)> / Dh (the cosine) and sig_k = sigmoid(c_k score_k + d_k);
        also returns rstd of x_k and m_k. All [128, K] fp32."""
        KD = K * Dh
        junk = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=xs, data2=ms, op=nl.multiply)
        ssx = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        ssm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        dot = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(K):
            cs = slice(h * Dh, (h + 1) * Dh)
            nisa.activation_reduce(dst=junk[0:P_TILE, cs], op=nl.square, data=xs[0:P_TILE, cs],
                                   reduce_op=nl.add, reduce_res=ssx[0:P_TILE, h:h + 1])
            nisa.activation_reduce(dst=junk[0:P_TILE, cs], op=nl.square, data=ms[0:P_TILE, cs],
                                   reduce_op=nl.add, reduce_res=ssm[0:P_TILE, h:h + 1])
            nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                   reduce_op=nl.add, reduce_res=dot[0:P_TILE, h:h + 1])
        xr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        mr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xr, op=nl.rsqrt, data=ssx, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mr, op=nl.rsqrt, data=ssm, scale=1.0 / Dh, bias=eps_t)
        sc = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sc, data1=dot, data2=xr, op=nl.multiply)
        nisa.tensor_tensor(dst=sc, data1=sc, data2=mr, op=nl.multiply)
        nisa.tensor_scalar(dst=sc, data=sc, op0=nl.multiply, operand0=1.0 / Dh)   # (92) cosine in [-1, 1]
        z = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z, data1=sc, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
        nisa.tensor_tensor(dst=z, data1=z, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
        sig = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sig, op=nl.sigmoid, data=z)
        return xr, mr, sc, sig

    def _mg_setup(g, cd, K):
        gb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gb, src=g.ap(pattern=[[0, P_TILE], [1, K]], offset=0))
        cdb = nl.ndarray((P_TILE, 2 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cdb, src=cd.ap(pattern=[[0, P_TILE], [1, 2 * K]], offset=0))
        eps_t = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_t, value=MG_EPS)
        return gb, cdb, eps_t

    @nki.jit
    def memgate_fwd(x, mem, ve, g, cd):
        """out = [ve +] pad(concat_k g_k * 2 sigmoid(c_k s_k + d_k) * m_k) with s_k = <rms(x_k), rms(m_k)> / Dh (cosine),
        x_k the k-th 64-column group of x's first K*Dh columns. x, ve: bf16 [N, C]; mem: bf16 [N, K*Dh];
        g: fp32 [K]; cd: fp32 [2, K] (c then d). Returns bf16 [N, C]."""
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        has_ve = ve != None  # noqa: E711
        out = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        for j in nl.affine_range(T):
            xs = nl.ndarray((P_TILE, KD), dtype=x.dtype, buffer=nl.sbuf)
            _load(xs, x.ap(pattern=[[T * C, P_TILE], [1, KD]], offset=(base_row + j) * C), 0)
            ms = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            _load(ms, mem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), 1)
            xr, mr, sc, sig = _mg_stats(xs, ms, K, Dh, eps_t, cdb)
            coef = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=coef, data1=sig, data2=gb, op=nl.multiply)
            nisa.tensor_scalar(dst=coef, data=coef, op0=nl.multiply, operand0=2.0)
            o = nl.ndarray((P_TILE, C), dtype=x.dtype, buffer=nl.sbuf)
            if has_ve:
                _load(o, ve.ap(pattern=[[T * C, P_TILE], [1, C]], offset=(base_row + j) * C), 0)
            else:
                nisa.memset(dst=o[0:P_TILE, KD:C], value=0.0)
            for h in range(K):
                cs = slice(h * Dh, (h + 1) * Dh)
                if has_ve:
                    nisa.scalar_tensor_tensor(dst=o[0:P_TILE, cs], data=ms[0:P_TILE, cs], op0=nl.multiply,
                                              operand0=coef[0:P_TILE, h:h + 1], op1=nl.add, operand1=o[0:P_TILE, cs])
                else:
                    nisa.tensor_scalar(dst=o[0:P_TILE, cs], data=ms[0:P_TILE, cs], op0=nl.multiply,
                                       operand0=coef[0:P_TILE, h:h + 1])
            _store(out.ap(pattern=[[T * C, P_TILE], [1, C]], offset=(base_row + j) * C), o)
        return out

    @nki.jit
    def memgate_bwd(x, mem, dout, g, cd):
        """Backward of memgate_fwd with x as a constant (the gate reads the block input without a gradient into it):
        dmem bf16 [N, K*Dh] and per-partition partial sums [programs*128, 3K] fp32 of (dg, dc, dd)."""
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        base_row, T, prog_id, num_progs = _block_layout(N)
        dmem = nl.ndarray((N, KD), dtype=mem.dtype, buffer=nl.shared_hbm)
        part = nl.ndarray((num_progs * P_TILE, 3 * K), dtype=nl.float32, buffer=nl.shared_hbm)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        acc = nl.ndarray((P_TILE, 3 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        for j in nl.sequential_range(T):
            xs = nl.ndarray((P_TILE, KD), dtype=x.dtype, buffer=nl.sbuf)
            _load(xs, x.ap(pattern=[[T * C, P_TILE], [1, KD]], offset=(base_row + j) * C), 0)
            ms = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            _load(ms, mem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), 1)
            dk = nl.ndarray((P_TILE, KD), dtype=dout.dtype, buffer=nl.sbuf)
            _load(dk, dout.ap(pattern=[[T * C, P_TILE], [1, KD]], offset=(base_row + j) * C), 0)
            xr, mr, sc, sig = _mg_stats(xs, ms, K, Dh, eps_t, cdb)
            # pm_k = <dout_k, m_k>
            prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dk, data2=ms, op=nl.multiply)
            pm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            for h in range(K):
                cs = slice(h * Dh, (h + 1) * Dh)
                nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                       reduce_op=nl.add, reduce_res=pm[0:P_TILE, h:h + 1])
            gate = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=gate, data=sig, op0=nl.multiply, operand0=2.0)
            coef = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=coef, data1=gate, data2=gb, op=nl.multiply)
            tmp = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            # dg += gate * pm
            nisa.tensor_tensor(dst=tmp, data1=gate, data2=pm, op=nl.multiply)
            nisa.tensor_tensor(dst=acc[0:P_TILE, 0:K], data1=acc[0:P_TILE, 0:K], data2=tmp, op=nl.add)
            # dz = g * pm * 2 sig (1 - sig)
            om = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=om, data=sig, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            dz = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dz, data1=pm, data2=gb, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=gate, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=om, op=nl.multiply)
            # dc += dz * score, dd += dz
            nisa.tensor_tensor(dst=tmp, data1=dz, data2=sc, op=nl.multiply)
            nisa.tensor_tensor(dst=acc[0:P_TILE, K:2 * K], data1=acc[0:P_TILE, K:2 * K], data2=tmp, op=nl.add)
            nisa.tensor_tensor(dst=acc[0:P_TILE, 2 * K:3 * K], data1=acc[0:P_TILE, 2 * K:3 * K], data2=dz, op=nl.add)
            # ds = dz c / Dh; dm = (ds mr xr) x - (ds mr^2 s) m + coef dout
            ds = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ds, data1=dz, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
            nisa.tensor_scalar(dst=ds, data=ds, op0=nl.multiply, operand0=1.0 / Dh)
            a = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=ds, data2=mr, op=nl.multiply)
            bm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bm, data1=a, data2=mr, op=nl.multiply)
            nisa.tensor_tensor(dst=bm, data1=bm, data2=sc, op=nl.multiply)
            nisa.tensor_scalar(dst=bm, data=bm, op0=nl.multiply, operand0=-1.0)   # -1 / (scale * Dh)
            nisa.tensor_tensor(dst=a, data1=a, data2=xr, op=nl.multiply)
            dmt = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
            dmo = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            for h in range(K):
                cs = slice(h * Dh, (h + 1) * Dh)
                nisa.tensor_scalar(dst=dmt[0:P_TILE, cs], data=xs[0:P_TILE, cs], op0=nl.multiply,
                                   operand0=a[0:P_TILE, h:h + 1])
                nisa.scalar_tensor_tensor(dst=dmt[0:P_TILE, cs], data=ms[0:P_TILE, cs], op0=nl.multiply,
                                          operand0=bm[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, cs])
                nisa.scalar_tensor_tensor(dst=dmo[0:P_TILE, cs], data=dk[0:P_TILE, cs], op0=nl.multiply,
                                          operand0=coef[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, cs])
            _store(dmem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), dmo)
        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), acc)
        return dmem, part


    @nki.jit
    def memgate_bwd_g3(x, mem, dout, g, cd):
        """(93) memgate_bwd reading the V-row gradient straight from the QKV gradient dout [N, 3C] (columns
        [2C, 2C + K*Dh)), without a contiguous copy; x is the QKV kernel's (normed) input [N, C]."""
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        base_row, T, prog_id, num_progs = _block_layout(N)
        C3 = dout.shape[1]
        V0 = 2 * C
        dmem = nl.ndarray((N, KD), dtype=mem.dtype, buffer=nl.shared_hbm)
        part = nl.ndarray((num_progs * P_TILE, 3 * K), dtype=nl.float32, buffer=nl.shared_hbm)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        acc = nl.ndarray((P_TILE, 3 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        for j in nl.sequential_range(T):
            xs = nl.ndarray((P_TILE, KD), dtype=x.dtype, buffer=nl.sbuf)
            _load(xs, x.ap(pattern=[[T * C, P_TILE], [1, KD]], offset=(base_row + j) * C), 0)
            ms = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            _load(ms, mem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), 1)
            dk = nl.ndarray((P_TILE, KD), dtype=dout.dtype, buffer=nl.sbuf)
            _load(dk, dout.ap(pattern=[[T * C3, P_TILE], [1, KD]], offset=(base_row + j) * C3 + V0), 0)
            xr, mr, sc, sig = _mg_stats(xs, ms, K, Dh, eps_t, cdb)
            # pm_k = <dout_k, m_k>
            prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dk, data2=ms, op=nl.multiply)
            pm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            for h in range(K):
                cs = slice(h * Dh, (h + 1) * Dh)
                nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                       reduce_op=nl.add, reduce_res=pm[0:P_TILE, h:h + 1])
            gate = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=gate, data=sig, op0=nl.multiply, operand0=2.0)
            coef = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=coef, data1=gate, data2=gb, op=nl.multiply)
            tmp = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            # dg += gate * pm
            nisa.tensor_tensor(dst=tmp, data1=gate, data2=pm, op=nl.multiply)
            nisa.tensor_tensor(dst=acc[0:P_TILE, 0:K], data1=acc[0:P_TILE, 0:K], data2=tmp, op=nl.add)
            # dz = g * pm * 2 sig (1 - sig)
            om = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=om, data=sig, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            dz = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dz, data1=pm, data2=gb, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=gate, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=om, op=nl.multiply)
            # dc += dz * score, dd += dz
            nisa.tensor_tensor(dst=tmp, data1=dz, data2=sc, op=nl.multiply)
            nisa.tensor_tensor(dst=acc[0:P_TILE, K:2 * K], data1=acc[0:P_TILE, K:2 * K], data2=tmp, op=nl.add)
            nisa.tensor_tensor(dst=acc[0:P_TILE, 2 * K:3 * K], data1=acc[0:P_TILE, 2 * K:3 * K], data2=dz, op=nl.add)
            # ds = dz c / Dh; dm = (ds mr xr) x - (ds mr^2 s) m + coef dout
            ds = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ds, data1=dz, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
            nisa.tensor_scalar(dst=ds, data=ds, op0=nl.multiply, operand0=1.0 / Dh)
            a = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=ds, data2=mr, op=nl.multiply)
            bm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bm, data1=a, data2=mr, op=nl.multiply)
            nisa.tensor_tensor(dst=bm, data1=bm, data2=sc, op=nl.multiply)
            nisa.tensor_scalar(dst=bm, data=bm, op0=nl.multiply, operand0=-1.0)   # -1 / (scale * Dh)
            nisa.tensor_tensor(dst=a, data1=a, data2=xr, op=nl.multiply)
            dmt = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
            dmo = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            for h in range(K):
                cs = slice(h * Dh, (h + 1) * Dh)
                nisa.tensor_scalar(dst=dmt[0:P_TILE, cs], data=xs[0:P_TILE, cs], op0=nl.multiply,
                                   operand0=a[0:P_TILE, h:h + 1])
                nisa.scalar_tensor_tensor(dst=dmt[0:P_TILE, cs], data=ms[0:P_TILE, cs], op0=nl.multiply,
                                          operand0=bm[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, cs])
                nisa.scalar_tensor_tensor(dst=dmo[0:P_TILE, cs], data=dk[0:P_TILE, cs], op0=nl.multiply,
                                          operand0=coef[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, cs])
            _store(dmem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), dmo)
        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), acc)
        return dmem, part


    # ----------------------------------------------------------------------------
    # 2. mix_norm_bwd
    # ----------------------------------------------------------------------------
    def _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D,
                       rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr_in, base_row, T, slot0, kk, D), 0)
        t_sb = nl.ndarray((P_TILE, F), dtype=t.dtype, buffer=nl.sbuf)
        _load(t_sb, _rows(t, base_row, T, slot0, kk, D), 1)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 0)

        g_sb, scratch = _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all,
                                        nl.float32)

        # ScalarE: dt = bf16(s0*g), dx0 = bf16(s1*g)   (chunk-wide, one instruction each)
        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 1:2])
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)

        # ds partials: VectorE fp32 products, ScalarE per-partition sums over the whole chunk
        gt = scratch  # fp32 [128, F], dead after g
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add,
                               reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])


    @nki.jit
    def mix_norm_bwd(dh, dr_in, r, rstd, t, x0, s):
        """Backward of mix_norm_fwd.

        g = rstd*(dh - rhat*mean(dh*rhat)) + dr_in  (fp32, never rounded)
        dt = bf16(s0*g); dx0 = bf16(s1*g); ds = [sum(g*t), sum(g*x0)] over all N, D.

        Args:
            dh, dr_in, r, t, x0: bf16 [N, D]. t = x (+ skip) as used in forward.
            rstd: fp32 [N, 1] from forward. s: fp32 [2].

        Returns:
            dt: bf16 [N, D]; dx0: bf16 [N, D]; ds: fp32 [2] (full reduction; with
            kernel[2] the programs exchange partials via sendrecv and both write the total).
        """
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("dr_in", dr_in, N, D)
        _check_2d("r", r, N, D)
        _check_2d("t", t, N, D)
        _check_2d("x0", x0, N, D)
        kernel_assert(tuple(rstd.shape) == (N, 1), f"rstd must be [{N}, 1]")

        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((2,), dtype=nl.float32, buffer=nl.shared_hbm)

        base_row, T, prog_id, num_progs = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        s_sb = _load_scalars(s)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)

        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)

        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D,
                           rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx)
        if tail > 0:
            _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D,
                           rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full)

        # per-partition totals -> [128, 2] -> cross-partition [1, 2]
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            # LNC=2: exchange the per-core totals (same pattern as nkilib foreach_norm; device-verified in v1)
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)

        return dt_out, dx0_out, ds_out


    # ----------------------------------------------------------------------------
    # 3. add_norm_fwd
    # ----------------------------------------------------------------------------
    def _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, slot0, kk, D, sumsq_all, rstd_all):
        F = kk * D
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 0)
        a_sb = nl.ndarray((P_TILE, F), dtype=a.dtype, buffer=nl.sbuf)
        _load(a_sb, _rows(a, base_row, T, slot0, kk, D), 1)
        # VectorE: r2 = bf16(r + a); all-bf16 tensor_tensor -> 2x perf mode, identical rounding to v1
        r2_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=r2_sb, data1=r_sb, data2=a_sb, op=nl.add)
        _store(_rows(r2_out, base_row, T, slot0, kk, D), r2_sb)
        h2_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _norm_chunk(r2_sb, h2_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h2_out, base_row, T, slot0, kk, D), h2_sb)


    @nki.jit
    def add_norm_fwd(r, a):
        """r2 = bf16(r + a); h2 = bf16(r2*rstd); rstd from rounded r2.

        Args:
            r, a: bf16 [N, D].

        Returns:
            r2: bf16 [N, D]; h2: bf16 [N, D]; rstd: fp32 [N, 1].
        """
        N, D = r.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("a", a, N, D)

        r2_out = nl.ndarray((N, D), dtype=r.dtype, buffer=nl.shared_hbm)
        h2_out = nl.ndarray((N, D), dtype=r.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)

        n_full, K, tail = _chunks(T, K_ADD_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, chunk_idx * K, K, D,
                           sumsq_all, rstd_all)
        if tail > 0:
            _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, n_full * K, tail, D,
                           sumsq_all, rstd_all)

        _store(_col(rstd_out, base_row, T), rstd_all)
        return r2_out, h2_out, rstd_out


    # ----------------------------------------------------------------------------
    # 4. add_norm_bwd
    # ----------------------------------------------------------------------------
    def _add_bwd_chunk(dh2, dr2_in, r2, g_out, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh2.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh2, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r2.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r2, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr2_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr2_in, base_row, T, slot0, kk, D), 0)
        g_sb, _ = _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, dh2.dtype)
        _store(_rows(g_out, base_row, T, slot0, kk, D), g_sb)


    @nki.jit
    def add_norm_bwd(dh2, dr2_in, r2, rstd):
        """g = bf16(rstd*(dh2 - rhat*mean(dh2*rhat)) + dr2_in), rhat = r2*rstd.

        Args:
            dh2, dr2_in, r2: bf16 [N, D]
            rstd: fp32 [N, 1].

        Returns:
            g: bf16 [N, D] (gradient for both r and a).
        """
        N, D = dh2.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("dr2_in", dr2_in, N, D)
        _check_2d("r2", r2, N, D)
        kernel_assert(tuple(rstd.shape) == (N, 1), f"rstd must be [{N}, 1]")

        g_out = nl.ndarray((N, D), dtype=dh2.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)

        n_full, K, tail = _chunks(T, K_ADD_BWD)
        for chunk_idx in nl.affine_range(n_full):
            _add_bwd_chunk(dh2, dr2_in, r2, g_out, base_row, T, chunk_idx * K, K, D,
                           rstd_all, rstd3_all, dot_all)
        if tail > 0:
            _add_bwd_chunk(dh2, dr2_in, r2, g_out, base_row, T, n_full * K, tail, D,
                           rstd_all, rstd3_all, dot_all)
        return g_out


# RMSNorm backward v3 for the residual glue (training only). See NORM_BWD_V3.
if _NKI_AVAILABLE:

    def _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, g_dtype):
        """g = dh*rstd + (r*coef + dr), coef = (sum_d dh*r) * rstd^3 * (-1/D): the v2 math, with the final
        scale-and-add as one VectorE scalar_tensor_tensor per slot (ScalarE does only the row sums)."""
        F = kk * D
        prod = nl.ndarray((P_TILE, F), dtype=_PROD_DTYPE, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dh_sb, data2=r_sb, op=nl.multiply)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                   reduce_op=nl.add, reduce_res=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        nisa.tensor_tensor(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data1=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           data2=rstd3_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.multiply)
        nisa.tensor_scalar(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data=dot_all[0:P_TILE, nl.ds(slot0, kk)],
                           op0=nl.multiply, operand0=-1.0 / D)
        w = prod
        g_sb = nl.ndarray((P_TILE, F), dtype=g_dtype, buffer=nl.sbuf)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.scalar_tensor_tensor(dst=w[0:P_TILE, cs], data=r_sb[0:P_TILE, cs], op0=nl.multiply,
                                      operand0=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)],
                                      op1=nl.add, operand1=dr_sb[0:P_TILE, cs])
            nisa.scalar_tensor_tensor(dst=g_sb[0:P_TILE, cs], data=dh_sb[0:P_TILE, cs], op0=nl.multiply,
                                      operand0=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)],
                                      op1=nl.add, operand1=w[0:P_TILE, cs])
        return g_sb, w


    def _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D,
                        rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr_in, base_row, T, slot0, kk, D), 0)
        t_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(t_sb, _rows(x, base_row, T, slot0, kk, D), 1)
        if has_skip:
            sk_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
            _load(sk_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            # t = bf16(x + skip): the eager backward's rounding, now on chip (GpSimd is otherwise idle)
            nisa.tensor_tensor(dst=t_sb, data1=t_sb, data2=sk_sb, op=nl.add)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)

        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)

        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 1:2])
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)

        # ds partials in fp32 from the unrounded g, exactly as mix_norm_bwd (a bf16 shortcut here flips the
        # sign of cancelling block-scale gradients, which Adam then follows)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add,
                               reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])


    @nki.jit
    def mix_norm_bwd3(dh, dr_in, r, rstd, x, skip, x0, s):
        """mix_norm_bwd with t = x (+ skip) formed on chip; ds partials from dt (then divided by s0)."""
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        has_skip = skip != None  # noqa: E711
        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((2,), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, prog_id, num_progs = _block_layout(N)
        s_sb = _load_scalars(s)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx)
        if tail > 0:
            _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full)
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)
        return dt_out, dx0_out, ds_out


    def _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D,
                        rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col, acc_dt, acc_x0, combine, s01):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr_in, base_row, T, slot0, kk, D), 0)
        t_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(t_sb, _rows(x, base_row, T, slot0, kk, D), 1)
        if has_skip:
            sk_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
            _load(sk_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            # t = bf16(x + skip): the eager backward's rounding, now on chip (GpSimd is otherwise idle)
            nisa.tensor_tensor(dst=t_sb, data1=t_sb, data2=sk_sb, op=nl.add)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)

        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)

        # #8: pending gradients of the same tensors from later layers are added here in fp32,
        # before the single bf16 rounding, instead of by separate autograd adds.
        if not combine:
            dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            if acc_dt is not None:
                adt = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
                _load(adt, _rows(acc_dt, base_row, T, slot0, kk, D), 0)
                nisa.scalar_tensor_tensor(dst=dt_sb, data=g_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1],
                                          op1=nl.add, operand1=adt)
            else:
                nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
            _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        # combine (x is x0, the first block): d(x0) = (s0 + s1) g + pending
        sc_x0 = s01[0:P_TILE, 0:1] if combine else s_sb[0:P_TILE, 1:2]
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        if acc_x0 is not None:
            ax0 = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            _load(ax0, _rows(acc_x0, base_row, T, slot0, kk, D), 1)
            nisa.scalar_tensor_tensor(dst=dx0_sb, data=g_sb, op0=nl.multiply, operand0=sc_x0,
                                      op1=nl.add, operand1=ax0)
        else:
            nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=sc_x0)
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)

        # ds partials in fp32 from the unrounded g, exactly as mix_norm_bwd (a bf16 shortcut here flips the
        # sign of cancelling block-scale gradients, which Adam then follows)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add,
                               reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])



    @nki.jit
    @nki.jit
    def mix_norm_bwd4(dh, dr_in, r, rstd, x, skip, x0, s, acc_dt, acc_x0, combine=False):
        """mix_norm_bwd3 plus pending-gradient accumulators (#8); `combine` for the block whose x is x0."""
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        has_skip = skip != None  # noqa: E711
        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((2,), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, prog_id, num_progs = _block_layout(N)
        s_sb = _load_scalars(s)
        s01 = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=s01, data1=s_sb[0:P_TILE, 0:1], data2=s_sb[0:P_TILE, 1:2], op=nl.add)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx, acc_dt, acc_x0, combine, s01)
        if tail > 0:
            _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D,
                            rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full, acc_dt, acc_x0, combine, s01)
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)
        return dt_out, dx0_out, ds_out


    def _load_scalars3(s_hbm):
        """(92) Broadcast fp32 s[0:3] (s0, s1, w) into a [128, 3] SBUF tile."""
        s_sb = nl.ndarray((P_TILE, 3), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_sb, src=s_hbm.ap(pattern=[[0, P_TILE], [1, 3]], offset=0))
        return s_sb


    def _mix_fwd_chunk_w(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                       base_row, T, slot0, kk, D, sumsq_all, rstd_all):
        F = kk * D
        x_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(x_sb, _rows(x, base_row, T, slot0, kk, D), 0)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        if has_skip:
            skip_sb = nl.ndarray((P_TILE, F), dtype=skip.dtype, buffer=nl.sbuf)
            _load(skip_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            t_sb = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=t_sb, data=skip_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 2:3],
                                      op1=nl.add, operand1=x_sb)   # (92) x + w*skip
        else:
            t_sb = x_sb

        # ScalarE: x0s = s1 * x0 (fp32);  VectorE: r = bf16(t*s0 + x0s)   [identical to v1]
        x0s = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=x0s, op=nl.copy, data=x0_sb, scale=s_sb[0:P_TILE, 1:2])
        r_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r_sb, data=t_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1],
                                  op1=nl.add, operand1=x0s)
        _store(_rows(r_out, base_row, T, slot0, kk, D), r_sb)

        h_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h_out, base_row, T, slot0, kk, D), h_sb)


    @nki.jit
    def mix_norm_fwd_w(x, x0, skip, s):
        """(92) idea B: mix_norm_fwd with a skip weight, r = bf16(s0*(x + w*skip) + s1*x0); s: fp32 [3] (s0, s1, w).

        Args:
            x: bf16 [N, D]. x0: bf16 [N, D]. skip: bf16 [N, D] or None. s: fp32 [2] (s0, s1).

        Returns:
            r: bf16 [N, D]; h: bf16 [N, D]; rstd: fp32 [N, 1].
        """
        N, D = x.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("x0", x0, N, D)
        has_skip = skip != None  # noqa: E711  (NKI requires ==/!= for None checks)
        if has_skip:
            _check_2d("skip", skip, N, D)

        r_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        h_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        s_sb = _load_scalars3(s)
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)

        n_full, K, tail = _chunks(T, K_MIX_FWD_SKIP if has_skip else K_MIX_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _mix_fwd_chunk_w(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                           base_row, T, chunk_idx * K, K, D, sumsq_all, rstd_all)
        if tail > 0:
            _mix_fwd_chunk_w(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb,
                           base_row, T, n_full * K, tail, D, sumsq_all, rstd_all)

        _store(_col(rstd_out, base_row, T), rstd_all)
        return r_out, h_out, rstd_out


    def _mix_bwd_chunk4w(dh, dr_in, r, x, skip, x0, dt_out, dsk_out, dx0_out, s_sb, base_row, T, slot0, kk, D,
                         rstd_all, rstd3_all, dot_all, part_t, part_x0, part_sk, part_col, acc_x0):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr_in, base_row, T, slot0, kk, D), 0)
        t_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(t_sb, _rows(x, base_row, T, slot0, kk, D), 1)
        sk_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(sk_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
        # (92) t = bf16(x + w*skip), as the forward
        nisa.scalar_tensor_tensor(dst=t_sb, data=sk_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 2:3],
                                  op1=nl.add, operand1=t_sb)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)

        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)

        # #8: pending gradients of the same tensors from later layers are added here in fp32,
        # before the single bf16 rounding, instead of by separate autograd adds.
        # (92) decoder blocks: no pending gradient for x (only encoder outputs are skip sources)
        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        # (92) dskip = bf16(s0 w g)
        dsk_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dsk_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 3:4])
        _store(_rows(dsk_out, base_row, T, slot0, kk, D), dsk_sb)
        sc_x0 = s_sb[0:P_TILE, 1:2]
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        if acc_x0 is not None:
            ax0 = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            _load(ax0, _rows(acc_x0, base_row, T, slot0, kk, D), 1)
            nisa.scalar_tensor_tensor(dst=dx0_sb, data=g_sb, op0=nl.multiply, operand0=sc_x0,
                                      op1=nl.add, operand1=ax0)
        else:
            nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=sc_x0)
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)

        # ds partials in fp32 from the unrounded g, exactly as mix_norm_bwd (a bf16 shortcut here flips the
        # sign of cancelling block-scale gradients, which Adam then follows)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add,
                               reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])
        # (92) dw partials: sum g * skip (dw = s0 * total)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=sk_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_sk[0:P_TILE, nl.ds(part_col, 1)])



    @nki.jit
    def mix_norm_bwd4w(dh, dr_in, r, rstd, x, skip, x0, s, acc_x0):
        """(92) idea B: backward of mix_norm_fwd_w for a decoder block (skip present, no pending gradient for x, x is
        not x0). s: fp32 [3] (s0, s1, w). Returns dt (grad of x), dskip = w dt, dx0 (+ pending), ds [3] (ds0, ds1, dw)."""
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dsk_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((3,), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, prog_id, num_progs = _block_layout(N)
        s3 = _load_scalars3(s)
        s_sb = nl.ndarray((P_TILE, 4), dtype=nl.float32, buffer=nl.sbuf)   # s0, s1, w, s0*w
        nisa.tensor_copy(dst=s_sb[0:P_TILE, 0:3], src=s3)
        nisa.tensor_tensor(dst=s_sb[0:P_TILE, 3:4], data1=s3[0:P_TILE, 0:1], data2=s3[0:P_TILE, 2:3], op=nl.multiply)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_sk = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk4w(dh, dr_in, r, x, skip, x0, dt_out, dsk_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K,
                             D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_sk, chunk_idx, acc_x0)
        if tail > 0:
            _mix_bwd_chunk4w(dh, dr_in, r, x, skip, x0, dt_out, dsk_out, dx0_out, s_sb, base_row, T, n_full * K, tail,
                             D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_sk, n_full, acc_x0)
        acc = nl.ndarray((P_TILE, 3), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 2:3], op=nl.add, data=part_sk, axis=1, keepdims=True)
        nisa.tensor_tensor(dst=acc[0:P_TILE, 2:3], data1=acc[0:P_TILE, 2:3], data2=s_sb[0:P_TILE, 0:1], op=nl.multiply)
        total = nl.ndarray((1, 3), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 3), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[3, 1], [1, 3]], offset=0), src=total)
        return dt_out, dsk_out, dx0_out, ds_out


    def _add_bwd_chunk3(dh2, dr2_in, r2, g_out, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all):
        F = kk * D
        dh_sb = nl.ndarray((P_TILE, F), dtype=dh2.dtype, buffer=nl.sbuf)
        _load(dh_sb, _rows(dh2, base_row, T, slot0, kk, D), 0)
        r_sb = nl.ndarray((P_TILE, F), dtype=r2.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r2, base_row, T, slot0, kk, D), 1)
        dr_sb = nl.ndarray((P_TILE, F), dtype=dr2_in.dtype, buffer=nl.sbuf)
        _load(dr_sb, _rows(dr2_in, base_row, T, slot0, kk, D), 0)
        g_sb, _ = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, dh2.dtype)
        _store(_rows(g_out, base_row, T, slot0, kk, D), g_sb)


    @nki.jit
    def add_norm_bwd3(dh2, dr2_in, r2, rstd):
        N, D = dh2.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        g_out = nl.ndarray((N, D), dtype=dh2.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_ADD_BWD)
        for chunk_idx in nl.affine_range(n_full):
            _add_bwd_chunk3(dh2, dr2_in, r2, g_out, base_row, T, chunk_idx * K, K, D, rstd_all, rstd3_all, dot_all)
        if tail > 0:
            _add_bwd_chunk3(dh2, dr2_in, r2, g_out, base_row, T, n_full * K, tail, D, rstd_all, rstd3_all, dot_all)
        return g_out


_GRAD_PENDING: dict = {}

# 82: Muon weight gradients written straight into their packed reduce-scatter views by the backward that
# produces them (one copy), instead of zeroing the 2.15 GB buffer and letting AccumulateGrad add into it
# (zero + add: 13.8 ms per update in base-profile-01). id(param) -> view, installed by zero_grad.
DIRECT_WGRAD = True
_DIRECT_GRAD: dict = {}
_DIRECT_WRITTEN: set = set()


def _wgrad_out(param, dw):
    """Gradient to return for `param`: copied into its packed view (returns None) when DIRECT_WGRAD owns it."""
    view = _DIRECT_GRAD.get(id(param))
    if view is None:
        return dw
    view.copy_(dw)
    _DIRECT_WRITTEN.add(id(param))
    return None


def _mix_norm_backward(keys, has_skip, x, x0, skip, s, r, rstd, dr, dh):
    """_MixNorm's backward (shared with 82's _MixQkvPM): returns (dx, dx0, dskip, ds) for (x, x0, skip, s)."""
    if GRAD_ACC_FUSED:
        # #8: x0 feeds every block and each U-skip source also feeds the next block, so
        # autograd would sum their bf16 gradients with separate adds. Pending sums travel
        # through _GRAD_PENDING (keyed by storage) and are folded into this kernel's fp32
        # output; the backward runs block by block in reverse, so each sum is complete
        # before the block that owns the tensor consumes it.
        kx, kx0, ksk = keys
        acc_x0 = _GRAD_PENDING.pop(("x0", kx0), None)
        acc_dt = _GRAD_PENDING.pop(("x", kx), None)
        combine = kx == kx0
        dt, dx0, ds = mix_norm_bwd4[2](dh.contiguous(), dr.contiguous(), r, rstd, x,
                                       skip if has_skip else None, x0, s, acc_dt, acc_x0, combine)
        if combine:
            return None, dx0, None, ds
        _GRAD_PENDING[("x0", kx0)] = dx0
        if has_skip:
            _GRAD_PENDING[("x", ksk)] = dt
        return dt, None, None, ds
    if NORM_BWD_V3:
        dt, dx0, ds = mix_norm_bwd3[2](dh.contiguous(), dr.contiguous(), r, rstd, x,
                                       skip if has_skip else None, x0, s)
        return dt, dx0, (dt if has_skip else None), ds
    t = x + skip if has_skip else x
    dt, dx0, ds = mix_norm_bwd[2](dh.contiguous(), dr.contiguous(), r, rstd, t, x0, s)
    return dt, dx0, (dt if has_skip else None), ds


# (spdD) R119_SPDD_MIX_KEEP: c_fc weight ids of the blocks whose mix-norm keeps r although R119_HBM_MIX_RECOMPUTE is on
# (filled by install_compiled_islands), and whether the mix-norm being applied belongs to one (set by forward_glue).
_SPDD_MIX_KEEP_IDS: set = set()
_SPDD_MIX_KEEP_NOW = False


def spdd_mix_keep_ids(blocks) -> set:
    """(spdD) c_fc weight ids of the first R119_SPDD_MIX_KEEP blocks ("all": every block; "0"/unset: none)."""
    n = len(blocks) if SPDD_MIX_KEEP == "all" else int(SPDD_MIX_KEEP or "0")
    if n < 0:
        raise ValueError(f"(spdD) R119_SPDD_MIX_KEEP={SPDD_MIX_KEEP}")
    return {id(b.mlp.c_fc.weight) for b in list(blocks)[:n]}


class _MixNorm(torch.autograd.Function):
    """r = s0*(x + skip) + s1*x0 and h = rms_norm(r), as one fused NKI kernel pair."""

    @staticmethod
    def forward(ctx, x, x0, skip, s):
        s = s.contiguous()
        r, h, rstd = mix_norm_fwd[2](x, x0, skip, s)
        ctx.has_skip = skip is not None
        ctx.keys = (x.data_ptr(), x0.data_ptr(), None if skip is None else skip.data_ptr())
        ctx.recompute = HBM_MIX_RECOMPUTE and not _SPDD_MIX_KEEP_NOW   # (spdD) R119_SPDD_MIX_KEEP
        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, *(() if ctx.recompute else (r,)), rstd)
        return r, h

    @staticmethod
    def backward(ctx, dr, dh):
        if ctx.recompute:   # (hbm1) r from the same kernel on the same inputs (bitwise)
            x, x0, skip, s, rstd = ctx.saved_tensors
            r = mix_norm_fwd[2](x, x0, skip if ctx.has_skip else None, s)[0]
        else:
            x, x0, skip, s, r, rstd = ctx.saved_tensors
        return _mix_norm_backward(ctx.keys, ctx.has_skip, x, x0, skip, s, r, rstd, dr, dh)


class _MixNormW(torch.autograd.Function):
    """(92) _MixNorm with a learned skip weight, r = s0*(x + w*skip) + s1*x0, on mix_norm_fwd_w / mix_norm_bwd4w
    (the weight lives in the kernels' scalar tile; nothing new is stored). Decoder blocks only: x has no pending
    gradient (only encoder outputs are skip sources); the skip's gradient w*dt goes on through _GRAD_PENDING."""

    @staticmethod
    def forward(ctx, x, x0, skip, s3):
        s3 = s3.contiguous()
        r, h, rstd = mix_norm_fwd_w[2](x, x0, skip, s3)
        ctx.keys = (x.data_ptr(), x0.data_ptr(), skip.data_ptr())
        ctx.recompute = HBM_MIX_RECOMPUTE and not _SPDD_MIX_KEEP_NOW   # (spdD) R119_SPDD_MIX_KEEP
        ctx.save_for_backward(x, x0, skip, s3, *(() if ctx.recompute else (r,)), rstd)
        return r, h

    @staticmethod
    def backward(ctx, dr, dh):
        if ctx.recompute:   # (hbm1) r from the same kernel on the same inputs (bitwise)
            x, x0, skip, s3, rstd = ctx.saved_tensors
            r = mix_norm_fwd_w[2](x, x0, skip, s3)[0]
        else:
            x, x0, skip, s3, r, rstd = ctx.saved_tensors
        kx, kx0, ksk = ctx.keys
        if not GRAD_ACC_FUSED or kx == kx0 or ("x", kx) in _GRAD_PENDING:
            raise RuntimeError("(92) _MixNormW expects GRAD_ACC_FUSED, a decoder block and no pending gradient for x")
        acc_x0 = _GRAD_PENDING.pop(("x0", kx0), None)
        dt, dsk, dx0, ds3 = mix_norm_bwd4w[2](dh.contiguous(), dr.contiguous(), r, rstd, x, skip, x0, s3, acc_x0)
        _GRAD_PENDING[("x0", kx0)] = dx0
        _GRAD_PENDING[("x", ksk)] = dsk
        return dt, None, None, ds3


def _engram_parts(x, mem_k, g, cd):
    """(92) Engram gate pieces in fp32 (reference for the kernels): normed groups, cosine and sigmoid per [B, T, K]."""
    b, t, kd = mem_k.shape
    k = g.shape[0]
    d = kd // k
    xk = x[..., :kd].reshape(b, t, k, d).float()
    mk = mem_k.reshape(b, t, k, d).float()
    xr = torch.rsqrt(xk.square().mean(-1, keepdim=True) + MEM_NORM_EPS)
    mr = torch.rsqrt(mk.square().mean(-1, keepdim=True) + MEM_NORM_EPS)
    xs, ms = xk * xr, mk * mr
    cos = (xs * ms).sum(-1) / d
    sig = torch.sigmoid(cd[0].float() * cos + cd[1].float())
    return mk, xr, mr, xs, ms, cos, sig


def _engram_fwd(x, mem_k, g, cd, ve, width: int):
    """(92) Reference forward of memgate_fwd: [ve +] pad(concat_k g_k 2 sigmoid(c_k cos_k + d_k) mem_k)."""
    b, t, kd = mem_k.shape
    mk, _, _, _, _, _, sig = _engram_parts(x, mem_k, g, cd)
    out = F.pad((mk * (2.0 * sig * g.float()).unsqueeze(-1)).to(mem_k.dtype).view(b, t, kd), (0, width - kd))
    return out if ve is None else ve + out


def _engram_bwd(x, mem_k, g, cd, dout):
    """(92) Reference backward of memgate_bwd (x a constant): grads for mem_k, g, cd."""
    b, t, kd = mem_k.shape
    k = g.shape[0]
    d = kd // k
    mk, xr, mr, xs, ms, cos, sig = _engram_parts(x, mem_k, g, cd)
    gate = 2.0 * sig
    dk = dout[..., :kd].reshape(b, t, k, d).float()
    gf = g.float()
    pm = (dk * mk).sum(-1)
    dg = (gate * pm).sum(dim=(0, 1))
    dz = gf * pm * 2.0 * sig * (1.0 - sig)
    dc, dd = (dz * cos).sum(dim=(0, 1)), dz.sum(dim=(0, 1))
    dms = (dz * cd[0].float() / d).unsqueeze(-1) * xs
    dmk = mr * (dms - ms * (dms * ms).mean(-1, keepdim=True)) + dk * (gf * gate).unsqueeze(-1)
    return dmk.reshape(b, t, kd).to(mem_k.dtype), dg.to(g.dtype), torch.stack([dc, dd]).to(cd.dtype)


def _engram_eager(x, mem_k, g, cd, width: int, ve=None):
    """(92) Engram gate through autograd (CPU / scoring path), x read without a gradient as on the device."""
    b, t, kd = mem_k.shape
    k = g.shape[0]
    d = kd // k
    xs = F.rms_norm(x.detach()[..., :kd].reshape(b, t, k, d), (d,), eps=MEM_NORM_EPS)
    ms = F.rms_norm(mem_k.reshape(b, t, k, d), (d,), eps=MEM_NORM_EPS)
    cos = (xs * ms).sum(-1) / d
    gate = 2.0 * torch.sigmoid(cd[0].to(cos.dtype) * cos + cd[1].to(cos.dtype))
    out = (mem_k.view(b, t, k, d) * (gate * g.to(gate.dtype)).unsqueeze(-1).to(mem_k.dtype)).view(b, t, kd)
    out = F.pad(out, (0, width - kd))
    return out if ve is None else ve + out


class _EngramGate(torch.autograd.Function):
    """(92) Engram gate on memgate_fwd / memgate_bwd (both cores of the rank). Saves references to x (kept by its
    mix-norm) and the shared memory rows only; the backward recomputes the gate."""

    @staticmethod
    def forward(ctx, x, mem_k, g, cd, ve):
        b, t, c = x.shape
        kd = mem_k.shape[-1]
        gf, cdf = g.float().contiguous(), cd.float().contiguous()
        out = memgate_fwd[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd),
                             None if ve is None else ve.reshape(b * t, c), gf, cdf)
        ctx.save_for_backward(x, mem_k, gf, cdf)
        ctx.has_ve, ctx.gdtype, ctx.cddtype = ve is not None, g.dtype, cd.dtype
        return out.view(b, t, c)

    @staticmethod
    def backward(ctx, dout):
        x, mem_k, gf, cdf = ctx.saved_tensors
        b, t, c = x.shape
        kd = mem_k.shape[-1]
        k = gf.shape[0]
        dm, part = memgate_bwd[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd), dout.contiguous().reshape(b * t, c),
                                  gf, cdf)
        sums = part.sum(0)
        return (None, dm.view(b, t, kd), sums[:k].to(ctx.gdtype), sums[k:].view(2, k).to(ctx.cddtype),
                dout if ctx.has_ve else None)


class _Fp8QkvRopeGatePM(torch.autograd.Function):
    """(93) _Fp8QkvRopePM with the Engram gate fused into its forward kernel (lin8rope_gate_fwd_pm): v gets
    [lambda * ve +] pad(g * 2 sigmoid(c cos(x_k, m_k) + d) * m_k) with x the (normed) QKV input. lambda must be a
    constant (1, 1). Backward: the constant-lambda QKV backward plus memgate_bwd_g3 on the V-row gradient (x a constant
    for the gate, as in 92)."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d, mem, g, cd, qsrc=None):
        if lam is not None and lam.requires_grad:
            raise RuntimeError("(93) the fused gate needs a constant value-mix lambda")
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        gf, cdf = g.float().contiguous(), cd.float().contiguous()
        q, k, v, rstd = lin8rope_gate_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc)
        ctx.has_ve = ve is not None
        ctx.w = w
        ctx.dtypes = (g.dtype, cd.dtype)
        ctx.has_q = qsrc is not None
        ctx.save_for_backward(x, wb, sc, *((lam32,) if ve is not None else ()), q, k, rstd, cos2d, sin2d, mem, gf, cdf,
                              *((qsrc,) if qsrc is not None else ()))
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = list(ctx.saved_tensors)
        x, wb, sc = saved.pop(0), saved.pop(0), saved.pop(0)
        lam32 = saved.pop(0) if ctx.has_ve else None
        q, k, rstd, cos2d, sin2d, mem, gf, cdf = saved[:8]
        qsrc = saved[8] if ctx.has_q else x
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        c = g.shape[1] // 3
        dx = lin8ve_bwd_v[2](g, wb, sc, lam32) if ctx.has_ve else lin8_bwd_v[2](g, wb, sc)
        dw = spdc_lin8_wgrad(ctx.w, g, x)   # (spdC) R119_SPDC_WGRAD_INTO
        dm, part = memgate_bwd_g3[2](qsrc, mem, g, gf, cdf)
        sums = part.sum(0)
        kh = gf.shape[0]
        return (dx, dw, (g[:, 2 * c:] if ctx.has_ve else None), None, None, None, dm,
                sums[:kh].to(ctx.dtypes[0]), sums[kh:].view(2, kh).to(ctx.dtypes[1]), None)


class _AddNorm(torch.autograd.Function):
    """r2 = r + a and h2 = rms_norm(r2), as one fused NKI kernel pair."""

    @staticmethod
    def forward(ctx, r, a):
        r2, h2, rstd = add_norm_fwd[2](r, a)
        ctx.save_for_backward(r2, rstd)
        return r2, h2

    @staticmethod
    def backward(ctx, dr2, dh2):
        r2, rstd = ctx.saved_tensors
        g = (add_norm_bwd3 if NORM_BWD_V3 else add_norm_bwd)[2](dh2.contiguous(), dr2.contiguous(), r2, rstd)
        return g, g


# NKI XSA + head-merge kernels (training only): exclusive self-attention and the
# [B,H,T,D] -> [B,T,C] merge before c_proj, fused into one pass forward and backward.
if _NKI_AVAILABLE:
    VV_EPS = 1e-24


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------



    def _xsa_program_shard(num_items):
        """Return (first_item, item_count) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = min(per_prog, num_items - first_item)
        return first_item, item_count


    def _check_bhtd(name, t, shape):
        kernel_assert(tuple(t.shape) == tuple(shape),
                      f"{name} must be {tuple(shape)}, got {tuple(t.shape)}")


    def _heads_view(x_bhtd, b, t0):
        """[B,H,T,D] HBM -> access pattern [128 (t), H, D] for batch b, rows t0:t0+128."""
        _, H, T, D = x_bhtd.shape
        return x_bhtd.ap(pattern=[[D, P_TILE], [T * D, H], [1, D]],
                         offset=b * H * T * D + t0 * D)


    def _merged_view(x_btc, b, t0, H, D):
        """[B,T,C] HBM -> access pattern [128 (t), H, D] for batch b, rows t0:t0+128."""
        _, T, C = x_btc.shape
        return x_btc.ap(pattern=[[C, P_TILE], [D, H], [1, D]],
                        offset=b * T * C + t0 * C)


    def _load_heads(x_bhtd, b, t0):
        _, H, _, D = x_bhtd.shape
        x_sb = nl.ndarray((P_TILE, H, D), dtype=x_bhtd.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=_heads_view(x_bhtd, b, t0))
        return x_sb


    def _sq_norms(v_sb, H, D, eps_clamp):
        """vv[:, h] = max(sum_d v^2, 1e-24) on ScalarE (square + free-axis reduce), fp32 [128, H]."""
        vv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
        junk = nl.ndarray((P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(H):
            nisa.activation_reduce(dst=junk, op=nl.square, data=v_sb[0:P_TILE, h, 0:D],
                                   reduce_op=nl.add, reduce_res=vv[0:P_TILE, h:h + 1])
        if eps_clamp:
            nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
        rvv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rvv, data=vv)
        return rvv


    # ----------------------------------------------------------------------------
    # 1. xsa_merge_fwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def xsa_merge_fwd(y, v):
        """out[b, t, h*D:(h+1)*D] = bf16(y - (y.v / max(v.v, 1e-24)) v).

        Args:
            y: bf16 [B, H, T, D] attention output.
            v: bf16 [B, H, T, D] values.

        Returns:
            out: bf16 [B, T, H*D].
        """
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        _check_bhtd("v", v, (B, H, T, D))
        C = H * D
        n_tb = T // P_TILE

        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                y_sb = _load_heads(y, b, t0)
                v_sb = _load_heads(v, b, t0)

                # VectorE: -(y.v) per head -> [128, H]
                prod = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=y_sb, data2=v_sb, op=nl.multiply)
                neg_yv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=neg_yv, op=nl.add, data=prod, axis=2, negate=True)
                # ScalarE: 1 / max(v.v, eps)
                rvv = _sq_norms(v_sb, H, D, True)
                neg_a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)

                # o = v * (-a) + y, rounded to bf16 on write
                o_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for h in range(H):
                    nisa.scalar_tensor_tensor(dst=o_sb[0:P_TILE, h, 0:D],
                                              data=v_sb[0:P_TILE, h, 0:D],
                                              op0=nl.multiply, operand0=neg_a[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=y_sb[0:P_TILE, h, 0:D])

                nisa.dma_copy(dst=_merged_view(out, b, t0, H, D), src=o_sb)

        return out


    # ----------------------------------------------------------------------------
    # 2. xsa_merge_bwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def xsa_merge_bwd(dout, y, v):
        """Backward of xsa_merge_fwd.

        Args:
            dout: bf16 [B, T, H*D] upstream gradient in merged layout.
            y: bf16 [B, H, T, D] forward input.
            v: bf16 [B, H, T, D] forward input.

        Returns:
            dy: bf16 [B, H, T, D] = do - bb v
            dv: bf16 [B, H, T, D] = -a do - bb y + 2 a bb v
            with a = y.v / vv, bb = do.v / vv, vv = max(v.v, 1e-24), fp32 math.
        """
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        _check_bhtd("v", v, (B, H, T, D))
        _check_bhtd("dout", dout, (B, T, H * D))
        n_tb = T // P_TILE

        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                do_sb = nl.ndarray((P_TILE, H, D), dtype=dout.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=do_sb, src=_merged_view(dout, b, t0, H, D))
                y_sb = _load_heads(y, b, t0)
                v_sb = _load_heads(v, b, t0)

                # VectorE products; y.v reduced on VectorE, do.v reduced on ScalarE
                prod_yv = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_yv, data1=y_sb, data2=v_sb, op=nl.multiply)
                yv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)

                prod_dv = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_dv, data1=do_sb, data2=v_sb, op=nl.multiply)
                dov = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                junk = nl.ndarray((P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:P_TILE, h, 0:D],
                                           reduce_op=nl.add, reduce_res=dov[0:P_TILE, h:h + 1])

                rvv = _sq_norms(v_sb, H, D, True)

                # per-row coefficients, fp32 [128, H]
                a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a, data1=yv, data2=rvv, op=nl.multiply)
                neg_a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                bb = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bb, data1=dov, data2=rvv, op=nl.multiply)
                neg_b = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                ab2 = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0,
                                          op1=nl.multiply, operand1=bb)

                dy_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                dv_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                t1 = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                t2 = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    do_h = do_sb[0:P_TILE, h, 0:D]
                    y_h = y_sb[0:P_TILE, h, 0:D]
                    v_h = v_sb[0:P_TILE, h, 0:D]
                    # dy = v * (-bb) + do
                    nisa.scalar_tensor_tensor(dst=dy_sb[0:P_TILE, h, 0:D], data=v_h,
                                              op0=nl.multiply, operand0=neg_b[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=do_h)
                    # ScalarE: t1 = -a * do
                    nisa.activation(dst=t1[0:P_TILE, h, 0:D], op=nl.copy, data=do_h,
                                    scale=neg_a[0:P_TILE, h:h + 1])
                    # t2 = y * (-bb) + t1
                    nisa.scalar_tensor_tensor(dst=t2[0:P_TILE, h, 0:D], data=y_h,
                                              op0=nl.multiply, operand0=neg_b[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=t1[0:P_TILE, h, 0:D])
                    # dv = v * (2 a bb) + t2
                    nisa.scalar_tensor_tensor(dst=dv_sb[0:P_TILE, h, 0:D], data=v_h,
                                              op0=nl.multiply, operand0=ab2[0:P_TILE, h:h + 1],
                                              op1=nl.add, operand1=t2[0:P_TILE, h, 0:D])

                nisa.dma_copy(dst=_heads_view(dy_out, b, t0), src=dy_sb)
                nisa.dma_copy(dst=_heads_view(dv_out, b, t0), src=dv_sb)

        return dy_out, dv_out


    # ----------------------------------------------------------------------------
    # 3. merge_fwd / 4. merge_bwd  (pure layout moves)
    # ----------------------------------------------------------------------------
    @nki.jit
    def merge_fwd(y, direct=False):
        """out[b, t, h*D:(h+1)*D] = y[b, h, t, :]  (== y.transpose(1, 2).reshape(B, T, C)).

        Args:
            y: bf16 [B, H, T, D].
            direct: if True, one HBM->HBM DMA per work item
            otherwise stage the
                [128, H, D] block through SBUF (256 B runs on the read side,
                contiguous 2 KB rows on the write side).

        Returns:
            out: bf16 [B, T, H*D].
        """
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        n_tb = T // P_TILE
        out = nl.ndarray((B, T, H * D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                if direct:
                    nisa.dma_copy(dst=_merged_view(out, b, t0, H, D), src=_heads_view(y, b, t0))
                else:
                    y_sb = _load_heads(y, b, t0)
                    nisa.dma_copy(dst=_merged_view(out, b, t0, H, D), src=y_sb)
        return out


    @nki.jit
    def merge_bwd(dout, H=8, direct=False):
        """dy[b, h, t, :] = dout[b, t, h*D:(h+1)*D]  (inverse of merge_fwd).

        Args:
            dout: bf16 [B, T, C].
            H: number of heads (C % H == 0), trace-time int
            default 8.
            direct: see merge_fwd.

        Returns:
            dy: bf16 [B, H, T, C // H].
        """
        B, T, C = dout.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        kernel_assert(C % H == 0, f"C={C} not divisible by H={H}")
        D = C // H
        n_tb = T // P_TILE
        dy = nl.ndarray((B, H, T, D), dtype=dout.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)

        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            for tb in nl.affine_range(n_tb):
                t0 = tb * P_TILE
                if direct:
                    nisa.dma_copy(dst=_heads_view(dy, b, t0), src=_merged_view(dout, b, t0, H, D))
                else:
                    d_sb = nl.ndarray((P_TILE, H, D), dtype=dout.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=d_sb, src=_merged_view(dout, b, t0, H, D))
                    nisa.dma_copy(dst=_heads_view(dy, b, t0), src=d_sb)
        return dy


class _XsaMerge(torch.autograd.Function):
    """merge(y - (y.v / v.v) v) as one NKI kernel pair
    output is [B, T, C]."""

    @staticmethod
    def forward(ctx, y, v):
        y, v = y.contiguous(), v.contiguous()
        ctx.save_for_backward(y, v)
        return xsa_merge_fwd[2](y, v)

    @staticmethod
    def backward(ctx, dout):
        y, v = ctx.saved_tensors
        dy, dv = xsa_merge_bwd[2](dout.contiguous(), y, v)
        return dy, dv


class _Merge(torch.autograd.Function):
    """y.transpose(1, 2).contiguous() as an NKI layout kernel pair
    output is [B, T, C]."""

    @staticmethod
    def forward(ctx, y):
        return merge_fwd[2](y.contiguous())

    @staticmethod
    def backward(ctx, dout):
        return merge_bwd[2](dout.contiguous())


# NKI QKV post-GEMM kernel v4 (training only): RoPE (bf16, the eager model's rounding) +
# QK RMSNorm (fp32) on the q/k columns of the QKV GEMM output, writing q, k, v head-major
# for sdpa; the backward writes dqkv token-major in one pass for the GEMM backward.
if _NKI_AVAILABLE:

    _qkv4_RMS_EPS = 1.1920928955078125e-07  # torch.finfo(torch.float32).eps, F.rms_norm default
    _qkv4_P_TILE = 128
    _qkv4_HEAD_DIM = 128
    _qkv4_HALF = _qkv4_HEAD_DIM // 2

    # ---- trace-time knobs (set before the first call) ----
    _qkv4_SLOT_FUSE = False            # True: 4D views, one instruction group per tile
    _qkv4_FWD_SCALARE_OUT_HEADS = 8    # last n q|k heads: forward rstd-scale on ScalarE (per slot/head)
    _qkv4_BWD_SCALARE_DX_HEADS = 16    # last n q|k heads: backward final rstd-scale on ScalarE (ScalarE has headroom in bwd)
    _qkv4_BWD_U_FP32 = False           # True: keep u = R^T dout in fp32 (2.6e-3 vs 3.3e-3 rel err, ~+2K VectorE cyc/slot)
    _qkv4_LAYOUT_COPY_ENGINE = nisa.gpsimd_engine  # v/dv layout copies (bit-exact)


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _qkv4_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _qkv4_div_ceil(n, d):
        return (n + d - 1) // d


    def _qkv4__program_shard(num_units):
        """Return (first_unit, unit_count, prog_id, num_progs) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _qkv4_div_ceil(num_units, num_progs)
        first_unit = prog_id * per_prog
        unit_count = min(per_prog, num_units - first_unit)
        return first_unit, unit_count, prog_id, num_progs


    def _qkv4__v(t, ps, s_st, S, h_st, nh, off, e):
        """[128, (S,) nh, e] view: element (p, s, h, i) at p*ps + s*s_st + h*h_st + off + i.

        With S == 1 the slot axis is dropped (3D pattern, device-verified form)."""
        if S > 1:
            return t.ap(pattern=[[ps, _qkv4_P_TILE], [s_st, S], [h_st, nh], [1, e]], offset=off)
        return t.ap(pattern=[[ps, _qkv4_P_TILE], [h_st, nh], [1, e]], offset=off)


    def _qkv4__col_bcast(col, cps, s_st, S, nh, off):
        """[128, (S,) nh, D] view of a per-(slot, head) column tile, element (s, h) at off + s*s_st + h,
        repeated along D (stride 0)."""
        if S > 1:
            return col.ap(pattern=[[cps, _qkv4_P_TILE], [s_st, S], [1, nh], [0, _qkv4_HEAD_DIM]], offset=off)
        return col.ap(pattern=[[cps, _qkv4_P_TILE], [1, nh], [0, _qkv4_HEAD_DIM]], offset=off)


    def _qkv4__check_inputs(qkv, cos, sin, G):
        _qkv4_kernel_assert(len(qkv.shape) == 2, f"qkv must be 2D [N, 3C], got {tuple(qkv.shape)}")
        N, C3 = qkv.shape
        _qkv4_kernel_assert(C3 % (3 * _qkv4_HEAD_DIM) == 0, f"qkv width {C3} must be 3*H*{_qkv4_HEAD_DIM}")
        C = C3 // 3
        _qkv4_kernel_assert(tuple(cos.shape) == tuple(sin.shape), "cos and sin shapes differ")
        _qkv4_kernel_assert(len(cos.shape) == 2 and cos.shape[1] == _qkv4_HEAD_DIM,
                      f"cos must be [T, {_qkv4_HEAD_DIM}], got {tuple(cos.shape)}")
        T = cos.shape[0]
        _qkv4_kernel_assert(T % (_qkv4_P_TILE * G) == 0, f"T={T} must be a multiple of 128*G={_qkv4_P_TILE * G}")
        _qkv4_kernel_assert(N % T == 0, f"N={N} must be a multiple of T={T}")
        H = C // _qkv4_HEAD_DIM
        _qkv4_kernel_assert(0 <= _qkv4_FWD_SCALARE_OUT_HEADS <= 2 * H, "_qkv4_FWD_SCALARE_OUT_HEADS out of range")
        _qkv4_kernel_assert(0 <= _qkv4_BWD_SCALARE_DX_HEADS <= 2 * H, "_qkv4_BWD_SCALARE_DX_HEADS out of range")
        return N, C, H, T


    def _qkv4__load_table(tab, T, G):
        """[128, n_blk*G*D] bf16 table tile: row p, block blk, slot j holds position blk*128G + pG + j."""
        GD = G * _qkv4_HEAD_DIM
        n_blk = T // (_qkv4_P_TILE * G)
        table_free = n_blk * GD
        t_sb = nl.ndarray((_qkv4_P_TILE, table_free), dtype=tab.dtype, buffer=nl.sbuf)
        for blk in range(n_blk):
            nisa.dma_copy(dst=t_sb[0:_qkv4_P_TILE, blk * GD:(blk + 1) * GD],
                          src=tab.ap(pattern=[[GD, _qkv4_P_TILE], [1, GD]], offset=blk * _qkv4_P_TILE * GD))
        return t_sb, table_free


    def _qkv4__rope_bf16(src, src_ps, src_ss, src_hs, src_off, dst, S, NH,
                   cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype):
        """dst[(s, h, d) contiguous, S*NH*D] = RoPE (or R^T) of src, all heads/slots, bf16 ops.

        forward:  dst[:64] = x[:64]*cos[:64] + x[64:]*sin[:64]
        dst[64:] = x[64:]*cos[64:] + x[:64]*sin[64:]
        inverse:  sin halves swapped. Products are bf16 (2x mode)
        the sum is written as sum_dtype.
        """
        D = _qkv4_HEAD_DIM
        F = NH * D
        SF = S * F
        prod = nl.ndarray((_qkv4_P_TILE, SF), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, SF, F, S, D, NH, 0, D),
                           data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off, D),
                           data2=_qkv4__v(cos_sb, tf, D, S, 0, NH, tab_off, D),
                           op=nl.multiply)
        if inverse:
            sin_lo = tab_off + _qkv4_HALF
            sin_hi = tab_off
        else:
            sin_lo = tab_off
            sin_hi = tab_off + _qkv4_HALF
        tmp = nl.ndarray((_qkv4_P_TILE, SF), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, SF, F, S, D, NH, 0, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, S, 0, NH, sin_lo, _qkv4_HALF),
                           op=nl.multiply)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, SF, F, S, D, NH, _qkv4_HALF, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, S, 0, NH, sin_hi, _qkv4_HALF),
                           op=nl.multiply)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)


    # ----------------------------------------------------------------------------
    # forward
    # ----------------------------------------------------------------------------
    @nki.jit
    def qkv_rope_norm_fwd(qkv, cos, sin, tokens_per_partition=4):
        """Split qkv into head-major q, k, v
        bf16 RoPE + fp32-statistics RMSNorm on q and k.

        Args:
            qkv: bf16 [N, 3C] row-major.
            cos, sin: bf16 [T, 128].
            tokens_per_partition: G, consecutive tokens per partition per tile (128*G | T).

        Returns:
            q, k, v: bf16 [B, H, T, 128] contiguous
            rstd: fp32 [N, 2H].
        """
        G = tokens_per_partition
        N, C, H, T = _qkv4__check_inputs(qkv, cos, sin, G)
        B = N // T
        D = _qkv4_HEAD_DIM
        NH = 2 * H
        F = 2 * C
        GD = G * D
        n_blk = T // (_qkv4_P_TILE * G)
        S = G if _qkv4_SLOT_FUSE else 1
        n_grp = G // S
        SF = S * F
        HVo = NH - _qkv4_FWD_SCALARE_OUT_HEADS   # heads [0, HVo) scaled on VectorE, rest on ScalarE

        q_hbm = nl.ndarray((B, H, T, D), dtype=qkv.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=qkv.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=qkv.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        eps_sb = nl.ndarray((_qkv4_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _qkv4_P_TILE * G
                head_off = b * H * T * D + blk * _qkv4_P_TILE * GD

                x_sb = nl.ndarray((_qkv4_P_TILE, G * F), dtype=qkv.dtype, buffer=nl.sbuf)       # (j, h, d)
                nisa.dma_copy(dst=x_sb, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, F]],
                                                   offset=row0 * 3 * C))
                v_in = nl.ndarray((_qkv4_P_TILE, G * C), dtype=qkv.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=v_in, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, C]],
                                                   offset=row0 * 3 * C + F))

                # v: store (j, h, d) straight into head-major HBM with a 4-D DMA pattern. Doing the
                # reorder in the DMA frees GpSimd from G layout copies: 2.10 -> 1.49 ms forward, bit-exact.
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off),
                              src=v_in)

                out_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=qkv.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for grp in range(n_grp):
                    j0 = grp * S
                    tab_off = blk * GD + j0 * D
                    # VectorE x4: bf16 RoPE of all heads of the group -> y (s, h, d)
                    y = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    _qkv4__rope_bf16(x_sb, G * F, F, D, j0 * F, y, S, NH, cos_sb, sin_sb, tf, tab_off,
                               inverse=False, sum_dtype=qkv.dtype)
                    # ScalarE: y^2 in fp32 (exact), one instruction
                    sq = nl.ndarray((_qkv4_P_TILE, SF), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    # VectorE: per-(slot, head) fp32 sums
                    sumsq = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[SF, _qkv4_P_TILE], [D, S * NH], [1, D]], offset=0),
                                       axis=2)
                    # ScalarE: rstd = rsqrt(sumsq/D + eps)
                    nisa.activation(dst=rstd_sb[0:_qkv4_P_TILE, j0 * NH:(j0 + S) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    # out = y * rstd into head-major (h, j, d)
                    if HVo > 0:
                        nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, S, GD, HVo, j0 * D, D),
                                           data1=_qkv4__v(y, SF, F, S, D, HVo, 0, D),
                                           data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, S, HVo, j0 * NH),
                                           op=nl.multiply)
                    for s in range(S):
                        for h in range(HVo, NH):
                            o0 = h * GD + (j0 + s) * D
                            c0 = s * F + h * D
                            cidx = (j0 + s) * NH + h
                            nisa.activation(dst=out_sb[0:_qkv4_P_TILE, o0:o0 + D], op=nl.copy,
                                            data=y[0:_qkv4_P_TILE, c0:c0 + D],
                                            scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])

                nisa.dma_copy(dst=q_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]], offset=row0 * NH),
                              src=rstd_sb)

        return q_hbm, k_hbm, v_hbm, rstd_hbm


    # ----------------------------------------------------------------------------
    # backward
    # ----------------------------------------------------------------------------
    @nki.jit
    def qkv_rope_norm_bwd(dq, dk, dv, qkv, cos, sin, rstd, tokens_per_partition=4):
        """Gradient of qkv_rope_norm_fwd w.r.t. qkv, written token-major in one pass.

        Args:
            dq, dk, dv: bf16 [B, H, T, 128] contiguous.
            qkv: bf16 [N, 3C] forward input.
            cos, sin: bf16 [T, 128].
            rstd: fp32 [N, 2H] from THIS version's forward.
            tokens_per_partition: G, must satisfy 128*G | T (need not match the forward).

        Returns:
            dqkv: bf16 [N, 3C] row-major.
        """
        G = tokens_per_partition
        N, C, H, T = _qkv4__check_inputs(qkv, cos, sin, G)
        B = N // T
        D = _qkv4_HEAD_DIM
        NH = 2 * H
        F = 2 * C
        GD = G * D
        n_blk = T // (_qkv4_P_TILE * G)
        S = G if _qkv4_SLOT_FUSE else 1
        n_grp = G // S
        SF = S * F
        HVd = NH - _qkv4_BWD_SCALARE_DX_HEADS     # heads [0, HVd) final scale on VectorE, rest on ScalarE
        u_dtype = nl.float32 if _qkv4_BWD_U_FP32 else qkv.dtype
        _qkv4_kernel_assert(tuple(dq.shape) == (B, H, T, D), f"dq must be [{B}, {H}, {T}, {D}]")
        _qkv4_kernel_assert(tuple(dk.shape) == (B, H, T, D), f"dk must be [{B}, {H}, {T}, {D}]")
        _qkv4_kernel_assert(tuple(dv.shape) == (B, H, T, D), f"dv must be [{B}, {H}, {T}, {D}]")
        _qkv4_kernel_assert(tuple(rstd.shape) == (N, NH), f"rstd must be [{N}, {NH}]")

        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=qkv.dtype, buffer=nl.shared_hbm)

        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _qkv4_P_TILE * G
                head_off = b * H * T * D + blk * _qkv4_P_TILE * GD

                # ---- loads ----
                x_sb = nl.ndarray((_qkv4_P_TILE, G * F), dtype=qkv.dtype, buffer=nl.sbuf)       # (j, h, d)
                nisa.dma_copy(dst=x_sb, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, F]],
                                                   offset=row0 * 3 * C))
                do_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=dq.dtype, buffer=nl.sbuf)     # (h, j, d)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD),
                              src=dq.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD),
                              src=dk.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off))
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]],
                                                       offset=row0 * NH))
                # r2m = -rstd^2 / D (tiny)
                r2m = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=r2m, data=rstd_sb, op0=nl.multiply, operand0=-1.0 / D,
                                          op1=nl.multiply, operand1=rstd_sb)

                out_sb = nl.ndarray((_qkv4_P_TILE, G * 3 * C), dtype=qkv.dtype, buffer=nl.sbuf)  # token rows
                # dv: load head-major HBM straight into the token-major v columns (no GpSimd copies).
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off))

                for grp in range(n_grp):
                    j0 = grp * S
                    tab_off = blk * GD + j0 * D
                    xg = x_sb[0:_qkv4_P_TILE, j0 * F:(j0 + S) * F]
                    # u = R^T dout, (s, h, d)
                    u = nl.ndarray((_qkv4_P_TILE, SF), dtype=u_dtype, buffer=nl.sbuf)
                    _qkv4__rope_bf16(do_sb, NH * GD, D, GD, j0 * D, u, S, NH, cos_sb, sin_sb, tf, tab_off,
                               inverse=True, sum_dtype=u_dtype)
                    # dot = sum_d bf16(u*x)  (fp32 sums)
                    ux = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=ux, data1=u, data2=xg, op=nl.multiply)
                    dot = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add,
                                       data=ux.ap(pattern=[[SF, _qkv4_P_TILE], [D, S * NH], [1, D]], offset=0),
                                       axis=2)
                    # k = bf16(dot * -rstd^2/D)
                    kf = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=kf, data1=dot, data2=r2m[0:_qkv4_P_TILE, j0 * NH:(j0 + S) * NH],
                                       op=nl.multiply)
                    # kx = bf16(x * k)   (all bf16)
                    kx = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=_qkv4__v(kx, SF, F, S, D, NH, 0, D),
                                       data1=_qkv4__v(x_sb, G * F, F, S, D, NH, j0 * F, D),
                                       data2=_qkv4__col_bcast(kf, S * NH, NH, S, NH, 0),
                                       op=nl.multiply)
                    # a = u + kx (fp32)
                    a = nl.ndarray((_qkv4_P_TILE, SF), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a, data1=u, data2=kx, op=nl.add)
                    # dx = bf16(a * rstd) -> token-major q|k columns
                    if HVd > 0:
                        nisa.tensor_tensor(dst=_qkv4__v(out_sb, G * 3 * C, 3 * C, S, D, HVd, j0 * 3 * C, D),
                                           data1=_qkv4__v(a, SF, F, S, D, HVd, 0, D),
                                           data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, S, HVd, j0 * NH),
                                           op=nl.multiply)
                    for s in range(S):
                        for h in range(HVd, NH):
                            o0 = (j0 + s) * 3 * C + h * D
                            c0 = s * F + h * D
                            cidx = (j0 + s) * NH + h
                            nisa.activation(dst=out_sb[0:_qkv4_P_TILE, o0:o0 + D], op=nl.copy,
                                            data=a[0:_qkv4_P_TILE, c0:c0 + D],
                                            scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])

                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [1, G * 3 * C]],
                                              offset=row0 * 3 * C),
                              src=out_sb)

        return dqkv_hbm

# NKI softcap cross-entropy (training only): softcap + log-softmax + NLL on bf16 logits,
# forward and backward in one streaming pass each.
if _NKI_AVAILABLE:

    _ce2_P_TILE = 128
    _ce2_DEFAULT_CAP = 10.0
    _ce2_DEFAULT_CHUNK = 4096


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _ce2_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _ce2_div_ceil(n, d):
        return (n + d - 1) // d


    def _ce2__program_shard(num_items):
        """Return (first_item, item_count) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _ce2_div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = max(0, min(per_prog, num_items - first_item))
        return first_item, item_count


    def _ce2__check_inputs(logits, targets, chunk):
        _ce2_kernel_assert(len(logits.shape) == 2, f"logits must be 2D [N, V], got {tuple(logits.shape)}")
        N, V = logits.shape
        _ce2_kernel_assert(N % _ce2_P_TILE == 0, f"N={N} must be a multiple of {_ce2_P_TILE}")
        _ce2_kernel_assert(V % chunk == 0, f"V={V} must be a multiple of chunk={chunk}")
        _ce2_kernel_assert(N * V < (1 << 31), f"N*V={N * V} overflows the int32 flat offset")
        _ce2_kernel_assert(tuple(targets.shape) == (N,), f"targets must be [{N}], got {tuple(targets.shape)}")
        return N, V


    def _ce2__col_view(t2d, n_cols, col):
        """[128, 1] view of column `col` of a contiguous [128, n_cols] SBUF tile."""
        return t2d.ap(pattern=[[n_cols, _ce2_P_TILE], [1, 1]], offset=col)


    def _ce2__load_tile_major(src_n1, row_base, n_loc, dtype):
        """dst[p, i] = src[row_base + i*128 + p] for a [N] or [N, 1] HBM tensor."""
        dst = nl.ndarray((_ce2_P_TILE, n_loc), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dst, src=src_n1.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base))
        return dst


    def _ce2__target_offsets(targets, row_base, n_loc, V):
        """(tgt int32 [128, n_loc], flat int32 [128, n_loc]) with flat = p*V + tgt.

        The flat element offset of logits[row_base + i*128 + p, tgt] is
        (row_base + i*128)*V + flat[p, i].
        """
        tgt = _ce2__load_tile_major(targets, row_base, n_loc, nl.int32)
        base = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=base, pattern=[[0, n_loc]], offset=0, channel_multiplier=V)
        flat = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=flat, data1=tgt, data2=base, op=nl.add)
        return tgt, flat


    def _ce2__flat_target_view(hbm_nv, flat, row_base, n_loc, tile_idx, V):
        """[128, 1] indirect HBM view of x[row_base + tile_idx*128 + p, tgt[p]]."""
        N = hbm_nv.shape[0]
        return hbm_nv.reshape((N * V, 1)).ap(
            pattern=[[1, _ce2_P_TILE], [1, 1]],
            offset=(row_base + tile_idx * _ce2_P_TILE) * V,
            vector_offset=_ce2__col_view(flat, n_loc, tile_idx),
            indirect_dim=0,
        )


    def _ce2__gather_targets(logits, flat, row_base, n_loc, V):
        """z_tgt[p, i] = logits[row_base + i*128 + p, target] (bf16 [128, n_loc])."""
        z_tgt = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
        for i in range(n_loc):
            nisa.dma_copy(dst=z_tgt[0:_ce2_P_TILE, i:i + 1],
                          src=_ce2__flat_target_view(logits, flat, row_base, n_loc, i, V))
        return z_tgt


    def _ce2__exp_mode_d(dst, src, cap):
        """d = cap*tanh(z/cap) - cap = -2cap / (1 + exp(2z/cap))
        ScalarE exp + one VectorE op."""
        nisa.activation(dst=dst, op=nl.exp, data=src, scale=2.0 / cap)
        nisa.tensor_scalar(dst=dst, data=dst, op0=nl.add, operand0=1.0,
                           op1=nl.divide, operand1=-2.0 * cap, reverse1=True)


    # ----------------------------------------------------------------------------
    # 1. softcap_ce_fwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def softcap_ce_fwd(logits, targets, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK, mode="exp"):
        """Per-row softcapped cross-entropy and log-sum-exp.

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            cap: softcap constant (trace-time float).
            chunk: V columns per instruction (trace-time int, divides V).
            mode: "exp" (no tanh, no ACT table switches, +1 VectorE pass) or
                "tanh" (v1 numerics, VectorE-free, 2 table switches per tile).

        Returns:
            loss_rows: fp32 [N, 1], lse - c[target].
            lse: fp32 [N, 1], log(sum(exp(c))) with c = cap * tanh(z / cap).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(mode == "exp" or mode == "tanh", f"mode must be 'exp' or 'tanh', got {mode}")
        n_chunks = V // chunk
        cap = float(cap)

        loss_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        lse_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            _, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)

            neg_cap = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=neg_cap, value=-cap)
            sums = nl.ndarray((_ce2_P_TILE, n_loc * n_chunks), dtype=nl.float32, buffer=nl.sbuf)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                if mode == "exp":
                    for k in range(n_chunks):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        d_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        _ce2__exp_mode_d(d_sb, z_sb, cap)
                        e_junk = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
                        j = tile_idx * n_chunks + k
                        nisa.activation_reduce(dst=e_junk, op=nl.exp, data=d_sb, reduce_op=nl.add,
                                               reduce_res=sums[0:_ce2_P_TILE, j:j + 1])
                else:
                    # all tanh of this tile first, then all exp: 2 ACT table switches per tile
                    t_tiles = []
                    for k in range(n_chunks):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, scale=1.0 / cap)
                        t_tiles.append(t_sb)
                    for k in range(n_chunks):
                        e_junk = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
                        j = tile_idx * n_chunks + k
                        nisa.activation_reduce(dst=e_junk, op=nl.exp, data=t_tiles[k], reduce_op=nl.add,
                                               reduce_res=sums[0:_ce2_P_TILE, j:j + 1],
                                               bias=neg_cap, scale=cap)

            # ---- batched per-row epilogue over all n_loc tiles ----
            if n_chunks > 1:
                s_tot = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_ce2_P_TILE, n_loc, n_chunks)),
                                   axis=2, keepdims=False)
            else:
                s_tot = sums

            d_tgt = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            if mode == "exp":
                _ce2__exp_mode_d(d_tgt, z_tgt, cap)
            else:
                nisa.activation(dst=d_tgt, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                nisa.tensor_scalar(dst=d_tgt, data=d_tgt, op0=nl.multiply, operand0=cap,
                                   op1=nl.subtract, operand1=cap)

            ln_s = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            lse_sb = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=lse_sb, data=ln_s, op0=nl.add, operand0=cap)
            loss_sb = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=loss_sb, data1=ln_s, data2=d_tgt, op=nl.subtract)

            nisa.dma_copy(dst=loss_out.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base), src=loss_sb)
            nisa.dma_copy(dst=lse_out.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base), src=lse_sb)

        return loss_out, lse_out


    # ----------------------------------------------------------------------------
    # 2. softcap_ce_bwd
    # ----------------------------------------------------------------------------
    @nki.jit
    def softcap_ce_bwd(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,
                       fixup="scatter"):
        """dlogits = bf16((softmax(c) - onehot(target)) * (1 - t^2) * gscale).

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            lse: fp32 [N, 1] from softcap_ce_fwd.
            gscale: fp32 [1], upstream gradient of the mean loss divided by N.
            cap: softcap constant (trace-time float), must match the forward.
            chunk: V columns per instruction (trace-time int, divides V).
            fixup: "scatter" (dense g*p*(1-t^2) + per-tile indirect HBM overwrite of
                the target entry) or "dense" (v1 full-width one-hot compare).

        Returns:
            dlogits: bf16 [N, V] (dtype of logits).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == "scatter" or fixup == "dense", f"fixup must be 'scatter' or 'dense', got {fixup}")
        n_chunks = V // chunk
        cap = float(cap)

        dz_out = nl.ndarray((N, V), dtype=logits.dtype, buffer=nl.shared_hbm)

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))

            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)

            if fixup == "scatter":
                # target entries, all tiles at once: fix = bf16((g - g t^2) * (p - 1))
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap,
                                          op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col,
                                          op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col,
                                          reverse0=True, op1=nl.multiply, operand1=pm1)
            else:
                iota_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(dst=iota_sb, pattern=[[1, chunk]], offset=0, channel_multiplier=0)
                tgt_f = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tgt_f, src=tgt)
                tgt_sh = []
                for k in range(n_chunks):
                    sh = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sh, data=tgt_f, op0=nl.subtract, operand0=float(k * chunk))
                    tgt_sh.append(sh)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                bias = _ce2__col_view(neg_lse, n_loc, tile_idx)

                # ScalarE: all tanh of this tile, then all exp (2 table switches per tile)
                t_tiles = []
                for k in range(n_chunks):
                    col0 = k * chunk
                    z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                    t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, scale=1.0 / cap)
                    t_tiles.append(t_sb)
                p_tiles = []
                for k in range(n_chunks):
                    p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k], bias=bias, scale=cap)
                    p_tiles.append(p_sb)

                for k in range(n_chunks):
                    col0 = k * chunk
                    t_sb = t_tiles[k]
                    p_sb = p_tiles[k]
                    # VectorE: w = (t * g) * t (in place; tensor_scalar square is gen4-only)
                    nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col,
                                              op1=nl.multiply, operand1=t_sb)
                    dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    if fixup == "scatter":
                        # dz = (g - g t^2) * p
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  reverse0=True, op1=nl.multiply, operand1=p_sb)
                    else:
                        # q = onehot - p (in place), dz = (g t^2 - g) * q
                        nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal,
                                                  operand0=_ce2__col_view(tgt_sh[k], n_loc, tile_idx),
                                                  op1=nl.subtract, operand1=p_sb)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  op1=nl.multiply, operand1=p_sb)
                    nisa.dma_copy(dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)

                if fixup == "scatter":
                    # overwrite dz[row, target] (must follow this tile's dense store: HBM WAW)
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V),
                                  src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])

        return dz_out

# softcap_ce_bwd with hardware-DGE bulk transfers (bitwise-identical output), run at 2048-column chunks.
if _NKI_AVAILABLE:

    @nki.jit
    def softcap_ce_bwd3(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,
                       fixup="scatter"):
        """dlogits = bf16((softmax(c) - onehot(target)) * (1 - t^2) * gscale).

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            lse: fp32 [N, 1] from softcap_ce_fwd.
            gscale: fp32 [1], upstream gradient of the mean loss divided by N.
            cap: softcap constant (trace-time float), must match the forward.
            chunk: V columns per instruction (trace-time int, divides V).
            fixup: "scatter" (dense g*p*(1-t^2) + per-tile indirect HBM overwrite of
                the target entry) or "dense" (v1 full-width one-hot compare).

        Returns:
            dlogits: bf16 [N, V] (dtype of logits).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == "scatter" or fixup == "dense", f"fixup must be 'scatter' or 'dense', got {fixup}")
        n_chunks = V // chunk
        cap = float(cap)

        dz_out = nl.ndarray((N, V), dtype=logits.dtype, buffer=nl.shared_hbm)

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))

            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)

            if fixup == "scatter":
                # target entries, all tiles at once: fix = bf16((g - g t^2) * (p - 1))
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap,
                                          op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col,
                                          op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col,
                                          reverse0=True, op1=nl.multiply, operand1=pm1)
            else:
                iota_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(dst=iota_sb, pattern=[[1, chunk]], offset=0, channel_multiplier=0)
                tgt_f = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tgt_f, src=tgt)
                tgt_sh = []
                for k in range(n_chunks):
                    sh = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sh, data=tgt_f, op0=nl.subtract, operand0=float(k * chunk))
                    tgt_sh.append(sh)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                bias = _ce2__col_view(neg_lse, n_loc, tile_idx)

                # ScalarE: all tanh of this tile, then all exp (2 table switches per tile)
                t_tiles = []
                for k in range(n_chunks):
                    col0 = k * chunk
                    z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                    t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, scale=1.0 / cap)
                    t_tiles.append(t_sb)
                p_tiles = []
                for k in range(n_chunks):
                    p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k], bias=bias, scale=cap)
                    p_tiles.append(p_sb)

                for k in range(n_chunks):
                    col0 = k * chunk
                    t_sb = t_tiles[k]
                    p_sb = p_tiles[k]
                    # VectorE: w = (t * g) * t (in place; tensor_scalar square is gen4-only)
                    nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col,
                                              op1=nl.multiply, operand1=t_sb)
                    dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    if fixup == "scatter":
                        # dz = (g - g t^2) * p
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  reverse0=True, op1=nl.multiply, operand1=p_sb)
                    else:
                        # q = onehot - p (in place), dz = (g t^2 - g) * q
                        nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal,
                                                  operand0=_ce2__col_view(tgt_sh[k], n_loc, tile_idx),
                                                  op1=nl.subtract, operand1=p_sb)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  op1=nl.multiply, operand1=p_sb)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)

                if fixup == "scatter":
                    # overwrite dz[row, target] (must follow this tile's dense store: HBM WAW)
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V),
                                  src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])

        return dz_out


    # (hbm1) R119_HBM_CE_INPLACE: softcap_ce_bwd3 with dlogits written over the logits.
    @nki.jit
    def softcap_ce_bwd3_ip(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,
                       fixup="scatter"):
        """dlogits = bf16((softmax(c) - onehot(target)) * (1 - t^2) * gscale).

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            lse: fp32 [N, 1] from softcap_ce_fwd.
            gscale: fp32 [1], upstream gradient of the mean loss divided by N.
            cap: softcap constant (trace-time float), must match the forward.
            chunk: V columns per instruction (trace-time int, divides V).
            fixup: "scatter" (dense g*p*(1-t^2) + per-tile indirect HBM overwrite of
                the target entry) or "dense" (v1 full-width one-hot compare).

        Returns:
            dlogits: bf16 [N, V] (dtype of logits).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == "scatter" or fixup == "dense", f"fixup must be 'scatter' or 'dense', got {fixup}")
        n_chunks = V // chunk
        cap = float(cap)

        dz_out = logits   # (hbm1) in place: targets gathered first, each tile read whole before its stores

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))

            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)

            if fixup == "scatter":
                # target entries, all tiles at once: fix = bf16((g - g t^2) * (p - 1))
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap,
                                          op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col,
                                          op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col,
                                          reverse0=True, op1=nl.multiply, operand1=pm1)
            else:
                iota_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(dst=iota_sb, pattern=[[1, chunk]], offset=0, channel_multiplier=0)
                tgt_f = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tgt_f, src=tgt)
                tgt_sh = []
                for k in range(n_chunks):
                    sh = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sh, data=tgt_f, op0=nl.subtract, operand0=float(k * chunk))
                    tgt_sh.append(sh)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                bias = _ce2__col_view(neg_lse, n_loc, tile_idx)

                # ScalarE: all tanh of this tile, then all exp (2 table switches per tile)
                t_tiles = []
                for k in range(n_chunks):
                    col0 = k * chunk
                    z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                    t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, scale=1.0 / cap)
                    t_tiles.append(t_sb)
                p_tiles = []
                for k in range(n_chunks):
                    p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k], bias=bias, scale=cap)
                    p_tiles.append(p_sb)

                for k in range(n_chunks):
                    col0 = k * chunk
                    t_sb = t_tiles[k]
                    p_sb = p_tiles[k]
                    # VectorE: w = (t * g) * t (in place; tensor_scalar square is gen4-only)
                    nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col,
                                              op1=nl.multiply, operand1=t_sb)
                    dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    if fixup == "scatter":
                        # dz = (g - g t^2) * p
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  reverse0=True, op1=nl.multiply, operand1=p_sb)
                    else:
                        # q = onehot - p (in place), dz = (g t^2 - g) * q
                        nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal,
                                                  operand0=_ce2__col_view(tgt_sh[k], n_loc, tile_idx),
                                                  op1=nl.subtract, operand1=p_sb)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  op1=nl.multiply, operand1=p_sb)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)

                if fixup == "scatter":
                    # overwrite dz[row, target] (must follow this tile's dense store: HBM WAW)
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V),
                                  src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])

        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done

class _QkvRopeNorm(torch.autograd.Function):
    """[N, 3C] QKV GEMM output -> RoPE'd, QK-normed q, k and v, each [B, H, T, D]."""

    @staticmethod
    def forward(ctx, qkv, cos2d, sin2d):
        q, k, v, rstd = qkv_rope_norm_fwd[2](qkv, cos2d, sin2d)
        ctx.save_for_backward(qkv, cos2d, sin2d, rstd)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv, cos2d, sin2d, rstd = ctx.saved_tensors
        dqkv = qkv_rope_norm_bwd[2](dq.contiguous(), dk.contiguous(), dv.contiguous(),
                                    qkv, cos2d, sin2d, rstd)
        return dqkv, None, None


if _NKI_AVAILABLE:

    # Fused LM head forward: logits = xn @ W^T (bf16 out) and the softcapped log-sum-exp,
    # with the ScalarE/VectorE epilogue overlapping the TensorE GEMM instead of re-reading
    # 1 GiB of logits in a separate cross-entropy pass.
    _HD_P = 128
    _HD_NC = 512          # vocab columns per PSUM tile (one fp32 bank)
    _HD_VB = 2048         # vocab columns per resident W^T block
    _HD_TB = 16           # token tiles per resident x^T block

    @nki.jit
    def head_ce_fwd(xn, wT, cap=10.0):
        """Raw bf16 logits and lse of cap*tanh(logits/cap) for RMS-normed tokens.

        Args:
            xn: bf16 [N, C] normed hidden states, N a multiple of 128 * TB * programs.
            wT: bf16 [C, V] transposed head weight, C a multiple of 128, V of VB.
            cap: softcap constant.

        Returns:
            logits: bf16 [N, V] raw GEMM output (consumed by softcap_ce_bwd).
            lse: fp32 [N, 1] log(sum(exp(cap * tanh(logits / cap)))).
        """
        N, C = xn.shape
        V = wT.shape[1]
        KB = C // _HD_P
        cap = float(cap)
        logits = nl.ndarray((N, V), dtype=xn.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = N // npr
        n_sb = per // (_HD_P * _HD_TB)
        n_vb = V // _HD_VB
        n_nc = _HD_VB // _HD_NC
        n_cols = n_vb * n_nc
        bias_d = nl.ndarray((_HD_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=bias_d, value=-cap)
        for sb in range(n_sb):
            t0 = pid * per + sb * _HD_TB * _HD_P
            xT = nl.ndarray((_HD_P, KB, _HD_TB * _HD_P), dtype=xn.dtype, buffer=nl.sbuf)
            for ti in range(_HD_TB):
                xs = nl.ndarray((_HD_P, C), dtype=xn.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs,
                              src=xn[t0 + ti * _HD_P:t0 + (ti + 1) * _HD_P, 0:C])
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_HD_P, 8, _HD_P), dtype=xn.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tp[0:_HD_P, i, 0:_HD_P],
                                          data=xs[0:_HD_P, (g0 + i) * _HD_P:(g0 + i + 1) * _HD_P],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xT[0:_HD_P, g0:g0 + m, ti * _HD_P:(ti + 1) * _HD_P],
                                     src=tp[0:_HD_P, 0:m, 0:_HD_P], engine=nisa.vector_engine)
            sums = nl.ndarray((_HD_P, _HD_TB * n_cols), dtype=nl.float32, buffer=nl.sbuf)
            for vb in range(n_vb):
                wblk = nl.ndarray((_HD_P, KB, _HD_VB), dtype=wT.dtype, buffer=nl.sbuf)
                for kb in range(KB):
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wblk[0:_HD_P, kb, 0:_HD_VB],
                                  src=wT[kb * _HD_P:(kb + 1) * _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB])
                for ti in range(_HD_TB):
                    row0 = t0 + ti * _HD_P
                    zb = nl.ndarray((_HD_P, _HD_VB), dtype=xn.dtype, buffer=nl.sbuf)
                    tt = nl.ndarray((_HD_P, _HD_VB), dtype=nl.float32, buffer=nl.sbuf)
                    for nc in range(n_nc):
                        ps = nl.ndarray((_HD_P, _HD_NC), dtype=nl.float32, buffer=nl.psum)
                        for kb in range(KB):
                            nisa.nc_matmul(dst=ps, stationary=xT[0:_HD_P, kb, ti * _HD_P:(ti + 1) * _HD_P],
                                           moving=wblk[0:_HD_P, kb, nc * _HD_NC:(nc + 1) * _HD_NC],
                                           accumulate=kb > 0)
                        c0 = nc * _HD_NC
                        nisa.tensor_copy(dst=zb[0:_HD_P, c0:c0 + _HD_NC], src=ps, engine=nisa.vector_engine)
                        nisa.activation(dst=tt[0:_HD_P, c0:c0 + _HD_NC], op=nl.tanh, data=ps, scale=1.0 / cap)
                    # all tanh of this block first, then all exp: two ScalarE table switches per block
                    for nc in range(n_nc):
                        c0 = nc * _HD_NC
                        junk = nl.ndarray((_HD_P, _HD_NC), dtype=nl.bfloat16, buffer=nl.sbuf)
                        col = ti * n_cols + vb * n_nc + nc
                        nisa.activation_reduce(dst=junk, op=nl.exp, data=tt[0:_HD_P, c0:c0 + _HD_NC],
                                               reduce_op=nl.add, reduce_res=sums[0:_HD_P, col:col + 1],
                                               bias=bias_d, scale=cap)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                                  dst=logits[row0:row0 + _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB], src=zb)
            s_tot = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_HD_P, _HD_TB, n_cols)),
                               axis=2, keepdims=False)
            ln_s = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            nisa.tensor_scalar(dst=ln_s, data=ln_s, op0=nl.add, operand0=cap)
            nisa.dma_copy(dst=lse.ap(pattern=[[1, _HD_P], [_HD_P, _HD_TB]], offset=t0), src=ln_s)
        return logits, lse


    # (hbm1) R119_HBM_HEAD_SCRATCH: the logits land in a buffer the caller owns.
    @nki.jit
    def head_ce_fwd_into(xn, wT, logits, cap=10.0):
        """(hbm1) head_ce_fwd storing the raw logits into `logits` (bf16 [N, V], written whole); returns lse.

        Raw bf16 logits and lse of cap*tanh(logits/cap) for RMS-normed tokens.

        Args:
            xn: bf16 [N, C] normed hidden states, N a multiple of 128 * TB * programs.
            wT: bf16 [C, V] transposed head weight, C a multiple of 128, V of VB.
            cap: softcap constant.

        Returns:
            logits: bf16 [N, V] raw GEMM output (consumed by softcap_ce_bwd).
            lse: fp32 [N, 1] log(sum(exp(cap * tanh(logits / cap)))).
        """
        N, C = xn.shape
        V = wT.shape[1]
        KB = C // _HD_P
        cap = float(cap)
        lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = N // npr
        n_sb = per // (_HD_P * _HD_TB)
        n_vb = V // _HD_VB
        n_nc = _HD_VB // _HD_NC
        n_cols = n_vb * n_nc
        bias_d = nl.ndarray((_HD_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=bias_d, value=-cap)
        for sb in range(n_sb):
            t0 = pid * per + sb * _HD_TB * _HD_P
            xT = nl.ndarray((_HD_P, KB, _HD_TB * _HD_P), dtype=xn.dtype, buffer=nl.sbuf)
            for ti in range(_HD_TB):
                xs = nl.ndarray((_HD_P, C), dtype=xn.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs,
                              src=xn[t0 + ti * _HD_P:t0 + (ti + 1) * _HD_P, 0:C])
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_HD_P, 8, _HD_P), dtype=xn.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tp[0:_HD_P, i, 0:_HD_P],
                                          data=xs[0:_HD_P, (g0 + i) * _HD_P:(g0 + i + 1) * _HD_P],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xT[0:_HD_P, g0:g0 + m, ti * _HD_P:(ti + 1) * _HD_P],
                                     src=tp[0:_HD_P, 0:m, 0:_HD_P], engine=nisa.vector_engine)
            sums = nl.ndarray((_HD_P, _HD_TB * n_cols), dtype=nl.float32, buffer=nl.sbuf)
            for vb in range(n_vb):
                wblk = nl.ndarray((_HD_P, KB, _HD_VB), dtype=wT.dtype, buffer=nl.sbuf)
                for kb in range(KB):
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wblk[0:_HD_P, kb, 0:_HD_VB],
                                  src=wT[kb * _HD_P:(kb + 1) * _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB])
                for ti in range(_HD_TB):
                    row0 = t0 + ti * _HD_P
                    zb = nl.ndarray((_HD_P, _HD_VB), dtype=xn.dtype, buffer=nl.sbuf)
                    tt = nl.ndarray((_HD_P, _HD_VB), dtype=nl.float32, buffer=nl.sbuf)
                    for nc in range(n_nc):
                        ps = nl.ndarray((_HD_P, _HD_NC), dtype=nl.float32, buffer=nl.psum)
                        for kb in range(KB):
                            nisa.nc_matmul(dst=ps, stationary=xT[0:_HD_P, kb, ti * _HD_P:(ti + 1) * _HD_P],
                                           moving=wblk[0:_HD_P, kb, nc * _HD_NC:(nc + 1) * _HD_NC],
                                           accumulate=kb > 0)
                        c0 = nc * _HD_NC
                        nisa.tensor_copy(dst=zb[0:_HD_P, c0:c0 + _HD_NC], src=ps, engine=nisa.vector_engine)
                        nisa.activation(dst=tt[0:_HD_P, c0:c0 + _HD_NC], op=nl.tanh, data=ps, scale=1.0 / cap)
                    # all tanh of this block first, then all exp: two ScalarE table switches per block
                    for nc in range(n_nc):
                        c0 = nc * _HD_NC
                        junk = nl.ndarray((_HD_P, _HD_NC), dtype=nl.bfloat16, buffer=nl.sbuf)
                        col = ti * n_cols + vb * n_nc + nc
                        nisa.activation_reduce(dst=junk, op=nl.exp, data=tt[0:_HD_P, c0:c0 + _HD_NC],
                                               reduce_op=nl.add, reduce_res=sums[0:_HD_P, col:col + 1],
                                               bias=bias_d, scale=cap)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                                  dst=logits[row0:row0 + _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB], src=zb)
            s_tot = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_HD_P, _HD_TB, n_cols)),
                               axis=2, keepdims=False)
            ln_s = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            nisa.tensor_scalar(dst=ln_s, data=ln_s, op0=nl.add, operand0=cap)
            nisa.dma_copy(dst=lse.ap(pattern=[[1, _HD_P], [_HD_P, _HD_TB]], offset=t0), src=ln_s)
        return lse

    # (spdD) R119_SPDD_HEAD_DX: the softcap-CE gradient (softcap_ce_bwd3's instructions, bitwise dz) fused with the
    # head's input-gradient GEMM dxn = dz_dense @ W on TensorE (run 24's head_ce_bwd_dx at any C multiple of 128, dz
    # optionally in place over the logits). Token blocks of `tb` tiles keep fp32 dxn accumulators in SBUF while W
    # streams in `vb`-row blocks; dz is stored once for the XLA weight gradient.
    _SPDD_P = 128
    _SPDD_NC = 512          # dxn columns per PSUM bank (fp32)

    @nki.jit
    def head_ce_bwd_dx_spdd(logits, targets, lse, gscale, w, cap=10.0, tb=8, vb=1024, inplace=True):
        """(spdD) Softcap-CE logit gradient and its dense input-gradient GEMM.

        dz = bf16((softmax(s) - onehot(target)) * (1 - t^2) * g), t = tanh(z / cap), s = cap * t (softcap_ce_bwd3).
        The GEMM uses the dense part (no one-hot term); delta[n] = dz[n, t_n] - dz_dense[n, t_n] lets the caller add
        the rank-1 target correction delta * W[t_n].

        Args:
            logits: bf16 [N, V] raw logits from head_ce_fwd(_into).
            targets: int32 [N], values in [0, V).
            lse: fp32 [N, 1] from head_ce_fwd.
            gscale: fp32 [1], upstream gradient of the mean loss divided by N.
            w: bf16 [V, C] head weight (C a multiple of 128).
            cap: softcap constant.
            tb: token tiles per block (divides this program's tile count); vb: vocab rows per W block (divides V).
            inplace: dz written over `logits` (returns dxn, delta) or to a new buffer (returns dz, dxn, delta).

        Returns:
            [dz: bf16 [N, V] with corrected target entries,] dxn: fp32 [N, C] = dz_dense @ W, delta: fp32 [N, 1].
        """
        N, V = _ce2__check_inputs(logits, targets, vb)
        C = w.shape[1]
        P = _SPDD_P
        J = vb // P
        cap = float(cap)
        _ce2_kernel_assert(vb % P == 0, f"vb={vb} must be a multiple of {P}")
        _ce2_kernel_assert(tuple(w.shape) == (V, C) and C % P == 0, f"w must be [{V}, C], C % {P} == 0")
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        dz_out = logits if inplace else nl.ndarray((N, V), dtype=logits.dtype, buffer=nl.shared_hbm)
        dx_out = nl.ndarray((N, C), dtype=nl.float32, buffer=nl.shared_hbm)
        delta_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        first_tile, n_loc = _ce2__program_shard(N // P)
        _ce2_kernel_assert(n_loc % tb == 0, f"tb={tb} must divide the {n_loc} token tiles per program")
        if n_loc > 0:
            row_base = first_tile * P
            g_col = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, P], [1, 1]], offset=0))
            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((P, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)

            # target entries, all tiles at once (softcap_ce_bwd3): fix = bf16((g - g t^2) * (p - 1))
            z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
            t_t = nl.ndarray((P, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
            x_t = nl.ndarray((P, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap,
                                      op1=nl.add, operand1=neg_lse)
            pm1 = nl.ndarray((P, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=pm1, op=nl.exp, data=x_t)
            nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
            w_t = nl.ndarray((P, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col,
                                      op1=nl.multiply, operand1=t_t)
            fix = nl.ndarray((P, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col,
                                      reverse0=True, op1=nl.multiply, operand1=pm1)
            # the dense pass's value at each target, by the dense pass's own instructions (exp with the lse bias)
            p_d = nl.ndarray((P, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            for i in range(n_loc):
                nisa.activation(dst=p_d[0:P, i:i + 1], op=nl.exp, data=t_t[0:P, i:i + 1],
                                bias=_ce2__col_view(neg_lse, n_loc, i), scale=cap)
            dense = nl.ndarray((P, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=dense, data=w_t, op0=nl.subtract, operand0=g_col,
                                      reverse0=True, op1=nl.multiply, operand1=p_d)
            dl = nl.ndarray((P, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dl, data1=fix, data2=dense, op=nl.subtract)
            nisa.dma_copy(dst=delta_out.ap(pattern=[[1, P], [P, n_loc]], offset=row_base), src=dl)

            for blk in range(n_loc // tb):
                acc = nl.ndarray((P, tb, C), dtype=nl.float32, buffer=nl.sbuf)
                for vi in range(V // vb):
                    v0 = vi * vb
                    # wblk[p, j, c] = W[v0 + j*128 + p, c]
                    wblk = nl.ndarray((P, J, C), dtype=w.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wblk,
                                  src=w.ap(pattern=[[C, P], [P * C, J], [1, C]], offset=v0 * C))
                    # ScalarE: all tanh of the block, then all exp (two table switches per block)
                    t_all = nl.ndarray((P, tb, vb), dtype=nl.float32, buffer=nl.sbuf)
                    for ti in range(tb):
                        row0 = row_base + (blk * tb + ti) * P
                        z = nl.ndarray((P, vb), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=z, src=logits[row0:row0 + P, v0:v0 + vb])
                        nisa.activation(dst=t_all[0:P, ti, 0:vb], op=nl.tanh, data=z, scale=1.0 / cap)
                    for ti in range(tb):
                        i = blk * tb + ti
                        row0 = row_base + i * P
                        t = t_all[0:P, ti, 0:vb]
                        p = nl.ndarray((P, vb), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=p, op=nl.exp, data=t, bias=_ce2__col_view(neg_lse, n_loc, i), scale=cap)
                        # VectorE: w = (t * g) * t (in place), dz = (g - w) * p
                        nisa.scalar_tensor_tensor(dst=t, data=t, op0=nl.multiply, operand0=g_col,
                                                  op1=nl.multiply, operand1=t)
                        dz = nl.ndarray((P, vb), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=dz, data=t, op0=nl.subtract, operand0=g_col,
                                                  reverse0=True, op1=nl.multiply, operand1=p)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + P, v0:v0 + vb], src=dz)
                        # TensorE: dz^T tiles (exact), then dxn[tokens, c] += dz^T^T @ wblk over the J vocab tiles
                        tp = nl.ndarray((P, J, P), dtype=logits.dtype, buffer=nl.psum)
                        for j in range(J):
                            nisa.nc_transpose(dst=tp[0:P, j, 0:P], data=dz[0:P, j * P:(j + 1) * P],
                                              engine=nisa.engine.tensor)
                        dzT = nl.ndarray((P, J, P), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=dzT, op=nl.copy, data=tp)
                        for c0 in range(0, C, _SPDD_NC):
                            cw = min(_SPDD_NC, C - c0)
                            ps = nl.ndarray((P, cw), dtype=nl.float32, buffer=nl.psum)
                            for j in range(J):
                                nisa.nc_matmul(dst=ps, stationary=dzT[0:P, j, 0:P],
                                               moving=wblk[0:P, j, c0:c0 + cw], accumulate=j > 0)
                            if vi == 0:
                                nisa.tensor_copy(dst=acc[0:P, ti, c0:c0 + cw], src=ps, engine=nisa.vector_engine)
                            else:
                                nisa.tensor_tensor(dst=acc[0:P, ti, c0:c0 + cw], data1=acc[0:P, ti, c0:c0 + cw],
                                                   data2=ps, op=nl.add)
                for ti in range(tb):
                    i = blk * tb + ti
                    row0 = row_base + i * P
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx_out[row0:row0 + P, 0:C], src=acc[0:P, ti, 0:C])
                    # overwrite dz[row, target] (must follow this tile's dense stores: HBM WAW)
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, i, V),
                                  src=fix[0:P, i:i + 1])
        if inplace:
            return dx_out, delta_out
        return dz_out, dx_out, delta_out


def _head_prep(x: torch.Tensor, weight: torch.Tensor):
    """Normed bf16 tokens [N, C] and the transposed bf16 head weight [C, V]."""
    xn = norm(x).reshape(-1, x.size(-1))
    return xn, weight.to(x.dtype).t().contiguous()


def _head_loss(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """mean(lse - cap*tanh(z_target/cap)) from the fused forward's outputs."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).mean()


HEAD_BWD_ROW_BLOCK = 0   # >0: contract the head GEMMs in row blocks of this size (fp32 partial sums)


def _head_bwd(dz: torch.Tensor, x: torch.Tensor, weight: torch.Tensor):
    """Head dgrad/wgrad and the weight-free RMSNorm backward, as one compiled graph."""
    c = x.size(-1)
    xf = x.reshape(-1, c)
    xn = norm(xf)
    rows, blk = dz.shape[0], HEAD_BWD_ROW_BLOCK
    if blk and rows > blk and rows % blk == 0:
        w = weight.to(dz.dtype)
        dxn = torch.cat([(dz[i:i + blk] @ w).float() for i in range(0, rows, blk)])
        dw = None
        for i in range(0, rows, blk):
            part = (dz[i:i + blk].t() @ xn[i:i + blk]).float()
            dw = part if dw is None else dw + part
    else:
        dxn = (dz @ weight.to(dz.dtype)).float()
        dw = (dz.t() @ xn).float()
    x32 = xf.float()
    eps = torch.finfo(x.dtype).eps          # F.rms_norm's default for this input dtype
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return dx.to(x.dtype).view_as(x), dw


# (hbm1) R119_HBM_HEAD_SCRATCH: the packed Muon gradient buffer as bf16 (set by PackedAnvilAdamW) and the tensors
# zero_grad zeroed in it (the AccumulateGrad views and the last chunk's pad), re-zeroed once the head backward is done.
_HBM_HEAD_BUF = None
_HBM_REZERO: list = []
_HBM_ONE_MICRO = False   # set by main: one micro-batch per update (a second head forward would overwrite gradients)


_HBM_GRAD_ON = False     # grad mode at the training forward's head call (Function.forward always runs without it)


def _hbm_head_apply(fn, *args):
    """(hbm1) fn.apply(*args) telling the head whether this forward will run a backward (the scratch buffer is only
    borrowed then: a no-grad forward never touches it)."""
    global _HBM_GRAD_ON
    _HBM_GRAD_ON = torch.is_grad_enabled()
    try:
        return fn.apply(*args)
    finally:
        _HBM_GRAD_ON = False


def _hbm_head_logits(xn, wT, needs_grad):
    """(hbm1) (logits, lse, in_scratch): head_ce_fwd, or head_ce_fwd_into a view of the Muon gradient buffer."""
    n, v = xn.shape[0], wT.shape[1]
    buf = _HBM_HEAD_BUF
    if (HBM_HEAD_SCRATCH and needs_grad and _HBM_GRAD_ON and _HBM_ONE_MICRO and buf is not None
            and buf.numel() >= n * v):
        logits = buf[:n * v].view(n, v)
        lse = head_ce_fwd_into[2](xn, wT, logits, LOGIT_SOFTCAP)
        return logits, lse, True
    logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
    return logits, lse, False


def _hbm_head_dz(logits, t32, lse, gscale):
    """(hbm1) the head's dlogits: softcap_ce_bwd3, or softcap_ce_bwd3_ip over the logits (HBM_CE_INPLACE)."""
    if HBM_CE_INPLACE:
        softcap_ce_bwd3_ip[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
        return logits
    return softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)


def _hbm_rezero():
    """(hbm1) zero again what zero_grad zeroed in the gradient buffer the head's logits overwrote."""
    for t in _HBM_REZERO:
        t.zero_()


# (spdD) R119_SPDD_HEAD_DX: CE gradient + input-gradient GEMM in one NKI kernel, then one XLA graph for the
# target correction, the weight gradient and the RMSNorm backward.
def _spdd_head_wb(weight: torch.Tensor) -> torch.Tensor:
    """(spdD) the bf16 head weight [V, C] the fused backward streams (what _head_bwd casts in its graph)."""
    return weight.to(torch.bfloat16)


def _spdd_head_wb_om(weight: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
    """(spdD) [bf16 W, bf16 codebook] [V, C + M] for the output-memory head (dz @ W and dz @ codebook in one GEMM)."""
    return torch.cat((weight.to(torch.bfloat16), code.to(torch.bfloat16)), dim=1)


def _spdd_head_dz_dx(logits, t32, lse, gscale, wb):
    """(spdD) (dz, dxn_dense, delta): dz over the logits with R119_HBM_CE_INPLACE (as _hbm_head_dz), else a new buffer."""
    if HBM_CE_INPLACE:
        dxn, delta = head_ce_bwd_dx_spdd[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP,
                                            tb=SPDD_TB, vb=SPDD_VB, inplace=True)
        return logits, dxn, delta
    return head_ce_bwd_dx_spdd[2](logits, t32, lse, gscale, wb, LOGIT_SOFTCAP, tb=SPDD_TB, vb=SPDD_VB, inplace=False)


def _spdd_head_dw(dz: torch.Tensor, xn: torch.Tensor):
    """(spdD) _head_bwd's weight gradient, the same expressions (HEAD_BWD_ROW_BLOCK included)."""
    rows, blk = dz.shape[0], HEAD_BWD_ROW_BLOCK
    if blk and rows > blk and rows % blk == 0:
        dw = None
        for i in range(0, rows, blk):
            part = (dz[i:i + blk].t() @ xn[i:i + blk]).float()
            dw = part if dw is None else dw + part
        return dw
    return (dz.t() @ xn).float()


def _spdd_norm_bwd(dxn: torch.Tensor, x: torch.Tensor):
    """(spdD) _head_bwd's weight-free RMSNorm backward of dxn, the same expressions."""
    xf = x.reshape(-1, x.size(-1))
    x32 = xf.float()
    eps = torch.finfo(x.dtype).eps          # F.rms_norm's default for this input dtype
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return dx.to(x.dtype).view_as(x)


def _head_bwd_spdd(dz, dxn_dense, delta, t32, x, weight):
    """(spdD) _head_bwd with dxn from head_ce_bwd_dx_spdd: rank-1 target correction, wgrad, RMSNorm backward."""
    xn = norm(x.reshape(-1, x.size(-1)))
    dw = _spdd_head_dw(dz, xn)
    # bf16 like _head_bwd's (dz @ W_bf16).float(): the same rounding of the same value (fp32 order aside)
    dxn = (dxn_dense + delta * weight.index_select(0, t32.long()).to(dz.dtype).float()).to(dz.dtype).float()
    return _spdd_norm_bwd(dxn, x), dw


def _head_bwd_om_spdd(dz, dxa_dense, delta, t32, x, weight, code):
    """(spdD) _head_bwd_om with [dxn, dom] from head_ce_bwd_dx_spdd over [W, codebook]."""
    c = x.size(-1)
    xn = norm(x.reshape(-1, c))
    dw = _spdd_head_dw(dz, xn)
    idx = t32.long()
    wa_t = torch.cat((weight.index_select(0, idx).to(dz.dtype), code.index_select(0, idx).to(dz.dtype)), dim=1)
    dxa = (dxa_dense + delta * wa_t.float()).to(dz.dtype)   # bf16 like _head_bwd_om's dz @ W_bf16 and dz @ code
    return _spdd_norm_bwd(dxa[:, :c].float(), x), dw, dxa[:, c:]


class _HeadCE(torch.autograd.Function):
    """mean softcapped CE of lm_head(norm(x)): fused NKI GEMM + log-sum-exp forward."""

    @staticmethod
    def forward(ctx, x, weight, targets):
        xn, wT = _compiled("head_prep", _head_prep)(x, weight)
        logits, lse, ctx.scratch = _hbm_head_logits(xn, wT, any(ctx.needs_input_grad))
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if SPDD_HEAD_DX:   # (spdD) R119_SPDD_HEAD_DX
            wb = _compiled("head_wb_spdd", _spdd_head_wb)(weight)
            dz, dxn, delta = _spdd_head_dz_dx(logits, t32, lse, gscale, wb)
            del wb
            dx, dw = _compiled("head_bwd_spdd", _head_bwd_spdd)(dz, dxn, delta, t32, x, weight)
            del dxn, delta
        else:
            dz = _hbm_head_dz(logits, t32, lse, gscale)
            dx, dw = _compiled("head_bwd", _head_bwd)(dz, x, weight)
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return dx, dw, None


def _head_prep_om(x: torch.Tensor, weight: torch.Tensor, om: torch.Tensor, code: torch.Tensor):
    """(96) [norm(x), om] [N, C + M] and the transposed [W, codebook] [C + M, V], all bf16."""
    xn = norm(x).reshape(-1, x.size(-1))
    xa = torch.cat((xn, om.reshape(-1, om.size(-1)).to(xn.dtype)), dim=1)
    wa = torch.cat((weight.to(x.dtype), code.to(x.dtype)), dim=1).t().contiguous()
    return xa, wa


def _head_bwd_om(dz: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, code: torch.Tensor):
    """(96) _head_bwd plus the OM input gradient dz @ codebook (the codebook itself gets none)."""
    dx, dw = _head_bwd(dz, x, weight)
    dom = dz @ code.to(dz.dtype)
    return dx, dw, dom


class _HeadCEOM(torch.autograd.Function):
    """(96) _HeadCE with the output memory: mean softcapped CE of lm_head(norm(x)) + om @ C^T, one fused NKI GEMM over
    the concatenated 1536 + 128 input columns."""

    @staticmethod
    def forward(ctx, x, weight, targets, om, code):
        xa, waT = _compiled("head_prep_om", _head_prep_om)(x, weight, om, code)
        logits, lse, ctx.scratch = _hbm_head_logits(xa, waT, any(ctx.needs_input_grad))
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        return _compiled("head_loss", _head_loss)(logits, lse, t32)

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight, code = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if SPDD_HEAD_DX:   # (spdD) R119_SPDD_HEAD_DX
            wa = _compiled("head_wb_om_spdd", _spdd_head_wb_om)(weight, code)
            dz, dxa, delta = _spdd_head_dz_dx(logits, t32, lse, gscale, wa)
            del wa
            dx, dw, dom = _compiled("head_bwd_om_spdd", _head_bwd_om_spdd)(dz, dxa, delta, t32, x, weight, code)
            del dxa, delta
        else:
            dz = _hbm_head_dz(logits, t32, lse, gscale)
            dx, dw, dom = _compiled("head_bwd_om", _head_bwd_om)(dz, x, weight, code)
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return dx, dw, None, dom.view(ctx.om_shape), None


class _SoftcapCE(torch.autograd.Function):
    """mean(cross_entropy(LOGIT_SOFTCAP * tanh(logits / LOGIT_SOFTCAP), targets))."""

    @staticmethod
    def forward(ctx, logits, targets):
        loss_rows, lse = softcap_ce_fwd[2](logits, targets, LOGIT_SOFTCAP, mode="tanh")
        ctx.save_for_backward(logits, targets, lse)
        return loss_rows.mean()

    @staticmethod
    def backward(ctx, gout):
        logits, targets, lse = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        return softcap_ce_bwd[2](logits, targets, lse, gscale, LOGIT_SOFTCAP), None



# NKI causal attention forward + backward (training only), specialised for this model.
# Forward: QK-norm bounds |scale * q.k| <= QK_SOFTMAX_GAIN * sqrt(head_dim) (~17), so exp() needs
# no running max. Scores are built transposed (keys on partitions) so P^T feeds the PV matmul
# directly, and a ones column appended to V returns the softmax row sums from the same matmul.
# Backward: nkilib attention_bwd's math re-laid-out for the natural [B,H,S,D] layout -- every
# layout conversion happens inside the kernel (DMA-transposed loads, one transpose per output
# tile), none as HBM copies. Measured per layer at B32/H8/S1024/D128: ~7.6 vs 10.95 ms sdpa
# (forward packs 3 accumulators per PSUM bank; backward accumulates dQ per group in PSUM).
if _NKI_AVAILABLE:

    _FA_P = 128


    def _fa_store_T(dst_hbm, acc, offset, n_tiles, D, mult, dtype):
        """Write acc^T (acc is fp32 [D, n_tiles*_FA_P]) scaled by mult into natural rows of dst_hbm."""
        acc_bf = nl.ndarray((D, n_tiles * _FA_P), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc_bf, data=acc, op0=nl.multiply, operand0=mult)
        out = nl.ndarray((_FA_P, n_tiles * D), dtype=dtype, buffer=nl.sbuf)
        for g4 in range((n_tiles + 3) // 4):
            m = min(4, n_tiles - g4 * 4)
            tp = nl.ndarray((_FA_P, 4 * D), dtype=dtype, buffer=nl.psum)
            for j in range(m):
                t = g4 * 4 + j
                nisa.nc_transpose(dst=tp[0:_FA_P, j * D:(j + 1) * D], data=acc_bf[0:D, t * _FA_P:(t + 1) * _FA_P])
            nisa.tensor_copy(dst=out[0:_FA_P, g4 * 4 * D:(g4 * 4 + m) * D], src=tp[0:_FA_P, 0:m * D])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst_hbm.ap(pattern=[[D, _FA_P], [_FA_P * D, n_tiles], [1, D]], offset=offset), src=out)


    @nki.jit
    def fa_attn_fwd(q, k, v, scale):
        BH, S, D = q.shape
        NT = S // _FA_P
        o_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        lse_hbm = nl.ndarray((BH, S), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            # Q^T / K^T [D, S] straight from HBM via DMA transpose (no TensorE transposes).
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(dst=qT[0:D, 0:S], src=q[h, 0:S, 0:D])
            nisa.dma_transpose(dst=kT[0:D, 0:S], src=k[h, 0:S, 0:D])
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v.ap(pattern=[[D, _FA_P], [_FA_P * D, NT], [1, D]], offset=base))
            # Output accumulators packed 3 query tiles per PSUM bank: [_FA_P, 3*(D+1)] fp32 <= 2 KB.
            SLOT = D + 1
            n_banks = (NT + 2) // 3
            acc = []
            for bk in range(n_banks):
                a_t = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=a_t, value=0.0)
                acc.append(a_t)
            for kt in range(NT):
                q0 = kt * _FA_P
                width = S - q0
                pT = nl.ndarray((_FA_P, width), dtype=q.dtype, buffer=nl.sbuf)
                n_chunks = (width + 511) // 512
                for ci in range(n_chunks):
                    c0 = ci * 512
                    w = min(512, width - c0)
                    st = nl.ndarray((_FA_P, w), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=st, stationary=kT[0:D, q0:q0 + _FA_P], moving=qT[0:D, q0 + c0:q0 + c0 + w])
                    nisa.activation(dst=pT[0:_FA_P, c0:c0 + w], op=nl.exp, data=st, scale=scale)
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1,
                                   on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0,
                                   cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P],
                                   moving=v_aug[0:_FA_P, kt, 0:D + 1])
            o_bf = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            lse_sb = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for bk in range(n_banks):
                n = min(3, NT - bk * 3)
                acc_sb = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=acc_sb[0:_FA_P, 0:n * SLOT], src=acc[bk][0:_FA_P, 0:n * SLOT])
                sums = acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n]], offset=D)
                rs = nl.ndarray((_FA_P, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=sums)
                nisa.activation(dst=lse_sb[0:_FA_P, bk * 3:bk * 3 + n], op=nl.log, data=sums)
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D),
                                   data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0),
                                   data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0),
                                   op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=[[D, _FA_P], [_FA_P * D, NT], [1, D]], offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[1, _FA_P], [_FA_P, NT]], offset=h * S), src=lse_sb)
        return o_hbm, lse_hbm


    @nki.jit
    def fa_attn_bwd(q, k, v, o, dy, lse, scale):
        """dq, dk, dv [BH,S,D] for causal attention, all tensors in the natural [BH,S,D] layout.

        nkilib attention_bwd's math and orientation, with every layout conversion moved into the
        kernel: transposed operands are DMA-transposed on load, natural operands load directly, the
        dO.O row sum needs no transpose, and each output tile is transposed once before its store.
        """
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        nat = [[D, _FA_P], [_FA_P * D, NQ], [1, D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(dst=qT[0:D, 0:S], src=q[h, 0:S, 0:D])
            nisa.dma_transpose(dst=kT[0:D, 0:S], src=k[h, 0:S, 0:D])
            nisa.dma_transpose(dst=vT[0:D, 0:S], src=v[h, 0:S, 0:D])
            nisa.dma_transpose(dst=dyT[0:D, 0:S], src=dy[h, 0:S, 0:D])
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=nat, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=nat, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=nat, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=nat, offset=base))
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[1, _FA_P], [_FA_P, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dk_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            dv_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dk_acc, value=0.0)
            nisa.memset(dst=dv_acc, value=0.0)
            for g in range(NQ // QG):
                # dQ^T for the whole query group accumulates in one PSUM bank across all key tiles.
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            continue
                        qt = g * QG + i
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + KT - 1:
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                               on_true_tile=p_sb, on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    # dV^T, dK^T [D, KT] += dO_q^T P_q, Q_q^T dS_q  (stationary natural [q, D], moving [q, KT])
                    dv_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    dk_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    first = True
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_ps, stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=not first)
                        nisa.nc_matmul(dst=dk_ps, stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=not first)
                        first = False
                    nisa.tensor_tensor(dst=dv_acc[0:D, kt * KT:(kt + 1) * KT], data1=dv_acc[0:D, kt * KT:(kt + 1) * KT], data2=dv_ps, op=nl.add)
                    nisa.tensor_tensor(dst=dk_acc[0:D, kt * KT:(kt + 1) * KT], data1=dk_acc[0:D, kt * KT:(kt + 1) * KT], data2=dk_ps, op=nl.add)
                    # dQ^T [D, QG*_FA_P] += K_kb^T dS^T: one wide matmul per 128-key subtile over all
                    # QG query tiles; causally skipped tiles get zeroed dS^T columns so it stays exact.
                    for kb in range(NB):
                        kg = kt * NB + kb
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG):
                            if req[i]:
                                nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_req < QG:
                            n_lead = QG - n_req
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _fa_store_T(dq_hbm, dq_ps, base + g * QG * _FA_P * D, QG, D, scale, q.dtype)
            _fa_store_T(dk_hbm, dk_acc, base, NQ, D, scale, q.dtype)
            _fa_store_T(dv_hbm, dv_acc, base, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


class _FastAttention(torch.autograd.Function):
    """Causal attention on [B, H, S, D] via the NKI kernels above
    returns o [B, H, S, D]."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        b, h, s, d = q.shape
        # exp() without a running max is safe only for bounded logits (fp32 exp overflows at ~88).
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        o, lse = fa_attn_fwd[2](q3, k3, v3, scale)
        ctx.scale = scale
        ctx.save_for_backward(q3, k3, v3, o, lse)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        q3, k3, v3, o, lse = ctx.saved_tensors
        b, h, s, d = dout.shape
        dq, dk, dv = fa_attn_bwd[2](q3, k3, v3, o, dout.contiguous().view(b * h, s, d), lse, ctx.scale)
        return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None


# FP8 MLP forward (training only). Trainium2 TensorE runs FP8 matmuls in double-row mode at
# 2x the bf16 rate; a standalone GEMM on the MLP shape measured 188.7 vs 91.5 TF/s compiled.
# Scaling: the MLP input is RMS-normed, so |x| <= sqrt(C) and a static x6 scale bounds it by
# 6 * sqrt(1536) = 235 < 240 (e4m3 max; x7 sufficed at width 1024, 224); W1/W2 use per-tensor
# scales; a = relu(h)^2 uses an exact per-token scale (row max), which factors out of the second
# GEMM's contraction. The backward stays bf16.
if _NKI_AVAILABLE:

    _M8_P = 128
    _M8_X_SCALE = 6.0
    _M8_F8 = nl.float8_e4m3

    @nki.jit
    def mlp8_fwd(x, resid, w1, w2, scales):
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, jb * 512 : (jb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=ys[0:_M8_P, jb * 512 : (jb + 1) * 512],
                    data=ps2,
                    op0=nl.multiply,
                    operand0=dq2,
                    op1=nl.add,
                    operand1=rs_in[0:_M8_P, jb * 512 : (jb + 1) * 512],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y, r_out


    @nki.jit
    def mlp8_fwd_y(x, resid, w1, w2, scales):
        """mlp8_fwd without the r store (same instructions otherwise, same y): with
        MLP_RECOMPUTE_HIDDEN the backward rebuilds r with mlp8_hidden, so r never leaves SBUF."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, jb * 512 : (jb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=ys[0:_M8_P, jb * 512 : (jb + 1) * 512],
                    data=ps2,
                    op0=nl.multiply,
                    operand0=dq2,
                    op1=nl.add,
                    operand1=rs_in[0:_M8_P, jb * 512 : (jb + 1) * 512],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y


    @nki.jit
    def mlp8_hidden(x, w1, scales):
        """r = relu(x W1^T) [M, H] bf16 exactly as mlp8_fwd computes and stores it (same W1 prep, x^T,
        GEMM1 and relu epilogue): recomputes the MLP hidden activation in the backward instead of
        keeping it for every layer (2.87 GB at device batch 16, width 1536, 19 blocks)."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
        return r_out


    @nki.jit
    def mlp8_fwd_lean(x, resid, w1, w2, scales):
        # mlp8_fwd with fewer live SBUF tiles per row block (same instructions, same results): a =
        # relu(h)^2 overwrites r after r's store, and the output reuses the x tile (dead after x^T).
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    op=nl.relu,
                    data=ps,
                    scale=sc[0:_M8_P, 1:2],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = r
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = xs
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, jb * 512 : (jb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=ys[0:_M8_P, jb * 512 : (jb + 1) * 512],
                    data=ps2,
                    op0=nl.multiply,
                    operand0=dq2,
                    op1=nl.add,
                    operand1=rs_in[0:_M8_P, jb * 512 : (jb + 1) * 512],
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y, r_out


    @nki.jit
    def mlp8_bwd(dy, r, w1, w2, scales):
        """FP8 dgrad of y = resid + relu(x W1^T)^2 W2^T: returns dx [M,C] and dh [M,H] (bf16).

        da = dy W2 and dx = dh W1 use W1/W2 in natural layout (no weight transposes); dy and
        dh = 2 r da get exact per-token scales before their TensorE transposes. Weight
        gradients are left to the caller (they contract over tokens).
        """
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        # W2 [C, H] rows are the da contraction: [j, jb, n] = W2[jb*128+j, n]
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P : (jb + 1) * _M8_P, 0:H]
            )
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        # W1 [H, C] rows are the dx contraction: [n, nb, k] = W1[nb*128+n, k]
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P : (nb + 1) * _M8_P, 0:C]
            )
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _M8_P, 0:C])
            rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0 : m0 + _M8_P, 0:H])
            # per-token scale of dy
            ga = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            # dh = 2 r * ps * gmax/240 / sw2 = ps * (2 * gmax * sc[3]) * r
            ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=ca,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=2.0,
            )
            gsc = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpg[0:_M8_P, i, 0:_M8_P],
                        data=gsc[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
            dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2n[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=dh[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    data=ps,
                    op0=nl.multiply,
                    operand0=ca,
                    op1=nl.multiply,
                    operand1=rt[0:_M8_P, nb * 512 : (nb + 1) * 512],
                )
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0 : m0 + _M8_P, 0:H], src=dh
            )
            # per-token scale of dh
            ha = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ha, op=nl.abs, data=dh)
            hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=ha, axis=1)
            nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
            hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=hs, data=hmax)
            nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
            # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 6 * sc[1] / 240)
            cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=hmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            hsc = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
            ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tph[0:_M8_P, i, 0:_M8_P],
                        data=hsc[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=ht[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
            xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=ht[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1n[0:_M8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_M8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps2, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _M8_P, 0:C], src=xs)
        return dx, dh_out


    @nki.jit
    def mlp8_bwd_lean(dy, r, w1, w2, scales):
        """mlp8_bwd with fewer live SBUF tiles per row block (same instructions, same results).

        |dy| is staged in the dx output tile, dy is scaled in place, and |dh| is staged in the
        scaled-dh tile, removing three [128, C|H] tiles (15 KB per partition at width 1536) so two
        row blocks can be resident next to the ~110 KB of FP8 weights.
        FP8 dgrad of y = resid + relu(x W1^T)^2 W2^T: returns dx [M,C] and dh [M,H] (bf16).

        da = dy W2 and dx = dh W1 use W1/W2 in natural layout (no weight transposes); dy and
        dh = 2 r da get exact per-token scales before their TensorE transposes. Weight
        gradients are left to the caller (they contract over tokens).
        """
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        # W2 [C, H] rows are the da contraction: [j, jb, n] = W2[jb*128+j, n]
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P : (jb + 1) * _M8_P, 0:H]
            )
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        # W1 [H, C] rows are the dx contraction: [n, nb, k] = W1[nb*128+n, k]
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P : (nb + 1) * _M8_P, 0:C]
            )
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _M8_P, 0:C])
            rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0 : m0 + _M8_P, 0:H])
            # per-token scale of dy (|dy| staged in the dx output tile, which is written last)
            xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=xs, op=nl.abs, data=g)
            gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=xs, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            # dh = 2 r * ps * gmax/240 / sw2 = ps * (2 * gmax * sc[3]) * r
            ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=ca,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=2.0,
            )
            gsc = g
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpg[0:_M8_P, i, 0:_M8_P],
                        data=gsc[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
            dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w2n[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.scalar_tensor_tensor(
                    dst=dh[0:_M8_P, nb * 512 : (nb + 1) * 512],
                    data=ps,
                    op0=nl.multiply,
                    operand0=ca,
                    op1=nl.multiply,
                    operand1=rt[0:_M8_P, nb * 512 : (nb + 1) * 512],
                )
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0 : m0 + _M8_P, 0:H], src=dh
            )
            # per-token scale of dh (|dh| staged in the scaled-dh tile, overwritten below)
            hsc = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=hsc, op=nl.abs, data=dh)
            hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=hsc, axis=1)
            nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
            hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=hs, data=hmax)
            nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
            # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 6 * sc[1] / 240)
            cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=hmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
            ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tph[0:_M8_P, i, 0:_M8_P],
                        data=hsc[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=ht[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
            for kb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(
                        dst=ps2,
                        stationary=ht[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                        moving=w1n[0:_M8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_M8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps2, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _M8_P, 0:C], src=xs)
        return dx, dh_out


    # (spdB) R119_SPDB_SREUSE copies of the four FP8 MLP kernels (see patch_spdB.py)
    @nki.jit
    def mlp8_fwd_sr(x, resid, w1, w2, scales):
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            # (spdB) R119_SPDB_SREUSE: _SPDB_SR_G banks per stationary load, each bank in the same s order
            for n0 in range(0, H // 512, _SPDB_SR_G):
                gn = min(_SPDB_SR_G, H // 512 - n0)
                ps = nl.ndarray((_M8_P, _SPDB_SR_G, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    for i in range(gn):
                        nisa.nc_matmul(
                            dst=ps[0:_M8_P, i, 0:512],
                            stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                            moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, (n0 + i) * 512 : (n0 + i + 1) * 512],
                            perf_mode=nisa.matmul_perf_mode.double_row,
                            accumulate=s > 0,
                        )
                for i in range(gn):
                    nisa.activation(
                        dst=r[0:_M8_P, (n0 + i) * 512 : (n0 + i + 1) * 512],
                        op=nl.relu,
                        data=ps[0:_M8_P, i, 0:512],
                        scale=sc[0:_M8_P, 1:2],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            # (spdB) R119_SPDB_SREUSE: _SPDB_SR_G banks per stationary load, each bank in the same s order
            for j0 in range(0, C // 512, _SPDB_SR_G):
                gj = min(_SPDB_SR_G, C // 512 - j0)
                ps2 = nl.ndarray((_M8_P, _SPDB_SR_G, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    for i in range(gj):
                        nisa.nc_matmul(
                            dst=ps2[0:_M8_P, i, 0:512],
                            stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                            moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, (j0 + i) * 512 : (j0 + i + 1) * 512],
                            perf_mode=nisa.matmul_perf_mode.double_row,
                            accumulate=s > 0,
                        )
                for i in range(gj):
                    nisa.scalar_tensor_tensor(
                        dst=ys[0:_M8_P, (j0 + i) * 512 : (j0 + i + 1) * 512],
                        data=ps2[0:_M8_P, i, 0:512],
                        op0=nl.multiply,
                        operand0=dq2,
                        op1=nl.add,
                        operand1=rs_in[0:_M8_P, (j0 + i) * 512 : (j0 + i + 1) * 512],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y, r_out


    @nki.jit
    def mlp8_fwd_y_sr(x, resid, w1, w2, scales):
        """mlp8_fwd without the r store (same instructions otherwise, same y): with
        MLP_RECOMPUTE_HIDDEN the backward rebuilds r with mlp8_hidden, so r never leaves SBUF."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
            )
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            # (spdB) R119_SPDB_SREUSE: _SPDB_SR_G banks per stationary load, each bank in the same s order
            for n0 in range(0, H // 512, _SPDB_SR_G):
                gn = min(_SPDB_SR_G, H // 512 - n0)
                ps = nl.ndarray((_M8_P, _SPDB_SR_G, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    for i in range(gn):
                        nisa.nc_matmul(
                            dst=ps[0:_M8_P, i, 0:512],
                            stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                            moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, (n0 + i) * 512 : (n0 + i + 1) * 512],
                            perf_mode=nisa.matmul_perf_mode.double_row,
                            accumulate=s > 0,
                        )
                for i in range(gn):
                    nisa.activation(
                        dst=r[0:_M8_P, (n0 + i) * 512 : (n0 + i + 1) * 512],
                        op=nl.relu,
                        data=ps[0:_M8_P, i, 0:512],
                        scale=sc[0:_M8_P, 1:2],
                    )
            # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
            )
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=dq2,
                data=rmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=rmax,
            )
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tpa[0:_M8_P, i, 0:_M8_P],
                        data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            # GEMM2 + dequant + residual
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            # (spdB) R119_SPDB_SREUSE: _SPDB_SR_G banks per stationary load, each bank in the same s order
            for j0 in range(0, C // 512, _SPDB_SR_G):
                gj = min(_SPDB_SR_G, C // 512 - j0)
                ps2 = nl.ndarray((_M8_P, _SPDB_SR_G, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    for i in range(gj):
                        nisa.nc_matmul(
                            dst=ps2[0:_M8_P, i, 0:512],
                            stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                            moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, (j0 + i) * 512 : (j0 + i + 1) * 512],
                            perf_mode=nisa.matmul_perf_mode.double_row,
                            accumulate=s > 0,
                        )
                for i in range(gj):
                    nisa.scalar_tensor_tensor(
                        dst=ys[0:_M8_P, (j0 + i) * 512 : (j0 + i + 1) * 512],
                        data=ps2[0:_M8_P, i, 0:512],
                        op0=nl.multiply,
                        operand0=dq2,
                        op1=nl.add,
                        operand1=rs_in[0:_M8_P, (j0 + i) * 512 : (j0 + i + 1) * 512],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)
        return y


    @nki.jit
    def mlp8_hidden_sr(x, w1, scales):
        """r = relu(x W1^T) [M, H] bf16 exactly as mlp8_fwd computes and stores it (same W1 prep, x^T,
        GEMM1 and relu epilogue): recomputes the MLP hidden activation in the backward instead of
        keeping it for every layer (2.87 GB at device batch 16, width 1536, 19 blocks)."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
            # x^T in fp8
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            # (spdB) R119_SPDB_SREUSE: _SPDB_SR_G banks per stationary load, each bank in the same s order
            for n0 in range(0, H // 512, _SPDB_SR_G):
                gn = min(_SPDB_SR_G, H // 512 - n0)
                ps = nl.ndarray((_M8_P, _SPDB_SR_G, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    for i in range(gn):
                        nisa.nc_matmul(
                            dst=ps[0:_M8_P, i, 0:512],
                            stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                            moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, (n0 + i) * 512 : (n0 + i + 1) * 512],
                            perf_mode=nisa.matmul_perf_mode.double_row,
                            accumulate=s > 0,
                        )
                for i in range(gn):
                    nisa.activation(
                        dst=r[0:_M8_P, (n0 + i) * 512 : (n0 + i + 1) * 512],
                        op=nl.relu,
                        data=ps[0:_M8_P, i, 0:512],
                        scale=sc[0:_M8_P, 1:2],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
        return r_out


    @nki.jit
    def mlp8_bwd_lean_sr(dy, r, w1, w2, scales):
        """mlp8_bwd with fewer live SBUF tiles per row block (same instructions, same results).

        |dy| is staged in the dx output tile, dy is scaled in place, and |dh| is staged in the
        scaled-dh tile, removing three [128, C|H] tiles (15 KB per partition at width 1536) so two
        row blocks can be resident next to the ~110 KB of FP8 weights.
        FP8 dgrad of y = resid + relu(x W1^T)^2 W2^T: returns dx [M,C] and dh [M,H] (bf16).

        da = dy W2 and dx = dh W1 use W1/W2 in natural layout (no weight transposes); dy and
        dh = 2 r da get exact per-token scales before their TensorE transposes. Weight
        gradients are left to the caller (they contract over tokens).
        """
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        # W2 [C, H] rows are the da contraction: [j, jb, n] = W2[jb*128+j, n]
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P : (jb + 1) * _M8_P, 0:H]
            )
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        # W1 [H, C] rows are the dx contraction: [n, nb, k] = W1[nb*128+n, k]
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P : (nb + 1) * _M8_P, 0:C]
            )
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])

        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _M8_P, 0:C])
            rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0 : m0 + _M8_P, 0:H])
            # per-token scale of dy (|dy| staged in the dx output tile, which is written last)
            xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=xs, op=nl.abs, data=g)
            gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=xs, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            # dh = 2 r * ps * gmax/240 / sw2 = ps * (2 * gmax * sc[3]) * r
            ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=ca,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 3:4],
                op1=nl.multiply,
                operand1=2.0,
            )
            gsc = g
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpg[0:_M8_P, i, 0:_M8_P],
                        data=gsc[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
            dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            # (spdB) R119_SPDB_SREUSE: _SPDB_SR_G banks per stationary load, each bank in the same s order
            for n0 in range(0, H // 512, _SPDB_SR_G):
                gn = min(_SPDB_SR_G, H // 512 - n0)
                ps = nl.ndarray((_M8_P, _SPDB_SR_G, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    for i in range(gn):
                        nisa.nc_matmul(
                            dst=ps[0:_M8_P, i, 0:512],
                            stationary=gt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                            moving=w2n[0:_M8_P, 2 * s : 2 * s + 2, (n0 + i) * 512 : (n0 + i + 1) * 512],
                            perf_mode=nisa.matmul_perf_mode.double_row,
                            accumulate=s > 0,
                        )
                for i in range(gn):
                    nisa.scalar_tensor_tensor(
                        dst=dh[0:_M8_P, (n0 + i) * 512 : (n0 + i + 1) * 512],
                        data=ps[0:_M8_P, i, 0:512],
                        op0=nl.multiply,
                        operand0=ca,
                        op1=nl.multiply,
                        operand1=rt[0:_M8_P, (n0 + i) * 512 : (n0 + i + 1) * 512],
                    )
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0 : m0 + _M8_P, 0:H], src=dh
            )
            # per-token scale of dh (|dh| staged in the scaled-dh tile, overwritten below)
            hsc = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=hsc, op=nl.abs, data=dh)
            hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=hsc, axis=1)
            nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
            hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=hs, data=hmax)
            nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
            # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 6 * sc[1] / 240)
            cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=hmax,
                op0=nl.multiply,
                operand0=sc[0:_M8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
            ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tph[0:_M8_P, i, 0:_M8_P],
                        data=hsc[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=ht[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
            # (spdB) R119_SPDB_SREUSE: _SPDB_SR_G banks per stationary load, each bank in the same s order
            for k0 in range(0, C // 512, _SPDB_SR_G):
                gk = min(_SPDB_SR_G, C // 512 - k0)
                ps2 = nl.ndarray((_M8_P, _SPDB_SR_G, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    for i in range(gk):
                        nisa.nc_matmul(
                            dst=ps2[0:_M8_P, i, 0:512],
                            stationary=ht[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                            moving=w1n[0:_M8_P, 2 * s : 2 * s + 2, (k0 + i) * 512 : (k0 + i + 1) * 512],
                            perf_mode=nisa.matmul_perf_mode.double_row,
                            accumulate=s > 0,
                        )
                for i in range(gk):
                    nisa.activation(
                        dst=xs[0:_M8_P, (k0 + i) * 512 : (k0 + i + 1) * 512], op=nl.copy,
                        data=ps2[0:_M8_P, i, 0:512], scale=cx
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _M8_P, 0:C], src=xs)
        return dx, dh_out


    # (spdB) R119_SPDB_SREUSE: PSUM banks per stationary load in the *_sr MLP kernels (set in the switch block)
    _SPDB_SR_G = 1

    # (spdB) R119_SPDB_WSUM: the weight-gradient row-block partials (bf16 [R, K], R a multiple of 128 * programs) summed
    # in fp32 in _fp8_mlp_bwd's order and written into `out` (fp32 [R, K], the packed Muon gradient view); returns a
    # [1, 1] marker. Each program owns R / programs rows, 128 rows per tile, VectorE fp32 adds.
    def _spdb_wsum_rows(parts, out):
        R, K = out.shape
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = R // npr
        for t in nl.affine_range(per // 128):
            r0 = pid * per + t * 128
            tiles = []
            for p in parts:
                pt = nl.ndarray((128, K), dtype=p.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=pt, src=p[r0 : r0 + 128, 0:K])
                tiles.append(pt)
            acc = nl.ndarray((128, K), dtype=nl.float32, buffer=nl.sbuf)
            if len(tiles) == 1:
                nisa.tensor_copy(dst=acc, src=tiles[0])
            else:
                nisa.tensor_tensor(dst=acc, data1=tiles[0], data2=tiles[1], op=nl.add)
                for q in range(2, len(tiles)):
                    nisa.tensor_tensor(dst=acc, data1=acc, data2=tiles[q], op=nl.add)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=out[r0 : r0 + 128, 0:K], src=acc)

    def _spdb_wsum_done():
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done

    @nki.jit
    def spdb_wsum1_into(p0, out):
        """(spdB) out = fp32(p0), written in place."""
        _spdb_wsum_rows([p0], out)
        return _spdb_wsum_done()

    @nki.jit
    def spdb_wsum2_into(p0, p1, out):
        """(spdB) out = fp32(p0) + fp32(p1), written in place."""
        _spdb_wsum_rows([p0, p1], out)
        return _spdb_wsum_done()

    @nki.jit
    def spdb_wsum4_into(p0, p1, p2, p3, out):
        """(spdB) out = ((fp32(p0) + p1) + p2) + p3 in fp32, written in place."""
        _spdb_wsum_rows([p0, p1, p2, p3], out)
        return _spdb_wsum_done()



def _fp8_mlp_prep(w1: torch.Tensor, w2: torch.Tensor):
    a, b = w1.to(torch.bfloat16), w2.to(torch.bfloat16)
    s1 = 240.0 / a.float().abs().amax().clamp_min(1e-30)
    s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
    return a, b, torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float()


# Rows per weight-gradient GEMM: at 16,384 rows (device batch 16) the single compiled GEMM pair ran at
# 4.74 ms per call against 2 x 1.84 ms for two 8,192-row calls (42 capture-07), so the rows are
# contracted in 8,192-row blocks whose fp32 partial products are summed.
WGRAD_ROW_BLOCK = 8192


def _fp8_mlp_bwd(dy, x, r, dh):
    """bf16 weight gradients of the MLP given dh = 2 r (dy W2) from the FP8 dgrad kernel."""
    rows = dy.shape[0]
    if rows <= WGRAD_ROW_BLOCK or rows % WGRAD_ROW_BLOCK:
        return (dh.t() @ x).float(), (dy.t() @ (r * r)).float()
    dw1 = dw2 = None
    for i in range(0, rows, WGRAD_ROW_BLOCK):
        j = i + WGRAD_ROW_BLOCK
        p1 = (dh[i:j].t() @ x[i:j]).float()
        p2 = (dy[i:j].t() @ (r[i:j] * r[i:j])).float()
        dw1 = p1 if dw1 is None else dw1 + p1
        dw2 = p2 if dw2 is None else dw2 + p2
    return dw1, dw2


def _fp8_mlp_bwd_parts(dy, x, r, dh):
    """(spdB) _fp8_mlp_bwd's bf16 row-block partial products of dW1 and dW2, unsummed (same matmuls, same blocks)."""
    rows = dy.shape[0]
    if rows <= WGRAD_ROW_BLOCK or rows % WGRAD_ROW_BLOCK:
        return [dh.t() @ x], [dy.t() @ (r * r)]
    p1s, p2s = [], []
    for i in range(0, rows, WGRAD_ROW_BLOCK):
        j = i + WGRAD_ROW_BLOCK
        p1s.append(dh[i:j].t() @ x[i:j])
        p2s.append(dy[i:j].t() @ (r[i:j] * r[i:j]))
    return p1s, p2s


_COMPILED_FP8_BWD_PARTS = None


def spdb_wsum_into(parts, out) -> None:
    """(spdB) out (fp32 packed view) = the fp32 sum of the bf16 partials, in _fp8_mlp_bwd's order (one NKI kernel)."""
    if len(parts) == 1:
        spdb_wsum1_into[2](parts[0], out)
    elif len(parts) == 2:
        spdb_wsum2_into[2](parts[0], parts[1], out)
    else:
        spdb_wsum4_into[2](parts[0], parts[1], parts[2], parts[3], out)


def spdb_mlp_wgrad(g, x, r, dh, w1, w2):
    """(spdB) the MLP weight gradients to return for (w1, w2). R119_SPDB_WSUM with both direct views and 1, 2 or 4 row
    blocks: the parts island + spdb_wsum*_into write the packed views (returns None, None); otherwise spd2's path."""
    v1, v2 = _DIRECT_GRAD.get(id(w1)), _DIRECT_GRAD.get(id(w2))
    rows = g.shape[0]
    nparts = 1 if rows <= WGRAD_ROW_BLOCK or rows % WGRAD_ROW_BLOCK else rows // WGRAD_ROW_BLOCK
    if (SPDB_WSUM and v1 is not None and v2 is not None and nparts in (1, 2, 4) and v1.is_contiguous()
            and v2.is_contiguous() and v1.dtype == torch.float32 and v2.dtype == torch.float32):
        p1s, p2s = _COMPILED_FP8_BWD_PARTS(g, x, r, dh)
        spdb_wsum_into(p1s, v1)
        spdb_wsum_into(p2s, v2)
        _DIRECT_WRITTEN.add(id(w1))
        _DIRECT_WRITTEN.add(id(w2))
        return None, None
    dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
    return _wgrad_out(w1, dw1), _wgrad_out(w2, dw2)


_COMPILED_FP8_PREP = None
_COMPILED_FP8_BWD = None
# (spd1) ids of the c_fc weights whose block keeps r (R119_SPD1_KEEP_R); filled by install_compiled_islands.
_KEEP_R_IDS: set = set()


def spd1_keep_r_ids(blocks) -> set:
    """(spd1) c_fc weight ids of the first R119_SPD1_KEEP_R blocks ("all": every block; "0"/unset: none)."""
    n = len(blocks) if SPD1_KEEP_R == "all" else int(SPD1_KEEP_R or "0")
    if n < 0:
        raise ValueError(f"(spd1) R119_SPD1_KEEP_R={SPD1_KEEP_R}")
    return {id(b.mlp.c_fc.weight) for b in list(blocks)[:n]}
# FP8 weight preps for every layer, refreshed once per training forward (weights only change
# at the optimizer step): one compiled launch instead of two per layer. Keyed by parameter id.
_FP8_PREP_CACHE: dict = {}
_COMPILED_FP8_PREP_ALL = None


def _fp8_prep_all(qkv_ws, fc_ws, proj_ws, attn_proj_ws):
    """Same arithmetic as `_fp8_lin_prep` / `_fp8_mlp_prep`, for all layers in one graph, plus the bf16
    attention out-projection weights read by the fused projection kernels."""
    return ([_fp8_lin_prep(w) for w in qkv_ws], [_fp8_mlp_prep(a, b) for a, b in zip(fc_ws, proj_ws)],
            [w.to(torch.bfloat16) for w in attn_proj_ws])


@torch.no_grad()
def refresh_fp8_preps(blocks) -> None:
    """Recompute the cached FP8 weight copies/scales for the current weights."""
    if _COMPILED_FP8_PREP_ALL is None:
        return
    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj)
    _FP8_PREP_CACHE.clear()
    for w, out in zip(attn_proj, attn_bf16):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(qkv, lin):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(fc, mlp):
        _FP8_PREP_CACHE[id(w)] = out


class _Fp8Mlp(torch.autograd.Function):
    """resid + MLP(x) with the NKI FP8 forward; x, resid [N, C] bf16, weights fp32 masters."""

    @staticmethod
    def forward(ctx, x, resid, w1, w2):
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, w2b, sc = cached if cached is not None else _COMPILED_FP8_PREP(w1, w2)
        ctx.recompute = MLP_RECOMPUTE_HIDDEN and id(w1) not in _KEEP_R_IDS   # (spd1) R119_SPD1_KEEP_R
        if ctx.recompute:
            y = mlp8_fwd_y[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, w1b, w2b, sc)
        else:
            y, r = mlp8_fwd[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, r, w1b, w2b, sc)
        ctx.w1, ctx.w2 = w1, w2
        return y

    @staticmethod
    def backward(ctx, dy):
        if ctx.recompute:
            x, w1b, w2b, sc = ctx.saved_tensors
            r = mlp8_hidden[2](x, w1b, sc)
        else:
            x, r, w1b, w2b, sc = ctx.saved_tensors
        g = dy.contiguous()
        dx, dh = mlp8_bwd_lean[2](g, r, w1b, w2b, sc)
        if SPDB_WSUM:   # (spdB) partials summed straight into the packed views
            gw1, gw2 = spdb_mlp_wgrad(g, x, r, dh, ctx.w1, ctx.w2)
            return dx, dy, gw1, gw2
        gw1, gw2 = spdc_mlp_wgrad(ctx.w1, ctx.w2, g, x, r, dh)   # (spdC) R119_SPDC_WGRAD_INTO
        return dx, dy, gw1, gw2


# FP8 QKV projection forward (training only): its input is the RMS-normed residual, so the
# same static x6 scale applies; output stays in natural layout for the QKV-RoPE-norm kernel,
# so only the cheap x transposes are needed. Backward stays bf16.
if _NKI_AVAILABLE:

    _L8_P = 128
    _L8_X_SCALE = 6.0
    _L8_F8 = nl.float8_e4m3

    @nki.jit
    def lin8_fwd(x, w, scales):
        M, K = x.shape
        N = w.shape[0]
        KB = K // _L8_P
        NT = N // _L8_P
        y = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_L8_P, i, 0:_L8_P],
                        data=wn[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=wt[0:_L8_P, g0 : g0 + m, nt * _L8_P : (nt + 1) * _L8_P],
                    op=nl.copy,
                    data=tp[0:_L8_P, 0:m, 0:_L8_P],
                    scale=sc[0:_L8_P, 0:1],
                )
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _L8_P, 0:K])
            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_L8_P, i, 0:_L8_P],
                        data=xs[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_L8_P, g0 : g0 + m, 0:_L8_P], op=nl.copy,
                                data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
            ys = nl.ndarray((_L8_P, N), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(N // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wt[0:_L8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                if nb % 2 == 0:
                    nisa.activation(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        op=nl.copy,
                        data=ps,
                        scale=sc[0:_L8_P, 1:2],
                    )
                else:
                    nisa.tensor_scalar(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        data=ps,
                        op0=nl.multiply,
                        operand0=sc[0:_L8_P, 1:2],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _L8_P, 0:N], src=ys)
        return y


    @nki.jit
    def lin8_bwd(dy, w, scales):
        """FP8 dgrad dx = dy W for dy [M,N] bf16, W [N,K]: per-token dy scale, W in natural layout."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _fp8_lin_prep(w: torch.Tensor):
    wb = w.to(torch.bfloat16)
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return wb, torch.stack([s, 1.0 / (6.0 * s)]).float()


def _fp8_lin_bwd(dy, x):
    return (dy.t() @ x).float()


_COMPILED_LIN8_PREP = None
_COMPILED_LIN8_BWD = None


class _Fp8Linear(torch.autograd.Function):
    """x W^T for RMS-normed x [N, K] bf16 with the NKI FP8 forward; W is the fp32 master."""

    @staticmethod
    def forward(ctx, x, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        ctx.save_for_backward(x, wb, sc)
        return lin8_fwd[2](x, wb, sc)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc = ctx.saved_tensors
        g = dy.contiguous()
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x)


# Value-embedding mix fused into the FP8 QKV kernels (training only; scoring uses _mix_v).
if _NKI_AVAILABLE:

    @nki.jit
    def lin8_bwd_v(dy, w, scales):
        """[max|x| as max(rowmax(x), -rowmin(x)) on VectorE instead of a ScalarE abs pass: same value, bitwise.] FP8 dgrad dx = dy W for dy [M,N] bf16, W [N,K]: per-token dy scale, W in natural layout."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=g, axis=1)
            gmax_neg = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax_neg, op=nl.minimum, data=g, axis=1, negate=True)
            nisa.tensor_tensor(dst=gmax, data1=gmax, data2=gmax_neg, op=nl.maximum)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _fp8_lin_prep(w: torch.Tensor):
    wb = w.to(torch.bfloat16)
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return wb, torch.stack([s, 1.0 / (6.0 * s)]).float()


def _fp8_lin_bwd(dy, x):
    return (dy.t() @ x).float()


_COMPILED_LIN8_PREP = None
_COMPILED_LIN8_BWD = None


class _Fp8Linear(torch.autograd.Function):
    """x W^T for RMS-normed x [N, K] bf16 with the NKI FP8 forward; W is the fp32 master."""

    @staticmethod
    def forward(ctx, x, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        ctx.save_for_backward(x, wb, sc)
        return lin8_fwd[2](x, wb, sc)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc = ctx.saved_tensors
        g = dy.contiguous()
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x)


# Value-embedding mix fused into the FP8 QKV kernels (training only; scoring uses _mix_v).
if _NKI_AVAILABLE:

    @nki.jit
    def lin8ve_fwd(x, w, scales, ve, lam):
        """lin8_fwd with the value-embedding mix fused: columns [2N/3, N) become lam0 * v + lam1 * ve."""
        M, K = x.shape
        N = w.shape[0]
        KB = K // _L8_P
        NT = N // _L8_P
        y = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1]
        )
        V0 = 2 * (N // 3)
        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_L8_P, i, 0:_L8_P],
                        data=wn[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=wt[0:_L8_P, g0 : g0 + m, nt * _L8_P : (nt + 1) * _L8_P],
                    op=nl.copy,
                    data=tp[0:_L8_P, 0:m, 0:_L8_P],
                    scale=sc[0:_L8_P, 0:1],
                )
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _L8_P, 0:K])
            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tpx[0:_L8_P, i, 0:_L8_P],
                        data=xs[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_L8_P, g0 : g0 + m, 0:_L8_P], op=nl.copy,
                                data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
            vs = nl.ndarray((_L8_P, N - V0), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=vs, src=ve[m0 : m0 + _L8_P, 0 : N - V0]
            )
            ys = nl.ndarray((_L8_P, N), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(N // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=xt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wt[0:_L8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                if nb * 512 >= V0:
                    j0 = nb * 512 - V0
                    nisa.activation(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        op=nl.copy,
                        data=ps,
                        scale=cv,
                    )
                    nisa.scalar_tensor_tensor(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        data=vs[0:_L8_P, j0 : j0 + 512],
                        op0=nl.multiply,
                        operand0=lm[0:_L8_P, 1:2],
                        op1=nl.add,
                        operand1=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                    )
                elif nb % 2 == 0:
                    nisa.activation(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        op=nl.copy,
                        data=ps,
                        scale=sc[0:_L8_P, 1:2],
                    )
                else:
                    nisa.tensor_scalar(
                        dst=ys[0:_L8_P, nb * 512 : (nb + 1) * 512],
                        data=ps,
                        op0=nl.multiply,
                        operand0=sc[0:_L8_P, 1:2],
                    )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _L8_P, 0:N], src=ys)
        return y


    @nki.jit
    def lin8ve_bwd(dy, w, scales, lam):
        """lin8_bwd for the fused value-embedding QKV: the v columns of dy are scaled by lam0 first."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * (N // 3)
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            nisa.activation(
                dst=g[0:_L8_P, V0:N], op=nl.copy, data=g[0:_L8_P, V0:N], scale=lm[0:_L8_P, 0:1]
            )
            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _ve_qkv_wgrad(dy, x, ve, lam, wb):
    """dW (v rows scaled by lam0), dve and dlam for qkv = [q, k, lam0 * x Wv^T + lam1 * ve]."""
    c = x.shape[1]
    dw = (dy.t() @ x).float()
    dwv = dw[2 * c :]
    dlam = torch.stack([(dwv * wb[2 * c :].float()).sum(), (dy[:, 2 * c :].float() * ve.float()).sum()])
    dw = torch.cat((dw[: 2 * c], dwv * lam[0]), dim=0)
    return dw, dy[:, 2 * c :] * lam[1].to(dy.dtype), dlam


_COMPILED_VEQKV_WGRAD = None


class _Fp8QkvVe(torch.autograd.Function):
    """[q, k, lam0 * v + lam1 * ve] from the NKI FP8 QKV forward with the mix in its epilogue."""

    @staticmethod
    def forward(ctx, x, w, ve, lam):
        wb, sc = _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous()
        ctx.save_for_backward(x, wb, sc, ve, lam32)
        return lin8ve_fwd[2](x, wb, sc, ve, lam32)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc, ve, lam32 = ctx.saved_tensors
        g = dy.contiguous()
        dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
        dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
        return dx, dw, dve, dlam



# Fused FP8 QKV projection + value-embedding mix + RoPE + QK RMSNorm (training only).
# One 512-token unit per iteration: partition p holds tokens 4p..4p+3 of the unit, so every
# head-major store is a 1 KB contiguous run per partition. The GEMM epilogue evicts PSUM to a
# bf16 [128, 4 * 3C] tile (identical rounding to lin8(ve)_fwd), then the v4 RoPE/norm math runs
# on that tile on VectorE -- the engine lin8_fwd leaves idle -- instead of in a second kernel.
if _NKI_AVAILABLE:

    _QR_G = 2   # 4 at width 1024; 2 is 11-12% faster at 1536 and bitwise equal (support/check_qrg.py)
    _QR_SIN_ENGINE_FWD = nisa.unknown_engine  # GpSimd ICEs on the broadcast table APs (NCC_IB INTERNAL_ERROR)
    _QR_SIN_ENGINE_BWD = nisa.unknown_engine
    _QR_FWD_SCALARE_HEADS = 4   # last n q|k heads: final rstd scale on ScalarE (VectorE is the fwd bottleneck)


    def _qr_rope_bf16(src, src_ps, src_hs, src_off, dst, NH, cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype,
                      sin_engine):
        """_qkv4__rope_bf16 for one slot (S=1), with the two sin half-products on `sin_engine`."""
        D = _qkv4_HEAD_DIM
        F = NH * D
        prod = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, F, F, 1, D, NH, 0, D),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, D),
                           data2=_qkv4__v(cos_sb, tf, D, 1, 0, NH, tab_off, D), op=nl.multiply)
        sin_lo, sin_hi = (tab_off + _qkv4_HALF, tab_off) if inverse else (tab_off, tab_off + _qkv4_HALF)
        tmp = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, 0, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_lo, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, _qkv4_HALF, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_hi, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)

    @nki.jit
    def lin8ve_bwd_v(dy, w, scales, lam):
        """[max|x| as max(rowmax(x), -rowmin(x)) on VectorE instead of a ScalarE abs pass: same value, bitwise.] lin8_bwd for the fused value-embedding QKV: the v columns of dy are scaled by lam0 first."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * (N // 3)
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
            nisa.activation(
                dst=g[0:_L8_P, V0:N], op=nl.copy, data=g[0:_L8_P, V0:N], scale=lm[0:_L8_P, 0:1]
            )
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=g, axis=1)
            gmax_neg = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax_neg, op=nl.minimum, data=g, axis=1, negate=True)
            nisa.tensor_tensor(dst=gmax, data1=gmax, data2=gmax_neg, op=nl.maximum)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cx,
                data=gmax,
                op0=nl.multiply,
                operand0=sc[0:_L8_P, 1:2],
                op1=nl.multiply,
                operand1=6.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
                )
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)
        return dx


def _ve_qkv_wgrad(dy, x, ve, lam, wb):
    """dW (v rows scaled by lam0), dve and dlam for qkv = [q, k, lam0 * x Wv^T + lam1 * ve]."""
    c = x.shape[1]
    dw = (dy.t() @ x).float()
    dwv = dw[2 * c :]
    dlam = torch.stack([(dwv * wb[2 * c :].float()).sum(), (dy[:, 2 * c :].float() * ve.float()).sum()])
    dw = torch.cat((dw[: 2 * c], dwv * lam[0]), dim=0)
    return dw, dy[:, 2 * c :] * lam[1].to(dy.dtype), dlam


_COMPILED_VEQKV_WGRAD = None


class _Fp8QkvVe(torch.autograd.Function):
    """[q, k, lam0 * v + lam1 * ve] from the NKI FP8 QKV forward with the mix in its epilogue."""

    @staticmethod
    def forward(ctx, x, w, ve, lam):
        wb, sc = _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous()
        ctx.save_for_backward(x, wb, sc, ve, lam32)
        return lin8ve_fwd[2](x, wb, sc, ve, lam32)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc, ve, lam32 = ctx.saved_tensors
        g = dy.contiguous()
        dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
        dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
        return dx, dw, dve, dlam



# Fused FP8 QKV projection + value-embedding mix + RoPE + QK RMSNorm (training only).
# One 512-token unit per iteration: partition p holds tokens 4p..4p+3 of the unit, so every
# head-major store is a 1 KB contiguous run per partition. The GEMM epilogue evicts PSUM to a
# bf16 [128, 4 * 3C] tile (identical rounding to lin8(ve)_fwd), then the v4 RoPE/norm math runs
# on that tile on VectorE -- the engine lin8_fwd leaves idle -- instead of in a second kernel.
if _NKI_AVAILABLE:

    _QR_G = 2   # 4 at width 1024; 2 is 11-12% faster at 1536 and bitwise equal (support/check_qrg.py)
    _QR_SIN_ENGINE_FWD = nisa.unknown_engine  # GpSimd ICEs on the broadcast table APs (NCC_IB INTERNAL_ERROR)
    _QR_SIN_ENGINE_BWD = nisa.unknown_engine
    _QR_FWD_SCALARE_HEADS = 4   # last n q|k heads: final rstd scale on ScalarE (VectorE is the fwd bottleneck)


    def _qr_rope_bf16(src, src_ps, src_hs, src_off, dst, NH, cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype,
                      sin_engine):
        """_qkv4__rope_bf16 for one slot (S=1), with the two sin half-products on `sin_engine`."""
        D = _qkv4_HEAD_DIM
        F = NH * D
        prod = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, F, F, 1, D, NH, 0, D),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, D),
                           data2=_qkv4__v(cos_sb, tf, D, 1, 0, NH, tab_off, D), op=nl.multiply)
        sin_lo, sin_hi = (tab_off + _qkv4_HALF, tab_off) if inverse else (tab_off, tab_off + _qkv4_HALF)
        tmp = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, 0, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_lo, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, _qkv4_HALF, _qkv4_HALF),
                           data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, _qkv4_HALF),
                           data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_hi, _qkv4_HALF), op=nl.multiply,
                           engine=sin_engine)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)

    @nki.jit
    def lin8rope_fwd(x, w, scales, cos, sin, ve, lam):
        """q, k, v [B, H, T, 128] and rstd [N, 2H] from h [N, C] (RMS-normed), W [3C, C].

        ve/lam may be None (no value-embedding mix). cos/sin: bf16 [T, 128].
        """
        M, K = x.shape
        N3 = w.shape[0]
        C = N3 // 3
        D = _qkv4_HEAD_DIM
        H = C // D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        T = cos.shape[0]
        B = M // T
        n_blk = T // (_L8_P * G)
        KB = K // _L8_P
        NT = N3 // _L8_P
        has_ve = ve != None  # noqa: E711
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")
        _qkv4_kernel_assert(M % T == 0, f"M={M} must be a multiple of T={T}")
        _qkv4_kernel_assert(N3 % 512 == 0 and C % D == 0, "unsupported width")

        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],
                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,
                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                head_off = b * H * T * D + blk * _L8_P * GD
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)       # (j, k)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4,
                              src=x.ap(pattern=[[G * K, _L8_P], [1, G * K]], offset=row0 * K))
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4,
                                  src=ve.ap(pattern=[[G * C, _L8_P], [1, G * C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)
                for j in range(G):
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],
                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],
                                              engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,
                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],
                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],
                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],
                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,
                                            scale=sc[0:_L8_P, 1:2])
                # v: (j, h, d) columns of ys straight into head-major HBM
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[GD, _L8_P], [D, G], [T * D, H], [1, D]], offset=head_off),
                              src=ys.ap(pattern=[[G * N3, _L8_P], [N3, G], [D, H], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for j in range(G):
                    tab_off = blk * GD + j * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off,
                                  inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D),
                                       data1=_qkv4__v(y, F, F, 1, D, HV, 0, D),
                                       data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH),
                                       op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy,
                                        data=y[0:_L8_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[GD, _L8_P], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[GD, _L8_P], [T * D, H], [1, GD]], offset=head_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[G * NH, _L8_P], [1, G * NH]], offset=row0 * NH),
                              src=rstd_sb)
        return q_hbm, k_hbm, v_hbm, rstd_hbm


    @nki.jit
    def ropenorm_bwd2(dq, dk, dv, q, k, cos, sin, rstd):
        """dqkv [N, 3C] token-major from dq, dk, dv and the saved post-norm q, k (all [B, H, T, 128]).

        With z = rope(x) and out = z * rstd:  dz = rstd * (dout - out * mean(dout * out)),
        dx = R^T dz.  Algebraically identical to qkv_rope_norm_bwd, without needing x.
        """
        B, H, T, D = q.shape
        C = H * D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        N = B * T
        n_blk = T // (_qkv4_P_TILE * G)
        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=q.dtype, buffer=nl.shared_hbm)
        cos_sb, tf = _qkv4__load_table(cos, T, G)
        sin_sb, _ = _qkv4__load_table(sin, T, G)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _qkv4_P_TILE * G
                head_off = b * H * T * D + blk * _qkv4_P_TILE * GD
                do_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=q.dtype, buffer=nl.sbuf)    # (h, j, d)
                o_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=q.dtype, buffer=nl.sbuf)     # (h, j, d)
                hp = [[GD, _qkv4_P_TILE], [T * D, H], [1, GD]]
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=head_off))
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_qkv4_P_TILE, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)  # token rows (j, n)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off))
                for j in range(G):
                    tab_off = blk * GD + j * D
                    # prod = dout * out (bf16), m = -mean over d (fp32)
                    prod = nl.ndarray((_qkv4_P_TILE, F), dtype=q.dtype, buffer=nl.sbuf)       # (h, d)
                    nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D),
                                       data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D),
                                       data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                    dot = nl.ndarray((_qkv4_P_TILE, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add,
                                       data=prod.ap(pattern=[[F, _qkv4_P_TILE], [D, NH], [1, D]], offset=0), axis=2)
                    negm = nl.ndarray((_qkv4_P_TILE, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D)
                    a = nl.ndarray((_qkv4_P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
                    dz = nl.ndarray((_qkv4_P_TILE, F), dtype=q.dtype, buffer=nl.sbuf)
                    for hh in range(NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        # VectorE: a = out * (-m) + dout  (fp32), one op per head
                        nisa.scalar_tensor_tensor(dst=a[0:_qkv4_P_TILE, hh * D:(hh + 1) * D],
                                                  data=o_sb[0:_qkv4_P_TILE, o0:o0 + D],
                                                  op0=nl.multiply, operand0=negm[0:_qkv4_P_TILE, hh:hh + 1],
                                                  op1=nl.add, operand1=do_sb[0:_qkv4_P_TILE, o0:o0 + D])
                        # ScalarE: dz = bf16(a * rstd)
                        nisa.activation(dst=dz[0:_qkv4_P_TILE, hh * D:(hh + 1) * D], op=nl.copy,
                                        data=a[0:_qkv4_P_TILE, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])
                    # dx = R^T dz straight into the token-major q|k columns of slot j
                    _qr_rope_bf16(dz, F, D, 0,
                                  out_sb.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [1, F]], offset=j * 3 * C),
                                  NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype,
                                  sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [1, G * 3 * C]], offset=row0 * 3 * C),
                              src=out_sb)
        return dqkv_hbm


class _Fp8QkvRope(torch.autograd.Function):
    """h [N, C] -> RoPE'd, QK-normed q, k and v [B, H, T, D] in one NKI kernel (VE mix optional)."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d):
        wb, sc = _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd = lin8rope_fwd[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.save_for_backward(x, wb, sc, *( (ve, lam32) if ve is not None else ()), q, k, rstd, cos2d, sin2d)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = ctx.saved_tensors
        if ctx.has_ve:
            x, wb, sc, ve, lam32, q, k, rstd, cos2d, sin2d = saved
        else:
            x, wb, sc, q, k, rstd, cos2d, sin2d = saved
        g = ropenorm_bwd2[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
            return dx, dw, dve, dlam, None, None
        return lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x), None, None, None, None



# ---------------------------------------------------------------------------------------------
# Partition-major (PM) attention path (training only). See ATTN_PM.
if _NKI_AVAILABLE:

    _PM_P = 128

    def _pm_load_table(tab, T):
        """[128, (T/128)*D] bf16 table tile: partition p, tile t holds position t*128 + p."""
        D = _qkv4_HEAD_DIM
        NT = T // _PM_P
        t_sb = nl.ndarray((_PM_P, NT * D), dtype=tab.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_sb, src=tab.ap(pattern=[[D, _PM_P], [_PM_P * D, NT], [1, D]], offset=0))
        return t_sb, NT * D

    @nki.jit
    def lin8rope_fwd_pm(x, w, scales, cos, sin, ve, lam):
        """lin8rope_fwd writing q, k, v in PM layout. Slot j of a 512-token unit is the natural
        128-token tile 4*blk + j (partition p = token p of the tile)."""
        M, K = x.shape
        N3 = w.shape[0]
        C = N3 // 3
        D = _qkv4_HEAD_DIM
        H = C // D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        T = cos.shape[0]
        NT = T // _PM_P
        B = M // T
        n_blk = T // (_L8_P * G)
        KB = K // _L8_P
        NTW = N3 // _L8_P
        has_ve = ve != None  # noqa: E711
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")

        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NTW):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],
                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,
                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                pm_off = b * H * T * D + blk * GD           # (b*H + h)*T*D + p*NT*D + (4*blk + j)*D
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)       # (j, k)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4,
                              src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K))
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4,
                                  src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)
                for j in range(G):
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],
                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],
                                              engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,
                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],
                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],
                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],
                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,
                                            scale=sc[0:_L8_P, 1:2])
                # v: (p, h, j, d) -> PM, 512 contiguous bytes per (partition, head)
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off),
                              src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off,
                                  inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D),
                                       data1=_qkv4__v(y, F, F, 1, D, HV, 0, D),
                                       data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH),
                                       op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy,
                                        data=y[0:_L8_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH),
                              src=rstd_sb)
        return q_hbm, k_hbm, v_hbm, rstd_hbm


    @nki.jit
    def lin8rope_gate_fwd_pm(x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc=None):
        """(93) lin8rope_fwd_pm with the Engram gate fused in: per token and memory head k, the V columns
        [64k, 64k+64) also receive g_k * 2 sigmoid(c_k cos(x_k, m_k) + d_k) * m_k, with x_k the k-th 64-column group of
        this kernel's (normed) input x and m_k the token's memory row; mem: bf16 [M, KH*64] (KH*64 <= C; (95) it may span
        several 512-column V blocks, a head never straddles two), g fp32 [KH], cd fp32 [2, KH]. Replaces the separate memgate_fwd pass and its full-width value tensor. qsrc: optional [M, C]
        gate query (its first KH*64 columns) instead of x, e.g. the raw block input as in run 92."""
        M, K = x.shape
        N3 = w.shape[0]
        C = N3 // 3
        D = _qkv4_HEAD_DIM
        H = C // D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        T = cos.shape[0]
        NT = T // _PM_P
        B = M // T
        n_blk = T // (_L8_P * G)
        KB = K // _L8_P
        NTW = N3 // _L8_P
        has_ve = ve != None  # noqa: E711
        KD = mem.shape[1]
        KH = g.shape[0]
        Dh = KD // KH
        _qkv4_kernel_assert(KD <= C and 512 % Dh == 0 and (2 * C) % 512 == 0,
                            "the gated memory must fit the V columns in whole heads per 512-column block")
        gb, cdb, eps_g = _mg_setup(g, cd, KH)
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")

        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NTW):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],
                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,
                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                pm_off = b * H * T * D + blk * GD           # (b*H + h)*T*D + p*NT*D + (4*blk + j)*D
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)       # (j, k)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4,
                              src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K))
                if qsrc != None:  # noqa: E711  (93) separate gate query: its first KD columns per token
                    qs4 = nl.ndarray((_L8_P, G * KD), dtype=qsrc.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qs4,
                                  src=qsrc.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
                ms4 = nl.ndarray((_L8_P, G * KD), dtype=mem.dtype, buffer=nl.sbuf)       # (j, memory value)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=ms4,
                              src=mem.ap(pattern=[[KD, _L8_P], [_L8_P * KD, G], [1, KD]], offset=row0 * KD))
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4,
                                  src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)
                for j in range(G):
                    # (93) Engram gate of this token tile: coef_k = g_k * 2 sigmoid(c_k cos_k + d_k)
                    gq = (qs4[0:_L8_P, j * KD:(j + 1) * KD] if qsrc != None  # noqa: E711
                          else xs4[0:_L8_P, j * K:j * K + KD])
                    _, _, _, gsig = _mg_stats(gq, ms4[0:_L8_P, j * KD:(j + 1) * KD], KH, Dh, eps_g, cdb)
                    gcoef = nl.ndarray((_L8_P, KH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=gcoef, data1=gsig, data2=gb, op=nl.multiply)
                    nisa.tensor_scalar(dst=gcoef, data=gcoef, op0=nl.multiply, operand0=2.0)
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],
                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],
                                              engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,
                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],
                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],
                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],
                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,
                                            scale=sc[0:_L8_P, 1:2])
                        vb = nb * 512 - V0
                        if 0 <= vb < KD:   # (93) the gated memory joins the V blocks it covers ((95) one or more)
                            for hh in range(vb // Dh, min(KH, (vb + 512) // Dh)):
                                cs = c0 + hh * Dh - vb
                                nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, cs:cs + Dh],
                                                          data=ms4[0:_L8_P, j * KD + hh * Dh:j * KD + (hh + 1) * Dh],
                                                          op0=nl.multiply, operand0=gcoef[0:_L8_P, hh:hh + 1],
                                                          op1=nl.add, operand1=ys[0:_L8_P, cs:cs + Dh])
                # v: (p, h, j, d) -> PM, 512 contiguous bytes per (partition, head)
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off),
                              src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off,
                                  inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D),
                                       data1=_qkv4__v(y, F, F, 1, D, HV, 0, D),
                                       data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH),
                                       op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy,
                                        data=y[0:_L8_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH),
                              src=rstd_sb)
        return q_hbm, k_hbm, v_hbm, rstd_hbm


    @nki.jit
    def mix_lin8rope_fwd_pm(x, x0, skip, s, w, scales, cos, sin, ve, lam):
        """lin8rope_fwd_pm with mix_norm_fwd as its prologue (82): per 128-row slot
        r = bf16(s0*(x [+ skip]) + s1*x0) and h = bf16(r*rstd) are formed in SBUF with mix_norm_fwd's
        instructions, then h feeds the FP8 QKV GEMM directly. Returns r, h [M, K] (h is the weight-gradient
        operand), rstd_mix [M, 1] in row order, and lin8rope_fwd_pm's q, k, v, rstd."""
        M, K = x.shape
        N3 = w.shape[0]
        C = N3 // 3
        D = _qkv4_HEAD_DIM
        H = C // D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        T = cos.shape[0]
        NT = T // _PM_P
        B = M // T
        n_blk = T // (_L8_P * G)
        KB = K // _L8_P
        NTW = N3 // _L8_P
        has_ve = ve != None  # noqa: E711
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")

        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        has_skip = skip != None  # noqa: E711
        r_hbm = nl.ndarray((M, K), dtype=x.dtype, buffer=nl.shared_hbm)
        h_hbm = nl.ndarray((M, K), dtype=x.dtype, buffer=nl.shared_hbm)
        rstdm_hbm = nl.ndarray((M, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_sb = _load_scalars(s)
        meps_sb = _eps_tile()

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NTW):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],
                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,
                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        n_slots = seq_count * n_blk * G
        msq_all = nl.ndarray((_L8_P, n_slots), dtype=nl.float32, buffer=nl.sbuf)
        mrs_all = nl.ndarray((_L8_P, n_slots), dtype=nl.float32, buffer=nl.sbuf)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                pm_off = b * H * T * D + blk * GD           # (b*H + h)*T*D + p*NT*D + (4*blk + j)*D
                # mix_norm_fwd prologue on this block's G slots (slot j = rows row0 + j*128 + p), as _mix_fwd_chunk
                blk_rows = [[K, _L8_P], [_L8_P * K, G], [1, K]]
                xm4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)
                _load(xm4, x.ap(pattern=blk_rows, offset=row0 * K), 0)
                x04 = nl.ndarray((_L8_P, G * K), dtype=x0.dtype, buffer=nl.sbuf)
                _load(x04, x0.ap(pattern=blk_rows, offset=row0 * K), 1)
                if has_skip:
                    sk4 = nl.ndarray((_L8_P, G * K), dtype=skip.dtype, buffer=nl.sbuf)
                    _load(sk4, skip.ap(pattern=blk_rows, offset=row0 * K), 0)
                    t4 = nl.ndarray((_L8_P, G * K), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=t4, data1=xm4, data2=sk4, op=nl.add)
                else:
                    t4 = xm4
                x0s4 = nl.ndarray((_L8_P, G * K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=x0s4, op=nl.copy, data=x04, scale=s_sb[0:_L8_P, 1:2])
                r4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=r4, data=t4, op0=nl.multiply, operand0=s_sb[0:_L8_P, 0:1],
                                          op1=nl.add, operand1=x0s4)
                _store(r_hbm.ap(pattern=blk_rows, offset=row0 * K), r4)
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)       # (j, k): h
                _norm_chunk(r4, xs4, (seq_idx * n_blk + blk) * G, G, K, msq_all, mrs_all, meps_sb)
                _store(h_hbm.ap(pattern=blk_rows, offset=row0 * K), xs4)
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4,
                                  src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)
                for j in range(G):
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],
                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],
                                              engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,
                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],
                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],
                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],
                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,
                                            scale=sc[0:_L8_P, 1:2])
                # v: (p, h, j, d) -> PM, 512 contiguous bytes per (partition, head)
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off),
                              src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)   # (h, j, d)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off,
                                  inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add,
                                       data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt,
                                    data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D),
                                       data1=_qkv4__v(y, F, F, 1, D, HV, 0, D),
                                       data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH),
                                       op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy,
                                        data=y[0:_L8_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                              src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH),
                              src=rstd_sb)
        # mrs_all[p, s] is row first_seq*T + s*128 + p
        nisa.dma_copy(dst=rstdm_hbm.ap(pattern=[[1, _L8_P], [_L8_P, n_slots]], offset=first_seq * T), src=mrs_all)
        return r_hbm, h_hbm, rstdm_hbm, q_hbm, k_hbm, v_hbm, rstd_hbm


    @nki.jit
    def ropenorm_bwd2_pm(dq, dk, dv, q, k, cos, sin, rstd):
        """ropenorm_bwd2 with dq, dk, dv, q, k in PM layout; dqkv [N, 3C] token-major."""
        B, H, T, D = q.shape
        C = H * D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        N = B * T
        NT = T // _PM_P
        n_blk = T // (_PM_P * G)
        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=q.dtype, buffer=nl.shared_hbm)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _PM_P * G
                pm_off = b * H * T * D + blk * GD
                hp = [[NT * D, _PM_P], [T * D, H], [1, GD]]
                do_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)    # (h, j, d)
                o_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=pm_off))
                rstd_sb = nl.ndarray((_PM_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[NH, _PM_P], [_PM_P * NH, G], [1, NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_PM_P, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)  # (j, n)
                # dv: PM (p, h, j, d) -> v columns of the token rows (p, j, h, d)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _PM_P], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[NT * D, _PM_P], [D, G], [T * D, H], [1, D]], offset=pm_off))
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    prod = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D),
                                       data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D),
                                       data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                    dot = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add,
                                       data=prod.ap(pattern=[[F, _PM_P], [D, NH], [1, D]], offset=0), axis=2)
                    negm = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D)
                    a = nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    dz = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    for hh in range(NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.scalar_tensor_tensor(dst=a[0:_PM_P, hh * D:(hh + 1) * D],
                                                  data=o_sb[0:_PM_P, o0:o0 + D],
                                                  op0=nl.multiply, operand0=negm[0:_PM_P, hh:hh + 1],
                                                  op1=nl.add, operand1=do_sb[0:_PM_P, o0:o0 + D])
                        nisa.activation(dst=dz[0:_PM_P, hh * D:(hh + 1) * D], op=nl.copy,
                                        data=a[0:_PM_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_PM_P, cidx:cidx + 1])
                    _qr_rope_bf16(dz, F, D, 0,
                                  out_sb.ap(pattern=[[G * 3 * C, _PM_P], [1, F]], offset=j * 3 * C),
                                  NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype,
                                  sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[3 * C, _PM_P], [_PM_P * 3 * C, G], [1, 3 * C]], offset=row0 * 3 * C),
                              src=out_sb)
        return dqkv_hbm


    _SPD2_RNB_NEGM_ENGINE = nisa.unknown_engine   # (spd2) set from R119_SPD2_RNB in the switch block
    _SPD2_RNB_DOTACT = False

    @nki.jit
    def ropenorm_bwd2_pm_spd2(dq, dk, dv, q, k, cos, sin, rstd):
        """(spd2) ropenorm_bwd2_pm with R119_SPD2_RNB engine choices. ropenorm_bwd2 with dq, dk, dv, q, k in PM layout; dqkv [N, 3C] token-major."""
        B, H, T, D = q.shape
        C = H * D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        N = B * T
        NT = T // _PM_P
        n_blk = T // (_PM_P * G)
        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=q.dtype, buffer=nl.shared_hbm)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _PM_P * G
                pm_off = b * H * T * D + blk * GD
                hp = [[NT * D, _PM_P], [T * D, H], [1, GD]]
                do_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)    # (h, j, d)
                o_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=pm_off))
                rstd_sb = nl.ndarray((_PM_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[NH, _PM_P], [_PM_P * NH, G], [1, NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_PM_P, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)  # (j, n)
                # dv: PM (p, h, j, d) -> v columns of the token rows (p, j, h, d)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _PM_P], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[NT * D, _PM_P], [D, G], [T * D, H], [1, D]], offset=pm_off))
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    prod = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D),
                                       data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D),
                                       data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                    dot = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    if _SPD2_RNB_DOTACT:
                        # (spd2) the per-head dot on ScalarE: activation(copy) + add-reduce of each 128-wide head slice
                        junk = nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf)
                        for hh in range(NH):
                            nisa.activation_reduce(dst=junk[0:_PM_P, hh * D:(hh + 1) * D], op=nl.copy,
                                                   data=prod[0:_PM_P, hh * D:(hh + 1) * D], reduce_op=nl.add,
                                                   reduce_res=dot[0:_PM_P, hh:hh + 1])
                    else:
                        nisa.tensor_reduce(dst=dot, op=nl.add,
                                           data=prod.ap(pattern=[[F, _PM_P], [D, NH], [1, D]], offset=0), axis=2)
                    negm = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D,
                                       engine=_SPD2_RNB_NEGM_ENGINE)
                    a = nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    dz = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    for hh in range(NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.scalar_tensor_tensor(dst=a[0:_PM_P, hh * D:(hh + 1) * D],
                                                  data=o_sb[0:_PM_P, o0:o0 + D],
                                                  op0=nl.multiply, operand0=negm[0:_PM_P, hh:hh + 1],
                                                  op1=nl.add, operand1=do_sb[0:_PM_P, o0:o0 + D])
                        nisa.activation(dst=dz[0:_PM_P, hh * D:(hh + 1) * D], op=nl.copy,
                                        data=a[0:_PM_P, hh * D:(hh + 1) * D],
                                        scale=rstd_sb[0:_PM_P, cidx:cidx + 1])
                    _qr_rope_bf16(dz, F, D, 0,
                                  out_sb.ap(pattern=[[G * 3 * C, _PM_P], [1, F]], offset=j * 3 * C),
                                  NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype,
                                  sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[3 * C, _PM_P], [_PM_P * 3 * C, G], [1, 3 * C]], offset=row0 * 3 * C),
                              src=out_sb)
        return dqkv_hbm


    def _pm_te_transpose(dst_T, nat, NT, D, dtype):
        """dst_T [D, NT*128] = transpose of nat [128, NT*D] (tile t -> columns t*128..): TensorE + VectorE eviction."""
        for g4 in range((NT + 3) // 4):
            m = min(4, NT - g4 * 4)
            tp = nl.ndarray((D, 4 * _PM_P), dtype=dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(dst=tp[0:D, i * _PM_P:(i + 1) * _PM_P], data=nat[0:_PM_P, (g4 * 4 + i) * D:(g4 * 4 + i + 1) * D])
            nisa.tensor_copy(dst=dst_T[0:D, g4 * 4 * _PM_P:(g4 * 4 + m) * _PM_P], src=tp[0:D, 0:m * _PM_P],
                             engine=nisa.vector_engine)


    @nki.jit
    def fa_attn_fwd_pm(q, k, v, scale):
        """fa_attn_fwd on PM q, k, v [BH, S, D]; returns PM o, lse [BH, 128, S/128] and Q^T, K^T, V^T [BH, D, S]."""
        BH, S, D = q.shape
        NT = S // _FA_P
        o_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        lse_hbm = nl.ndarray((BH, S), dtype=nl.float32, buffer=nl.shared_hbm)
        qT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        kT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        vT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NT * D, _FA_P], [1, NT * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            q_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            k_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            v_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            _pm_te_transpose(qT, q_nat, NT, D, q.dtype)
            _pm_te_transpose(kT, k_nat, NT, D, q.dtype)
            _pm_te_transpose(vT, v_nat, NT, D, q.dtype)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT_hbm[h, 0:D, 0:S], src=qT)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT_hbm[h, 0:D, 0:S], src=kT)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT_hbm[h, 0:D, 0:S], src=vT)
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0),
                             engine=nisa.gpsimd_engine)
            SLOT = D + 1
            n_banks = (NT + 2) // 3
            acc = []
            for bk in range(n_banks):
                a_t = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=a_t, value=0.0)
                acc.append(a_t)
            for kt in range(NT):
                q0 = kt * _FA_P
                width = S - q0
                pT = nl.ndarray((_FA_P, width), dtype=q.dtype, buffer=nl.sbuf)
                n_chunks = (width + 511) // 512
                for ci in range(n_chunks):
                    c0 = ci * 512
                    w = min(512, width - c0)
                    st = nl.ndarray((_FA_P, w), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=st, stationary=kT[0:D, q0:q0 + _FA_P], moving=qT[0:D, q0 + c0:q0 + c0 + w])
                    nisa.activation(dst=pT[0:_FA_P, c0:c0 + w], op=nl.exp, data=st, scale=scale)
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1,
                                   on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0,
                                   cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P],
                                   moving=v_aug[0:_FA_P, kt, 0:D + 1])
            o_bf = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            lse_sb = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for bk in range(n_banks):
                n = min(3, NT - bk * 3)
                acc_sb = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=acc_sb[0:_FA_P, 0:n * SLOT], src=acc[bk][0:_FA_P, 0:n * SLOT])
                sums = acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n]], offset=D)
                rs = nl.ndarray((_FA_P, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=sums)
                nisa.activation(dst=lse_sb[0:_FA_P, bk * 3:bk * 3 + n], op=nl.log, data=sums)
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D),
                                   data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0),
                                   data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0),
                                   op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return o_hbm, lse_hbm, qT_hbm, kT_hbm, vT_hbm


    # (hbm1) R119_HBM_ATTN_T: the forward keeps no transposed copies.
    @nki.jit
    def fa_attn_fwd_pm_not(q, k, v, scale):
        """(hbm1) fa_attn_fwd_pm without the Q^T, K^T, V^T HBM outputs (fa_attn_bwd_pm2_t rebuilds them): PM o, lse."""
        BH, S, D = q.shape
        NT = S // _FA_P
        o_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        lse_hbm = nl.ndarray((BH, S), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NT * D, _FA_P], [1, NT * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            q_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            k_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            v_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            _pm_te_transpose(qT, q_nat, NT, D, q.dtype)
            _pm_te_transpose(kT, k_nat, NT, D, q.dtype)
            _pm_te_transpose(vT, v_nat, NT, D, q.dtype)
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0),
                             engine=nisa.gpsimd_engine)
            SLOT = D + 1
            n_banks = (NT + 2) // 3
            acc = []
            for bk in range(n_banks):
                a_t = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=a_t, value=0.0)
                acc.append(a_t)
            for kt in range(NT):
                q0 = kt * _FA_P
                width = S - q0
                pT = nl.ndarray((_FA_P, width), dtype=q.dtype, buffer=nl.sbuf)
                n_chunks = (width + 511) // 512
                for ci in range(n_chunks):
                    c0 = ci * 512
                    w = min(512, width - c0)
                    st = nl.ndarray((_FA_P, w), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=st, stationary=kT[0:D, q0:q0 + _FA_P], moving=qT[0:D, q0 + c0:q0 + c0 + w])
                    nisa.activation(dst=pT[0:_FA_P, c0:c0 + w], op=nl.exp, data=st, scale=scale)
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1,
                                   on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0,
                                   cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P],
                                   moving=v_aug[0:_FA_P, kt, 0:D + 1])
            o_bf = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            lse_sb = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for bk in range(n_banks):
                n = min(3, NT - bk * 3)
                acc_sb = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=acc_sb[0:_FA_P, 0:n * SLOT], src=acc[bk][0:_FA_P, 0:n * SLOT])
                sums = acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n]], offset=D)
                rs = nl.ndarray((_FA_P, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=sums)
                nisa.activation(dst=lse_sb[0:_FA_P, bk * 3:bk * 3 + n], op=nl.log, data=sums)
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D),
                                   data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0),
                                   data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0),
                                   op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return o_hbm, lse_hbm


    def _pm_store_T(dst_hbm, acc, offset, n_tiles, NT, D, mult, dtype):
        """Write acc^T (acc fp32 [D, n_tiles*128]) * mult into PM rows: tile t at dst offset + t*D."""
        acc_bf = nl.ndarray((D, n_tiles * _FA_P), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc_bf, data=acc, op0=nl.multiply, operand0=mult)
        out = nl.ndarray((_FA_P, n_tiles * D), dtype=dtype, buffer=nl.sbuf)
        for g4 in range((n_tiles + 3) // 4):
            m = min(4, n_tiles - g4 * 4)
            tp = nl.ndarray((_FA_P, 4 * D), dtype=dtype, buffer=nl.psum)
            for j in range(m):
                t = g4 * 4 + j
                nisa.nc_transpose(dst=tp[0:_FA_P, j * D:(j + 1) * D], data=acc_bf[0:D, t * _FA_P:(t + 1) * _FA_P])
            nisa.tensor_copy(dst=out[0:_FA_P, g4 * 4 * D:(g4 * 4 + m) * D], src=tp[0:_FA_P, 0:m * D])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst_hbm.ap(pattern=[[NT * D, _FA_P], [1, n_tiles * D]], offset=offset), src=out)


    @nki.jit
    def fa_attn_bwd_pm(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in):
        """fa_attn_bwd with q, k, o, dy, dq, dk, dv in PM layout, lse PM, Q^T/K^T/V^T saved by the forward."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT, src=qT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT, src=kT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT, src=vT_in[h, 0:D, 0:S])
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dk_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            dv_acc = nl.ndarray((D, S), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=dk_acc, value=0.0)
            nisa.memset(dst=dv_acc, value=0.0)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            continue
                        qt = g * QG + i
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + KT - 1:
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                               on_true_tile=p_sb, on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    dv_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    dk_ps = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                    first = True
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_ps, stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=not first)
                        nisa.nc_matmul(dst=dk_ps, stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=not first)
                        first = False
                    nisa.tensor_tensor(dst=dv_acc[0:D, kt * KT:(kt + 1) * KT], data1=dv_acc[0:D, kt * KT:(kt + 1) * KT], data2=dv_ps, op=nl.add)
                    nisa.tensor_tensor(dst=dk_acc[0:D, kt * KT:(kt + 1) * KT], data1=dk_acc[0:D, kt * KT:(kt + 1) * KT], data2=dk_ps, op=nl.add)
                    for kb in range(NB):
                        kg = kt * NB + kb
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG):
                            if req[i]:
                                nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_req < QG:
                            n_lead = QG - n_req
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
            _pm_store_T(dk_hbm, dk_acc, base, NQ, NQ, D, scale, q.dtype)
            _pm_store_T(dv_hbm, dv_acc, base, NQ, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    @nki.jit
    def fa_attn_bwd_pm2(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in):
        """fa_attn_bwd_pm with dK/dV accumulated in PSUM for the whole head (#5).

        One [D, KT] PSUM bank per key block for each of dK and dV, accumulated across query
        groups, so the per-(group, key block) fp32 SBUF adds, the two memsets and the SBUF
        accumulators disappear; the stores read PSUM directly."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT, src=qT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT, src=kT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT, src=vT_in[h, 0:D, 0:S])
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dv_pss = []
            dk_pss = []
            started = []
            for kt in range(NK):
                dv_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                dk_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                started.append(False)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            continue
                        qt = g * QG + i
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + KT - 1:
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                               on_true_tile=p_sb, on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i],
                                       accumulate=started[kt])
                        nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i],
                                       accumulate=started[kt])
                        started[kt] = True
                    for kb in range(NB):
                        kg = kt * NB + kb
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG):
                            if req[i]:
                                nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_req < QG:
                            n_lead = QG - n_req
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
            for kt in range(NK):
                _pm_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype)
                _pm_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    # (hbm1) R119_HBM_ATTN_T: Q^T/K^T/V^T rebuilt in SBUF.
    @nki.jit
    def fa_attn_bwd_pm2_t(q, k, v, o, dy, lse, scale):
        """(hbm1) fa_attn_bwd_pm2 transposing q, k, v itself (_pm_te_transpose, as fa_attn_fwd_pm): no saved Q^T/K^T/V^T.

        fa_attn_bwd_pm with dK/dV accumulated in PSUM for the whole head (#5).

        One [D, KT] PSUM bank per key block for each of dK and dV, accumulated across query
        groups, so the per-(group, key block) fp32 SBUF adds, the two memsets and the SBUF
        accumulators disappear; the stores read PSUM directly."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            v_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            _pm_te_transpose(qT, q_nat, NQ, D, q.dtype)
            _pm_te_transpose(kT, k_nat, NQ, D, q.dtype)
            _pm_te_transpose(vT, v_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dv_pss = []
            dk_pss = []
            started = []
            for kt in range(NK):
                dv_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                dk_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                started.append(False)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            continue
                        qt = g * QG + i
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + KT - 1:
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                               on_true_tile=p_sb, on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                  op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i],
                                       accumulate=started[kt])
                        nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i],
                                       accumulate=started[kt])
                        started[kt] = True
                    for kb in range(NB):
                        kg = kt * NB + kb
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG):
                            if req[i]:
                                nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_req < QG:
                            n_lead = QG - n_req
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
            for kt in range(NK):
                _pm_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype)
                _pm_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    @nki.jit
    def fa_attn_bwd_pm2c(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in):
        """(spdc) R119_SPDC_ATTN_CAUSAL: the diagonal 512-key blocks cut at each query tile's last key (bitwise: the skipped terms are exact zeros). fa_attn_bwd_pm with dK/dV accumulated in PSUM for the whole head (#5).

        One [D, KT] PSUM bank per key block for each of dK and dV, accumulated across query
        groups, so the per-(group, key block) fp32 SBUF adds, the two memsets and the SBUF
        accumulators disappear; the stores read PSUM directly."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT, src=qT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT, src=kT_in[h, 0:D, 0:S])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT, src=vT_in[h, 0:D, 0:S])
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dv_pss = []
            dk_pss = []
            started = []
            done = []
            for kt in range(NK):
                dv_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                dk_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                started.append(False)
                done.append(0)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    Ws = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            Ws.append(0)
                            continue
                        qt = g * QG + i
                        # (spdc) keys after this tile's last query are masked to exact zeros: compute w columns only
                        w = min(KT, (qt + 1) * _FA_P - kt * KT)
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps[0:_FA_P, 0:w], stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P],
                                       moving=kT[0:D, kt * KT:kt * KT + w])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb[0:_FA_P, 0:w], op=nl.exp, data=s_ps[0:_FA_P, 0:w],
                                        bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + w - 1:
                            nisa.affine_select(dst=p_sb[0:_FA_P, 0:w], pattern=[[-1, w]], channel_multiplier=1,
                                               on_true_tile=p_sb[0:_FA_P, 0:w], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps[0:_FA_P, 0:w], stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P],
                                       moving=vT[0:D, kt * KT:kt * KT + w])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb[0:_FA_P, 0:w], data=dp_ps[0:_FA_P, 0:w], op0=nl.subtract,
                                                  operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply,
                                                  operand1=p_sb[0:_FA_P, 0:w])
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                        Ws.append(w)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        w = Ws[i]
                        dn = done[kt]
                        # (spdc) columns [0, dn) were written before and accumulate; [dn, w) get their first write
                        # (an overwrite, as d22t's first full-width write); columns >= w get nothing (exact zeros)
                        if dn == 0:
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, 0:w], accumulate=False)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, 0:w], accumulate=False)
                        elif dn >= w:
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, 0:w], accumulate=True)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, 0:w], accumulate=True)
                        else:
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:dn], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, 0:dn], accumulate=True)
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, dn:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, dn:w], accumulate=False)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:dn], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, 0:dn], accumulate=True)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, dn:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, dn:w], accumulate=False)
                        if w > dn:
                            done[kt] = w
                        started[kt] = True
                    for kb in range(NB):
                        kg = kt * NB + kb
                        # (spdc) a query tile whose w columns end before this 128-key block contributes zeros: memset
                        # (the live tiles are trailing: w grows with the tile index)
                        n_live = 0
                        for i in range(QG):
                            if req[i] and kb * _FA_P < Ws[i]:
                                n_live += 1
                        kernel_assert(n_live > 0, "(spdc) every 128-key block has a live query tile")
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG - n_live, QG):
                            kernel_assert(req[i] and kb * _FA_P < Ws[i], "(spdc) live query tiles must be trailing")
                            nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_live < QG:
                            n_lead = QG - n_live
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
            for kt in range(NK):
                kernel_assert(done[kt] == KT, "(spdc) every key column of dK / dV was written")
                _pm_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype)
                _pm_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    @nki.jit
    def fa_attn_bwd_pm2c_t(q, k, v, o, dy, lse, scale):
        """(spdc) R119_SPDC_ATTN_CAUSAL: the diagonal 512-key blocks cut at each query tile's last key (bitwise: the skipped terms are exact zeros). (hbm1) fa_attn_bwd_pm2 transposing q, k, v itself (_pm_te_transpose, as fa_attn_fwd_pm): no saved Q^T/K^T/V^T.

        fa_attn_bwd_pm with dK/dV accumulated in PSUM for the whole head (#5).

        One [D, KT] PSUM bank per key block for each of dK and dV, accumulated across query
        groups, so the per-(group, key block) fp32 SBUF adds, the two memsets and the SBUF
        accumulators disappear; the stores read PSUM directly."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            v_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            _pm_te_transpose(qT, q_nat, NQ, D, q.dtype)
            _pm_te_transpose(kT, k_nat, NQ, D, q.dtype)
            _pm_te_transpose(vT, v_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dv_pss = []
            dk_pss = []
            started = []
            done = []
            for kt in range(NK):
                dv_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                dk_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                started.append(False)
                done.append(0)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=dq_ps, value=0.0)
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    Ws = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            Ws.append(0)
                            continue
                        qt = g * QG + i
                        # (spdc) keys after this tile's last query are masked to exact zeros: compute w columns only
                        w = min(KT, (qt + 1) * _FA_P - kt * KT)
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps[0:_FA_P, 0:w], stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P],
                                       moving=kT[0:D, kt * KT:kt * KT + w])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb[0:_FA_P, 0:w], op=nl.exp, data=s_ps[0:_FA_P, 0:w],
                                        bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + w - 1:
                            nisa.affine_select(dst=p_sb[0:_FA_P, 0:w], pattern=[[-1, w]], channel_multiplier=1,
                                               on_true_tile=p_sb[0:_FA_P, 0:w], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps[0:_FA_P, 0:w], stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P],
                                       moving=vT[0:D, kt * KT:kt * KT + w])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb[0:_FA_P, 0:w], data=dp_ps[0:_FA_P, 0:w], op0=nl.subtract,
                                                  operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply,
                                                  operand1=p_sb[0:_FA_P, 0:w])
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                        Ws.append(w)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        w = Ws[i]
                        dn = done[kt]
                        # (spdc) columns [0, dn) were written before and accumulate; [dn, w) get their first write
                        # (an overwrite, as d22t's first full-width write); columns >= w get nothing (exact zeros)
                        if dn == 0:
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, 0:w], accumulate=False)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, 0:w], accumulate=False)
                        elif dn >= w:
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, 0:w], accumulate=True)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, 0:w], accumulate=True)
                        else:
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:dn], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, 0:dn], accumulate=True)
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, dn:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, dn:w], accumulate=False)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:dn], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, 0:dn], accumulate=True)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, dn:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, dn:w], accumulate=False)
                        if w > dn:
                            done[kt] = w
                        started[kt] = True
                    for kb in range(NB):
                        kg = kt * NB + kb
                        # (spdc) a query tile whose w columns end before this 128-key block contributes zeros: memset
                        # (the live tiles are trailing: w grows with the tile index)
                        n_live = 0
                        for i in range(QG):
                            if req[i] and kb * _FA_P < Ws[i]:
                                n_live += 1
                        kernel_assert(n_live > 0, "(spdc) every 128-key block has a live query tile")
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(QG - n_live, QG):
                            kernel_assert(req[i] and kb * _FA_P < Ws[i], "(spdc) live query tiles must be trailing")
                            nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if n_live < QG:
                            n_lead = QG - n_live
                            nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                        else:
                            nisa.tensor_copy(dst=dsT, src=dsT_ps)
                        nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
            for kt in range(NK):
                kernel_assert(done[kt] == KT, "(spdc) every key column of dK / dV was written")
                _pm_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype)
                _pm_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    @nki.jit
    def fa_attn_fwd_pm_doc(q, k, v, scale, doc):
        """(96) fa_attn_fwd_pm with intra-document masking. doc: fp32 [B, S] document ids (natural position order) shared by
        the BH / B heads of a batch row (bh = b * H + h). Each exp'd P^T chunk (keys on partitions, queries on the free axis)
        is multiplied by (doc[q] == doc[k]) on VectorE before the PV matmul, so a masked key adds nothing to the output or
        to the ones-column row sum (lse). Loop over heads split as (batch row, head) so a row's ids load once per row."""
        BH, S, D = q.shape
        NT = S // _FA_P
        o_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        lse_hbm = nl.ndarray((BH, S), dtype=nl.float32, buffer=nl.shared_hbm)
        qT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        kT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        vT_hbm = nl.ndarray((BH, D, S), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        HH = BH // doc.shape[0]
        kernel_assert(doc.shape[1] == S and per % HH == 0, f"doc {doc.shape} does not fit BH={BH}, S={S}, {npr} programs")
        rows = per // HH
        pm = [[NT * D, _FA_P], [1, NT * D]]
        for bi in nl.affine_range(rows):
            # this batch row's document ids, shared by its HH heads: d_row [128, S] (every partition holds the row,
            # natural position order on the free axis) and d_col [128, NT] (partition p, column t: position t*128 + p)
            brow = pid * rows + bi
            d_row = nl.ndarray((_FA_P, S), dtype=nl.float32, buffer=nl.sbuf)
            d_col = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=d_row, src=doc.ap(pattern=[[0, _FA_P], [1, S]], offset=brow * S))
            nisa.dma_copy(dst=d_col, src=doc.ap(pattern=[[1, _FA_P], [_FA_P, NT]], offset=brow * S))
            for hj in nl.affine_range(HH):
                h = brow * HH + hj
                base = h * S * D
                q_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                k_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                v_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
                qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
                kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
                vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
                _pm_te_transpose(qT, q_nat, NT, D, q.dtype)
                _pm_te_transpose(kT, k_nat, NT, D, q.dtype)
                _pm_te_transpose(vT, v_nat, NT, D, q.dtype)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT_hbm[h, 0:D, 0:S], src=qT)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT_hbm[h, 0:D, 0:S], src=kT)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT_hbm[h, 0:D, 0:S], src=vT)
                v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
                nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
                nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0),
                                 engine=nisa.gpsimd_engine)
                SLOT = D + 1
                n_banks = (NT + 2) // 3
                acc = []
                for bk in range(n_banks):
                    a_t = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.psum)
                    nisa.memset(dst=a_t, value=0.0)
                    acc.append(a_t)
                for kt in range(NT):
                    q0 = kt * _FA_P
                    width = S - q0
                    pT = nl.ndarray((_FA_P, width), dtype=q.dtype, buffer=nl.sbuf)
                    n_chunks = (width + 511) // 512
                    for ci in range(n_chunks):
                        c0 = ci * 512
                        w = min(512, width - c0)
                        st = nl.ndarray((_FA_P, w), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=st, stationary=kT[0:D, q0:q0 + _FA_P], moving=qT[0:D, q0 + c0:q0 + c0 + w])
                        nisa.activation(dst=pT[0:_FA_P, c0:c0 + w], op=nl.exp, data=st, scale=scale)
                        nisa.scalar_tensor_tensor(dst=pT[0:_FA_P, c0:c0 + w], data=d_row[0:_FA_P, q0 + c0:q0 + c0 + w],
                                                  op0=nl.equal, operand0=d_col[0:_FA_P, kt:kt + 1],
                                                  op1=nl.multiply, operand1=pT[0:_FA_P, c0:c0 + w])
                    nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1,
                                       on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0,
                                       cmp_op=nl.greater_equal, offset=0)
                    for qt in range(kt, NT):
                        f0 = (qt - kt) * _FA_P
                        bk = qt // 3
                        j = qt % 3
                        nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P],
                                       moving=v_aug[0:_FA_P, kt, 0:D + 1])
                o_bf = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                lse_sb = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
                for bk in range(n_banks):
                    n = min(3, NT - bk * 3)
                    acc_sb = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=acc_sb[0:_FA_P, 0:n * SLOT], src=acc[bk][0:_FA_P, 0:n * SLOT])
                    sums = acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n]], offset=D)
                    rs = nl.ndarray((_FA_P, n), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rs, data=sums)
                    nisa.activation(dst=lse_sb[0:_FA_P, bk * 3:bk * 3 + n], op=nl.log, data=sums)
                    nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D),
                                       data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0),
                                       data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0),
                                       op=nl.multiply)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return o_hbm, lse_hbm, qT_hbm, kT_hbm, vT_hbm


    @nki.jit
    def fa_attn_bwd_pm2_doc(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in, doc):
        """(96) fa_attn_bwd_pm2 with intra-document masking (doc as in fa_attn_fwd_pm_doc). The recomputed P tile (queries on
        partitions, keys on the free axis) is multiplied by (doc[k] == doc[q]) after the causal select, so dV, and dS = P (dP -
        delta) with it dQ and dK, get nothing from masked pairs; lse is the masked forward's."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        HH = BH // doc.shape[0]
        kernel_assert(doc.shape[1] == S and per % HH == 0, f"doc {doc.shape} does not fit BH={BH}, S={S}, {npr} programs")
        rows = per // HH
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for bi in nl.affine_range(rows):
            # this batch row's document ids, shared by its HH heads: d_row [128, S] (every partition holds the row,
            # natural position order on the free axis) and d_col [128, NQ] (partition p, column t: position t*128 + p)
            brow = pid * rows + bi
            d_row = nl.ndarray((_FA_P, S), dtype=nl.float32, buffer=nl.sbuf)
            d_col = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=d_row, src=doc.ap(pattern=[[0, _FA_P], [1, S]], offset=brow * S))
            nisa.dma_copy(dst=d_col, src=doc.ap(pattern=[[1, _FA_P], [_FA_P, NQ]], offset=brow * S))
            for hj in nl.affine_range(HH):
                h = brow * HH + hj
                base = h * S * D
                qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
                kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
                vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
                dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qT, src=qT_in[h, 0:D, 0:S])
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=kT, src=kT_in[h, 0:D, 0:S])
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vT, src=vT_in[h, 0:D, 0:S])
                k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
                q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
                dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
                o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
                _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
                neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
                nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
                prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
                delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
                dv_pss = []
                dk_pss = []
                started = []
                for kt in range(NK):
                    dv_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                    dk_pss.append(nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum))
                    started.append(False)
                for g in range(NQ // QG):
                    dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                    nisa.memset(dst=dq_ps, value=0.0)
                    for kt in range(NK):
                        req = []
                        for i in range(QG):
                            req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                        n_req = 0
                        for i in range(QG):
                            if req[i]:
                                n_req += 1
                        if n_req == 0:
                            continue
                        Ps = []
                        dSs = []
                        for i in range(QG):
                            if not req[i]:
                                Ps.append(None)
                                dSs.append(None)
                                continue
                            qt = g * QG + i
                            s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=s_ps, stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:(kt + 1) * KT])
                            p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                            nisa.activation(dst=p_sb, op=nl.exp, data=s_ps, bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                            if qt * _FA_P < kt * KT + KT - 1:
                                nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1,
                                                   on_true_tile=p_sb, on_false_value=0.0,
                                                   cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                            nisa.scalar_tensor_tensor(dst=p_sb, data=d_row[0:_FA_P, kt * KT:(kt + 1) * KT], op0=nl.equal,
                                                      operand0=d_col[0:_FA_P, qt:qt + 1], op1=nl.multiply, operand1=p_sb)
                            dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                            ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                            nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1],
                                                      op1=nl.multiply, operand1=p_sb)
                            Ps.append(p_sb)
                            dSs.append(ds_sb)
                        for i in range(QG):
                            if not req[i]:
                                continue
                            qt = g * QG + i
                            nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i],
                                           accumulate=started[kt])
                            nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i],
                                           accumulate=started[kt])
                            started[kt] = True
                        for kb in range(NB):
                            kg = kt * NB + kb
                            dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                            for i in range(QG):
                                if req[i]:
                                    nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                            dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                            if n_req < QG:
                                n_lead = QG - n_req
                                nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                                nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                            else:
                                nisa.tensor_copy(dst=dsT, src=dsT_ps)
                            nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                    _pm_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype)
                for kt in range(NK):
                    _pm_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype)
                    _pm_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype)
        return dq_hbm, dk_hbm, dv_hbm


    # ---- merge / XSA-merge on PM inputs: one whole sequence (all heads, all 128-row tiles) per step ----
    def _pm_seq_load(dst, x_pm, b, H, T, D):
        """dst [128, H*T/128*D] (h, t, d) <- PM tensor of batch b: one contiguous run per (partition, head)."""
        NT = T // _PM_P
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst,
                      src=x_pm.ap(pattern=[[NT * D, _PM_P], [T * D, H], [1, NT * D]], offset=b * H * T * D))


    def _pm_seq_store(x_pm, src, b, H, T, D):
        NT = T // _PM_P
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                      dst=x_pm.ap(pattern=[[NT * D, _PM_P], [T * D, H], [1, NT * D]], offset=b * H * T * D), src=src)


    def _tok_rows(x_btc, b, T, C):
        """[B, T, C] HBM view [128, T/128, C]: partition p <- rows t*128 + p (2 KB rows)."""
        NT = T // _PM_P
        return x_btc.ap(pattern=[[C, _PM_P], [_PM_P * C, NT], [1, C]], offset=b * T * C)


    @nki.jit
    def merge_fwd_pm(y):
        """[B, T, C] merge of a PM [B, H, T, D] tensor."""
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)     # (h, t, d)
            _pm_seq_load(y_sb, y, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)          # (t, h, d)
            for h in range(H):
                nisa.tensor_copy(dst=o_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                 src=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                 engine=_PM_MERGE_COPY_ENGINES[h % 2])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, C), src=o_sb)
        return out


    @nki.jit
    def merge_bwd_pm(dout, H=8):
        """PM dy [B, H, T, D] from dout [B, T, C]."""
        B, T, C = dout.shape
        D = C // H
        NT = T // _PM_P
        dy = nl.ndarray((B, H, T, D), dtype=dout.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            d_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)       # (t, h, d)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=d_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=dout.dtype, buffer=nl.sbuf)   # (h, t, d)
            for h in range(H):
                nisa.tensor_copy(dst=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                 src=d_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                 engine=_PM_MERGE_COPY_ENGINES[h % 2])
            _pm_seq_store(dy, y_sb, b, H, T, D)
        return dy


    @nki.jit
    def xsa_merge_fwd_pm(y, v):
        """xsa_merge_fwd on PM y, v: out [B, T, C] = merge(y - (y.v / max(v.v, eps)) v)."""
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]      # [128, H, D] view of tile t in an (h, t, d) tile
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            _pm_seq_load(v_sb, v, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)          # (t, h, d)
            for t in range(NT):
                yt = y_sb.ap(pattern=hv, offset=t * D)
                vt = v_sb.ap(pattern=hv, offset=t * D)
                prod = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=yt, data2=vt, op=nl.multiply)
                neg_yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=neg_yv, op=nl.add, data=prod, axis=2, negate=True)
                vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.square,
                                           data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                           reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rvv, data=vv)
                neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)
                for h in range(H):
                    c0 = h * NT * D + t * D
                    nisa.scalar_tensor_tensor(dst=o_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D],
                                              data=v_sb[0:_PM_P, c0:c0 + D],
                                              op0=nl.multiply, operand0=neg_a[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=y_sb[0:_PM_P, c0:c0 + D])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, C), src=o_sb)
        return out


    @nki.jit
    def xsa_merge_bwd_pm(dout, y, v):
        """xsa_merge_bwd on PM y, v; dy, dv returned in PM layout."""
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            do_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)      # (t, h, d)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=do_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)      # (h, t, d)
            v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            _pm_seq_load(v_sb, v, b, H, T, D)
            dy_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            dv_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            for t in range(NT):
                yt = y_sb.ap(pattern=hv, offset=t * D)
                vt = v_sb.ap(pattern=hv, offset=t * D)
                dot = do_sb.ap(pattern=[[NT * C, _PM_P], [D, H], [1, D]], offset=t * C)
                prod_yv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_yv, data1=yt, data2=vt, op=nl.multiply)
                yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)
                prod_dv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_dv, data1=dot, data2=vt, op=nl.multiply)
                dov = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:_PM_P, h, 0:D],
                                           reduce_op=nl.add, reduce_res=dov[0:_PM_P, h:h + 1])
                vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.square,
                                           data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                           reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rvv, data=vv)
                a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a, data1=yv, data2=rvv, op=nl.multiply)
                neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                bb = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bb, data1=dov, data2=rvv, op=nl.multiply)
                neg_b = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                ab2 = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0,
                                          op1=nl.multiply, operand1=bb)
                t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                t2 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    c0 = h * NT * D + t * D
                    do_h = do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D]
                    y_h = y_sb[0:_PM_P, c0:c0 + D]
                    v_h = v_sb[0:_PM_P, c0:c0 + D]
                    nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                              op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=do_h)
                    nisa.activation(dst=t1[0:_PM_P, h, 0:D], op=nl.copy, data=do_h,
                                    scale=neg_a[0:_PM_P, h:h + 1])
                    nisa.scalar_tensor_tensor(dst=t2[0:_PM_P, h, 0:D], data=y_h,
                                              op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=t1[0:_PM_P, h, 0:D])
                    nisa.scalar_tensor_tensor(dst=dv_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                              op0=nl.multiply, operand0=ab2[0:_PM_P, h:h + 1],
                                              op1=nl.add, operand1=t2[0:_PM_P, h, 0:D])
            _pm_seq_store(dy_out, dy_sb, b, H, T, D)
            _pm_seq_store(dv_out, dv_sb, b, H, T, D)
        return dy_out, dv_out

    _PM_MERGE_COPY_ENGINES = (nisa.vector_engine, nisa.gpsimd_engine)

    # ---- #2: head merge (+XSA) fused with an FP8 out-projection, reading PM attention output ----
    def _xsa_tile_fwd(o_sb, y_sb, v_sb, t, H, NT, D, C):
        """o_sb[:, t*C:(t+1)*C] (h, d) <- y - (y.v / max(v.v, eps)) v for token tile t (as xsa_merge_fwd_pm)."""
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        yt = y_sb.ap(pattern=hv, offset=t * D)
        vt = v_sb.ap(pattern=hv, offset=t * D)
        prod = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=yt, data2=vt, op=nl.multiply)
        neg_yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=neg_yv, op=nl.add, data=prod, axis=2, negate=True)
        vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(H):
            nisa.activation_reduce(dst=junk, op=nl.square,
                                   data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                   reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
        nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
        rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rvv, data=vv)
        neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)
        for h in range(H):
            c0 = h * NT * D + t * D
            nisa.scalar_tensor_tensor(dst=o_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D],
                                      data=v_sb[0:_PM_P, c0:c0 + D],
                                      op0=nl.multiply, operand0=neg_a[0:_PM_P, h:h + 1],
                                      op1=nl.add, operand1=y_sb[0:_PM_P, c0:c0 + D])


    def _rows_to_fp8T(src, n_blocks, sc, dtype):
        """Per-row (token) dynamic FP8 quantisation + TensorE transpose of src [128, n_blocks*128].

        Returns (gt [128, n_blocks, 128] fp8 with gt[k, j, p] = src[p, j*128+k] * 240/amax_p,
        cx [128, 1] = amax_p * sc[:, 1] * 6/240, the per-token output descale)."""
        ga = nl.ndarray((_PM_P, n_blocks * _PM_P), dtype=dtype, buffer=nl.sbuf)
        nisa.activation(dst=ga, op=nl.abs, data=src)
        gmax = nl.ndarray((_PM_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
        nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
        gs = nl.ndarray((_PM_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=gs, data=gmax)
        nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
        cx = nl.ndarray((_PM_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cx, data=gmax, op0=nl.multiply, operand0=sc[0:_PM_P, 1:2],
                           op1=nl.multiply, operand1=6.0 / 240.0)
        gsc = nl.ndarray((_PM_P, n_blocks * _PM_P), dtype=dtype, buffer=nl.sbuf)
        nisa.activation(dst=gsc, op=nl.copy, data=src, scale=gs)
        gt = nl.ndarray((_PM_P, n_blocks, _PM_P), dtype=_L8_F8, buffer=nl.sbuf)
        for g0 in range(0, n_blocks, 8):
            m = min(8, n_blocks - g0)
            tpg = nl.ndarray((_PM_P, 8, _PM_P), dtype=dtype, buffer=nl.psum)
            for i in range(m):
                j = g0 + i
                nisa.nc_transpose(dst=tpg[0:_PM_P, i, 0:_PM_P], data=gsc[0:_PM_P, j * _PM_P:(j + 1) * _PM_P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=gt[0:_PM_P, g0:g0 + m, 0:_PM_P], src=tpg[0:_PM_P, 0:m, 0:_PM_P])
        return gt, cx


    def _fp8_rows_matmul(dst, gt, wmat, cx, n_k, n_out):
        """dst [128, n_out] = descale(cx) * (gt^T @ wmat) with double-row FP8, 512-wide PSUM banks."""
        for nb in range(n_out // 512):
            ps = nl.ndarray((_PM_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(n_k // 2):
                nisa.nc_matmul(dst=ps, stationary=gt[0:_PM_P, 2 * s:2 * s + 2, 0:_PM_P],
                               moving=wmat[0:_PM_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                               perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            nisa.activation(dst=dst[0:_PM_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps, scale=cx)


    @nki.jit
    def proj8_fwd_pm(y, v, w, scales):
        """out = merge(y or XSA(y, v)) @ W^T for PM y, v [B, H, T, D]; FP8 double-row, per-token scales.

        Returns out [B, T, N] and the merged input m [B, T, C] (bf16, saved for the weight gradient)."""
        B, H, T, D = y.shape
        C = H * D
        N = w.shape[0]
        NT = T // _PM_P
        KB = C // _PM_P
        NW = N // _PM_P
        out = nl.ndarray((B, T, N), dtype=y.dtype, buffer=nl.shared_hbm)
        m_out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        sc = nl.ndarray((_PM_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _PM_P], [1, 2]], offset=0))
        wt = nl.ndarray((_PM_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = s W[n, kb*128+k]
        for nt in range(NW):
            wn = nl.ndarray((_PM_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PM_P:(nt + 1) * _PM_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_PM_P, 8, _PM_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_PM_P, i, 0:_PM_P],
                                      data=wn[0:_PM_P, (g0 + i) * _PM_P:(g0 + i + 1) * _PM_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_PM_P, g0:g0 + m, nt * _PM_P:(nt + 1) * _PM_P], op=nl.copy,
                                data=tp[0:_PM_P, 0:m, 0:_PM_P], scale=sc[0:_PM_P, 0:1])
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)      # (h, t, d)
            _pm_seq_load(y_sb, y, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)          # (t, h, d)
            if v is None:
                for h in range(H):
                    nisa.tensor_copy(dst=o_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                     src=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                     engine=_PM_MERGE_COPY_ENGINES[h % 2])
            else:
                v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                _pm_seq_load(v_sb, v, b, H, T, D)
                for t in range(NT):
                    _xsa_tile_fwd(o_sb, y_sb, v_sb, t, H, NT, D, C)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(m_out, b, T, C), src=o_sb)
            ys = nl.ndarray((_PM_P, NT * N), dtype=y.dtype, buffer=nl.sbuf)            # (t, n)
            for t in range(NT):
                gt, cx = _rows_to_fp8T(o_sb[0:_PM_P, t * C:(t + 1) * C], KB, sc, y.dtype)
                _fp8_rows_matmul(ys[0:_PM_P, t * N:(t + 1) * N], gt, wt, cx, KB, N)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, N), src=ys)
        return out, m_out


    @nki.jit
    def proj8_bwd_pm(dout, w, scales, y, v):
        """FP8 dgrad of proj8_fwd_pm: dm = dout W, then un-merge (or XSA backward) into PM dy (, dv)."""
        B, T, N = dout.shape
        _, H, _, D = y.shape
        C = H * D
        NT = T // _PM_P
        NW = N // _PM_P
        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm) if v is not None else None
        sc = nl.ndarray((_PM_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _PM_P], [1, 2]], offset=0))
        wn8 = nl.ndarray((_PM_P, NW, C), dtype=_L8_F8, buffer=nl.sbuf)  # [n, nt, k] = s W[nt*128+n, k]
        for nt in range(NW):
            wn = nl.ndarray((_PM_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PM_P:(nt + 1) * _PM_P, 0:C])
            nisa.activation(dst=wn8[0:_PM_P, nt, 0:C], op=nl.copy, data=wn, scale=sc[0:_PM_P, 0:1])
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            g_sb = nl.ndarray((_PM_P, NT * N), dtype=dout.dtype, buffer=nl.sbuf)      # (t, n)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g_sb, src=_tok_rows(dout, b, T, N))
            do_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)     # (t, h, d)
            for t in range(NT):
                gt, cx = _rows_to_fp8T(g_sb[0:_PM_P, t * N:(t + 1) * N], NW, sc, dout.dtype)
                _fp8_rows_matmul(do_sb[0:_PM_P, t * C:(t + 1) * C], gt, wn8, cx, NW, C)
            dy_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)     # (h, t, d)
            if v is None:
                for h in range(H):
                    nisa.tensor_copy(dst=dy_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D),
                                     src=do_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D),
                                     engine=_PM_MERGE_COPY_ENGINES[h % 2])
                _pm_seq_store(dy_out, dy_sb, b, H, T, D)
            else:
                y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                _pm_seq_load(y_sb, y, b, H, T, D)
                _pm_seq_load(v_sb, v, b, H, T, D)
                dv_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
                for t in range(NT):
                    yt = y_sb.ap(pattern=hv, offset=t * D)
                    vt = v_sb.ap(pattern=hv, offset=t * D)
                    dot = do_sb.ap(pattern=[[NT * C, _PM_P], [D, H], [1, D]], offset=t * C)
                    prod_yv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_yv, data1=yt, data2=vt, op=nl.multiply)
                    yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)
                    prod_dv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_dv, data1=dot, data2=vt, op=nl.multiply)
                    dov = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:_PM_P, h, 0:D],
                                               reduce_op=nl.add, reduce_res=dov[0:_PM_P, h:h + 1])
                    vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.square,
                                               data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                               reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                    nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                    rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rvv, data=vv)
                    a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a, data1=yv, data2=rvv, op=nl.multiply)
                    neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                    bb = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=bb, data1=dov, data2=rvv, op=nl.multiply)
                    neg_b = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                    ab2 = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0,
                                              op1=nl.multiply, operand1=bb)
                    t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    t2 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        c0 = h * NT * D + t * D
                        do_h = do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D]
                        y_h = y_sb[0:_PM_P, c0:c0 + D]
                        v_h = v_sb[0:_PM_P, c0:c0 + D]
                        nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                                  op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=do_h)
                        nisa.activation(dst=t1[0:_PM_P, h, 0:D], op=nl.copy, data=do_h,
                                        scale=neg_a[0:_PM_P, h:h + 1])
                        nisa.scalar_tensor_tensor(dst=t2[0:_PM_P, h, 0:D], data=y_h,
                                                  op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=t1[0:_PM_P, h, 0:D])
                        nisa.scalar_tensor_tensor(dst=dv_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                                  op0=nl.multiply, operand0=ab2[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=t2[0:_PM_P, h, 0:D])
                _pm_seq_store(dy_out, dy_sb, b, H, T, D)
                _pm_seq_store(dv_out, dv_sb, b, H, T, D)
        if v is None:
            return dy_out
        return dy_out, dv_out


if _NKI_AVAILABLE:

    # Fused head-merge + out-projection: y in PM layout [B, H, T, D] (partition p, tile j holds token
    # j*128+p of each (b, h)), W [C, C] bf16. out[b*T + t, :] = merge(y)[t] @ W^T.
    _PJ_P = 128

    @nki.jit
    def proj_pm_fwd(y, w):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        out = nl.ndarray((B * T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        # W^T resident: wt[k, kb, n] = W[n, kb*128 + k]
        wt = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        for nt in range(KB):
            wn = nl.ndarray((_PJ_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PJ_P:(nt + 1) * _PJ_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P],
                                      data=wn[0:_PJ_P, (g0 + i) * _PJ_P:(g0 + i + 1) * _PJ_P],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=wt[0:_PJ_P, g0:g0 + m, nt * _PJ_P:(nt + 1) * _PJ_P],
                                 src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
        b_per = B // npr
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                # merged rows [128 tokens, C]: head h occupies columns h*D..; token t = j*128 + p
                xm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,
                              src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D))
                xt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=y.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tx = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=y.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tx[0:_PJ_P, i, 0:_PJ_P], data=xm[0:_PJ_P, g0 + i, 0:D],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tx[0:_PJ_P, 0:m, 0:_PJ_P],
                                     engine=nisa.vector_engine)
                ys = nl.ndarray((_PJ_P, C), dtype=y.dtype, buffer=nl.sbuf)
                for nb in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=xt[0:_PJ_P, kb, 0:_PJ_P],
                                       moving=wt[0:_PJ_P, kb, nb * 512:(nb + 1) * 512], accumulate=kb > 0)
                    nisa.activation(dst=ys[0:_PJ_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps)
                row0 = bb * T + j * _PJ_P
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=out[row0:row0 + _PJ_P, 0:C], src=ys)
        return out


    @nki.jit
    def proj_pm_bwd(dy, y, w):
        """Backward of proj_pm_fwd: dy_pm [B,H,T,D] = unmerge(dy @ W) (bf16) and dW = bf16(dy^T merge(y)) as fp32.

        Programs split batches for the input gradient and output rows (N halves) for the weight
        gradient; merge(y) rows are gathered straight from the PM layout in both loops.
        """
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        dy_pm = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dw = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        # W natural layout resident: wn[n, nb, k] = W[nb*128 + n, k]
        wn = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn,
                      src=w.ap(pattern=[[C, _PJ_P], [_PJ_P * C, KB], [1, C]], offset=0))
        b_per = B // npr
        # ---- input gradient: d_merged = dy @ W, scattered back to PM ----
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                row0 = bb * T + j * _PJ_P
                dys = nl.ndarray((_PJ_P, C), dtype=dy.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, 0:C])
                dyt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=dy.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=dy.dtype, buffer=nl.psum)
                    for i in range(m):
                        nb = g0 + i
                        nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=dys[0:_PJ_P, nb * _PJ_P:(nb + 1) * _PJ_P],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=dyt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P],
                                     engine=nisa.vector_engine)
                dm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for kc in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for nb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=dyt[0:_PJ_P, nb, 0:_PJ_P],
                                       moving=wn[0:_PJ_P, nb, kc * 512:(kc + 1) * 512], accumulate=nb > 0)
                    nisa.activation(dst=dm.ap(pattern=[[H * D, _PJ_P], [1, 512]], offset=kc * 512), op=nl.copy, data=ps)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                              dst=dy_pm.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D),
                              src=dm)
        # ---- weight gradient: dW[n, k] = sum_t dy[t, n] merge(y)[t, k]; program owns n-half ----
        # One pass per 512-column block of merge(y): n_tiles fp32 PSUM banks live per pass (4 at width
        # 1024, 6 at 1536; holding all C // 512 blocks at once needs 18 of the 8 banks at 1536). Every
        # dW element accumulates the same (bb, j) sequence as before, so results are unchanged.
        n_per = C // npr
        n0 = pid * n_per
        n_tiles = n_per // _PJ_P
        HK = 512 // D
        for kc in range(C // 512):
            acc = []
            for ni in range(n_tiles):
                ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=ps, value=0.0)
                acc.append(ps)
            for bb in range(B):
                for j in range(NT):
                    row0 = bb * T + j * _PJ_P
                    dys = nl.ndarray((_PJ_P, n_per), dtype=dy.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, n0:n0 + n_per])
                    xm = nl.ndarray((_PJ_P, HK, D), dtype=y.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,
                                  src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, HK], [1, D]],
                                           offset=bb * H * T * D + kc * HK * T * D + j * D),
                                  engine=nisa.engine.scalar)
                    for ni in range(n_tiles):
                        nisa.nc_matmul(dst=acc[ni], stationary=dys[0:_PJ_P, ni * _PJ_P:(ni + 1) * _PJ_P],
                                       moving=xm.ap(pattern=[[HK * D, _PJ_P], [1, 512]], offset=0),
                                       accumulate=True)
            for ni in range(n_tiles):
                o = nl.ndarray((_PJ_P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=o, op=nl.copy, data=acc[ni])
                o32 = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o32, src=o, engine=nisa.vector_engine)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                              dst=dw[n0 + ni * _PJ_P:n0 + (ni + 1) * _PJ_P, kc * 512:(kc + 1) * 512], src=o32)
        return dy_pm, dw


    @nki.jit
    def proj_pm_bwd_into(dy, y, w, dw):
        """(spdc) R119_SPDC_PROJ_INTO: proj_pm_bwd writing dW into `dw` (fp32 [C, C], the packed gradient view) instead of a new tensor; returns dy_pm only. Backward of proj_pm_fwd: dy_pm [B,H,T,D] = unmerge(dy @ W) (bf16) and dW = bf16(dy^T merge(y)) as fp32.

        Programs split batches for the input gradient and output rows (N halves) for the weight
        gradient; merge(y) rows are gathered straight from the PM layout in both loops.
        """
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        dy_pm = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        kernel_assert(tuple(dw.shape) == (C, C), f"(spdc) dw must be [{C}, {C}]")
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        # W natural layout resident: wn[n, nb, k] = W[nb*128 + n, k]
        wn = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn,
                      src=w.ap(pattern=[[C, _PJ_P], [_PJ_P * C, KB], [1, C]], offset=0))
        b_per = B // npr
        # ---- input gradient: d_merged = dy @ W, scattered back to PM ----
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                row0 = bb * T + j * _PJ_P
                dys = nl.ndarray((_PJ_P, C), dtype=dy.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, 0:C])
                dyt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=dy.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=dy.dtype, buffer=nl.psum)
                    for i in range(m):
                        nb = g0 + i
                        nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=dys[0:_PJ_P, nb * _PJ_P:(nb + 1) * _PJ_P],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=dyt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P],
                                     engine=nisa.vector_engine)
                dm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for kc in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for nb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=dyt[0:_PJ_P, nb, 0:_PJ_P],
                                       moving=wn[0:_PJ_P, nb, kc * 512:(kc + 1) * 512], accumulate=nb > 0)
                    nisa.activation(dst=dm.ap(pattern=[[H * D, _PJ_P], [1, 512]], offset=kc * 512), op=nl.copy, data=ps)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                              dst=dy_pm.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D),
                              src=dm)
        # ---- weight gradient: dW[n, k] = sum_t dy[t, n] merge(y)[t, k]; program owns n-half ----
        # One pass per 512-column block of merge(y): n_tiles fp32 PSUM banks live per pass (4 at width
        # 1024, 6 at 1536; holding all C // 512 blocks at once needs 18 of the 8 banks at 1536). Every
        # dW element accumulates the same (bb, j) sequence as before, so results are unchanged.
        n_per = C // npr
        n0 = pid * n_per
        n_tiles = n_per // _PJ_P
        HK = 512 // D
        for kc in range(C // 512):
            acc = []
            for ni in range(n_tiles):
                ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=ps, value=0.0)
                acc.append(ps)
            for bb in range(B):
                for j in range(NT):
                    row0 = bb * T + j * _PJ_P
                    dys = nl.ndarray((_PJ_P, n_per), dtype=dy.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, n0:n0 + n_per])
                    xm = nl.ndarray((_PJ_P, HK, D), dtype=y.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,
                                  src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, HK], [1, D]],
                                           offset=bb * H * T * D + kc * HK * T * D + j * D),
                                  engine=nisa.engine.scalar)
                    for ni in range(n_tiles):
                        nisa.nc_matmul(dst=acc[ni], stationary=dys[0:_PJ_P, ni * _PJ_P:(ni + 1) * _PJ_P],
                                       moving=xm.ap(pattern=[[HK * D, _PJ_P], [1, 512]], offset=0),
                                       accumulate=True)
            for ni in range(n_tiles):
                o = nl.ndarray((_PJ_P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=o, op=nl.copy, data=acc[ni])
                o32 = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o32, src=o, engine=nisa.vector_engine)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                              dst=dw[n0 + ni * _PJ_P:n0 + (ni + 1) * _PJ_P, kc * 512:(kc + 1) * 512], src=o32)
        return dy_pm


# 82: fused block kernels. The residual glue rides inside the GEMM kernels next to it, so its
# operands never round-trip through HBM and its launches disappear:
#   forward  proj_addnorm_pm_fwd = head merge + out-projection + (r + a) + RMSNorm
# Per-row arithmetic is the replaced kernels' instruction sequence, so results are bitwise equal.
if _NKI_AVAILABLE:

    @nki.jit
    def proj_addnorm_pm_fwd(y, w, r):
        """proj_pm_fwd with add_norm_fwd as its epilogue (82): a = bf16(merge(y) @ W^T) stays in SBUF;
        r2 = bf16(r + a), h2 = bf16(r2*rstd) exactly as add_norm_fwd computes them per row.

        Returns r2, h2 [B*T, C] and rstd [B*T, 1] fp32 in row order, as add_norm_fwd (add_norm_bwd3 reads it).
        """
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        r2_out = nl.ndarray((B * T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        h2_out = nl.ndarray((B * T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((B * T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        # W^T resident: wt[k, kb, n] = W[n, kb*128 + k]
        wt = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        for nt in range(KB):
            wn = nl.ndarray((_PJ_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PJ_P:(nt + 1) * _PJ_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P],
                                      data=wn[0:_PJ_P, (g0 + i) * _PJ_P:(g0 + i + 1) * _PJ_P],
                                      engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=wt[0:_PJ_P, g0:g0 + m, nt * _PJ_P:(nt + 1) * _PJ_P],
                                 src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
        b_per = B // npr
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((_PJ_P, b_per * NT), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((_PJ_P, b_per * NT), dtype=nl.float32, buffer=nl.sbuf)
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                # merged rows [128 tokens, C]: head h occupies columns h*D..; token t = j*128 + p
                xm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,
                              src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D))
                xt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=y.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tx = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=y.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tx[0:_PJ_P, i, 0:_PJ_P], data=xm[0:_PJ_P, g0 + i, 0:D],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tx[0:_PJ_P, 0:m, 0:_PJ_P],
                                     engine=nisa.vector_engine)
                ys = nl.ndarray((_PJ_P, C), dtype=y.dtype, buffer=nl.sbuf)
                for nb in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=xt[0:_PJ_P, kb, 0:_PJ_P],
                                       moving=wt[0:_PJ_P, kb, nb * 512:(nb + 1) * 512], accumulate=kb > 0)
                    nisa.activation(dst=ys[0:_PJ_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps)
                row0 = bb * T + j * _PJ_P
                rs = nl.ndarray((_PJ_P, C), dtype=r.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rs, src=r[row0:row0 + _PJ_P, 0:C],
                              engine=nisa.engine.scalar)
                # add_norm_fwd: r2 = bf16(r + a) (all-bf16 VectorE add), then _norm_chunk on one slot
                r2s = nl.ndarray((_PJ_P, C), dtype=r.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=r2s, data1=rs, data2=ys, op=nl.add)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r2_out[row0:row0 + _PJ_P, 0:C], src=r2s)
                h2s = nl.ndarray((_PJ_P, C), dtype=r.dtype, buffer=nl.sbuf)
                _norm_chunk(r2s, h2s, bi * NT + j, 1, C, sumsq_all, rstd_all, eps_sb)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=h2_out[row0:row0 + _PJ_P, 0:C], src=h2s)
        # rstd_all[p, s] is row (pid*b_per*NT + s)*128 + p: one strided store into row order
        nisa.dma_copy(dst=rstd_out.ap(pattern=[[1, _PJ_P], [_PJ_P, b_per * NT]], offset=pid * b_per * NT * _PJ_P),
                      src=rstd_all)
        return r2_out, h2_out, rstd_out


class _ProjAddNormMlp(torch.autograd.Function):
    """(82) out = r2 + MLP(h2), (r2, h2) = add_norm(r, proj(merge(y))): _ProjPM, _AddNorm and _Fp8Mlp as
    one unit. Forward: proj_addnorm_pm_fwd + mlp8_fwd_y. Backward: the replaced units' kernels in the
    same order (an add-norm epilogue on the FP8 MLP dgrad measured slower; that kernel has no engine slack)."""

    @staticmethod
    def forward(ctx, y, wp, r, w1, w2):
        wpb = _FP8_PREP_CACHE.get(id(wp))
        if wpb is None:
            wpb = wp.to(torch.bfloat16)
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, w2b, sc = cached if cached is not None else _COMPILED_FP8_PREP(w1, w2)
        r2, h2, rstd = proj_addnorm_pm_fwd[2](y, wpb, r)
        ctx.keep_r = id(w1) in _KEEP_R_IDS   # (spd1) R119_SPD1_KEEP_R: mlp8_fwd stores r, the backward reads it
        if ctx.keep_r:
            out, rr = mlp8_fwd[2](h2, r2, w1b, w2b, sc)
            ctx.save_for_backward(y, wpb, r2, h2, rstd, w1b, w2b, sc, rr)
        else:
            out = mlp8_fwd_y[2](h2, r2, w1b, w2b, sc)
            ctx.save_for_backward(y, wpb, r2, h2, rstd, w1b, w2b, sc)
        ctx.ws = (wp, w1, w2)
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.keep_r:
            y, wpb, r2, h2, rstd, w1b, w2b, sc, rr = ctx.saved_tensors
        else:
            y, wpb, r2, h2, rstd, w1b, w2b, sc = ctx.saved_tensors
        g = dout.contiguous()
        if not ctx.keep_r:
            rr = mlp8_hidden[2](h2, w1b, sc)
        dx, dh = mlp8_bwd_lean[2](g, rr, w1b, w2b, sc)
        wp, w1, w2 = ctx.ws
        if SPDB_WSUM or SPDC_WGRAD_INTO or SPDC_PROJ_INTO:   # (spd3) the islands / kernels write the packed views
            if SPDB_WSUM:   # (spdB) partials summed straight into the packed views
                gw1, gw2 = spdb_mlp_wgrad(g, h2, rr, dh, w1, w2)
            else:           # (spdC) R119_SPDC_WGRAD_INTO (spd2's island + _wgrad_out when it is off)
                gw1, gw2 = spdc_mlp_wgrad(w1, w2, g, h2, rr, dh)
            ga = (add_norm_bwd3 if NORM_BWD_V3 else add_norm_bwd)[2](dx, g, r2, rstd)
            dy_pm, gwp = spdc_proj_bwd(wp, ga, y, wpb)   # (spdC) R119_SPDC_PROJ_INTO (else proj_pm_bwd + _wgrad_out)
            return dy_pm, gwp, ga, gw1, gw2
        dw1, dw2 = _COMPILED_FP8_BWD(g, h2, rr, dh)
        ga = (add_norm_bwd3 if NORM_BWD_V3 else add_norm_bwd)[2](dx, g, r2, rstd)
        dy_pm, dwp = proj_pm_bwd[2](ga, y, wpb)
        return dy_pm, _wgrad_out(wp, dwp), ga, _wgrad_out(w1, dw1), _wgrad_out(w2, dw2)


class _ProjPM(torch.autograd.Function):
    """Head-merge + out-projection from the PM attention output, as one NKI kernel each way."""

    @staticmethod
    def forward(ctx, y, weight):
        wb = _FP8_PREP_CACHE.get(id(weight))
        if wb is None:
            wb = weight.to(torch.bfloat16)
        ctx.save_for_backward(y, wb)
        ctx.w = weight
        return proj_pm_fwd[2](y, wb)

    @staticmethod
    def backward(ctx, dout):
        y, wb = ctx.saved_tensors
        return spdc_proj_bwd(ctx.w, dout.reshape(-1, dout.shape[-1]).contiguous(), y, wb)   # (spdC) R119_SPDC_PROJ_INTO


class _Fp8QkvRopePM(torch.autograd.Function):
    """_Fp8QkvRope with PM outputs (q, k, v are PM [B, H, T, D] tensors)."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d):
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.w = w
        # (92, from 88) a constant (1, 1) lambda (Engram-gated memory value) needs neither ve nor dlam in the backward:
        # the per-block gated value tensors are not kept (13 x 50 MB at device batch 16)
        ctx.lam_const = lam is not None and not lam.requires_grad
        vs = ((lam32,) if ctx.lam_const else (ve, lam32)) if ve is not None else ()
        ctx.save_for_backward(x, wb, sc, *vs, q, k, rstd, cos2d, sin2d)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = list(ctx.saved_tensors)
        x, wb, sc = saved.pop(0), saved.pop(0), saved.pop(0)
        if ctx.has_ve:
            ve = None if ctx.lam_const else saved.pop(0)
            lam32 = saved.pop(0)
        q, k, rstd, cos2d, sin2d = saved
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve and ctx.lam_const:
            # lambda = (1, 1): dW is the plain QKV weight gradient and dve the v-row gradient
            c = g.shape[1] // 3
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            return dx, spdc_lin8_wgrad(ctx.w, g, x), g[:, 2 * c:], None, None, None   # (spdC) R119_SPDC_WGRAD_INTO
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            gw, dve, dlam = spdc_veqkv_wgrad(ctx.w, g, x, ve, lam32, wb)
            return dx, gw, dve, dlam, None, None
        return lin8_bwd_v[2](g, wb, sc), spdc_lin8_wgrad(ctx.w, g, x), None, None, None, None


class _MixQkvPM(torch.autograd.Function):
    """(82) _MixNorm + _Fp8QkvRopePM as one unit: (r, q, k, v) from (x, x0, skip) with one forward kernel
    (mix_lin8rope_fwd_pm); the backward runs the two replaced units' kernels in their autograd order."""

    @staticmethod
    def forward(ctx, x, x0, skip, s, w, ve, lam, cos2d, sin2d):
        s = s.contiguous()
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        r, h, rstd_m, q, k, v, rstd = mix_lin8rope_fwd_pm[2](x, x0, skip, s, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_skip = skip is not None
        ctx.has_ve = ve is not None
        ctx.w = w
        ctx.keys = (x.data_ptr(), x0.data_ptr(), None if skip is None else skip.data_ptr())
        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, r, rstd_m, h, wb, sc,
                              *((ve, lam32) if ve is not None else ()), q, k, rstd, cos2d, sin2d)
        return r, q, k, v

    @staticmethod
    def backward(ctx, dr, dq, dk, dv):
        saved = ctx.saved_tensors
        x, x0, skip, s, r, rstd_m, h, wb, sc = saved[:9]
        if ctx.has_ve:
            ve, lam32, q, k, rstd, cos2d, sin2d = saved[9:]
        else:
            q, k, rstd, cos2d, sin2d = saved[9:]
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve:
            dh = lin8ve_bwd_v[2](g, wb, sc, lam32)
            dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, h, ve, lam32, wb)
        else:
            dh = lin8_bwd_v[2](g, wb, sc)
            dw, dve, dlam = _COMPILED_LIN8_BWD(g, h), None, None
        dx, dx0, dskip, ds = _mix_norm_backward(ctx.keys, ctx.has_skip, x, x0, skip, s, r, rstd_m, dr, dh)
        return dx, dx0, dskip, ds, _wgrad_out(ctx.w, dw), dve, dlam, None, None


class _Proj8PM(torch.autograd.Function):
    """merge (+XSA) + out-projection from PM attention output in one FP8 NKI kernel pair (#2).

    Replaces _MergePM/_XsaMergePM + the compiled bf16 out-projection. The weight gradient
    stays the compiled bf16 `dy^T m` on the merged input the forward kernel saves."""

    @staticmethod
    def forward(ctx, y, v, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        y = y.contiguous()
        v = None if v is None else v.contiguous()
        out, m = proj8_fwd_pm[2](y, v, wb, sc)
        ctx.has_v = v is not None
        ctx.save_for_backward(m, wb, sc, y, *((v,) if v is not None else ()))
        return out

    @staticmethod
    def backward(ctx, dout):
        m, wb, sc, y, *rest = ctx.saved_tensors
        g = dout.contiguous()
        dw = _COMPILED_LIN8_BWD(g.view(-1, g.shape[-1]), m.view(-1, m.shape[-1]))
        if ctx.has_v:
            dy, dv = proj8_bwd_pm[2](g, wb, sc, y, rest[0])
            return dy, dv, dw
        return proj8_bwd_pm[2](g, wb, sc, y, None), None, dw


class _FastAttentionPM(torch.autograd.Function):
    """_FastAttention on PM q, k, v; returns PM o. (96) doc: None (plain causal, the unchanged kernels) or fp32 [B, S]
    document ids in natural position order (intra-document masking, fa_attn_fwd_pm_doc / fa_attn_bwd_pm2_doc)."""

    @staticmethod
    def forward(ctx, q, k, v, scale, doc=None):
        b, h, s, d = q.shape
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        ctx.scale = scale
        ctx.rebuild_t = doc is None and HBM_ATTN_T and ATTN_BWD_PSUM
        if ctx.rebuild_t:   # (hbm1) no Q^T/K^T/V^T kept: 3 x [BH, D, S] per layer
            o, lse = fa_attn_fwd_pm_not[2](q3, k3, v3, scale)
            ctx.save_for_backward(q3, k3, v3, o, lse)
        elif doc is None:
            o, lse, qT, kT, vT = fa_attn_fwd_pm[2](q3, k3, v3, scale)
            ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT)
        else:
            assert doc.shape == (b, s) and doc.dtype == torch.float32, (doc.shape, doc.dtype)
            assert ATTN_BWD_PSUM, "(96) the masked backward is fa_attn_bwd_pm2_doc (ATTN_BWD_PSUM)"
            o, lse, qT, kT, vT = fa_attn_fwd_pm_doc[2](q3, k3, v3, scale, doc)
            ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT, doc)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        if ctx.rebuild_t:   # (hbm1)
            q3, k3, v3, o, lse = ctx.saved_tensors
            b, h, s, d = dout.shape
            dy = dout.contiguous().view(b * h, s, d)
            dq, dk, dv = fa_attn_bwd_pm2_t[2](q3, k3, v3, o, dy, lse, ctx.scale)
            return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None, None
        q3, k3, v3, o, lse, qT, kT, vT, *doc = ctx.saved_tensors
        b, h, s, d = dout.shape
        dy = dout.contiguous().view(b * h, s, d)
        if doc:
            dq, dk, dv = fa_attn_bwd_pm2_doc[2](q3, k3, v3, o, dy, lse, ctx.scale, qT, kT, vT, doc[0])
        else:
            dq, dk, dv = (fa_attn_bwd_pm2 if ATTN_BWD_PSUM else fa_attn_bwd_pm)[2](q3, k3, v3, o, dy, lse, ctx.scale, qT, kT, vT)
        return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None, None


class _XsaMergePM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, v):
        y, v = y.contiguous(), v.contiguous()
        ctx.save_for_backward(y, v)
        return xsa_merge_fwd_pm[2](y, v)

    @staticmethod
    def backward(ctx, dout):
        y, v = ctx.saved_tensors
        return xsa_merge_bwd_pm[2](dout.contiguous(), y, v)


class _MergePM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y):
        return merge_fwd_pm[2](y.contiguous())

    @staticmethod
    def backward(ctx, dout):
        return merge_bwd_pm[2](dout.contiguous())


def to_pm(x: torch.Tensor) -> torch.Tensor:
    """[B, H, T, D] natural -> PM memory (as a [B, H, T, D]-shaped tensor). Test helper."""
    b, h, t, d = x.shape
    return x.reshape(b, h, t // 128, 128, d).transpose(2, 3).contiguous().view(b, h, t, d)


def from_pm(x: torch.Tensor) -> torch.Tensor:
    b, h, t, d = x.shape
    return x.reshape(b, h, 128, t // 128, d).transpose(2, 3).contiguous().view(b, h, t, d)


def _qkv_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight.to(x.dtype))


def _head_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(norm(x), weight.to(x.dtype))


# NKI token-embedding backward (training only): dW = onehot(idx)^T @ grad on the tensor
# engine with the one-hot built on-chip and fp32 PSUM accumulation -- exact, and ~7x
# faster than the eager scatter-add, which serialises on repeated token ids.
if _NKI_AVAILABLE:

    _emb_P_TILE = 128
    _emb_PSUM_FREE = 512  # fp32 elements per PSUM bank per partition
    _emb_PSUM_BANKS = 8


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _emb_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _emb_div_ceil(n, d):
        return (n + d - 1) // d


    def _emb__program_shard(num_items):
        """Return (first_item, item_count) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _emb_div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = max(0, min(per_prog, num_items - first_item))
        return first_item, item_count


    def _emb__load_ids(idx, n_tiles):
        """ids_f[p, t] = float(idx[p * n_tiles + t]), fp32 [128, n_tiles] (exact for ids < 2^24)."""
        ids_i = nl.ndarray((_emb_P_TILE, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids_i, src=idx.ap(pattern=[[n_tiles, _emb_P_TILE], [1, n_tiles]], offset=0))
        ids_f = nl.ndarray((_emb_P_TILE, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ids_f, src=ids_i)
        return ids_f


    def _emb__group_iota(vocab_base, width):
        """fp32 [128, width] tile with value vocab_base + j in column j (every partition)."""
        iota_sb = nl.ndarray((_emb_P_TILE, width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=iota_sb, pattern=[[1, width]], offset=vocab_base, channel_multiplier=0)
        return iota_sb


    # ----------------------------------------------------------------------------
    # kernel
    # ----------------------------------------------------------------------------
    @nki.jit
    def embedding_bwd(idx, grad, vocab=8192, blocks_per_group=0, tiles_per_dma=4):
        """dW = onehot(idx)^T @ grad with fp32 accumulation, computed on TensorE.

        Args:
            idx: int32 [N], token ids in [0, vocab). Repeats of any multiplicity allowed.
                Out-of-range ids contribute nothing (they match no one-hot column).
            grad: bf16 [N, D], row-major contiguous.
            vocab: number of embedding rows V (trace-time int, multiple of 128).
            blocks_per_group: 128-row vocab blocks accumulated in PSUM per pass over
                grad
                0 selects the PSUM maximum 8 // ceil(D / 512).
            tiles_per_dma: 128-token tiles fetched per grad DMA (must divide N / 128).

        Returns:
            dW: fp32 [vocab, D].

        Notes:
            SPMD: `embedding_bwd[2](...)` gives each program a contiguous half of the
            vocab blocks
            each program streams all of grad once per vocab group.
        """
        _emb_kernel_assert(len(idx.shape) == 1, f"idx must be 1D [N], got {tuple(idx.shape)}")
        _emb_kernel_assert(len(grad.shape) == 2, f"grad must be 2D [N, D], got {tuple(grad.shape)}")
        N, D = grad.shape
        _emb_kernel_assert(idx.shape[0] == N, f"idx has {idx.shape[0]} ids but grad has {N} rows")
        _emb_kernel_assert(N % _emb_P_TILE == 0, f"N={N} must be a multiple of {_emb_P_TILE}")
        _emb_kernel_assert(vocab % _emb_P_TILE == 0, f"vocab={vocab} must be a multiple of {_emb_P_TILE}")
        _emb_kernel_assert(vocab < (1 << 24), f"vocab={vocab} too large for exact fp32 id compare")
        n_tiles = N // _emb_P_TILE
        _emb_kernel_assert(n_tiles % tiles_per_dma == 0,
                      f"tiles_per_dma={tiles_per_dma} must divide N/128={n_tiles}")
        n_dchunks = _emb_div_ceil(D, _emb_PSUM_FREE)
        _emb_kernel_assert(n_dchunks <= _emb_PSUM_BANKS, f"D={D} needs more than {_emb_PSUM_BANKS} PSUM banks")
        group = blocks_per_group if blocks_per_group > 0 else _emb_PSUM_BANKS // n_dchunks
        _emb_kernel_assert(group * n_dchunks <= _emb_PSUM_BANKS,
                      f"blocks_per_group={group} x {n_dchunks} D-chunks exceeds {_emb_PSUM_BANKS} PSUM banks")

        dW = nl.ndarray((vocab, D), dtype=nl.float32, buffer=nl.shared_hbm)

        first_blk, blk_count = _emb__program_shard(vocab // _emb_P_TILE)
        ids_f = _emb__load_ids(idx, n_tiles)
        n_groups = _emb_div_ceil(blk_count, group)
        n_dma = n_tiles // tiles_per_dma

        for grp in range(n_groups):
            blk0 = first_blk + grp * group
            nb = min(group, first_blk + blk_count - blk0)
            width = nb * _emb_P_TILE
            iota_g = _emb__group_iota(int(blk0 * _emb_P_TILE), width)  # device iota wants an int offset

            acc = []
            for b in range(nb):
                row = []
                for c in range(n_dchunks):
                    csz = min(_emb_PSUM_FREE, D - c * _emb_PSUM_FREE)
                    row.append(nl.ndarray((_emb_P_TILE, csz), dtype=nl.float32, buffer=nl.psum))
                acc.append(row)

            for d_idx in nl.affine_range(n_dma):
                t0 = d_idx * tiles_per_dma
                # grad rows {p*T + t0 + i}, i < tiles_per_dma: contiguous per partition
                g_sb = nl.ndarray((_emb_P_TILE, tiles_per_dma * D), dtype=grad.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_sb, src=grad.ap(pattern=[[n_tiles * D, _emb_P_TILE],
                                                             [1, tiles_per_dma * D]],
                                                    offset=t0 * D))
                for i in range(tiles_per_dma):
                    t = t0 + i
                    oh = nl.ndarray((_emb_P_TILE, width), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=oh, data=iota_g, op0=nl.equal,
                                       operand0=ids_f[0:_emb_P_TILE, t:t + 1])
                    for b in range(nb):
                        for c in range(n_dchunks):
                            c0 = c * _emb_PSUM_FREE
                            csz = min(_emb_PSUM_FREE, D - c0)
                            nisa.nc_matmul(dst=acc[b][c],
                                           stationary=oh[0:_emb_P_TILE, b * _emb_P_TILE:(b + 1) * _emb_P_TILE],
                                           moving=g_sb[0:_emb_P_TILE, i * D + c0:i * D + c0 + csz],
                                           accumulate=(t > 0))

            for b in range(nb):
                out_sb = nl.ndarray((_emb_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(n_dchunks):
                    c0 = c * _emb_PSUM_FREE
                    csz = min(_emb_PSUM_FREE, D - c0)
                    nisa.tensor_copy(dst=out_sb[0:_emb_P_TILE, c0:c0 + csz], src=acc[b][c])
                v0 = (blk0 + b) * _emb_P_TILE
                nisa.dma_copy(dst=dW[v0:v0 + _emb_P_TILE, 0:D], src=out_sb)

        return dW

    @nki.jit
    def embedding_bwd8(idx, grad, scales, vocab=8192, tiles_per_dma=4):
        """embedding_bwd with FP8 double-row matmuls (#6): dW = onehot(idx)^T @ grad.

        The one-hot is exact in FP8. grad is quantised with ONE global scale s = scales[0]
        (a per-token scale would not factor out of the sum over tokens); the fp32 PSUM
        result is multiplied by scales[1] = 1/s on eviction. Pairs of 128-token tiles form
        the K=256 contraction of each double-row matmul."""
        N, D = grad.shape
        n_tiles = N // _emb_P_TILE
        n_dchunks = _emb_div_ceil(D, _emb_PSUM_FREE)
        group = _emb_PSUM_BANKS // n_dchunks
        _emb_kernel_assert(tiles_per_dma % 2 == 0 and n_tiles % tiles_per_dma == 0, "tiles_per_dma must be even and divide N/128")
        dW = nl.ndarray((vocab, D), dtype=nl.float32, buffer=nl.shared_hbm)
        sc = nl.ndarray((_emb_P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _emb_P_TILE], [1, 2]], offset=0))
        first_blk, blk_count = _emb__program_shard(vocab // _emb_P_TILE)
        ids_f = _emb__load_ids(idx, n_tiles)
        n_groups = _emb_div_ceil(blk_count, group)
        n_dma = n_tiles // tiles_per_dma
        for grp in range(n_groups):
            blk0 = first_blk + grp * group
            nb = min(group, first_blk + blk_count - blk0)
            width = nb * _emb_P_TILE
            iota_g = _emb__group_iota(int(blk0 * _emb_P_TILE), width)
            acc = []
            for b in range(nb):
                row = []
                for c in range(n_dchunks):
                    csz = min(_emb_PSUM_FREE, D - c * _emb_PSUM_FREE)
                    row.append(nl.ndarray((_emb_P_TILE, csz), dtype=nl.float32, buffer=nl.psum))
                acc.append(row)
            for d_idx in nl.affine_range(n_dma):
                t0 = d_idx * tiles_per_dma
                g_sb = nl.ndarray((_emb_P_TILE, tiles_per_dma * D), dtype=grad.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_sb, src=grad.ap(pattern=[[n_tiles * D, _emb_P_TILE], [1, tiles_per_dma * D]],
                                                    offset=t0 * D))
                g8 = nl.ndarray((_emb_P_TILE, tiles_per_dma, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                nisa.activation(dst=g8, op=nl.copy, data=g_sb.ap(pattern=[[tiles_per_dma * D, _emb_P_TILE], [D, tiles_per_dma], [1, D]], offset=0),
                                scale=sc[0:_emb_P_TILE, 0:1])
                oh = nl.ndarray((_emb_P_TILE, tiles_per_dma, width), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for i in range(tiles_per_dma):
                    t = t0 + i
                    nisa.tensor_scalar(dst=oh[0:_emb_P_TILE, i, 0:width], data=iota_g, op0=nl.equal,
                                       operand0=ids_f[0:_emb_P_TILE, t:t + 1])
                for j in range(tiles_per_dma // 2):
                    for b in range(nb):
                        for c in range(n_dchunks):
                            c0 = c * _emb_PSUM_FREE
                            csz = min(_emb_PSUM_FREE, D - c0)
                            nisa.nc_matmul(dst=acc[b][c],
                                           stationary=oh[0:_emb_P_TILE, 2 * j:2 * j + 2, b * _emb_P_TILE:(b + 1) * _emb_P_TILE],
                                           moving=g8[0:_emb_P_TILE, 2 * j:2 * j + 2, c0:c0 + csz],
                                           perf_mode=nisa.matmul_perf_mode.double_row,
                                           accumulate=(t0 + 2 * j > 0))
            for b in range(nb):
                out_sb = nl.ndarray((_emb_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(n_dchunks):
                    c0 = c * _emb_PSUM_FREE
                    csz = min(_emb_PSUM_FREE, D - c0)
                    nisa.activation(dst=out_sb[0:_emb_P_TILE, c0:c0 + csz], op=nl.copy, data=acc[b][c],
                                    scale=sc[0:_emb_P_TILE, 1:2])
                v0 = (blk0 + b) * _emb_P_TILE
                nisa.dma_copy(dst=dW[v0:v0 + _emb_P_TILE, 0:D], src=out_sb)
        return dW

# NKI embedding RMSNorm + SmearGate (training only), forward and backward fused.
if _NKI_AVAILABLE:

    _sm_RMS_EPS = 1.1920928955078125e-07  # torch.finfo(torch.float32).eps, F.rms_norm default
    _sm_P_TILE = 128


    # ----------------------------------------------------------------------------
    # helpers (not jitted)
    # ----------------------------------------------------------------------------
    def _sm_kernel_assert(cond, msg):
        """Trace-time validation with a structured message."""
        # NKI rejects `raise` inside kernels; `assert` is the supported fatal check.
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"


    def _sm_div_ceil(n, d):
        return (n + d - 1) // d


    def _sm__program_shard(num_items):
        """Return (first_item, item_count, prog_id, num_progs) for this SPMD program."""
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _sm_div_ceil(num_items, num_progs)
        first_item = min(prog_id * per_prog, num_items)
        item_count = min(per_prog, num_items - first_item)
        return first_item, item_count, prog_id, num_progs


    def _sm__check_shapes(e, T):
        _sm_kernel_assert(len(e.shape) == 2, f"expected [N, D], got {tuple(e.shape)}")
        N, D = e.shape
        _sm_kernel_assert(T % _sm_P_TILE == 0, f"T={T} must be a multiple of {_sm_P_TILE}")
        _sm_kernel_assert(N % T == 0, f"N={N} must be a multiple of T={T}")
        return N, D


    def _sm__gate_tiles(gate, D):
        """g = sigmoid(gate) broadcast to [128, D] fp32 (partition-stride-0 DMA + ScalarE)."""
        _sm_kernel_assert(tuple(gate.shape) == (D,), f"gate must be [{D}], got {tuple(gate.shape)}")
        gate_sb = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gate_sb, src=gate.ap(pattern=[[0, _sm_P_TILE], [1, D]], offset=0))
        g_sb = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=g_sb, op=nl.sigmoid, data=gate_sb)
        return g_sb


    def _sm__eps_tile():
        eps_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_sm_RMS_EPS)
        return eps_sb


    def _sm__norm_rows(e_sb, eps_sb, D, x_sb, rstd_sb):
        """ScalarE only: rstd = rsqrt(mean(e^2)+eps)
        x = e*rstd (rounded to x_sb.dtype).

        Used for both the aligned and the shifted tile and for the backward
        recompute, so x and x_prev are bit-identical to each other and to fwd.
        """
        sq_junk = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        sumsq = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq_junk, op=nl.square, data=e_sb,
                               reduce_op=nl.add, reduce_res=sumsq)
        nisa.activation(dst=rstd_sb, op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
        nisa.activation(dst=x_sb, op=nl.copy, data=e_sb, scale=rstd_sb)


    # ----------------------------------------------------------------------------
    # 1. norm_smear_fwd
    # ----------------------------------------------------------------------------
    def _sm__fwd_tile(e, row0, seq_start, D, g_sb, eps_sb, out_hbm, write_x, x_hbm, rstd_hbm):
        """One 128-row tile. seq_start (trace-time bool): row0 is position 0."""
        e_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_sb, src=e[row0:row0 + _sm_P_TILE, 0:D])

        # second read of e, one row earlier
        ep_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        if seq_start:
            nisa.memset(dst=ep_sb[0:1, 0:D], value=0.0)
            nisa.dma_copy(dst=ep_sb[1:_sm_P_TILE, 0:D], src=e[row0:row0 + _sm_P_TILE - 1, 0:D])
        else:
            nisa.dma_copy(dst=ep_sb, src=e[row0 - 1:row0 + _sm_P_TILE - 1, 0:D])

        x_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        rstd_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        _sm__norm_rows(e_sb, eps_sb, D, x_sb, rstd_sb)
        xp_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        rstdp_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        _sm__norm_rows(ep_sb, eps_sb, D, xp_sb, rstdp_sb)

        # out = x + g*(x_prev - x), fp32, one rounding
        diff = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=diff, data1=xp_sb, data2=x_sb, op=nl.subtract)
        gdiff = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gdiff, data1=diff, data2=g_sb, op=nl.multiply)
        out_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=out_sb, data1=gdiff, data2=x_sb, op=nl.add)

        nisa.dma_copy(dst=out_hbm[row0:row0 + _sm_P_TILE, 0:D], src=out_sb)
        if write_x:
            nisa.dma_copy(dst=x_hbm[row0:row0 + _sm_P_TILE, 0:D], src=x_sb)
        nisa.dma_copy(dst=rstd_hbm[row0:row0 + _sm_P_TILE, 0:1], src=rstd_sb)


    @nki.jit
    def norm_smear_fwd(e, gate, T, return_x=True):
        """out = bf16(x + sigmoid(gate)*(x_prev - x)), x = bf16(rms_norm(e)).

        Args:
            e: bf16 [N, D] gathered embeddings, N = B*T.
            gate: fp32 [D] SmearGate logit.
            T: sequence length (trace-time int, multiple of 128).
            return_x: also write x (bf16 [N, D]). Not needed if the backward is
                given e (input_is_x=False), which saves a 2*N*D-byte HBM write.

        Returns:
            (out bf16 [N, D], x bf16 [N, D], rstd fp32 [N, 1]) if return_x,
            else (out, rstd).
        """
        N, D = _sm__check_shapes(e, T)
        n_tb = T // _sm_P_TILE

        out_hbm = nl.ndarray((N, D), dtype=e.dtype, buffer=nl.shared_hbm)
        x_hbm = nl.ndarray((N, D), dtype=e.dtype, buffer=nl.shared_hbm) if return_x else None
        rstd_hbm = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        g_sb = _sm__gate_tiles(gate, D)
        eps_sb = _sm__eps_tile()
        first_seq, seq_count, _, _ = _sm__program_shard(N // T)

        if seq_count > 0:
            for s_idx in nl.affine_range(seq_count):
                base = (first_seq + s_idx) * T
                _sm__fwd_tile(e, base, True, D, g_sb, eps_sb, out_hbm, return_x, x_hbm, rstd_hbm)
                if n_tb > 1:
                    for tb in nl.affine_range(n_tb - 1):
                        _sm__fwd_tile(e, base + (tb + 1) * _sm_P_TILE, False, D, g_sb, eps_sb,
                                  out_hbm, return_x, x_hbm, rstd_hbm)

        if return_x:
            return out_hbm, x_hbm, rstd_hbm
        return out_hbm, rstd_hbm


    # ----------------------------------------------------------------------------
    # 2. norm_smear_bwd
    # ----------------------------------------------------------------------------
    def _sm__bwd_tile(dout, src, rstd, row0, seq_end, input_is_x, D, g_sb, zero_row, acc, de_hbm):
        """One 128-row tile. seq_end (trace-time bool): row0+127 is position T-1."""
        do_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=do_sb, src=dout[row0:row0 + _sm_P_TILE, 0:D])
        # second read of dout, one row later
        dn_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        if seq_end:
            nisa.dma_copy(dst=dn_sb[0:_sm_P_TILE - 1, 0:D], src=dout[row0 + 1:row0 + _sm_P_TILE, 0:D])
            nisa.dma_copy(dst=dn_sb[_sm_P_TILE - 1:_sm_P_TILE, 0:D], src=zero_row)
        else:
            nisa.dma_copy(dst=dn_sb, src=dout[row0 + 1:row0 + _sm_P_TILE + 1, 0:D])

        src_sb = nl.ndarray((_sm_P_TILE, D), dtype=src.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=src_sb, src=src[row0:row0 + _sm_P_TILE, 0:D])
        rstd_sb = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rstd_sb, src=rstd[row0:row0 + _sm_P_TILE, 0:1])

        if input_is_x:
            x_sb = src_sb
        else:
            # ScalarE: recompute x = bf16(e*rstd), bit-identical to the forward
            x_sb = nl.ndarray((_sm_P_TILE, D), dtype=src.dtype, buffer=nl.sbuf)
            nisa.activation(dst=x_sb, op=nl.copy, data=src_sb, scale=rstd_sb)

        # smear backward (VectorE, fp32)
        ddiff = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ddiff, data1=dn_sb, data2=do_sb, op=nl.subtract)
        gdd = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gdd, data1=ddiff, data2=g_sb, op=nl.multiply)
        dx = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dx, data1=gdd, data2=do_sb, op=nl.add)

        # dgate partial: acc += x*ddiff (product on VectorE, accumulate on GpSimd)
        xdd = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xdd, data1=x_sb, data2=ddiff, op=nl.multiply)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=xdd, op=nl.add)

        # RMSNorm backward. y = src (e or x); dot = sum_d dx*y (VectorE product, ScalarE sum)
        prod = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dx, data2=src_sb, op=nl.multiply)
        junk = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        dot = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=junk, op=nl.copy, data=prod, reduce_op=nl.add, reduce_res=dot)

        coef = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        if input_is_x:
            # de = rstd*dx + x*coef, coef = -dot*rstd/D
            nisa.tensor_scalar(dst=coef, data=dot, op0=nl.multiply, operand0=rstd_sb,
                               op1=nl.multiply, operand1=-1.0 / D)
        else:
            # de = rstd*dx + e*coef, coef = -dot*rstd^3/D
            rstd3 = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rstd3, data1=rstd_sb, data2=rstd_sb, op=nl.multiply)
            nisa.tensor_tensor(dst=rstd3, data1=rstd3, data2=rstd_sb, op=nl.multiply)
            nisa.tensor_scalar(dst=coef, data=dot, op0=nl.multiply, operand0=rstd3,
                               op1=nl.multiply, operand1=-1.0 / D)
        # ScalarE: yc = y*coef ; VectorE: de = dx*rstd + yc (rounded to bf16)
        yc = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=yc, op=nl.copy, data=src_sb, scale=coef)
        de_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=de_sb, data=dx, op0=nl.multiply, operand0=rstd_sb,
                                  op1=nl.add, operand1=yc)

        nisa.dma_copy(dst=de_hbm[row0:row0 + _sm_P_TILE, 0:D], src=de_sb)


    @nki.jit
    def norm_smear_bwd(dout, e_or_x, rstd, gate, T, input_is_x=False):
        """Backward of norm_smear_fwd.

        Args:
            dout: bf16 [N, D] gradient of out.
            e_or_x: bf16 [N, D]. Either the embeddings e (default
            x is recomputed
                bit-identically on ScalarE and the norm backward uses e exactly, as
                eager autograd does) or the saved normed x (input_is_x=True
                the
                norm backward then uses xhat = bf16 x).
            rstd: fp32 [N, 1] from the forward.
            gate: fp32 [D].
            T: sequence length (trace-time int, multiple of 128).
            input_is_x: selects the meaning of e_or_x.

        Returns:
            de: bf16 [N, D].
            dgate: fp32 [D], fully reduced over all N rows. With kernel[2] the
                programs exchange [1, D] partials via sendrecv and each writes the
                identical total, so the caller does NOT sum anything.
        """
        N, D = _sm__check_shapes(dout, T)
        _sm_kernel_assert(tuple(e_or_x.shape) == (N, D), f"e_or_x must be [{N}, {D}]")
        _sm_kernel_assert(tuple(rstd.shape) == (N, 1), f"rstd must be [{N}, 1]")
        n_tb = T // _sm_P_TILE

        de_hbm = nl.ndarray((N, D), dtype=dout.dtype, buffer=nl.shared_hbm)
        dgate_hbm = nl.ndarray((D,), dtype=nl.float32, buffer=nl.shared_hbm)

        g_sb = _sm__gate_tiles(gate, D)
        zero_row = nl.ndarray((1, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.memset(dst=zero_row, value=0.0)
        acc = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)

        first_seq, seq_count, prog_id, num_progs = _sm__program_shard(N // T)
        if seq_count > 0:
            for s_idx in nl.affine_range(seq_count):
                base = (first_seq + s_idx) * T
                if n_tb > 1:
                    for tb in nl.affine_range(n_tb - 1):
                        _sm__bwd_tile(dout, e_or_x, rstd, base + tb * _sm_P_TILE, False, input_is_x, D,
                                  g_sb, zero_row, acc, de_hbm)
                _sm__bwd_tile(dout, e_or_x, rstd, base + (n_tb - 1) * _sm_P_TILE, True, input_is_x, D,
                          g_sb, zero_row, acc, de_hbm)

        # dgate = g(1-g) * sum over rows (cross-partition reduce, then across programs)
        total = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0,
                          send_to_rank=(1 - prog_id), recv_from_rank=(1 - prog_id))
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        # dsig = g - g^2 on partition 0
        g0 = g_sb[0:1, 0:D]
        g2 = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g2, data1=g0, data2=g0, op=nl.multiply)
        dsig = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dsig, data1=g0, data2=g2, op=nl.subtract)
        dgate_sb = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dgate_sb, data1=total, data2=dsig, op=nl.multiply)
        nisa.dma_copy(dst=dgate_hbm.ap(pattern=[[D, 1], [1, D]], offset=0), src=dgate_sb)

        return de_hbm, dgate_hbm

# NKI fused AdamW for the two large tables (training only). Inlined verbatim from
# aws-neuron/nki-library nkilib/experimental/optimizer/fused_adam.py (sha256 6ae83c22...),
# Copyright Amazon.com, Inc. or its affiliates, Apache License 2.0; helper names prefixed.
if _NKI_AVAILABLE:

    # Free-dim tile size. Needs ~5 SBUF tiles per iteration (p, g, ea, eas, t0).
    _adam__F_SIZE_BF16 = 4096
    _adam__F_SIZE_F32 = 2048


    def _adam__adam_tile_compute(
        param,
        grad,
        exp_avg,
        exp_avg_sq,
        max_exp_avg_sq,
        step_size,
        inv_bc2_sqrt,
        weight_decay,
        beta1,
        beta2,
        eps,
        one_minus_beta1,
        one_minus_beta2,
        decoupled_wd,
        amsgrad,
    ):
        """
        Pure Adam compute for one tile.

        All inputs/outputs are SBUF tensors. Performs the core Adam/AdamW/AMSGrad
        update computation including moment updates and parameter updates.

        Args:
            param (nl.ndarray): Parameter tensor in SBUF
            grad (nl.ndarray): Gradient tensor in SBUF
            exp_avg (nl.ndarray): First moment estimate in SBUF
            exp_avg_sq (nl.ndarray): Second moment estimate in SBUF
            max_exp_avg_sq (nl.ndarray): Max second moment (AMSGrad only) in SBUF
            step_size (nl.ndarray): Bias-corrected learning rate in SBUF
            inv_bc2_sqrt (nl.ndarray): Inverse bias correction sqrt in SBUF
            weight_decay (nl.ndarray): Weight decay factor in SBUF
            beta1 (float): First moment decay factor
            beta2 (float): Second moment decay factor
            eps (float): Epsilon for numerical stability
            one_minus_beta1 (float): 1 - beta1
            one_minus_beta2 (float): 1 - beta2
            decoupled_wd (bool): If True, use AdamW decoupled weight decay
            amsgrad (bool): If True, use AMSGrad variant

        Returns:
            tuple: (param, exp_avg, exp_avg_sq, max_exp_avg_sq) updated tensors
        """
        # Adam L2 reg: grad = grad + weight_decay * param
        if not decoupled_wd:
            nisa.scalar_tensor_tensor(
                dst=grad, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.add, operand1=grad
            )

        # First moment: exp_avg = beta1 * exp_avg + (1 - beta1) * grad
        temp0 = nl.ndarray(exp_avg.shape, dtype=exp_avg.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=temp0, data=exp_avg, op0=nl.multiply, operand0=beta1, engine=nisa.scalar_engine)
        nisa.scalar_tensor_tensor(
            dst=exp_avg, data=grad, op0=nl.multiply, operand0=one_minus_beta1, op1=nl.add, operand1=temp0
        )

        # Second moment: exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
        nisa.tensor_scalar(dst=temp0, data=exp_avg_sq, op0=nl.multiply, operand0=beta2, engine=nisa.scalar_engine)
        nisa.tensor_tensor(dst=grad, data1=grad, data2=grad, op=nl.multiply)  # grad = grad^2
        nisa.scalar_tensor_tensor(
            dst=exp_avg_sq, data=grad, op0=nl.multiply, operand0=one_minus_beta2, op1=nl.add, operand1=temp0
        )

        # AMSGrad: denom_src = max(max_exp_avg_sq, exp_avg_sq)
        if amsgrad:
            nisa.tensor_tensor(dst=max_exp_avg_sq, data1=max_exp_avg_sq, data2=exp_avg_sq, op=nl.maximum)
            denom_src = max_exp_avg_sq
        else:
            denom_src = exp_avg_sq

        # denom = sqrt(denom_src) * inv_bc2_sqrt + eps; update = exp_avg / denom * step_size
        nisa.activation(dst=temp0, op=nl.sqrt, data=denom_src)
        nisa.tensor_scalar(
            dst=temp0,
            data=temp0,
            op0=nl.multiply,
            operand0=inv_bc2_sqrt,
            op1=nl.add,
            operand1=eps,
            engine=nisa.scalar_engine,
        )
        nisa.activation(dst=temp0, data=temp0, op=nl.reciprocal)
        nisa.tensor_tensor(dst=grad, data1=exp_avg, data2=temp0, op=nl.multiply)
        nisa.tensor_scalar(dst=grad, data=grad, op0=nl.multiply, operand0=step_size, engine=nisa.scalar_engine)

        # param_new: AdamW decoupled decay param = param * weight_decay - update; Adam: param = param - update
        if decoupled_wd:
            nisa.scalar_tensor_tensor(
                dst=param, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.subtract, operand1=grad
            )
        else:
            nisa.tensor_tensor(dst=param, data1=param, data2=grad, op=nl.subtract)

        return param, exp_avg, exp_avg_sq, max_exp_avg_sq


    def _adam__adam_tile_step(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        param_out,
        exp_avg_out,
        exp_avg_sq_out,
        max_exp_avg_sq_out,
        shape,
        access_pattern,
        offset,
        step_size,
        inv_bc2_sqrt,
        weight_decay,
        beta1,
        beta2,
        eps,
        one_minus_beta1,
        one_minus_beta2,
        decoupled_wd,
        amsgrad,
    ):
        """
        Load inputs, call _adam__adam_tile_compute, store outputs.

        Shape/access_pattern/offset differ between main and tail tiles.

        Args:
            param_ptr (nl.ndarray): Parameter tensor pointer on HBM
            grad_ptr (nl.ndarray): Gradient tensor pointer on HBM
            exp_avg_ptr (nl.ndarray): First moment pointer on HBM
            exp_avg_sq_ptr (nl.ndarray): Second moment pointer on HBM
            max_exp_avg_sq_ptr (nl.ndarray): Max second moment pointer on HBM
            param_out (nl.ndarray): Output parameter tensor on HBM
            exp_avg_out (nl.ndarray): Output first moment on HBM
            exp_avg_sq_out (nl.ndarray): Output second moment on HBM
            max_exp_avg_sq_out (nl.ndarray): Output max second moment on HBM
            shape (tuple): Shape of the tile
            access_pattern (list): Access pattern for DMA
            offset (int): Offset for DMA
            step_size (nl.ndarray): Bias-corrected learning rate
            inv_bc2_sqrt (nl.ndarray): Inverse bias correction sqrt
            weight_decay (nl.ndarray): Weight decay factor
            beta1 (float): First moment decay factor
            beta2 (float): Second moment decay factor
            eps (float): Epsilon for numerical stability
            one_minus_beta1 (float): 1 - beta1
            one_minus_beta2 (float): 1 - beta2
            decoupled_wd (bool): If True, use AdamW decoupled weight decay
            amsgrad (bool): If True, use AMSGrad variant
        """
        param = nl.ndarray(shape, dtype=param_ptr.dtype, buffer=nl.sbuf)
        grad = nl.ndarray(shape, dtype=grad_ptr.dtype, buffer=nl.sbuf)
        exp_avg = nl.ndarray(shape, dtype=exp_avg_ptr.dtype, buffer=nl.sbuf)
        exp_avg_sq = nl.ndarray(shape, dtype=exp_avg_sq_ptr.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=param, src=param_ptr.ap(access_pattern, offset))
        nisa.dma_copy(dst=grad, src=grad_ptr.ap(access_pattern, offset))
        nisa.dma_copy(dst=exp_avg, src=exp_avg_ptr.ap(access_pattern, offset))
        nisa.dma_copy(dst=exp_avg_sq, src=exp_avg_sq_ptr.ap(access_pattern, offset))

        if amsgrad:
            max_exp_avg_sq = nl.ndarray(shape, dtype=max_exp_avg_sq_ptr.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=max_exp_avg_sq, src=max_exp_avg_sq_ptr.ap(access_pattern, offset))
        else:
            max_exp_avg_sq = None

        param, exp_avg, exp_avg_sq, max_exp_avg_sq = _adam__adam_tile_compute(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            max_exp_avg_sq,
            step_size,
            inv_bc2_sqrt,
            weight_decay,
            beta1,
            beta2,
            eps,
            one_minus_beta1,
            one_minus_beta2,
            decoupled_wd,
            amsgrad,
        )

        nisa.dma_copy(dst=param_out.ap(access_pattern, offset), src=param)
        nisa.dma_copy(dst=exp_avg_out.ap(access_pattern, offset), src=exp_avg)
        nisa.dma_copy(dst=exp_avg_sq_out.ap(access_pattern, offset), src=exp_avg_sq)
        if amsgrad:
            nisa.dma_copy(dst=max_exp_avg_sq_out.ap(access_pattern, offset), src=max_exp_avg_sq)


    def _adam__adam_kernel_impl(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        decoupled_wd,
        amsgrad,
    ):
        """
        Internal implementation for Adam/AdamW/AMSGrad optimizer kernel with SPMD tiling and Scalar Engine fusion.

        This kernel implements the Adam optimizer family (Adam, AdamW, AMSGrad) with efficient
        SPMD parallelization across 2 cores and fused scalar operations. It uses flat memory
        access patterns via .ap() for optimal performance.

        TODO: Specify intended usage range (e.g., parameter count, batch size)

        Dimensions:
            N: Number of elements in the parameter tensor (numel)
            P_MAX: Partition dimension size (128)

        Args:
            param_ptr (nl.ndarray): [N], Parameter tensor on HBM
            grad_ptr (nl.ndarray): [N], Gradient tensor on HBM
            exp_avg_ptr (nl.ndarray): [N], First moment estimate tensor on HBM
            exp_avg_sq_ptr (nl.ndarray): [N], Second moment estimate tensor on HBM
            max_exp_avg_sq_ptr (nl.ndarray): [N], Max second moment tensor on HBM (AMSGrad only)
            step_size_ptr (nl.ndarray): [P_MAX, 1], Bias-corrected step size on HBM
            inv_bc2_sqrt_ptr (nl.ndarray): [P_MAX, 1], Inverse bias correction sqrt on HBM
            wd_factor_ptr (nl.ndarray): [P_MAX, 1], Weight decay factor on HBM
            numel (int): Number of elements in the parameter tensor
            beta1 (float): First moment decay factor (typically 0.9)
            beta2 (float): Second moment decay factor (typically 0.999)
            eps (float): Epsilon for numerical stability (typically 1e-8)
            decoupled_wd (bool): If True, use AdamW decoupled weight decay
            else Adam L2 reg
            amsgrad (bool): If True, use AMSGrad variant with max second moment

        Returns:
            param_out (nl.ndarray): [N], Updated parameter tensor on HBM
            exp_avg_out (nl.ndarray): [N], Updated first moment tensor on HBM
            exp_avg_sq_out (nl.ndarray): [N], Updated second moment tensor on HBM
            max_exp_avg_sq_out (nl.ndarray): [N], Updated max second moment tensor on HBM (if amsgrad=True)

        Notes:
            - SPMD parallelization splits work across num_programs cores
            - Scalar tensors (step_size, inv_bc2_sqrt, wd_factor) have shape [P_MAX, 1]
            - For AdamW (decoupled_wd=True): param = param * wd_factor - update
            - For Adam (decoupled_wd=False): grad = grad + wd_factor * param, then param = param - update
            - AMSGrad uses max(max_exp_avg_sq, exp_avg_sq) as denominator

        Pseudocode:
            # Variable naming conventions:
            # param = parameter tensor
            # grad = gradient tensor
            # exp_avg = first moment estimate (m_t = E[grad])
            # exp_avg_sq = second moment estimate (v_t = E[grad^2])
            # max_exp_avg_sq = running max of v_t (AMSGrad only, v_hat_t)
            # step_size = lr / (1 - beta1^t), bias-corrected learning rate
            # inv_bc2_sqrt = 1 / sqrt(1 - beta2^t), bias correction for v_t
            # wd_factor = weight decay factor: (1 - lr*lambda) for AdamW, lambda for Adam

            one_minus_beta1 = 1.0 - beta1
            one_minus_beta2 = 1.0 - beta2

            # SPMD split work across cores
            per_core = (numel + num_cores - 1) // num_cores
            core_base = core_id * per_core
            core_n = min(per_core, numel - core_base)

            # Process tiles
            for tile_idx in range(num_tiles):
                # Load tile from HBM to SBUF
                param_tile = load(param_ptr[tile_offset:tile_offset+tile_size])
                grad_tile = load(grad_ptr[tile_offset:tile_offset+tile_size])
                exp_avg_tile = load(exp_avg_ptr[tile_offset:tile_offset+tile_size])
                exp_avg_sq_tile = load(exp_avg_sq_ptr[tile_offset:tile_offset+tile_size])

                # Adam L2 regularization (if not decoupled)
                if not decoupled_wd:
                    grad_tile = grad_tile + wd_factor * param_tile

                # Update first moment
                exp_avg_tile = beta1 * exp_avg_tile + (1 - beta1) * grad_tile

                # Update second moment
                exp_avg_sq_tile = beta2 * exp_avg_sq_tile + (1 - beta2) * grad_tile^2

                # Compute denominator
                if amsgrad:
                    max_exp_avg_sq_tile = max(max_exp_avg_sq_tile, exp_avg_sq_tile)
                    denom = sqrt(max_exp_avg_sq_tile) * inv_bc2_sqrt + eps
                else:
                    denom = sqrt(exp_avg_sq_tile) * inv_bc2_sqrt + eps

                # Compute update
                update = exp_avg_tile / denom * step_size

                # Update parameter
                if decoupled_wd:
                    param_tile = param_tile * wd_factor - update
                else:
                    param_tile = param_tile - update

                # Store tile back to HBM
                store(param_out[tile_offset:tile_offset+tile_size], param_tile)
                store(exp_avg_out[tile_offset:tile_offset+tile_size], exp_avg_tile)
                store(exp_avg_sq_out[tile_offset:tile_offset+tile_size], exp_avg_sq_tile)

            # Handle tail (remainder elements)
            if tail > 0:
                # Process tail with adjusted tile size
                ...
        """
        P_MAX = nl.tile_size.pmax
        one_minus_beta1 = 1.0 - beta1
        one_minus_beta2 = 1.0 - beta2

        param_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        exp_avg_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        exp_avg_sq_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        max_exp_avg_sq_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)

        # Load scalar tensors (shape [P_MAX, 1], same value across all partitions)
        step_size = nl.ndarray(step_size_ptr.shape, dtype=step_size_ptr.dtype, buffer=nl.sbuf)
        inv_bc2_sqrt = nl.ndarray(inv_bc2_sqrt_ptr.shape, dtype=inv_bc2_sqrt_ptr.dtype, buffer=nl.sbuf)
        weight_decay = nl.ndarray(wd_factor_ptr.shape, dtype=wd_factor_ptr.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=step_size, src=step_size_ptr)
        nisa.dma_copy(dst=inv_bc2_sqrt, src=inv_bc2_sqrt_ptr)
        nisa.dma_copy(dst=weight_decay, src=wd_factor_ptr)

        f_size = _adam__F_SIZE_F32 if param_ptr.dtype == nl.float32 else _adam__F_SIZE_BF16
        tile_size = P_MAX * f_size

        # SPMD split
        num_progs = nl.num_programs(0)
        prog_id = nl.program_id(0)
        per_prog = (numel + num_progs - 1) // num_progs
        core_base = prog_id * per_prog
        core_n = min(per_prog, numel - core_base)
        core_n_aligned = (core_n // P_MAX) * P_MAX
        tail = core_n - core_n_aligned
        num_tiles = (core_n_aligned + tile_size - 1) // tile_size

        for tile_idx in nl.affine_range(num_tiles):
            offset = core_base + tile_idx * tile_size
            masked_f = min(f_size, (core_n_aligned - tile_idx * tile_size) // P_MAX)
            _adam__adam_tile_step(
                param_ptr,
                grad_ptr,
                exp_avg_ptr,
                exp_avg_sq_ptr,
                max_exp_avg_sq_ptr,
                param_out,
                exp_avg_out,
                exp_avg_sq_out,
                max_exp_avg_sq_out,
                (P_MAX, masked_f),
                [[masked_f, P_MAX], [1, masked_f]],
                offset,
                step_size,
                inv_bc2_sqrt,
                weight_decay,
                beta1,
                beta2,
                eps,
                one_minus_beta1,
                one_minus_beta2,
                decoupled_wd,
                amsgrad,
            )

        if tail > 0:
            tail_offset = core_base + core_n_aligned
            _adam__adam_tile_step(
                param_ptr,
                grad_ptr,
                exp_avg_ptr,
                exp_avg_sq_ptr,
                max_exp_avg_sq_ptr,
                param_out,
                exp_avg_out,
                exp_avg_sq_out,
                max_exp_avg_sq_out,
                (tail, 1),
                [[1, tail], [1, 1]],
                tail_offset,
                step_size[0:tail, 0:1],
                inv_bc2_sqrt[0:tail, 0:1],
                weight_decay[0:tail, 0:1],
                beta1,
                beta2,
                eps,
                one_minus_beta1,
                one_minus_beta2,
                decoupled_wd,
                amsgrad,
            )

        if amsgrad:
            return param_out, exp_avg_out, exp_avg_sq_out, max_exp_avg_sq_out
        return param_out, exp_avg_out, exp_avg_sq_out


    @nki.jit
    def _adam_adam_kernel(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        amsgrad=False,
    ):
        """
        Adam optimizer kernel with L2 regularization.

        This kernel implements the Adam optimizer with L2 weight regularization.
        For decoupled weight decay (AdamW), use adamw_kernel instead.

        TODO: Specify intended usage range (e.g., parameter count, batch size)

        Dimensions:
            N: Number of elements in the parameter tensor (numel)
            P_MAX: Partition dimension size (128)

        Args:
            param_ptr (nl.ndarray): [N], Parameter tensor on HBM
            grad_ptr (nl.ndarray): [N], Gradient tensor on HBM
            exp_avg_ptr (nl.ndarray): [N], First moment estimate tensor on HBM
            exp_avg_sq_ptr (nl.ndarray): [N], Second moment estimate tensor on HBM
            max_exp_avg_sq_ptr (nl.ndarray): [N], Max second moment tensor on HBM (AMSGrad only)
            step_size_ptr (nl.ndarray): [P_MAX, 1], Bias-corrected step size on HBM
            inv_bc2_sqrt_ptr (nl.ndarray): [P_MAX, 1], Inverse bias correction sqrt on HBM
            wd_factor_ptr (nl.ndarray): [P_MAX, 1], Weight decay coefficient (lambda) on HBM
            numel (int): Number of elements in the parameter tensor
            beta1 (float): First moment decay factor (typically 0.9)
            beta2 (float): Second moment decay factor (typically 0.999)
            eps (float): Epsilon for numerical stability (typically 1e-8)
            amsgrad (bool): If True, use AMSGrad variant (default: False)

        Returns:
            param_out (nl.ndarray): [N], Updated parameter tensor on HBM
            exp_avg_out (nl.ndarray): [N], Updated first moment tensor on HBM
            exp_avg_sq_out (nl.ndarray): [N], Updated second moment tensor on HBM
            max_exp_avg_sq_out (nl.ndarray): [N], Updated max second moment (if amsgrad=True)

        Notes:
            - Uses L2 regularization: grad = grad + lambda * param
            - For decoupled weight decay (AdamW), use adamw_kernel instead

        Pseudocode:
            # Adam with L2 regularization
            grad = grad + wd_factor * param
            exp_avg = beta1 * exp_avg + (1 - beta1) * grad
            exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
            denom = sqrt(exp_avg_sq) * inv_bc2_sqrt + eps
            update = exp_avg / denom * step_size
            param = param - update
        """
        return _adam__adam_kernel_impl(
            param_ptr,
            grad_ptr,
            exp_avg_ptr,
            exp_avg_sq_ptr,
            max_exp_avg_sq_ptr,
            step_size_ptr,
            inv_bc2_sqrt_ptr,
            wd_factor_ptr,
            numel,
            beta1,
            beta2,
            eps,
            decoupled_wd=False,
            amsgrad=amsgrad,
        )


    @nki.jit
    def adamw_kernel(
        param_ptr,
        grad_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        max_exp_avg_sq_ptr,
        step_size_ptr,
        inv_bc2_sqrt_ptr,
        wd_factor_ptr,
        numel,
        beta1,
        beta2,
        eps,
        amsgrad=False,
    ):
        """
        AdamW optimizer kernel with decoupled weight decay.

        This kernel implements the AdamW optimizer with decoupled weight decay.
        For L2 regularization (Adam), use _adam_adam_kernel instead.

        TODO: Specify intended usage range (e.g., parameter count, batch size)

        Dimensions:
            N: Number of elements in the parameter tensor (numel)
            P_MAX: Partition dimension size (128)

        Args:
            param_ptr (nl.ndarray): [N], Parameter tensor on HBM
            grad_ptr (nl.ndarray): [N], Gradient tensor on HBM
            exp_avg_ptr (nl.ndarray): [N], First moment estimate tensor on HBM
            exp_avg_sq_ptr (nl.ndarray): [N], Second moment estimate tensor on HBM
            max_exp_avg_sq_ptr (nl.ndarray): [N], Max second moment tensor on HBM (AMSGrad only)
            step_size_ptr (nl.ndarray): [P_MAX, 1], Bias-corrected step size on HBM
            inv_bc2_sqrt_ptr (nl.ndarray): [P_MAX, 1], Inverse bias correction sqrt on HBM
            wd_factor_ptr (nl.ndarray): [P_MAX, 1], Weight decay factor (1 - lr*lambda) on HBM
            numel (int): Number of elements in the parameter tensor
            beta1 (float): First moment decay factor (typically 0.9)
            beta2 (float): Second moment decay factor (typically 0.999)
            eps (float): Epsilon for numerical stability (typically 1e-8)
            amsgrad (bool): If True, use AMSGrad variant (default: False)

        Returns:
            param_out (nl.ndarray): [N], Updated parameter tensor on HBM
            exp_avg_out (nl.ndarray): [N], Updated first moment tensor on HBM
            exp_avg_sq_out (nl.ndarray): [N], Updated second moment tensor on HBM
            max_exp_avg_sq_out (nl.ndarray): [N], Updated max second moment (if amsgrad=True)

        Notes:
            - Uses decoupled weight decay: param = param * wd_factor - update
            - For L2 regularization (Adam), use _adam_adam_kernel instead

        Pseudocode:
            # AdamW with decoupled weight decay
            exp_avg = beta1 * exp_avg + (1 - beta1) * grad
            exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
            denom = sqrt(exp_avg_sq) * inv_bc2_sqrt + eps
            update = exp_avg / denom * step_size
            param = param * wd_factor - update
        """
        return _adam__adam_kernel_impl(
            param_ptr,
            grad_ptr,
            exp_avg_ptr,
            exp_avg_sq_ptr,
            max_exp_avg_sq_ptr,
            step_size_ptr,
            inv_bc2_sqrt_ptr,
            wd_factor_ptr,
            numel,
            beta1,
            beta2,
            eps,
            decoupled_wd=True,
            amsgrad=amsgrad,
        )


def _emb8_scale(g: torch.Tensor) -> torch.Tensor:
    """[240 / amax(g), amax(g) / 240]: the global FP8 scale pair for embedding_bwd8."""
    m = g.float().abs().amax().clamp_min(1e-30)
    return torch.stack([240.0 / m, m / 240.0])


_COMPILED_EMB8_SCALE = None


def _expand_rows(compact_grad: torch.Tensor, ids: torch.Tensor, vocab: int) -> torch.Tensor:
    """Dense [vocab, D] gradient from compact rows at unique ids (other rows zero)."""
    return compact_grad.new_zeros((vocab, compact_grad.shape[1])).index_copy(0, ids.long(), compact_grad)


class _EmbeddingNki(torch.autograd.Function):
    """bf16 embedding lookup whose table gradient comes from the NKI one-hot GEMM."""

    @staticmethod
    def forward(ctx, idx, weight):
        compact = _EMB_COMPACT if EMB_BWD_FP8 else None
        ctx.compact = compact is not None
        ctx.save_for_backward(idx, *(compact if compact is not None else ()))
        ctx.vocab = weight.shape[0]
        # Cast the table (32 MB) before the gather rather than the gathered rows (128 MB): same bits.
        return F.embedding(idx, weight.to(COMPUTE_DTYPE))

    @staticmethod
    def backward(ctx, grad):
        idx = ctx.saved_tensors[0]
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        if ctx.compact:
            inv, ids = ctx.saved_tensors[1:]
            rows = embedding_bwd8[2](inv, flat, _COMPILED_EMB8_SCALE(flat), EMB_COMPACT_VOCAB)
            return None, _compiled(f"expand_rows_{ctx.vocab}", _expand_rows)(rows, ids, ctx.vocab)
        if EMB_BWD_FP8:
            return None, embedding_bwd8[2](idx.reshape(-1).to(torch.int32), flat, _COMPILED_EMB8_SCALE(flat),
                                           ctx.vocab)
        return None, embedding_bwd[2](idx.reshape(-1).to(torch.int32), flat, ctx.vocab)


def ngram_ids(idx: torch.Tensor, table: int, rows: int) -> torch.Tensor:
    """Bucket of each (previous, current) token pair under hash head `table`, in [0, NGRAM_PRIME).

    The first position of every row has no previous token and uses the reserved last row. Causal,
    per-row and stateless; int32 arithmetic stays below 2**31 for token ids below 32768."""
    a, b = NGRAM_HASHES[table]
    t = idx.to(torch.int32)
    pair = (a * t[:, 1:] + b * t[:, :-1]) % NGRAM_PRIME
    return torch.cat((torch.full_like(t[:, :1], rows - 1), pair), dim=1)


class _HashEmbeddingNki(torch.autograd.Function):
    """_EmbeddingNki for hashed ids: the table gradient always comes from the full-row one-hot GEMM
    on the given ids, because the compact path's token mapping does not apply to hashed rows."""

    @staticmethod
    def forward(ctx, ids, weight, inv=None, uid=None):
        ctx.compact = inv is not None and EMB_BWD_FP8
        ctx.save_for_backward(ids, *((inv, uid) if ctx.compact else ()))
        ctx.vocab = weight.shape[0]
        return F.embedding(ids, weight.to(COMPUTE_DTYPE))

    @staticmethod
    def backward(ctx, grad):
        ids = ctx.saved_tensors[0]
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        if ctx.compact:
            inv, uid = ctx.saved_tensors[1:]
            rows = embedding_bwd8[2](inv, flat, _COMPILED_EMB8_SCALE(flat), inv.shape[0])
            return None, _compiled(f"expand_rows_{ctx.vocab}", _expand_rows)(rows, uid, ctx.vocab), None, None
        if EMB_BWD_FP8:
            return None, embedding_bwd8[2](ids.reshape(-1).to(torch.int32), flat, _COMPILED_EMB8_SCALE(flat),
                                           ctx.vocab), None, None
        return None, embedding_bwd[2](ids.reshape(-1).to(torch.int32), flat, ctx.vocab), None, None


_E4_WS_RUN = re.compile(r"[ \t\r\n]+")


def engram_normalize(text: str) -> str:
    """(e4) Engram's CompressedTokenizer normalizer: NFKC, NFD, strip accents (drop Mn marks), lowercase, collapse
    [ \\t\\r\\n]+ to one space, then strip, except that a text that is exactly one space stays one space. An empty result
    falls back to the raw text (as Engram's `norm if norm else text`)."""
    t = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn").lower()
    t = _E4_WS_RUN.sub(" ", t)
    t = t if t == " " else t.strip()
    return t if t else text


def canonical_ids(tokenizer, vocab: int, full: bool = False) -> torch.Tensor:
    """(97) int32 [vocab]: the smallest token id with the same NFKC-normalized, lowercased decoded text (ids whose bytes are
    not valid UTF-8 on their own, special tokens and padding ids map to themselves). (e4) full=True: the same with
    Engram's full normalizer (engram_normalize)."""
    out = torch.arange(vocab, dtype=torch.int32)
    first: dict = {}
    for i in range(tokenizer.get_vocab_size()):
        try:
            text = tokenizer.enc.decode_single_token_bytes(i).decode("utf-8")
        except (KeyError, UnicodeDecodeError, ValueError):   # partial UTF-8 / special tokens stay their own class
            continue
        key = engram_normalize(text) if full else unicodedata.normalize("NFKC", text).lower()
        out[i] = first.setdefault(key, i)
    return out


def word_start_flags(tokenizer, vocab: int) -> torch.Tensor:
    """(e4) int32 [vocab] 0/1: 1 when token i starts a word, i.e. its decoded bytes begin with whitespace (space, tab,
    newline, ...; also a Unicode space when the token decodes on its own), or it is BOS, another special token or a
    padding id. A function of the tokenizer only (stored data: the `hostmem_wstart` buffer)."""
    out = torch.ones(vocab, dtype=torch.int32)
    for i in range(tokenizer.get_vocab_size()):
        try:
            raw = tokenizer.enc.decode_single_token_bytes(i)
        except (KeyError, ValueError):   # special tokens (BOS) start a word
            continue
        try:
            uni = raw.decode("utf-8")[:1].isspace()
        except UnicodeDecodeError:
            uni = False
        out[i] = int(raw[:1].isspace() or uni)
    out[tokenizer.get_bos_token_id()] = 1
    return out


def e4_primes_below(n: int, k: int) -> tuple:
    """(e4) The k largest primes <= n, descending (trial division; n ~ 2**26)."""
    found, c = [], n
    while len(found) < k and c > 2:
        if c % 2 and all(c % d for d in range(3, int(c ** 0.5) + 1, 2)):
            found.append(c)
        c -= 1
    return tuple(found)


def hostmem_hash_cfg(config):
    """(e4) (mode, primes, span kinds, span cap) of the hashed heads, or None for v19's linear n-gram hash."""
    mode, span = getattr(config, "hostmem_hash", ""), tuple(getattr(config, "hostmem_span", ()))
    if not mode and not any(span):
        return None
    return (mode or "lin", tuple(int(q) for q in getattr(config, "hostmem_primes", ())), span,
            int(getattr(config, "hostmem_span_cap", 0)))


def _hostmem_rows_e4(idx: torch.Tensor, spec, prime: int, rows: int, canon, hash_cfg, wstart) -> torch.Tensor:
    """(e4) hostmem_rows under hash_cfg = (mode, primes, span, cap); numpy, vectorized over [B, T].

    N-gram head k of order o: h = sum_j c_j x[p-j] ("lin", exact int64, below 2**41) or XOR_j (c_j x[p-j]) ("xor",
    each product below 2**63), mod the shared prime ("lin") or the head's prime ("xor"); positions p < o-1 use the
    reserved rows rows-1-p. Span head k (kind 1, or 2 with the previous word): s = the last word start <= p in the row
    (word_start_flags of the raw ids; 0 and a cut flag when there is none), L = p - s + 1; key terms c_j x[p-j] for
    j < min(L, cap), c_cap * code with code = min(L, 2 cap) + (2 cap + 1) * cut, and (kind 2) c_{cap+1} * (x[s-1] + 1)
    (0 when s = 0), combined by + or ^ as the mode, then mod the head's modulus. Every position has a key (no reserved
    rows). Only tokens <= p enter row p: causal, per-row and stateless. x is the canonical ids when canon is given;
    the word starts always come from the raw ids."""
    import numpy as np
    mode, primes, span, cap = hash_cfg
    xor = mode == "xor"
    raw = idx.detach().to("cpu").to(torch.int64).numpy()
    x = canon.to(torch.int64).numpy()[raw] if canon is not None else raw
    b, t = x.shape
    n = len(spec)
    mods = tuple(int(q) for q in primes) if xor else (int(prime),) * n
    out = np.empty((b, t, n), dtype=np.int64)
    mixes: dict = {}
    sp = None
    for k, mults in enumerate(spec):
        kind = span[k] if span else 0
        if kind:
            if sp is None:   # shared by every span head
                if wstart is None:
                    raise RuntimeError("(e4) span heads need the word-start table (hostmem_wstart)")
                pos = np.arange(t, dtype=np.int64)
                ws = wstart.to(torch.int64).numpy()[raw] != 0
                start = np.maximum.accumulate(np.where(ws, pos, -1), axis=1)
                cut = start < 0
                start = np.maximum(start, 0)
                length = pos - start + 1
                code = np.minimum(length, 2 * cap) + (2 * cap + 1) * cut
                prev1 = np.where(start > 0, np.take_along_axis(x, np.maximum(start - 1, 0), axis=1) + 1, 0)
                sp = (length, code, prev1)
            length, code, prev1 = sp
            h = mults[0] * x
            for j in range(1, min(cap, t)):
                term = np.where(length[:, j:] > j, mults[j] * x[:, :t - j], 0)
                if xor:
                    h[:, j:] ^= term
                else:
                    h[:, j:] += term
            h = (h ^ (mults[cap] * code)) if xor else (h + mults[cap] * code)
            if kind == 2:
                h = (h ^ (mults[cap + 1] * prev1)) if xor else (h + mults[cap + 1] * prev1)
            out[:, :, k] = h % mods[k]
            continue
        order = len(mults)
        for p in range(min(order - 1, t)):
            out[:, p, k] = rows - 1 - p
        if t >= order:
            key = tuple(mults)
            h = mixes.get(key)
            if h is None:   # heads sharing an order and multipliers (Engram xor) share the mix
                h = mults[0] * x[:, order - 1:]
                for j in range(1, order):
                    term = mults[j] * x[:, order - 1 - j:t - j]
                    h = (h ^ term) if xor else (h + term)
                mixes[key] = h
            out[:, order - 1:, k] = h % mods[k]
    return torch.from_numpy(out)


def hostmem_rows(idx: torch.Tensor, spec, prime: int, rows: int, canon: torch.Tensor | None = None,
                 hash_cfg=None, wstart: torch.Tensor | None = None) -> torch.Tensor:
    """[B, T, K] int64 row of every position under each host-memory head, computed on the CPU.

    Head k with multipliers (c_0, ..., c_{o-1}) maps the o-token window ending at position p to
    (c_0 * x[p] + c_1 * x[p-1] + ... + c_{o-1} * x[p-o+1]) mod prime. Positions p < o-1 have no full window
    and use the reserved row rows-1-p. Exact int64 arithmetic (every sum stays below 2**41); causal, per-row
    and stateless, so the training gather and the scoring lookup index identical rows on any device.
    (e4) hash_cfg (hostmem_hash_cfg(config)) selects span heads / Engram xor hashing (_hostmem_rows_e4); None is v19."""
    if hash_cfg is not None:
        return _hostmem_rows_e4(idx, spec, prime, rows, canon, hash_cfg, wstart)
    x = idx.detach().to("cpu").to(torch.int64)   # move first: no int64 tensor on the device
    if canon is not None:   # (97) canonical token ids
        x = canon.to(torch.int64)[x]
    b, t = x.shape
    out = torch.empty((b, t, len(spec)), dtype=torch.int64)
    for k, mults in enumerate(spec):
        order = len(mults)
        for p in range(min(order - 1, t)):
            out[:, p, k] = rows - 1 - p
        if t >= order:
            h = mults[0] * x[:, order - 1:]
            for j in range(1, order):
                h = h + mults[j] * x[:, order - 1 - j:t - j]
            out[:, order - 1:, k] = h % prime
    return out


def count_multipliers(order: int, seed: int):
    """Two independent tuples of `order` random 31-bit multipliers (slot hash, tag hash) of one count order."""
    rng = random.Random(seed * 1000 + order)
    return (tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(order)),
            tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(order)))


def count_slot_tag(x: torch.Tensor, order: int, mults, prime: int):
    """(slot, tag), each [B, T - order + 1] int64, of the order-token context ending at positions order-1 .. T-1.

    slot = sum_j a_j * (x[p-j] + 1) mod prime and tag = 1 + sum_j b_j * (x[p-j] + 1) mod COUNT_TAGS, in exact int64
    (every sum stays below 24 * 2**31 * 2**15 < 2**51). Causal, per-row and stateless."""
    t = x.shape[1]
    xs = x + 1
    h1 = mults[0][0] * xs[:, order - 1:t]
    h2 = mults[1][0] * xs[:, order - 1:t]
    for j in range(1, order):
        part = xs[:, order - 1 - j:t - j]
        h1 = h1 + mults[0][j] * part
        h2 = h2 + mults[1][j] * part
    return h1 % prime, 1 + h2 % COUNT_TAGS


def _count_chunks_of(slot: torch.Tensor, n_chunks: int, bits: int):
    """[(chunk, positions or None, in-chunk offsets)] of a flat slot vector."""
    if n_chunks == 1:
        return [(0, None, slot)]
    chunk_id = slot >> bits
    out = []
    for c in range(n_chunks):
        sel = (chunk_id == c).nonzero().flatten()
        if sel.numel():
            out.append((c, sel, slot[sel] & ((1 << bits) - 1)))
    return out


def count_gather(chunks, slot: torch.Tensor, bits: int) -> torch.Tensor:
    """Entries (int64) of the slots of one order's table, which is stored as `chunks` of 2**bits entries."""
    flat = slot.reshape(-1)
    out = torch.empty(flat.shape, dtype=torch.int64)
    for c, sel, offset in _count_chunks_of(flat, len(chunks), bits):
        values = chunks[c][offset].to(torch.int64)
        if sel is None:
            out = values
        else:
            out[sel] = values
    return out.view(slot.shape)


def count_scatter(chunks, slot: torch.Tensor, entry: torch.Tensor, bits: int) -> None:
    """Write entries into their slots; with duplicate slots one write wins."""
    # (94) entries with bit 31 set (>= 2**31 as int64) wrap to negative int32, keeping the flag in the sign bit
    flat, values = slot.reshape(-1), (entry.reshape(-1) - ((entry.reshape(-1) >> 31) << 32)).to(torch.int32)
    for c, sel, offset in _count_chunks_of(flat, len(chunks), bits):
        chunks[c][offset] = values if sel is None else values[sel]


def count_update(old: torch.Tensor, tag: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    """Slot entries after observing next token `nxt` in the context with `tag` (0 is an empty slot).

    Same context and token: count + 1 (at most 7). Same context, other token: the count drops, and the token is replaced
    once it was 1. Other context: replaces the entry if its count is at most 1, otherwise only decays it."""
    old_tag, old_tok, old_cnt = old >> 18, (old >> 3) & 0x7FFF, old & 7
    same = old_tag == tag
    same_tok = same & (old_tok == nxt)
    new_tag, new_tok = tag, nxt
    new_cnt = torch.where(same_tok, torch.clamp(old_cnt + 1, max=7), torch.ones_like(old_cnt))
    keep = same & ~same_tok & (old_cnt > 1)
    new_tok = torch.where(keep, old_tok, new_tok)
    new_cnt = torch.where(keep, old_cnt - 1, new_cnt)
    guard = ~same & (old_tag != 0) & (old_cnt > 1)
    new_tag = torch.where(guard, old_tag, new_tag)
    new_tok = torch.where(guard, old_tok, new_tok)
    new_cnt = torch.where(guard, old_cnt - 1, new_cnt)
    return (new_tag << 18) | (new_tok << 3) | new_cnt


def count_features(chunks, window: torch.Tensor, order: int, mults, prime: int, bits: int, insert: bool,
                   min_count: int = 0, lower=None, prune: bool = False):
    """(hit, key) [B, T] of the order-token context ending at each position of `window[:, :T]`.

    key = candidate token * 8 + count (0 where there is no hit; entries below `min_count` are not hits). Positions before
    order-1 have no full context. With `insert` the pairs (context ending at p, window[:, p + 1]) are then observed (window
    is [B, T + 1]); every lookup of the batch happens before its insertion.

    (94) Also returns (gated, token) [B, T] of the raw lookup (tag match and count >= min_count, ignoring the redundancy
    flag) for the next order's pruning test; with `prune`, flagged entries are no hits and inserted entries are flagged
    when `lower` = (gated, token) of the next-lower order predicts the same token."""
    t = window.shape[1] - 1 if insert else window.shape[1]
    x = window[:, :t]
    hit = torch.zeros((x.shape[0], t), dtype=torch.bool)
    key = torch.zeros((x.shape[0], t), dtype=torch.int64)
    gated_all = torch.zeros((x.shape[0], t), dtype=torch.bool)
    token_all = torch.full((x.shape[0], t), -1, dtype=torch.int64)
    if t < order:
        return hit, key, gated_all, token_all
    slot, tag = count_slot_tag(x, order, mults, prime)
    raw = count_gather(chunks, slot, bits)
    flagged = raw < 0                       # (94) bit 31 of the int32 entry: redundant with the lower order
    entry = raw & 0x7FFFFFFF
    gated = ((entry >> 18) == tag) & ((entry & 7) >= min_count)
    found = gated & ~flagged if prune else gated
    hit[:, order - 1:] = found
    key[:, order - 1:] = torch.where(found, ((entry >> 3) & 0x7FFF) * 8 + (entry & 7), torch.zeros_like(entry))
    gated_all[:, order - 1:] = gated
    token_all[:, order - 1:] = torch.where(gated, (entry >> 3) & 0x7FFF, torch.full_like(entry, -1))
    if insert:
        new = count_update(entry, tag, window[:, order:t + 1])
        if prune and lower is not None:
            low_gated, low_token = lower[0][:, order - 1:], lower[1][:, order - 1:]
            redundant = low_gated & (low_token == ((new >> 3) & 0x7FFF))
            new = new | (redundant.to(torch.int64) << 31)
        count_scatter(chunks, slot, new, bits)
    return hit, key, gated_all, token_all


def count_compact_params(order: int, seed: int):
    """Four 31-bit multipliers (two for the bucket, two for the tag) of one order's compact table."""
    rng = random.Random(seed * 7919 + order)
    return tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(4))


def count_compact_hash(slot: torch.Tensor, tag: torch.Tensor, n_buckets: int, params):
    """(bucket, tag) in a compact table of the scanned table's identity (slot, tag), which is 47 bits wide.

    key = slot * 8192 + tag is split at 24 bits so every product stays below 2**55 (exact int64); the bucket is
    below n_buckets and the compact tag is in 1 .. COUNT_TAGS."""
    key = slot * 8192 + tag
    hi, lo = key >> 24, key & 0xFFFFFF
    bucket = (hi * params[0] + lo * params[1]) % 2147483647 % n_buckets
    return bucket, 1 + (hi * params[2] + lo * params[3]) % 2147483629 % COUNT_TAGS


def count_compact_lookup(table: torch.Tensor, x: torch.Tensor, order: int, mults, prime: int, params):
    """(hit, key) [B, T] of the order-token context ending at each position of x, read from one compact table.

    The compact table holds COUNT_BUCKET entries per bucket (tag13 | token15 | count3, 0 is empty); a context hits when
    an entry of its bucket carries its compact tag. Same features as count_features (key = token * 8 + count)."""
    hit = torch.zeros(x.shape, dtype=torch.bool)
    key = torch.zeros(x.shape, dtype=torch.int64)
    if x.shape[1] < order:
        return hit, key
    slot, tag = count_slot_tag(x, order, mults, prime)
    bucket, ctag = count_compact_hash(slot, tag, table.numel() // COUNT_BUCKET, params)
    rows = bucket.reshape(-1, 1) * COUNT_BUCKET + torch.arange(COUNT_BUCKET)
    entries = table[rows.reshape(-1)].view(-1, COUNT_BUCKET).to(torch.int64)
    match = (entries >> 18) == ctag.reshape(-1, 1)
    entry = entries.gather(1, match.int().argmax(1, keepdim=True))[:, 0]
    found = match.any(1)
    hit[:, order - 1:] = found.view(slot.shape)
    key[:, order - 1:] = torch.where(found, ((entry >> 3) & 0x7FFF) * 8 + (entry & 7), torch.zeros_like(entry)).view(slot.shape)
    return hit, key


def count_key_rows(key: torch.Tensor) -> torch.Tensor:
    """Bijection of the 2**18 feature keys onto themselves (odd multiplier), so a head's rows are not ordered by token."""
    return (key * COUNT_KEY_MULT) & (COUNT_KEYS - 1)


def om_multipliers(order: int, seed: int):
    """(96) Two independent tuples of `order` random 31-bit multipliers (slot hash, tag hash) of one output-memory head."""
    rng = random.Random(seed * 1000 + order)
    return (tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(order)),
            tuple(rng.randrange(1 << 20, 1 << 31) for _ in range(order)))


def om_slot_tag(idx: torch.Tensor, orders, primes, seed: int):
    """(96) (slot, tag, valid), each [B, T, K], of every position under each output-memory head, computed on the CPU.

    Head k hashes the orders[k]-token window ending at position p: slot = sum_j a_j (x[p-j] + 1) mod primes[k] and
    tag = 1 + sum_j b_j (x[p-j] + 1) mod OM_TAGS, in exact int64 (every sum stays below 12 * 2**31 * 2**15 < 2**51).
    Positions p < order - 1 have no full window: not valid (slot 0, tag 0). Causal, per-row and stateless, so the training
    gather and the scoring lookup address identical rows."""
    x = idx.detach().to("cpu").to(torch.int64)
    b, t = x.shape
    shape = (b, t, len(orders))
    slot, tag = torch.zeros(shape, dtype=torch.int64), torch.zeros(shape, dtype=torch.int64)
    valid = torch.zeros(shape, dtype=torch.bool)
    xs = x + 1
    for k, order in enumerate(orders):
        if t < order:
            continue
        a, c = om_multipliers(order, seed)
        h1 = a[0] * xs[:, order - 1:]
        h2 = c[0] * xs[:, order - 1:]
        for j in range(1, order):
            part = xs[:, order - 1 - j:t - j]
            h1 = h1 + a[j] * part
            h2 = h2 + c[j] * part
        slot[:, order - 1:, k] = h1 % primes[k]
        tag[:, order - 1:, k] = 1 + h2 % OM_TAGS
        valid[:, order - 1:, k] = True
    return slot, tag, valid


def om_codebook(vocab: int, width: int, seed: int) -> torch.Tensor:
    """(96) The fixed [vocab, width] float32 token codebook: +-1/8 entries from its own generator (data-independent, so
    every 64-column head block gives each token a unit-norm code; the global RNG and every other initial weight are untouched)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (vocab, width), generator=g, dtype=torch.int64, device="cpu")
    return (bits.to(torch.float32) * 2.0 - 1.0) / 8.0


class OmTags(nn.Module):
    """(96) Scoring tags of one output-memory head: the uint8 [rows] tag array as a persistent BUFFER (stored data, not a
    trained parameter), kept in host memory like CountTable, so `.to(device)` leaves it in place."""

    def __init__(self, rows: int):
        super().__init__()
        self.register_buffer("tags", torch.zeros(rows, dtype=torch.uint8, device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self


class CountTable(nn.Module):
    """Scoring table of one count order: the compact int32 table as a persistent BUFFER (stored data, not a trained
    parameter), kept in host memory (the checkpoint's memory-mapped tensor), so `.to(device)` leaves it in place."""

    def __init__(self, slots: int):
        super().__init__()
        self.register_buffer("table", torch.zeros(slots, dtype=torch.int32, device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self


class CountMemory:
    """Training-time count tables in shared files, one per (order, chunk), written without locks by every rank.

    Rank 0 creates the sparse files (zero pages are empty slots); every rank maps them. `observe` is called on one thread per
    rank (the loader's), once per batch: lookups of the whole batch, then its insertions. Racing ranks may lose an update of
    the same slot; the tables are not deterministic across runs and need not be."""

    def __init__(self, config: GPTConfig, directory: Path, rank: int, barrier):
        self.orders, self.slots, self.bits = tuple(config.count_orders), tuple(config.count_slots), config.count_chunk_bits
        self.dir, self.rank, self.seed = directory, rank, config.count_seed
        self.min_counts, self.keep = tuple(config.count_min), tuple(config.count_keep)
        self.prune = bool(config.count_prune)   # (94) redundancy pruning
        self.frozen, self.compacted, self.stats = False, None, {}
        self.switched = False   # (95) lookups read the compact tables (set after `compact`)
        self.mults = tuple(count_multipliers(order, config.count_seed) for order in self.orders)
        self.params = tuple(count_compact_params(order, self.seed) for order in self.orders)
        self.n_chunks = tuple(-(-slots >> self.bits) for slots in self.slots)
        names = [f"count{k}_{c}.i32" for k, n in enumerate(self.n_chunks) for c in range(n)]
        size = 1 << self.bits
        if rank == 0:
            for name in names:
                with open(directory / name, "wb") as handle:   # sparse: empty slots read as zero
                    handle.truncate(size * 4)
        barrier()
        self.chunks = [[torch.from_file(str(directory / f"count{k}_{c}.i32"), shared=True, size=size, dtype=torch.int32)
                        for c in range(n)] for k, n in enumerate(self.n_chunks)]

    @torch.no_grad()
    def observe(self, window: torch.Tensor):
        """(hit, key) [B, T, K] bool / int64 lookups for window[:, :T] before its pairs are inserted.

        (95) After the switch: lookups in the compact tables (scoring's count_compact_lookup), no insertions."""
        hits, keys = [], []
        if self.switched:
            x = window[:, :-1]
            for k, order in enumerate(self.orders):
                h, key = count_compact_lookup(self.compacted[k], x, order, self.mults[k], self.slots[k], self.params[k])
                hits.append(h)
                keys.append(key)
            return torch.stack(hits, dim=2), torch.stack(keys, dim=2)
        lower = None   # (94) (gated, token) of the previous (shorter) order for redundancy pruning
        for k, order in enumerate(self.orders):
            h, key, gated, token = count_features(self.chunks[k], window, order, self.mults[k], self.slots[k], self.bits,
                                                  not self.frozen, self.min_counts[k], lower, self.prune and k > 0)
            lower = (gated, token)
            hits.append(h)
            keys.append(key)
        return torch.stack(hits, dim=2), torch.stack(keys, dim=2)

    @torch.no_grad()
    def compact(self, world: int, barrier) -> dict:
        """Collective over all ranks: rebuild every scanned table as a compact table of `keep` slots.

        Every rank scans its slice of every chunk for entries with count >= COUNT_MINS[order], hashes each to a bucket of the
        compact table (count_compact_hash) and writes them, sorted by destination, to a scratch file; after a barrier the
        rank that owns a bucket range gathers its entries, keeps the COUNT_BUCKET highest counts of each bucket and writes
        them into the shared compact file. Insertions stop here (`frozen`). (95) Runs once: a later call (the end of
        training after an early switch) returns the first compaction's statistics. Batches the loader already looked up
        may still insert while the scan runs; a scan reads each int32 slot before or after such a write."""
        if self.compacted is not None:
            return self.stats
        t0 = time.perf_counter()
        self.frozen = True
        rank, n_orders = self.rank, len(self.orders)
        n_buckets = [n // COUNT_BUCKET for n in self.keep]
        params = self.params
        names = [f"compact{k}.i32" for k in range(n_orders)]
        if rank == 0:
            for name, slots in zip(names, self.keep):
                with open(self.dir / name, "wb") as handle:
                    handle.truncate(slots * 4)
        barrier()
        out = [torch.from_file(str(self.dir / name), shared=True, size=slots, dtype=torch.int32)
               for name, slots in zip(names, self.keep)]
        scanned = [0] * n_orders
        pruned = [0] * n_orders   # (94) gated entries dropped as redundant
        for k in range(n_orders):
            buckets, values = [], []
            for c, chunk in enumerate(self.chunks[k]):
                size = chunk.numel()
                lo, hi = rank * size // world, (rank + 1) * size // world
                for start in range(lo, hi, COUNT_SCAN_BLOCK):
                    block = chunk[start:min(start + COUNT_SCAN_BLOCK, hi)]
                    # (94) flagged (redundant) entries are negative int32 and are not kept
                    sel = (((block & 7) >= self.min_counts[k]) & (block >= 0)).nonzero().flatten()
                    pruned[k] += int((((block & 7) >= self.min_counts[k]) & (block < 0)).sum())
                    if not sel.numel():
                        continue
                    entry = block[sel].to(torch.int64)
                    bucket, ctag = count_compact_hash(c * size + start + sel, entry >> 18, n_buckets[k], params[k])
                    buckets.append(bucket.to(torch.int32))
                    values.append(((ctag << 18) | (entry & 0x3FFFF)).to(torch.int32))
            b = torch.cat(buckets) if buckets else torch.zeros(0, dtype=torch.int32)
            v = torch.cat(values) if values else torch.zeros(0, dtype=torch.int32)
            scanned[k] = int(b.numel())
            dest = b.to(torch.int64) * world // n_buckets[k]
            order = torch.argsort(dest)
            offsets = torch.zeros(world + 1, dtype=torch.int64)
            offsets[1:] = torch.cumsum(torch.bincount(dest, minlength=world), 0)
            torch.save({"b": b[order], "v": v[order], "off": offsets}, self.dir / f"scan{k}_{rank}.pt")
            del b, v, dest, order, buckets, values
        barrier()
        kept, dropped, hist = [0] * n_orders, [0] * n_orders, [[0] * 8 for _ in range(n_orders)]
        for k in range(n_orders):
            lo_b, hi_b = -(-rank * n_buckets[k] // world), -(-(rank + 1) * n_buckets[k] // world)
            parts_b, parts_v = [], []
            for src in range(world):
                scan = torch.load(self.dir / f"scan{k}_{src}.pt", map_location="cpu", weights_only=True, mmap=True)
                o0, o1 = int(scan["off"][rank]), int(scan["off"][rank + 1])
                parts_b.append(scan["b"][o0:o1].clone())
                parts_v.append(scan["v"][o0:o1].clone())
                del scan
            b = torch.cat(parts_b).to(torch.int64) - lo_b
            v = torch.cat(parts_v)
            if b.numel():
                count = (v & 7).to(torch.int64)
                # total order (bucket, count descending, packed value), so the result does not depend on arrival order
                order = torch.argsort(((b * 8 + (7 - count)) << 31) | v.to(torch.int64))
                b, v, count = b[order], v[order], count[order]
                _, inverse, sizes = torch.unique_consecutive(b, return_inverse=True, return_counts=True)
                place = torch.arange(b.numel()) - (torch.cumsum(sizes, 0) - sizes)[inverse]
                keep = place < COUNT_BUCKET
                out[k][(b[keep] + lo_b) * COUNT_BUCKET + place[keep]] = v[keep]
                kept[k], dropped[k] = int(keep.sum()), int((~keep).sum())
                hist[k] = torch.bincount(count[keep], minlength=8).tolist()
        with open(self.dir / f"cstat_{rank}.json", "w") as handle:
            json.dump({"scanned": scanned, "kept": kept, "dropped": dropped, "pruned": pruned}, handle)
        barrier()
        for k in range(n_orders):
            (self.dir / f"scan{k}_{rank}.pt").unlink(missing_ok=True)
        rows = []
        for src in range(world):
            with open(self.dir / f"cstat_{src}.json") as handle:
                rows.append(json.load(handle))
        total = {key: [sum(row[key][k] for row in rows) for k in range(n_orders)]
                 for key in ("scanned", "kept", "dropped", "pruned")}
        self.stats = {"orders": list(self.orders), "slots": list(self.keep), "min_counts": list(self.min_counts), **total,
                      "seconds": round(time.perf_counter() - t0, 1)}
        self.compacted = out
        return self.stats

    def export(self) -> dict:
        """The compact tables under the scoring model's buffer names (the shared tensors themselves: no copy)."""
        if self.compacted is None:
            raise RuntimeError("count tables must be compacted before export")
        return {f"countmem.{k}.table": table for k, table in enumerate(self.compacted)}


class HostEmbedding(nn.Embedding):
    """Scoring table that stays in host memory (the checkpoint's memory-mapped tensor): `.to(device)` leaves it in
    place and `GPT.hostmem_lookup` gathers its rows on the CPU. At 68.7 GB it cannot live on every scoring rank."""

    def _apply(self, fn, recurse=True):
        return self


def _lower_thread_priority() -> None:
    """(82) Renice the calling (background) thread by BACKGROUND_THREAD_NICE; failures leave it unchanged."""
    if BACKGROUND_THREAD_NICE:
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), BACKGROUND_THREAD_NICE)
        except OSError as exc:  # scheduling hint only; training proceeds at the default priority
            print(f"background thread renice failed: {exc}", flush=True)


def _raise_system_exit(signum, _frame):
    """SIGTERM -> SystemExit, so rank 0's exit handler removes the host-memory files."""
    raise SystemExit(128 + signum)


class HostMemory:
    """Training-time host-memory tables (40-hostmem; 44 alternates two device leaves), shared by all ranks of the run.

    One directory per run attempt under $HOSTMEM_SHM_ROOT (default /dev/shm), created by rank 0:
      state.i32   [K*R, 2d]               per key head*R + row: fp32 master (d words), then bf16 Adam m and v
      shadow.bf16 [K*R, d]                bf16 copy of the masters: read by the gathers, exported as checkpoint
      grads.bf16  [S, W, B*T*K, d]        each rank's mem.grad per exchange slot (its device-to-host copy target)
      index.i64   [S, W, W+1 + 2*B*T*K]   each rank's owner offsets, keys sorted by owner, positions in grads
    S = HOSTMEM_SLOTS, cycled by step. Rank r owns rows [r*R//W, (r+1)*R//W) of every head.

    Deterministic pipeline, HOSTMEM_STALENESS = L steps stale. gather(j), at the publish of batch j, waits for the
    global update j-1-L, hashes the CPU ids and copies the bf16 rows into the device leaf mem[j % 2] (two leaves,
    alternating like 42's batch buffer sets). push(s), after the boundary of step s, copies mem[s % 2].grad into
    its slot and queues update s. The update thread
    then (1) writes this rank's owner-sorted keys and passes barrier A; (2) aggregates as owner: every
    contribution to its rows, summed in rank order and then token order, divided by W (the data-parallel mean);
    (3) waits for the local gather of batch s+L and barrier B, so no rank still reads rows that update s changes;
    (4) applies Adam to those rows only and refreshes their bf16 copy; (5) passes barrier C, after which update
    s is complete on every rank, before any gather of batch s+L+1.
    """

    def __init__(self, config: GPTConfig, batch_size: int, seq_len: int, device: torch.device, group=None):
        world, rank = _dp_world_rank()
        if world > 1 and group is None:
            raise ValueError("HostMemory needs the gloo group of its update thread")
        if not 0 < world <= 256:
            raise ValueError("owner ids are sorted as uint8")
        if HOSTMEM_STALENESS < 1 or HOSTMEM_SLOTS < 2:
            raise ValueError("the pipeline needs one step of staleness and two exchange slots")
        self.world, self.rank, self.group = world, rank, group
        self.spec = tuple(tuple(int(c) for c in head) for head in config.hostmem_spec)
        self.hash_cfg = hostmem_hash_cfg(config)   # (e4)
        self.heads, self.rows = config.hostmem_heads, config.hostmem_rows
        self.dim, self.prime = config.hostmem_dim, config.hostmem_prime
        # Hashed-context heads first, then one count head per count order (rows chosen by CountMemory's lookups).
        self.n_hashed, self.count_heads = len(self.spec), len(config.count_orders)
        if self.n_hashed + self.count_heads != self.heads or self.heads * self.dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        # (96) output-memory heads: after the hashed/count heads, OM_SLOTS[k] * rows rows each, with a tag per row
        self.om_orders, self.om_rows = tuple(config.om_orders), tuple(config.om_rows)
        self.om_primes, self.om_seed, self.n_om = tuple(config.om_primes), config.om_seed, len(config.om_orders)
        if any(n % self.rows or p_ >= n - 64 for n, p_ in zip(self.om_rows, self.om_primes)):
            raise ValueError("output-memory heads need whole multiples of the head rows and a prime below rows - 64")
        _mods = (self.hash_cfg[1] if self.hash_cfg and self.hash_cfg[0] == "xor" else (self.prime,) * len(self.spec))
        _kinds = (self.hash_cfg[2] if self.hash_cfg and self.hash_cfg[2] else (0,) * len(self.spec))
        if not (self.spec and min(map(len, self.spec)) >= 1 and len(_mods) == len(_kinds) == len(self.spec)
                and all(q + (1 if kd else len(h)) - 1 <= self.rows for h, q, kd in zip(self.spec, _mods, _kinds))):
            raise ValueError("host-memory rows must hold the hash range and the reserved rows")
        # Count heads use rows count_stride * (0 .. COUNT_KEYS - 1), which are spread over the owners; a miss reads a row of
        # its own rank (never a multiple of the stride) whose value is replaced by zero.
        self.count_stride = self.prime // COUNT_KEYS
        if self.count_heads and self.count_stride < 2:
            raise ValueError("count heads need at least 2 * COUNT_KEYS hashed rows")
        null = rank * (self.rows // world)
        self.null_row = null + (1 - null) % max(self.count_stride, 1)
        k_, r_, d_, s_ = self.heads + self.n_om, self.rows, self.dim, HOSTMEM_SLOTS
        self.width = k_
        self.entries = e_ = batch_size * seq_len * k_
        # (96) row offset of every head in the shared tables; the OM heads start at om_start (owners: key % rows as before)
        bounds = [0]
        for n in [r_] * self.heads + list(self.om_rows):
            bounds.append(bounds[-1] + n)
        self.total_rows, self.om_start = bounds[-1], bounds[self.heads]
        self._head_offsets = torch.tensor(bounds[:-1], dtype=torch.int64)
        self._om_tag_offsets = torch.tensor([0] + [sum(self.om_rows[:k + 1]) for k in range(self.n_om - 1)], dtype=torch.int64)
        # abstaining OM positions read (and are masked to zero from) the last row of their head, which no context hashes to
        self._om_dummy = torch.tensor([n - 1 for n in self.om_rows], dtype=torch.int64)
        self.lr0 = VALUE_EMBED_LR * (config.n_embd / 768) ** -0.5 * HOSTMEM_LR_MULT   # (93) x HOSTMEM_LR_MULT
        self.updates = 0
        name = [None]
        if rank == 0:
            root = os.environ.get("HOSTMEM_SHM_ROOT", "/dev/shm")
            name = [tempfile.mkdtemp(prefix=f"hostmem-{os.getpid()}-", dir=root)]
        if world > 1:
            dist.broadcast_object_list(name, src=0, group=group)
        self.dir = Path(name[0])
        if rank == 0:
            atexit.register(self.remove_files)
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, _raise_system_exit)
        # (97) state.i32 (fp32 master + bf16 moments) covers the hashed heads only; OM rows keep bf16 moments in omstate.bf16
        # and the bf16 shadow as their master
        layout = {"state.i32": ((self.om_start, 2 * d_), torch.int32),
                  "shadow.bf16": ((self.total_rows, d_), torch.bfloat16),
                  "visits.f32": ((self.total_rows,), torch.float32),     # (93) per-row update count (row optimizer)
                  "grads.bf16": ((s_, world, e_, d_), torch.bfloat16),
                  "index.i64": ((s_, world, world + 1 + 2 * e_), torch.int64)}
        if self.n_om:   # (96) one tag per OM row (0 = free); sparse, every rank reads and claims without locks
            layout["omtags.u8"] = ((sum(self.om_rows),), torch.uint8)
            layout["omstate.bf16"] = ((sum(self.om_rows), 2 * d_), torch.bfloat16)
        if rank == 0:
            for fname, (shape, dtype) in layout.items():
                with open(self.dir / fname, "wb") as handle:   # sparse: the tables start at zero
                    handle.truncate(math.prod(shape) * torch.empty((), dtype=dtype).element_size())
        self._barrier()
        maps = {fname: torch.from_file(str(self.dir / fname), shared=True, size=math.prod(shape),
                                       dtype=dtype).view(shape)
                for fname, (shape, dtype) in layout.items()}
        self._state, self._shadow, self._grads = maps["state.i32"], maps["shadow.bf16"], maps["grads.bf16"]
        self._visits = maps["visits.f32"]
        self._tags = maps.get("omtags.u8")
        self._omstate = maps.get("omstate.bf16")
        index = maps["index.i64"]
        self._offsets = index[..., :world + 1]
        self._keys = index[..., world + 1:world + 1 + e_]
        self._pos = index[..., world + 1 + e_:]
        # First touch of the owned rows (local pages), then map every shared page this rank reads.
        lo, hi = rank * r_ // world, (rank + 1) * r_ // world
        for k in range(self.n_hashed):   # the sparse count-head regions are touched only where they are used
            self._state[k * r_ + lo:k * r_ + hi].zero_()
            self._shadow[k * r_ + lo:k * r_ + hi].zero_()
            self._visits[k * r_ + lo:k * r_ + hi].zero_()
        self._grads[:, rank].zero_()
        index[:, rank].zero_()
        self._barrier()
        for shared in (self._shadow[:self.n_hashed * r_], self._grads, index):
            flat = shared.view(-1)
            flat[::4096 // flat.element_size()].float().sum()
        self.count = CountMemory(config, self.dir, rank, self._barrier) if self.count_heads else None
        # (96) training-only count scratch over the OM orders: which contexts already recurred (may claim a row); discarded
        self.seen = None
        if self.n_om:
            if self.count_heads:
                raise ValueError("the output memory runs without count heads")
            if HOSTMEM_ROWOPT != "global":
                raise ValueError("the output memory uses the global row optimizer")
            shim = SimpleNamespace(count_orders=self.om_orders, count_slots=OM_SCRATCH_SLOTS[:self.n_om],
                                   count_chunk_bits=COUNT_CHUNK_BITS, count_seed=COUNT_SEED, count_min=OM_MINS[:self.n_om],
                                   count_keep=(0,) * self.n_om, count_prune=False)
            self.seen = CountMemory(shim, self.dir, rank, self._barrier)
        self.observes = bool(self.count_heads or self.n_om)
        self.canon = None   # (97) set by main() when config.hostmem_canon
        self.wstart = None   # (e4) set by main() when there are span heads
        self._host_rows = torch.zeros((e_, d_), dtype=torch.bfloat16)
        c = HOSTMEM_CHUNK
        self._acc = torch.zeros((e_, d_))                       # owner sums of one update, grown on demand
        self._rowbuf = torch.zeros((c, 2 * d_), dtype=torch.int32)
        self._m, self._v, self._den = (torch.zeros((c, d_)) for _ in range(3))
        self._bf = torch.zeros((c, d_), dtype=torch.bfloat16)
        self._g16 = torch.zeros((4 * c, d_), dtype=torch.bfloat16)
        self._g32 = torch.zeros((4 * c, d_))
        # Two device leaves by batch parity, like 42's input buffer sets: the publish of batch j fills mem[j % 2],
        # whose previous reader (batch j-2) has completed. `mem` is the leaf of the latest gathered batch.
        self._mems = [torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.bfloat16, device=device,
                                  requires_grad=True) for _ in range(2)]
        self.mem = self._mems[0]
        self._cond = threading.Condition()
        self._jobs: queue.Queue = queue.Queue()
        self._pending: deque = deque()
        self._published, self._gathered, self._applied = 0, -1, -1
        self._final = False
        self._error = None
        self._stats = self._fresh_stats()
        torch.set_num_threads(max(torch.get_num_threads(), HOSTMEM_CPU_THREADS))
        self._thread = threading.Thread(target=self._run, name="hostmem-update", daemon=True)
        self._thread.start()
        print0(f"hostmem: {self.n_hashed} hashed heads x [{r_}, {d_}] ({self.n_hashed * r_ * d_:,} parameters), orders "
               f"{[len(h) for h in self.spec]}, {self.count_heads} count heads (orders {list(config.count_orders)}, "
               f"{sum(config.count_slots):,} slots), lr {self.lr0:.6f} x lrm, {HOSTMEM_STALENESS} steps stale, "
               f"in {self.dir}")
        if self.n_om:
            print0(f"output memory: orders {list(self.om_orders)}, rows {list(self.om_rows)} x {d_} "
                   f"({sum(self.om_rows) * d_:,} parameters, {sum(self.om_rows):,} tag bytes), claim counts >= "
                   f"{list(OM_MINS[:self.n_om])}, lr {self.lr0 * OM_LR_MULT:.6f}{' x lrm' if OM_COOLDOWN else ' (no cooldown)'}")

    @staticmethod
    def _fresh_stats() -> dict:
        return {"jobs": 0, "aggregate": 0.0, "apply": 0.0, "busy_max": 0.0, "gathers": 0, "gather": 0.0,
                "wait": 0.0, "rows": 0, "hits": None, "om_use": None, "om_claim": None}

    def _barrier(self) -> None:
        if self.world > 1:
            dist.barrier(group=self.group)

    # -- main thread ----------------------------------------------------------
    @torch.no_grad()
    def observe(self, cpu_inputs: torch.Tensor, cpu_targets: torch.Tensor):
        """Count-memory lookups of a batch (loader thread), then its insertions: (hit, key) [B, T, count heads]."""
        window = torch.cat((cpu_inputs, cpu_targets[:, -1:]), dim=1).to(torch.int64)
        if self.seen is not None:   # (96) [B, T, OM heads]: the context's scratch entry has count >= OM_MINS
            return self.seen.observe(window)[0]
        return self.count.observe(window)

    @torch.no_grad()
    def gather(self, cpu_inputs: torch.Tensor, counts=None) -> torch.Tensor:
        """At the publish of batch j: its rows from the tables after update j-1-L, into device leaf mem[j % 2].

        `counts` is the batch's `observe` result when there are count heads: their rows are those of the looked-up
        (candidate token, count) keys, and a position without a hit reads zeros."""
        j, lag = self._published, HOSTMEM_STALENESS + 1
        t0 = time.perf_counter()
        with self._cond:
            while self._applied < j - lag and self._error is None:
                self._cond.wait()
            if self._error is not None:
                raise RuntimeError("host-memory update thread failed") from self._error
            if self._applied != max(j - lag, -1):
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
        t1 = time.perf_counter()
        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows, self.canon, self.hash_cfg, self.wstart)
        if self.count_heads:
            hit, key = counts
            keys = torch.cat((keys, torch.where(hit, count_key_rows(key) * self.count_stride,
                                                torch.full_like(key, self.null_row))), dim=2)
        use = excluded = None
        if self.n_om:
            # (96) a context reads and trains its row when the row carries its tag; a free row is claimed by an eligible
            # (recurring) context; every other position abstains: zeros, and its gradient entry is excluded from the update
            slot, tag, valid = om_slot_tag(cpu_inputs, self.om_orders, self.om_primes, self.om_seed)
            tslot = slot + self._om_tag_offsets
            stored = self._tags[tslot.view(-1)].view(tslot.shape).to(torch.int64)
            match = valid & (stored == tag)
            claim = valid & (stored == 0) & counts
            if bool(claim.any()):
                self._tags[tslot[claim]] = tag[claim].to(torch.uint8)
            use = match | claim
            keys = torch.cat((keys, torch.where(use, slot, self._om_dummy)), dim=2)
            excluded = torch.zeros(keys.shape, dtype=torch.bool)
            excluded[..., self.heads:] = ~use
            excluded = excluded.view(-1)
            rate = torch.stack((use.float().mean((0, 1)), claim.float().mean((0, 1))))
            self._stats["om_use"] = rate[0] if self._stats["om_use"] is None else self._stats["om_use"] + rate[0]
            self._stats["om_claim"] = rate[1] if self._stats["om_claim"] is None else self._stats["om_claim"] + rate[1]
        keys = keys.add_(self._head_offsets).view(-1)
        torch.index_select(self._shadow, 0, keys, out=self._host_rows)
        if self.n_om:
            self._host_rows.view(*use.shape[:2], self.width, self.dim)[:, :, self.heads:].mul_(use.unsqueeze(-1))
        if self.count_heads:
            self._host_rows.view(*hit.shape[:2], self.heads, self.dim)[:, :, self.n_hashed:].mul_(hit.unsqueeze(-1))
            rate = hit.float().mean((0, 1))   # (95) hit rate per count order, for the report
            self._stats["hits"] = rate if self._stats["hits"] is None else self._stats["hits"] + rate
        self.mem = self._mems[j % 2]
        with spd2_side_ctx(self.mem.device, SPD2_H2D == "stream"):   # (spd2) R119_SPD2_H2D
            self.mem.copy_(self._host_rows.view(self.mem.shape), non_blocking=SPD2_H2D_NB)
        self._pending.append(keys if excluded is None else (keys, excluded))
        with self._cond:
            self._gathered = j
            self._cond.notify_all()
        self._published += 1
        st = self._stats
        st["gathers"] += 1
        st["wait"] += t1 - t0
        st["gather"] += time.perf_counter() - t1
        return self.mem

    @torch.no_grad()
    def push(self, step: int, lrm: float) -> None:
        """After the boundary of `step`: mem[step % 2].grad into host shared memory, then queue update `step`."""
        if len(self._pending) != 2:
            raise RuntimeError("host-memory push needs the rows of batches step and step+1")
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
        leaf = self._mems[step % 2]   # batch `step`'s leaf (one micro-batch per update: batch j is step j)
        grad = leaf.grad
        if grad is None:
            target.zero_()
        else:
            target.copy_(grad.reshape(self.entries, self.dim))
        leaf.grad = None
        self._jobs.put((step, self._pending.popleft(), float(lrm)))

    def drain(self) -> None:
        """Apply every pushed update; every rank calls this after its last gather, before the checkpoint."""
        with self._cond:
            self._final = True     # no gather follows, so the last updates need not wait for one
            self._cond.notify_all()
        self._jobs.put(None)
        self._thread.join()
        if self._error is not None:
            raise RuntimeError("host-memory update thread failed") from self._error

    def report(self) -> str:
        """Mean per-update timings since the last report (rank 0 logs it)."""
        st = self._stats
        jobs, gathers = max(1, st["jobs"]), max(1, st["gathers"])
        line = (f"update {self._applied} | aggregate {1e3 * st['aggregate'] / jobs:.1f} ms | "
                f"apply {1e3 * st['apply'] / jobs:.1f} ms | busy max {1e3 * st['busy_max']:.1f} ms | "
                f"gather {1e3 * st['gather'] / gathers:.1f} ms | wait {1e3 * st['wait'] / gathers:.1f} ms | "
                f"rows/owner {st['rows'] // jobs}")
        if st["hits"] is not None:   # (95) mean count hit rate per order on this rank since the last report
            line += f" | count hits {'/'.join(f'{h:.3f}' for h in (st['hits'] / gathers).tolist())}"
        if st["om_use"] is not None:   # (96) OM positions reading their own row / claiming a free row, per order
            line += (f" | om use {'/'.join(f'{h:.4f}' for h in (st['om_use'] / gathers).tolist())}"
                     f" claim {'/'.join(f'{h:.4f}' for h in (st['om_claim'] / gathers).tolist())}")
        self._stats = self._fresh_stats()
        return line

    @torch.no_grad()
    def export(self) -> dict:
        """bf16 tables under the scoring model's parameter names (rank 0, after drain)."""
        threads = torch.get_num_threads()
        torch.set_num_threads(max(threads, min(16, os.cpu_count() or 1)))
        try:
            tables = {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone()
                      for k in range(self.n_hashed)}
            for k in range(self.n_hashed, self.heads):   # the used rows only, in key order
                tables[f"hostmem.{k}.weight"] = self._shadow[k * self.rows:(k + 1) * self.rows:self.count_stride][:COUNT_KEYS].clone()
            for k in range(self.n_om):   # (96) OM rows (trained parameters) and their tags (stored data)
                off, toff = int(self._head_offsets[self.heads + k]), int(self._om_tag_offsets[k])
                tables[f"hostmem_om.{k}.weight"] = self._shadow[off:off + self.om_rows[k]].clone()
                tables[f"om_tags.{k}.tags"] = self._tags[toff:toff + self.om_rows[k]].clone()
            if self.count is not None:
                tables.update(self.count.export())
            return tables
        finally:
            torch.set_num_threads(threads)

    def compact_counts(self) -> dict:
        """Collective: compact the count scratch tables (see CountMemory.compact); the statistics of the compaction."""
        return self.count.compact(self.world, self._barrier) if self.count is not None else {}

    def switch_counts(self) -> dict:
        """(95) Collective: compact the count scratch now and send every later lookup to the compact tables."""
        stats = self.compact_counts()
        self.count.switched = True
        return stats

    def close(self) -> None:
        """Drop the shared-memory views; rank 0 removes the run's directory."""
        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = self.count = None
        self._tags = self._omstate = self.seen = None
        if self.rank == 0:
            self.remove_files()

    def remove_files(self) -> None:
        """Delete the run's shared-memory files (rank 0; idempotent; also at exit and on SIGTERM)."""
        if not self.dir.is_dir():
            return
        for item in self.dir.iterdir():
            item.unlink(missing_ok=True)
        self.dir.rmdir()

    # -- update thread ----------------------------------------------------------
    def _run(self) -> None:
        _lower_thread_priority()
        try:
            while True:
                job = self._jobs.get()
                if job is None:
                    return
                self._update(*job)
                with self._cond:
                    self._applied = job[0]
                    self._cond.notify_all()
        except BaseException as exc:  # surfaced to the main thread by gather() and drain()
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    @torch.no_grad()
    def _update(self, step: int, keys: torch.Tensor, lrm: float) -> None:
        t0 = time.perf_counter()
        p, w_, r = step % HOSTMEM_SLOTS, self.world, self.rank
        r_, d_, e_ = self.rows, self.dim, self.entries
        # (1) This rank's entries, stably sorted by owner; its gradients already sit in grads[p, r].
        # (96) excluded entries (abstaining OM positions) get the pseudo-owner w_: sorted last, beyond every owner's range.
        keys, excluded = keys if isinstance(keys, tuple) else (keys, None)
        owner = (keys % r_) * w_ // r_
        if excluded is not None:
            owner = owner.masked_fill_(excluded, w_)
        order = torch.sort(owner.to(torch.uint8), stable=True).indices
        self._offsets[p, r, 0] = 0
        torch.cumsum(torch.bincount(owner, minlength=w_ + 1)[:w_], 0, out=self._offsets[p, r, 1:])
        torch.index_select(keys, 0, order, out=self._keys[p, r])
        torch.add(order, r * e_, out=self._pos[p, r])
        self._barrier()                                                   # A: every slot p is written
        # (2) Owner aggregate: every contribution to the owned rows, in rank order and then token order.
        bounds = self._offsets[p, :, r:r + 2].tolist()
        keys_all = torch.cat([self._keys[p, q, lo:hi] for q, (lo, hi) in enumerate(bounds)])
        pos_all = torch.cat([self._pos[p, q, lo:hi] for q, (lo, hi) in enumerate(bounds)])
        uniq, inv, counts = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)
        perm = torch.sort(inv, stable=True).indices
        inv, pos = inv[perm], pos_all[perm]
        ends = torch.cumsum(counts, 0).tolist()
        n_keys, c = uniq.numel(), HOSTMEM_CHUNK
        if n_keys > self._acc.shape[0]:
            self._acc = torch.zeros((n_keys, d_))
        grads = self._grads[p].view(w_ * e_, d_)
        for u0 in range(0, n_keys, c):
            u1 = min(n_keys, u0 + c)
            e0, e1 = ends[u0 - 1] if u0 else 0, ends[u1 - 1]
            if e1 - e0 > self._g16.shape[0]:
                self._g16 = torch.zeros((e1 - e0, d_), dtype=torch.bfloat16)
                self._g32 = torch.zeros((e1 - e0, d_))
            g16, g32, acc = self._g16[:e1 - e0], self._g32[:e1 - e0], self._acc[u0:u1]
            torch.index_select(grads, 0, pos[e0:e1], out=g16)
            g32.copy_(g16)
            if GRAD_GUARD:   # (92, from 89)
                nonfinite = int((~torch.isfinite(g32)).sum())
                if nonfinite:
                    _GUARD_BAD["hostmem"] = int(_GUARD_BAD.get("hostmem", 0)) + nonfinite
                    torch.nan_to_num_(g32, nan=0.0, posinf=0.0, neginf=0.0)
            acc.zero_()
            acc.index_add_(0, inv[e0:e1] - u0, g32)
            acc.div_(w_)
        t1 = time.perf_counter()
        # (3) Every rank has gathered batch step+L: no remaining gather may see update `step`.
        with self._cond:
            while self._gathered < step + HOSTMEM_STALENESS and not self._final:
                self._cond.wait()
        self._barrier()                                                   # B
        t2 = time.perf_counter()
        # (4) Adam on the owned touched rows: fp32 math, fp32 master, bf16 moments; refresh the bf16 copy.
        self.updates += 1
        (beta1, beta2), t = (HOSTMEM_BETA1, HOSTMEM_BETAS[1]), self.updates   # (93) beta1 switchable
        step_size, bias2_sqrt = self.lr0 * lrm / (1.0 - beta1 ** t), math.sqrt(1.0 - beta2 ** t)
        # (96) OM rows (a suffix of the sorted keys): their own rate, without the cooldown unless OM_COOLDOWN
        step_om = self.lr0 * OM_LR_MULT * (lrm if OM_COOLDOWN else 1.0) / (1.0 - beta1 ** t)
        om_split = int(torch.searchsorted(uniq, self.om_start)) if self.n_om else n_keys
        state = self._state
        for u0 in range(0, om_split, c):
            u1 = min(om_split, u0 + c)
            n = u1 - u0
            rows, g = uniq[u0:u1], self._acc[u0:u1]
            packed = self._rowbuf[:n]
            torch.index_select(state, 0, rows, out=packed)
            w = packed[:, :d_].view(torch.float32)
            moments = packed[:, d_:].view(torch.bfloat16)
            m, v, den = self._m[:n], self._v[:n], self._den[:n]
            m.copy_(moments[:, :d_])
            v.copy_(moments[:, d_:])
            m.lerp_(g, 1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            moments[:, :d_].copy_(m)
            moments[:, d_:].copy_(v)
            if HOSTMEM_ROWOPT == "global":
                torch.sqrt(v, out=den)
                den.div_(bias2_sqrt).add_(HOSTMEM_EPS)
                w.addcdiv_(m, den, value=-step_size)
            else:
                # (93) per-row visit count n and per-row bias corrections
                cnt = torch.index_select(self._visits, 0, rows).add_(1.0)
                self._visits.index_copy_(0, rows, cnt)
                b1 = 1.0 - torch.pow(beta1, cnt).unsqueeze(1)
                b2s = (1.0 - torch.pow(beta2, cnt)).sqrt_().unsqueeze(1)
                torch.sqrt(v, out=den)
                den.div_(b2s).add_(HOSTMEM_EPS)
                if HOSTMEM_ROWOPT == "row":
                    w.addcdiv_(m / b1, den, value=-self.lr0 * lrm)
                else:   # count: running average of -kappa * u over this row's visits
                    u = (m / b1).div_(den)
                    w.add_(u.mul_(-HOSTMEM_COUNT_KAPPA).sub_(w).div_(cnt.unsqueeze(1)))
            state.index_copy_(0, rows, packed)
            self._bf[:n].copy_(w)
            self._shadow.index_copy_(0, rows, self._bf[:n])
        # (97) OM rows (the sorted keys' suffix): fp32 math on bf16 moments and the bf16 master (the shadow), global Adam
        for u0 in range(om_split, n_keys, c):
            u1 = min(n_keys, u0 + c)
            n = u1 - u0
            rows, g = uniq[u0:u1], self._acc[u0:u1]
            mv = self._omstate[rows - self.om_start]
            m, v, den = self._m[:n], self._v[:n], self._den[:n]
            m.copy_(mv[:, :d_])
            v.copy_(mv[:, d_:])
            m.lerp_(g, 1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            mv[:, :d_].copy_(m)
            mv[:, d_:].copy_(v)
            self._omstate.index_copy_(0, rows - self.om_start, mv)
            torch.sqrt(v, out=den)
            den.div_(bias2_sqrt).add_(HOSTMEM_EPS)
            w = self._shadow[rows].float()
            w.addcdiv_(m, den, value=-step_om)
            self._bf[:n].copy_(w)
            self._shadow.index_copy_(0, rows, self._bf[:n])
        # (5) Every owner is done: update `step` is globally complete.
        self._barrier()                                                   # C
        t3 = time.perf_counter()
        st = self._stats
        st["jobs"] += 1
        st["aggregate"] += t1 - t0
        st["apply"] += t3 - t2
        st["busy_max"] = max(st["busy_max"], (t1 - t0) + (t3 - t2))
        st["rows"] += n_keys


class _NormSmear(torch.autograd.Function):
    """smear(rms_norm(e)) over [N, D] rows of T-token sequences, as one NKI kernel pair."""

    @staticmethod
    def forward(ctx, e, gate, seq_len):
        out, rstd = norm_smear_fwd[2](e, gate, seq_len, return_x=False)
        ctx.save_for_backward(e, rstd, gate)
        ctx.seq_len = seq_len
        return out

    @staticmethod
    def backward(ctx, dout):
        e, rstd, gate = ctx.saved_tensors
        de, dgate = norm_smear_bwd[2](dout.contiguous(), e, rstd, gate, ctx.seq_len)
        return de, dgate, None


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, x0: torch.Tensor, scale: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None, gate=None, doc=None,
    ):
        x = scale[0] * x + scale[1] * x0
        x = x + self.attn(norm(x), cos, sin, ve, gate, doc)
        x = x + self.mlp(norm(x))
        return x

    def forward_glue(
        self, x: torch.Tensor, x0: torch.Tensor, skip: torch.Tensor | None,
        scale: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
        skip_s3: torch.Tensor | None = None, gate=None, doc=None,
    ):
        """Same block as `forward` (with the U-skip add folded in) on the NKI glue kernels. (92) skip_s3: fp32
        (s0, s1, w) of a decoder block with a learned skip weight (skip unscaled; w applied inside the kernels).
        (96) doc: fp32 [B, T] document ids for the masked attention kernels (DOC_MASK) or None."""
        b, t, c = x.shape
        flat = (b * t, c)
        attn = self.attn
        if skip_s3 is not None and attn.pm_qkv_ready(x):
            raise NotImplementedError("(92) skip weights need the unfused mix-norm path (MEGA_PRE off)")
        if self.mlp.use_fp8 and attn.pm_qkv_ready(x):
            cos2d, sin2d = attn.rope_tables
            r, q, k, v = _MixQkvPM.apply(x.view(flat), x0.view(flat), None if skip is None else skip.view(flat),
                                         scale, attn.c_qkv.weight, None if ve is None else ve.reshape(flat),
                                         None if ve is None else attn.ve_lam(), cos2d, sin2d)
            y = _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(attn.head_dim), doc)
            if attn.pm_ready(x):
                return _ProjAddNormMlp.apply(y, attn.c_proj.weight, r, self.mlp.c_fc.weight,
                                             self.mlp.c_proj.weight).view(b, t, c)
            a = attn.pm_out(y, v, b, t, c)
            r2, h2 = _AddNorm.apply(r, a.reshape(flat))
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
        global _SPDD_MIX_KEEP_NOW
        _SPDD_MIX_KEEP_NOW = id(self.mlp.c_fc.weight) in _SPDD_MIX_KEEP_IDS   # (spdD) R119_SPDD_MIX_KEEP
        try:
            if skip_s3 is not None and skip is not None:   # (92)
                r, h = _MixNormW.apply(x.view(flat), x0.view(flat), skip.view(flat), skip_s3)
            else:
                r, h = _MixNorm.apply(x.view(flat), x0.view(flat),
                                      None if skip is None else skip.view(flat), scale)
        finally:
            _SPDD_MIX_KEEP_NOW = False
        if self.mlp.use_fp8 and self.attn.pm_ready(x):
            y = self.attn.pm_heads(h.view(b, t, c), ve, gate, doc)
            return _ProjAddNormMlp.apply(y, self.attn.c_proj.weight, r, self.mlp.c_fc.weight,
                                         self.mlp.c_proj.weight).view(b, t, c)
        a = self.attn(h.view(b, t, c), cos, sin, ve, gate, doc)
        r2, h2 = _AddNorm.apply(r, a.view(flat))
        if self.mlp.use_fp8:
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
        if self.mlp.compiled_residual is not None:
            return self.mlp.compiled_residual(h2, r2).view(b, t, c)
        return (r2 + self.mlp(h2.view(b, t, c)).view(flat)).view(b, t, c)


class GPT(nn.Module):
    compiled_tail = None
    compiled_head = None
    use_nki_glue = False
    # FP8 weight copies are refreshed by the first training forward after each optimizer step only:
    # with gradient accumulation the later micro-steps reuse them (weights are unchanged until the step).
    fp8_stale = True

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        padded_vocab_size = ((config.vocab_size + 63) // 64) * 64
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.bigram = (
            BigramHashEmbedding(config.bigram_vocab_size, config.bigram_dim, config.n_embd)
            if config.use_bigram_hash else None
        )
        self.smear = SmearGate(config.n_embd) if config.use_smear else None
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        ve_dim = VALUE_EMBED_DIM or config.n_embd
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(padded_vocab_size, ve_dim) for _ in range(config.value_embeds)])
        self.ve_proj = nn.ModuleList(
            [Linear(ve_dim, config.n_embd, bias=False) for _ in range(config.value_embeds)]
            if VALUE_EMBED_DIM else [])
        # Zero tables built without drawing from the RNG, so every other initial weight matches 31.
        self.ngram_embeds = nn.ModuleList(
            [nn.Embedding(padded_vocab_size, config.n_embd, _weight=torch.zeros(padded_vocab_size, config.n_embd))
             for _ in range(config.ngram_tables)])
        # Host-memory tables (40): bf16 scoring parameters, built without the RNG. In training (HOSTMEM_EXTERNAL)
        # they live in HostMemory and forward receives their gathered rows as `mem`.
        if config.hostmem_heads and config.hostmem_heads * config.hostmem_dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        n_count = len(config.count_orders)
        self.hostmem = nn.ModuleList(
            [HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(
                rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for rows in [config.hostmem_rows] * (config.hostmem_heads - n_count) + [COUNT_KEYS] * n_count]
            if not HOSTMEM_EXTERNAL else [])
        # Compact count tables (81): int32 buffers (stored data) of the scoring model; training keeps the scratch tables
        # in CountMemory and writes these at the end.
        self.countmem = nn.ModuleList([CountTable(slots) for slots in config.count_keep] if not HOSTMEM_EXTERNAL else [])
        # (96) output memory: host rows and tags (scoring; training keeps them in HostMemory), the learned per-head gains,
        # and the fixed codebook (a non-persistent buffer regenerated from its seed: nothing stored)
        n_om = len(config.om_orders)
        self.hostmem_om = nn.ModuleList(
            [HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(
                rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for rows in config.om_rows] if not HOSTMEM_EXTERNAL else [])
        self.om_tags = nn.ModuleList([OmTags(rows) for rows in config.om_rows] if not HOSTMEM_EXTERNAL else [])
        self.om_gain = nn.Parameter(torch.full((n_om,), OM_GAIN_INIT)) if n_om else None
        if n_om:
            self.register_buffer("om_code", om_codebook(padded_vocab_size, n_om * config.hostmem_dim, config.om_code_seed),
                                 persistent=False)
        else:
            self.om_code = None
        if config.hostmem_canon:   # (97) canonical token ids of the hashed heads (stored data, 128 KB; filled by main)
            self.register_buffer("hostmem_canon_ids", torch.arange(padded_vocab_size, dtype=torch.int32))
        if any(config.hostmem_span):   # (e4) word-start flags of the span heads (stored data, 128 KB; filled by main)
            self.register_buffer("hostmem_wstart", torch.ones(padded_vocab_size, dtype=torch.int32))
        self._count_mults = tuple(count_multipliers(order, config.count_seed) for order in config.count_orders)
        self._count_params = tuple(count_compact_params(order, config.count_seed) for order in config.count_orders)
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
        # (92) U-net skip weights, one per decoder block that reads a skip
        self.skip_weights = nn.Parameter(torch.ones((config.n_layer - 1) // 2)) if config.skip_weights else None
        self.needs_vocab_slice = padded_vocab_size != config.vocab_size
        cos, sin = self._precompute_rotary_embeddings(
            config.sequence_len, config.n_embd // config.n_head
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.blocks = list(self.transformer.h)

    @torch.no_grad()
    def init_weights(self) -> None:
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        for ve in self.value_embeds:
            torch.nn.init.normal_(ve.weight, mean=0.0, std=0.8)
        for ng in self.ngram_embeds:
            torch.nn.init.zeros_(ng.weight)
        for table in self.hostmem:
            torch.nn.init.zeros_(table.weight)
        for table in self.hostmem_om:
            torch.nn.init.zeros_(table.weight)
        if self.om_gain is not None:
            self.om_gain.fill_(OM_GAIN_INIT)
            self.om_code.copy_(om_codebook(*self.om_code.shape, self.config.om_code_seed))
        for proj in self.ve_proj:
            torch.nn.init.orthogonal_(proj.weight, gain=1.0)
            proj.weight.mul_(math.sqrt(proj.weight.shape[0] / proj.weight.shape[1]))
        for block in self.transformer.h:
            if block.attn.ve_lambdas is not None:
                block.attn.ve_lambdas.fill_(0.5)
            if block.attn.mem_gain is not None:
                block.attn.mem_gain.zero_()
        s = math.sqrt(3.0) * self.config.n_embd**-0.5
        n = self.config.n_embd
        for block in self.transformer.h:
            qkv = block.attn.c_qkv.weight
            if self.config.use_ortho_init:
                # Orthogonalize each logical matrix independently even though QKV is fused.
                torch.nn.init.orthogonal_(qkv[0:n], gain=1.0)
                torch.nn.init.orthogonal_(qkv[n:2 * n], gain=1.0)
                torch.nn.init.orthogonal_(qkv[2 * n:3 * n], gain=1.0)
                torch.nn.init.orthogonal_(block.mlp.c_fc.weight, gain=1.0)
            else:
                torch.nn.init.uniform_(qkv[0:n], -s, s)
                torch.nn.init.uniform_(qkv[n:2 * n], -s, s)
                torch.nn.init.uniform_(qkv[2 * n:3 * n], -s, s)
                torch.nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            # Preserve the control's zero-init residual branches.
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Bigram table starts neutral, but its projection must be nonzero or the
        # zero table + zero projection pair would be gradient-dead.
        if self.bigram is not None:
            torch.nn.init.zeros_(self.bigram.embed.weight)
            if self.config.use_ortho_init:
                torch.nn.init.orthogonal_(self.bigram.proj.weight, gain=1.0)
                # Canonical Parameter Golf OrthoInit scales projection matrices by
                # 1/sqrt(2L). This projection injects an auxiliary residual feature, so
                # keep the same depth-aware damping rather than hitting the stream at
                # full orthogonal gain on step zero.
                self.bigram.proj.weight.mul_(1.0 / math.sqrt(2.0 * self.config.n_layer))
            else:
                torch.nn.init.uniform_(self.bigram.proj.weight, -s, s)
            self.bigram.scale.fill_(0.05)
        if self.smear is not None:
            self.smear.gate.zero_()

        self.block_scales[:, 0].fill_(1.0)
        self.block_scales[:, 1].fill_(0.05)
        if self.skip_weights is not None:
            self.skip_weights.fill_(1.0)
        for block in self.transformer.h:
            if block.attn.mem_ctx is not None:
                block.attn.mem_ctx.zero_()
        cos, sin = self._precompute_rotary_embeddings(
            self.config.sequence_len, self.config.n_embd // self.config.n_head
        )
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: int = 100000):
        device = self.transformer.wte.weight.device
        freqs = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (freqs / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        table = torch.outer(t, inv_freq)
        cos_half = table.cos().to(COMPUTE_DTYPE)
        sin_half = table.sin().to(COMPUTE_DTYPE)
        cos = torch.cat((cos_half, cos_half), dim=-1)[None, :, None, :]
        sin = torch.cat((sin_half, -sin_half), dim=-1)[None, :, None, :]
        return cos, sin

    def scales(self) -> torch.Tensor:
        """[L, 2] (s0, s1) as the forward uses them: (92) each block's pair divided by its L2 norm when
        config.norm_scales, else the raw parameters (87)."""
        bs = self.block_scales
        if self.config.norm_scales:
            return bs / bs.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return bs

    def setup_optimizer(self) -> "AnvilAdamW":
        matrix_specs = []
        for block in self.transformer.h:
            matrix_specs.append((block.attn.c_qkv.weight, 3))
            matrix_specs.append((block.attn.c_proj.weight, 1))
            matrix_specs.append((block.mlp.c_fc.weight, 1))
            matrix_specs.append((block.mlp.c_proj.weight, 1))
        if self.bigram is not None:
            matrix_specs.append((self.bigram.proj.weight, 1))
        for proj in self.ve_proj:
            matrix_specs.append((proj.weight, 1))

        by_unit: dict[tuple[int, int], list] = {}
        for param, split in matrix_specs:
            unit = (param.shape[0] // split, param.shape[1])
            by_unit.setdefault(unit, []).append((param, split))

        dmodel_lr_scale = (self.config.n_embd / 768) ** -0.5
        ve_params = [ve.weight for ve in self.value_embeds] + [ng.weight for ng in self.ngram_embeds]
        embed_params = list(self.transformer.wte.parameters()) + (ve_params if VALUE_EMBED_LR is None else [])
        ve_lambdas = [b.attn.ve_lambdas for b in self.transformer.h if b.attn.ve_lambdas is not None]
        ve_lambdas += [b.attn.mem_gain for b in self.transformer.h if b.attn.mem_gain is not None]
        aux_params: list[torch.Tensor] = []
        if self.bigram is not None:
            embed_params.append(self.bigram.embed.weight)
            aux_params.append(self.bigram.scale)
        if self.smear is not None:
            aux_params.append(self.smear.gate)
        # (92) gate scalars and skip weights move at the aux-scalar rate
        aux_params += [b.attn.mem_ctx for b in self.transformer.h if b.attn.mem_ctx is not None]
        if self.skip_weights is not None:
            aux_params.append(self.skip_weights)
        if self.om_gain is not None:   # (96) OM gains at the aux-scalar rate
            aux_params.append(self.om_gain)

        param_groups = [
            dict(kind="adamw", params=embed_params,
                 lr=EMBEDDING_LR * dmodel_lr_scale, betas=(0.8, 0.995),
                 eps=1e-10, weight_decay=0.000299),
            dict(kind="adamw", params=list(self.lm_head.parameters()),
                 lr=UNEMBEDDING_LR * dmodel_lr_scale, betas=(0.8, 0.96),
                 eps=1e-10, weight_decay=0.00299),
            *([dict(kind="adamw", params=ve_params, lr=VALUE_EMBED_LR * dmodel_lr_scale, betas=(0.8, 0.995),
                    eps=1e-10, weight_decay=0.0)] if VALUE_EMBED_LR is not None and ve_params else []),
            dict(kind="adamw", params=[self.block_scales] + ve_lambdas,
                 lr=SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=aux_params,
                 lr=AUX_SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        for unit in sorted(by_unit):
            entries = by_unit[unit]
            param_groups.append(dict(
                kind="anvil", params=[e[0] for e in entries],
                splits=[e[1] for e in entries], unit_shape=unit,
                lr=MATRIX_LR, momentum=0.95,
            ))
        for group in param_groups:
            group["initial_lr"] = group["lr"]
        packed = PACKED_COMM and _dp_world_rank()[0] > 1
        opt = (PackedAnvilAdamW if packed else AnvilAdamW)(param_groups)
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
        return opt

    def hostmem_lookup(self, idx: torch.Tensor) -> torch.Tensor:
        """[B, T, K*d] bf16 host-memory rows of idx through the scoring tables (rows hashed on the CPU)."""
        if len(self.hostmem) == 0:
            raise RuntimeError("the host-memory tables live in HostMemory during training; pass mem")
        c = self.config
        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows,
                            self.hostmem_canon_ids.cpu() if c.hostmem_canon else None, hostmem_hash_cfg(c),
                            self.hostmem_wstart.cpu() if any(c.hostmem_span) else None)
        rows = rows.permute(2, 0, 1).contiguous()
        # The tables are host-resident (HostEmbedding): gather on the CPU, then move the small [B, T, K*d] result.
        parts = [table(rows[k]) for k, table in enumerate(self.hostmem[:rows.shape[0]])]
        if c.count_orders:
            # Count heads: look up each order's finished table; the (candidate token, count) key picks the learned row.
            x = idx.detach().to("cpu").to(torch.int64)
            for k, table in enumerate(self.countmem):
                hit, key = count_compact_lookup(table.table, x, c.count_orders[k], self._count_mults[k], c.count_slots[k],
                                                self._count_params[k])
                parts.append(self.hostmem[rows.shape[0] + k](count_key_rows(key)) * hit.unsqueeze(-1))
        if c.om_orders:
            # (96) OM heads: a context reads its row only where the row carries its tag (scoring never claims)
            slot, tag, valid = om_slot_tag(idx, c.om_orders, c.om_primes, c.om_seed)
            for k, (table, tags) in enumerate(zip(self.hostmem_om, self.om_tags)):
                use = valid[..., k] & (tags.tags[slot[..., k].reshape(-1)].view(slot.shape[:2]).to(torch.int64) == tag[..., k])
                parts.append(table(slot[..., k]) * use.unsqueeze(-1))
        return torch.cat(parts, dim=-1).to(idx.device)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, mem: torch.Tensor | None = None):
        _b, t = idx.shape
        assert t <= self.config.sequence_len
        cos, sin = self.cos[:, :t], self.sin[:, :t]

        if targets is not None and self.use_nki_glue and idx.device.type == "neuron" and self.fp8_stale:
            refresh_fp8_preps(self.blocks)
            self.fp8_stale = False
        if (self.use_nki_glue and idx.device.type == "neuron" and self.bigram is None
                and self.smear is not None):
            b, t = idx.shape
            e = _EmbeddingNki.apply(idx, self.transformer.wte.weight)
            x = _NormSmear.apply(e.view(b * t, -1), self.smear.gate, t).view(b, t, -1)
        else:
            x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
            if self.bigram is not None:
                x = x + self.bigram(idx).to(dtype=x.dtype)
            x = norm(x)
            if self.smear is not None:
                x = self.smear(x)
        x0 = x
        ves = None
        if len(self.value_embeds) > 0:
            if self.use_nki_glue and idx.device.type == "neuron":
                ves = [_EmbeddingNki.apply(idx, e.weight) for e in self.value_embeds]
            else:
                ves = [e(idx).to(COMPUTE_DTYPE) for e in self.value_embeds]
            if len(self.ve_proj) > 0:
                ves = [proj(v) for proj, v in zip(self.ve_proj, ves)]
        ng = None
        if len(self.ngram_embeds) > 0:
            rows = self.ngram_embeds[0].weight.shape[0]
            glue = self.use_nki_glue and idx.device.type == "neuron"
            if glue and _NGRAM_COMPACT and _NGRAM_COMPACT[0][2].shape == idx.shape:
                ids = [c[2] for c in _NGRAM_COMPACT]       # hashed on the loader thread (same values)
            else:
                ids = [ngram_ids(idx, i, rows) for i in range(len(self.ngram_embeds))]
            if glue:
                compact = [c[:2] for c in _NGRAM_COMPACT] if _NGRAM_COMPACT else [(None, None)] * len(ids)
                parts = [_HashEmbeddingNki.apply(j, e.weight, *c) for j, e, c in zip(ids, self.ngram_embeds, compact)]
            else:
                parts = [e(j).to(COMPUTE_DTYPE) for j, e in zip(ids, self.ngram_embeds)]
            ng = parts[0]
            for part in parts[1:]:
                ng = ng + part
        mem_out = None
        mem_all = None
        mem_k = None
        mem_om = None
        if self.config.hostmem_heads:
            # Host-memory rows (40): gathered by HostMemory in training, by the scoring tables otherwise.
            mem = (self.hostmem_lookup(idx) if mem is None else mem).to(COMPUTE_DTYPE)
            if self.config.om_orders:   # (96) the OM heads' columns go to the logits only
                split = self.config.hostmem_heads * self.config.hostmem_dim
                mem_om, mem = mem[..., split:], mem[..., :split]
            # (94) the Engram gate reads the hashed heads' rows only (the count heads reach layers 0-2 through ng, as in 81);
            # (95) all heads' rows when the count heads are gated too
            n_gated = self.config.hostmem_heads if self.config.count_gate else len(self.config.hostmem_spec)
            mem_k = mem[..., :n_gated * self.config.hostmem_dim].contiguous()
            if mem.shape[-1] < self.config.n_embd:   # K*d < n_embd: zeros pad the remaining value dims
                mem = F.pad(mem, (0, self.config.n_embd - mem.shape[-1]))
            ng = mem if ng is None else ng + mem
            mem_out = mem if HOSTMEM_OUT else None
            # (94, from 91) the gated blocks get the hashed heads' rows only; the count heads' rows reach layers 0-2 through ng
            n_hashed = len(self.config.hostmem_spec) * self.config.hostmem_dim
            mem_all = F.pad(mem[..., :n_hashed], (0, mem.shape[-1] - n_hashed)) if HOSTMEM_ALL_LAYERS else None
        elif mem is not None:
            raise ValueError("mem was given to a model without host-memory heads")

        scale_mat = self.scales()
        scales = scale_mat.unbind(0)
        # Pair early block outputs with late block inputs, leaving at least one
        # intervening block. The final pair is block 0 -> block 6 at depth 7.
        skip_pairs = (len(self.blocks) - 1) // 2
        encoder_outputs: list[torch.Tensor] = []
        use_glue = self.use_nki_glue and x.device.type == "neuron"
        doc = None
        if self.config.doc_mask:
            # (96) once per forward, for every block: fp32 [B, T] ids for the NKI kernels (the training loader's copy of this
            # batch's ids when present, as with _NGRAM_COMPACT), else the boolean [B, 1, T, T] sdpa mask (CPU-built ids)
            if use_glue and targets is not None and _DOC_IDS is not None and _DOC_IDS.shape == idx.shape:
                doc = _DOC_IDS
            elif use_glue:
                doc = document_ids(idx).to(torch.float32).to(idx.device)
            else:
                doc = doc_attention_mask(document_ids(idx)).to(idx.device)
        dec_s3 = None
        if self.skip_weights is not None and use_glue:   # (92) (s0, s1, w) of every decoder block in one op
            dec_s3 = torch.cat([scale_mat[len(self.blocks) - skip_pairs:], self.skip_weights[:, None]],
                               dim=1).float().unbind(0)
        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):
            skip = encoder_outputs.pop() if layer_idx >= len(self.blocks) - skip_pairs else None
            skip_s3 = None
            if skip is not None and self.skip_weights is not None:   # (92) learned U-net skip weight
                j = layer_idx - (len(self.blocks) - skip_pairs)
                if dec_s3 is not None:
                    skip_s3 = dec_s3[j]                                # applied inside the mix-norm kernels
                else:
                    skip = skip * self.skip_weights[j].to(skip.dtype)
            vi = block.attn.ve_index
            ve = ves[vi] if ves is not None and vi is not None else None
            if ng is not None and ve is not None and layer_idx < self.config.value_embeds:
                ve = ve + ng
            gain = block.attn.mem_gain
            gate = None
            if gain is not None and mem_all is not None and block.attn.mem_ctx is not None:
                g = gain.expand(mem_k.shape[-1] // self.config.hostmem_dim)
                if self.config.engram_on_h:
                    # (93) Engram gate inside the attention (fused QKV kernel on the device); query = its normed input
                    gate = (mem_k, g, block.attn.mem_ctx, x if self.config.engram_query_x else None)
                elif use_glue:
                    # (92) Engram gate: [ve +] pad(g * gate_k(t) * mem_k), query = the block input
                    ve = _EngramGate.apply(x, mem_k, g, block.attn.mem_ctx, ve)
                else:
                    ve = _engram_eager(x, mem_k, g, block.attn.mem_ctx, self.config.n_embd, ve)
            elif gain is not None and mem_all is not None:
                # 87c: v + g * mem (no value embedding) or the value embedding plus g * mem
                ve = mem_all if ve is None else ve + gain.to(ve.dtype) * mem_all
            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve, skip_s3, gate, doc)
            else:
                if skip is not None:
                    x = x + skip
                x = block(x, x0, scale, cos, sin, ve, gate, doc)
            if layer_idx < skip_pairs:
                encoder_outputs.append(x)
        if mem_out is not None:
            x = x + mem_out.view_as(x)
        om = None
        if mem_om is not None and not OM_OFF:
            # (96) gained OM rows [B, T, OM heads * d]; the logits get om @ C^T before the softcap
            g = self.om_gain.to(mem_om.dtype)
            om = mem_om * g[:, None].expand(g.shape[0], self.config.hostmem_dim).reshape(-1)

        if targets is not None and self.use_nki_glue and x.device.type == "neuron" and HEAD_FUSED:
            if om is not None:
                return _hbm_head_apply(_HeadCEOM, x, self.lm_head.weight, targets, om, self.om_code)
            return _hbm_head_apply(_HeadCE, x, self.lm_head.weight, targets)
        if om is not None and targets is not None and x.device.type == "neuron":
            raise RuntimeError("the output memory needs the fused head (HEAD_FUSED) on the device")
        if targets is not None and self.use_nki_glue and x.device.type == "neuron":
            logits = self.compiled_head(x, self.lm_head.weight)
            return _SoftcapCE.apply(logits.view(-1, logits.size(-1)),
                                    targets.reshape(-1).to(torch.int32))
        if targets is not None and self.compiled_tail is not None:
            return self.compiled_tail(x, self.lm_head.weight, targets)
        x = norm(x)
        logits = self.lm_head(x)
        if om is not None:
            logits = logits + F.linear(om.to(logits.dtype), self.om_code.to(logits.dtype))
        if self.needs_vocab_slice:
            logits = logits[..., :self.config.vocab_size]
        logits = logits.float()
        logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
        if targets is None:
            return logits
        return _loss_tail_eager(logits, targets)


@torch.no_grad()
def health_report(model, step: int) -> str:
    """(92) s0/s1 ranges, largest |memory gain|, Engram gate scalar ranges and skip weights (rank 0, every 100th update)."""
    raw = model.block_scales.detach().float().cpu()
    bs = model.scales().detach().float().cpu()
    gains = [b.attn.mem_gain.detach().float().cpu() for b in model.transformer.h if b.attn.mem_gain is not None]
    ctx = [b.attn.mem_ctx.detach().float().cpu() for b in model.transformer.h if b.attn.mem_ctx is not None]
    line = (f"health step {step} | s0 {float(bs[:, 0].min()):.3g}..{float(bs[:, 0].max()):.3g} | "
            f"s1 {float(bs[:, 1].min()):.3g}..{float(bs[:, 1].max()):.3g} | "
            f"raw norm {float(raw.norm(dim=1).min()):.3g}..{float(raw.norm(dim=1).max()):.3g} | "
            f"gain max {max((float(g.abs().max()) for g in gains), default=0.0):.3g}")
    if ctx:
        c = torch.stack(ctx)
        line += (f" | gate c {float(c[:, 0].min()):.3g}..{float(c[:, 0].max()):.3g}"
                 f" d {float(c[:, 1].min()):.3g}..{float(c[:, 1].max()):.3g}")
    if model.skip_weights is not None:
        w = model.skip_weights.detach().float().cpu()
        line += f" | skip w {' '.join(f'{v:.2f}' for v in w.tolist())}"
    if model.om_gain is not None:
        line += f" | om gain {' '.join(f'{v:.3f}' for v in model.om_gain.detach().float().cpu().tolist())}"
    return line


def _loss_tail_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1).long(),
        ignore_index=-1,
    )


def _loss_tail(x: torch.Tensor, head_weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Final norm, unembedding GEMM, logit softcap and cross-entropy as one unit.

    Identical arithmetic to the eager path above, written as a single function so the
    Neuron backend can fuse it. The fp32 logits are `batch x seq x 32768` -- 4 GiB at
    the current training shape -- and are pure intermediate: fusing the GEMM with its epilogue
    means they never have to be materialized. Worth -2.3% of the step over compiling
    the softcap and cross-entropy alone.
    """
    logits = F.linear(norm(x), head_weight.to(x.dtype))
    logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
    flat = logits.reshape(-1, logits.size(-1))
    return F.nll_loss(
        F.log_softmax(flat, dim=-1),
        targets.reshape(-1).long(),
        ignore_index=-1,
    )


def direct_wgrad_ids(model: GPT, x_device: torch.device) -> set:
    """(82) Muon matrices whose training backward goes through _wgrad_out: every block's QKV (the PM FP8
    path) and MLP matrices, and the out-projection of the blocks on _ProjAddNormMlp / _ProjPM."""
    if not (DIRECT_WGRAD and model.use_nki_glue and x_device.type == "neuron"):
        return set()
    ids = set()
    for block in model.blocks:
        attn = block.attn
        if not (block.mlp.use_fp8 and attn.use_fp8_qkv and QKV_ROPE_FUSED and ATTN_PM and not PROJ8_PM):
            return set()
        ids.update((id(attn.c_qkv.weight), id(block.mlp.c_fc.weight), id(block.mlp.c_proj.weight)))
        if PROJ_FUSED and not attn.use_xsa:
            ids.add(id(attn.c_proj.weight))
    return ids


def install_compiled_islands(model: GPT) -> None:
    """Hand the three largest compilable subgraphs to the Neuron backend.

    Whole-model `torch.compile` is impossible on this SDK -- `neuronx-cc` fails with
    `[NCC_IMGN901] MacroGeneration assertion error: Expected Store as root!` -- and so
    does a whole `Block`. Measured on four ranks, what decides it is the **residual
    add**: `x + attn(norm(x))` ICEs, `attn(norm(x))` compiles. Each block's attention
    submodule (`F.scaled_dot_product_attention` included) and MLP submodule are
    therefore the widest islands available, and pulling even the pre-norm in with them
    measured *slower*, twice (0.1720 -> 0.1752 at six layers, 0.2105 -> 0.2147 at
    eight). Four-rank medians, same instrument that predicted 9450 steps against 9353
    actual:

        all eager               0.2037
        + MLP islands           0.1928
        + attention islands     0.1873
        + compiled loss tail    0.1720   (-15.6%)

    Same pattern as the Muon dense core: compile the subgraphs that pay for it and
    leave everything else eager.
    """
    for block in model.blocks:
        # The whole attention island is not installed: it is 9x slower than eager
        # off its tuned shape on the current Neuron SDK.
        block.mlp.compiled_forward = torch.compile(
            block.mlp.train_forward, backend="neuron", dynamic=False)
        block.mlp.compiled_residual = torch.compile(
            block.mlp.train_residual, backend="neuron", dynamic=False)
        # Compile the pre-sdpa preamble only. sdpa stays eager: the whole-attention island
        # is 9x slower than eager off its tuned 512/4-head shape, but sdpa itself already
        # lowers to a good flash kernel, so the boundary that pays is before it.
        block.attn.compiled_preamble = torch.compile(
            block.attn.eager_preamble, backend="neuron", dynamic=False)
    # `_loss_tail` omits the padded-vocab slice, which is a no-op for this tokenizer.
    # If a future tokenizer ever made it real, fall back rather than score wrong logits.
    if not model.needs_vocab_slice:
        model.compiled_tail = torch.compile(_loss_tail, backend="neuron", dynamic=False)
    # The NKI glue path is training-only, like the islands; scoring stays eager.
    model.use_nki_glue = _NKI_AVAILABLE
    for block in model.blocks:
        block.attn.use_nki_merge = _NKI_AVAILABLE
        block.attn.compiled_qkv = torch.compile(_qkv_gemm, backend="neuron", dynamic=False)
        # Contiguous 2-D RoPE tables built once, not two eager copies per layer per step.
        block.attn.rope_tables = (model.cos[0, :, 0, :].contiguous(), model.sin[0, :, 0, :].contiguous())
        block.attn.compiled_proj = torch.compile(_qkv_gemm, backend="neuron", dynamic=False)
    model.compiled_head = torch.compile(_head_gemm, backend="neuron", dynamic=False)
    global _COMPILED_EMB8_SCALE
    _COMPILED_EMB8_SCALE = torch.compile(_emb8_scale, backend="neuron", dynamic=False)
    if _NKI_AVAILABLE and MLP_FP8:
        global _COMPILED_FP8_PREP, _COMPILED_FP8_BWD
        _COMPILED_FP8_PREP = torch.compile(_fp8_mlp_prep, backend="neuron", dynamic=False)
        if QKV_FP8:
            global _COMPILED_FP8_PREP_ALL
            _COMPILED_FP8_PREP_ALL = torch.compile(_fp8_prep_all, backend="neuron", dynamic=False)
        _COMPILED_FP8_BWD = torch.compile(_fp8_mlp_bwd, backend="neuron", dynamic=False)
        if SPDB_WSUM:   # (spdB) R119_SPDB_WSUM
            global _COMPILED_FP8_BWD_PARTS
            _COMPILED_FP8_BWD_PARTS = torch.compile(_fp8_mlp_bwd_parts, backend="neuron", dynamic=False)
        for block in model.blocks:
            block.mlp.use_fp8 = True
        _KEEP_R_IDS.clear()
        _KEEP_R_IDS.update(spd1_keep_r_ids(model.blocks))   # (spd1) R119_SPD1_KEEP_R
        _SPDD_MIX_KEEP_IDS.clear()
        _SPDD_MIX_KEEP_IDS.update(spdd_mix_keep_ids(model.blocks))   # (spdD) R119_SPDD_MIX_KEEP
    if _NKI_AVAILABLE and QKV_FP8:
        global _COMPILED_LIN8_PREP, _COMPILED_LIN8_BWD
        _COMPILED_LIN8_PREP = torch.compile(_fp8_lin_prep, backend="neuron", dynamic=False)
        _COMPILED_LIN8_BWD = torch.compile(_fp8_lin_bwd, backend="neuron", dynamic=False)
        global _COMPILED_VEQKV_WGRAD
        _COMPILED_VEQKV_WGRAD = torch.compile(_ve_qkv_wgrad, backend="neuron", dynamic=False)
        for block in model.blocks:
            block.attn.use_fp8_qkv = True


def remove_compiled_islands(model: GPT) -> None:
    """Put the eager path back before anything reads logits out of the model.

    Scoring calls `model(x)` with no targets, at batch sizes 1 and 2 rather than the
    training shape, so leaving the islands installed would trace fresh inference-only
    graphs inside `EVAL_TIMEOUT_SECONDS`. Nothing on the scored forward path should
    depend on the compiler
    `load_for_eval` builds a fresh model and never installs
    them at all.
    """
    for block in model.blocks:
        block.attn.compiled_preamble = None
        block.mlp.compiled_forward = None
        block.mlp.compiled_residual = None
        block.mlp.use_fp8 = False
    _FP8_PREP_CACHE.clear()
    model.compiled_tail = None
    model.use_nki_glue = False
    for block in model.blocks:
        block.attn.use_nki_merge = False
        block.attn.compiled_proj = None
        block.attn.use_fp8_qkv = False
        block.attn.rope_tables = None


def build_config(depth: int | None = None, n_embd: int = N_EMBD) -> GPTConfig:
    """(d22) depth None: DEPTH at call time (R119_DEPTH, read after the package freeze anchor; default 19)."""
    if depth is None:
        depth = DEPTH
    assert n_embd % HEAD_DIM == 0, (n_embd, HEAD_DIM)
    return GPTConfig(
        sequence_len=SEQ_LEN,
        vocab_size=TOKENIZER_VOCAB_SIZE,
        n_layer=depth,
        n_head=n_embd // HEAD_DIM,
        n_embd=n_embd,
        use_bigram_hash=USE_BIGRAM_HASH,
        bigram_vocab_size=BIGRAM_VOCAB_SIZE,
        bigram_dim=BIGRAM_DIM,
        xsa_last_n=XSA_LAST_N,
        use_smear=USE_SMEAR,
        value_embeds=VALUE_EMBEDS,
        ngram_tables=NGRAM_TABLES,
        hostmem_heads=len(HOSTMEM_HEADS) + len(COUNT_ORDERS),
        hostmem_rows=HOSTMEM_ROWS if HOSTMEM_HEADS else 0,
        hostmem_dim=HOSTMEM_DIM if HOSTMEM_HEADS else 0,
        hostmem_prime=HOSTMEM_PRIME if HOSTMEM_HEADS else 0,
        hostmem_spec=_e4_spec(),
        count_orders=tuple(COUNT_ORDERS),
        count_slots=tuple(COUNT_SLOTS),
        count_chunk_bits=COUNT_CHUNK_BITS if COUNT_ORDERS else 0,
        count_seed=COUNT_SEED if COUNT_ORDERS else 0,
        count_keep=tuple(COUNT_KEEP) if COUNT_ORDERS else (),
        count_min=tuple(COUNT_MINS) if COUNT_ORDERS else (),
        count_prune=COUNT_PRUNE and bool(COUNT_ORDERS),
        count_gate=COUNT_GATE and bool(COUNT_ORDERS),
        use_ortho_init=USE_ORTHO_INIT,
        engram_gate=ENGRAM_GATE and bool(HOSTMEM_HEADS),
        skip_weights=SKIP_WEIGHTS,
        norm_scales=NORM_SCALES,
        engram_on_h=ENGRAM_FUSED and ENGRAM_GATE and bool(HOSTMEM_HEADS),
        engram_query_x=ENGRAM_QUERY == "x",
        om_orders=tuple(OM_ORDERS) if HOSTMEM_HEADS else (),
        om_rows=tuple(m * HOSTMEM_ROWS for m in OM_SLOTS[:len(OM_ORDERS)]) if HOSTMEM_HEADS else (),
        om_primes=tuple(OM_PRIMES[:len(OM_ORDERS)]) if HOSTMEM_HEADS else (),
        om_seed=OM_SEED if OM_ORDERS and HOSTMEM_HEADS else 0,
        hostmem_canon=(CANON or E4_CANON_FULL) and bool(HOSTMEM_HEADS),
        om_code_seed=OM_CODE_SEED if OM_ORDERS and HOSTMEM_HEADS else 0,
        doc_mask=DOC_MASK,
        hostmem_hash=E4_HASH if HOSTMEM_HEADS else "",
        hostmem_primes=e4_primes_below(HOSTMEM_PRIME, len(HOSTMEM_HEADS)) if E4_HASH == "xor" and HOSTMEM_HEADS else (),
        hostmem_span=(tuple((2 if k in E4_SPAN_PREV else 1) if k in E4_SPAN else 0 for k in range(len(HOSTMEM_HEADS)))
                      if E4_SPAN and HOSTMEM_HEADS else ()),
        hostmem_span_cap=E4_SPAN_CAP if E4_SPAN and HOSTMEM_HEADS else 0,
        hostmem_canon_full=E4_CANON_FULL and bool(HOSTMEM_HEADS),
    )


def _e4_spec() -> tuple:
    """(e4) The hashed heads' multipliers: HOSTMEM_HEADS (v19) by default; under R119_MEM_HASH=xor one odd multiplier
    vector below E4_MULT_BOUND from random.Random(E4_XOR_SEED), its first `order` entries per n-gram head (Engram: one
    vector per layer shared by every order); a span head k gets E4_SPAN_CAP + 2 multipliers from
    random.Random(E4_SPAN_SEED * 1000 + k) (uniform in [prime/8, prime) for the linear hash, odd below E4_MULT_BOUND
    for xor)."""
    heads = [tuple(int(c) for c in head) for head in HOSTMEM_HEADS]
    if bad := [k for k in E4_SPAN if not 0 <= k < len(heads)]:
        raise ValueError(f"(e4) R119_MEM_SPAN heads {bad} out of range 0..{len(heads) - 1}")
    if E4_HASH == "xor" and heads:
        rng = random.Random(E4_XOR_SEED)
        vec = tuple(2 * rng.randrange(E4_MULT_BOUND // 2) + 1 for _ in range(max(map(len, heads))))
        heads = [vec[:len(h)] for h in heads]
    for k in E4_SPAN:
        rng = random.Random(E4_SPAN_SEED * 1000 + k)
        heads[k] = tuple((2 * rng.randrange(E4_MULT_BOUND // 2) + 1) if E4_HASH == "xor"
                         else rng.randrange(HOSTMEM_PRIME // 8, HOSTMEM_PRIME) for _ in range(E4_SPAN_CAP + 2))
    return tuple(heads)


# -----------------------------------------------------------------------------
# Optimizer

POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
]
ANVIL_FROBENIUS_MARGIN = 1.05
ANVIL_FROBENIUS_EPS = 1e-6
ANVIL_FAST_BETA = 0.85
ANVIL_SLOW_BETA = 0.98
ANVIL_FAST_WEIGHT = 0.4385
ANVIL_ENGAGE_STEP = 514
# (89) Commit bound: a matrix whose weights move by more than ANVIL_MAX_STEP x lr x sqrt(3) in any element during one
# update is restored like a non-finite one (normal steps move at most ~0.23 x effective lr).
ANVIL_MAX_STEP = 4.0
ANVIL_BETA_MIN = 0.85
ANVIL_BETA_MAX = 0.93
ANVIL_BETA_WARMUP = 240
ANVIL_BETA_COOLDOWN = 50


@torch.no_grad()
def _anvil_tensor_core(g, w, velocity, second, lr, rails):
    """Update a rank's packed matrices with twin rails and the six-map Anvil cascade.

    FP32 masters replace upstream's equivalent split bf16/uint16 representation.
    ``rails`` holds Nesterov lookahead, fast EMA beta and fast blend weight. All
    schedule values enter as runtime tensors, avoiding scalar-specialized recompiles.
    Weight decay retains the control's coefficient, with the Anvil slow-rail gate.
    """
    velocity[0].lerp_(g, 1.0 - rails[1])
    velocity[1].lerp_(g, 1.0 - ANVIL_SLOW_BETA)
    blend = rails[2] * velocity[0] + (1.0 - rails[2]) * velocity[1]
    mixed = g.lerp(blend, rails[0])
    x = mixed.bfloat16()
    tall = x.shape[-2] > x.shape[-1]
    gram = x.mT @ x if tall else x @ x.mT
    trace = gram.diagonal(dim1=-2, dim2=-1).float().sum(-1)[..., None, None]
    divisor = trace.clamp_min(0.0).sqrt() * ANVIL_FROBENIUS_MARGIN + ANVIL_FROBENIUS_EPS
    x = (x.float() / divisor).bfloat16()
    gram = (gram.float() / divisor.square()).bfloat16()
    for index, (a, b, c) in enumerate(ANVIL_MAPS):
        if index > 0:
            gram = x.mT @ x if tall else x @ x.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = (torch.baddbmm(x, x, polynomial, beta=a) if tall
             else torch.baddbmm(x, polynomial, x, beta=a))
    # Same equalizer axis and beta2=0.9 as upstream and the current control.
    red_dim = -1 if w.shape[-2] >= w.shape[-1] else -2
    power = x.float().square().mean(dim=red_dim, keepdim=True)
    lanes = x.size(red_dim)
    norm_before = (power.sum(dim=(-2, -1), keepdim=True) * lanes).sqrt()
    second.lerp_(power, 0.1)
    gain = second.clamp_min(1e-10).rsqrt()
    norm_after = ((power * lanes) * gain.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    update = x * (gain * norm_before / norm_after.clamp_min(1e-10)).to(x.dtype)
    effective_lr = lr * max(1.0, w.shape[-2] / w.shape[-1]) ** 0.5
    aligned = (velocity[1] * w) >= 0
    w.sub_(effective_lr * update.float() + effective_lr * WEIGHT_DECAY * w * aligned)
    return w


_COMPILED_ANVIL_TENSOR_CORE = None


@torch.no_grad()
def _small_adamw_core(p, grad, exp_avg, exp_avg_sq, scalars, one_minus_beta1: float,
                      one_minus_beta2: float, eps: float):
    """Eager AdamW for one small parameter
    `scalars` = [decay, lr / bias1, 1 / bias2].

    The schedule values are a runtime fp32 tensor, never Python constants, so a changing
    LR or bias correction cannot trigger the recompiles that sank compiled-scalar-adamw.
    """
    p.mul_(scalars[0])
    exp_avg.lerp_(grad, one_minus_beta1)
    exp_avg_sq.lerp_(grad.square(), one_minus_beta2)
    p.sub_(scalars[1] * exp_avg / ((exp_avg_sq * scalars[2]).sqrt() + eps))


_COMPILED_SMALL_ADAMW = None


def _small_adamw_multi(ps, grads, exp_avgs, exp_avg_sqs, scalars, one_minus_beta1: float,
                       one_minus_beta2: float, eps: float):
    """`_small_adamw_core` over a list of tensors in one graph (identical per-element math)."""
    for p, g, a, b in zip(ps, grads, exp_avgs, exp_avg_sqs):
        _small_adamw_core(p, g, a, b, scalars, one_minus_beta1, one_minus_beta2, eps)


_COMPILED_SMALL_ADAMW_MULTI = None


def _compiled_small_adamw_multi():
    global _COMPILED_SMALL_ADAMW_MULTI
    if _COMPILED_SMALL_ADAMW_MULTI is None:
        _COMPILED_SMALL_ADAMW_MULTI = torch.compile(_small_adamw_multi, backend="neuron", dynamic=False)
    return _COMPILED_SMALL_ADAMW_MULTI


def _compiled_small_adamw():
    global _COMPILED_SMALL_ADAMW
    if _COMPILED_SMALL_ADAMW is None:
        _COMPILED_SMALL_ADAMW = torch.compile(_small_adamw_core, backend="neuron", dynamic=False)
    return _COMPILED_SMALL_ADAMW


def _compiled_anvil_tensor_core():
    """Lazily create the Neuron graph
    Dynamo specializes separately per static shape."""
    global _COMPILED_ANVIL_TENSOR_CORE
    if _COMPILED_ANVIL_TENSOR_CORE is None:
        _COMPILED_ANVIL_TENSOR_CORE = torch.compile(
            _anvil_tensor_core,
            backend="neuron",
            dynamic=False,
        )
    return _COMPILED_ANVIL_TENSOR_CORE


class AnvilAdamW(torch.optim.Optimizer):
    """AdamW for embeddings/head/scalars, packed Muon for same-shaped matrices.

    Per-group state is cached in the group dict on first use so the step path does
    no dict-of-dict lookups, no `unbind` re-derivation and no list rebuilding
    the
    device operations it issues are the same ones, in the same order.
    """

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_groups = [g for g in self.param_groups if g["kind"] == "adamw"]
        self._anvil_groups = [g for g in self.param_groups if g["kind"] == "anvil"]
        if len(self._adamw_groups) + len(self._anvil_groups) != len(self.param_groups):
            raise ValueError("param groups must be 'adamw' or 'anvil'")
        # step() must issue groups in construction order, as the device queue and the
        # collectives before it are ordered; keep the original sequence.
        self._ordered = [(g["kind"] == "anvil", g) for g in self.param_groups]

    @torch.no_grad()
    def prepare_packed_grads(self) -> None:
        """Allocate each Muon group's packed gradient buffer (filled by the gradient sync)."""
        for group in self._anvil_groups:
            if not group["params"]:
                continue
            state = self._anvil_state(group)
            if "grads_packed" not in state:
                state["grads_packed"] = torch.zeros_like(state["params_packed"])
            for param in state["params"]:
                param.grad = None      # packed by the gradient sync, never aliased (see zero_grad)
        self._packed = True

    def zero_grad(self, set_to_none: bool = True) -> None:
        if not getattr(self, "_packed", False):
            return super().zero_grad(set_to_none=set_to_none)
        for group in self._adamw_groups:
            for p in group["params"]:
                p.grad = None
        for group in self._anvil_groups:
            state = group.get("_state")
            if state is not None and "grads_packed" in state:
                # `.grad = None`, not views into `grads_packed`: with a live `.grad` autograd
                # zero-fills 377 MB and then adds each new gradient in place (36 extra
                # launches). The sync packs the fresh gradients with one `cat` instead.
                for param in state["params"]:
                    param.grad = None

    def set_schedule(self, lrm: float, momentum: float) -> None:
        for group in self.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        for group in self._anvil_groups:
            group["momentum"] = momentum

    @torch.no_grad()
    def _adamw_state(self, group):
        state = group.get("_state")
        if state is None:
            entries = []
            for p in group["params"]:
                entries.append((p, torch.zeros_like(p), torch.zeros_like(p)))
            beta1, beta2 = group["betas"]
            state = group["_state"] = {
                "entries": entries, "beta1": beta1, "beta2": beta2,
                "one_minus_beta1": 1 - beta1, "one_minus_beta2": 1 - beta2,
                "eps": group["eps"], "weight_decay": group["weight_decay"], "step": 0,
            }
            p0 = group["params"][0] if group["params"] else None
            # The NKI AdamW pays off only on the two large tables; tiny scalar groups
            # stay eager. Off-device it is unavailable and everything stays eager.
            if (p0 is not None and _NKI_AVAILABLE and p0.device.type == "neuron"
                    and all(p.numel() >= (1 << 20) and p.numel() % 128 == 0
                            and p.dtype == torch.float32 for p in group["params"])):
                scalars = torch.zeros((3, 128, 1), dtype=torch.float32, device=p0.device)
                state.update(nki=True, scalars=scalars,
                             scalars_host=torch.zeros((3, 128, 1), dtype=torch.float32),
                             step_size=scalars[0], inv_bc2_sqrt=scalars[1], wd_factor=scalars[2])
            elif p0 is not None and p0.device.type == "neuron":
                # The scalar groups (block_scales, SmearGate): ~13 eager launches per
                # parameter cost 1.3-1.5 ms per group for 14 and 1024 values.
                state.update(small=True,
                             small_scalars=torch.zeros(3, dtype=torch.float32, device=p0.device),
                             small_scalars_host=torch.zeros(3, dtype=torch.float32))
        return state

    @torch.no_grad()
    def _adamw_step(self, group):
        state = self._adamw_state(group)
        state["step"] += 1
        lr = group["lr"]
        decay = 1 - lr * state["weight_decay"]
        eps = state["eps"]
        one_minus_beta1 = state["one_minus_beta1"]
        one_minus_beta2 = state["one_minus_beta2"]
        bias1 = 1 - state["beta1"] ** state["step"]
        bias2 = 1 - state["beta2"] ** state["step"]
        if state.get("nki"):
            # Schedule scalars are device tensors, so a changing LR is a runtime input,
            # not a new compiled kernel. The kernel returns new tensors: copy the
            # parameter back in place and adopt the new moment buffers.
            # Written from the host, never with `fill_`: eager ops bake scalar values into
            # compiled kernels, and bias correction changes every step, so `fill_` would
            # compile a new kernel on every step (measured: 451 -> 2019 ms).
            host = state["scalars_host"]
            host[0].fill_(lr / bias1)
            host[1].fill_(1.0 / math.sqrt(bias2))
            host[2].fill_(decay)
            state["scalars"].copy_(host)
            entries = []
            for p, exp_avg, exp_avg_sq in state["entries"]:
                if p.grad is None:
                    entries.append((p, exp_avg, exp_avg_sq))
                    continue
                res = adamw_kernel[2](
                    p.view(-1), p.grad.view(-1), exp_avg.view(-1), exp_avg_sq.view(-1), None,
                    state["step_size"], state["inv_bc2_sqrt"], state["wd_factor"],
                    p.numel(), state["beta1"], state["beta2"], eps)
                p.data = res[0].view_as(p)   # adopt, like the moments: no 200 MB copy-back
                entries.append((p, res[1].view_as(p), res[2].view_as(p)))
            state["entries"] = entries
            return
        if state.get("small"):
            host = state["small_scalars_host"]
            host[0] = decay
            host[1] = lr / bias1
            host[2] = 1.0 / bias2
            state["small_scalars"].copy_(host)
            live = [e for e in state["entries"] if e[0].grad is not None]
            if live:
                # One compiled graph per group over all its tensors, not one launch per tensor.
                _compiled_small_adamw_multi()(
                    [p.detach() for p, _, _ in live], [p.grad for p, _, _ in live],
                    [a for _, a, _ in live], [b for _, _, b in live], state["small_scalars"],
                    one_minus_beta1, one_minus_beta2, eps)
            return
        for p, exp_avg, exp_avg_sq in state["entries"]:
            grad = p.grad
            if grad is None:
                continue
            p.mul_(decay)
            exp_avg.lerp_(grad, one_minus_beta1)
            exp_avg_sq.lerp_(grad.square(), one_minus_beta2)
            update = exp_avg / bias1 / ((exp_avg_sq / bias2).sqrt() + eps)
            p.add_(update, alpha=-lr)

    @torch.no_grad()
    def _anvil_state(self, group):
        state = group.get("_state")
        if state is not None:
            return state
        params = group["params"]
        splits = group["splits"]
        unit = tuple(group["unit_shape"])
        p0 = params[0]
        n = sum(splits)
        offsets, run = [], 0
        for split in splits:
            offsets.append(run)
            run += split

        # Data-parallel sharding of the orthogonalization.  Every rank holds the same
        # all-reduced gradients, so today every rank runs the identical Newton-Schulz
        # over every matrix -- three quarters of that work is redundant.  Own one
        # contiguous slice of the packed rows instead and `all_gather` the updated
        # master weights afterwards.  A packed row is an independently orthogonalized
        # matrix (that is what `splits` means), so a shard boundary may fall inside a
        # parameter without changing any update.
        world, rank = _dp_world_rank()
        # Round the row count up to a multiple of the world size so every rank owns an
        # equally sized slice, which is what `all_gather_into_tensor` requires.  The
        # pad rows stay zero for the life of the run: Newton-Schulz on a zero gradient
        # yields a zero update (the 1e-6 and clamp_min guards keep it finite), and no
        # `param_views` entry ever reads them.
        shard = (n + world - 1) // world
        n_pad = shard * world
        lo = rank * shard

        state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
        velocity = torch.zeros(2, shard, *unit, dtype=p0.dtype, device=p0.device)
        second = torch.zeros(shard, *state_cols, dtype=torch.float32, device=p0.device)
        # Zeros, not `empty`: the pad rows are never written and must not be garbage.
        shard_grads = torch.zeros(shard, *unit, dtype=p0.dtype, device=p0.device)
        stacked_params = torch.zeros(n_pad, *unit, dtype=p0.dtype, device=p0.device)
        # Per-parameter copy, not a foreach batch: the packed initialization is the
        # one place this optimizer has been observed to stall on Neuron.
        for param, split, off in zip(params, splits, offsets):
            stacked_params[off:off + split].copy_(param.reshape(split, *unit))
        # Re-point every parameter at its rows of the packed buffer, so the all_gather
        # below writes the model weights directly and the per-step `_foreach_copy_`
        # writeback (1.8 ms/step measured) disappears. Gradients are separate tensors
        # and are unaffected; checkpoints copy each view to the CPU on its own.
        for param, split, off in zip(params, splits, offsets):
            param.data = stacked_params[off:off + split].view_as(param)
        if world > 1:
            shard_params = stacked_params[lo:lo + shard].clone()
        else:
            # One rank owns everything; alias the packed buffer so the step needs no
            # gather and no copy at all.
            shard_params = stacked_params

        # Which slice of which parameter's gradient lands where in `shard_grads`.
        # Parameters with no overlap are absent, so this rank never touches them.
        plan = []
        for param, split, off in zip(params, splits, offsets):
            begin, end = max(off, lo), min(off + split, lo + shard)
            if begin < end:
                plan.append((param, split, begin - off, end - off, begin - lo, end - lo))

        state = group["_state"] = {
            "params": params,
            "splits": splits,
            "offsets": offsets,
            "unit": unit,
            "plan": plan,
            "grads": shard_grads,
            "params_packed": stacked_params,
            "shard_params": shard_params,
            # One writeback view per parameter, shaped like the parameter itself.
            "velocity": velocity,
            "second": second,
            "lr": torch.zeros((), dtype=torch.float32, device=p0.device),
            "momentum": torch.zeros((), dtype=torch.float32, device=p0.device),
            "sched_host": torch.zeros(2, dtype=torch.float32),
            "neuron": p0.device.type == "neuron",
            "world": world,
        }
        print0(
            f"anvil group {unit[0]}x{unit[1]}: {n} matrices -> {shard} per rank "
            f"({world} ranks, {n_pad - n} padded), {len(plan)} local grad copies"
        )
        return state

    @torch.no_grad()
    def _anvil_step(self, group):
        if not group["params"]:
            return
        state = self._anvil_state(group)
        unit = state["unit"]
        g = state["grads"]
        for param, split, src_lo, src_hi, dst_lo, dst_hi in ([] if "grads_packed" in state else state["plan"]):
            grad = param.grad
            if grad is None:
                g[dst_lo:dst_hi].zero_()
            else:
                g[dst_lo:dst_hi].copy_(grad.reshape(split, *unit)[src_lo:src_hi])
        # One shared H2D copy refreshes all four scalars, and only when they change.
        sched = self.__dict__.setdefault("_anvil_sched", {
            "values": torch.zeros(4, dtype=torch.float32, device=state["lr"].device),
            "host": torch.zeros(4, dtype=torch.float32), "last": None})
        step = self.__dict__.get("_anvil_step_index", 0)
        fast_beta = group["momentum"] if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_BETA
        fast_weight = 1.0 if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_WEIGHT
        key = (group["lr"], group["momentum"], fast_beta, fast_weight)
        if sched["last"] != key:
            for i, value in enumerate(key):
                sched["host"][i] = value
            sched["values"].copy_(sched["host"])
            sched["last"] = key
        core = _compiled_anvil_tensor_core() if state["neuron"] else _anvil_tensor_core
        core(g, state["shard_params"], state["velocity"], state["second"],
             sched["values"][0], sched["values"][1:])
        if state["world"] > 1:
            # Republish this rank's freshly updated rows; every other row arrives from
            # the rank that owns it.  `shard_params` and `params_packed[lo:lo+shard]`
            # hold the same bits afterwards, so the shard needs no copy back.
            # Async: `step` overlaps the gather with the remaining groups' updates.
            return dist.all_gather_into_tensor(state["params_packed"], state["shard_params"], async_op=True)
        return None

    @torch.no_grad()
    def step(self):
        # Muon groups first, each parameter all-gather left in flight, then the AdamW groups:
        # the gathers overlap the later Muon cores and all AdamW work (disjoint parameters,
        # so the result is unchanged). Every gather completes before `step` returns.
        pending = []
        for is_anvil, group in self._ordered:
            if is_anvil:
                handle = self._anvil_step(group)
                if handle is not None:
                    pending.append(handle)
        for is_anvil, group in self._ordered:
            if not is_anvil:
                self._adamw_step(group)
        for handle in pending:
            handle.wait()
        self._anvil_step_index = self.__dict__.get("_anvil_step_index", 0) + 1


@torch.no_grad()
def _anvil_owner_core(g, w, velocity, second, lr, rails, bad=None):
    """Anvil update of this rank's owned chunk from a MUON_GRAD_DTYPE gradient; returns the chunk in COMM_DTYPE."""
    _anvil_tensor_core(_guarded(g.float(), bad), w, velocity, second, lr, rails)
    return w.reshape(-1).to(COMM_DTYPE)


def _pack_chunks(grads, pad, tail):
    """Flatten owner-ordered gradients into one MUON_GRAD_DTYPE reduce-scatter input."""
    parts = [g.reshape(-1).to(MUON_GRAD_DTYPE) for g in grads]
    if pad:
        parts.append(torch.zeros(pad, dtype=MUON_GRAD_DTYPE, device=grads[0].device))
    parts.append(torch.zeros(tail, dtype=MUON_GRAD_DTYPE, device=grads[0].device))
    return torch.cat(parts)


def _pack_tables(grads, world: int):
    """[V, D] table gradients -> rank-major [world, T, V/world, D] TABLE_GRAD_DTYPE input."""
    return torch.stack([g.reshape(world, -1, g.shape[-1]) for g in grads], dim=1).to(TABLE_GRAD_DTYPE).reshape(-1)


def _unpack_tables(gathered, world: int, count: int, rows: int, cols: int):
    """Rank-major gathered table shards -> ``count`` contiguous fp32 [rows, cols] tables."""
    view = gathered.view(world, count, rows // world, cols)
    return [view[:, i].reshape(rows, cols).float() for i in range(count)]


def _small_adamw_dev(ps, grads, exp_avgs, exp_avg_sqs, lrm, t, lr0: float, beta1: float,
                     beta2: float, eps: float, wd: float, bad=None):
    """`_small_adamw_core` with lr and bias corrections derived on device from ``lrm`` and ``t``."""
    t.add_(1.0)
    lr = lrm * lr0
    bias1 = 1.0 - torch.pow(torch.full_like(t, beta1), t)
    bias2 = 1.0 - torch.pow(torch.full_like(t, beta2), t)
    for p, g, a, b in zip(ps, grads, exp_avgs, exp_avg_sqs):
        g = _guarded(g, bad)
        p.mul_(1.0 - lr * wd)
        a.lerp_(g, 1.0 - beta1)
        b.lerp_(g.square(), 1.0 - beta2)
        p.sub_((lr / bias1) * a / ((b / bias2).sqrt() + eps))


def _table_adamw(g, w, m, v, lrm, t, hparams, bad=None):
    """AdamW on the owned table rows; bias correction is computed on device from ``t``.

    Same per-element update as the NKI AdamW kernel: m, v moments, then
    ``w * (1 - lr*wd) - (lr / bias1) * m / (sqrt(v) / sqrt(bias2) + eps)``.
    """
    t.add_(1.0)
    outs = []
    for i, (lr0, beta1, beta2, eps, wd) in enumerate(hparams):
        gi = _guarded(g[i].float(), bad)
        lr = lrm * lr0
        m[i].mul_(beta1).add_(gi, alpha=1.0 - beta1)
        v[i].mul_(beta2).addcmul_(gi, gi, value=1.0 - beta2)
        bias1 = 1.0 - torch.pow(torch.full_like(t, beta1), t)
        bias2 = 1.0 - torch.pow(torch.full_like(t, beta2), t)
        denom = v[i].sqrt() * torch.rsqrt(bias2) + eps
        w[i].mul_(1.0 - lr * wd).sub_((lr / bias1) * m[i] / denom)
        outs.append(w[i].to(COMM_DTYPE))
    return torch.stack(outs).reshape(-1)


def _muon_mixed_try(large, small, slots):
    """(d22) One mixed layout at `slots` slots per chunk, or None if a chunk before the last would need padding.

    Per chunk: the parameter still in progress (its remaining units, from offset 0, so its units stay consecutive),
    then whole large units while they fit, then small units as fill; a small parameter that does not fit continues at
    the next chunk's start. Members are (group, param, slot offset, k units, unit)."""
    queues = (list(large), list(small))
    chunks, cur = [], None
    while cur is not None or queues[0] or queues[1]:
        members, used = [], 0
        for q in (None, 0, 1):
            while used < slots:
                if cur is None:
                    if q is None or not queues[q] or queues[q][0][4] > slots - used:
                        break
                    cur = [queues[q].pop(0), 0]
                e, i = cur
                k = min(e[2] - i, (slots - used) // e[4])
                if k == 0:
                    break
                members.append((e[0], e[1], used, k, e[3]))
                used += k * e[4]
                cur[1] += k
                if cur[1] == e[2]:
                    cur = None
                else:
                    break
            if cur is not None:
                break
        if not members:
            return None
        chunks.append(members)
        if used < slots and (cur is not None or queues[0] or queues[1]):
            return None
    return chunks


def _muon_plan_mixed(units, world: int, max_chunk: int):
    """(d22) Mixed-unit owner chunks: `units` is _setup_muon's (group, param, split, unit) list. A slot is the smallest
    unit; chunks hold the fewest slots (>= the largest unit, >= total / world) for which a layout fits the ranks.
    Every unit stays whole on one owner. Returns (chunk elements, slot elements, chunks) or None if no layout below
    max_chunk elements exists (the caller then keeps the homogeneous plan)."""
    slot = min(u[0] * u[1] for _, _, _, u in units)
    entries = []
    for group, param, split, unit in units:
        per = unit[0] * unit[1]
        if per % slot or param.numel() != split * per:
            return None
        entries.append((group, param, split, unit, per // slot))
    total = sum(e[2] * e[4] for e in entries)
    large = [e for e in entries if e[4] > 1]
    small = sorted((e for e in entries if e[4] == 1), key=lambda e: e[2])   # single matrices first, then split ones
    slots = max(max(e[4] for e in entries), -(-total // world))
    while slots * slot < max_chunk:
        chunks = _muon_mixed_try(large, small, slots)
        if chunks is not None and len(chunks) <= world:
            return slots * slot, slot, chunks
        slots += 1
    return None


@torch.no_grad()
def _anvil_mixed_core(g, masters, velocities, seconds, lr, rails, bad, layout, pad):
    """(d22) Anvil update of a mixed owner chunk: one _anvil_tensor_core per same-unit segment (per-unit arithmetic as
    in the homogeneous core); returns the chunk in COMM_DTYPE (pad slots zero)."""
    g = _guarded(g.float(), bad)
    outs = []
    for (a, b, k, unit), w, velocity, second in zip(layout, masters, velocities, seconds):
        _anvil_tensor_core(g[a:b].view(k, *unit), w, velocity, second, lr, rails)
        outs.append(w.reshape(-1).to(COMM_DTYPE))
    if pad:
        outs.append(torch.zeros(pad, dtype=COMM_DTYPE, device=g.device))
    return torch.cat(outs)


class PackedAnvilAdamW(torch.optim.Optimizer):
    """AnvilAdamW with owner-chunk Muon communication and ZeRO-1 vocab tables.

    Muon matrices (``anvil`` groups) are packed in groups of equal unit shape into
    owner chunks of ``chunk`` elements, one chunk per rank (ranks past the chunk
    count own nothing). Each owner keeps the fp32 master, rails and second moments
    of its chunk only. Gradients are reduce-scattered in MUON_GRAD_DTYPE and updated
    weights all-gathered in COMM_DTYPE; every rank's live weights are the COMM_DTYPE-rounded
    masters, which is what the bf16 forward reads anyway.

    The large AdamW tables (``adamw`` groups whose 2-D parameters have >= 1M
    elements and rows divisible by the world size) are row-sharded: rank r owns
    rows ``[r*V/W, (r+1)*V/W)``, matching LateGroupEMA's partition. Small AdamW
    parameters keep the replicated all-reduce and compiled small-AdamW path.
    """

    # (82) ids of Muon matrices whose backward writes the packed gradient view itself (DIRECT_WGRAD).
    direct_ids: set = frozenset()

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        world, rank = _dp_world_rank()
        self.world, self.rank = world, rank
        self._anvil_groups = [g for g in self.param_groups if g["kind"] == "anvil"]
        self._adamw_groups = [g for g in self.param_groups if g["kind"] == "adamw"]
        self._setup_muon()
        self._setup_tables()
        self._small_groups = []
        for group in self._adamw_groups:
            small = [p for p in group["params"] if id(p) not in self._table_ids]
            if small:
                self._small_groups.append((group, small))
        self._small_state = {}
        self._step_index = 0
        self._sched_last = None
        device = next(p for g in self.param_groups for p in g["params"]).device
        self._lrm_dev = torch.ones((), dtype=torch.float32, device=device)
        self._lrm_host = torch.ones((), dtype=torch.float32)
        self._lrm_last = 1.0

    # -- Muon owner chunks -------------------------------------------------
    @torch.no_grad()
    def _setup_muon(self):
        world, rank = self.world, self.rank
        units = []        # (group, param, split, unit)
        for group in self._anvil_groups:
            unit = tuple(group["unit_shape"])
            for param, split in zip(group["params"], group["splits"]):
                units.append((group, param, split, unit))
        if not units:
            self._muon = None
            return
        largest = max(p.numel() for _, p, _, _ in units)
        by_unit: dict = {}
        for group, param, split, unit in units:
            by_unit.setdefault(unit, []).append((group, param, split))
        # Smallest whole multiple of the largest matrix whose owner chunks fit on the ranks
        # (27-depth24-fast's plan; 19 blocks x 1536 is the deepest width-1536 model that fits one per rank).
        for multiple in range(1, MUON_CHUNK_MAX_MULTIPLE + 1):
            chunk = largest * multiple
            chunks = []       # (unit, [(group, param, split)], trailing pad units)
            for unit in sorted(by_unit, key=lambda u: (-u[0] * u[1], u)):
                per = unit[0] * unit[1]
                if chunk % per:
                    raise ValueError(f"unit {unit} does not tile chunk {chunk}")
                cur, used = [], 0
                # Largest first, so whole-chunk matrices never strand a partial chunk.
                for group, param, split in sorted(by_unit[unit], key=lambda e: -e[1].numel()):
                    if used + param.numel() > chunk:
                        chunks.append((unit, cur, (chunk - used) // per))
                        cur, used = [], 0
                    cur.append((group, param, split))
                    used += param.numel()
                if cur:
                    chunks.append((unit, cur, (chunk - used) // per))
            if len(chunks) <= world:
                break
        if MUON_MIXED and (multiple > 1 or len(chunks) > world):
            # (d22) whole matrices per chunk would double the chunk (above 19 blocks at 64 ranks): mixed-unit chunks
            mixed = _muon_plan_mixed(units, world, chunk if len(chunks) <= world else 1 << 62)
            if mixed is not None:
                self._setup_muon_mixed(*mixed)
                return
        n = len(chunks)
        if n > world:
            raise ValueError(f"{n} Muon chunks exceed {world} ranks")
        if any(pad for _, _, pad in chunks[:-1]):
            raise ValueError("only the last Muon chunk may be padded")
        p0 = units[0][1]
        # Re-point every matrix at its slot of one live buffer, in owner order.
        live = torch.zeros(n * chunk, dtype=p0.dtype, device=p0.device)
        order = []
        for index, (unit, members, pad) in enumerate(chunks):
            offset = index * chunk
            for _, param, _ in members:
                live[offset:offset + param.numel()].copy_(param.reshape(-1))
                param.data = live[offset:offset + param.numel()].view_as(param)
                order.append(param)
                offset += param.numel()
        own = chunks[rank] if rank < n else None
        # Persistent reduce-scatter input with every matrix gradient as a view at its live-buffer offset
        # (the layout `_pack_chunks` builds). Allocated once, before device memory fragments: at device
        # batch 16 a fresh 1.81 GB pack failed with 17.3 GB free in the runtime (42 capture-06). Autograd
        # accumulates into the views in place, and the sync reduce-scatters the buffer without a copy.
        grads_buf = torch.zeros(world * chunk, dtype=MUON_GRAD_DTYPE, device=p0.device)
        views = []
        for index, (unit, members, pad) in enumerate(chunks):
            offset = index * chunk
            for _, param, _ in members:
                views.append((param, grads_buf[offset:offset + param.numel()].view_as(param)))
                offset += param.numel()
        if HBM_HEAD_SCRATCH and p0.device.type == "neuron" and DIRECT_WGRAD:
            # (hbm1) dead from the weight all-gather's copy-out to the first block backward: the head's logits go here
            global _HBM_HEAD_BUF
            _HBM_HEAD_BUF = grads_buf.view(torch.bfloat16)
        state = {"chunk": chunk, "count": n, "live": live, "order": order,
                 "grads_buf": grads_buf, "grad_views": views,
                 "tail_pad": chunks[-1][2] * chunks[-1][0][0] * chunks[-1][0][1],
                 "grad": torch.zeros(chunk, dtype=MUON_GRAD_DTYPE, device=p0.device),
                 # The weight all-gather lands in the gradient buffer, dead between the reduce-scatter
                 # and the next zero_grad (bf16 view of the fp32 storage): 0.9 GB less resident at 1536.
                 "gathered": grads_buf.view(COMM_DTYPE)[: world * chunk],
                 "idle_out": torch.zeros(chunk, dtype=COMM_DTYPE, device=p0.device),
                 "lr": torch.zeros(4, dtype=torch.float32, device=p0.device),
                 "lr_host": torch.zeros(4, dtype=torch.float32),
                 "neuron": p0.device.type == "neuron"}
        if own is not None:
            unit, members, pad = own
            k = chunk // (unit[0] * unit[1])
            master = live[rank * chunk:(rank + 1) * chunk].clone().view(k, *unit)
            state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
            group = members[0][0]
            state.update(own_unit=unit, own_k=k, master=master, group=group,
                         velocity=torch.zeros(2, k, *unit, dtype=p0.dtype, device=p0.device),
                         second=torch.zeros(k, *state_cols, dtype=torch.float32, device=p0.device))
        self._muon = state
        print0(f"packed muon: {len(order)} matrices in {n} chunks of {chunk} elements over {world} ranks; "
               f"units {[(c[0], len(c[1]), c[2]) for c in chunks]}")

    @torch.no_grad()
    def _setup_muon_mixed(self, chunk, slot, chunks):
        """(d22) The `_muon_plan_mixed` layout: live / grads_buf at the plan's offsets (the same state keys as the
        homogeneous plan, so zero_grad, sync_gradients, the head scratch and the table gather are unchanged) and, per
        owner, fp32 masters / rails / second moments per same-unit segment."""
        world, rank = self.world, self.rank
        n = len(chunks)
        p0 = chunks[0][0][1]
        offsets, order = {}, []        # id(param) -> [start, end) in the flat buffers
        for index, members in enumerate(chunks):
            for _, param, off, k, unit in members:
                start = index * chunk + off * slot
                end = start + k * unit[0] * unit[1]
                if id(param) in offsets:
                    if offsets[id(param)][1] != start:
                        raise ValueError("(d22) split Muon matrix not contiguous in the mixed plan")
                    offsets[id(param)][1] = end
                else:
                    offsets[id(param)] = [start, end]
                    order.append(param)
        for param in order:
            a, b = offsets[id(param)]
            if b - a != param.numel():
                raise ValueError("(d22) Muon matrix not fully placed by the mixed plan")
        live = torch.zeros(n * chunk, dtype=p0.dtype, device=p0.device)
        for param in order:
            a, b = offsets[id(param)]
            live[a:b].copy_(param.reshape(-1))
            param.data = live[a:b].view_as(param)
        grads_buf = torch.zeros(world * chunk, dtype=MUON_GRAD_DTYPE, device=p0.device)
        views = [(param, grads_buf[offsets[id(param)][0]:offsets[id(param)][1]].view_as(param)) for param in order]
        if HBM_HEAD_SCRATCH and p0.device.type == "neuron" and DIRECT_WGRAD:
            global _HBM_HEAD_BUF
            _HBM_HEAD_BUF = grads_buf.view(torch.bfloat16)
        tail_used = sum(k * unit[0] * unit[1] for _, _, _, k, unit in chunks[-1])
        state = {"chunk": chunk, "count": n, "live": live, "order": order, "mixed": True,
                 "grads_buf": grads_buf, "grad_views": views, "tail_pad": chunk - tail_used,
                 "grad": torch.zeros(chunk, dtype=MUON_GRAD_DTYPE, device=p0.device),
                 "gathered": grads_buf.view(COMM_DTYPE)[: world * chunk],
                 "idle_out": torch.zeros(chunk, dtype=COMM_DTYPE, device=p0.device),
                 "lr": torch.zeros(4, dtype=torch.float32, device=p0.device),
                 "lr_host": torch.zeros(4, dtype=torch.float32),
                 "neuron": p0.device.type == "neuron"}
        if rank < n:
            segments = []                  # [a, b, k, unit] per run of same-unit slots (elements within the chunk)
            for _, _, off, k, unit in chunks[rank]:
                a = off * slot
                if segments and segments[-1][3] == unit and segments[-1][1] == a:
                    segments[-1][1] += k * unit[0] * unit[1]
                    segments[-1][2] += k
                else:
                    segments.append([a, a + k * unit[0] * unit[1], k, unit])
            layout = tuple((a, b, k, tuple(unit)) for a, b, k, unit in segments)
            pad = chunk - layout[-1][1]
            base = rank * chunk
            masters = [live[base + a:base + b].clone().view(k, *unit) for a, b, k, unit in layout]
            velocities = [torch.zeros(2, k, *unit, dtype=p0.dtype, device=p0.device) for _, _, k, unit in layout]
            seconds = [torch.zeros(k, *((unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])), dtype=torch.float32,
                                   device=p0.device) for _, _, k, unit in layout]

            def core(g, ms, vs, ss, lr, rails, bad=None, _layout=layout, _pad=pad):
                return _anvil_mixed_core(g, ms, vs, ss, lr, rails, bad, _layout, _pad)
            name = "anvil_owner_mixed_" + "_".join(f"{k}x{u[0]}x{u[1]}" for _, _, k, u in layout) + f"_p{pad}"
            state.update(segments=layout, mixed_pad=pad, masters=masters, velocities=velocities, seconds=seconds,
                         mixed_core=_compiled(name, core) if state["neuron"] else core, group=chunks[rank][0][0])
        self._muon = state
        types: dict = {}
        for members in chunks:
            key = "|".join(f"{k}x{u[0]}x{u[1]}" for _, _, _, k, u in members)
            types[key] = types.get(key, 0) + 1
        print0(f"packed muon: {len(order)} matrices in {n} chunks of {chunk} elements over {world} ranks; "
               f"(d22) mixed units of {slot} elements, {chunk // slot} slots per chunk, {world - n} idle ranks, "
               f"tail pad {state['tail_pad']}, chunk types {types}")

    @torch.no_grad()
    def _muon_mixed_step(self, mu):
        """(d22) The owner update of a mixed chunk (GRAD_GUARD: per segment, as the homogeneous path per chunk)."""
        tensors = [t for ts in zip(mu["masters"], mu["velocities"], mu["seconds"]) for t in ts]
        snap = _snapshot(tensors, mu["neuron"]) if GRAD_GUARD else None
        out = mu["mixed_core"](mu["grad"], mu["masters"], mu["velocities"], mu["seconds"], mu["lr"][0], mu["lr"][1:],
                               _guard_counter("muon", mu["grad"].device))
        if GRAD_GUARD:
            outs = [_commit_or_restore("muon_skip", snap[3 * i:3 * i + 3], tensors[3 * i:3 * i + 3], (0, 1, 0),
                                       mu["neuron"], mu["lr"][0] * (ANVIL_MAX_STEP * 3 ** 0.5))
                    for i in range(len(mu["masters"]))]
            if mu["mixed_pad"]:
                outs.append(torch.zeros(mu["mixed_pad"], dtype=COMM_DTYPE, device=out.device))
            out = torch.cat(outs)
        return out

    # -- ZeRO-1 tables -----------------------------------------------------
    @torch.no_grad()
    def _setup_tables(self):
        world, rank = self.world, self.rank
        tables, hparams = [], []
        for group in self._adamw_groups:
            for p in group["params"]:
                if p.ndim == 2 and p.numel() >= (1 << 20) and p.shape[0] % world == 0:
                    tables.append((group, p))
        self._table_ids = {id(p) for _, p in tables}
        if not tables:
            self._tables = None
            return
        shape = tuple(tables[0][1].shape)
        if any(tuple(p.shape) != shape for _, p in tables):
            raise ValueError("ZeRO tables must share one shape")
        rows = shape[0] // world
        p0 = tables[0][1]
        masters = torch.stack([p.detach()[rank * rows:(rank + 1) * rows] for _, p in tables]).clone()
        self._tables = {
            "params": [p for _, p in tables], "groups": [g for g, _ in tables],
            "shape": shape, "rows": rows, "master": masters,
            "m": torch.zeros_like(masters), "v": torch.zeros_like(masters),
            "t": torch.zeros((), dtype=torch.float32, device=p0.device),
            "grad": torch.zeros(len(tables) * rows * shape[1], dtype=TABLE_GRAD_DTYPE, device=p0.device),
            "gathered": self._table_gather_buffer(world * len(tables) * rows * shape[1], p0),
            "lrm": torch.ones((), dtype=torch.float32, device=p0.device),
            "lrm_host": torch.ones((), dtype=torch.float32), "lrm_last": 1.0,
            "neuron": p0.device.type == "neuron",
        }
        for g, _ in tables:
            hparams.append((float(g["initial_lr"]) if "initial_lr" in g else float(g["lr"]),
                            float(g["betas"][0]), float(g["betas"][1]), float(g["eps"]),
                            float(g["weight_decay"])))
        self._tables["hparams"] = tuple(hparams)
        print0(f"zero tables: {len(tables)} x {shape} -> {rows} rows per rank")

    def _table_gather_buffer(self, numel: int, p0):
        """Table all-gather output: the spare half of the Muon gradient buffer's bf16 view when it fits
        (dead between the reduce-scatter and the next zero_grad), else a buffer of its own."""
        mu = self._muon
        if mu is not None and "grads_buf" in mu and MUON_GRAD_DTYPE == torch.float32 and COMM_DTYPE == torch.bfloat16:
            spare = mu["grads_buf"].view(COMM_DTYPE)[self.world * mu["chunk"]:]
            if spare.numel() >= numel:
                return spare[:numel]
        return torch.zeros(numel, dtype=COMM_DTYPE, device=p0.device)

    def table_master(self, param):
        """fp32 master rows owned by this rank for a ZeRO table, else None."""
        if self._tables is None:
            return None
        for i, p in enumerate(self._tables["params"]):
            if p is param:
                return self._tables["master"][i]
        return None

    # -- schedule / grads ----------------------------------------------------
    def prepare_packed_grads(self) -> None:
        return None

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None
        mu = self._muon
        if mu is not None:
            if DIRECT_WGRAD and self.direct_ids:
                # Only bytes no backward overwrites: views fed by AccumulateGrad and the last chunk's pad
                # (the buffer holds all-gather scratch after the step; unowned chunks are never read).
                _DIRECT_GRAD.clear()
                _DIRECT_WRITTEN.clear()
                _HBM_REZERO.clear()
                for param, view in mu["grad_views"]:
                    if id(param) in self.direct_ids:
                        _DIRECT_GRAD[id(param)] = view
                    else:
                        view.zero_()
                        _HBM_REZERO.append(view)
                if mu["tail_pad"]:
                    end = mu["count"] * mu["chunk"]
                    mu["grads_buf"][end - mu["tail_pad"]:end].zero_()
                    _HBM_REZERO.append(mu["grads_buf"][end - mu["tail_pad"]:end])
            else:
                global _HBM_HEAD_BUF
                _HBM_HEAD_BUF = None   # (hbm1) every byte is AccumulateGrad's: no scratch use
                mu["grads_buf"].zero_()
            for param, view in mu["grad_views"]:
                param.grad = view

    def set_schedule(self, lrm: float, momentum: float) -> None:
        for group in self.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        for group in self._anvil_groups:
            group["momentum"] = momentum
        self._lrm = lrm

    @torch.no_grad()
    def sync_gradients(self) -> None:
        """Pack and reduce-scatter Muon and table gradients; all-reduce the small ones."""
        if SPDA_RS == "nki" and self._spda_rs_on():
            self._spda_sync_gradients()   # (spdA) R119_SPDA_RS=nki
            return
        world = self.world
        avg = dist.ReduceOp.AVG
        tab = self._tables
        if tab is not None:
            # A [V, D] table gradient in its natural layout is already rank-major ([world, V/world, D]),
            # so each table reduce-scatters in place into its slot of this rank's [T, V/world, D] shard:
            # the same shard as the packed [world, T, V/world, D] input, without the T x V x D fp32
            # pack (1.41 GB at width 1536). Each gradient is freed as soon as it is reduced.
            shards = tab["grad"].view(len(tab["params"]), -1)
            for i, p in enumerate(tab["params"]):
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                dist.reduce_scatter_tensor(shards[i], g.reshape(-1).to(TABLE_GRAD_DTYPE), op=avg)
                p.grad = None
        mu = self._muon
        if mu is not None:
            for param, view in mu["grad_views"]:
                if param.grad is not view:
                    raise RuntimeError("Muon gradient left its packed view; zero_grad must run before backward")
            if DIRECT_WGRAD and self.direct_ids and _DIRECT_WRITTEN != self.direct_ids:
                raise RuntimeError(f"{len(self.direct_ids - _DIRECT_WRITTEN)} direct weight gradients were not written")
            _DIRECT_GRAD.clear()
            dist.reduce_scatter_tensor(mu["grad"], mu["grads_buf"], op=avg)
        owners = [p for _, small in self._small_groups for p in small if p.grad is not None]
        if owners:
            flat = torch.cat([p.grad.reshape(-1) for p in owners])
            dist.all_reduce(flat, op=avg)
            off = 0
            for p in owners:
                p.grad = flat[off:off + p.numel()].view_as(p)
                off += p.numel()

    # -- (spdA) in-kernel collectives -----------------------------------------
    def _spda_rs_on(self) -> bool:
        """(spdA) R119_SPDA_RS=nki applies to this plan (checked once; else the torch path runs unchanged)."""
        ok = self.__dict__.get("_spda_rs_ok")
        if ok is None:
            mu, tab, w = self._muon, self._tables, self.world
            why = []
            if not _NKI_AVAILABLE:
                why.append("nki unavailable")
            if w < 2 or w & (w - 1):
                why.append(f"world {w} is not a power of two above 1")
            if mu is None or not mu["neuron"]:
                why.append("no packed Muon buffer on a neuron device")
            elif mu["chunk"] % SPDA_PIECE or MUON_GRAD_DTYPE != torch.float32:
                why.append(f"chunk {mu['chunk']} / piece {SPDA_PIECE} / {MUON_GRAD_DTYPE}")
            if tab is not None and (len(tab["params"]) > 8 or (tab["rows"] * tab["shape"][1]) % SPDA_PIECE
                                    or TABLE_GRAD_DTYPE != torch.float32):
                why.append(f"{len(tab['params'])} tables of {tab['rows']} x {tab['shape'][1]} rows per rank")
            ok = self._spda_rs_ok = not why
            print0("(spdA) R119_SPDA_RS=nki: " + (
                f"one kernel: {mu['chunk'] // SPDA_PIECE} Muon + "
                f"{0 if tab is None else len(tab['params']) * tab['rows'] * tab['shape'][1] // SPDA_PIECE} table "
                f"reduce-scatters of {w} x {SPDA_PIECE} fp32, nbuf {SPDA_NBUF}, fence {SPDA_FENCE}" if ok
                else "torch path (" + "; ".join(why) + ")"))
        return ok

    @torch.no_grad()
    def _spda_sync_gradients(self) -> None:
        """(spdA) sync_gradients with the table / Muon reduce-scatters and the small all-reduce in spda_rs_kernel:
        the same AVG results in the same buffers (tab["grad"], mu["grad"], the small .grad views)."""
        world = self.world
        mu, tab = self._muon, self._tables
        for param, view in mu["grad_views"]:
            if param.grad is not view:
                raise RuntimeError("Muon gradient left its packed view; zero_grad must run before backward")
        if DIRECT_WGRAD and self.direct_ids and _DIRECT_WRITTEN != self.direct_ids:
            raise RuntimeError(f"{len(self.direct_ids - _DIRECT_WRITTEN)} direct weight gradients were not written")
        _DIRECT_GRAD.clear()
        tabs, tout = [None] * 8, None
        if tab is not None:
            for i, p in enumerate(tab["params"]):
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                tabs[i] = g.to(TABLE_GRAD_DTYPE).contiguous().view(world, -1)
            tout = tab["grad"].view(len(tab["params"]), -1)
        owners = [p for _, small in self._small_groups for p in small if p.grad is not None]
        flat = torch.cat([p.grad.reshape(-1) for p in owners]) if owners else None
        in_kernel = flat is not None and flat.dtype == torch.float32 and flat.numel() % 2 == 0
        with spda_cc_dispatch():
            spda_rs_kernel[2](mu["grads_buf"].view(world, -1), mu["grad"].view(1, -1), tout,
                              flat.view(1, -1) if in_kernel else None, *tabs, SPDA_PIECE, SPDA_NBUF, SPDA_FENCE,
                              SPDA_DMAS)
        if tab is not None:
            for p in tab["params"]:
                p.grad = None
        if flat is not None:
            if not in_kernel:
                dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            off = 0
            for p in owners:
                p.grad = flat[off:off + p.numel()].view_as(p)
                off += p.numel()

    def _spda_ag_on(self, out) -> bool:
        """(spdA) R119_SPDA_AG=nki applies (layout checked once; `out` checked every update)."""
        mu = self._muon
        ok = self.__dict__.get("_spda_ag_ok")
        if ok is None:
            w, live = self.world, mu["live"]
            ok = (_NKI_AVAILABLE and mu["neuron"] and w > 1 and mu["chunk"] % SPDA_PIECE == 0
                  and live.is_contiguous() and live.numel() == mu["count"] * mu["chunk"]
                  and live.dtype in (torch.float32, torch.bfloat16))
            self._spda_ag_ok = ok
            print0("(spdA) R119_SPDA_AG=nki: " + (
                f"one kernel: {mu['chunk'] // SPDA_PIECE} all-gathers of {w} x {SPDA_PIECE} {COMM_DTYPE} into "
                f"{mu['count']} live rows ({live.dtype})" if ok else "torch path (layout)"))
        return ok and out.dtype == COMM_DTYPE and out.numel() == mu["chunk"]

    # -- step ----------------------------------------------------------------
    @torch.no_grad()
    def _small_step(self, group, params, lrm):
        """Replicated AdamW for the small groups; no per-step host-to-device scalar copy."""
        key = id(group)
        st = self._small_state.get(key)
        p0 = params[0]
        if st is None:
            beta1, beta2 = group["betas"]
            st = self._small_state[key] = {
                "exp_avg": [torch.zeros_like(p) for p in params],
                "exp_avg_sq": [torch.zeros_like(p) for p in params],
                "t": torch.zeros((), dtype=torch.float32, device=p0.device),
                "hp": (float(group["initial_lr"]), float(beta1), float(beta2),
                       float(group["eps"]), float(group["weight_decay"])),
            }
        if any(p.grad is None for p in params):
            raise RuntimeError("small AdamW group expects every gradient each step")
        fn = (_compiled(f"small_adamw_{len(params)}_{key}", _small_adamw_dev)
              if p0.device.type == "neuron" else _small_adamw_dev)
        fn([p.detach() for p in params], [p.grad for p in params], st["exp_avg"], st["exp_avg_sq"],
           lrm, st["t"], *st["hp"], _guard_counter("small", p0.device))

    @torch.no_grad()
    def step(self):
        world = self.world
        pending = []
        mu = self._muon
        if mu is not None:
            step = self._step_index
            group = self._anvil_groups[0]
            fast_beta = group["momentum"] if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_BETA
            fast_weight = 1.0 if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_WEIGHT
            key = (group["lr"], group["momentum"], fast_beta, fast_weight)
            if self._sched_last != key:
                for i, value in enumerate(key):
                    mu["lr_host"][i] = value
                mu["lr"].copy_(mu["lr_host"], non_blocking=SPD2_SCHED_NB)   # (spd2) bounce snapshot when on
                self._sched_last = key
            if "segments" in mu:   # (d22) mixed-unit owner chunk
                out = self._muon_mixed_step(mu)
            elif "master" in mu:
                core = _compiled("anvil_owner", _anvil_owner_core) if mu["neuron"] else _anvil_owner_core
                snap = _snapshot((mu["master"], mu["velocity"], mu["second"]), mu["neuron"]) if GRAD_GUARD else None
                out = core(mu["grad"].view(mu["own_k"], *mu["own_unit"]), mu["master"],
                           mu["velocity"], mu["second"], mu["lr"][0], mu["lr"][1:],
                           _guard_counter("muon", mu["master"].device))
                if GRAD_GUARD:
                    out = _commit_or_restore("muon_skip", snap, (mu["master"], mu["velocity"], mu["second"]),
                                             (0, 1, 0), mu["neuron"], mu["lr"][0] * (ANVIL_MAX_STEP * 3 ** 0.5))
            else:
                out = mu["idle_out"]
            if SPDA_AG == "nki" and self._spda_ag_on(out):
                with spda_cc_dispatch():   # (spdA) R119_SPDA_AG=nki: the gathered chunks land in live directly
                    spda_ag_kernel[2](out.contiguous().view(1, -1), mu["live"].view(mu["count"], -1), world,
                                      SPDA_PIECE, SPDA_NBUF, SPDA_FENCE, SPDA_DMAS)
            else:
                pending.append(("muon", dist.all_gather_into_tensor(mu["gathered"], out, async_op=True)))
        tab = self._tables
        lrm = getattr(self, "_lrm", 1.0)
        if lrm != self._lrm_last:
            # Changes only during warmup and at cooldown grid steps.
            self._lrm_host.fill_(lrm)
            self._lrm_dev.copy_(self._lrm_host)
            self._lrm_last = lrm
        if tab is not None:
            rows, cols = tab["rows"], tab["shape"][1]
            fn = _compiled("table_adamw", _table_adamw) if tab["neuron"] else _table_adamw
            tsnap = _snapshot((tab["master"], tab["m"], tab["v"]), tab["neuron"]) if GRAD_GUARD else None
            out = fn(tab["grad"].view(len(tab["params"]), rows, cols), tab["master"], tab["m"], tab["v"],
                     self._lrm_dev, tab["t"], tab["hparams"], _guard_counter("tables", tab["master"].device))
            if GRAD_GUARD:
                out = _commit_or_restore("tables_skip", tsnap, (tab["master"], tab["m"], tab["v"]),
                                         (0, 0, 0), tab["neuron"])
            pending.append(("tables", dist.all_gather_into_tensor(tab["gathered"], out, async_op=True)))
        for group, params in self._small_groups:
            self._small_step(group, params, self._lrm_dev)
        for kind, handle in pending:
            handle.wait()
            if kind == "muon":
                mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
            else:
                rows_all, cols = tab["shape"]
                unpack = _compiled("unpack_tables", _unpack_tables) if tab["neuron"] else _unpack_tables
                new = unpack(tab["gathered"], world, len(tab["params"]), rows_all, cols)
                for p, value in zip(tab["params"], new):
                    p.data = value
        self._step_index += 1

    @torch.no_grad()
    def publish_masters(self, skip=()):
        """All-gather exact fp32 masters into live parameters (once, before checkpointing)."""
        world = self.world
        mu = self._muon
        if mu is not None and mu.get("mixed"):
            # (d22) the exact masters, gathered into the (dead) gradient buffer: no fresh world x chunk allocation
            live = mu["live"]
            if "segments" in mu:
                parts = [w.reshape(-1) for w in mu["masters"]]
                if mu["mixed_pad"]:
                    parts.append(torch.zeros(mu["mixed_pad"], dtype=live.dtype, device=live.device))
                src = torch.cat(parts).to(live.dtype)
            else:
                src = torch.zeros(mu["chunk"], dtype=live.dtype, device=live.device)
            buf = mu["grads_buf"]
            full = buf if buf.dtype == live.dtype else torch.empty(world * mu["chunk"], dtype=live.dtype,
                                                                   device=live.device)
            dist.all_gather_into_tensor(full, src)
            live.copy_(full[:mu["count"] * mu["chunk"]])
            mu = None
        if mu is not None:
            src = mu["master"].reshape(-1) if "master" in mu else torch.zeros(
                mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
            full = torch.empty(world * mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
            dist.all_gather_into_tensor(full, src)
            mu["live"].copy_(full[:mu["count"] * mu["chunk"]])
        tab = self._tables
        if tab is not None:
            for i, p in enumerate(tab["params"]):
                if any(p is q for q in skip):
                    continue
                full = torch.empty(tab["shape"], dtype=p.dtype, device=p.device)
                dist.all_gather_into_tensor(full, tab["master"][i].contiguous())
                p.data = full


_COMPILED_FNS: dict = {}


def _compiled(name, fn):
    """One lazily compiled Neuron graph per helper (Dynamo specializes per static shape)."""
    if name not in _COMPILED_FNS:
        _COMPILED_FNS[name] = torch.compile(fn, backend="neuron", dynamic=False)
    return _COMPILED_FNS[name]


def _dp_world_rank() -> tuple[int, int]:
    """Data-parallel size and this rank's index, or (1, 0) outside a process group."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()
    return 1, 0


def make_gradient_sync(model: nn.Module, optimizer=None):
    """Bind the all-reduce list once
    the collectives themselves are unchanged."""
    if not (dist.is_available() and dist.is_initialized()):
        return lambda: None
    params = list(model.parameters())
    if isinstance(optimizer, PackedAnvilAdamW):
        return optimizer.sync_gradients
    avg = dist.ReduceOp.AVG
    all_reduce = dist.all_reduce
    if GRAD_RS and optimizer is not None and dist.get_world_size() > 1:
        optimizer.prepare_packed_grads()
        anvil_ids = {id(p) for g in optimizer._anvil_groups for p in g["params"]}
        rest = [p for p in params if id(p) not in anvil_ids]
        states = [g["_state"] for g in optimizer._anvil_groups if g["params"]]

        # Tiny parameters (block scales, VE lambdas, smear gate) share ONE all-reduce:
        # four separate launches measured 0.88 ms, almost all fixed per-collective cost.
        big = [p for p in rest if p.numel() > 65536]
        small = [p for p in rest if p.numel() <= 65536]

        def sync_gradients_rs() -> None:
            for p in big:
                if p.grad is not None:
                    all_reduce(p.grad, op=avg)
            owners = [p for p in small if p.grad is not None]
            if owners:
                flat = torch.cat([p.grad.reshape(-1) for p in owners])
                all_reduce(flat, op=avg)
                off = 0
                for p in owners:                  # views of the reduced buffer: no copy-back
                    p.grad = flat[off:off + p.numel()].view_as(p)
                    off += p.numel()
            for st in states:
                gp = st["grads_packed"]
                parts = [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(split, *st["unit"])
                         for p, split in zip(st["params"], st["splits"])]
                n = sum(st["splits"])
                torch.cat(parts, out=gp[:n])      # pad rows gp[n:] stay zero from allocation
                dist.reduce_scatter_tensor(st["grads"], gp, op=avg)

        return sync_gradients_rs

    def sync_gradients() -> None:
        for p in params:
            if p.grad is not None:
                all_reduce(p.grad, op=avg)

    return sync_gradients


# -----------------------------------------------------------------------------
# Checkpoint / scoring hook

@torch.no_grad()
def restore_group_norms(parameters, shards, rank, world_size, lives=None):
    """Rescale owned blended shards using one global reduction of squared norms.

    Args:
        parameters: Named replicated matrices, evenly row-partitioned by rank.
        shards: Owned blended shards already cast to the stored parameter dtype.
        rank: Owner rank.
        world_size: Number of row partitions and distributed ranks.

    Returns:
        Rescaled contiguous owned shards, without mutating live parameters.
    """
    if world_size > 1 and (not dist.is_initialized()
                          or dist.get_world_size() != world_size
                          or dist.get_rank() != rank):
        raise RuntimeError('Norm restoration partition does not match process group')
    parameters = list(parameters)
    if not parameters:
        return {}
    sums = []
    for name, parameter in parameters:
        if parameter.ndim != 2 or parameter.shape[0] % world_size:
            raise ValueError(f'{name}: expected evenly row-partitioned matrix')
        rows = parameter.shape[0] // world_size
        live = parameter.narrow(0, rank * rows, rows)
        if lives is not None and lives.get(name) is not None:
            live = lives[name]
        blended = shards[name]
        if blended.shape != live.shape or blended.dtype != live.dtype:
            raise ValueError(f'{name}: blended shard shape/dtype does not match')
        sums.append(torch.stack([live.float().square().sum(),
                                 blended.float().square().sum()]))
    energies = torch.stack(sums)
    if world_size > 1:
        dist.all_reduce(energies, op=dist.ReduceOp.SUM)
    norms = energies.sqrt()
    # Match upstream's zero-current-norm rule: leave a zero blend unchanged.
    ratios = torch.where(norms[:, 1] > 0, norms[:, 0] / norms[:, 1],
                         torch.ones_like(norms[:, 1]))
    return {name: (shards[name].float() * ratios[index]).to(parameter.dtype).contiguous()
            for index, (name, parameter) in enumerate(parameters)}


class LateGroupEMA:
    """Average owned row shards and assemble a final blended checkpoint.

    Args:
        parameters: Named, replicated, contiguous two-dimensional parameters.
        rank: Owner rank for an equal row partition.
        world_size: Number of equal row partitions.
        start_fraction: Charged-budget fraction at which averaging starts.
        half_life_fraction: EMA half-life as a fraction of the charged budget.
        period: Optimizer updates between EMA samples.
        blend: Fraction of the EMA in the final checkpoint weights.
    """

    def __init__(self, parameters, rank, world_size, start_fraction=0.9,
                 half_life_fraction=0.05, period=10, blend=0.65, masters=None):   # 59: 46 used 0.02 (54 tied 33)
        if not (0 <= rank < world_size and 0 <= start_fraction < 1
                and half_life_fraction > 0 and period >= 1 and 0 <= blend <= 1):
            raise ValueError('Invalid EMA partition or schedule')
        self.rank, self.world_size = rank, world_size
        self.start_fraction, self.half_life_fraction = start_fraction, half_life_fraction
        self.period, self.blend = period, blend
        self.parameters = list(parameters)
        # Exact fp32 owned rows when the optimizer keeps ZeRO masters (live rows are rounded).
        self.masters = dict(masters or {})
        self.averages = {}
        for name, parameter in self.parameters:
            if parameter.ndim != 2 or parameter.shape[0] % world_size or not parameter.is_contiguous():
                raise ValueError(f'{name}: EMA requires contiguous2D and evenly divisible rows')
            if name in self.averages:
                raise ValueError(f'Duplicate EMA parameter {name}')
            self.averages[name] = torch.empty_like(self.shard(parameter), dtype=torch.float32)
        # A mutable scalar avoids compiling a distinct EMA graph per wall-time rate.
        self.rate_host = torch.zeros((), dtype=torch.float32)
        self.rate = self.rate_host.to(self.parameters[0][1].device) if self.parameters else self.rate_host
        self.last_progress = None
        self.last_step = None
        self.samples = 0

    def shard(self, parameter):
        """Return the live row shard owned by this rank."""
        rows = parameter.shape[0] // self.world_size
        return parameter.narrow(0, self.rank * rows, rows)

    def source(self, name, parameter):
        """Owned rows to average: the exact master when one exists, else the live shard."""
        master = self.masters.get(name)
        return master if master is not None else self.shard(parameter)

    @torch.no_grad()
    def prime(self):
        """Exercise averaging and gather shapes at the first real optimizer step.

        Live weights are reassembled from exact copies, preserving their values.
        The caller must synchronize before recording that optimizer boundary.
        This work belongs to the existing five-step startup allowance.
        """
        if self.samples:
            raise RuntimeError('Cannot prime after averaging starts')
        self.rate.zero_()
        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            self.averages[name].copy_(source)
            self.averages[name].lerp_(source, self.rate)
        self.samples = 1
        self.finalize()
        self.samples = 0

    @torch.no_grad()
    def update(self, step, progress, force=False):
        """Sample post-update weights at agreed charged progress.

        Forced terminal sampling includes the final optimizer iterate. No averaging
        operation writes live parameters or optimizer state before finalization.
        """
        if not math.isfinite(progress) or progress < 0:
            raise ValueError('EMA progress must be finite and nonnegative')
        if self.last_progress is not None and progress < self.last_progress:
            raise ValueError('EMA progress moved backwards')
        if progress < self.start_fraction or step == self.last_step:
            return
        if self.last_step is not None and not force and step - self.last_step < self.period:
            return
        rate = None if self.last_progress is None else -math.expm1(
            -math.log(2) * (progress - self.last_progress) / self.half_life_fraction)
        if rate is not None:
            self.rate_host.fill_(rate)
            self.rate.copy_(self.rate_host)
        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            if rate is None:
                self.averages[name].copy_(source)
            else:
                self.averages[name].lerp_(source, self.rate)
        self.last_step, self.last_progress = step, progress
        self.samples += 1

    @torch.no_grad()
    def blended_shards(self):
        """Return final blends without changing live model parameters."""
        if self.samples == 0:
            if PROBE_SAVE_NO_EMA:   # (93) short-probe checkpoints for a matched-update validation BPB
                print0("probe: no tail EMA samples; the checkpoint keeps the live weights (R97_PROBE_SAVE, probes only)")
                return {name: self.source(name, parameter).to(parameter.dtype).contiguous()
                        for name, parameter in self.parameters}
            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')
        return {name: torch.lerp(self.source(name, parameter).float(), self.averages[name], self.blend)
                .to(parameter.dtype).contiguous() for name, parameter in self.parameters}

    @torch.no_grad()
    def finalize(self):
        """Blend selected groups and replicate them once, inside the training clock."""
        if self.world_size > 1:
            if not dist.is_initialized() or dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
                raise RuntimeError('EMA distributed partition does not match the process group')
        shards = self.blended_shards()
        lives = {name: self.source(name, parameter) for name, parameter in self.parameters}
        shards = restore_group_norms(
            self.parameters, shards, self.rank, self.world_size, lives)
        for name, parameter in self.parameters:
            if self.world_size == 1:
                parameter.copy_(shards[name])
            else:
                dist.all_gather_into_tensor(parameter, shards[name])


def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if extra_state:
        # Host-memory tables (40): parameters of the scoring model that training keeps outside the GPT.
        model_state.update(extra_state)
    # torch.save closes the zip with the records written so far if it is interrupted (SIGTERM at the deadline, a full disk),
    # which leaves a final.pt that lists fewer records than its pickle needs (run 80). Write beside it and rename when done.
    partial = path.with_name(path.name + ".partial")
    try:
        torch.save({
            "model_state": model_state,
            "model_config": asdict(model.config),
            "meta": meta,
        }, partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)


def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE
    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    config = GPTConfig(**payload["model_config"])
    if not config.hostmem_heads:
        model = GPT(config)
        model.init_weights()
        model.load_state_dict(payload["model_state"], strict=True)
    else:
        # 68.7 GB of host-memory tables: build them on "meta" and adopt the memory-mapped checkpoint tensors,
        # so the scoring ranks share the file's page cache instead of each holding private copies. They stay on
        # the host (HostEmbedding ignores model.to(device)).
        _HOSTMEM_BUILD_DEVICE = "meta"
        try:
            model = GPT(config)
        finally:
            _HOSTMEM_BUILD_DEVICE = "cpu"
        model.init_weights()
        own = model.state_dict()
        state = {k: v.to(own[k].dtype) if k in own else v for k, v in payload["model_state"].items()}
        model.load_state_dict(state, strict=True, assign=True)
    model.to(device)
    model.eval()
    return model


# -----------------------------------------------------------------------------
# Schedules

def lr_multiplier(step: int, progress: float = 0.0) -> float:
    """Warmup, then constant, then a 1 - sqrt(t) cooldown over the budget's final tail.

    `progress` is charged training time as a fraction of the budget, agreed across ranks.
    """
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    if progress <= 1.0 - COOLDOWN_FRACTION:
        return 1.0
    t = min(1.0, (progress - (1.0 - COOLDOWN_FRACTION)) / COOLDOWN_FRACTION)
    # Quantize the anneal shape, not the product, so the grid still spans exactly
    # [COOLDOWN_FLOOR, 1.0] and the floor stays reachable.
    shape = round((1.0 - math.sqrt(t)) * COOLDOWN_LEVELS) / COOLDOWN_LEVELS
    return COOLDOWN_FLOOR + (1.0 - COOLDOWN_FLOOR) * shape


def anvil_momentum(step: int, progress: float = 0.0) -> float:
    """Upstream rail warmup, with its final-50-update tail adapted to a timed run."""
    fraction = min(step / ANVIL_BETA_WARMUP, 1.0)
    if step >= ANVIL_BETA_WARMUP and progress > 0.0:
        estimated_remaining = step * (1.0 - progress) / progress
        fraction = min(estimated_remaining / ANVIL_BETA_COOLDOWN, 1.0)
    return ANVIL_BETA_MIN + (ANVIL_BETA_MAX - ANVIL_BETA_MIN) * fraction


# -----------------------------------------------------------------------------
# Training

# 62 (the collaborator’s order, 2026-10-15): deterministic document selection on the text itself. A four-hour run reads
# ~19B of the ~300B training tokens, so selection drops nothing the run could otherwise reach. Rule, applied
# per rank to the fixed `prepare` document stream before tokenization (prepare.py, tokenizer, shards unchanged):
#   - documents under SELECT_MIN_WORDS whitespace words are skipped;
#   - documents under SELECT_HALF_BELOW words are kept when the first BLAKE2b byte of their UTF-8 text is < 128
#     (a fixed half, independent of order, rank and run);
#   - textbook-style documents (first line starts like a chapter/lesson/course unit/introduction) are emitted a
#     second time SELECT_EDU_DELAY tokenizer batches later.
# On 4,096 sampled documents the length rule keeps 76.5 % of documents and 94.2 % of tokens; textbook-style
# documents are 1.3 % of documents (1.8 % of tokens) before the repeat.
SELECT_MIN_WORDS = 100
SELECT_HALF_BELOW = 250
SELECT_EDU_REPEAT = True
SELECT_EDU_DELAY = 50
# 97 (R97_BRACKETS): re-laid bracket text. Every document of a loader batch (before the selection above) is scanned for
# balanced spans of ( ) [ ] { } < > (the other characters masked; a mismatched closer ends a span); spans of 6-80 brackets
# with depth >= 2 are kept. Up to BRACKET_JOIN consecutive real spans are joined (reordered pieces, still balanced) and the
# sequence is truncated at up to two points inside its final run of closers: the bracket text before the cut, then the real
# closers after it, each under a fixed label, brackets separated by spaces. BRACKET_PER_DOC such pairs separated by blank
# lines form one document (BOS first, like every document), released into the stream as soon as it is full and repeated
# BRACKET_REPEATS - 1 more times BRACKET_DELAY batches apart. Every character after the labels is text from the permitted
# shards, only masked, truncated, reordered, repeated and separated; the labels are fixed nouns of ours, not CORE wording;
# no CORE content is used. The closers are the text's own (the span is balanced, so the cut-off run closes exactly the
# brackets left open).
BRACKETS = _r97_flag("BRACKETS", True)
BRACKET_OPEN = {"(": ")", "[": "]", "{": "}", "<": ">"}
BRACKET_CLOSE = {v: k for k, v in BRACKET_OPEN.items()}
BRACKET_MIN, BRACKET_MAX, BRACKET_MIN_DEPTH = 6, 80, 2
BRACKET_JOIN = 3
BRACKET_PER_DOC = 16
BRACKET_REPEATS = 3
BRACKET_DELAY = 200
BRACKET_LABELS = ("Sequence:", "Closing:")
# (119, probes only) R119_BRACKET_LABELS="A|B" relabels the bracket layout with generic markers (AWS 2026-10-28: generic
# markers such as "Input:"/"Output:" are fine on re-laid text even where a benchmark template uses them; a task's own
# instruction sentence or full template is not). Unset: run 103's labels.
if os.environ.get("R119_BRACKET_LABELS"):
    BRACKET_LABELS = tuple(os.environ["R119_BRACKET_LABELS"].split("|", 1))
# (d22t, moved here by spd3) the matrix / scalar LR multipliers, read after the package freeze anchor so a
# frozen package reads them from its table (the same products as d22t's line ~99)
MATRIX_LR = MATRIX_LR * float(os.environ.get("R119_MATRIX_LR_MULT", "1") or 1)
SCALAR_LR = SCALAR_LR * float(os.environ.get("R119_SCALAR_LR_MULT", "1") or 1)
# (hbm1) device-HBM savings, all default off (see patch_hbm1.py): per rank at B16 x T1024 x 19 x 1536.
#   R119_HBM_ATTN_T=1         attention keeps no Q^T/K^T/V^T (2.67 GiB); the backward kernel transposes in SBUF
#   R119_HBM_CE_INPLACE=1     head CE backward writes dlogits over the logits (1 GiB)
#   R119_HBM_HEAD_SCRATCH=1   head logits stored in the dead packed Muon gradient buffer (1 GiB)
#   R119_HBM_MIX_RECOMPUTE=1  mix-norm r recomputed in the backward (0.89 GiB)
#   R119_HBM_ALLOC_CONFIG=S   TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG override (the pool reads it at the first allocation)
HBM_ATTN_T = os.environ.get("R119_HBM_ATTN_T", "0") == "1"
HBM_CE_INPLACE = os.environ.get("R119_HBM_CE_INPLACE", "0") == "1"
HBM_HEAD_SCRATCH = os.environ.get("R119_HBM_HEAD_SCRATCH", "0") == "1"
HBM_MIX_RECOMPUTE = os.environ.get("R119_HBM_MIX_RECOMPUTE", "0") == "1"
HBM_ALLOC_CONFIG = os.environ.get("R119_HBM_ALLOC_CONFIG", "")
if HBM_ALLOC_CONFIG:
    os.environ["TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG"] = HBM_ALLOC_CONFIG
#   R119_HBM_REPORT=1         every rank prints its allocator peaks/retries after the compile-only step and updates 0/1/10/100
HBM_REPORT = os.environ.get("R119_HBM_REPORT", "0") == "1"
# (d22) R119_DEPTH=<n>: backbone depth (unset: 19, hbm1 exactly). Every per-layer feature follows config.n_layer (skip
#   pairs (n-1)//2, value embeddings 0-2 and n-3..n-1, XSA last 3, memory gains / gates 3..n-1); see patch_d22.py.
#   R119_MUON_MIXED=0         above 19 blocks keep the homogeneous Muon plan (doubled chunk: grads_buf 3.38 GiB per rank)
#                             instead of the mixed-unit 4-slot plan (2.25 GiB); never consulted at 19 blocks
DEPTH = int(os.environ.get("R119_DEPTH", str(DEPTH)))
MUON_MIXED = os.environ.get("R119_MUON_MIXED", "1") == "1"
# (spd1) per-update speed switches, default off (see patch_spd1.py):
#   R119_SPD1_KEEP_R=N|all    blocks 0..N-1 keep the MLP hidden r from the forward (mlp8_fwd) instead of recomputing it
#                             with mlp8_hidden in the backward: bitwise; ~1 ms device per kept block, +144 MiB HBM each
#   R119_SPD1_WGRAD_ROWS=R    row block of the compiled MLP weight-gradient GEMMs (d22: 8192); not bitwise (bf16
#                             partials summed in fp32), for the device benchmark to choose
SPD1_KEEP_R = os.environ.get("R119_SPD1_KEEP_R", "0")
SPD1_WGRAD_ROWS = int(os.environ.get("R119_SPD1_WGRAD_ROWS", "0"))
# (spd2) per-update idle switches, default off (see patch_spd2.py); none changes a computed value:
#   R119_SPD2_SCHED_NB=1      non_blocking schedule upload in PackedAnvilAdamW.step (no queue drain at schedule changes)
#   R119_SPD2_H2D=nb|stream   non_blocking batch / host-memory copies (on a side copy stream with "stream")
#   R119_SPD2_LATE_PUSH=1     HostMemory.push(k) behind update k+1's forward, its copy on the side copy stream
#   R119_SPD2_EARLY_PREP=1    FP8 weight prep queued right after optimizer.step, before the boundary
#   R119_SPD2_RNB=negm,dotact ropenorm_bwd2_pm_spd2: -dot/D on GpSimd and/or the per-head dot on ScalarE
SPD2_SCHED_NB = os.environ.get("R119_SPD2_SCHED_NB", "0") == "1"
SPD2_H2D = os.environ.get("R119_SPD2_H2D", "0") or "0"
SPD2_LATE_PUSH = os.environ.get("R119_SPD2_LATE_PUSH", "0") == "1"
SPD2_EARLY_PREP = os.environ.get("R119_SPD2_EARLY_PREP", "0") == "1"
SPD2_RNB = tuple(x for x in os.environ.get("R119_SPD2_RNB", "").replace(" ", "").split(",") if x)
if SPD2_H2D not in ("0", "nb", "stream"):
    raise ValueError(f"(spd2) R119_SPD2_H2D={SPD2_H2D!r}: 0, nb or stream")
if set(SPD2_RNB) - {"negm", "dotact"}:
    raise ValueError(f"(spd2) R119_SPD2_RNB={SPD2_RNB}: subset of negm, dotact")
SPD2_H2D_NB = SPD2_H2D != "0"
# (spdD) head / recompute speed switches, default off (see patch_spdD.py):
#   R119_SPDD_HEAD_DX=1         CE backward fused with the head input-gradient GEMM (head_ce_bwd_dx_spdd); dz bitwise,
#                               dx within fp32 summation order of dxn (bf16 rounding flips)
#   R119_SPDD_HEAD_TILES=TB,VB  its token tiles per block and vocab rows per W block (default 8,1024)
#   R119_SPDD_MIX_KEEP=N|all    with R119_HBM_MIX_RECOMPUTE=1, blocks 0..N-1 keep the mix-norm r (bitwise; 48 MiB each)
SPDD_HEAD_DX = os.environ.get("R119_SPDD_HEAD_DX", "0") == "1"
SPDD_HEAD_TILES = os.environ.get("R119_SPDD_HEAD_TILES", "") or "8,1024"
SPDD_TB, SPDD_VB = (int(v) for v in SPDD_HEAD_TILES.split(","))
if SPDD_TB < 1 or SPDD_VB < 128 or SPDD_VB % 128:
    raise ValueError(f"(spdD) R119_SPDD_HEAD_TILES={SPDD_HEAD_TILES!r}: TB >= 1, VB a multiple of 128")
SPDD_MIX_KEEP = os.environ.get("R119_SPDD_MIX_KEEP", "0")
_SPD2_STREAM = None
# (spdA) default-off switches for the gradient communication (patch_spdA.py docstring has the measurements):
#   R119_SPDA_RS=nki     table reduce-scatters + packed Muon reduce-scatter + small all-reduce in one NKI kernel with
#                        in-kernel collectives (spda_rs_kernel): no torch-neuronx buckets / cats, one host call
#   R119_SPDA_RS=whole   torch path with NEURON_USE_SPLIT_REDUCE_SCATTER=0 (one in-NEFF Muon reduce-scatter)
#   R119_SPDA_AG=nki     Muon weight all-gather in one NKI kernel that writes the fp32 live buffer (spda_ag_kernel)
#   R119_SPDA_AG=whole   torch path with NEURON_USE_SPLIT_ALLGATHER=0
#   R119_SPDA_PIECE=N    elements per rank per in-kernel collective (262144)
#   R119_SPDA_NBUF=N     rotating CC buffer pairs (3)      R119_SPDA_FENCE=1  cross-rank fence before buffer reuse
SPDA_RS = os.environ.get("R119_SPDA_RS", "0") or "0"
SPDA_AG = os.environ.get("R119_SPDA_AG", "0") or "0"
SPDA_PIECE = int(os.environ.get("R119_SPDA_PIECE", "262144"))
SPDA_NBUF = int(os.environ.get("R119_SPDA_NBUF", "3"))
SPDA_FENCE = int(os.environ.get("R119_SPDA_FENCE", "0") == "1")
SPDA_DMAS = 4
if SPDA_RS not in ("0", "nki", "whole") or SPDA_AG not in ("0", "nki", "whole"):
    raise ValueError(f"(spdA) R119_SPDA_RS={SPDA_RS!r} / R119_SPDA_AG={SPDA_AG!r}: 0, nki or whole")
if SPDA_PIECE <= 0 or SPDA_PIECE % 256 or SPDA_NBUF < 2:
    raise ValueError(f"(spdA) R119_SPDA_PIECE={SPDA_PIECE} (multiple of 256) / R119_SPDA_NBUF={SPDA_NBUF} (>= 2)")
if SPDA_RS == "whole":   # read once by NeuronBackend.cpp at the first reduce-scatter, after this import
    os.environ.setdefault("NEURON_USE_SPLIT_REDUCE_SCATTER", "0")
if SPDA_AG == "whole":
    os.environ.setdefault("NEURON_USE_SPLIT_ALLGATHER", "0")


def spd2_side_stream():
    """(spd2) The side copy stream (one per process, created on first use on the neuron device)."""
    global _SPD2_STREAM
    if _SPD2_STREAM is None:
        _SPD2_STREAM = torch.neuron.Stream()
    return _SPD2_STREAM


class _Spd2Null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def spd2_side_ctx(device, on: bool):
    """(spd2) torch.neuron.stream(side copy stream) when `on` and the device is a neuron device, else a null context."""
    if on and torch.device(device).type == "neuron":
        return torch.neuron.stream(spd2_side_stream())
    return _Spd2Null()


def spd2_can_hold(hostmem, step: int) -> bool:
    """(spd2) R119_SPD2_LATE_PUSH may defer push(step): its leaf gradient is absent or contiguous (the side-stream copy
    then launches no device op)."""
    grad = hostmem._mems[step % 2].grad
    return grad is None or grad.is_contiguous()


def spd2_rnb_engines(names) -> dict:
    """(spd2) module globals of ropenorm_bwd2_pm_spd2 for R119_SPD2_RNB `names`."""
    return {"_SPD2_RNB_NEGM_ENGINE": nisa.gpsimd_engine if "negm" in names else nisa.unknown_engine,
            "_SPD2_RNB_DOTACT": "dotact" in names}


if _NKI_AVAILABLE:
    globals().update(spd2_rnb_engines(SPD2_RNB))
    ropenorm_bwd2_pm_d22t = ropenorm_bwd2_pm
    if SPD2_RNB:
        ropenorm_bwd2_pm = ropenorm_bwd2_pm_spd2   # read by the three backward call sites at call time
if _NKI_AVAILABLE:
    # ---- (spdA) kernels begin (test_spda.py reads this block from the file text; never edit it by hand)
    # ---- (spdA) in-kernel gradient reduce-scatter / weight all-gather (nki.collectives) ------------------------------
    # One NKI launch (kernel[2] under LNC2, inside spda_cc_dispatch()) replaces the 7 table reduce-scatters, the Muon
    # reduce-scatter (torch-neuronx splits it into five 512 MiB buckets, each packed by a torch::cat first:
    # NeuronBackend.cpp ReduceScatterSubmit) and the small-parameter all-reduce; a second one replaces the Muon weight
    # all-gather (three split calls) and the gathered -> live copy. Collectives cannot read or write kernel IO tensors
    # (nkilib collectives.py), so every piece is DMA-copied into a rotating internal CC buffer (nbuf deep, so the
    # copy of piece v+1 can run while the collective of piece v is in flight) and the result copied out.
    #   RS: piece v = columns [c0, c0 + piece) of every rank's block of one [W, n] source (the packed Muon buffer
    #       [W, chunk] or a ZeRO table gradient [V, D] viewed as [W, V/W*D]); reduce_scatter(add) -> this rank's
    #       [1, piece]; copy-out multiplies by 1/W (W a power of two: exact, so the result is the AVG of the sum).
    #   AG: piece v = columns [c0, c0 + piece) of this rank's [1, chunk] COMM_DTYPE chunk; all_gather -> [W, piece];
    #       rows 0..count-1 are DMA-copied (with the bf16 -> fp32 widening, exact) into the live buffer [count, chunk].
    # Each LNC2 program copies half of every piece (rows for the RS copy-in, columns otherwise); both issue each
    # collective after a core barrier on its buffers (the pattern of the OLT fused kernels, olt_fused_kernels_v4.py).
    import contextlib as _spda_contextlib

    import nki.collectives as ncc
    from nki.collectives import ReplicaGroup as _SpdaReplicaGroup

    _SPDA_P = 128
    _SPDA_ENG = (nisa.engine.sync, nisa.engine.scalar)


    @_spda_contextlib.contextmanager
    def spda_cc_dispatch():
        """(spdA) Load the kernel's NEFF with nrt_load_collectives: torch-neuronx's eager NKI dispatch hard-codes
        has_collectives=False (the OLT collectives_dispatch(), torch_neuronx/nki_hop.py, nki_op_impl.py)."""
        from torch_neuronx.python_ops.torch_mlir.nki_op_impl import _global_nki_op

        k = _global_nki_op.kernel
        old = k.has_collectives
        k.has_collectives = True
        try:
            yield
        finally:
            k.has_collectives = old


    def _spda_lnc():
        L = nl.num_programs(axes=0)
        lid = 0
        if L > 1:
            lid = nl.program_id(0)
        return L, lid


    def _spda_group(W):
        ranks = []
        for r in range(W):
            ranks.append(r)
        return _SpdaReplicaGroup([ranks])


    def _spda_bar(t, L):
        if L > 1:
            nisa.core_barrier(t, (0, 1), engine=nisa.engine.sync)


    def _spda_done():
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done


    def _spda_tokens(nbuf, W, tag):
        srcs, dsts = [], []
        for b in range(nbuf):
            srcs.append(nl.ndarray((1, 16), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{tag}_toks{b}"))
            dsts.append(nl.ndarray((W, 16), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{tag}_tokd{b}"))
        return srcs, dsts


    def _spda_fence(recv, tok_s, tok_d, rg, L):
        """Cross-rank fence before buffer pair b is reused (OLT _fence): every rank has finished the collective that
        last used it once this tiny all_gather returns."""
        _spda_bar(recv, L)
        nisa.dma_copy(dst=tok_s, src=recv[0:1, 0:16])
        _spda_bar(tok_s, L)
        ncc.all_gather(srcs=[tok_s], dsts=[tok_d], replica_group=rg, collective_dim=0)
        _spda_bar(tok_d, L)


    def _spda_rows_copy(dst, src, r0, rows, c0, n, dmas):
        """dst[r0 + i, 0:n] = src[r0 + i, c0:c0 + n] for i < rows, as `dmas` HWDGE DMAs on alternating queues."""
        step = rows // dmas
        for d in range(dmas):
            a = r0 + d * step
            e = a + step
            if d == dmas - 1:
                e = r0 + rows
            nisa.dma_copy(dst=dst[a:e, 0:n], src=src[a:e, c0:c0 + n], dge_mode=nisa.dge_mode.hwdge,
                          engine=_SPDA_ENG[d % 2])


    @nki.jit
    def spda_rs_kernel(gbuf, gout, tout, small, t0, t1, t2, t3, t4, t5, t6, t7, piece=262144, nbuf=3, fence=0,
                       dmas=4):
        """(spdA) AVG reduce-scatter of the packed Muon gradients and up to 8 ZeRO table gradients, plus the AVG
        all-reduce of the small-parameter gradients, in one launch. Written in place: gout fp32 [1, chunk] (this rank's
        chunk of gbuf fp32 [W, chunk]), tout fp32 [T, n] (row i: this rank's rows of table t_i, fp32 [W, n]), small
        fp32 [1, S] (S even; None: no all-reduce). Unused table slots are None; tout is None without tables."""
        W, C = gbuf.shape
        L, lid = _spda_lnc()
        rg = _spda_group(W)
        P = _SPDA_P
        scale = 1.0 / W
        jobs = []                               # (source [W, n], column offset, destination [R, m], row, column)
        for q in range(C // piece):
            jobs.append((gbuf, q * piece, gout, 0, q * piece))
        ti = 0
        for t in (t0, t1, t2, t3, t4, t5, t6, t7):
            if t is not None:
                for q in range(t.shape[1] // piece):
                    jobs.append((t, q * piece, tout, ti, q * piece))
                ti += 1
        sends, recvs = [], []
        for b in range(nbuf):
            sends.append(nl.ndarray((W, piece), dtype=nl.float32, buffer=nl.shared_hbm, name=f"spdaRS_send{b}"))
            recvs.append(nl.ndarray((1, piece), dtype=nl.float32, buffer=nl.shared_hbm, name=f"spdaRS_recv{b}"))
        toks, tokd = _spda_tokens(nbuf, W, "spdaRS")
        rows = W // L
        r0 = lid * rows
        half = piece // L
        F = half // P
        NJ = len(jobs)
        xs, ys = [], []
        for q in range(2):                      # rotating SBUF tiles for the scaled copy-out (4 KB per partition each)
            xs.append(nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf))
            ys.append(nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf))
        for v in range(NJ + 1):
            if v < NJ:
                b = v % nbuf
                if fence and v >= nbuf:
                    _spda_fence(recvs[b], toks[b], tokd[b], rg, L)
                src, c0 = jobs[v][0], jobs[v][1]
                _spda_rows_copy(sends[b], src, r0, rows, c0, piece, dmas)
                _spda_bar(sends[b], L)
                _spda_bar(recvs[b], L)
                ncc.reduce_scatter(srcs=[sends[b]], dsts=[recvs[b]], replica_group=rg, collective_dim=0, op=nl.add)
            if v >= 1:
                u = v - 1
                bu = u % nbuf
                _spda_bar(recvs[bu], L)
                dst, dr, dc = jobs[u][2], jobs[u][3], jobs[u][4]
                x = xs[u % 2]
                y = ys[u % 2]
                nisa.dma_copy(dst=x, src=recvs[bu].ap(pattern=[[F, P], [1, F]], offset=lid * half),
                              dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[u % 2])
                nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=scale, engine=nisa.engine.vector)
                nisa.dma_copy(dst=dst.ap(pattern=[[F, P], [1, F]], offset=dr * dst.shape[1] + dc + lid * half), src=y,
                              dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[(u + 1) % 2])
        if small is not None:
            S = small.shape[1]
            Sh = S // L
            ss = nl.ndarray((1, S), dtype=nl.float32, buffer=nl.shared_hbm, name="spdaAR_send")
            sr = nl.ndarray((1, S), dtype=nl.float32, buffer=nl.shared_hbm, name="spdaAR_recv")
            nisa.dma_copy(dst=ss[0:1, lid * Sh:lid * Sh + Sh], src=small[0:1, lid * Sh:lid * Sh + Sh])
            _spda_bar(ss, L)
            _spda_bar(sr, L)
            ncc.all_reduce(srcs=[ss], dsts=[sr], replica_group=rg, op=nl.add)
            _spda_bar(sr, L)
            x = nl.ndarray((1, Sh), dtype=nl.float32, buffer=nl.sbuf)
            y = nl.ndarray((1, Sh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=sr[0:1, lid * Sh:lid * Sh + Sh])
            nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=scale, engine=nisa.engine.vector)
            nisa.dma_copy(dst=small[0:1, lid * Sh:lid * Sh + Sh], src=y)
        return _spda_done()


    @nki.jit
    def spda_ag_kernel(src, live, world=64, piece=262144, nbuf=3, fence=0, dmas=4):
        """(spdA) All-gather of every rank's COMM_DTYPE chunk src [1, chunk] straight into the live weight buffer
        live [count, chunk] (count <= world owner ranks; rows of idle ranks are dropped), with the dtype widening done
        by the copy-out DMA (bf16 -> fp32 is exact). Written in place: live."""
        _, C = src.shape
        count = live.shape[0]
        W = world
        L, lid = _spda_lnc()
        rg = _spda_group(W)
        sends, recvs = [], []
        for b in range(nbuf):
            sends.append(nl.ndarray((1, piece), dtype=src.dtype, buffer=nl.shared_hbm, name=f"spdaAG_send{b}"))
            recvs.append(nl.ndarray((W, piece), dtype=src.dtype, buffer=nl.shared_hbm, name=f"spdaAG_recv{b}"))
        toks, tokd = _spda_tokens(nbuf, W, "spdaAG")
        half = piece // L
        h0 = lid * half
        NP = C // piece
        rstep = count // dmas
        cast = live.dtype != src.dtype      # a converting DMA takes no HWDGE (NCC_IBIR098): runtime-built descriptors
        for v in range(NP + 1):
            if v < NP:
                b = v % nbuf
                if fence and v >= nbuf:
                    _spda_fence(recvs[b], toks[b], tokd[b], rg, L)
                nisa.dma_copy(dst=sends[b][0:1, h0:h0 + half], src=src[0:1, v * piece + h0:v * piece + h0 + half],
                              dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[v % 2])
                _spda_bar(sends[b], L)
                _spda_bar(recvs[b], L)
                ncc.all_gather(srcs=[sends[b]], dsts=[recvs[b]], replica_group=rg, collective_dim=0)
            if v >= 1:
                u = v - 1
                bu = u % nbuf
                _spda_bar(recvs[bu], L)
                for d in range(dmas):
                    a = d * rstep
                    e = a + rstep
                    if d == dmas - 1:
                        e = count
                    if cast:
                        nisa.dma_copy(dst=live[a:e, u * piece + h0:u * piece + h0 + half],
                                      src=recvs[bu][a:e, h0:h0 + half], dge_mode=nisa.dge_mode.none)
                    else:
                        nisa.dma_copy(dst=live[a:e, u * piece + h0:u * piece + h0 + half],
                                      src=recvs[bu][a:e, h0:h0 + half], dge_mode=nisa.dge_mode.hwdge,
                                      engine=_SPDA_ENG[d % 2])
        return _spda_done()
    # ---- (spdA) kernels end
if SPD1_WGRAD_ROWS:
    WGRAD_ROW_BLOCK = SPD1_WGRAD_ROWS
# (spdC) attention / glue / launch-count switches, default off (see patch_spdC.py):
#   R119_SPDC_ATTN_CAUSAL=1   fa_attn_bwd_pm2(_t) -> fa_attn_bwd_pm2c(_t): diagonal key blocks cut at the causal edge
#   R119_SPDC_WGRAD_INTO=1    compiled weight-gradient islands write into the packed Muon views (no aten::copy_ after)
#   R119_SPDC_PROJ_INTO=1     proj_pm_bwd_into: the out-projection dW DMA'd into its packed view by the kernel
SPDC_ATTN_CAUSAL = os.environ.get("R119_SPDC_ATTN_CAUSAL", "0") == "1"
SPDC_WGRAD_INTO = os.environ.get("R119_SPDC_WGRAD_INTO", "0") == "1"
SPDC_PROJ_INTO = os.environ.get("R119_SPDC_PROJ_INTO", "0") == "1"
for _k, _v in (("ATTN_CAUSAL", os.environ.get("R119_SPDC_ATTN_CAUSAL", "0")),   # (spd3) freezable reads
               ("WGRAD_INTO", os.environ.get("R119_SPDC_WGRAD_INTO", "0")),
               ("PROJ_INTO", os.environ.get("R119_SPDC_PROJ_INTO", "0"))):
    if _v not in ("0", "1"):
        raise ValueError(f"(spdC) R119_SPDC_{_k}={_v!r}: 0 or 1")
if _NKI_AVAILABLE:
    fa_attn_bwd_pm2_spd2, fa_attn_bwd_pm2_t_spd2 = fa_attn_bwd_pm2, fa_attn_bwd_pm2_t
    if SPDC_ATTN_CAUSAL:
        # read by _FastAttentionPM.backward at call time
        fa_attn_bwd_pm2, fa_attn_bwd_pm2_t = fa_attn_bwd_pm2c, fa_attn_bwd_pm2c_t


def _fp8_mlp_bwd_into(dy, x, r, dh, out1, out2):
    """(spdC) _fp8_mlp_bwd with dW1 / dW2 copied into out1 / out2 (the packed views) inside the compiled graph."""
    dw1, dw2 = _fp8_mlp_bwd(dy, x, r, dh)
    out1.copy_(dw1)
    out2.copy_(dw2)


def _fp8_lin_bwd_into(dy, x, out):
    """(spdC) _fp8_lin_bwd copied into out (the packed view) inside the compiled graph."""
    out.copy_(_fp8_lin_bwd(dy, x))


def _ve_qkv_wgrad_into(dy, x, ve, lam, wb, out):
    """(spdC) _ve_qkv_wgrad with dW copied into out (the packed view) inside the compiled graph; returns dve, dlam."""
    dw, dve, dlam = _ve_qkv_wgrad(dy, x, ve, lam, wb)
    out.copy_(dw)
    return dve, dlam


def spdc_view(param, on: bool):
    """(spdC) the packed gradient view that DIRECT_WGRAD owns for `param` when `on`, else None."""
    if not on:
        return None
    view = _DIRECT_GRAD.get(id(param))
    if view is not None and (view.dtype != torch.float32 or not view.is_contiguous()):
        raise RuntimeError("(spdC) packed gradient views must be contiguous fp32")
    return view


def spdc_mlp_wgrad(w1, w2, g, x, r, dh):
    """(spdC) the MLP weight gradients for autograd: _wgrad_out of the compiled island's (dW1, dW2), or, under
    R119_SPDC_WGRAD_INTO, the island writing both packed views itself (returns None, None)."""
    v1, v2 = spdc_view(w1, SPDC_WGRAD_INTO), spdc_view(w2, SPDC_WGRAD_INTO)
    if v1 is None or v2 is None:
        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
        return _wgrad_out(w1, dw1), _wgrad_out(w2, dw2)
    _compiled("spdc_fp8_mlp_bwd_into", _fp8_mlp_bwd_into)(g, x, r, dh, v1, v2)
    _DIRECT_WRITTEN.update((id(w1), id(w2)))
    return None, None


def spdc_lin8_wgrad(w, g, x):
    """(spdC) _wgrad_out(w, _COMPILED_LIN8_BWD(g, x)), or the island writing the packed view (R119_SPDC_WGRAD_INTO)."""
    view = spdc_view(w, SPDC_WGRAD_INTO)
    if view is None:
        return _wgrad_out(w, _COMPILED_LIN8_BWD(g, x))
    _compiled("spdc_fp8_lin_bwd_into", _fp8_lin_bwd_into)(g, x, view)
    _DIRECT_WRITTEN.add(id(w))
    return None


def spdc_veqkv_wgrad(w, g, x, ve, lam32, wb):
    """(spdC) (dW for autograd, dve, dlam) of _COMPILED_VEQKV_WGRAD, dW into the packed view under R119_SPDC_WGRAD_INTO."""
    view = spdc_view(w, SPDC_WGRAD_INTO)
    if view is None:
        dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
        return _wgrad_out(w, dw), dve, dlam
    dve, dlam = _compiled("spdc_ve_qkv_wgrad_into", _ve_qkv_wgrad_into)(g, x, ve, lam32, wb, view)
    _DIRECT_WRITTEN.add(id(w))
    return None, dve, dlam


def spdc_proj_bwd(wp, ga, y, wpb):
    """(spdC) (dy_pm, dW for autograd) of proj_pm_bwd; under R119_SPDC_PROJ_INTO proj_pm_bwd_into writes dW into the
    packed view (dW for autograd None)."""
    view = spdc_view(wp, SPDC_PROJ_INTO)
    if view is None:
        dy_pm, dwp = proj_pm_bwd[2](ga, y, wpb)
        return dy_pm, _wgrad_out(wp, dwp)
    dy_pm = proj_pm_bwd_into[2](ga, y, wpb, view)
    _DIRECT_WRITTEN.add(id(wp))
    return dy_pm, None
# (spdB) MLP kernel switches, default off (see patch_spdB.py):
#   R119_SPDB_SREUSE=G    the FP8 MLP kernels (mlp8_fwd, mlp8_fwd_y, mlp8_hidden, mlp8_bwd_lean) with the contraction loop
#                         outside G PSUM banks (one stationary load per G matmuls); bitwise; G in 2, 3
#   R119_SPDB_WSUM=1      the MLP weight-gradient partials summed in fp32 by an NKI kernel straight into the packed Muon
#                         gradient views (no fp32 sum in the island, no view copy); bitwise summation
SPDB_SREUSE = int(os.environ.get("R119_SPDB_SREUSE", "0") or "0")
SPDB_WSUM = os.environ.get("R119_SPDB_WSUM", "0") == "1"
if SPDB_SREUSE not in (0, 2, 3):
    raise ValueError(f"(spdB) R119_SPDB_SREUSE={SPDB_SREUSE}: 0, 2 or 3")
# (spd3) both switches route the MLP weight gradients into the packed Muon views: one at a time
if SPDB_WSUM and SPDC_WGRAD_INTO:
    raise ValueError("(spd3) R119_SPDB_WSUM=1 and R119_SPDC_WGRAD_INTO=1 are mutually exclusive")
if _NKI_AVAILABLE:
    mlp8_fwd_spd2, mlp8_fwd_y_spd2, mlp8_hidden_spd2, mlp8_bwd_lean_spd2 = mlp8_fwd, mlp8_fwd_y, mlp8_hidden, mlp8_bwd_lean
    if SPDB_SREUSE:
        _SPDB_SR_G = SPDB_SREUSE   # read by the *_sr kernels at trace time
        # read by the _Fp8Mlp / _ProjAddNormMlp call sites at call time
        mlp8_fwd, mlp8_fwd_y, mlp8_hidden, mlp8_bwd_lean = mlp8_fwd_sr, mlp8_fwd_y_sr, mlp8_hidden_sr, mlp8_bwd_lean_sr
if DEPTH < 2 * VALUE_EMBEDS or DEPTH < XSA_LAST_N:
    raise ValueError(f"(d22) depth {DEPTH} is below the value-embedding / XSA layout")
# (e4, moved by d22e4 after the package freeze anchor) hashed-memory addressing switches; see the block after
# `CANON = _r97_flag(...)` above
E4_SPAN = _e4_heads(os.environ.get("R119_MEM_SPAN", ""))
E4_SPAN_PREV = _e4_heads(os.environ.get("R119_MEM_SPAN_PREV", ""))
E4_HASH = os.environ.get("R119_MEM_HASH", "").strip().lower()
E4_CANON_FULL = os.environ.get("R119_CANON_FULL", "0") not in ("0", "false", "False", "")
if E4_HASH in ("lin", "linear"):
    E4_HASH = ""
if E4_HASH not in ("", "xor"):
    raise ValueError(f"(e4) unknown R119_MEM_HASH {E4_HASH!r}")
if not set(E4_SPAN_PREV) <= set(E4_SPAN):
    raise ValueError("(e4) R119_MEM_SPAN_PREV heads must be span heads (R119_MEM_SPAN)")


def _hbm_report(tag: str, rank: int) -> None:
    """(hbm1) one greppable line of this rank's caching-allocator statistics ("hbm1 mem"); the allocator's view only
    (tensors), not NRT's NEFF code / scratchpad, which neuron-monitor's memory_used shows."""
    try:
        st = torch.neuron.memory_stats()
        gib = lambda k: st.get(k, 0) / 2 ** 30
        print(f"hbm1 mem {tag} rank {rank}: allocated peak {gib('allocated_bytes.all.peak'):.3f} GiB "
              f"current {gib('allocated_bytes.all.current'):.3f} | reserved peak {gib('reserved_bytes.all.peak'):.3f} "
              f"current {gib('reserved_bytes.all.current'):.3f} | alloc retries {st.get('num_alloc_retries', 0)} "
              f"ooms {st.get('num_ooms', 0)} deferred {st.get('num_alloc_deferred', 0)}", flush=True)
    except Exception as e:   # reporting must never stop training
        print(f"hbm1 mem {tag} rank {rank}: unavailable ({e!r})", flush=True)
# 97 (R97_RELAY): two more re-laid layouts of kept documents, same rules (permitted text only: masked, truncated, repeated,
# whitespace-separated, under fixed labels of ours; no CORE content or CORE label words).
# Recall: one kept document in RECALL_EVERY (hash-selected) is repeated as a passage (its first RECALL_MAX_CHARS characters,
# cut at a word boundary, words joined by single spaces) followed by RECALL_PAIRS lines "Cue: <a run of 6-12 of its words>"
# / "Rest: <the 1-4 words that follow it in the passage>": finding a span of the context from a cue.
# Repetition: from one kept document in REPEAT_EVERY (hash-selected), a run of 1-4 of its words under "Phrase:", then the same
# words repeated k = 2, 3 or 4 times under the fixed label of k; REPEAT_PER_DOC such items form one document.
RELAY = _r97_flag("RELAY", True)
# 97 (R97_QA): kept documents laid out as questions and answers (a line starting "Q"/"Question" and a line starting
# "A"/"Answer", followed by ":" or ".") are repeated once more QA_DELAY batches later, like the textbook repeat: filtering and
# repetition of permitted text only (~1.7% of documents). Few-shot CORE tasks are scored as question -> answer continuations.
QA_REPEAT = _r97_flag("QA", True)
QA_DELAY = 100
_QA_Q = re.compile(r"(?m)^(Q|Question)\s*[:.]")
_QA_A = re.compile(r"(?m)^(A|Answer)\s*[:.]")
RECALL_EVERY, RECALL_PAIRS, RECALL_MAX_CHARS = 40, 3, 2400
# (119, probes only) Re-laid share and spans per document (AWS 2026-10-28: several non-overlapping spans of one document
# may each be an example; no limit on the re-laid share). RECALL_PAIRS is at most 5 (the 16-byte digest supplies the
# positions). Unset: run 103's values.
RECALL_EVERY = int(os.environ.get("R119_RECALL_EVERY", RECALL_EVERY))
RECALL_PAIRS = min(5, int(os.environ.get("R119_RECALL_PAIRS", RECALL_PAIRS)))
RECALL_LABELS = ("Cue:", "Rest:")
REPEAT_EVERY, REPEAT_PER_DOC = 25, 16
REPEAT_EVERY = int(os.environ.get("R119_REPEAT_EVERY", REPEAT_EVERY))
REPEAT_LABELS = ("Phrase:", {2: "Twice:", 3: "Three times:", 4: "Four times:"})
# (119, the collaborator’s order 2026-10-28; probes only) R119_IO_LABELS=1 lays the repetition items (and the copy kind of
# R119_TASKMIX_KINDS) out under Input:/Output:, the generic markers whose bracket items lifted dyck and whose arithmetic
# items lifted it further: "Input: <rule label> <the document's phrase>" then "Output: <the rule applied>". The rule labels
# are the existing fixed nouns of ours. Unset: run 97's and the copy kind's own labels.
IO_LABELS = os.environ.get("R119_IO_LABELS", "0") == "1"
# 96: best-fit packing (Ding et al. 2024, "Fewer Truncations Improve Language Modeling", arXiv:2404.10830) instead of the
# contiguous stream, which cuts most short documents across a row boundary. Documents (same selection, order source and
# BOS) are split into pieces of at most seq_len + 1 tokens; each row of seq_len + 1 tokens takes the longest buffered piece
# that still fits (best fit over a buffer of at least BESTFIT_BUFFER pieces), so a document shorter than a row is trained
# whole and starts where its own context starts, as every CORE prompt does (BOS first). When no piece fits the rest of a row,
# the longest piece is split there and its tail goes back to the buffer: no token is dropped and no row is padded.
# Rows do not overlap (the stream shared one token between consecutive rows). R97_BESTFIT=1 selects it.
# OFF: probe bpb96-01 (output memory + best-fit, 800 updates) scored public BPB 0.912640 against run 93's 0.896176 (+0.0165);
# the same checkpoint without the output-memory term scored 0.912869, so the regression is the packing (the public BPB
# windows are contiguous-stream rows, as the stream packer trains).
BESTFIT = _r97_flag("BESTFIT", False)
BESTFIT_BUFFER = 2048
_EDU_START = re.compile(r"^(chapter\s+\d|lesson\s+\d|unit\s+\d|course unit|module\s+\d|introduction\s*:)", re.I)


# (119, the collaborator’s order 2026-10-28: stack the layouts on run 126's selection) Run 126's in-run lexical selection, ported
# verbatim (126-lexsel-103/train.py; only the switch is renamed): R119_LEXSEL=1 keeps, after the length rule, a fixed
# hash backbone of LEXSEL_BACKBONE plus the documents whose n-gram distinctness lies in the LEXSEL_BAND quantiles of their
# word-count bin, estimated inside the run from a per-rank reservoir of the documents read. Default off.
LEXSEL = os.environ.get("R119_LEXSEL", "0") == "1"
LEXSEL_BACKBONE = 2 / 7
LEXSEL_BAND = (0.75, 0.95)
LEXSEL_BINS = (150, 250, 400, 700, 1200, 2500)   # word-count edges: 7 bins
LEXSEL_RESERVOIR = 4096
LEXSEL_MIN = 256
_LEXSEL_STATE: dict = {}


def distinctness(words: list) -> float:
    """(126) Mean over n = 1..5 of distinct n-grams / n-grams of the lower-cased words."""
    low = [w.lower() for w in words]
    ratios = []
    for n in range(1, 6):
        total = len(low) - n + 1
        if total > 0:
            ratios.append(len(set(zip(*(low[i:] for i in range(n))))) / total)
    return sum(ratios) / len(ratios) if ratios else 0.0


def lexsel_keep(doc: str, words: list) -> bool:
    """(126) The backbone hash, or the distinctness band of the document's word-count bin (per-rank reservoir)."""
    u = int.from_bytes(hashlib.blake2b(doc.encode("utf-8"), digest_size=4, person=b"lexsel126").digest(), "little")
    backbone = u < LEXSEL_BACKBONE * 2**32
    b = sum(len(words) >= e for e in LEXSEL_BINS)
    st = _LEXSEL_STATE.setdefault(b, {"scores": deque(maxlen=LEXSEL_RESERVOIR), "added": 0, "band": None})
    d = distinctness(words)
    st["scores"].append(d)
    st["added"] += 1
    if st["added"] % 256 == 0 and len(st["scores"]) >= LEXSEL_MIN:
        ranked = sorted(st["scores"])
        st["band"] = (ranked[int(LEXSEL_BAND[0] * (len(ranked) - 1))], ranked[int(LEXSEL_BAND[1] * (len(ranked) - 1))])
    if backbone:
        return True
    return st["band"] is not None and st["band"][0] <= d <= st["band"][1]


def _select_documents(docs):
    """(kept documents, textbook-style documents among them) under the fixed text rule above."""
    kept, edu = [], []
    for doc in docs:
        words = len(doc.split())
        if words < SELECT_MIN_WORDS:
            continue
        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        if LEXSEL and not lexsel_keep(doc, doc.split()):   # (119: run 126) in-run lexical selection
            continue
        kept.append(doc)
        if SELECT_EDU_REPEAT and _EDU_START.match(doc.lstrip()):
            edu.append(doc)
    return kept, edu


def bracket_spans(text: str) -> list:
    """(97) Balanced bracket spans of a document: its bracket characters only, every other character masked."""
    out, stack, cur, depth = [], [], [], 0
    for ch in text:
        if ch in BRACKET_OPEN:
            stack.append(ch)
            cur.append(ch)
            depth = max(depth, len(stack))
        elif ch in BRACKET_CLOSE:
            if stack and stack[-1] == BRACKET_CLOSE[ch]:
                stack.pop()
                cur.append(ch)
                if not stack:
                    if BRACKET_MIN <= len(cur) <= BRACKET_MAX and depth >= BRACKET_MIN_DEPTH:
                        out.append("".join(cur))
                    cur, depth = [], 0
            else:   # a closer that does not match: the span is not balanced text
                stack, cur, depth = [], [], 0
    return out


def bracket_pairs(spans: list) -> list:
    """(97) Labelled (prefix, closers) texts from consecutive spans, joined BRACKET_JOIN at a time, each cut at up to two
    points inside its final run of closers (the cut positions from a hash of the sequence: deterministic).
    (119 v13) R119_BRACKET_FULL adds the full final run as a cut, and one more cut for sequences with 3+ bracket types;
    R119_BVALID also pools Valid/Invalid items of each sequence."""
    out = []
    for seq in _bracket_sequences(spans):   # (lanes1) BRACKET_JOIN spans joined; with R119_BRACKET_NEST some nested
        mark = len(_BVALID_POOL)   # (lanes4) this sequence's validity items start here
        run = len(seq) - len(seq.rstrip("".join(BRACKET_CLOSE)))
        h = hashlib.blake2b(seq.encode(), digest_size=2).digest()
        cuts = {1 + h[0] % run, 1 + h[1] % run} if not BRACKET_FULL else {1 + h[0] % run, run}
        if BRACKET_FULL or BVALID:   # (119 v13) the new choices use their own hash, so the original cuts are unchanged
            h = h + hashlib.blake2b(seq.encode(), digest_size=2, person=b"119bracket13").digest()
        if BRACKET_FULL and len(set(seq) & set(BRACKET_OPEN)) >= 3:
            cuts.add(1 + h[2] % run)
        for j in sorted(cuts):
            if j < len(seq):
                out.append(f"{BRACKET_LABELS[0]} {' '.join(seq[:-j])}\n{BRACKET_LABELS[1]} {' '.join(seq[-j:])}"
                           + (" " if BRACKET_TRAIL else ""))
        for variant in range(BVALID_MULTI if BVALID else 0):
            if variant:   # (v17) further variants: their own hash of the sequence
                h = h[:2] + hashlib.blake2b(seq.encode() + bytes([variant]), digest_size=2, person=b"119bracket13").digest()
            if BVALID_MIX:   # (lanes1) a short sub-sequence, one Valid and one Invalid item of it
                _BVALID_POOL.extend(_bvalid_mix_items(seq, variant))
                continue
            _BVALID_POOL.append(_bv_item(seq, "Valid"))
            bad = None
            if BVALID_MID:   # (119 v15) one in three: swap two brackets of different types anywhere in the sequence
                m = hashlib.blake2b(seq.encode() + (bytes([variant]) if variant else b""), digest_size=4,
                                    person=b"119bvmid").digest()
                if m[0] % 3 == 0:
                    side = BRACKET_CLOSE if m[1] % 2 else BRACKET_OPEN
                    idx = [i for i, c in enumerate(seq) if c in side]
                    a = idx[m[2] % len(idx)] if idx else None
                    others = [i for i in idx if seq[i] != seq[a]] if a is not None else []
                    if others:
                        b = others[m[3] % len(others)]
                        lo, hi = min(a, b), max(a, b)
                        bad = seq[:lo] + seq[hi] + seq[lo + 1:hi] + seq[lo] + seq[hi + 1:]
            if bad is None and h[3] % 2 and run >= 2:   # reorder two adjacent closers of different types inside the final run
                k = len(seq) - 1 - h[2] % (run - 1)
                if seq[k - 1] != seq[k]:
                    bad = seq[:k - 1] + seq[k] + seq[k - 1] + seq[k + 1:]
            if bad is None:   # truncate the final run of closers
                bad = seq[:len(seq) - (1 + h[2] % run)]
            _BVALID_POOL.append(_bv_item(bad, "Invalid"))
        if BVALID and BVALID_GARBLE and not BVALID_GARBLE_MIX and len(seq) >= 2:   # (v18) one garble per sequence
            g = hashlib.blake2b(seq.encode(), digest_size=8, person=b"119bgarble").digest()
            if g[0] % 3 == 0:
                bad = seq[::-1]
            else:
                chars = list(seq)
                random.Random(g).shuffle(chars)
                bad = "".join(chars)
                if _balanced(bad):
                    bad = None
            if bad is not None:
                _BVALID_POOL.append(_bv_item(bad, "Invalid"))
        if BVALID_SEPARATE and len(_BVALID_POOL) > mark:   # (lanes4) the Invalid siblings wait `gap` pool items
            group = _BVALID_POOL[mark:]
            del _BVALID_POOL[mark:]
            _bv_separate(group)
    return out


def _bv_put(item: str) -> None:
    """(lanes4) One Valid item into the validity pool, then every held Invalid item whose release count (of Valid items)
    has been reached."""
    _BVALID_POOL.append(item)
    _BV_SEP["v"] += 1
    while _BV_HOLD and _BV_HOLD[0][0] <= _BV_SEP["v"]:
        _BVALID_POOL.append(_BV_HOLD.popleft()[1])


def _bv_separate(group: list) -> None:
    """(lanes4) R119_BVALID_SEPARATE: a sequence's validity items in their order, the Valid ones into the pool now and the
    Invalid ones into _BV_HOLD until BVALID_SEPARATE more Valid items have entered after the sequence's last Valid item."""
    for item in group:
        if not item.endswith(" Invalid"):
            _bv_put(item)
    release = _BV_SEP["v"] + BVALID_SEPARATE
    for item in group:
        if item.endswith(" Invalid"):
            _BV_HOLD.append((release, item))
            _stat("bvalid_held")


def _bracket_depth(seq: str) -> int:
    depth = top = 0
    for ch in seq:
        depth += 1 if ch in BRACKET_OPEN else -1
        top = max(top, depth)
    return top


def _nest_point(seq: str) -> int:
    """(lanes1) The index just after the opener that first reaches the sequence's deepest point (the end of its deepest
    run of openers)."""
    depth = top = at = 0
    for i, ch in enumerate(seq):
        depth += 1 if ch in BRACKET_OPEN else -1
        if depth > top:
            top, at = depth, i + 1
    return at


def _bracket_sequences(spans: list):
    """The bracket sequences of a list of balanced spans: BRACKET_JOIN consecutive spans joined (spd3); with
    R119_BRACKET_NEST one sequence in BRACKET_NEST_EVERY (by a hash of its first span) is nested instead (lanes1)."""
    if not BRACKET_NEST:
        for i in range(0, len(spans), BRACKET_JOIN):
            yield "".join(spans[i:i + BRACKET_JOIN])
        return
    i = 0
    lo, hi = BRACKET_NEST_DEPTH
    while i < len(spans):
        h = hashlib.blake2b(spans[i].encode() + i.to_bytes(4, "little"), digest_size=2, person=b"119bnest").digest()
        if h[0] % BRACKET_NEST_EVERY:
            yield "".join(spans[i:i + BRACKET_JOIN])
            i += BRACKET_JOIN
            continue
        target = lo + h[1] % (hi - lo + 1)
        seq, i, used = spans[i], i + 1, 1
        while i < len(spans) and used < BRACKET_NEST_SPANS and _bracket_depth(seq) < target:
            piece = spans[i]
            if len(seq) + len(piece) > BRACKET_NEST_MAX:   # a balanced part of the span that fits (the rest masked)
                piece = _bv_short(piece, BRACKET_NEST_MAX - len(seq))
                if len(piece) < 2:
                    break
            k = _nest_point(seq)
            seq = seq[:k] + piece + seq[k:]
            i, used = i + 1, used + 1
        _stat("bracket_nested")
        yield seq


def _top_groups(seq: str) -> list:
    """(lanes1) The top-level balanced groups of a balanced sequence."""
    groups, depth, start = [], 0, 0
    for i, ch in enumerate(seq):
        depth += 1 if ch in BRACKET_OPEN else -1
        if depth == 0:
            groups.append(seq[start:i + 1])
            start = i + 1
    return groups


def _bv_short(seq: str, limit: int) -> str:
    """(lanes1) The longest balanced sub-sequence of a balanced sequence of at most limit brackets that is a run of
    consecutive sibling groups at some nesting level (the document's own brackets; the others masked); the first found
    of equal length."""
    if len(seq) <= limit:
        return seq
    best, stack = "", [seq]
    while stack:
        groups = _top_groups(stack.pop())
        for i in range(len(groups)):
            cur = ""
            for g in groups[i:]:
                if len(cur) + len(g) > limit:
                    break
                cur += g
            if len(cur) > len(best):
                best = cur
        stack += [g[1:-1] for g in reversed(groups) if len(g) > limit and len(g) - 2 > len(best)]
    return best


def _bvalid_mix(seq: str, m: bytes):
    """(lanes1) An unbalanced variant of a balanced sequence by hash: rotation to start at one of its closers 35%, a swap
    of two brackets of different types 45%, one closer moved earlier 10%, else (or when the choice is impossible) two
    adjacent closers of different types at the end reordered, else the final run of closers truncated."""
    r = m[0] % 20
    if BVALID_CLOSER is not None:   # (lanes3) R119_BVALID_CLOSER: the rotation share from its own hash, the rest 9:2:2
        u = int.from_bytes(hashlib.blake2b(seq.encode() + bytes(m), digest_size=4, person=b"119bvcloser").digest(),
                           "little") / 4294967296.0
        r = 0 if u < BVALID_CLOSER else min(19, 7 + int((u - BVALID_CLOSER) / (1.0 - BVALID_CLOSER) * 13))
    closers = [i for i, c in enumerate(seq) if c in BRACKET_CLOSE]
    bad, how = None, "end"
    if r < 7 and closers:   # rotate so that the sequence starts at one of its closers
        p = closers[m[1] % len(closers)]
        bad, how = seq[p:] + seq[:p], "rot"
    if bad is None and r < 16:   # BVALID_MID's swap: two closers (or two openers) of different types
        side = BRACKET_CLOSE if m[2] % 2 else BRACKET_OPEN
        idx = [i for i, c in enumerate(seq) if c in side]
        a = idx[m[3] % len(idx)] if idx else None
        others = [i for i in idx if seq[i] != seq[a]] if a is not None else []
        if others:
            b = others[m[4] % len(others)]
            lo, hi = min(a, b), max(a, b)
            bad, how = seq[:lo] + seq[hi] + seq[lo + 1:hi] + seq[lo] + seq[hi + 1:], "swap"
    if bad is None and r < 18 and closers:   # one closer moved to an earlier position
        p = closers[m[5] % len(closers)]
        q = m[6] % p if p else 0
        bad, how = seq[:q] + seq[p] + seq[q:p] + seq[p + 1:], "move"
        if _balanced(bad):   # a filter (rotations and swaps never come out balanced)
            bad, how = None, "end"
    run = len(seq) - len(seq.rstrip("".join(BRACKET_CLOSE)))
    if bad is None and run >= 2 and m[7] % 2:   # two adjacent closers of different types inside the final run
        k = len(seq) - 1 - m[8] % (run - 1)
        if seq[k - 1] != seq[k]:
            bad, how = seq[:k - 1] + seq[k] + seq[k - 1] + seq[k + 1:], "adjacent"
    if bad is None:   # the final run of closers truncated
        bad, how = seq[:len(seq) - (1 + m[8] % run)], "truncate"
    _stat(f"bvalid_mix:{how}")
    return bad


def _bvalid_mix_items(seq: str, variant: int) -> list:
    """(lanes1) R119_BVALID_MIX: one Valid and one Invalid item of a short balanced sub-sequence of seq, its length cap
    drawn by hash from BVALID_MIX_LENS."""
    m = hashlib.blake2b(seq.encode() + bytes([variant]), digest_size=10, person=b"119bvmix").digest()
    short = _bv_short(seq, BVALID_MIX_LENS[m[9] % len(BVALID_MIX_LENS)])
    if len(short) < 2:
        return []
    out = [_bv_item(short, "Valid"), _bv_item(_bv_invalid(short, m), "Invalid")]
    if BVALID_CLOSER is not None and variant == 0 and BVALID_MIX_LENS[m[9] % len(BVALID_MIX_LENS)] > 4:   # (lanes3)
        h = hashlib.blake2b(seq.encode(), digest_size=2, person=b"119bvcshort").digest()
        s4 = _bv_short(seq, 4) if h[0] % BVALID_CLOSER_SHORT_EVERY == 0 else ""
        if len(s4) >= 2 and s4 != short:   # one more short pair: Valid and a variant of the same mix (own hash)
            m4 = hashlib.blake2b(s4.encode() + bytes(h), digest_size=10, person=b"119bvmix").digest()
            out += [_bv_item(s4, "Valid"), _bv_item(_bv_invalid(s4, m4), "Invalid")]
            _stat("bvalid_closer_short")
    return out


def _bv_invalid(seq: str, m: bytes) -> str:
    """(lanes4) A MIX pair's Invalid variant: _bvalid_mix's, or with R119_BVALID_GARBLE_MIX in one pair in
    BVALID_GARBLE_MIX_EVERY (own hash) its own brackets garbled (reversed one in three, else shuffled; a shuffle that comes
    out balanced falls back to _bvalid_mix)."""
    if BVALID_GARBLE_MIX:
        g = hashlib.blake2b(seq.encode() + bytes(m), digest_size=8, person=b"119bvgmix").digest()
        if g[0] % BVALID_GARBLE_MIX_EVERY == 0:
            if g[1] % 3 == 0:
                bad = seq[::-1]
            else:
                chars = list(seq)
                random.Random(g[2:]).shuffle(chars)
                bad = "".join(chars)
            if not _balanced(bad):
                _stat("bvalid_mix:garble")
                return bad
    return _bvalid_mix(seq, m)


def _bv_item(seq: str, verdict: str) -> str:
    """A validity item: Input:/Output: (default) or, with BVALID_FORMS, generic markers chosen by hash (v19)."""
    if not BVALID_FORMS:
        return f"Input: {' '.join(seq)}\nOutput: {verdict}"
    f = hashlib.blake2b(seq.encode() + verdict.encode(), digest_size=2, person=b"119bvforms").digest()
    return f"{_BV_IN[f[0] % len(_BV_IN)]} {' '.join(seq)}\n{_BV_OUT[f[1] % len(_BV_OUT)]} {verdict}"


def _balanced(seq: str) -> bool:
    """(v18) Whether a bracket string is balanced (filters shuffles that came out balanced)."""
    stack = []
    for ch in seq:
        if ch in BRACKET_OPEN:
            stack.append(ch)
        elif not stack or BRACKET_OPEN[stack.pop()] != ch:
            return False
    return not stack


def recall_document(doc: str):
    """(97) The recall layout of a kept document, or None when it is not selected or too short (deterministic: a hash)."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=16).digest()
    if h[0] % RECALL_EVERY:
        return None
    words = doc[:RECALL_MAX_CHARS].split()
    if len(doc) > RECALL_MAX_CHARS:
        words = words[:-1]   # the cut may split the last word
    if len(words) < 60:
        return None
    lines = []
    for k in range(RECALL_PAIRS):
        c, r = 6 + h[1 + 3 * k] % 7, 1 + h[2 + 3 * k] % 4
        i = h[3 + 3 * k] * (len(words) - c - r) // 256
        lines.append(f"{RECALL_LABELS[0]} {' '.join(words[i:i + c])}\n{RECALL_LABELS[1]} {' '.join(words[i + c:i + c + r])}")
    return " ".join(words) + "\n\n" + "\n".join(lines)


def repeat_item(doc: str):
    """(97) One repetition item from a kept document, or None when it is not selected (deterministic: a hash)."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=8, person=b"repeat97").digest()
    if h[0] % REPEAT_EVERY:
        return None
    words = doc.split()
    n, k = 1 + h[1] % 4, 2 + h[2] % 3
    labels = REPEAT_LABELS[1]
    if REPEAT_WIDE:   # (lanes1) 2-11 repeats
        k, labels = 2 + h[2] % 10, _REPEAT_WIDE_LABELS
    if len(words) <= n:
        return None
    i = h[3] * (len(words) - n) // 256
    phrase = " ".join(words[i:i + n])
    if IO_LABELS:   # (119)
        return f"Input: {labels[k]} {phrase}\nOutput: {' '.join([phrase] * k)}"
    return f"{REPEAT_LABELS[0]} {phrase}\n{labels[k]} {' '.join([phrase] * k)}"


# (119, the collaborator’s order 2026-10-27) Whole-pool document selection. The 6,500 permitted shards are statistically identical
# (per-shard feature means vary exactly as random dealing does), so selection is per document. R119_MASK names a uint8
# array with one entry per document of shards 00000-06499 in prepare's order (global id = documents of earlier shards +
# row within the shard; 549,601,280 entries), 1 = selected by an AutoData recipe run on its feature bank truncated to
# those shards. Each rank walks exactly prepare's row groups (same order and rank stride) and keeps the selected rows, in
# tokenizer batches like prepare's; run 103's length rule, re-laid layouts and packer then see only selected documents.
# Unset: prepare's reader, i.e. run 103 bit for bit.
SELECT_MASK = os.environ.get("R119_MASK", "")
# (119) Quality first, natural mix last: from rank-agreed training progress SELECT_MASK_UNTIL on, the reader keeps every
# document of its row groups (prepare's stream from where the selection left it), so the cooldown ends on the unfiltered
# distribution that val BPB measures. The training loop publishes its progress into _SELECT_STATE; the loader thread only
# reads it, so the switch lands a few prefetched batches after the boundary. Default 1.0: the selection holds throughout.
SELECT_MASK_UNTIL = float(os.environ.get("R119_MASK_UNTIL", "1.0"))
# (119, the collaborator’s order 2026-10-28; probes only) Natural mix first, quality last: before rank-agreed progress
# SELECT_MASK_FROM the reader keeps every document, from then on only the selected ones (the inverse of
# SELECT_MASK_UNTIL; core_gemini3pro_step93 with UNTIL 0.75 gave back most of its CORE gain, and both gpt55 selections
# that went unstable did so early). Default 0.0: the selection holds from the start, the stream is unchanged.
SELECT_MASK_FROM = float(os.environ.get("R119_MASK_FROM", "0.0"))
_SELECT_STATE = {"progress": 0.0}
# (119, probes only) R119_BRACKET_ALL=1: the documents the selection drops are still scanned for bracket spans (AWS
# 2026-10-28: re-laid examples may come from any permitted shard, including text the stream does not otherwise read).
# Their spans join the bracket layout's pool with the kept documents' spans. Only the bracket characters are scanned
# (a regex keeps them; bracket_spans masks every other character anyway, so the spans are identical).
SELECT_BRACKET_ALL = os.environ.get("R119_BRACKET_ALL", "0") == "1"
_BRACKET_CHARS = re.compile(r"[^()\[\]{}<>]+")
_DROPPED_SPANS: list = []
# (119, the collaborator’s order 2026-10-28; probes only) R119_TASKMIX=1: four more re-laid layouts aimed at the weakest CORE skills
# of run 103's four-hour model (yes/no reading comprehension, multiple choice, two-name coreference, rule-based
# repetition). Every character after the fixed labels is text of the permitted shards: matched spans of a document,
# masked, reordered, truncated or repeated; every answer is the document's own word or option, never computed. Labels are
# fixed generic nouns of ours (AWS 2026-10-28: generic markers are fine even where a benchmark template uses them), no
# CORE content or task instruction wording. Items of one kind are packed TASKMIX_PER_DOC to a document (BOS first, like
# every document). The multiple-choice layout also reads every document the selection drops, and the yes/no layout a fixed
# hash-selected TASKMIX_DROPPED_BYTE / 256 of them (AWS 2026-10-28: re-laid examples may come from any permitted shard).
# Unset: off, and the stream is run 119's bit for bit.
TASKMIX = os.environ.get("R119_TASKMIX", "0") == "1"
TASKMIX_PER_DOC = 8
TASKMIX_DROPPED_BYTE = int(os.environ.get("R119_TASKMIX_DROPPED_BYTE", "64"))
TASKMIX_PASSAGE_CHARS = 600
# (119, probes only; the relaid_taskmix probe fixed, the collaborator’s order 2026-10-28) R119_TASKMIX_KINDS limits the layouts
# (comma list of yesno, mc, cloze, copy; default all). R119_YESNO_LOWER=1 writes the document's Yes/No in lower case:
# BoolQ's answer choices are lower-case "yes"/"no" after "Answer: ", and " Yes" and " yes" are different tokens, so the
# first probe's items taught a word the scorer never reads (its raw BoolQ accuracy did not move). Case-folding the
# document's own answer word is a normalisation, not a computed answer; it is listed separately for the compliance review.
# R119_MC_NO_NEGATED=1 skips negated multiple-choice questions ("NOT", "EXCEPT"), most of the first probe's natural
# items. R119_TASKMIX_DROPPED_BYTE sets the hash-selected fraction (out of 256) of dropped documents read for yes/no pairs.
TASKMIX_KINDS = frozenset(os.environ.get("R119_TASKMIX_KINDS", "yesno,mc,cloze,copy").split(","))
YESNO_LOWER = os.environ.get("R119_YESNO_LOWER", "0") == "1"
MC_NO_NEGATED = os.environ.get("R119_MC_NO_NEGATED", "0") == "1"
_MC_NEGATED = re.compile(r"\b(?:NOT|EXCEPT|not|except)\b")
CLOZE_EVERY, COPY_EVERY = 1, 25
_DROPPED_ITEMS: list = []
_YESNO = re.compile(r"(?:^|\n|[.!?]\s)(?:Q[:.]\s*|Question[:.]\s*)?((?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Will|Would|Should"
                    r"|Has|Have|Had|May|Must)\b[^?\n]{8,200}\?)\s*(?:\n\s*)?(?:A[:.]\s*|Answer[:.]\s*)?(Yes|No)\b[,.!]?\s+"
                    r"([^\n]{40,})")
_YESNO_CLEAN = re.compile(r"(?:^|\n|[.!?]\s)(?:Q[:.]\s*|Question[:.]\s*)?((?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Will|Would"
                          r"|Should|Has|Have|Had|May|Must)\b[^?\n]{8,200}\?)\s*(?:\n\s*)?(?:A[:.]\s*|Answer[:.]\s*)?(Yes|No)[,.!]"
                          r"[ \t]+([^\n]{40,})")
_MC = re.compile(r"(?m)^(?:\d{1,3}[.)]\s*)?(?P<q>[^\n]{15,300}[?:])[ \t]*\n(?P<opts>(?:[ \t]*\(?[A-Ea-e][.)][ \t]+[^\n]{1,120}\n)"
                 r"{3,5})(?:[^\n]*\n){0,3}?[ \t]*(?:Correct[ \t]+)?(?:Answer|Ans)[ \t]*(?:is)?[ \t]*[:.]?[ \t]*\(?(?P<a>[A-Ea-e])\b")
_MC_OPT = re.compile(r"^[ \t]*\(?([A-Ea-e])[.)][ \t]+(.+?)\s*$")
_CAPWORD = re.compile(r"(?<=[a-z,;] )[A-Z][a-z]{2,}\b(?! [A-Z])")   # a standalone capitalized word after a lowercase one
_PRONOUN = re.compile(r"\b(?:he|she|him|her|his|hers)\b")
_QLABEL = re.compile(r"^(?:Q|Question)\s*[:.]\s*")


def _passage(text: str) -> str:
    """(119) The first TASKMIX_PASSAGE_CHARS characters of a span, cut back to its last sentence end when there is one."""
    text = text[:TASKMIX_PASSAGE_CHARS]
    end = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
    return text[:end + 1] if end > 80 else text


def yesno_items(doc: str) -> list:
    """(119) Natural yes/no pairs: the answer's own text as the passage, then the question, then the document's Yes/No.
    With R119_CLEAN: the reviews' stricter pattern and passage rules."""
    if "?" not in doc or ("Yes" not in doc and "No" not in doc) or _dump(doc):
        return []
    items = []
    for q, a, rest in (_YESNO_CLEAN if CLEAN else _YESNO).findall(doc):
        if YESNO_NOECHO:   # (119 v14) drop the sentence that restates the answer
            cut = re.search(r"[.!?][\"')]?\s+(?=[A-Z])", rest)
            if cut is None:
                continue
            rest = rest[cut.end():]
        passage = _passage(rest)
        if CLEAN and (len(passage) < YESNO_MIN_PASSAGE or _LABEL_IN.search(passage) or _WEB.search(passage) or _WEB.search(q)):
            continue
        items.append(("yesno", f"{passage}\nQuestion: {q}\nAnswer: {a.lower() if YESNO_LOWER else a}"))
    return items


def mc_items(doc: str) -> list:
    """(119) Natural lettered multiple-choice items with the document's own answer key: question, options, then the keyed
    option's text."""
    if ("nswer" not in doc and "Ans" not in doc) or _dump(doc) or (MC_FORMS and "\x00" in doc):
        return []
    if MC_LETTERSESS and "\x01" in doc:   # (lanes2) the bundle separator
        return []
    items = []
    for m in _MC.finditer(doc):
        if MC_NO_NEGATED and _MC_NEGATED.search(m.group("q")):
            continue
        opts = [o.groups() for o in map(_MC_OPT.match, m.group("opts").splitlines()) if o]
        if CLEAN:   # (119 v13) strip "View Answer"; drop fragments, figure stems and lettered text inside options
            opts = [(k, re.sub(r"\s*(?:View|Show|Hide) Answer\s*$", "", v)) for k, v in opts]
            stem = _QLABEL.sub("", m.group("q").strip())
            if (len(stem) < 25 or not stem[:1].isupper() or _MC_FIGURE.search(stem)
                    or any(re.search(r"\s[a-e][.)]\s", v) or not v for _, v in opts)):
                continue
        key = {k.upper(): v for k, v in opts}
        if len(key) < 3 or m.group("a").upper() not in key:
            continue
        lines = "\n".join(f"{k.upper()}. {v}" for k, v in opts)
        if MC_LETTERSESS:   # (lanes2) the question and its rotations as one bundle for the letter sessions
            if _MCL_NUMBERED.search(doc, m.end("opts"), m.start("a")):   # the key of the next numbered question
                _stat("mcl_skip:numbered")
                continue
            bundle = _mcl_bundle(_QLABEL.sub('', m.group('q').strip()), opts, m.group('a').upper())
            if bundle:
                items.append(bundle)
            continue
        if MC_FORMS:   # (119) gold letter in the kind; the response form is chosen in taskmix_documents
            q = _QLABEL.sub('', m.group('q').strip())
            items.append((f"mc:{m.group('a').upper()}", f"Question: {q}\n{lines}\x00{key[m.group('a').upper()]}"))
            if MC_ROTATE and len(opts) >= 3 and not (CLEAN and any(_MC_ALLOPT.search(v) for _, v in opts)):   # (119) rotated variant
                texts = [v for _, v in opts]
                gold = [k.upper() for k, _ in opts].index(m.group('a').upper())
                r = 1 + hashlib.blake2b(q.encode("utf-8"), digest_size=1, person=b"119rotate").digest()[0] % (len(texts) - 1)
                rotated = texts[r:] + texts[:r]
                labels = "ABCDE"[:len(rotated)]
                rlines = "\n".join(f"{labels[i]}. {t}" for i, t in enumerate(rotated))
                items.append((f"mc:{labels[(gold - r) % len(texts)]}", f"Question: {q}\n{rlines}\x00{texts[gold]}"))
            continue
        items.append(("mc", f"Question: {_QLABEL.sub('', m.group('q').strip())}\n{lines}\nAnswer: {key[m.group('a').upper()]}"))
    return items


def cloze_items(doc: str) -> list:
    """(119) Two-name coreference from a kept document (one in CLOZE_EVERY, hash-selected): in a sentence with a personal
    pronoun and exactly two standalone capitalized names, one occurring twice and the other once, the second occurrence is
    masked with _; both names are the options and the masked name is the answer."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=2, person=b"119cloze").digest()
    if h[0] % CLOZE_EVERY:
        return []
    items = []
    for sentence in re.split(r"(?<=[.!?])\s+", doc):
        if not 60 <= len(sentence) <= 300 or not _PRONOUN.search(sentence):
            continue
        names = _CAPWORD.findall(sentence)
        twice = [w for w in dict.fromkeys(names) if names.count(w) == 2]
        once = [w for w in dict.fromkeys(names) if names.count(w) == 1]
        if len(twice) != 1 or len(once) != 1:
            continue
        w, v = twice[0], once[0]
        cut = sentence.rfind(w)
        masked = sentence[:cut] + "_" + sentence[cut + len(w):]
        first, second = (w, v) if sentence.find(w) < sentence.find(v) else (v, w)
        items.append(("cloze", f"{masked}\nOption 1: {first}\nOption 2: {second}\nAnswer: {w}"))
        if len(items) == 2:
            break
    return items


def copy_items(doc: str) -> list:
    """(119) One rule-based repetition item of a kept document's own phrases (one in COPY_EVERY, hash-selected), beyond
    run 97's 2-4 plain repeats: five times, two phrases alternating, each word twice, or the words reversed."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=8, person=b"119copy").digest()
    if h[0] % COPY_EVERY:
        return []
    words = doc.split()
    n, m = 1 + h[1] % 3, 1 + h[2] % 3
    if len(words) < 2 * (n + m):
        return []
    i = h[3] * (len(words) - n - m) // 256
    a, b = " ".join(words[i:i + n]), " ".join(words[i + n:i + n + m])
    kind = h[4] % 4
    if kind == 0:
        rule, phrase, out, label = "Five times:", a, " ".join([a] * 5), "Phrase:"
    elif kind == 1:
        rule, phrase, out, label = "Alternating, three times:", f"{a} / {b}", " ".join([a, b] * 3), "Phrases:"
    elif kind == 2:
        rule, phrase, out, label = "Each word twice:", a, " ".join(x for x in a.split() for _ in (0, 1)), "Phrase:"
    else:
        rule, phrase, out, label = "Reversed:", f"{a} {b}", " ".join(reversed((a + " " + b).split())), "Phrase:"
    if IO_LABELS:   # (119)
        return [("copy", f"Input: {rule} {phrase}\nOutput: {out}")]
    return [("copy", f"{label} {phrase}\n{rule} {out}")]


# (119, the collaborator’s order 2026-10-28; probes only) Three more kinds for R119_TASKMIX_KINDS, aimed at the short exact-answer
# tasks that slipped in the stacked probe and at arithmetic: "shortqa" (a natural wh-question answered right after by 1-5
# words, under Question:/Answer:), "extqa" (the same when the answer already occurs in the text before the question: up to
# TASKMIX_PASSAGE_CHARS of that preceding text, cut to contain the answer, as the passage), and "arith" (a natural
# statement "a op b = c" under Input:/Output:, kept only when it is arithmetically right: a filter on the text's own
# statement; the result is the text's own). Every answer is the document's own words. They read every kept document;
# of the dropped (or far-end) documents the question kinds read the yes/no layout's hash-selected fraction and arith reads
# all. Unlisted (the default), none of this runs.
_QA_SHORT = re.compile(r"(?:^|\n)(?:Q[:.]\s*|Question[:.]\s*)?((?:Who|What|When|Where|Which|How many|How much|In what year|What "
                       r"year)\b[^?\n]{10,200}\?)[ \t]*\n+[ \t]*(?:A[:.]\s*|Answer[:.]\s*)?([^\n]{1,60}?)(?:[.!]?\s*\n|[.!]\s|$)")
_ARITH = re.compile(r"(?<![\w.,])(\d{1,4})\s*([-+×x*/])\s*(\d{1,4})\s*=\s*(-?\d{1,6})(?![\d.,]\d)")
_ARITH_OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "×": lambda a, b: a * b, "x": lambda a, b: a * b,
              "*": lambda a, b: a * b, "/": lambda a, b: a / b if b else None}
QA_KINDS = frozenset(("shortqa", "extqa"))


def qa_items(doc: str) -> list:
    """(119) Natural wh-questions with a 1-5 word answer right after: extractive (passage, question, answer) when the answer
    occurs earlier in the text, else short (question, answer). R119_CLEAN: filters and whole-word exact spans."""
    if "?" not in doc or _dump(doc):
        return []
    items = []
    for m in _QA_SHORT.finditer(doc):
        q, a = m.group(1), m.group(2).strip()
        if ANS_PRE:   # (lanes1) R119_ANS_TRIM / R119_ANS_STOP
            a = _ans_pre(a)
        if QA_LABELLED and not re.search(r"(?:^|\n)\s*(?:Q|Question)\s*[:.]|\n\s*(?:A|Answer)\s*[:.]", m.group(0)):
            continue
        if not 1 <= len(a.split()) <= 5 or len(a) < 3 or ":" in a or "?" in a or not _clean_qa(q, a, m.group(0)):
            continue
        before = doc[:m.start()]
        if CLEAN:
            exact = _exact_span(before[-4 * TASKMIX_PASSAGE_CHARS:], a)
            at = before.rfind(exact) if exact else -1
            if exact and EXTQA_EXACT:
                a = exact
        else:
            at = before.lower().rfind(a.lower())
            if at >= 0 and EXTQA_EXACT:   # (119) the passage's own occurrence, with its case
                a = before[at:at + len(a)]
        if at >= 0:
            start = max(0, at - TASKMIX_PASSAGE_CHARS // 2)
            passage = before[start:start + TASKMIX_PASSAGE_CHARS].strip()
            if CLEAN:
                passage = " ".join(passage.split())
                if _LABEL_IN.search(passage):   # (119 v13) a passage that is itself a Q/A list is no evidence
                    if ANS_POST:   # (lanes1)
                        a = _ans_post(a, None, q, doc)
                        if a is None:
                            continue
                    items.append(("shortqa", f"Question: {_QLABEL.sub('', q)}\nAnswer: {a}"))
                    continue
            if ANS_POST:   # (lanes1)
                a = _ans_post(a, passage, q, doc)
                if a is None:
                    continue
            items.append(("extqa", f"{passage}\nQuestion: {_QLABEL.sub('', q)}\nAnswer: {a}"))
        else:
            if ANS_POST:   # (lanes1)
                a = _ans_post(a, None, q, doc)
                if a is None:
                    continue
            items.append(("shortqa", f"Question: {_QLABEL.sub('', q)}\nAnswer: {a}"))
    return items


def arith_items(doc: str) -> list:
    """(119) Natural arithmetic statements of the text that are right, as Input: a op b / Output: c."""
    if "=" not in doc:
        return []
    items = []
    for a, op, b, c in _ARITH.findall(doc):
        value = _ARITH_OPS[op](int(a), int(b))
        if value is not None and value == float(c):
            items.append(("arith", f"Input: {a} {op} {b}\nOutput: {c}"))
    return items


def _extra_kinds(doc: str, qa: bool = True) -> list:
    """(119) Items of the listed extra kinds (none unless R119_TASKMIX_KINDS names them); qa=False skips the question
    kinds."""
    items = qa_items(doc) if qa and TASKMIX_KINDS & QA_KINDS else []
    return items + (arith_items(doc) if "arith" in TASKMIX_KINDS else [])


def _dropped_taskmix(doc: str) -> list:
    """(119) Multiple-choice and arithmetic items of every dropped document (they are rare); yes/no and question items of
    the fixed hash-selected fraction."""
    if hashlib.blake2b(doc.encode("utf-8"), digest_size=1, person=b"119dropped").digest()[0] >= TASKMIX_DROPPED_BYTE:
        return mc_items(doc) + _extra_kinds(doc, qa=False) + _yesno_sess_extra(doc)   # (lanes2)
    return yesno_items(doc) + mc_items(doc) + _extra_kinds(doc) + _new_extra_kinds(doc)


def taskmix_documents(docs: list, pools: dict) -> list:
    """(119) Items of this batch's kept documents and of the dropped documents read so far, packed TASKMIX_PER_DOC per
    document by kind."""
    items = [it for d in docs for it in yesno_items(d) + mc_items(d) + cloze_items(d) + copy_items(d) + _extra_kinds(d)
             + _new_kept_kinds(d)]
    items += _DROPPED_ITEMS
    _DROPPED_ITEMS.clear()
    items = [it for it in items if it[0].split(":")[0] in TASKMIX_KINDS]   # (119) R119_TASKMIX_KINDS
    if SESSIONS or MC_FORMS or LANE_CAPS or MIXED:   # (119, overnight) the session packer
        return _session_documents(items, pools, sum(map(len, docs)))
    out = []
    for kind, text in items:
        pool = pools.setdefault(kind, [])
        pool.append(text)
        if len(pool) >= TASKMIX_PER_DOC:
            out.append("\n\n".join(pool))
            pool.clear()
    return out


# (119, the collaborator’s order 2026-10-28 ~18:30Z) Overnight layout extensions; every switch below is probes-only and off by default.
# Every character after the fixed labels is text of the permitted shards, masked, reordered, truncated or repeated; every
# answer is the document's own (an option's text or its key letter, a span, a yes/no word); no CORE content or wording.
# - R119_RELAID_EXTRA_PROC=1: the far-end reader's mining (bracket spans, task items) runs in a forked process per rank and
#   is consumed in strict document order, so the stream is the same as in-thread mining; it only moves the CPU work off the
#   training process's interpreter (the in-thread miner cost ~3% of step time).
# - R119_COPY_EXTRA=1: the copy kind also reads the far-end / dropped documents (the yes/no fraction).
# - kind "qa2": labelled question/answer pairs, same line or next line ("Q:"/"Question:" then "A:"/"Answer:"), and
#   wh-questions answered by the next line, with the source's own answer kept whole up to QA2_MAX_WORDS words (cut at its
#   last sentence end); a passage is put first only when the QA2_EVIDENCE_CHARS before the question contain the whole
#   answer. Yes/no answers are left to the yes/no kind. Reads kept and far-end documents.
# - kind "spanrec": span reconstruction from one kept document in SPANREC_EVERY: a 1-4, 5-12 or 13-32 word span is masked
#   with ____ inside up to SPANREC_BEFORE words before and SPANREC_AFTER after it (Input:), and the exact span follows
#   (Output:). Case and punctuation are kept; whitespace becomes single spaces, as in run 97's recall layout.
# - R119_SESSIONS=1: items of one kind are packed into sessions of SESSION_MIN..TASKMIX_PER_DOC items (hash-chosen) in a
#   hash-shuffled order; yes/no sessions take a balanced run of preceding answers and a final answer drawn 50/50, so the
#   last answer is independent of the preceding majority (surplus items of the commoner answer are dropped: a filter).
# - R119_MC_FORMS=1: each keyed multiple-choice item answers with its key letter or its option's text (hash-chosen), in
#   its original option order; items whose letter is already MC_LETTER_SLACK ahead of the rarest of A-D are skipped.
# - R119_LANE_CAPS="kind:fraction,...": a kind's emitted characters stay at most that fraction of the kept documents'.
# - R119_INTACT=1: re-laid documents (brackets, recall, repetition, task kinds) are tokenised apart and placed whole at the
#   start of a row, at most INTACT_BUDGET tokens of them per row; the row is filled with the ordinary stream, which keeps
#   its one-token overlap between rows. A multi-item document longer than the budget is split at item boundaries; an item
#   or a recall document longer than the budget is dropped (logged). Exposure (tokens per lane, rows, splits, drops, miner
#   waits) is printed on rank 0 every RELAID_LOG_EVERY rows.
RELAID_EXTRA_PROC = os.environ.get("R119_RELAID_EXTRA_PROC", "0") == "1"
COPY_EXTRA = os.environ.get("R119_COPY_EXTRA", "0") == "1"
SESSIONS = os.environ.get("R119_SESSIONS", "0") == "1"
SESSION_MIN = 2
MC_FORMS = os.environ.get("R119_MC_FORMS", "0") == "1"
MC_LETTER_SLACK = 2
LANE_CAPS = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R119_LANE_CAPS", "").split(",") if kv}
INTACT = os.environ.get("R119_INTACT", "0") == "1"
INTACT_BUDGET = 768
RELAID_LOG_EVERY = 2000
SPANREC_EVERY = 4
SPANREC_BUCKETS = ((1, 4), (5, 12), (13, 32))
SPANREC_BEFORE, SPANREC_AFTER = 80, 40
QA2_MAX_WORDS = 60
QA2_EVIDENCE_CHARS = 800
_EXTRA_BLOCK, _EXTRA_QUEUE = 256, 64
_RELAID_STATS: dict = {}
_SESSION_STATE: dict = {"n": {}, "k": {}, "plan": None, "chars": {}, "kept_chars": 0, "letters": {}, "kinds": [], "mixed": None}
# (119, the collaborator’s order 2026-10-29, after the four-hour run: every CORE format that answers after "Answer:" - BoolQ, SQuAD, CoQA,
# Jeopardy, ARC, PIQA, LSAT - shares that label, so the answer's type must come from the question's form, not from a label.)
# R119_MIXED="kind:weight,...": items of those kinds (yesno, shortqa, extqa, qa2, mc) go into mixed sessions of
# max(SESSION_MIN, 4)..TASKMIX_PER_DOC items, each slot's kind drawn by weight among the kinds that have items waiting
# (yes/no slots draw yes or no 50/50), in that drawn order, so one window holds yes/no, wh-short, passage-span and
# multiple-choice questions under the same "Answer:" label. Lane name "mixedqa" (R119_LANE_CAPS). Unset: off.
MIXED = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R119_MIXED", "").split(",") if kv}
# (119, the collaborator’s order 2026-10-29, from the four-hour run's CORE traces: exact-answer tasks fail on the first token of a
# span copied from the context, often its case; letter-answer multiple choice over-picks A; wh-questions get "no".)
# R119_QA_LABELLED=1: shortqa/extqa only from explicitly labelled pairs (Q:/Question: or A:/Answer:), not from any line
#   after a wh-question (which harvested bylines and headings).
# R119_EXTQA_EXACT=1: an extqa answer is the passage's own occurrence of it, with the passage's case (the text's own
#   characters), so the item teaches copying the span exactly.
# R119_MC_ROTATE=1: with R119_MC_FORMS, each keyed item also yields one variant with its options rotated (reordering) and
#   relabelled A, B, ... (fixed labels); the key follows the document's own correct option, so letters are balanced
#   without computing any answer.
# kind "lastword": a window of a kept document (one in LASTWORD_EVERY, hash-selected) of at most LASTWORD_WORDS words
#   that ends with a word already used at least LASTWORD_GAP words earlier in the window (a name or a word of 4+
#   letters), as plain text without labels: long-range copying in the plain-continuation format.
QA_LABELLED = os.environ.get("R119_QA_LABELLED", "0") == "1"
EXTQA_EXACT = os.environ.get("R119_EXTQA_EXACT", "0") == "1"
MC_ROTATE = os.environ.get("R119_MC_ROTATE", "0") == "1"
# (119 lanes2, the collaborator’s order 2026-10-31, from the d22w / four-hour CORE multiple-choice traces: commonsense_qa and LSAT pick a
# letter by a prior that follows the previous shot's letter, 42-72% of the time in language_identification; BoolQ copies the
# previous shot's answer (0.82 right when the gold equals it, 0.52 otherwise) and says yes 73.6%, the yes/no lane's natural
# rate.) Every switch below is probes-only and off by default; unset, the stream is spd3's bit for bit. Labels stay the fixed
# generic Question:/Answer: and A./B./C./D.; every option, question and answer is the shard text's own (masked, filtered,
# reordered); the answer letter is the fixed label of the position where the document's own correct option is placed.
# R119_MC_LETTERSESS=1 (needs R119_MC_FORMS=1): keyed multiple-choice items go into letter sessions of MCL_MIN..MCL_MAX
#   items, "Question: q" / "A. o1" ... / "Answer: X", items joined by a blank line. Per session (hash-seeded): one response
#   form (the key letter, or the keyed option's text) for every item; the gold letters of the items before the last are a
#   balanced sequence over A-D with no two consecutive letters equal; the last item's gold letter is drawn uniformly from
#   A-D, independently of the earlier items (so it equals the one before it 1 time in 4, as in a few-shot prompt; copying
#   the previous letter is never right before the last item and right at chance at it). Each slot takes the oldest waiting
#   item with that gold letter whose question is not already in the session. Items whose letter is MC_LETTER_SLACK ahead of
#   the rarest of A-D are skipped at intake (the existing balancing). A five-option item loses one hash-chosen wrong
#   option (masking) and is relabelled A-D, so every item has at most four options as in the layout; items whose labels
#   are not A, B, C(, D, E) in order are skipped (filter). Options that name other options ("a and b", "above") keep
#   their item from being rotated. An item whose "Answer" line comes after a numbered line below its options ("42." /
#   "Answer: E": quiz pages that put each key before its own question, so the pattern read the next question's key) is
#   skipped (filter; spd3 keeps these wrong keys). A question and its rotations travel as one bundle through the
#   repeated-question filter of R119_CLEAN, so a rotation is no longer dropped as a repeat of its own original (spd3:
#   under R119_CLEAN every R119_MC_ROTATE variant was dropped that way). Lane name "mc" (R119_LANE_CAPS: the session waits
#   while the cap has no room).
# R119_MC_ALLROT=1 (needs R119_MC_LETTERSESS=1): each keyed item yields all n-1 rotations of its own options (instead of
#   MC_ROTATE's one), relabelled A, B, ...; with the session rule above no two variants of one question share a session,
#   so they spread over consecutive sessions; a four-option question then has one variant with each gold letter.
# kind "mcspan" (R119_TASKMIX_KINDS; needs R119_MC_LETTERSESS=1; NEW CONSTRUCTION: SAME-DOCUMENT DISTRACTORS, to be double-
#   checked before submission): of a far-end / dropped document in the yes/no fraction (one in MCSPAN_EVERY, hash-selected),
#   one sentence whose one span is masked with ____ after its 1-3 preceding sentences (under "Question:"), then four
#   options: the masked span and three distinct spans of the same type taken from the same document's clean sentences
#   (40-300 characters, no web boilerplate or markup characters) and not occurring in the masked sentence. Types: capitalised names (1-3
#   capitalised words after a lower-case word or comma, no function or sentence word, no month or weekday, no possessive,
#   no word the document also writes in lower case; distractors with the same number of words), numbers with the same unit
#   word
#   ("12 miles", "40%"), and the noun after "the" (followed by punctuation or a function word). The masked span's position
#   among A-D is a blake2b hash of the sentence (uniform); the distractors fill the other positions in hash order. Items go
#   through the letter sessions above (their own pools and plans, lane name "mcspan" for R119_LANE_CAPS). No "Choices:" and
#   no instruction sentence.
# R119_YESNO_SESS=<fraction>: that hash-selected fraction of yes/no items goes to the balanced yes/no sessions (the
#   R119_SESSIONS yes/no branch; it then runs even without R119_SESSIONS and even when "yesno" is in R119_MIXED) of
#   YESNO_SESS_MIN..YESNO_SESS_MAX items: the earlier answers are a shuffled balanced run (yes and no differ by at most one),
#   the final answer is drawn 50/50 independently of them; a session forms only when its yes and no items are waiting,
#   surplus items of the commoner answer fall out of the bounded pool (a filter). Lane name "yesno" (R119_LANE_CAPS). The
#   rest of the yes/no items keep their mixed-session route. Measured on shard text: the yes/no items limit the mixed
#   sessions (a mixed session waits for its yes/no slots), so this fraction takes the same share out of the mixedqa lane.
# R119_YESNO_SESS_EXTRA=1: the far-end / dropped documents outside the yes/no fraction (hash >= TASKMIX_DROPPED_BYTE, read
#   today only for multiple choice and arithmetic) are also read for yes/no items, and those go only to the balanced yes/no
#   sessions above (which then run even with R119_YESNO_SESS=0), so they add supply without taking from the mixed sessions.
# R119_CAUSAL=1: kind "causal": sentences of a far-end / dropped document in the yes/no fraction (one in CAUSAL_EVERY,
#   hash-selected; at most CAUSAL_PER_DOC) that contain ", so " (not "so that/far/much/many/long"), " because " or
#   ", therefore", 40-250 characters, as standalone items (filtering), TASKMIX_PER_DOC to a document. Lane "causal".
MC_LETTERSESS = os.environ.get("R119_MC_LETTERSESS", "0") == "1"
MC_ALLROT = os.environ.get("R119_MC_ALLROT", "0") == "1"
YESNO_SESS = float(os.environ.get("R119_YESNO_SESS", "0") or "0")
YESNO_SESS_EXTRA = os.environ.get("R119_YESNO_SESS_EXTRA", "0") == "1"
YESNO_SESS_ON = YESNO_SESS > 0 or YESNO_SESS_EXTRA
CAUSAL = os.environ.get("R119_CAUSAL", "0") == "1"
if CAUSAL:
    TASKMIX_KINDS = TASKMIX_KINDS | {"causal"}
if MC_LETTERSESS and not MC_FORMS:
    raise ValueError("(lanes2) R119_MC_LETTERSESS=1 needs R119_MC_FORMS=1")
if MC_ALLROT and not MC_LETTERSESS:
    raise ValueError("(lanes2) R119_MC_ALLROT=1 needs R119_MC_LETTERSESS=1 (its sessions keep a question's variants apart)")
if "mcspan" in TASKMIX_KINDS and not MC_LETTERSESS:
    raise ValueError("(lanes2) kind mcspan needs R119_MC_LETTERSESS=1")
if not 0.0 <= YESNO_SESS <= 1.0:
    raise ValueError(f"(lanes2) R119_YESNO_SESS must be a fraction in [0, 1], not {YESNO_SESS}")
MCL_MIN, MCL_MAX, MCL_POOL, MCL_SCAN = 4, 10, 2048, 64
YESNO_SESS_MIN, YESNO_SESS_MAX = 6, 10
MCSPAN_EVERY, MCSPAN_DOC_CHARS, MCSPAN_CTX_CHARS = 4, 8000, 600
CAUSAL_EVERY, CAUSAL_PER_DOC = 4, 2
_MCL_STATE: dict = {"pools": {}, "plan": {}, "letters": {}}
_MCS_NUM = re.compile(r"(?<![\w.,$\u00a3\u20ac-])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)[ \t]?(%|(?:percent|km|kilomet(?:er|re)s?|miles?"
                      r"|met(?:er|re)s?|feet|foot|ft|inch(?:es)?|cm|mm|kg|kilograms?|grams?|pounds?|lbs|tons?|tonnes?|years?"
                      r"|months?|weeks?|days?|hours?|minutes?|seconds?|people|members|students|employees|players|games"
                      r"|points|million|billion|dollars|euros|acres|hectares|degrees|times)\b)")
_MCS_NAME = re.compile(r"(?<=[a-z,] )((?:[A-Z][\w\u2019'-]+ ){0,2}[A-Z][\w\u2019'-]+)")   # 1-3 capitalised words
_MCS_THE = re.compile(r"\bthe ([a-z]{4,14})(?=[,.;:!?]|\s+(?:of|is|was|and|in|to|for|that|with|on|at|from|by|as|are|were|has"
                      r"|had|which|or|will|would|can)\b)")
_MCS_THE_STOP = frozenset("first last same other following best most next whole only entire original current previous second "
                          "third fourth fifth right left rest former latter above below latest top bottom end use way part "
                          "time fact case number world".split())
_MCL_NUMBERED = re.compile(r"(?m)^[ \t]*\(?\d{1,3}[.)]")
_MCL_LETTERREF = re.compile(r"(?i)^\W*(?:(?:both|either|neither|only)\s+)?[a-e]\W*(?:(?:,|and|or|&)\W*[a-e]\W*)+$|\b(?:above|below)\b")   # no rotation
_MCS_MARKUP = re.compile(r"[<>{}|#@\[\]_\\]|\.\.|  ")
_MCS_CAL = frozenset("january february march april may june july august september october november december monday tuesday "
                     "wednesday thursday friday saturday sunday".split())
_CAUSAL = re.compile(r", so (?!that\b|far\b|much\b|many\b|long\b)|\sbecause\s|, therefore\b")
LASTWORD_EVERY, LASTWORD_WORDS, LASTWORD_GAP = 3, 120, 20
# (119 v13, the collaborator’s order 2026-10-29 after three independent reviews; AWS has green-lit the layouts.)
# R119_CLEAN=1: the reviews' generic filters. Question lanes skip documents that look like dataset copies (DUMP), web
#   boilerplate (WEB), answers that are placeholders, option lines, other questions or restatements, "of the following"
#   questions without their options, and repeated questions; yes/no needs "Yes,"/"No." punctuation, a passage of at least
#   YESNO_MIN_PASSAGE characters and no Q/A labels in it; qa2 uses labelled pairs only and drops short answers that start with
#   a sentence word unless copied from its passage; exact answers are matched on word boundaries; multiple choice strips
#   "View Answer", drops figure/exhibit stems, fragments and lettered text inside options, and never rotates
#   "all/none/both ... of the above"-type options; lastword never targets a function word.
# R119_BRACKET_FULL=1: every joined bracket sequence also yields its full final run of closers as one cut, and sequences with
#   three or more bracket types one more cut (longer closing runs, deeper mixtures).
# R119_BVALID=1: bracket validity items: a joined balanced sequence under "Input:" then "Output: Valid", and the same sequence
#   with its final closers truncated or two adjacent closers of different types reordered, then "Output: Invalid"
#   (truncation and reordering of the text's own brackets), BRACKET_PER_DOC to a document in a hash-shuffled order.
# kind "entrec": entity recurrence: up to ENTREC_SENTS sentences of a kept document, then a later sentence in which a 1-4
#   word capitalised name that the shown context already contains is masked with ____ (under "Question:"), then that name
#   exactly as written (under "Answer:"): starting a copy of a span after "Answer:".
CLEAN = os.environ.get("R119_CLEAN", "0") == "1"
BRACKET_FULL = os.environ.get("R119_BRACKET_FULL", "0") == "1"
BVALID = os.environ.get("R119_BVALID", "0") == "1"
# (119 v14) R119_YESNO_NATURAL=1: yes/no slots of mixed sessions take the next yes/no item in document order (the text's
#   own yes/no ratio, about 73% yes) instead of drawing yes and no 50/50.
# R119_YESNO_NOECHO=1: a yes/no passage starts after the first sentence of the answer's text (which restates the answer,
#   "they can eat walnuts!"), so the answer must be read from the rest of the passage.
YESNO_NATURAL = os.environ.get("R119_YESNO_NATURAL", "0") == "1"
YESNO_NOECHO = os.environ.get("R119_YESNO_NOECHO", "0") == "1"
# (119 v15, from the four-hour maxcore02 traces)
# R119_BRACKET_TRAIL=1: a bracket item's closers end with a space, so the last closer stays its own token (" }"); before a
#   newline the tokenizer merges it ("}\n\n" after a bare " "), which taught a bare space at the last closer (562 of the
#   701 four-hour bracket-closing errors).
# R119_BVALID_MID=1: one Invalid item in three swaps two brackets of different types anywhere in the sequence (both
#   closers or both openers; reordering of the text's own brackets), not only at the end, so a mismatch inside the
#   sequence is also Invalid.
# R119_ANS_CASE=1: each mixed session draws one answer style: lower case (yes/no and answers starting with a function
#   word written in lower case) or sentence case (Yes/No, function words capitalised); the session's earlier answers
#   show the style, so the model learns to follow the answers already in its context.
BRACKET_TRAIL = os.environ.get("R119_BRACKET_TRAIL", "0") == "1"
BVALID_MID = os.environ.get("R119_BVALID_MID", "0") == "1"
ANS_CASE = os.environ.get("R119_ANS_CASE", "0") in ("1", "2")
# (v17) R119_ANS_CASE=2: the style only lowers: answers copied from their passage keep the passage's case, a function
#   word is never capitalised, and only yes/no is written Yes/No in the sentence-case sessions (maxcore-04: capitalised
#   "The"/"A" broke 154 SQuAD answers whose passage has them in lower case).
ANS_CASE_LOWER_ONLY = os.environ.get("R119_ANS_CASE", "0") == "2"
# (v17) R119_BVALID_MULTI=K: each bracket sequence yields K Valid copies and K Invalid variants (different swaps or cuts
#   of its own brackets, by hash), K times the validity items (cs_algorithms Valid/Invalid still guessed at 30 min).
BVALID_MULTI = int(os.environ.get("R119_BVALID_MULTI", "1"))
# (v18) R119_BVALID_GARBLE=1: each bracket sequence also yields one garbled Invalid item made by reordering its own
#   brackets: one in three the whole sequence reversed (it then starts with a closer), otherwise a hash-shuffled order;
#   a shuffle that comes out balanced is dropped (filtering), so every garbled item is Invalid. The four-hour maxcore-04
#   traces: Valid/Invalid guessed by bias alone (sequences starting with a closer called Valid as often as balanced
#   ones), because the near-miss Invalid items (cut or swapped closers) never showed a garbled sequence.
BVALID_GARBLE = os.environ.get("R119_BVALID_GARBLE", "0") == "1"
# (v19) R119_BVALID_FORMS=1: a validity item takes its input label and its verdict marker by hash from generic
#   markers: "Sequence:" or "Input:" before the brackets, then "Output:", "Answer:", "Result:" on a new line or the
#   question "Balanced?" with the verdict after it. maxcore-05 probe: trained with the one Input:/Output: form, the
#   verdict under other markers ignored the sequence (sequences starting with a closer called Invalid no more often
#   than balanced ones), so the items tie the verdict to the brackets, not to one marker.
BVALID_FORMS = os.environ.get("R119_BVALID_FORMS", "0") == "1"
_BV_IN = ("Sequence:", "Input:")
_BV_OUT = ("Output:", "Answer:", "Result:", "Balanced?")
_FUNC_START = frozenset("the a an in on at by for from to of with his her their its he she they it because about after "
                        "before during over under into one two three some all my our your so that this these those "
                        "when since until as".split())
# (119 v16) R119_MINER_NICE=N: the forked far-end miner runs at nice N (scheduling only; the stream is unchanged).
# R119_QA2LONG_EXACT=1: qa2 answers of QA2LONG_MIN-QA2LONG_MAX words that are the passage's own span go to the mixed
#   kind "qa2longx" (longer copied answers; four-hour SQuAD answers of 6+ words were 15% right, often cut short).
MINER_NICE = int(os.environ.get("R119_MINER_NICE", "0"))
QA2LONG_EXACT = os.environ.get("R119_QA2LONG_EXACT", "0") == "1"
QA2LONG_MIN, QA2LONG_MAX = 5, 15
YESNO_MIN_PASSAGE = 150
ENTREC_EVERY, ENTREC_SENTS = 2, 6
# (119 lanes1, the collaborator’s order 2026-10-31, from the d22w and four-hour CORE traces: first-token format errors of the generation
# tasks.) Every switch below is probes-only and off by default; unset, the stream is spd3's bit for bit. Each one filters,
# masks, truncates, case-folds or reorders the shard text itself; labels stay the fixed generic Question:/Answer:/Input:/Output:.
# R119_ANS_SPAN=1: question-lane answers (shortqa, extqa, qa2, convqa) of at most QA2LONG_MAX words that start with an
#   article (the/a/an) or a sentence pronoun (_ANS_PRON, the words of _STARTWORD) are dropped (a filter). Shard Q/A answers
#   of 5-15 words start with a capitalised sentence word 33% of the time and with an article 20%; the span golds of the
#   generation tasks mostly start in lower case and rarely with an article or a pronoun (SQuAD: 10.6% of items wrong only at
#   the first token, mostly an article; CoQA: 8.8% of predictions start with He/The).
# R119_ANS_SPAN=2: instead of dropping, a leading article is masked (the answer becomes the rest of the document's own
#   answer) in a hash-chosen ANS_SPAN_MASK/256 of those items when the rest is still a whole-word span of the item's
#   passage (an item without a passage: when the rest has a word), so some article answers remain. Both modes drop
#   qa2longx answers that start with a pronoun. (Only R119_CLEAN's qa2 path is changed; every probe runs R119_CLEAN=1.)
# kind "convqa" (R119_TASKMIX_KINDS; lane "convqa" in R119_LANE_CAPS): a document with CONVQA_MIN or more labelled
#   question/answer pairs (_QA2_LABELLED) whose answers are at most CONVQA_WORDS words and either a whole-word span of the
#   text before its first question (the passage's own characters) or the document's own yes/no word: that text (its last
#   2 x TASKMIX_PASSAGE_CHARS characters, from a sentence start) as the passage, then up to CONVQA_MAX of those turns in
#   document order, each "Question: q" / "Answer: a" on its own lines (several turns about one passage: CoQA's shape).
#   Answers lose a trailing sentence stop (ANS_STOP's rule); a yes/no answer is the document's word alone (lower case with
#   R119_YESNO_LOWER). Reads kept and far-end documents, its own sessions of TASKMIX_PER_DOC items.
# R119_BRACKET_NEST=1: one bracket sequence in BRACKET_NEST_EVERY (hash of its first span) is built by nesting instead of
#   joining: each further span B of the document stream goes inside the sequence A at the end of A's deepest run of openers
#   (A[:k] + B + A[k:], balanced again; a span that would pass BRACKET_NEST_MAX brackets goes in as its longest balanced
#   part that fits, the rest masked), until a hash-chosen depth in BRACKET_NEST_DEPTH or BRACKET_NEST_SPANS spans; the usual cuts, FULL/TRAIL and validity items follow (Dyck inputs nest much deeper than
#   three joined document spans).
# R119_BVALID_MIX=1 (replaces R119_BVALID_MID's choice; with R119_BVALID): each bracket sequence gives its validity items
#   from a short balanced sub-sequence of its own brackets (at most 4, 10 or 20 by hash, BVALID_MIX_LENS: the longest run
#   of consecutive sibling groups that fits, at any nesting level), one Valid and one Invalid item of it (1:1). The
#   Invalid variant by hash: 35% rotated to start at one of its own closers, 45% two brackets of different types swapped,
#   10% one closer moved earlier, else two adjacent end closers reordered or the final run truncated; a moved closer
#   that comes out balanced falls back (a filter), so every Invalid item is unbalanced. The joined sequences are 18-240
#   brackets and every Invalid item was a near miss at the end; the cs_algorithms items are 2-20 brackets, a third of the
#   invalid ones starting with a closer.
# R119_REPEAT_WIDE=1: the repetition items repeat their phrase 2-11 times (fixed labels "Twice:" ... "Eleven times:")
#   instead of 2-4.
# R119_ANS_LOWERFIRST=1: a question-lane answer whose first word is capitalised only as a sentence start (the document has
#   the word in lower case and never capitalised after a lower-case word) is written with that word in lower case
#   (case-folding of the document's own word, as R119_YESNO_LOWER).
# R119_ANS_TRIM=1: a question-lane answer loses wrapping quotes or brackets and a leading bullet or dash (masking of the
#   document's characters), so its first token is a word, as in the golds.
# R119_ANS_STOP=1: an answer of at most QA2LONG_MAX words loses a trailing , ; : ! or a final full stop that ends a word
#   (not an abbreviation), so a copied span ends where its passage's words end and the item's end ("\n\n" or the next
#   document) follows the answer's last word.
ANS_SPAN = int(os.environ.get("R119_ANS_SPAN", "0") or "0")
if ANS_SPAN not in (0, 1, 2):
    raise ValueError(f"(lanes1) R119_ANS_SPAN must be 0, 1 or 2, not {ANS_SPAN}")
ANS_SPAN_MASK = int(os.environ.get("R119_ANS_SPAN_KEEP", "") or "192")   # (lanes3) R119_ANS_SPAN_KEEP, see below
BRACKET_NEST = os.environ.get("R119_BRACKET_NEST", "0") == "1"
BRACKET_NEST_EVERY, BRACKET_NEST_DEPTH, BRACKET_NEST_SPANS, BRACKET_NEST_MAX = 2, (8, 14), 8, 120
BVALID_MIX = os.environ.get("R119_BVALID_MIX", "0") == "1"
BVALID_MIX_LENS = (4, 10, 10, 10, 20, 20, 20, 20)
REPEAT_WIDE = os.environ.get("R119_REPEAT_WIDE", "0") == "1"
_REPEAT_WIDE_LABELS = {2: "Twice:", 3: "Three times:", 4: "Four times:", 5: "Five times:", 6: "Six times:",
                       7: "Seven times:", 8: "Eight times:", 9: "Nine times:", 10: "Ten times:", 11: "Eleven times:"}
ANS_LOWERFIRST = os.environ.get("R119_ANS_LOWERFIRST", "0") == "1"
ANS_TRIM = os.environ.get("R119_ANS_TRIM", "0") == "1"
ANS_STOP = os.environ.get("R119_ANS_STOP", "0") == "1"
ANS_PRE = ANS_TRIM or ANS_STOP
ANS_POST = bool(ANS_SPAN) or ANS_LOWERFIRST
CONVQA_MIN, CONVQA_MAX, CONVQA_WORDS = 3, int(os.environ.get("R119_CONVQA_MAX", "") or "8"), 5   # (lanes4) see below
# (119 lanes3, the collaborator’s order 2026-10-31, from the d22x traces: commonsense_qa picks a letter absent from the shots 0.83 of the
# time and scores 0 when the gold equals the last shot's letter, because the letter sessions' earlier letters came from
# shuffled A-D blocks with no repeats (the letter not used yet was the likely one); BoolQ the same from the balanced yes/no
# runs; CoQA lost 0.033 with R119_ANS_LOWERFIRST and the halved mixedqa dose; article golds of SQuAD/CoQA collapsed under
# ANS_SPAN=2's 75% mask; cs_algorithms' closer-start Invalid items fell from 175/199 to 132/199.) Probes-only, default off;
# unset, the stream is lanes12's bit for bit.
# R119_MC_LETTER_IID=1 (needs R119_MC_LETTERSESS=1): every gold letter of a letter session (the earlier ones and the last
#   alike) is drawn i.i.d. uniform over A-D, so letters repeat at the natural rate (consecutive equal 1 in 4) and the earlier
#   letters say nothing about the last one. Intake balancing (MC_LETTER_SLACK) is kept.
# R119_YESNO_SESS_IID=1 (needs R119_YESNO_SESS / _EXTRA or R119_SESSIONS): every answer of a yes/no session plan is drawn
#   i.i.d. with P(yes) = the yes share of the items that have reached the session pools so far, clamped to
#   [YESNO_IID_PMIN, YESNO_IID_PMAX] (0.5 until YESNO_IID_MIN_N items have arrived), instead of a balanced earlier run and
#   a 50/50 final answer: no balance completion, the final answer is independent of the earlier ones.
# R119_ANS_SPAN_KEEP=<0..255> (with R119_ANS_SPAN=2): the ANS_SPAN_MASK threshold (192 unset): a leading article is masked
#   when the item's hash byte is below it, so (256 - value)/256 of the eligible article answers keep their article.
# R119_BVALID_CLOSER=<fraction in [0, 1)> (needs R119_BVALID_MIX=1): the share of Invalid variants rotated to start at one
#   of their own closers (35% unset), drawn from its own hash; the other kinds share the rest in their old 9:2:2 ratio.
#   Also, one sequence in BVALID_CLOSER_SHORT_EVERY (variant 0, when its length cap is not already 4) adds one more pair of
#   its own brackets at most 4 long: a Valid item and an Invalid variant of it from the same mix (its own hash), 1:1, so
#   there are more 2-4-bracket closer-start Invalid items while neither the length nor "short and not closer-first" tells
#   the verdict (an always-rotated short Invalid made P(Valid | 2-4 brackets, no leading closer) 0.88 in the CPU test).
MC_LETTER_IID = os.environ.get("R119_MC_LETTER_IID", "0") == "1"
YESNO_SESS_IID = os.environ.get("R119_YESNO_SESS_IID", "0") == "1"
BVALID_CLOSER = float(os.environ["R119_BVALID_CLOSER"]) if os.environ.get("R119_BVALID_CLOSER", "") else None
YESNO_IID_PMIN, YESNO_IID_PMAX, YESNO_IID_MIN_N = 0.5, 0.62, 64
BVALID_CLOSER_SHORT_EVERY = 8
_YN_IID: dict = {"yes": 0, "no": 0}
if MC_LETTER_IID and not MC_LETTERSESS:
    raise ValueError("(lanes3) R119_MC_LETTER_IID=1 needs R119_MC_LETTERSESS=1")
if YESNO_SESS_IID and not (SESSIONS or YESNO_SESS_ON):
    raise ValueError("(lanes3) R119_YESNO_SESS_IID=1 needs R119_YESNO_SESS, R119_YESNO_SESS_EXTRA or R119_SESSIONS")
if not 0 <= ANS_SPAN_MASK <= 255:
    raise ValueError(f"(lanes3) R119_ANS_SPAN_KEEP must be in 0..255, not {ANS_SPAN_MASK}")
if os.environ.get("R119_ANS_SPAN_KEEP", "") and ANS_SPAN != 2:
    raise ValueError("(lanes3) R119_ANS_SPAN_KEEP needs R119_ANS_SPAN=2")
if BVALID_CLOSER is not None and not (BVALID_MIX and 0.0 <= BVALID_CLOSER < 1.0):
    raise ValueError(f"(lanes3) R119_BVALID_CLOSER needs R119_BVALID_MIX=1 and a fraction in [0, 1), not {BVALID_CLOSER}")
# (119 lanes4, the collaborator’s order 2026-10-31, from the four-hour d22x run: cs_algorithms' Valid/Invalid gap 0.31 at 30 min, 0.03
# at 4 h; CoQA 0.265 -> 0.06 after 3+ earlier turns.) Probes-only, default off; unset, the stream is lanes3's bit for bit.
# R119_BVALID_SEPARATE=<gap> (needs R119_BVALID; 1 means BVALID_SEPARATE_DEFAULT = 64; at least BRACKET_PER_DOC): a
#   sequence's Valid items go to the validity pool at once, its Invalid items (MIX variants, near misses, garbles) wait in
#   _BV_HOLD (first in, first out) and enter the pool only once `gap` more Valid items have entered after the sequence's
#   last Valid item (so at least gap + 1 pool items apart, about 2 x gap in steady state), so no document
#   (BRACKET_PER_DOC consecutive pool items) holds an item and its own rearranged sibling. Counting Valid items only keeps
#   the pool interleaved (about one Invalid released per Valid entered under MIX), with no runs of one verdict.
#   Lanes3 put both into one document: "same brackets as an earlier item, so the other verdict" needed no balance check
#   (P(opposite verdict | same bracket multiset as an earlier item of the document) 0.993 on the CPU). Counts are
#   unchanged (only the order), so Valid:Invalid per length stays what the other switches make it (1:1 under MIX); the
#   first `gap` pool items of a run are Valid only, and about `gap` Invalid items are still held at any time.
# R119_BVALID_GARBLE_MIX=1 (needs R119_BVALID_MIX=1 and R119_BVALID_GARBLE=1): the garbled Invalid item is a reordering of
#   the pair's own short sub-sequence (GARBLE's rule: one in three reversed, else hash-shuffled, a shuffle that comes out
#   balanced falls back to the MIX variant) and takes the place of the pair's MIX variant in one pair in
#   BVALID_GARBLE_MIX_EVERY (own hash), instead of one extra garble of the whole joined sequence (18-240 brackets): lanes3's
#   MIX + GARBLE made every item over 20 brackets Invalid and Valid:Invalid 1:1.8; with this, 1:1 in every length bucket.
# R119_CONVQA_MAX=<n> (CONVQA_MIN..CONVQA_MAX_LIMIT; 8 unset): the most turns of a convqa item (CoQA has 0-19 earlier
#   turns, mostly 5+).
BVALID_SEPARATE_DEFAULT, BVALID_GARBLE_MIX_EVERY, CONVQA_MAX_LIMIT = 64, 4, 16
BVALID_SEPARATE = int(os.environ.get("R119_BVALID_SEPARATE", "") or "0")
BVALID_SEPARATE = BVALID_SEPARATE_DEFAULT if BVALID_SEPARATE == 1 else BVALID_SEPARATE
BVALID_GARBLE_MIX = os.environ.get("R119_BVALID_GARBLE_MIX", "0") == "1"
_BV_HOLD: deque = deque()     # (lanes4) (release count, Invalid item) waiting for the pool
_BV_SEP: dict = {"v": 0}      # (lanes4) Valid items the validity pool has taken so far
if BVALID_SEPARATE and not (BVALID and BVALID_SEPARATE >= BRACKET_PER_DOC):
    raise ValueError(f"(lanes4) R119_BVALID_SEPARATE needs R119_BVALID=1 and a gap of at least {BRACKET_PER_DOC} (or 1)")
if BVALID_SEPARATE < 0:
    raise ValueError(f"(lanes4) R119_BVALID_SEPARATE must not be negative, not {BVALID_SEPARATE}")
if BVALID_GARBLE_MIX and not (BVALID and BVALID_MIX and BVALID_GARBLE):
    raise ValueError("(lanes4) R119_BVALID_GARBLE_MIX=1 needs R119_BVALID=1, R119_BVALID_MIX=1 and R119_BVALID_GARBLE=1")
if not CONVQA_MIN <= CONVQA_MAX <= CONVQA_MAX_LIMIT:
    raise ValueError(f"(lanes4) R119_CONVQA_MAX must be in {CONVQA_MIN}..{CONVQA_MAX_LIMIT}, not {CONVQA_MAX}")
_ANS_ART = frozenset(("the", "a", "an"))
_ANS_PRON = frozenset(("it", "they", "this", "these", "those", "he", "she", "we", "you", "its", "their", "there"))
_ANS_ABBR = frozenset("etc. inc. co. ltd. jr. sr. st. dr. mr. mrs. ms. vs. no. corp. bros. dept. univ. ft. mt.".split())
_ANS_WRAP = {'"': '"', "\u201c": "\u201d", "\u2018": "\u2019", "'": "'", "(": ")", "[": "]", "\u00ab": "\u00bb"}
_ANS_BULLET = re.compile(r"^(?:[-*\u2022\u2013\u2014]+|\d{1,2}[.)])\s+(?=\w)")
_BVALID_POOL: list = []
_RECENT_Q: deque = deque(maxlen=200000)
_RECENT_Q_SET: set = set()
_WEB = re.compile(r"(?i)view answer|show answer|hide answer|answer & explanation|discuss in forum|report error|write your answer"
                  r"|quick answer|click here|read more|&nbsp|&amp;|https?://|www\.")
_DUMP = re.compile(r"(?i)ground truth answers?|\bSTUDY\s+PLAY\b|flashcards|\bdataset\b|\bbenchmark\b|\bet al\.")
_ANS_JUNK = re.compile(r"(?i)^(write your answer|quick answer|see (the )?answer|answer\b|click|read more|\(?[A-E]\)?\.?$)")
_LABEL_IN = re.compile(r"(^|\s)(Question|Answer|Q|A)\s*:\s")
_OF_FOLLOWING = re.compile(r"(?i)\b(of|from) the following\b")
_OPTLINE = re.compile(r"\s\(?[B-E][.)]\s")
_STARTWORD = re.compile(r"^(The|It|They|A|An|This|These|Those|He|She|We|You|I|Its|Their|There)\b")
_MC_FIGURE = re.compile(r"(?i)\b(exhibit|figure|fig\.|diagram|graph|picture|image|shown|refer to the|following (code|output|excerpt"
                        r"|table|passage|data|graph)|match (list|the following|column)|statements? given above|assertion)\b")
_MC_ALLOPT = re.compile(r"(?i)\b(all|none|both|neither|any) of (the )?(above|these|those|them)\b|\b(both|either|neither|only) "
                        r"\(?[A-E]\)? (and|or|nor|&) \(?[A-E]\)?")
_ENT = re.compile(r"(?<=[a-z,;:] )((?:[A-Z][\w'\u2019-]*\s){0,3}[A-Z][\w'\u2019-]+)")
_ENT_STOP = frozenset(("The", "This", "That", "These", "Those", "However", "But", "And", "When", "While", "There", "Then"))
_FUNC = frozenset("""a an the and or but if then than that this these those with from into onto upon about above below of off on in at
by for to as is are was were be been being have has had do does did not no yes so such its it their they them he she his her him
we our you your i me my which who whom whose what when where why how all any each some more most other because very just also
only can could will would shall should may might must""".split())


_DUMP_KEYS = ("ground truth answer", "study", "flashcards", "dataset", "benchmark", "et al.")
_DUMP_LAST: list = [None, False]


def _dump(doc: str) -> bool:
    """(v16) The same answer as _DUMP.search(doc[:20000]), cheaper: once per document (the item kinds ask in turn) and only
    when a case-folded key word of the pattern occurs (every alternative needs one; no false negatives)."""
    if not CLEAN:
        return False
    if doc is _DUMP_LAST[0]:
        return _DUMP_LAST[1]
    head = doc[:20000]
    low = head.casefold()
    hit = any(k in low for k in _DUMP_KEYS) and bool(_DUMP.search(head))
    _DUMP_LAST[0], _DUMP_LAST[1] = doc, hit
    return hit


def _clean_qa(q: str, a: str, source: str = "") -> bool:
    """(119 v13) The reviews' answer filter for question lanes (True: keep)."""
    if not CLEAN:
        return True
    if _ANS_JUNK.search(a) or "?" in a or _LABEL_IN.search(a) or _WEB.search(q) or _WEB.search(a):
        return False
    if _OF_FOLLOWING.search(q) or (source and _OPTLINE.search(source)):
        return False
    qw, aw = q.lower().split()[:6], " ".join(a.lower().split()[:12])
    return not (len(qw) >= 4 and " ".join(qw) in aw)


def _exact_span(text: str, a: str):
    """(119 v13) The last whole-word, case-insensitive occurrence of a in text, with the text's own characters; or None."""
    found = None
    for m in re.finditer(r"(?<!\w)" + re.escape(" ".join(a.split())) + r"(?!\w)", text, re.I):
        found = m
    return text[found.start():found.end()] if found else None
_QA2_LABELLED = re.compile(r"(?m)^[ \t]*(?:Q|Question)[ \t]*[:.][ \t]*(?P<q>[^\n]{10,250}?\?)[ \t]*(?:\n[ \t]*)?"
                           r"(?:A|Answer)[ \t]*[:.][ \t]*(?P<a>[^\n]{1,800})")
_QA2_WH = re.compile(r"(?m)^[ \t]*(?P<q>(?:Who|What|When|Where|Which|Why|How)\b[^?\n]{10,250}\?)[ \t]*\n+[ \t]*"
                     r"(?P<a>[A-Z][^\n]{15,800})")


def _stat(key: str, n: float = 1) -> None:
    _RELAID_STATS[key] = _RELAID_STATS.get(key, 0) + n


def _whole_answer(text: str):
    """(119) The source's answer up to QA2_MAX_WORDS words, cut at its last sentence end; None if no clean end."""
    words = text.split()
    if len(words) <= QA2_MAX_WORDS and text.rstrip()[-1:] in ".!?":
        return " ".join(words)
    cut = " ".join(words[:QA2_MAX_WORDS])
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end < 10:
        return " ".join(words) if len(words) <= QA2_MAX_WORDS else None
    return cut[:end + 1]


def qa2_items(doc: str) -> list:
    """(119) Labelled and wh- question/answer pairs with the source's whole answer, with a passage only when the text before
    the question contains that answer. R119_CLEAN: labelled pairs only, the reviews' filters, whole-word exact spans, and
    short answers starting with a sentence word only when copied from the passage."""
    if "?" not in doc or _dump(doc):
        return []
    items, seen = [], set()
    for pattern in ((_QA2_LABELLED,) if CLEAN else (_QA2_LABELLED, _QA2_WH)):
        for m in pattern.finditer(doc):
            q, raw = m.group("q").strip(), m.group("a").strip()
            first = raw.split()[:1]   # (fix 2026-10-29: an answer of spaces only crashed the forked miner)
            if m.start() in seen or not first or first[0].strip(".,!;:").lower() in ("yes", "no"):   # left to the yes/no kind
                continue
            seen.add(m.start())
            a = _whole_answer(raw)
            if ANS_PRE and a:   # (lanes1) R119_ANS_TRIM / R119_ANS_STOP
                a = _ans_pre(a)
            if not a or len(a) < 2 or not _clean_qa(q, a, m.group(0)):
                continue
            before = doc[max(0, m.start() - QA2_EVIDENCE_CHARS):m.start()]
            flat = " ".join(before.split())
            if CLEAN:
                exact = _exact_span(flat, a) if not _LABEL_IN.search(flat) else None
                if exact is None and len(a.split()) <= 4 and _STARTWORD.search(a):
                    continue
                if ANS_POST:   # (lanes1) R119_ANS_SPAN / R119_ANS_LOWERFIRST on the answer as shown
                    shown = _ans_post(exact if exact is not None and EXTQA_EXACT else a,
                                      flat if exact is not None else None, q, doc)
                    if shown is None:
                        continue
                    items.append(("qa2", (f"{flat}\n" if exact is not None else "") + f"Question: {q}\nAnswer: {shown}"))
                    continue
                if exact is not None:
                    items.append(("qa2", f"{flat}\nQuestion: {q}\nAnswer: {exact if EXTQA_EXACT else a}"))
                else:
                    items.append(("qa2", f"Question: {q}\nAnswer: {a}"))
                continue
            if " ".join(a.lower().split()) in " ".join(before.lower().split()):
                if EXTQA_EXACT:   # (119) the passage's own occurrence of the answer, with its case: practise starting a copy
                    at = flat.lower().rfind(" ".join(a.lower().split()))
                    a = flat[at:at + len(" ".join(a.split()))] if at >= 0 else a
                items.append(("qa2", f"{flat}\nQuestion: {q}\nAnswer: {a}"))
            else:
                items.append(("qa2", f"Question: {q}\nAnswer: {a}"))
    return items


def _ans_start(a: str):
    """(lanes1) "art" when an answer starts with an article, "pron" with a sentence pronoun, else None."""
    w = a.split(" ", 1)[0].strip("\"'\u201c\u201d\u2018\u2019(),.;:!?")
    lw = w.lower()
    if lw in _ANS_ART:
        return "art"
    if w == "I" or lw in _ANS_PRON:
        return "pron"
    return None


def _ans_trim(a: str) -> str:
    """(lanes1) R119_ANS_TRIM: the answer without wrapping quotes/brackets or a leading bullet or dash."""
    a = _ANS_BULLET.sub("", a, count=1)
    close = _ANS_WRAP.get(a[:1])
    if close is not None:
        body = a[1:]
        end = body.rstrip(".,;:!?")
        if end.endswith(close) and close not in end[:-1] and a[:1] not in end[:-1]:
            a = end[:-1] + body[len(end):]
        elif close not in body and a[:1] not in body:
            a = body
    return a.strip()


def _ans_stop(a: str) -> str:
    """(lanes1) R119_ANS_STOP: a short answer without a trailing , ; : ! or a word-ending full stop."""
    words = a.split()
    if not words or len(words) > QA2LONG_MAX:
        return a
    last = words[-1]
    if last[-1:] in ",;:!" and len(a) > 1:
        return a[:-1].rstrip()
    if (last[-1:] == "." and len(last) > 2 and "." not in last[:-1] and last.lower() not in _ANS_ABBR
            and last[-2:-1].isalnum()):
        return a[:-1]
    return a


def _ans_pre(a: str) -> str:
    """(lanes1) R119_ANS_TRIM and R119_ANS_STOP, before the answer is matched against its passage."""
    if ANS_TRIM:
        a = _ans_trim(a)
    if ANS_STOP:
        a = _ans_stop(a)
    return a


def _ans_span(a: str, passage, key: str):
    """(lanes1) R119_ANS_SPAN: the answer to show (as is, or with its leading article masked) or None to drop the item."""
    if len(a.split()) > QA2LONG_MAX:
        return a
    start = _ans_start(a)
    if start is None:
        return a
    if ANS_SPAN == 1:
        _stat(f"ans_span_drop:{start}")
        return None
    if start == "pron":   # mode 2 keeps them (qa2longx drops them at routing)
        return a
    rest = a.split(" ", 1)[1].strip() if " " in a else ""
    if not rest or not rest[:1].isalnum() or (passage is not None and _exact_span(passage, rest) is None):
        return a
    if hashlib.blake2b(f"{key}\x00{a}".encode("utf-8"), digest_size=1, person=b"119ansspan").digest()[0] >= ANS_SPAN_MASK:
        _stat("ans_span_kept_article")
        return a
    _stat("ans_span_masked")
    return rest


def _ans_lowerfirst(a: str, doc: str) -> str:
    """(lanes1) R119_ANS_LOWERFIRST: the first word in lower case when the document capitalises it only at sentence starts."""
    w = a.split(" ", 1)[0]
    if len(w) < 2 or not w[0].isupper() or not w[1:].isalpha() or not w[1:].islower():
        return a
    low = w.lower()
    if not re.search(r"(?<![\w'])" + re.escape(low) + r"(?![\w'])", doc):
        return a
    if re.search(r"[a-z,;] " + re.escape(w) + r"(?![\w'])", doc):
        return a
    _stat("ans_lowerfirst")
    return low + a[len(w):]


def _ans_post(a: str, passage, key: str, doc: str):
    """(lanes1) R119_ANS_SPAN then R119_ANS_LOWERFIRST on the answer as it will be shown; None drops the item."""
    if ANS_SPAN:
        a = _ans_span(a, passage, key)
        if a is None:
            return None
    if ANS_LOWERFIRST:
        a = _ans_lowerfirst(a, doc)
    return a if len(a) >= 2 or a.isalnum() else None


def convqa_items(doc: str) -> list:
    """(lanes1) One passage and several of the document's own short-answer turns about it, in document order."""
    if "?" not in doc or "nswer" not in doc or _dump(doc):
        return []
    ms = list(_QA2_LABELLED.finditer(doc))
    if len(ms) < CONVQA_MIN:
        return []
    flat = " ".join(doc[:ms[0].start()].split())
    if len(flat) > 2 * TASKMIX_PASSAGE_CHARS:
        flat = flat[-2 * TASKMIX_PASSAGE_CHARS:]
        cut = re.search(r"[.!?][\"')\]]? (?=[A-Z\"'(])", flat[:TASKMIX_PASSAGE_CHARS // 2])
        flat = flat[cut.end():] if cut else flat[flat.find(" ") + 1:]
    if len(flat) < YESNO_MIN_PASSAGE or _LABEL_IN.search(flat) or _WEB.search(flat):
        return []
    turns, spans, seen = [], 0, set()
    for m in ms:
        q, words = _QLABEL.sub("", m.group("q").strip()), m.group("a").split()
        if not words or q.lower() in seen:
            continue
        seen.add(q.lower())
        first = words[0].strip(".,!;:")
        if first.lower() in ("yes", "no"):
            a = first.lower() if YESNO_LOWER else first
        else:
            a = _ans_stop(_ans_pre(" ".join(words)) if ANS_PRE else " ".join(words))
            if not a or len(a.split()) > CONVQA_WORDS or not _clean_qa(q, a, m.group(0)):
                continue
            exact = _exact_span(flat, a)
            if exact is None:
                continue
            a = _ans_post(exact, flat, q, doc) if ANS_POST else exact
            if a is None:
                continue
            spans += 1
        turns.append(f"Question: {q}\nAnswer: {a}")
    if len(turns) < CONVQA_MIN or not spans:
        return []
    _stat("convqa_turns", min(len(turns), CONVQA_MAX))
    return [("convqa", flat + "\n" + "\n".join(turns[:CONVQA_MAX]))]


def spanrec_items(doc: str) -> list:
    """(119) One masked-span reconstruction item of a kept document (one in SPANREC_EVERY, hash-selected)."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=8, person=b"119spanrec").digest()
    if h[0] % SPANREC_EVERY:
        return []
    words = doc.split()
    lo, hi = SPANREC_BUCKETS[h[1] % len(SPANREC_BUCKETS)]
    n = lo + h[2] % (hi - lo + 1)
    if len(words) < n + 40:
        return []
    i = 20 + h[3] * (len(words) - n - 40) // 256
    before, after = words[max(0, i - SPANREC_BEFORE):i], words[i + n:i + n + SPANREC_AFTER]
    return [("spanrec", f"Input: {' '.join(before)} ____ {' '.join(after)}\nOutput: {' '.join(words[i:i + n])}")]


def lastword_items(doc: str) -> list:
    """(119) One plain window of a kept document ending with a word it already used LASTWORD_GAP+ words earlier."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=2, person=b"119lastword").digest()
    if h[0] % LASTWORD_EVERY:
        return []
    words = doc.split()
    for end in range(len(words) - 1, 40, -1):
        target = words[end].rstrip(".,!?;:\"')")
        if not target.isalpha() or (len(target) < 4 and not target[:1].isupper()) or (CLEAN and target.lower() in _FUNC):
            continue
        start = max(0, end + 1 - LASTWORD_WORDS)
        earlier = [w.strip(".,!?;:\"'()") for w in words[start:end - LASTWORD_GAP]]
        if target in earlier and words[end - 1][-1:] not in ".!?":
            return [("lastword", " ".join(words[start:end]) + " " + target)]
    return []


def entrec_items(doc: str) -> list:
    """(119 v13) One entity-recurrence item of a kept document (one in ENTREC_EVERY, hash-selected)."""
    h = hashlib.blake2b(doc.encode("utf-8"), digest_size=2, person=b"119entrec").digest()
    if h[0] % ENTREC_EVERY or _dump(doc):
        return []
    sents = re.split(r"(?<=[.!?])\s+", doc)
    if len(sents) < 3:
        return []
    first: dict = {}
    for j, sent in enumerate(sents):
        for m in _ENT.finditer(sent):
            e = m.group(1).strip()
            if len(e) < 4 or e in _ENT_STOP or e.split()[0] in _ENT_STOP:
                continue
            if e in first and first[e] < j and 40 <= len(sent) <= 300 and not _LABEL_IN.search(sent):
                ctx = " ".join(" ".join(sents[max(0, j - ENTREC_SENTS):j]).split())[-TASKMIX_PASSAGE_CHARS:]
                if _exact_span(ctx, e) is not None and e in ctx and not _LABEL_IN.search(ctx):
                    masked = sent[:m.start(1)] + "____" + sent[m.end(1):]
                    return [("entrec", f"{ctx}\nQuestion: {' '.join(masked.split())}\nAnswer: {e}")]
            first.setdefault(e, j)
    return []


def _new_kept_kinds(doc: str) -> list:
    """(119) The overnight kinds of a kept document (none unless listed in R119_TASKMIX_KINDS)."""
    items = qa2_items(doc) if "qa2" in TASKMIX_KINDS else []
    items += lastword_items(doc) if "lastword" in TASKMIX_KINDS else []
    items += entrec_items(doc) if "entrec" in TASKMIX_KINDS else []
    return (items + (spanrec_items(doc) if "spanrec" in TASKMIX_KINDS else [])
            + (convqa_items(doc) if "convqa" in TASKMIX_KINDS else []))   # (lanes1)


def _new_extra_kinds(doc: str) -> list:
    """(119) The overnight kinds of a far-end / dropped document in the yes/no fraction."""
    items = copy_items(doc) if COPY_EXTRA and "copy" in TASKMIX_KINDS else []
    items += mcspan_items(doc) if "mcspan" in TASKMIX_KINDS else []   # (lanes2)
    items += causal_items(doc) if CAUSAL else []   # (lanes2)
    return (items + (qa2_items(doc) if "qa2" in TASKMIX_KINDS else [])
            + (convqa_items(doc) if "convqa" in TASKMIX_KINDS else []))   # (lanes1)


def _h8(text: str, person: bytes) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8, person=person).digest()


def _mcl_bundle(q: str, opts: list, gold: str):
    """(lanes2) ("mc:<gold>", the question's variants joined by \\x01, each "body\\x00option\\x00letter"), or None. A
    five-option question loses one hash-chosen wrong option; MC_ROTATE adds its one rotation, MC_ALLROT all n-1."""
    labels = [k.upper() for k, _ in opts]
    texts = [v for _, v in opts]
    if labels != list("ABCDE"[:len(labels)]) or gold not in labels or len(set(t.lower() for t in texts)) != len(texts):
        _stat("mcl_skip:labels")
        return None
    g = labels.index(gold)
    if len(texts) == 5:   # masking: one wrong option out, four remain (the layout's A-D)
        wrong = [i for i in range(5) if i != g]
        drop = wrong[_h8(q, b"119mcldrop")[0] % 4]
        texts = [t for i, t in enumerate(texts) if i != drop]
        g = g - (drop < g)
    n = len(texts)
    shifts = [0]
    if n >= 3 and not (CLEAN and any(_MC_ALLOPT.search(v) for v in texts)) and not any(map(_MCL_LETTERREF.search, texts)):
        if MC_ALLROT:
            shifts += list(range(1, n))
        elif MC_ROTATE:
            shifts.append(1 + hashlib.blake2b(q.encode("utf-8"), digest_size=1, person=b"119rotate").digest()[0] % (n - 1))
    out = []
    for r in shifts:
        rot = texts[r:] + texts[:r]
        body = f"Question: {q}\n" + "\n".join(f"{'ABCD'[i]}. {t}" for i, t in enumerate(rot))
        out.append(f"{body}\x00{texts[g]}\x00{'ABCD'[(g - r) % n]}")
    return f"mc:{'ABCD'[g]}", "\x01".join(out)


def _mcl_intake(lane: str, text: str) -> None:
    """(lanes2) A bundle's variants into the lane's per-letter pools, skipping letters MC_LETTER_SLACK ahead of the rarest."""
    st = _MCL_STATE
    counts = st["letters"].setdefault(lane, {})
    for var in text.split("\x01"):
        body, option, letter = var.split("\x00")
        if letter not in "ABCD":
            continue
        if counts.get(letter, 0) - min(counts.get(x, 0) for x in "ABCD") >= MC_LETTER_SLACK:
            _stat(f"mcl_slack:{lane}")
            continue
        counts[letter] = counts.get(letter, 0) + 1
        qkey = body.split("\n", 1)[0].lower()
        st["pools"].setdefault((lane, letter), deque(maxlen=MCL_POOL)).append((qkey, body, option))


def _mcl_plan(lane: str):
    """(lanes2) A session's gold letters (balanced over A-D, no two consecutive equal, then an independent uniform last
    letter) and its response form (True: the letter)."""
    rng = _session_rng("mcl:" + lane)
    k = rng.randint(MCL_MIN, MCL_MAX)
    if MC_LETTER_IID:   # (lanes3) every letter i.i.d. uniform: natural repeats, no information about the last
        return [rng.choice("ABCD") for _ in range(k)], rng.random() < 0.5
    seq: list = []
    while len(seq) < k - 1:
        perm = list("ABCD")
        rng.shuffle(perm)
        if seq and perm[0] == seq[-1]:
            perm = perm[1:] + perm[:1]
        seq += perm
    return seq[:k - 1] + [rng.choice("ABCD")], rng.random() < 0.5


def _mc_letter_sessions() -> list:
    """(lanes2) The letter sessions of each lane whose planned letters all have a fitting item waiting."""
    st, out = _MCL_STATE, []
    for lane in ("mc", "mcspan"):
        while True:
            if lane not in st["plan"]:
                st["plan"][lane] = _mcl_plan(lane)
            seq, letter_form = st["plan"][lane]
            taken: dict = {}
            used: set = set()
            group = []
            for letter in seq:
                pool = st["pools"].get((lane, letter), ())
                got = None
                for i, (qkey, body, option) in enumerate(pool):
                    if i >= MCL_SCAN:
                        break
                    if qkey not in used and i not in taken.get(letter, ()):
                        got = i
                        break
                if got is None:
                    break
                taken.setdefault(letter, set()).add(got)
                qkey, body, option = pool[got]
                used.add(qkey)
                group.append(f"{body}\nAnswer: {letter if letter_form else option}")
            if len(group) < len(seq):
                break
            doc = "\n\n".join(group)
            cap = LANE_CAPS.get(lane)
            if cap is not None and _mcl_chars(lane) + len(doc) > cap * _SESSION_STATE["kept_chars"]:
                _stat(f"cap_wait:{lane}")
                break
            for letter, idx in taken.items():
                pool = st["pools"][(lane, letter)]
                for i in sorted(idx, reverse=True):
                    del pool[i]
            del st["plan"][lane]
            if _lane_ok(lane, doc):
                out.append(doc)
    return out


def _mcl_chars(lane: str) -> int:
    return _SESSION_STATE["chars"].get(lane, 0)


def _yesno_sess_pick(text: str) -> bool:
    """(lanes2) The hash-selected R119_YESNO_SESS fraction of yes/no items."""
    return int.from_bytes(_h8(text, b"119ynsess")[:4], "little") < YESNO_SESS * 4294967296.0


def _yesno_sess_extra(doc: str) -> list:
    """(lanes2) R119_YESNO_SESS_EXTRA: yes/no items of a far-end document outside the yes/no fraction, for the sessions."""
    return [("yesno:sess", text) for _, text in yesno_items(doc)] if YESNO_SESS_EXTRA and "yesno" in TASKMIX_KINDS else []


def _mcs_spans(sent: str, lower: set) -> list:
    """(lanes2) (type, span, start) of a sentence's name, number-with-unit and noun-after-"the" spans; lower: the
    document's lower-case words."""
    out = []
    for m in _MCS_NAME.finditer(sent):
        e = m.group(1)
        if (len(e) < 3 or e.endswith(("'s", "\u2019s")) or any(c.isdigit() for c in e)
                or any(w in _ENT_STOP or w.lower() in _FUNC or w.lower() in _MCS_CAL or w.lower() in lower for w in e.split())):
            continue
        out.append((f"name{len(e.split())}", e, m.start(1)))
    for m in _MCS_NUM.finditer(sent):
        unit = m.group(2).lower()
        unit = unit[:-1] if unit.endswith("s") and len(unit) > 3 else unit
        out.append(("num:" + unit, m.group(0), m.start()))
    for m in _MCS_THE.finditer(sent):
        w = m.group(1)
        if w in _FUNC or w in _MCS_THE_STOP or w.endswith("ly"):
            continue
        out.append(("the", w, m.start(1)))
    return out


def mcspan_items(doc: str) -> list:
    """(lanes2) One same-document-distractor multiple-choice item of a far-end document (one in MCSPAN_EVERY), as a
    letter-session bundle: kind "mcspan:<type>"."""
    h = _h8(doc, b"119mcspan")
    if h[0] % MCSPAN_EVERY or _dump(doc) or "\x00" in doc or "\x01" in doc or _LABEL_IN.search(doc[:MCSPAN_DOC_CHARS]):
        return []
    sents = [" ".join(x.split()) for x in re.split(r"(?<=[.!?])\s+", doc[:MCSPAN_DOC_CHARS])]
    sents = [x for x in sents if x]
    if len(sents) < 4:
        return []
    lower = set(re.findall(r"\b[a-z][a-z'-]+", doc[:MCSPAN_DOC_CHARS]))
    spans = [_mcs_spans(x, lower) for x in sents]
    clean = [40 <= len(x) <= 300 and not _WEB.search(x) and not _MCS_MARKUP.search(x) for x in sents]
    by_type: dict = {}
    for j, sp in enumerate(spans):
        for typ, span, _ in sp if clean[j] else ():   # distractors only from the document's clean sentences
            by_type.setdefault(typ, {}).setdefault(span, j)
    if not any(len(v) >= 4 for v in by_type.values()):
        return []
    start = 1 + h[1] * (len(sents) - 1) // 256
    for jj in range(len(sents) - 1):
        j = 1 + (start - 1 + jj) % (len(sents) - 1)
        sent = sents[j]
        if not clean[j]:
            continue
        hs = _h8(sent, b"119mcspanpos")
        cands = sorted(spans[j], key=lambda t: _h8(sent + "\x00" + t[1], b"119mcspanpick"))
        for typ, gold, at in cands:
            if sent.count(gold) != 1 or len(by_type[typ]) < 4:
                continue
            low = gold.lower()
            pool = [x for x in by_type[typ] if x not in sent and x.lower() != low and low not in x.lower()
                    and x.lower() not in low]
            pool = sorted(pool, key=lambda x: _h8(sent + "\x00" + x, b"119mcspandis"))
            dis: list = []
            for x in pool:
                if all(x.lower() != y.lower() for y in dis):
                    dis.append(x)
                if len(dis) == 3:
                    break
            if len(dis) < 3:
                continue
            c = 1 + hs[1] % 3
            ctx = sents[max(0, j - c):j]
            while ctx and len(" ".join(ctx)) > MCSPAN_CTX_CHARS:
                ctx = ctx[1:]
            if not ctx or _WEB.search(" ".join(ctx)):
                continue
            pos = hs[0] % 4
            opts = dis[:pos] + [gold] + dis[pos:]
            masked = sent[:at] + "____" + sent[at + len(gold):]
            body = f"Question: {' '.join(ctx)} {masked}\n" + "\n".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(opts))
            return [(f"mcspan:{typ.split(':')[0].rstrip('123')}", f"{body}\x00{gold}\x00{'ABCD'[pos]}")]
    return []


def causal_items(doc: str) -> list:
    """(lanes2) A far-end document's own cause/effect sentences (one document in CAUSAL_EVERY), as standalone items."""
    h = _h8(doc, b"119causal")
    if h[0] % CAUSAL_EVERY or _dump(doc) or not (", so " in doc or "because" in doc or "therefore" in doc):
        return []
    items = []
    for sent in re.split(r"(?<=[.!?])\s+", doc[:MCSPAN_DOC_CHARS]):
        sent = " ".join(sent.split())
        if (40 <= len(sent) <= 250 and sent[:1].isupper() and sent[-1:] in ".!" and _CAUSAL.search(sent)
                and not _LABEL_IN.search(sent) and not _WEB.search(sent)):
            items.append(("causal", sent))
            if len(items) == CAUSAL_PER_DOC:
                break
    return items


def _session_rng(base: str) -> random.Random:
    n = _SESSION_STATE["n"].get(base, 0)
    _SESSION_STATE["n"][base] = n + 1
    seed = hashlib.blake2b(f"{base}:{n}".encode(), digest_size=8, person=b"119session").digest()
    return random.Random(int.from_bytes(seed, "little"))


def _lane_ok(base: str, doc: str) -> bool:
    st = _SESSION_STATE
    cap = LANE_CAPS.get(base)
    if cap is not None and st["chars"].get(base, 0) + len(doc) > cap * st["kept_chars"]:
        _stat(f"capped_docs:{base}")
        return False
    st["chars"][base] = st["chars"].get(base, 0) + len(doc)
    st["kinds"].append(base)
    return True


def _mc_item(text: str, letter: str):
    """(119) A keyed item in one of its two response forms, or None when its letter is over-represented."""
    counts = _SESSION_STATE["letters"]
    if letter in "ABCD" and counts.get(letter, 0) - min(counts.get(x, 0) for x in "ABCD") >= MC_LETTER_SLACK:
        return None
    counts[letter] = counts.get(letter, 0) + 1
    body, option = text.split("\x00")
    letter_form = hashlib.blake2b(body.encode("utf-8"), digest_size=1, person=b"119mcform").digest()[0] % 2
    return f"{body}\nAnswer: {letter if letter_form else option}"


def _yesno_iid_p() -> float:
    """(lanes3) R119_YESNO_SESS_IID: P(yes) of a session's answers, the yes share of the items that reached the session
    pools, clamped to [YESNO_IID_PMIN, YESNO_IID_PMAX]."""
    n = _YN_IID["yes"] + _YN_IID["no"]
    p = _YN_IID["yes"] / n if n >= YESNO_IID_MIN_N else 0.5
    return min(YESNO_IID_PMAX, max(YESNO_IID_PMIN, p))


def _session_documents(items: list, pools: dict, kept_chars: int) -> list:
    """(119) Sessions of each kind (fixed size, or variable and shuffled with R119_SESSIONS), balanced yes/no sessions, the
    multiple-choice response forms and the lane caps."""
    st = _SESSION_STATE
    st["kept_chars"] += kept_chars
    for kind, text in items:
        base, _, letter = kind.partition(":")
        if CLEAN and "\nQuestion: " in text or (CLEAN and text.startswith("Question: ")):   # (119 v13) repeated questions
            qkey = text.split("Question: ", 1)[1].split("\n", 1)[0].strip().lower()
            if base == "convqa":   # (lanes1)
                qkey = "\x01convqa:" + qkey
            if qkey in _RECENT_Q_SET:
                _stat("dup_questions")
                continue
            if len(_RECENT_Q) == _RECENT_Q.maxlen:
                _RECENT_Q_SET.discard(_RECENT_Q[0])
            _RECENT_Q.append(qkey)
            _RECENT_Q_SET.add(qkey)
        if MC_LETTERSESS and base in ("mc", "mcspan"):   # (lanes2) into the letter sessions' pools
            _mcl_intake(base, text)
            continue
        if base == "mc" and letter:
            text = _mc_item(text, letter)
            if text is None:
                continue
        if base == "qa2" and ("qa2short" in MIXED or "qa2long" in MIXED):   # (119) by the answer's length
            base = "qa2short" if len(text.rsplit("\nAnswer: ", 1)[-1].split()) <= 4 else "qa2long"
            if (QA2LONG_EXACT and base == "qa2long" and not text.startswith("Question: ")
                    and len(text.rsplit("\nAnswer: ", 1)[-1].split()) <= QA2LONG_MAX):   # (v16) a copied long span
                base = "qa2longx"
            if ANS_SPAN and base == "qa2longx" and _ans_start(text.rsplit("\nAnswer: ", 1)[-1]) == "pron":   # (lanes1)
                _stat("ans_span_drop:qa2longx")
                continue
        if YESNO_SESS_ON and base == "yesno" and (letter == "sess" or _yesno_sess_pick(text)):   # (lanes2) balanced
            label = "yes" if text.rsplit("\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else "no"
            if YESNO_SESS_IID:   # (lanes3) the natural supply of the session items
                _YN_IID[label] += 1
            pools.setdefault("yesno:" + label, deque(maxlen=4096)).append(text)
            continue
        if base in MIXED:   # (119) into the mixed-session pools
            if base == "yesno" and not YESNO_NATURAL:
                base += ":yes" if text.rsplit("\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else ":no"
            pools.setdefault("mixed:" + base, deque(maxlen=4096)).append(text)
            continue
        if base == "yesno" and SESSIONS:
            label = "yes" if text.rsplit("\nAnswer: ", 1)[-1].strip().lower().startswith("yes") else "no"
            if YESNO_SESS_IID:   # (lanes3) the natural supply of the session items
                _YN_IID[label] += 1
            pools.setdefault("yesno:" + label, deque(maxlen=4096)).append(text)
            continue
        pools.setdefault(base, []).append(text)
    out = []
    if MIXED:
        out += _mixed_sessions(pools)
    for base in sorted(b for b in pools if not b.startswith(("yesno:", "mixed:"))):
        pool = pools[base]
        while True:
            if base not in st["k"]:   # the next session's generator and size, drawn once per session
                rng = _session_rng(base)
                st["k"][base] = (rng, rng.randint(SESSION_MIN, TASKMIX_PER_DOC) if SESSIONS else TASKMIX_PER_DOC)
            rng, k = st["k"][base]
            if len(pool) < k:
                break
            group = pool[:k]
            del pool[:k]
            del st["k"][base]
            if SESSIONS:
                rng.shuffle(group)
            doc = "\n\n".join(group)
            if _lane_ok(base, doc):
                out.append(doc)
    if MC_LETTERSESS:   # (lanes2)
        out += _mc_letter_sessions()
    if SESSIONS or YESNO_SESS_ON:   # (lanes2: also for R119_YESNO_SESS / _EXTRA)
        yes, no = pools.setdefault("yesno:yes", deque(maxlen=4096)), pools.setdefault("yesno:no", deque(maxlen=4096))
        while True:
            if st["plan"] is None:
                rng = _session_rng("yesno")
                k = (rng.randint(YESNO_SESS_MIN, YESNO_SESS_MAX) if YESNO_SESS_ON   # (lanes2)
                     else rng.randint(SESSION_MIN, TASKMIX_PER_DOC))
                if YESNO_SESS_IID:   # (lanes3) i.i.d. answers at the supply's yes share (clamped), no balance completion
                    p = _yesno_iid_p()
                    st["plan"] = ["yes" if rng.random() < p else "no" for _ in range(k)]
                else:
                    first = rng.choice(("yes", "no"))
                    prev = [first if i % 2 == 0 else ("no" if first == "yes" else "yes") for i in range(k - 1)]
                    rng.shuffle(prev)
                    st["plan"] = prev + [rng.choice(("yes", "no"))]
            plan = st["plan"]
            if len(yes) < plan.count("yes") or len(no) < plan.count("no"):
                break
            st["plan"] = None
            doc = "\n\n".join((yes if label == "yes" else no).popleft() for label in plan)
            if _lane_ok("yesno", doc):
                out.append(doc)
    return out


def _answer_case(text: str, lower: bool) -> str:
    """(119 v15) The item with its answer's first word in the session's style (yes/no, or a function word)."""
    pre, sep, ans = text.rpartition("\nAnswer: ")
    first = ans.split(" ", 1)[0]
    if not sep or not first:
        return text
    if first.lower() in ("yes", "no"):
        new = first.lower() if lower else first.capitalize()
    elif ANS_CASE_LOWER_ONLY and (not lower or not text.startswith("Question: ")):   # (v17) copied spans keep their case
        return text
    elif first.strip(",.;:").lower() in _FUNC_START and first[:1].isalpha():
        new = first[:1].lower() + first[1:] if lower else first[:1].upper() + first[1:]
    else:
        return text
    return pre + sep + new + ans[len(first):]


def _mixed_sessions(pools: dict) -> list:
    """(119) Mixed question sessions. Each session's slots are drawn by weight over all mixed kinds (yes/no slots 50/50 yes or
    no) and the session forms only when every drawn kind has an item waiting and the mixedqa cap leaves room, so the weights
    hold and scarce items are not spent on sessions the cap would discard."""
    st, out = _SESSION_STATE, []
    kinds = sorted(MIXED)
    while True:
        if st["mixed"] is None:
            rng = _session_rng("mixed")
            k = rng.randint(max(SESSION_MIN, 4), TASKMIX_PER_DOC)
            plan = []
            for _ in range(k):
                kind = rng.choices(kinds, [MIXED[x] for x in kinds])[0]
                plan.append("yesno:" + rng.choice(("yes", "no")) if kind == "yesno" and not YESNO_NATURAL else kind)
            st["mixed"] = (rng, plan)
        rng, plan = st["mixed"]
        need: dict = {}
        for kind in plan:
            need[kind] = need.get(kind, 0) + 1
        if any(len(pools.get("mixed:" + kind, ())) < n for kind, n in need.items()):
            break
        nxt = {kind: 0 for kind in need}
        group = []
        for kind in plan:
            group.append(pools["mixed:" + kind][nxt[kind]])
            nxt[kind] += 1
        if ANS_CASE:   # (119 v15) one answer style per session
            lower = rng.random() < 0.5
            group = [_answer_case(text, lower) for text in group]
        doc = "\n\n".join(group)
        cap = LANE_CAPS.get("mixedqa")
        if cap is not None and st["chars"].get("mixedqa", 0) + len(doc) > cap * st["kept_chars"]:
            _stat("cap_wait:mixedqa")
            break
        for kind, n in need.items():
            for _ in range(n):
                pools["mixed:" + kind].popleft()
        st["mixed"] = None
        if _lane_ok("mixedqa", doc):
            out.append(doc)
    return out


def _mine_extra(doc: str):
    """(119) One far-end document's bracket spans and task items, as the in-thread miner computed them."""
    spans = bracket_spans(_BRACKET_CHARS.sub("", doc)) if SELECT_BRACKET_ALL else []
    return spans, (_dropped_taskmix(doc) if TASKMIX else [])


def _extra_miner(rank: int, world_size: int, out, parent: int) -> None:
    """(119) Forked child: mines the far-end documents in order and hands them over in blocks; exits with its parent.
    (v13) SIGTERM back to default and the queue's feeder never joined at exit, so a parent's exit cannot hang on it."""
    for fd in os.listdir("/proc/self/fd"):   # never hold the parent's Neuron device handles
        try:
            if os.readlink(f"/proc/self/fd/{fd}").startswith("/dev/neuron"):
                os.close(int(fd))
        except OSError:
            pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    out.cancel_join_thread()
    if MINER_NICE:   # (v16) the miner yields CPU to the training processes; the stream is unchanged
        os.nice(MINER_NICE)
    mined = map(_mine_extra, _extra_documents(rank, world_size))
    while True:
        block = [next(mined) for _ in range(_EXTRA_BLOCK)]
        while True:
            if os.getppid() != parent:
                os._exit(0)
            try:
                out.put(block, timeout=20)
                break
            except queue.Full:
                continue


def _mined_in_process(rank: int, world_size: int):
    """(119) The far-end miner's per-document results, in order, from a forked child process. (v13) Polls in short waits and
    fails at once if the child has died, instead of waiting 900 s."""
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    out = ctx.Queue(maxsize=_EXTRA_QUEUE)
    proc = ctx.Process(target=_extra_miner, args=(rank, world_size, out, os.getpid()), daemon=True)
    proc.start()
    while True:
        t0 = time.time()
        while True:
            try:
                block = out.get(timeout=5)
                break
            except queue.Empty:
                if not proc.is_alive():
                    raise RuntimeError(f"far-end miner died (exit code {proc.exitcode})") from None
                if time.time() - t0 > 900:
                    raise RuntimeError("far-end miner produced nothing for 900 s") from None
        _stat("miner_wait_s", time.time() - t0)
        yield from block


def _fit_pieces(tokenizer, bos, lane: str, doc: str, ids: list, splittable: bool) -> list:
    """(119) A layout document as pieces of at most INTACT_BUDGET tokens, split only at item boundaries."""
    if len(ids) <= INTACT_BUDGET:
        return [ids]
    if not splittable:
        _stat(f"dropped_docs:{lane}")
        return []
    _stat(f"split_docs:{lane}")
    items = doc.split("\n\n")
    groups, cur, size = [], [], 1
    for item, n in zip(items, map(len, tokenizer.encode(items))):
        if n + 9 > INTACT_BUDGET:
            _stat(f"dropped_items:{lane}")
            continue
        if cur and size + n + 4 > INTACT_BUDGET - 8:
            groups.append(cur)
            cur, size = [], 1
        cur.append(item)
        size += n + 4
    if cur:
        groups.append(cur)
    pieces = []
    for piece in tokenizer.encode(["\n\n".join(g) for g in groups], prepend=bos):
        if len(piece) <= INTACT_BUDGET:
            pieces.append(piece)
        else:
            _stat(f"dropped_items:{lane}", 1)
    return pieces


def _intact_rows(batches, tokenizer, bos, batch_size, seq_len, tokenizer_threads, rank):
    """(119) The contiguous-stream packer with the re-laid documents kept whole at the start of rows (R119_INTACT=1).

    Ordinary documents (the kept documents and their delayed textbook and Q&A repeats) form the token stream exactly as in
    _stream_rows; re-laid documents wait in a queue and open the next rows, at most INTACT_BUDGET tokens per row; the row
    is filled from the stream, which keeps its one-token overlap between consecutive rows."""
    row_capacity = seq_len + 1
    epoch = 0
    stream: list = []
    heads: deque = deque()     # (lane, token ids) whole re-laid pieces waiting for a row start
    repeats: deque = deque()   # (release batch index, lane, documents)
    batch_index = rows = 0
    bracket_pool: list = []
    repeat_pool: list = []
    taskmix_pools: dict = {}
    while True:
        row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
        for row_idx in range(batch_size):
            head: list = []
            while heads and len(head) + len(heads[0][1]) <= INTACT_BUDGET:
                lane, ids = heads.popleft()
                head += ids
                _stat(f"tokens:{lane}", len(ids))
            need = row_capacity - len(head)
            while len(stream) < need:
                docs, epoch = next(batches)
                raw = docs
                docs, edu = _select_documents(docs)
                _SESSION_STATE["kinds"].clear()
                taskmix = taskmix_documents(docs, taskmix_pools) if TASKMIX else []
                kinds = list(_SESSION_STATE["kinds"]) if len(_SESSION_STATE["kinds"]) == len(taskmix) else ["task"] * len(taskmix)
                batch_index += 1
                layout = []   # (lane, document, splittable)
                if edu:
                    repeats.append((batch_index + SELECT_EDU_DELAY, "ordinary", edu))
                if BRACKETS:
                    spans = [sp for doc in raw for sp in bracket_spans(doc)]
                    if _DROPPED_SPANS:
                        spans += _DROPPED_SPANS
                        _DROPPED_SPANS.clear()
                    bracket_pool.extend(bracket_pairs(spans))
                    while BVALID and len(_BVALID_POOL) >= BRACKET_PER_DOC:   # (119 v13) validity items, hash-shuffled
                        part = _BVALID_POOL[:BRACKET_PER_DOC]
                        del _BVALID_POOL[:BRACKET_PER_DOC]
                        random.Random(hashlib.blake2b("".join(part).encode(), digest_size=8).digest()).shuffle(part)
                        layout.append(("bvalid", "\n\n".join(part), True))
                    while len(bracket_pool) >= BRACKET_PER_DOC:
                        doc = "\n\n".join(bracket_pool[:BRACKET_PER_DOC])
                        del bracket_pool[:BRACKET_PER_DOC]
                        layout.append(("bracket", doc, True))
                        for r in range(1, BRACKET_REPEATS):
                            repeats.append((batch_index + r * BRACKET_DELAY, "bracket", [doc]))
                if QA_REPEAT:
                    qa = [d for d in docs if _QA_Q.search(d) and _QA_A.search(d)]
                    if qa:
                        repeats.append((batch_index + QA_DELAY, "ordinary", qa))
                repeats = deque(sorted(repeats, key=lambda item: item[0]))
                if RELAY:
                    layout += [("recall", d, False) for d in map(recall_document, docs) if d is not None]
                    repeat_pool.extend(it for it in map(repeat_item, docs) if it is not None)
                    while len(repeat_pool) >= REPEAT_PER_DOC:
                        layout.append(("repetition", "\n\n".join(repeat_pool[:REPEAT_PER_DOC]), True))
                        del repeat_pool[:REPEAT_PER_DOC]
                layout += [(k, d, True) for k, d in zip(kinds, taskmix)]
                ordinary = list(docs)
                while repeats and repeats[0][0] <= batch_index:
                    _, lane, ds = repeats.popleft()
                    if lane == "ordinary":
                        ordinary += ds
                    else:
                        layout += [(lane, d, True) for d in ds]
                if ordinary:
                    for tokens in tokenizer.encode(ordinary, prepend=bos, num_threads=tokenizer_threads):
                        stream.extend(tokens)
                if layout:
                    for (lane, doc, splittable), ids in zip(layout, tokenizer.encode([d for _, d, _ in layout], prepend=bos,
                                                                                     num_threads=tokenizer_threads)):
                        heads.extend((lane, piece) for piece in _fit_pieces(tokenizer, bos, lane, doc, ids, splittable))
            row_buffer[row_idx] = torch.tensor(head + stream[:need], dtype=torch.long)
            _stat("tokens:ordinary", need - 1)
            del stream[:need - 1]
            rows += 1
            if rank == 0 and rows % RELAID_LOG_EVERY == 0:
                total = sum(v for k, v in _RELAID_STATS.items() if k.startswith("tokens:"))
                shares = ", ".join(f"{k[7:]} {v / total * 100:.2f}%" for k, v in sorted(_RELAID_STATS.items())
                                   if k.startswith("tokens:"))
                other = ", ".join(f"{k} {v:.0f}" for k, v in sorted(_RELAID_STATS.items()) if not k.startswith("tokens:"))
                print(f"relaid exposure rows {rows}: {shares} | queue {len(heads)} | {other}", flush=True)
        inputs = row_buffer[:, :-1].to(dtype=torch.int32).contiguous()
        yield (inputs, row_buffer[:, 1:].to(dtype=torch.int32).contiguous(), epoch,
               (_compact_ids(inputs), _ngram_compact_ids(inputs)))


def _selected_document_batches(rank, world_size, tokenizer_batch_size):
    """(119) prepare's per-rank document stream restricted to the documents selected in SELECT_MASK."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from prepare import _paths_for_split

    mask = np.load(SELECT_MASK, mmap_mode="r")
    groups, start = [], 0
    for path in _paths_for_split("train"):
        meta = pq.ParquetFile(path).metadata
        for rg_idx in range(meta.num_row_groups):
            rows = meta.row_group(rg_idx).num_rows
            groups.append((path, rg_idx, start, rows))
            start += rows
    if start != mask.shape[0]:
        raise RuntimeError(f"selection mask has {mask.shape[0]} entries for {start} training documents")
    groups = groups[rank::world_size]
    epoch, pending = 0, []
    while True:
        epoch += 1
        for path, rg_idx, first, rows in groups:
            text = None
            if not SELECT_MASK_FROM <= _SELECT_STATE["progress"] < SELECT_MASK_UNTIL:
                text = pq.ParquetFile(path).read_row_group(rg_idx, columns=["text"]).column("text")
                pending.extend(text.to_pylist())
            else:
                sel = np.asarray(mask[first:first + rows], dtype=bool)
                keep = np.flatnonzero(sel)
                if keep.size == 0 and not (SELECT_BRACKET_ALL or TASKMIX):
                    continue
                text = pq.ParquetFile(path).read_row_group(rg_idx, columns=["text"]).column("text")
                pending.extend(text.take(pa.array(keep)).to_pylist())
                if SELECT_BRACKET_ALL or TASKMIX:
                    for doc in text.take(pa.array(np.flatnonzero(~sel))).to_pylist():
                        if SELECT_BRACKET_ALL:
                            _DROPPED_SPANS.extend(bracket_spans(_BRACKET_CHARS.sub("", doc)))
                        if TASKMIX:
                            _DROPPED_ITEMS.extend(_dropped_taskmix(doc))
            while len(pending) >= tokenizer_batch_size:
                yield pending[:tokenizer_batch_size], epoch
                del pending[:tokenizer_batch_size]


# (119, the collaborator’s order 2026-10-28: the submission without AutoData's feature bank, which AWS does not allow) R119_RELAID_EXTRA
# =K: with no selection mask, the bracket and task layouts still draw on K more documents of the permitted shards for every
# document of prepare's stream, as they drew on the documents the selection dropped (16.7 per kept document at its 5.6%
# keep rate). They come from a second per-rank reader over prepare's row groups from the far end of the list (last first,
# rank-strided): a four-hour run reads ~31M stream documents from the front and, at K = 16, ~496M of these from the back,
# so the two never meet (AWS 2026-10-28: re-laid examples may come from any permitted shard, including text the stream
# does not otherwise read). These documents feed only the layouts' pools (bracket spans when SELECT_BRACKET_ALL, yes/no and
# multiple-choice items when TASKMIX); they never enter the stream. Default 0: off.
RELAID_EXTRA = int(os.environ.get("R119_RELAID_EXTRA", "0"))


def _extra_documents(rank, world_size):
    """(119) Endless documents of the permitted shards, from the far end of prepare's row groups (last first, rank-strided)."""
    import pyarrow.parquet as pq
    from prepare import _paths_for_split

    groups = [(path, rg_idx) for path in _paths_for_split("train")
              for rg_idx in range(pq.ParquetFile(path).metadata.num_row_groups)][::-1][rank::world_size]
    while True:
        for path, rg_idx in groups:
            yield from pq.ParquetFile(path).read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()


def _with_relaid_extra(batches, rank, world_size):
    """(119) prepare's batches unchanged; RELAID_EXTRA documents of the far-end reader per stream document go to the
    layouts' pools before each batch is released."""
    if RELAID_EXTRA_PROC:   # (119, overnight) the same per-document results, mined in a forked process
        mined = _mined_in_process(rank, world_size)
    else:
        mined = map(_mine_extra, _extra_documents(rank, world_size))
    for docs, epoch in batches:
        for _ in range(RELAID_EXTRA * len(docs)):
            spans, items = next(mined)
            _DROPPED_SPANS.extend(spans)
            _DROPPED_ITEMS.extend(items)
        yield docs, epoch


def _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size):
    """CPU side of the contiguous-stream packer: yields (inputs, targets, epoch) int32 CPU batches.

    Documents, their per-rank row-group sharding, their order, the tokenizer and the BOS
    prepending all come from the fixed `prepare` reader; only the packing of the resulting
    token stream is done here. Tokens are concatenated end to end and sliced into rows of
    `seq_len + 1`, advancing by `seq_len` so that consecutive rows overlap by the one token
    that keeps input/target alignment contiguous. Nothing is truncated or discarded,
    including across an epoch boundary.
    """
    _ddp, rank, _local_rank, world_size = get_dist_info()
    batches = (_selected_document_batches(rank, world_size, tokenizer_batch_size) if SELECT_MASK
               else _document_batches("train", rank, world_size, tokenizer_batch_size))
    if RELAID_EXTRA and not SELECT_MASK:   # (119) the layouts' far-end reader
        batches = _with_relaid_extra(batches, rank, world_size)
    bos = tokenizer.get_bos_token_id()
    row_capacity = seq_len + 1
    if INTACT:   # (119, overnight) layout items whole within a row, the rest of the row ordinary text
        yield from _intact_rows(batches, tokenizer, bos, batch_size, seq_len, tokenizer_threads, rank)
        return
    if BESTFIT:
        yield from _bestfit_rows(batches, tokenizer, bos, batch_size, seq_len, tokenizer_threads)
        return
    epoch = 0
    stream: list[int] = []
    repeats: deque = deque()   # (release batch index, textbook-style documents) for the delayed second pass
    batch_index = 0
    bracket_pool: list = []    # (97) labelled bracket pairs waiting for a full document
    repeat_pool: list = []     # (97) repetition items waiting for a full document
    taskmix_pools: dict = {}   # (119) task-targeted items by kind, waiting for a full document
    while True:
        row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
        for row_idx in range(batch_size):
            while len(stream) < row_capacity:
                docs, epoch = next(batches)
                raw = docs
                docs, edu = _select_documents(docs)
                taskmix = taskmix_documents(docs, taskmix_pools) if TASKMIX else []   # (119) from kept documents only
                batch_index += 1
                if edu:
                    repeats.append((batch_index + SELECT_EDU_DELAY, edu))
                if BRACKETS:   # (97) re-laid bracket documents from every raw document of this batch
                    spans = [sp for doc in raw for sp in bracket_spans(doc)]
                    if _DROPPED_SPANS:   # (119) spans of the documents the selection dropped
                        spans += _DROPPED_SPANS
                        _DROPPED_SPANS.clear()
                    bracket_pool.extend(bracket_pairs(spans))
                    while BVALID and len(_BVALID_POOL) >= BRACKET_PER_DOC:   # (119 v13) validity items, hash-shuffled
                        part = _BVALID_POOL[:BRACKET_PER_DOC]
                        del _BVALID_POOL[:BRACKET_PER_DOC]
                        random.Random(hashlib.blake2b("".join(part).encode(), digest_size=8).digest()).shuffle(part)
                        docs = docs + ["\n\n".join(part)]
                    while len(bracket_pool) >= BRACKET_PER_DOC:
                        doc = "\n\n".join(bracket_pool[:BRACKET_PER_DOC])
                        del bracket_pool[:BRACKET_PER_DOC]
                        docs = docs + [doc]
                        for r in range(1, BRACKET_REPEATS):
                            repeats.append((batch_index + r * BRACKET_DELAY, [doc]))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
                if QA_REPEAT:   # (97) Q&A-layout documents once more, later
                    qa = [d for d in docs if _QA_Q.search(d) and _QA_A.search(d)]
                    if qa:
                        repeats.append((batch_index + QA_DELAY, qa))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
                if RELAY:   # (97) recall and repetition layouts of this batch's kept documents
                    extra = [d for d in map(recall_document, docs) if d is not None]
                    repeat_pool.extend(it for it in map(repeat_item, docs) if it is not None)
                    while len(repeat_pool) >= REPEAT_PER_DOC:
                        extra.append("\n\n".join(repeat_pool[:REPEAT_PER_DOC]))
                        del repeat_pool[:REPEAT_PER_DOC]
                    docs = docs + extra
                if taskmix:   # (119) task-targeted layouts of this batch's kept (and sampled dropped) documents
                    docs = docs + taskmix
                while repeats and repeats[0][0] <= batch_index:
                    docs = docs + repeats.popleft()[1]
                if not docs:
                    continue
                for tokens in tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads):
                    stream.extend(tokens)
            row_buffer[row_idx] = torch.tensor(stream[:row_capacity], dtype=torch.long)
            del stream[:seq_len]
        inputs = row_buffer[:, :-1].to(dtype=torch.int32).contiguous()
        yield (inputs, row_buffer[:, 1:].to(dtype=torch.int32).contiguous(), epoch,
               (_compact_ids(inputs), _ngram_compact_ids(inputs)))


def _bestfit_rows(batches, tokenizer, bos, batch_size, seq_len, tokenizer_threads):
    """(96) Best-fit packed batches of the same documents (_select_documents and the delayed textbook repeats unchanged).

    Pieces wait in a list sorted by (length, arrival number), so a fit is one bisect and the order is deterministic."""
    cap = seq_len + 1
    pieces: list = []          # sorted (length, arrival, tokens)
    arrival = 0
    epoch = 0
    repeats: deque = deque()
    batch_index = 0

    def refill() -> None:
        nonlocal epoch, arrival, batch_index
        docs, epoch = next(batches)
        docs, edu = _select_documents(docs)
        batch_index += 1
        if edu:
            repeats.append((batch_index + SELECT_EDU_DELAY, edu))
        while repeats and repeats[0][0] <= batch_index:
            docs = docs + repeats.popleft()[1]
        if not docs:
            return
        for tokens in tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads):
            for start in range(0, len(tokens), cap):
                piece = tokens[start:start + cap]
                bisect.insort(pieces, (len(piece), arrival, piece))
                arrival += 1

    while True:
        row_buffer = torch.empty((batch_size, cap), dtype=torch.long)
        for row_idx in range(batch_size):
            pos = 0
            while pos < cap:
                while len(pieces) < BESTFIT_BUFFER:
                    refill()
                remaining = cap - pos
                i = bisect.bisect_right(pieces, (remaining, float("inf"))) - 1
                if i >= 0:
                    n, _, piece = pieces.pop(i)
                else:   # nothing fits: split the longest piece at the row end, its tail waits in the buffer
                    n, _, whole = pieces.pop()
                    piece, n = whole[:remaining], remaining
                    bisect.insort(pieces, (len(whole) - remaining, arrival, whole[remaining:]))
                    arrival += 1
                row_buffer[row_idx, pos:pos + n] = torch.tensor(piece, dtype=torch.long)
                pos += n
        inputs = row_buffer[:, :-1].to(dtype=torch.int32).contiguous()
        yield (inputs, row_buffer[:, 1:].to(dtype=torch.int32).contiguous(), epoch,
               (_compact_ids(inputs), _ngram_compact_ids(inputs)))


def _compact_ids(inputs: torch.Tensor):
    """(inverse int32 [N], ids int32 [EMB_COMPACT_VOCAB]) mapping tokens onto a compact vocabulary.

    ids lists the batch's unique token ids, padded with ids that do not occur (their compact
    rows stay zero), so scattering the compact rows back writes every occurring row exactly
    once. None when compaction is off or the batch has more unique ids than compact rows.
    """
    if EMB_COMPACT_VOCAB <= 0:
        return None
    uniq, inv = torch.unique(inputs.reshape(-1), return_inverse=True)
    if uniq.numel() > EMB_COMPACT_VOCAB:
        return None
    free = torch.ones(TOKENIZER_VOCAB_SIZE, dtype=torch.bool)
    free[uniq.long()] = False
    pad = free.nonzero().reshape(-1)[:EMB_COMPACT_VOCAB - uniq.numel()].to(torch.int32)
    return inv.to(torch.int32).contiguous(), torch.cat((uniq.to(torch.int32), pad)).contiguous()


def _ngram_compact_ids(inputs: torch.Tensor):
    """Per hashed n-gram table: (inverse int32 [N], ids int32 [N]) onto a compact vocabulary of N = B*T rows.

    Same construction as `_compact_ids`: the batch's unique hashed ids (computed with the forward's
    `ngram_ids`), padded with ids that do not occur. N rows always suffice, so this never falls back.
    """
    if not (NGRAM_COMPACT and NGRAM_TABLES):
        return None
    n = inputs.numel()
    out = []
    for table in range(NGRAM_TABLES):
        full = ngram_ids(inputs, table, TOKENIZER_VOCAB_SIZE)
        hashed = full.reshape(-1)
        uniq, inv = torch.unique(hashed, return_inverse=True)
        free = torch.ones(TOKENIZER_VOCAB_SIZE, dtype=torch.bool)
        free[uniq.long()] = False
        pad = free.nonzero().reshape(-1)[:n - uniq.numel()].to(torch.int32)
        # The hashed ids themselves ride along, so the training forward skips the ~8 eager device
        # ops of `ngram_ids` (same int32 values; scoring still hashes on the device).
        out.append((inv.to(torch.int32).contiguous(), torch.cat((uniq.to(torch.int32), pad)).contiguous(),
                    full.to(torch.int32).contiguous()))
    return out


def make_stream_dataloader(tokenizer, batch_size, seq_len, device, tokenizer_threads=4,
                           tokenizer_batch_size=128, prefetch=LOADER_PREFETCH, hostmem=None):
    """Contiguous-stream packed training batches, produced ahead by a background thread.

    The fixed best-fit packer in `prepare.make_dataloader` drops the tail of any document
    that does not fit the remaining slot (30.1% of tokenized text at this shape), so the
    stream packer in `_stream_rows` is used instead. Parquet row-group reads, `to_pylist`
    and tokenization happen in a daemon thread `prefetch` batches ahead, so a rank that
    has to read a new row group no longer delays every rank's next collective. Batch
    order and contents are unchanged; only the host-to-device copy stays in this thread.
    """
    assert batch_size > 0 and seq_len > 1
    dev = torch.device(device)
    # Two alternating sets of device buffers. Copying the next batch into the buffers that the
    # still-queued forward/backward reads makes the copy wait for that work to finish (41's
    # profile: the host blocked ~240 ms per micro-step and the device idled while it caught up).
    # Batch i fills set i % 2, whose previous reader (batch i - 2) has completed.
    # int32 targets: the NKI cross-entropy consumes int32, and an int64 -> int32 cast on
    # device is a per-step host sync point (-0.5% of the step, bit-identical loss).
    n = batch_size * seq_len
    sets = [(torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev),
             torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev),
             (torch.empty(n, dtype=torch.int32, device=dev),
              torch.empty(EMB_COMPACT_VOCAB or 1, dtype=torch.int32, device=dev)),
             [(torch.empty(n, dtype=torch.int32, device=dev), torch.empty(n, dtype=torch.int32, device=dev),
               torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev))
              for _ in range(NGRAM_TABLES if NGRAM_COMPACT else 0)],
             # (96) fp32 document ids of the batch for the masked attention kernels (DOC_MASK)
             torch.empty((batch_size, seq_len), dtype=torch.float32, device=dev) if DOC_MASK else None)
            for _ in range(2)]
    rows = _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size)
    published = [0]

    def publish(item):
        global _EMB_COMPACT, _NGRAM_COMPACT, _DOC_IDS
        cpu_inputs, cpu_targets, epoch, (ids, ngram), *counts = item
        inputs, targets, compact, ngram_bufs, doc = sets[published[0] % 2]
        published[0] += 1
        # Host-memory rows of this batch (44), gathered on the CPU into its parity's leaf before the copies below
        # drain the device. `counts` is the loader thread's count-memory lookup of this batch (80).
        mem = hostmem.gather(cpu_inputs, *counts) if hostmem is not None else None
        nb = SPD2_H2D_NB   # (spd2) R119_SPD2_H2D: non_blocking copies (bounce snapshots), on the side stream if "stream"
        with spd2_side_ctx(dev, SPD2_H2D == "stream"):
            inputs.copy_(cpu_inputs, non_blocking=nb)
            targets.copy_(cpu_targets, non_blocking=nb)
            if ids is not None:
                compact[0].copy_(ids[0], non_blocking=nb)
                compact[1].copy_(ids[1], non_blocking=nb)
            if ngram is not None:
                for dev_bufs, cpu_bufs in zip(ngram_bufs, ngram):
                    for d, c in zip(dev_bufs, cpu_bufs):
                        d.copy_(c, non_blocking=nb)
            if doc is not None:
                doc.copy_(document_ids(cpu_inputs).to(torch.float32), non_blocking=nb)
        # Read by the next training forward (the batch these buffers now hold). The training loop
        # prefetches a whole update's batches, so it re-selects each batch's ids with `use_batch`.
        _EMB_COMPACT = compact if ids is not None else None
        _NGRAM_COMPACT = ngram_bufs if ngram is not None else None
        _DOC_IDS = doc
        return inputs, targets, {"epoch": epoch, "compact": _EMB_COMPACT, "ngram": _NGRAM_COMPACT, "mem": mem, "doc": doc}

    def with_counts(item):
        # Count-memory lookups, then insertions, of this batch's contexts, off the training thread (80).
        if hostmem is None or not hostmem.observes:
            return item
        return item + (hostmem.observe(item[0], item[1]),)

    if prefetch <= 0:
        for item in rows:
            yield publish(with_counts(item))
    ready: queue.Queue = queue.Queue(maxsize=prefetch)

    def produce():
        try:
            for item in rows:
                ready.put(with_counts(item))
        except BaseException as exc:  # surfaced to the training thread below
            ready.put(exc)

    threading.Thread(target=produce, name="stream-loader", daemon=True).start()
    while True:
        item = ready.get()
        if isinstance(item, BaseException):
            raise RuntimeError("background data loader failed") from item
        yield publish(item)


_EMB_COMPACT = None
_NGRAM_COMPACT = None
_DOC_IDS = None   # (96) fp32 [B, T] document ids of the published batch (DOC_MASK)


def use_batch(state: dict) -> None:
    """Point the compact-embedding paths (and the (96) document ids) at this batch's ids before its forward."""
    global _EMB_COMPACT, _NGRAM_COMPACT, _DOC_IDS
    _EMB_COMPACT = state["compact"]
    _NGRAM_COMPACT = state["ngram"]
    _DOC_IDS = state["doc"]


def resolve_batch(world_size: int, device_batch_size: int, global_batch_tokens: int) -> tuple[int, int]:
    """Validate uniform rank batches and return micro tokens and accumulation steps."""
    if min(world_size, device_batch_size, global_batch_tokens) <= 0:
        raise ValueError("World size, device batch and global token batch must be positive")
    micro_tokens = device_batch_size * SEQ_LEN * world_size
    if global_batch_tokens % micro_tokens:
        raise ValueError(f"Global batch {global_batch_tokens} must be a positive multiple of micro tokens {micro_tokens}")
    return micro_tokens, global_batch_tokens // micro_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 baseline")
    parser.add_argument("--device-batch-size", type=int, default=DEVICE_BATCH_SIZE)
    parser.add_argument("--global-batch-tokens", type=int, default=TOTAL_BATCH_SIZE)
    parser.add_argument("--expected-world-size", type=int, default=TARGET_WORLD_SIZE)
    parser.add_argument("--device-type", type=str, default="")
    parser.add_argument("--num-steps", type=int, default=int(os.environ.get("NEURON_COMPETITION_R2_NUM_STEPS", NUM_STEPS)))
    parser.add_argument("--max-train-seconds", type=int, default=int(os.environ.get("NEURON_COMPETITION_R2_MAX_TRAIN_SECONDS", MAX_TRAIN_SECONDS)))
    parser.add_argument("--out-dir", type=str, default=os.environ.get("NEURON_COMPETITION_R2_OUT_DIR", "out"))
    parser.add_argument("--eval-public", action=argparse.BooleanOptionalAction, default=os.environ.get("NEURON_COMPETITION_R2_EVAL_PUBLIC", "0") != "0")
    parser.add_argument("--eval-tokens", type=int, default=int(os.environ.get("NEURON_COMPETITION_R2_EVAL_TOKENS", str(4 * 524288))))
    parser.add_argument("--compile", action="store_true", default=os.environ.get("NEURON_COMPETITION_R2_COMPILE", "0") != "0",
                        help="torch.compile the whole model (Neuron backend)")
    parser.add_argument("--compile-only", action="store_true",
                        help="run one synthetic training step without reading training shards")
    args = parser.parse_args()

    # Reject an accidental partial-allocation launch before creating device state.
    _, _, _, configured_world = get_dist_info()
    if configured_world != args.expected_world_size or args.expected_world_size <= 0:
        raise ValueError(f"Expected {args.expected_world_size} ranks, configured {configured_world}")
    world_tokens_per_micro, grad_accum_steps = resolve_batch(
        configured_world, args.device_batch_size, args.global_batch_tokens)
    global _HBM_ONE_MICRO
    _HBM_ONE_MICRO = grad_accum_steps == 1   # (hbm1) R119_HBM_HEAD_SCRATCH needs one head forward per update
    device_type = detect_device_type(args.device_type)
    _ddp, rank, _local_rank, world_size, device = init_runtime(device_type)
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)

    print0(f"device={device} dtype={COMPUTE_DTYPE} world_size={world_size}")
    print0(f"training target={args.num_steps} steps max_seconds={args.max_train_seconds} official_budget={TRAIN_TIME_BUDGET_SECONDS}s")

    tokenizer = ensure_tokenizer(build_if_missing=False)
    config = build_config()
    if config.doc_mask and tokenizer.get_bos_token_id() != DOC_BOS_ID:
        raise ValueError(f"(96) DOC_BOS_ID {DOC_BOS_ID} is not the tokenizer's BOS id {tokenizer.get_bos_token_id()}")
    print0(f"model_config={asdict(config)}")
    global HOSTMEM_EXTERNAL
    HOSTMEM_EXTERNAL = config.hostmem_heads > 0   # the training GPT holds no host-memory tables
    model = GPT(config)
    model.init_weights()
    canon = None
    if config.hostmem_canon:   # (97) from the tokenizer only
        canon = canonical_ids(tokenizer, model.hostmem_canon_ids.numel(), full=config.hostmem_canon_full)
        with torch.no_grad():
            model.hostmem_canon_ids.copy_(canon)
    wstart = None
    if any(config.hostmem_span):   # (e4) from the tokenizer only
        wstart = word_start_flags(tokenizer, model.hostmem_wstart.numel())
        with torch.no_grad():
            model.hostmem_wstart.copy_(wstart)
    model.to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print0(f"num_params={num_params:,}")

    train_model = model
    if args.compile:
        train_model = torch.compile(model, backend="neuron" if device.type == "neuron" else "inductor",
                                    dynamic=False)
        print0("torch.compile enabled on the model")
    elif device.type == "neuron":
        install_compiled_islands(model)
        print0("compiled islands enabled: per-block attention, per-block MLP, loss tail")

    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")

    if args.compile_only:
        # Match the real loader's input/target dtypes and local optimizer-step
        # shape while avoiding any data-shard reads. This is the Phase 2
        # compile warmup entry point; it does not produce a submission checkpoint.
        local_step_batch_size = args.device_batch_size * grad_accum_steps
        synthetic_x = torch.zeros((local_step_batch_size, SEQ_LEN), dtype=torch.int32, device=device)
        synthetic_y = torch.zeros((local_step_batch_size, SEQ_LEN), dtype=torch.int32, device=device)
        optimizer = model.setup_optimizer()
        if isinstance(optimizer, PackedAnvilAdamW):
            optimizer.direct_ids = direct_wgrad_ids(model, device)
        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(grad_accum_steps):
            start = micro_step * args.device_batch_size
            end = start + args.device_batch_size
            mem = {} if not config.hostmem_heads else {"mem": torch.zeros(
                (end - start, SEQ_LEN, mem_width(config)), dtype=torch.bfloat16,
                device=device, requires_grad=True)}
            loss = train_model(synthetic_x[start:end], synthetic_y[start:end], **mem)
            (loss / grad_accum_steps).backward()
        sync_gradients = make_gradient_sync(model, optimizer)
        _FP8_PREP_CACHE.clear()      # as in the training loop, so the compile-only memory peak matches it
        model.fp8_stale = True
        sync_gradients()
        optimizer.step()
        synchronize(device)
        # Report only after the synthetic optimizer step and its device work have
        # completed; an empty/uninitialized compile probe must never look like a
        # completed step to the Phase 2 runner.
        record_step_boundary(0)
        print0("compile-only synthetic training step completed")
        if HBM_REPORT:
            _hbm_report("compile-only", rank)
        cleanup_runtime()
        return

    hostmem = None
    if config.hostmem_heads:
        if grad_accum_steps != 1:
            raise ValueError("host memory needs one micro-batch per optimizer update")
        if args.eval_public:
            raise ValueError("score a host-memory checkpoint with prepare.py eval-public, not --eval-public")
        group = (dist.new_group(backend="gloo", timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS))
                 if dist.is_available() and dist.is_initialized() else None)
        hostmem = HostMemory(config, args.device_batch_size, SEQ_LEN, device, group)
        hostmem.canon = canon
        hostmem.wstart = wstart
    reserve_seconds = CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0)
    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
    optimizer = model.setup_optimizer()
    if isinstance(optimizer, PackedAnvilAdamW):
        optimizer.direct_ids = direct_wgrad_ids(model, device)
        print0(f"direct weight gradients: {len(optimizer.direct_ids)} Muon matrices")
    sync_gradients = make_gradient_sync(model, optimizer)
    distributed = dist.is_available() and dist.is_initialized()
    ema_params = [
        ("transformer.wte.weight", model.transformer.wte.weight),
        ("lm_head.weight", model.lm_head.weight),
    ]
    packed = isinstance(optimizer, PackedAnvilAdamW)
    late_ema = LateGroupEMA(ema_params, rank, world_size, masters=(
        {name: optimizer.table_master(param) for name, param in ema_params} if packed else None))

    # Control channel: NaN flag, stop flag and charged progress, reduced with MAX so
    # every rank agrees. Host and device buffers are allocated once and read back in
    # a single device->host transfer per step instead of one per field.
    control_host = torch.zeros(3, dtype=torch.int32)
    control = control_host.to(device)
    control_group = (dist.new_group(backend="gloo", timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS))
                     if CONTROL_ASYNC and distributed else None)
    pending_control = None   # (work, reduced tensor) of the previous update, CONTROL_ASYNC only

    loop_started = time.monotonic()
    budget_started = loop_started
    max_train_seconds = float(args.max_train_seconds)
    num_steps = args.num_steps

    smooth_loss = 0.0
    total_train_tokens = 0
    step = 0
    recent_step_times: deque[float] = deque(maxlen=20)
    synced_progress = 0.0
    startup_allowance_est = 0.0

    if SPD2_H2D == "stream" and grad_accum_steps > 2:
        raise ValueError("(spd2) R119_SPD2_H2D=stream needs at most two micro-batches per update (two buffer sets)")
    spd2_held = None   # (spd2) R119_SPD2_LATE_PUSH: (step, lrm) of the push that runs behind the next forward
    synchronize(device)
    while step < num_steps:
        t0 = time.monotonic()
        if step == 0:
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
            if SPD2_H2D == "stream" and device.type == "neuron":
                spd2_side_stream().synchronize()   # (spd2) the first forward follows its copies without a boundary
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        for x, y, loader_state in batches:
            use_batch(loader_state)
            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=loader_state["mem"])
            last_loss = loss.detach()
            if spd2_held is not None:
                # (spd2) R119_SPD2_LATE_PUSH: update step-1's push, with this forward queued ahead of it. Its blocking
                # device-to-host copy waits for the side stream only; leaf (step-1) % 2 is not this update's.
                with spd2_side_ctx(device, True):
                    hostmem.push(*spd2_held)
                spd2_held = None
            (loss if grad_accum_steps == 1 else loss / grad_accum_steps).backward()

        # The FP8 weight copies are only read by the forward/backward: free them (~0.9 GB at width
        # 1536) before the gradient-sync buffers are allocated. The next forward rebuilds them.
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        sync_gradients()
        lrm = lr_multiplier(step, synced_progress)
        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        optimizer.step()
        if step == 0:
            late_ema.prime()
        late_ema.update(step, synced_progress)
        model.fp8_stale = True
        if SPD2_EARLY_PREP and device.type == "neuron" and not args.compile and model.use_nki_glue:
            # (spd2) the next forward's FP8 weight prep, queued now: the weights are final (nothing below writes them)
            refresh_fp8_preps(model.blocks)
            model.fp8_stale = False
        # Next update's batches. A host-to-device copy drains the device queue, so it is issued here,
        # where the step synchronizes anyway, instead of inside the micro-step loop (41's profile: the
        # host stalled ~240 ms per micro-step and the device idled while it caught up). The copies
        # target the buffer sets this update has finished with. Same batches in the same order.
        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        synchronize(device)
        record_step_boundary(step)
        if HBM_REPORT and step in (0, 1, 10, 100):
            _hbm_report(f"update {step}", rank)
        if hostmem is not None:
            if SPD2_LATE_PUSH and spd2_can_hold(hostmem, step):
                spd2_held = (step, lrm)   # (spd2) pushed behind the next forward (or after the loop)
            else:
                hostmem.push(step, lrm)
        dt = time.monotonic() - t0
        recent_step_times.append(dt)
        train_loss = float(last_loss.item())
        if step + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
            # The runner excludes launch through this boundary (capped), so restart
            # the budget clock here to use the full charged budget. If startup
            # exceeded the cap the excess is already charged: back-date the clock by
            # that excess, with a margin for the launch -> import gap this process
            # cannot observe.
            now = time.monotonic()
            observed_startup = now - _PROCESS_STARTED
            startup_allowance_est = min(observed_startup, TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            excess = max(0.0, observed_startup + STARTUP_LAUNCH_MARGIN_SECONDS - TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            budget_started = now - excess
        elapsed_after_step = time.monotonic() - budget_started
        # The budget clock is only meaningful once it has been reset at the
        # excluded-startup boundary; gating the time-based stop behind that count
        # keeps a slow first-step compile from breaking before five steps complete
        # and leaving the run unscorable.
        stop_after_step = (
            step + 1 >= num_steps
            or (
                step + 1 >= TRAIN_STARTUP_STEPS_EXCLUDED
                and (
                    elapsed_after_step >= max_train_seconds
                    or elapsed_after_step + (2 if control_group is not None else 1) * max(recent_step_times)
                    + reserve_seconds >= max_train_seconds
                )
            )
        )
        # Fold the deadline decision into the health collective: a local wall-clock
        # check can otherwise make one rank begin another optimizer step while its
        # peers head for the checkpoint barrier.
        control_host[0] = 1 if (math.isnan(train_loss) or train_loss > 100) else 0
        control_host[1] = 1 if stop_after_step else 0
        control_host[2] = int(min(1.0, max(0.0, elapsed_after_step / max(1.0, max_train_seconds))) * 1_000_000)
        if control_group is not None:
            # This update's flags start reducing now; the previous update's (complete for one update) are applied.
            reduced = control_host.clone()
            work = dist.all_reduce(reduced, op=dist.ReduceOp.MAX, group=control_group, async_op=True)
            if pending_control is not None:
                pending_control[0].wait()
                bad, stop, progress = pending_control[1].tolist()
            else:
                bad, stop, progress = 0, 0, 0
            pending_control = (work, reduced)
            stop = stop or (step + 1 >= num_steps)     # the step ceiling is the same on every rank
        else:
            control.copy_(control_host)
            if distributed:
                dist.all_reduce(control, op=dist.ReduceOp.MAX)
            bad, stop, progress = control.cpu().tolist()
        # Agreed across ranks before it is allowed to scale any learning rate: a
        # per-rank wall clock would give ranks different LRs and desynchronize them.
        synced_progress = progress / 1_000_000
        _SELECT_STATE["progress"] = synced_progress   # (119) the reader's natural-mix switch reads it
        if bad:
            raise RuntimeError(f"bad loss detected: {train_loss}")
        # (95) every rank agrees on step, stop and synced_progress, so they enter the collective compaction together
        if (hostmem is not None and hostmem.count is not None and not hostmem.count.switched and not stop
                and ((COUNT_SWITCH > 0 and synced_progress >= COUNT_SWITCH) or step + 1 == COUNT_SWITCH_STEP)):
            switch_stats = hostmem.switch_counts()
            print0(f"count switch after step {step} (progress {synced_progress:.3f}): {switch_stats}")

        total_train_tokens += args.global_batch_tokens
        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
        if rank == 0 and (step < 5 or step % 10 == 0):
            print(
                f"step {step:05d} | loss {smooth_loss / (1 - 0.9 ** (step + 1)):.4f} | lrm {lrm:.3f} | "
                f"dt {dt:.2f}s | tok/s {args.global_batch_tokens / max(dt, 1e-6):,.0f} | "
                f"remaining_steps {num_steps - step - 1} | "
                f"remaining_time {max(0.0, max_train_seconds - (time.monotonic() - budget_started)):.0f}s | "
                f"epoch {loader_state['epoch']}",
                flush=True,
            )
        if hostmem is not None and rank == 0 and step % 100 == 0:
            print(f"hostmem: {hostmem.report()}", flush=True)
        if rank == 0 and step % HEALTH_TRACE_EVERY == 0:
            print(health_report(model, step), flush=True)
        if GRAD_GUARD and step % HEALTH_TRACE_EVERY == 0:
            grad_guard_report(step, rank)

        if step == 0:
            # After the first step all persistent objects are allocated; freeze to
            # keep the collector out of the step path.
            gc.collect()
            gc.freeze()
            gc.disable()
        step += 1
        if stop:
            break

    if pending_control is not None:
        pending_control[0].wait()      # every rank submitted the same number of control reductions
    if SPD2_EARLY_PREP:
        _FP8_PREP_CACHE.clear()        # (spd2) as d22t leaves it after its last step
        model.fp8_stale = True
    if spd2_held is not None:
        hostmem.push(*spd2_held)       # (spd2) the last update's push (device idle here), before drain
        spd2_held = None
    if hostmem is not None:
        # The update of the final step completes on every rank before anything is checkpointed.
        hostmem.drain()
        # 81: the count scratch tables are compacted into the 940 MB tables that final.pt stores (collective, charged).
        count_stats = hostmem.compact_counts()
        if count_stats:
            print0(f"count compaction: {count_stats}")
    # Final sample, blend and gathers all remain inside the charged training clock.
    late_ema.update(step - 1, synced_progress, force=True)
    late_ema.finalize()
    if packed:
        # Live weights are COMM_DTYPE-rounded; checkpoint the exact fp32 masters.
        optimizer.publish_masters(skip=[param for _, param in ema_params])
    synchronize(device)
    print0(f"late_ema: samples={late_ema.samples} start_fraction=0.9 half_life_fraction=0.02 period=10 blend=0.65")

    # Back to the fully eager forward before the model is checkpointed or scored.
    remove_compiled_islands(model)

    checkpoint_path = Path(args.out_dir) / "final.pt"
    budget_elapsed_before_save = time.monotonic() - budget_started
    if rank == 0:
        save_checkpoint(checkpoint_path, model, {
            "step": step,
            "total_train_tokens": total_train_tokens,
            "budget_elapsed_before_save": budget_elapsed_before_save,
            "world_size": world_size,
            "late_ema_samples": late_ema.samples,
            **({} if hostmem is None else {"hostmem_updates": hostmem.updates}),
            **({} if hostmem is None or not count_stats else {"count_compaction": count_stats}),
        }, extra_state=None if hostmem is None else hostmem.export())
    if distributed:
        dist.barrier()
    if hostmem is not None:
        hostmem.close()
    budget_elapsed_after_save = time.monotonic() - budget_started

    public_eval = None
    causal = None
    if args.eval_public:
        causal = causality_check(model, tokenizer, args.device_batch_size, SEQ_LEN, device)
        public_eval = evaluate_bpb(
            model, tokenizer, args.device_batch_size, SEQ_LEN, device,
            split="public_val", max_tokens=args.eval_tokens,
            timeout_seconds=EVAL_TIMEOUT_SECONDS,
        )

    if rank == 0:
        print("---")
        print(f"checkpoint_path:    {checkpoint_path}")
        # The budget clock restarts at the fifth completed step to mirror the runner's
        # charged window, so post-restart elapsed time IS the charged estimate
        # (conservative: the runner also excludes pre-loop startup).
        print(f"training_seconds:  {budget_elapsed_before_save:.1f}")
        print(f"budget_seconds:    {TRAIN_TIME_BUDGET_SECONDS}")
        print(f"target_steps:      {num_steps}")
        print(f"max_train_seconds: {args.max_train_seconds}")
        print(f"startup_allowance_est: {startup_allowance_est:.1f}")
        print(f"charged_seconds_est:   {budget_elapsed_after_save:.1f}")
        print(f"over_budget:       {budget_elapsed_after_save > TRAIN_TIME_BUDGET_SECONDS}")
        print(f"total_seconds:     {time.monotonic() - loop_started:.1f}")
        print(f"num_steps:         {step}")
        print(f"total_tokens_M:    {total_train_tokens / 1e6:.1f}")
        print(f"world_size:        {world_size}")
        print(f"lnc:               {os.environ.get('NEURON_LOGICAL_NC_CONFIG', '')}")
        print(f"seq_len:           {SEQ_LEN}")
        print(f"num_params_M:      {num_params / 1e6:.6f}")
        print(f"xsa_last_n:        {XSA_LAST_N}")
        print(f"bigram_vocab_dim:  {BIGRAM_VOCAB_SIZE}x{BIGRAM_DIM}")
        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on layers 0-{VALUE_EMBEDS - 1}")
        if hostmem is not None:
            print(f"hostmem:           {hostmem.n_hashed} x {hostmem.rows}x{hostmem.dim} host tables "
                  f"({hostmem.n_hashed * hostmem.rows * hostmem.dim / 1e6:.1f}M parameters), {hostmem.count_heads} count "
                  f"heads, {hostmem.updates} updates")
        print(f"compiled:          {args.compile}")
        if causal is not None:
            print(f"causality_passed:  {causal['passed']}")
            print(f"causality_max_abs: {causal['max_abs_diff']:.6f}")
        if public_eval is not None:
            print(f"public_val_bpb:    {public_eval['val_bpb']:.6f}")
            print(f"eval_seconds:      {public_eval['eval_seconds']:.1f}")
            print(f"eval_timeout:      {public_eval['eval_timeout']}")
            print(f"eval_over_timeout: {public_eval['eval_over_timeout']}")

    cleanup_runtime()


if __name__ == "__main__":
    main()
