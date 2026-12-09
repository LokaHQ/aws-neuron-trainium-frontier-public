"""Phase 2 baseline, adapted for 64 LNC2 ranks (run 88: run 87 at 77B host-memory rows with per-head gains).

This 195,036,182-parameter model uses SmearGate, deep-layer exclusive
self-attention, OrthoInit, ReLU² MLPs, Muon+AdamW, and a compiled
``log_softmax``/NLL loss tail.  The tokenizer, data loader, evaluator and
Neuron graph boundaries are fixed by the competition contract.
"""

from __future__ import annotations

import argparse
import atexit
import gc
import hashlib
import math
import os
import queue
import re
import signal
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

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

def _r90_flag(name: str, default: bool) -> bool:
    """(90) Training-time feature switch for short probes (R90_<name>=0/1). Every switch that changes the model is
    stored in GPTConfig, so scoring never reads the environment."""
    value = os.environ.get(f"R90_{name}")
    return default if value is None else value not in ("0", "false", "False", "")


SEQ_LEN = 1024
DEPTH = 20   # 90: 20 x 1536 (89: 24 blocks, 1.02 s/update; 87: 19 blocks, 0.74 s)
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
# (89, attempt 02) Horizon factor 0.5 on the matrix LR, matrix weight decay and block-scalar LR (run 89 full-14400-01
# spiked to loss 11.7 and 10.6 at updates ~5,480 and ~5,800 at full LR; runs 82-88 saw the same batches without spikes).
# Li, Bu and Xu (arXiv:2607.27731) scale LR and WD as 1/sqrt(T): the matrix LR was tuned at 1800 s, where the full rule
# gives x0.35 at 14,400 s; 0.5 is the halfway hedge. Scaling LR and WD together keeps the sqrt(lr/wd) weight norm.
# SCALAR_LR stays 0.25: halving it too (attempt 02) diverged from update ~10 (loss 9.20 at 20, 8.3 at 50-90; the memory
# gains reached 29 and the residual 3e6 by update 300), reproduced bitwise without the health trace (diagA-01), while
# halving only the matrix LR and weight decay trains normally (diagB-01: 6.6894 at 20 vs attempt 01's 6.6385).
# Attempt 04 returns to 1.0: with the factor 0.5 (attempt 03) the last block destabilized from update ~400
# (block 23's c_fc gradient grew 5x in five updates, memory gains 18-20, s1 to 1.3); the compiled Anvil core then
# returned an all-NaN matrix at update 415, and with that update skipped by the guard (guard03-03) the model still
# collapsed to uniform predictions (loss ln 32768) by update ~500. Attempt 01's rates trained 5,480 updates cleanly.
HORIZON_LR_FACTOR = 1.0
MATRIX_LR = 0.04375 * HORIZON_LR_FACTOR
SCALAR_LR = 0.25
AUX_SCALAR_LR = 0.0625
WEIGHT_DECAY = 0.0299 * HORIZON_LR_FACTOR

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
# 88: run 79's table size and hash (149,118,000 rows per head, random.Random(79) multipliers; 8 heads x 64 values =
# 76.35B table parameters, about 763 GB of /dev/shm), with run 87's gated all-layer reading.
HOSTMEM_HEADS = ((38146433, 77360436),
                 (65550350, 98614242),
                 (40508621, 50974196, 51642971, 115775560),
                 (111569519, 85006201, 39446266, 27519375),
                 (65739286, 22630784, 45556354),
                 (33389787, 116049667, 84550818),
                 (114928849, 60120480, 41820551),
                 (73666093, 83227715, 129779563))
HOSTMEM_ROWS = 149_118_000
HOSTMEM_PRIME = 149_117_959
# 90: ~150B table values: 292,968,750 rows per head (8 x 64 values each = 150.0B), the largest prime below the reserved
# rows, and fresh multipliers drawn uniformly in [prime/8, prime) from random.Random(90) (orders unchanged). Host state
# is the compact layout below (~4.06 B/value, ~610 GB of /dev/shm). R90_ROWS150=0 keeps run 89's table for probes.
if _r90_flag("ROWS150", False):   # rows150-01: -0.0015 vs compact-01 (noise); 4 h save/scoring path untested
    HOSTMEM_HEADS = ((91293459, 228175827),
                     (61503291, 165746229),
                     (213648905, 190865437, 193959009, 119782412),
                     (206919014, 274570693, 131874590, 252705165),
                     (157756573, 191323226, 275090914),
                     (256179569, 118937541, 107683270),
                     (167716969, 109858367, 135876793),
                     (56560439, 183411905, 232994565))
    HOSTMEM_ROWS = 292_968_750
    HOSTMEM_PRIME = 292_968_721
# 90: compact host training state. Run 89 kept an fp32 master plus bf16 Adam m and v per value (8 B) and a bf16 copy
# for the gathers (2 B): 10 B/value. Compact keeps the bf16 table itself as the master (it is also what the gathers
# read), written back with stochastic rounding (fp32 update + uniform 16-bit noise, then truncation, so the expected
# stored value equals the fp32 result and small late updates are not lost), a bf16 first moment, and a factored second
# moment: one fp32 value per row, the EMA of the row's mean squared gradient (Adafactor/Adam-mini style for a row of 64
# values that always receives its gradient together). 2 + 2 + 4/64 = 4.06 B/value.
HOSTMEM_COMPACT = _r90_flag("COMPACT", False)   # compact-01: equal loss at 400 updates; long horizon untested
# 90: FP8 checkpoint tables. At the end every rank quantizes its owned rows into shared memory as float8_e4m3fn with one
# fp32 scale (block amax / 448) per HOSTMEM_FP8_BLOCK_ROWS rows of a head; the checkpoint stores the FP8 tables as the
# scoring parameters and the scales as persistent buffers (stored bytes: 8 heads x ceil(R / block) x 4 B, inside the
# 1 GiB allowance). The scoring lookup dequantizes the gathered rows. 0 keeps bf16 tables. Block 128: on run 89's
# trained tables (fp8_table_probe.py stats) the e4m3 relative L2 error is 2.54% per row, 2.64% per 128 rows and 2.65%
# per 1,024 rows (the 3-bit mantissa dominates); 128 rows store 73 MB of scales at 150B values.
HOSTMEM_FP8_BLOCK_ROWS = 128 if _r90_flag("FP8_CKPT", False) else 0   # off: BPB effect not measured
FP8_TABLE_MAX = 448.0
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
# 88: each block's gain is a vector with one entry per host-memory head (one per n-gram head and order) instead of a
# scalar: the block reads v + pad(concat_k g_k * mem_k) through its value-embedding path with lambda = (1, 1).
HOSTMEM_HEAD_GAINS = True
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
# Unique (head, row) keys per owner-update chunk: the chunk's rows, moments and gradients stay in L2.
HOSTMEM_CHUNK = 1024
# Gloo timeout of the update thread's barriers.
HOSTMEM_TIMEOUT_SECONDS = 1800
# Extra finalization reserve when host memory is on: drain the last update, copy and write 68.7 GB of bf16 tables
# (full-size CPU round trip: clone 2.4 s + save 43.6 s; the stop rule keeps the declared schedule horizon and ends
# training this much early, so the reserve must stay below 10% of the budget for the EMA tail to be sampled).
HOSTMEM_RESERVE_SECONDS = 200.0   # 88: run 79/55's reserve for the 152.7 GB table copy and save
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
# (88) Diagnostic, off unless the environment sets NAN_TRACE=<first update to print>: per update, max |x| of the
# host memory and of every block output, the local Muon gradient and the live weights per owner chunk; rank 0
# prints every traced update, and every rank prints in full when any value is non-finite. Updates before
# NAN_TRACE run untraced (the trace's reductions are not free at this HBM margin).
NAN_TRACE = int(os.environ.get("NAN_TRACE", "0"))
# (89) Health trace on every HEALTH_TRACE_EVERY-th update even without NAN_TRACE (~0.07 s per traced update): rank 0
# prints the same line plus the s1 range and the largest memory gain, so a spike can be attributed afterwards.
HEALTH_TRACE_EVERY = 100
_NAN_TRACE: list = []
_NAN_TRACE_ON = [False]   # set per update by the training loop: tracing runs only from update NAN_TRACE on
# (89) Diagnostic, off unless NAN_DUMP_STEP is set: rank 0 saves the last block's inputs, output and weights at that
# update to NAN_DUMP_DIR (support/replay_block89.py replays the block sub-op by sub-op on one core).
NAN_DUMP_STEP = int(os.environ.get("NAN_DUMP_STEP", "-1"))
_NAN_DUMP_ON = [False]
_OPSTATS_ON = [False]     # on while the last block runs at NAN_DUMP_STEP on rank 0: wrapped fused ops print stats
# (89) Diagnostic, off unless NAN_OPT_FROM is set: from that update the owner of the last block's mlp.c_fc chunk
# checks its master after the Anvil core and, the first time it is non-finite, saves the core's inputs to
# NAN_DUMP_DIR/owner-core-inputs.pt (the core is plain PyTorch and replays on CPU).
NAN_OPT_FROM = int(os.environ.get("NAN_OPT_FROM", "-1"))
_NAN_OPT_ON = [False]
_DUMP_PARAM_ID = [None]


def _opstats(v):
    if not isinstance(v, torch.Tensor) or not v.is_floating_point():
        return None
    bad = int((~torch.isfinite(v)).sum())
    top = float(_absmax(torch.nan_to_num(v, 0.0, 0.0, 0.0)))
    return f"{tuple(v.shape)}:{str(v.dtype).replace('torch.', '')}:max={top:.4g}:nonfinite={bad}"


def _install_opstats(names) -> None:
    """(89 diagnostic) Wrap fused autograd ops so that, while _OPSTATS_ON, each forward call prints its stats."""
    for name in names:
        cls = globals().get(name)
        if cls is None:
            continue
        orig = cls.apply

        def wrapped(*args, _name=name, _orig=orig):
            out = _orig(*args)
            if _OPSTATS_ON[0]:
                outs = out if isinstance(out, tuple) else (out,)
                ins = [st for st in map(_opstats, args) if st]
                print(f"opstats {_name} | in {ins} | out {[st for st in map(_opstats, outs) if st]}", flush=True)
            return out
        cls.apply = wrapped


def _absmax(t: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """max |t| as max(amax, -amin): no full-size abs() temporary (HBM has ~0.4 GiB spare at 26-28 blocks).
    Separate amax/amin reductions: aminmax took 13-17 s per update on the device (d26-long-02)."""
    hi = t.amax() if dim is None else t.amax(dim=dim)
    lo = t.amin() if dim is None else t.amin(dim=dim)
    return torch.maximum(hi.float(), -lo.float())


# (89) Gradient guard. nan03-01/dump03-02 (attempt 03 reproduced at update 416): every forward op of the last block
# was finite, but its whole mlp.c_fc.weight (7,077,888 values) was NaN after update 415's optimizer step: one
# non-finite gradient value reaches the Anvil/Muon orthogonalization, which mixes it into every entry of the matrix.
# Each optimizer input (Muon owner chunk, ZeRO table shards, small-parameter vector, host-memory gradient) gets its
# non-finite values replaced by 0 inside the already-compiled update graphs (as eager device ops the guard cost
# 0.48 s per update, guard03-01) and on the host update thread for the memory rows; counts accumulate in fp32
# device counters (approximate above 2**24) and are printed every HEALTH_TRACE_EVERY updates when non-zero.
GRAD_GUARD = True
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


def nan_trace_report(step: int, loss: float, optimizer, rank: int, model=None) -> None:
    mu = getattr(optimizer, "_muon", None)
    acts = torch.stack(_NAN_TRACE[:-1]).cpu() if mu is not None else torch.stack(_NAN_TRACE).cpu()
    grads = _NAN_TRACE[-1].cpu() if mu is not None else torch.zeros(0)
    live = _absmax(mu["live"].view(mu["count"], -1), dim=1).cpu() if mu is not None else torch.zeros(0)
    _NAN_TRACE.clear()
    # amax/amin skip NaN on the device when only part of a tensor is NaN (dump03-02): count non-finite values directly
    live_bad = int((~torch.isfinite(mu["live"])).sum()) if mu is not None else 0
    finite = math.isfinite(loss) and live_bad == 0 and bool(torch.isfinite(acts).all() and torch.isfinite(grads).all()
                                                            and torch.isfinite(live).all())
    if not finite or rank == 0:
        fmt = lambda t: " ".join(f"{v:.3g}" for v in t.tolist())  # noqa: E731
        scalars = ""
        if model is not None:
            with torch.no_grad():
                bs = model.scales().detach().float().cpu()
                gains = [b.attn.gain() for b in model.transformer.h if b.attn.mem_gain is not None]
                gmax = max(float(_absmax(g.detach())) for g in gains) if gains else 0.0
            s0, s1 = bs[:, 0], bs[:, 1]
            scalars = (f" | s0 {float(s0.min()):.3g}..{float(s0.max()):.3g} | s1 {float(s1.min()):.3g}..{float(s1.max()):.3g}"
                       f" | gain max {gmax:.3g}")
        print(f"nantrace rank {rank} step {step} loss {loss:.4f} finite {finite} | mem+blocks {fmt(acts)} "
              f"| grad {fmt(grads)} | live {fmt(live)} | live nonfinite {live_bad}{scalars}", flush=True)


# (89) Freeze each block's residual scale s0 at 1 in r = s0*(x + skip) + s1*x0. Every reader of the residual is
# RMS-normed, so the loss is almost invariant to s0 and AdamW (SCALAR_LR) lets it drift; the drift compounds over
# depth. nan28-01 (28 blocks, run 88 source) traced the residual max growing ~2.6-8x per block from block 9 and ~20%
# per update until NaN at update 229 (last block 7.35e15); run 88's 26-block four-hour run hit NaN at update 12,960.
# block_scales[:, 0] stays a parameter (checkpoint layout unchanged) but the forward ignores it, so it gets no gradient.
RESID_SCALE_FROZEN = True
# (90) Bounded learnable scalars, replacing the freeze above: the forward reads s0 = 0.25 + 1.35 * sigmoid(3a),
# s1 = 2 tanh(b / 2) and every memory gain as 50 tanh(c / 50) of the raw parameters a, b, c, so s0 stays in
# [0.25, 1.6] (run 87's learned s0 sat at 0.31-1.56), s1 in [-2, 2] (run 87: -0.21..0.99; run 89's frozen s0 pushed
# s1 to ~36) and the gains in [-50, 50] (run 89: ~200). Each map has slope 1 at initialization, so the scalar AdamW
# moves them as before until they approach a bound. The raw values are the checkpoint's parameters; the scoring
# forward applies the same maps. Probes may switch it off with R90_BOUNDED=0 (stored in the model config).
BOUNDED_SCALARS = _r90_flag("BOUNDED", True)
# (90) Memory routes beyond run 89's zero-padded value slots (the K*d = 512 rows fill heads 0-3 of layers 0-2, and
# gated copies of them the same heads of later layers). Every route reads mn = rms_norm(mem) over the 512 values
# (explicit eps, so bf16 training and fp32 scoring normalize alike; |mn| <= sqrt(512) bounds the FP8 input) through
# a zero-initialized matrix, so the initial model computes run 89's function and the rows keep learning through the
# existing direct path:
#   MEM_ATTN (R1): each block adds mn @ P_attn^T ([1536, 512], Muon) to its value input: all 12 heads read memory.
#   MEM_HEAD: a per-head gain vector h (8, zero-initialized, bounded like the block gains) adds pad(h_k * mem_k) to
#             the residual stream before the final norm and LM head (run 87a's route, gated).
#   MEM_MLP: each block adds mn @ M^T ([4608, 512], Muon) to its MLP hidden pre-activation, on the FP8 kernels
#            as extra contraction blocks of the first GEMM (one shared per-tensor W1/M scale).
MEM_ATTN = _r90_flag("MEM_ATTN", False)   # attn-01: -0.001 (noise), +40-60 ms
MEM_HEAD = _r90_flag("MEM_HEAD", False)   # head-01: early gain fades, +0.002 at 200-400
MEM_MLP = _r90_flag("MEM_MLP", False)   # mlp-01: +0.039 at 200-400, worsening
MEM_NORM_EPS = 1e-6


def mem_norm(mem_k: torch.Tensor) -> torch.Tensor:
    """(90) RMS-normed host-memory rows [B, T, K*d] read by the projection routes."""
    return F.rms_norm(mem_k, (mem_k.size(-1),), eps=MEM_NORM_EPS)


def _mem_attn_add(ve: torch.Tensor, mn: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """(90) ve + mn @ W^T for the R1 route, as one compiled graph per direction on the device (the eager Linear and add
    cost ~55 ms per update in launches over 20 blocks, attn-01)."""
    return ve + F.linear(mn, w.to(mn.dtype))


# (90) Run the R1 projection and its add as one compiled island on the device (same arithmetic as the eager path).
MEM_ATTN_COMPILED = _r90_flag("MEM_ATTN_COMPILED", True)


def _gated_mem_value(mem_k: torch.Tensor, g: torch.Tensor, width: int) -> torch.Tensor:
    """(90) pad(concat_k g_k * mem_k) to the value width: run 88's per-head gated memory as one graph."""
    b, t, kd = mem_k.shape
    k = g.shape[0]
    return F.pad((mem_k.view(b, t, k, kd // k) * g.view(1, 1, k, 1)).view(b, t, kd), (0, width - kd))


def _gated_mem_add(ve: torch.Tensor, mem_k: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """(90) ve + pad(concat_k g_k * mem_k), as one graph."""
    return ve + _gated_mem_value(mem_k, g, ve.shape[-1])


# (90) The per-head gated memory (and its add into the value embedding) as one compiled graph per block on the
# device, instead of ~5 eager launches each way per block (view, scale, pad, add).
GATED_MEM_COMPILED = _r90_flag("GATED_MEM_COMPILED", False)   # off in the 4 h source: bounded-02 ran the eager path
# (90) The plain per-head gated memory on the memgate NKI kernels with a constant zero gate (2 sigmoid(0) = 1 exactly):
# 17 blocks forward + backward 47 ms against 167 ms through the compiled XLA graph (check_memgate.py, one core).
GATED_MEM_KERNEL = _r90_flag("GATED_MEM_KERNEL", False)   # off in the 4 h source: not yet run in a full probe
_ZERO_GATE: dict = {}


def _zero_gate(k: int, device) -> torch.Tensor:
    """(90) Constant fp32 [2, k] zero gate scalars per device (no gradient)."""
    key = (k, str(device))
    if key not in _ZERO_GATE:
        _ZERO_GATE[key] = torch.zeros(2, k, dtype=torch.float32, device=device)
    return _ZERO_GATE[key]


def _no_rng_linear(fan_in: int, fan_out: int) -> nn.Module:
    """(90) A Linear built without consuming the global RNG, so every pre-existing initial weight stays as in 89."""
    with torch.random.fork_rng(devices=[]):
        return Linear(fan_in, fan_out, bias=False)


def _r90_float(name: str, default: float) -> float:
    """(90) Numeric probe override (R90_<name>); stored in GPTConfig like the switches."""
    value = os.environ.get(f"R90_{name}")
    return default if value is None else float(value)


# (90) Bounds (s0 low, s0 high, s1, memory gains), saved in GPTConfig.scalar_bounds; idea C probes other bounds.
SCALAR_BOUNDS = (_r90_float("S0_LO", 0.25), _r90_float("S0_HI", 1.6), _r90_float("S1_BOUND", 2.0),
                 _r90_float("GAIN_BOUND", 50.0))
S0_SLOPE = 3.0


def scale_raw_init(bounds) -> tuple[float, float]:
    """(90) Raw (s0, s1) parameters whose bounded maps give s0 = 1, s1 = 0.05."""
    lo, hi, s1b, _ = bounds
    return math.log((1.0 - lo) / (hi - 1.0)) / S0_SLOPE, s1b * math.atanh(0.05 / s1b)


def bounded_scales(raw: torch.Tensor, bounds=SCALAR_BOUNDS) -> torch.Tensor:
    """(90) [L, 2] block scales (s0, s1) from their raw parameters."""
    lo, hi, s1b, _ = bounds
    s0 = lo + (hi - lo) * torch.sigmoid(S0_SLOPE * raw[:, :1])
    s1 = s1b * torch.tanh(raw[:, 1:] / s1b)
    return torch.cat([s0, s1], dim=1)


def bounded_gain(raw: torch.Tensor, bound: float = SCALAR_BOUNDS[3]) -> torch.Tensor:
    """(90) Memory gain in [-bound, bound] from its raw parameter (slope 1 at 0)."""
    return bound * torch.tanh(raw / bound)


# (90) Idea A: context-gated memory (Engram-style, scalars only). Each block with memory gains multiplies memory head k
# by gate_k(t) = 2 sigmoid(c_k * <rms(x_t[64k:64k+64]), rms(mem_{t,k})> / 8 + d_k): the residual entering the block decides
# per token how much of the (possibly hash-collided) row to read. c = d = 0 at init, so the gate is 1 and the initial
# function is unchanged. 2 scalars per head per block (scalar AdamW group). The gate reads x without a gradient into
# it (x is trained by its own paths; this keeps the backward to one memory-bound kernel without a full-width dx);
# the scalars, gains and memory rows get exact gradients. On the device: memgate_fwd / memgate_bwd NKI kernels.
MEM_CTX_GATE = _r90_flag("MEM_CTX_GATE", False)
# (90) Idea B: learned U-net skip weights: r = s0 (x + w skip) + s1 x0 with w = 2 sigmoid(2 a) in [0, 2], a = 0 -> w = 1
# (slope 1 at init), one per decoder block that reads a skip.
SKIP_WEIGHTS = _r90_flag("SKIP_WEIGHTS", False)


def _ctx_gated_mem(x: torch.Tensor, mem_k: torch.Tensor, g: torch.Tensor, cd: torch.Tensor, width: int,
                   ve: torch.Tensor | None = None) -> torch.Tensor:
    """(90) idea A: [ve +] pad(concat_k g_k * gate_k(t) * mem_k) with the context gate above, as one graph."""
    b, t, kd = mem_k.shape
    k = g.shape[0]
    d = kd // k
    # the gate reads the block input without a gradient into it (as the device kernels)
    xs = F.rms_norm(x.detach()[..., :kd].reshape(b, t, k, d), (d,), eps=MEM_NORM_EPS)
    ms = F.rms_norm(mem_k.reshape(b, t, k, d), (d,), eps=MEM_NORM_EPS)
    score = (xs * ms).sum(-1) * d ** -0.5                                   # [B, T, K]
    gate = 2.0 * torch.sigmoid(cd[0].to(score.dtype) * score + cd[1].to(score.dtype))
    out = (mem_k.view(b, t, k, d) * (gate * g.to(gate.dtype)).unsqueeze(-1).to(mem_k.dtype)).view(b, t, kd)
    out = F.pad(out, (0, width - kd))
    return out if ve is None else ve + out


def _skip_scaled(skip: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """(90) idea B: w * skip, w = 2 sigmoid(2 a)."""
    return skip * (2.0 * torch.sigmoid(2.0 * a)).to(skip.dtype)


def _ctx_gate_parts(x, mem_k, g, cd):
    """(90) idea A forward pieces in fp32: normed slices, score, sigmoid and gate per [B, T, K]."""
    b, t, kd = mem_k.shape
    k = g.shape[0]
    d = kd // k
    xk = x[..., :kd].reshape(b, t, k, d).float()
    mk = mem_k.reshape(b, t, k, d).float()
    xr = torch.rsqrt(xk.square().mean(-1, keepdim=True) + MEM_NORM_EPS)
    mr = torch.rsqrt(mk.square().mean(-1, keepdim=True) + MEM_NORM_EPS)
    xs, ms = xk * xr, mk * mr
    score = (xs * ms).sum(-1) * d ** -0.5
    sig = torch.sigmoid(cd[0].float() * score + cd[1].float())
    return xk, mk, xr, mr, xs, ms, score, sig


def _ctx_gate_fwd(x, mem_k, g, cd, ve, width: int):
    """(90) idea A: [ve +] pad(concat_k g_k * 2 sigmoid(c_k s_k + d_k) * mem_k), s_k = <rms(x_k), rms(mem_k)> / sqrt(d)."""
    b, t, kd = mem_k.shape
    _, mk, _, _, _, _, _, sig = _ctx_gate_parts(x, mem_k, g, cd)
    out = (mk * (2.0 * sig * g.float()).unsqueeze(-1)).to(mem_k.dtype).view(b, t, kd)
    out = F.pad(out, (0, width - kd))
    return out if ve is None else ve + out


def _ctx_gate_bwd(x, mem_k, g, cd, dout):
    """(90) idea A backward by recomputation (nothing but references saved): grads for x, mem_k, g, cd."""
    b, t, kd = mem_k.shape
    k = g.shape[0]
    d = kd // k
    xk, mk, xr, mr, xs, ms, score, sig = _ctx_gate_parts(x, mem_k, g, cd)
    gate = 2.0 * sig
    dk = dout[..., :kd].reshape(b, t, k, d).float()
    gf = g.float()
    pm = (dk * mk).sum(-1)                                        # <dout_k, mem_k>
    dg = (gate * pm).sum(dim=(0, 1))
    dz = gf * pm * 2.0 * sig * (1.0 - sig)
    dc = (dz * score).sum(dim=(0, 1))
    dd = dz.sum(dim=(0, 1))
    ds = (dz * cd[0].float()).unsqueeze(-1) * d ** -0.5
    dxs, dms = ds * ms, ds * xs
    dxk = xr * (dxs - xs * (dxs * xs).mean(-1, keepdim=True))
    dmk = mr * (dms - ms * (dms * ms).mean(-1, keepdim=True)) + dk * (gf * gate).unsqueeze(-1)
    dx = F.pad(dxk.reshape(b, t, kd), (0, x.shape[-1] - kd)).to(x.dtype)
    return dx, dmk.reshape(b, t, kd).to(mem_k.dtype), dg.to(g.dtype), torch.stack([dc, dd]).to(cd.dtype)


class _CtxGate(torch.autograd.Function):
    """(90) idea A on the device: memgate_fwd / memgate_bwd NKI kernels (both cores of the rank). Saves references to
    x (kept by its mix-norm anyway) and the shared memory rows only; the backward recomputes the gate."""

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


PREWARM_COLLECTIVES = True   # (88) load the per-update collectives before activations fill HBM
# Head merge (+XSA) fused into an FP8 out-projection that reads the PM attention output.
PROJ8_PM = False
# Embedding-table gradients (wte + value embeddings) on FP8 double-row one-hot GEMMs.
EMB_BWD_FP8 = True
# Attention backward keeps dK/dV accumulators in PSUM across query groups.
ATTN_BWD_PSUM = True
# 88: the attention backward rebuilds Q^T, K^T, V^T in SBUF (fa_attn_bwd_pm3) instead of the forward saving them:
# 3 x 50 MB less per layer at device batch 16 (4.2 GB at 28 layers), same values (exact TensorE transposes).
ATTN_RECOMPUTE_T = _r90_flag("ATTN_RECOMPUTE_T", _r90_flag("LEVERS", True))   # (90) R90_LEVERS=0: speed probe without 88's HBM levers
# 88: the backward rebuilds the RMSNorm outputs h = bf16(r * rstd) (QKV input) and h2 (MLP input) from the r / rstd
# that the norm backward keeps anyway, instead of saving both [N, C] bf16 tensors per layer (2 x 50 MB per layer).
NORM_RECOMPUTE = _r90_flag("NORM_RECOMPUTE", _r90_flag("LEVERS", True))
# 88: LM head cross-entropy in HEAD_CHUNKS row chunks; the backward recomputes each chunk's logits, so no
# [N, V] logits / gradient pair (2 x 1 GiB at device batch 16) stays alive.
HEAD_CHUNKS = 4 if _r90_flag("HEAD_CHUNKS", _r90_flag("LEVERS", True)) else 1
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
    # (90) feature switches, saved with the checkpoint so the scoring forward matches training
    bounded_scalars: bool = False
    mem_attn_proj: bool = False
    mem_head_gain: bool = False
    mem_mlp: bool = False
    hostmem_fp8_block: int = 0
    scalar_bounds: tuple = (0.25, 1.6, 2.0, 50.0)
    mem_ctx_gate: bool = False
    skip_weights: bool = False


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
        # (90) MEM_MLP: zero-initialized memory -> hidden pre-activation matrix
        self.mem_fc = (_no_rng_linear(config.hostmem_heads * config.hostmem_dim, 3 * config.n_embd)
                       if config.mem_mlp else None)

    def forward(self, x: torch.Tensor, mn: torch.Tensor | None = None) -> torch.Tensor:
        if mn is not None:
            return self.eager_forward(x, mn)
        if self.compiled_forward is not None:
            return self.compiled_forward(x)
        return self.eager_forward(x)

    def eager_forward(self, x: torch.Tensor, mn: torch.Tensor | None = None) -> torch.Tensor:
        h = self.c_fc(x)
        if mn is not None:   # (90) MEM_MLP: memory into the hidden pre-activation
            h = h + self.mem_fc(mn)
        return self.c_proj(F.relu(h).square())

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
    # (88) (r, rstd) of the preceding mix-norm, handed to the next QKV call so its backward rebuilds x (one call).
    norm_src = ()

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
        self.bounded = config.bounded_scalars
        self.gain_bound = tuple(config.scalar_bounds)[3]
        # (90) R1: zero-initialized memory -> value projection for all heads
        self.mem_proj = (_no_rng_linear(config.hostmem_heads * config.hostmem_dim, config.n_embd)
                         if config.mem_attn_proj else None)
        self.mem_gain = (nn.Parameter(torch.zeros(config.hostmem_heads if HOSTMEM_HEAD_GAINS else 1))
                         if HOSTMEM_ALL_LAYERS and config.hostmem_heads
                         and layer_idx >= n_ve else None)
        # (90) idea A: context-gate scalars (c_k, d_k) for this block's memory heads
        self.mem_ctx = (nn.Parameter(torch.zeros(2, config.hostmem_heads))
                        if config.mem_ctx_gate and self.mem_gain is not None else None)

    def gain(self) -> torch.Tensor:
        """(90) The memory gain the forward uses: bounded when the model config says so."""
        return bounded_gain(self.mem_gain, self.gain_bound) if self.bounded else self.mem_gain

    def ve_lam(self):
        """(lambda_v, lambda_ve) for the value mix: the value-embedding gains, or (1, mem_gain) for a block whose
        only value input is the host memory (87c)."""
        if self.ve_lambdas is not None:
            return self.ve_lambdas
        if HOSTMEM_HEAD_GAINS:      # 88: the gains already scale the memory input (gated_mem)
            return torch.ones(2, dtype=self.mem_gain.dtype, device=self.mem_gain.device)
        return torch.cat((torch.ones_like(self.mem_gain), self.gain()))

    def gated_mem(self, mem_k: torch.Tensor, width: int, gain: torch.Tensor | None = None) -> torch.Tensor:
        """(88) [B, T, K*d] host-memory rows scaled per head by mem_gain, zero-padded to the value width. (90) gain:
        this block's gains already bounded and cast by GPT.forward (one stacked map for all blocks)."""
        b, t, kd = mem_k.shape
        k = self.mem_gain.shape[0]
        g = (self.gain().to(mem_k.dtype) if gain is None else gain).view(1, 1, k, 1)
        return F.pad((mem_k.view(b, t, k, kd // k) * g).view(b, t, kd), (0, width - kd))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):
        return self.eager_forward(x, cos, sin, ve)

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

    def pm_heads(self, x: torch.Tensor, ve: torch.Tensor | None = None, nr=None, nrstd=None) -> torch.Tensor:
        """(82) The PM attention output y [B, H, T, D] of eager_forward's PM path, before the projection.
        (88) nr, nrstd: the mix-norm's r and rstd, from which the backward rebuilds x instead of saving it."""
        b, t, c = x.shape
        cos2d, sin2d = self.rope_tables
        q, k, v = _Fp8QkvRopePM.apply(x.reshape(b * t, c), self.c_qkv.weight,
                                      None if ve is None else ve.reshape(b * t, c), None if ve is None else self.ve_lam(),
                                      cos2d, sin2d, nr, nrstd)
        return _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(self.head_dim))

    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):
        # `b, t, c` are still needed by the out-projection reshape below.
        b, t, c = x.shape
        if (self.use_nki_merge and x.device.type == "neuron" and self.use_fp8_qkv and QKV_ROPE_FUSED
                and self.rope_tables is not None and self.rope_tables[0].shape[0] == t):
            cos2d, sin2d = self.rope_tables
            qkv_fn = _Fp8QkvRopePM if ATTN_PM else _Fp8QkvRope
            norm_src = self.norm_src if ATTN_PM else ()
            self.norm_src = ()
            q, k, v = qkv_fn.apply(x.reshape(b * t, c), self.c_qkv.weight,
                                   None if ve is None else ve.reshape(b * t, c), None if ve is None else self.ve_lam(),
                                   cos2d, sin2d, *norm_src)
            attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.head_dim)
            if ATTN_PM:
                y = _FastAttentionPM.apply(q, k, v, attn_scale)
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
            y = _FastAttention.apply(q, k, v, attn_scale)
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
    # (90) idea A: context-gated memory, forward and backward (one 128-row slot per partition per iteration)
    # ----------------------------------------------------------------------------
    MG_EPS = 1e-6   # = MEM_NORM_EPS

    def _mg_stats(xs, ms, K, Dh, eps_t, cdb):
        """Per row and memory head k: score_k = <rms(x_k), rms(m_k)> / sqrt(Dh) and sig_k = sigmoid(c_k score_k + d_k);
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
        nisa.tensor_scalar(dst=sc, data=sc, op0=nl.multiply, operand0=float(Dh) ** -0.5)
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
        """out = [ve +] pad(concat_k g_k * 2 sigmoid(c_k s_k + d_k) * m_k) with s_k = <rms(x_k), rms(m_k)> / sqrt(Dh),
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
            # ds = dz c / sqrt(Dh); dm = (ds mr xr) x - (ds mr^2 s / sqrt(Dh)) m + coef dout
            ds = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ds, data1=dz, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
            nisa.tensor_scalar(dst=ds, data=ds, op0=nl.multiply, operand0=float(Dh) ** -0.5)
            a = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=ds, data2=mr, op=nl.multiply)
            bm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bm, data1=a, data2=mr, op=nl.multiply)
            nisa.tensor_tensor(dst=bm, data1=bm, data2=sc, op=nl.multiply)
            nisa.tensor_scalar(dst=bm, data=bm, op0=nl.multiply, operand0=-(float(Dh) ** -0.5))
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
        """(90) Broadcast fp32 s[0:3] (s0, s1, w) into a [128, 3] SBUF tile."""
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
                                      op1=nl.add, operand1=x_sb)   # (90) x + w*skip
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
        """(90) idea B: mix_norm_fwd with a skip weight, r = bf16(s0*(x + w*skip) + s1*x0); s: fp32 [3] (s0, s1, w).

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
        # (90) t = bf16(x + w*skip), as the forward
        nisa.scalar_tensor_tensor(dst=t_sb, data=sk_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 2:3],
                                  op1=nl.add, operand1=t_sb)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)

        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)

        # #8: pending gradients of the same tensors from later layers are added here in fp32,
        # before the single bf16 rounding, instead of by separate autograd adds.
        # (90) decoder blocks: no pending gradient for x (only encoder outputs are skip sources)
        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        # (90) dskip = bf16(s0 w g)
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
        # (90) dw partials: sum g * skip (dw = s0 * total)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=sk_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add,
                               reduce_res=part_sk[0:P_TILE, nl.ds(part_col, 1)])



    @nki.jit
    def mix_norm_bwd4w(dh, dr_in, r, rstd, x, skip, x0, s, acc_x0):
        """(90) idea B: backward of mix_norm_fwd_w for a decoder block (skip present, no pending gradient for x, x is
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


class _MixNorm(torch.autograd.Function):
    """r = s0*(x + skip) + s1*x0 and h = rms_norm(r), as one fused NKI kernel pair."""

    @staticmethod
    def forward(ctx, x, x0, skip, s):
        s = s.contiguous()
        r, h, rstd = mix_norm_fwd[2](x, x0, skip, s)
        ctx.has_skip = skip is not None
        ctx.keys = (x.data_ptr(), x0.data_ptr(), None if skip is None else skip.data_ptr())
        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, r, rstd)
        ctx.mark_non_differentiable(rstd)
        return r, h, rstd

    @staticmethod
    def backward(ctx, dr, dh, _drstd=None):
        x, x0, skip, s, r, rstd = ctx.saved_tensors
        return _mix_norm_backward(ctx.keys, ctx.has_skip, x, x0, skip, s, r, rstd, dr, dh)


class _MixNormW(torch.autograd.Function):
    """(90) idea B: _MixNorm with a learned skip weight, r = s0*(x + w*skip) + s1*x0, on mix_norm_fwd_w /
    mix_norm_bwd4w (the weight lives in the kernels' scalar tile: nothing new is stored). Decoder blocks only: x has no
    pending gradient (only encoder outputs are skip sources); the skip's gradient w*dt is handed on through
    _GRAD_PENDING like _MixNorm's dt (GRAD_ACC_FUSED)."""

    @staticmethod
    def forward(ctx, x, x0, skip, s3):
        s3 = s3.contiguous()   # fp32 [3] (s0, s1, w), built once per forward for all decoder blocks
        r, h, rstd = mix_norm_fwd_w[2](x, x0, skip, s3)
        ctx.keys = (x.data_ptr(), x0.data_ptr(), skip.data_ptr())
        ctx.save_for_backward(x, x0, skip, s3, r, rstd)
        ctx.mark_non_differentiable(rstd)
        return r, h, rstd

    @staticmethod
    def backward(ctx, dr, dh, _drstd=None):
        x, x0, skip, s3, r, rstd = ctx.saved_tensors
        kx, kx0, ksk = ctx.keys
        if not GRAD_ACC_FUSED or kx == kx0 or ("x", kx) in _GRAD_PENDING:
            raise RuntimeError("(90) _MixNormW expects GRAD_ACC_FUSED, a decoder block and no pending gradient for x")
        acc_x0 = _GRAD_PENDING.pop(("x0", kx0), None)
        dt, dsk, dx0, ds3 = mix_norm_bwd4w[2](dh.contiguous(), dr.contiguous(), r, rstd, x, skip, x0, s3, acc_x0)
        _GRAD_PENDING[("x0", kx0)] = dx0
        _GRAD_PENDING[("x", ksk)] = dsk
        return dt, None, None, ds3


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

def _renorm(r: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """(88) bf16(r * rstd) as the NKI norm kernels form h (fp32 product, one rounding), rows of r [N, C], rstd [N, 1]."""
    return (r.float() * rstd).to(r.dtype)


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


class _HeadCE(torch.autograd.Function):
    """mean softcapped CE of lm_head(norm(x)): fused NKI GEMM + log-sum-exp forward."""

    @staticmethod
    def forward(ctx, x, weight, targets):
        xn, wT = _compiled("head_prep", _head_prep)(x, weight)
        logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
        dx, dw = _compiled("head_bwd", _head_bwd)(dz, x, weight)
        return dx, dw, None


class _HeadCEChunked(torch.autograd.Function):
    """(88) _HeadCE over HEAD_CHUNKS equal row chunks: the forward keeps only lse (fp32 [N]); the backward recomputes
    each chunk's logits with the same fused kernel, so at most one chunk's [rows, V] logits and gradient are alive.
    Loss = mean of the chunk means (equal chunks); dW sums the chunks in fp32."""

    @staticmethod
    def forward(ctx, x, weight, targets):
        xf = x.reshape(-1, x.size(-1))
        t32 = targets.reshape(-1).to(torch.int32)
        n = xf.shape[0]
        rows = n // HEAD_CHUNKS
        loss = None
        lses = []
        for i in range(HEAD_CHUNKS):
            xn, wT = _compiled("head_prep", _head_prep)(xf[i * rows:(i + 1) * rows], weight)
            logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
            part = _compiled("head_loss", _head_loss)(logits, lse, t32[i * rows:(i + 1) * rows])
            loss = part if loss is None else loss + part
            lses.append(lse)
            del logits
        ctx.save_for_backward(xf, weight, t32, *lses)
        ctx.x_shape = x.shape
        return loss / HEAD_CHUNKS

    @staticmethod
    def backward(ctx, gout):
        xf, weight, t32, *lses = ctx.saved_tensors
        n = xf.shape[0]
        rows = n // HEAD_CHUNKS
        gscale = (gout.float() / n).reshape(1)
        dxs, dw = [], None
        for i in range(HEAD_CHUNKS):
            xc = xf[i * rows:(i + 1) * rows]
            xn, wT = _compiled("head_prep", _head_prep)(xc, weight)
            logits, _ = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
            dz = softcap_ce_bwd3[2](logits, t32[i * rows:(i + 1) * rows], lses[i], gscale, LOGIT_SOFTCAP, chunk=2048)
            del logits
            dx, dwc = _compiled("head_bwd", _head_bwd)(dz, xc, weight)
            dxs.append(dx)
            dw = dwc if dw is None else dw + dwc
        return torch.cat(dxs).view(ctx.x_shape), dw, None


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
    def mlp8m_fwd_y(x, xm, resid, w1, wm, w2, scales):
        """(90) mlp8_fwd_y with the memory route: the first GEMM contracts [x | xm] against [W1 | M] (M, the
        [H, 512] memory matrix, adds 4 contraction blocks; one W1/M scale, xm bounded like x by its RMS norm),
        so h = x W1^T + xm M^T before the relu. Same instructions otherwise."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        CM = xm.shape[1]  # (90) memory width 512
        KT = KB + CM // _M8_P  # x blocks, then memory blocks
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
            (_M8_P, KT, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = [W1 | M][n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            wmn = nl.ndarray((_M8_P, CM), dtype=wm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wmn, src=wm[nt * _M8_P : (nt + 1) * _M8_P, 0:CM]
            )
            for g0 in range(0, KT, 8):
                m = min(8, KT - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    kb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=(wn[0:_M8_P, kb * _M8_P : (kb + 1) * _M8_P] if kb < KB
                              else wmn[0:_M8_P, (kb - KB) * _M8_P : (kb - KB + 1) * _M8_P]),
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
            xms = nl.ndarray((_M8_P, CM), dtype=xm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xms, src=xm[m0 : m0 + _M8_P, 0:CM])
            xt = nl.ndarray((_M8_P, KT, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KT, 8):
                m = min(8, KT - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    kb = g0 + i
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=(xs[0:_M8_P, kb * _M8_P : (kb + 1) * _M8_P] if kb < KB
                              else xms[0:_M8_P, (kb - KB) * _M8_P : (kb - KB + 1) * _M8_P]),
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KT // 2):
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
    def mlp8m_hidden(x, xm, w1, wm, scales):
        """(90) mlp8_hidden for the memory route: r = relu(x W1^T + xm M^T) exactly as mlp8m_fwd_y computes it."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        CM = xm.shape[1]  # (90) memory width 512
        KT = KB + CM // _M8_P  # x blocks, then memory blocks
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
            (_M8_P, KT, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = [W1 | M][n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            wmn = nl.ndarray((_M8_P, CM), dtype=wm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wmn, src=wm[nt * _M8_P : (nt + 1) * _M8_P, 0:CM]
            )
            for g0 in range(0, KT, 8):
                m = min(8, KT - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    kb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=(wn[0:_M8_P, kb * _M8_P : (kb + 1) * _M8_P] if kb < KB
                              else wmn[0:_M8_P, (kb - KB) * _M8_P : (kb - KB + 1) * _M8_P]),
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
            xms = nl.ndarray((_M8_P, CM), dtype=xm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xms, src=xm[m0 : m0 + _M8_P, 0:CM])
            xt = nl.ndarray((_M8_P, KT, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KT, 8):
                m = min(8, KT - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    kb = g0 + i
                    nisa.nc_transpose(
                        dst=tpx[0:_M8_P, i, 0:_M8_P],
                        data=(xs[0:_M8_P, kb * _M8_P : (kb + 1) * _M8_P] if kb < KB
                              else xms[0:_M8_P, (kb - KB) * _M8_P : (kb - KB + 1) * _M8_P]),
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            # GEMM1 + relu epilogue: r [m, n]
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KT // 2):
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


_COMPILED_FP8_PREP = None
_COMPILED_FP8_BWD = None
# FP8 weight preps for every layer, refreshed once per training forward (weights only change
# at the optimizer step): one compiled launch instead of two per layer. Keyed by parameter id.
_FP8_PREP_CACHE: dict = {}
_COMPILED_FP8_PREP_ALL = None


def _fp8_prep_all(qkv_ws, fc_ws, proj_ws, attn_proj_ws, mem_ws=()):
    """Same arithmetic as `_fp8_lin_prep` / `_fp8_mlp_prep`, for all layers in one graph, plus the bf16
    attention out-projection weights read by the fused projection kernels. (90) With memory matrices the MLP preps
    are `_fp8_mlpm_prep` (W1 and M share one scale)."""
    mlp = ([_fp8_mlpm_prep(a, m, b) for a, m, b in zip(fc_ws, mem_ws, proj_ws)] if mem_ws
           else [_fp8_mlp_prep(a, b) for a, b in zip(fc_ws, proj_ws)])
    return ([_fp8_lin_prep(w) for w in qkv_ws], mlp, [w.to(torch.bfloat16) for w in attn_proj_ws])


def _fp8_mlpm_prep(w1: torch.Tensor, wm: torch.Tensor, w2: torch.Tensor):
    """(90) `_fp8_mlp_prep` for [W1 | M]: one per-tensor scale from the larger of the two maxima (the kernels
    contract both in one PSUM accumulation, dequantized once)."""
    a, m, b = w1.to(torch.bfloat16), wm.to(torch.bfloat16), w2.to(torch.bfloat16)
    s1 = 240.0 / torch.maximum(a.float().abs().amax(), m.float().abs().amax()).clamp_min(1e-30)
    s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
    return a, m, b, torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float()


def _mem_mlp_bwd(dh, xm, wm):
    """(90) Memory-route gradients from the hidden pre-activation gradient dh [N, H]: dxm = dh M (bf16) and
    dM = dh^T xm (fp32 partial sums over WGRAD_ROW_BLOCK row blocks, as `_fp8_mlp_bwd`)."""
    rows = dh.shape[0]
    dxm = dh @ wm
    if rows <= WGRAD_ROW_BLOCK or rows % WGRAD_ROW_BLOCK:
        return dxm, (dh.t() @ xm).float()
    dwm = None
    for i in range(0, rows, WGRAD_ROW_BLOCK):
        j = i + WGRAD_ROW_BLOCK
        part = (dh[i:j].t() @ xm[i:j]).float()
        dwm = part if dwm is None else dwm + part
    return dxm, dwm


@torch.no_grad()
def refresh_fp8_preps(blocks) -> None:
    """Recompute the cached FP8 weight copies/scales for the current weights."""
    if _COMPILED_FP8_PREP_ALL is None:
        return
    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    mem = [b.mlp.mem_fc.weight for b in blocks if b.mlp.mem_fc is not None]
    if mem and len(mem) != len(blocks):
        raise ValueError("(90) the memory MLP route is all blocks or none")
    lin, mlp, attn_bf16 = (_COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj, mem) if mem
                           else _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj))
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
        if MLP_RECOMPUTE_HIDDEN:
            y = mlp8_fwd_y[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, w1b, w2b, sc)
        else:
            y, r = mlp8_fwd[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, r, w1b, w2b, sc)
        ctx.w1, ctx.w2 = w1, w2
        return y

    @staticmethod
    def backward(ctx, dy):
        if MLP_RECOMPUTE_HIDDEN:
            x, w1b, w2b, sc = ctx.saved_tensors
            r = mlp8_hidden[2](x, w1b, sc)
        else:
            x, r, w1b, w2b, sc = ctx.saved_tensors
        g = dy.contiguous()
        dx, dh = mlp8_bwd_lean[2](g, r, w1b, w2b, sc)
        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
        return dx, dy, _wgrad_out(ctx.w1, dw1), _wgrad_out(ctx.w2, dw2)


class _Fp8MlpMem(torch.autograd.Function):
    """(90) _Fp8Mlp with the memory route: resid + MLP(x) where the hidden pre-activation adds xm M^T
    (mlp8m kernels; MLP_RECOMPUTE_HIDDEN). xm [N, 512] is the RMS-normed memory, M the [H, 512] matrix."""

    @staticmethod
    def forward(ctx, x, resid, w1, w2, xm, wm):
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, wmb, w2b, sc = cached if cached is not None else _compiled("fp8_mlpm_prep", _fp8_mlpm_prep)(w1, wm, w2)
        y = mlp8m_fwd_y[2](x, xm, resid, w1b, wmb, w2b, sc)
        ctx.save_for_backward(x, xm, w1b, wmb, w2b, sc)
        ctx.ws = (w1, w2, wm)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, xm, w1b, wmb, w2b, sc = ctx.saved_tensors
        r = mlp8m_hidden[2](x, xm, w1b, wmb, sc)
        g = dy.contiguous()
        dx, dh = mlp8_bwd_lean[2](g, r, w1b, w2b, sc)
        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
        dxm, dwm = _compiled("mem_mlp_bwd", _mem_mlp_bwd)(dh, xm, wmb)
        w1, w2, wm = ctx.ws
        return dx, dy, _wgrad_out(w1, dw1), _wgrad_out(w2, dw2), dxm, _wgrad_out(wm, dwm)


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


    @nki.jit
    def fa_attn_fwd_pm2(q, k, v, scale):
        """(88) fa_attn_fwd_pm without the Q^T, K^T, V^T outputs: the transposes stay in SBUF and fa_attn_bwd_pm3
        rebuilds them, so no layer keeps 3 x [BH, D, S] bf16 for the backward. Returns PM o and lse."""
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
            _pm_te_transpose(qT, q_nat, NT, D, q.dtype)
            _pm_te_transpose(kT, k_nat, NT, D, q.dtype)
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


    @nki.jit
    def fa_attn_bwd_pm3(q, k, v, o, dy, lse, scale):
        """(88) fa_attn_bwd_pm2 that rebuilds Q^T, K^T and V^T in SBUF from the PM q, k, v with the forward's own
        exact TensorE transposes (_pm_te_transpose) instead of reading copies saved by the forward."""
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
            v_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            _pm_te_transpose(qT, q_nat, NQ, D, q.dtype)
            _pm_te_transpose(kT, k_nat, NQ, D, q.dtype)
            _pm_te_transpose(vT, v_nat, NQ, D, q.dtype)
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
        out = mlp8_fwd_y[2](h2, r2, w1b, w2b, sc)
        ctx.renorm = NORM_RECOMPUTE
        ctx.save_for_backward(y, wpb, r2, *(() if ctx.renorm else (h2,)), rstd, w1b, w2b, sc)
        ctx.ws = (wp, w1, w2)
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.renorm:
            y, wpb, r2, rstd, w1b, w2b, sc = ctx.saved_tensors
            h2 = _compiled("renorm", _renorm)(r2, rstd)
        else:
            y, wpb, r2, h2, rstd, w1b, w2b, sc = ctx.saved_tensors
        g = dout.contiguous()
        rr = mlp8_hidden[2](h2, w1b, sc)
        dx, dh = mlp8_bwd_lean[2](g, rr, w1b, w2b, sc)
        dw1, dw2 = _COMPILED_FP8_BWD(g, h2, rr, dh)
        ga = (add_norm_bwd3 if NORM_BWD_V3 else add_norm_bwd)[2](dx, g, r2, rstd)
        dy_pm, dwp = proj_pm_bwd[2](ga, y, wpb)
        wp, w1, w2 = ctx.ws
        return dy_pm, _wgrad_out(wp, dwp), ga, _wgrad_out(w1, dw1), _wgrad_out(w2, dw2)


class _ProjAddNormMlpMem(torch.autograd.Function):
    """(90) _ProjAddNormMlp with the memory route on the MLP's first GEMM (mlp8m kernels; see _Fp8MlpMem)."""

    @staticmethod
    def forward(ctx, y, wp, r, w1, w2, xm, wm):
        wpb = _FP8_PREP_CACHE.get(id(wp))
        if wpb is None:
            wpb = wp.to(torch.bfloat16)
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, wmb, w2b, sc = cached if cached is not None else _compiled("fp8_mlpm_prep", _fp8_mlpm_prep)(w1, wm, w2)
        r2, h2, rstd = proj_addnorm_pm_fwd[2](y, wpb, r)
        out = mlp8m_fwd_y[2](h2, xm, r2, w1b, wmb, w2b, sc)
        ctx.renorm = NORM_RECOMPUTE
        ctx.save_for_backward(y, wpb, r2, *(() if ctx.renorm else (h2,)), rstd, xm, w1b, wmb, w2b, sc)
        ctx.ws = (wp, w1, w2, wm)
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.renorm:
            y, wpb, r2, rstd, xm, w1b, wmb, w2b, sc = ctx.saved_tensors
            h2 = _compiled("renorm", _renorm)(r2, rstd)
        else:
            y, wpb, r2, h2, rstd, xm, w1b, wmb, w2b, sc = ctx.saved_tensors
        g = dout.contiguous()
        rr = mlp8m_hidden[2](h2, xm, w1b, wmb, sc)
        dx, dh = mlp8_bwd_lean[2](g, rr, w1b, w2b, sc)
        dw1, dw2 = _COMPILED_FP8_BWD(g, h2, rr, dh)
        dxm, dwm = _compiled("mem_mlp_bwd", _mem_mlp_bwd)(dh, xm, wmb)
        ga = (add_norm_bwd3 if NORM_BWD_V3 else add_norm_bwd)[2](dx, g, r2, rstd)
        dy_pm, dwp = proj_pm_bwd[2](ga, y, wpb)
        wp, w1, w2, wm = ctx.ws
        return (dy_pm, _wgrad_out(wp, dwp), ga, _wgrad_out(w1, dw1), _wgrad_out(w2, dw2), dxm,
                _wgrad_out(wm, dwm))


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
        dy_pm, dw = proj_pm_bwd[2](dout.reshape(-1, dout.shape[-1]).contiguous(), y, wb)
        return dy_pm, _wgrad_out(ctx.w, dw)


class _Fp8QkvRopePM(torch.autograd.Function):
    """_Fp8QkvRope with PM outputs (q, k, v are PM [B, H, T, D] tensors)."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d, nr=None, nrstd=None):
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        # 88: a constant (1, 1) lambda (per-head gated memory) needs neither ve nor dlam in the backward
        ctx.lam_const = lam is not None and not lam.requires_grad
        ctx.renorm = NORM_RECOMPUTE and nr is not None
        ctx.w = w
        xs = (nr, nrstd) if ctx.renorm else (x,)
        vs = ((lam32,) if ctx.lam_const else (ve, lam32)) if ve is not None else ()
        ctx.save_for_backward(*xs, wb, sc, *vs, q, k, rstd, cos2d, sin2d)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = list(ctx.saved_tensors)
        if ctx.renorm:
            nr, nrstd = saved.pop(0), saved.pop(0)
            x = _compiled("renorm", _renorm)(nr, nrstd)
        else:
            x = saved.pop(0)
        wb, sc = saved.pop(0), saved.pop(0)
        if ctx.has_ve:
            ve = None if ctx.lam_const else saved.pop(0)
            lam32 = saved.pop(0)
        q, k, rstd, cos2d, sin2d = saved
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve and ctx.lam_const:
            # lambda = (1, 1): dW is the plain QKV weight gradient (v rows x 1) and dve the v-row gradient (x 1)
            c = g.shape[1] // 3
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            return dx, _wgrad_out(ctx.w, _COMPILED_LIN8_BWD(g, x)), g[:, 2 * c:], None, None, None, None, None
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
            return dx, _wgrad_out(ctx.w, dw), dve, dlam, None, None, None, None
        return lin8_bwd_v[2](g, wb, sc), _wgrad_out(ctx.w, _COMPILED_LIN8_BWD(g, x)), None, None, None, None, None, None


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
    """_FastAttention on PM q, k, v; returns PM o."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        b, h, s, d = q.shape
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        ctx.scale = scale
        if ATTN_RECOMPUTE_T:
            o, lse = fa_attn_fwd_pm2[2](q3, k3, v3, scale)
            ctx.save_for_backward(q3, k3, v3, o, lse)
        else:
            o, lse, qT, kT, vT = fa_attn_fwd_pm[2](q3, k3, v3, scale)
            ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        b, h, s, d = dout.shape
        if ATTN_RECOMPUTE_T:
            q3, k3, v3, o, lse = ctx.saved_tensors
            dq, dk, dv = fa_attn_bwd_pm3[2](q3, k3, v3, o, dout.contiguous().view(b * h, s, d), lse, ctx.scale)
            return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None
        q3, k3, v3, o, lse, qT, kT, vT = ctx.saved_tensors
        dq, dk, dv = (fa_attn_bwd_pm2 if ATTN_BWD_PSUM else fa_attn_bwd_pm)[2](q3, k3, v3, o, dout.contiguous().view(b * h, s, d), lse, ctx.scale, qT, kT, vT)
        return dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None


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


def hostmem_rows(idx: torch.Tensor, spec, prime: int, rows: int) -> torch.Tensor:
    """[B, T, K] int64 row of every position under each host-memory head, computed on the CPU.

    Head k with multipliers (c_0, ..., c_{o-1}) maps the o-token window ending at position p to
    (c_0 * x[p] + c_1 * x[p-1] + ... + c_{o-1} * x[p-o+1]) mod prime. Positions p < o-1 have no full window
    and use the reserved row rows-1-p. Exact int64 arithmetic (every sum stays below 2**41); causal, per-row
    and stateless, so the training gather and the scoring lookup index identical rows on any device."""
    x = idx.detach().to("cpu").to(torch.int64)   # move first: no int64 tensor on the device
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


class HostEmbedding(nn.Embedding):
    """Scoring table that stays in host memory (the checkpoint's memory-mapped tensor): `.to(device)` leaves it in
    place and `GPT.hostmem_lookup` gathers its rows on the CPU. At 68.7 GB it cannot live on every scoring rank."""

    def _apply(self, fn, recurse=True):
        return self


class HostFp8Table(nn.Module):
    """(90) Scoring table stored as float8_e4m3fn rows with one fp32 scale per `block` rows (the checkpoint's
    memory-mapped tensors, left on the host like HostEmbedding). forward(rows) gathers and dequantizes in fp32."""

    def __init__(self, rows: int, dim: int, block: int, device="cpu"):
        super().__init__()
        self.block = block
        self.weight = nn.Parameter(torch.zeros(rows, dim, dtype=torch.float8_e4m3fn, device=device),
                                   requires_grad=False)
        self.register_buffer("scale", torch.ones(-(-rows // block), dtype=torch.float32, device=device))

    def _apply(self, fn, recurse=True):
        return self

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        q = self.weight.view(torch.uint8)[rows].view(torch.float8_e4m3fn).float()
        return q * self.scale[torch.div(rows, self.block, rounding_mode="floor")].unsqueeze(-1)


def quantize_fp8_rows(x: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(90) [n, d] rows -> (float8_e4m3fn rows, fp32 scale per `block` rows): scale = block amax / FP8_TABLE_MAX (1 for
    an all-zero block), values rounded to nearest. n need not be a multiple of `block` (last block partial)."""
    n, d = x.shape
    nb = -(-n // block)
    xf = x.float()
    pad = nb * block - n
    blocks = F.pad(xf, (0, 0, 0, pad)).view(nb, block * d)
    amax = blocks.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / FP8_TABLE_MAX, torch.ones_like(amax))
    q = (blocks / scale.unsqueeze(1)).clamp_(-FP8_TABLE_MAX, FP8_TABLE_MAX).to(torch.float8_e4m3fn)
    return q.view(nb * block, d)[:n], scale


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
        self.heads, self.rows = config.hostmem_heads, config.hostmem_rows
        self.dim, self.prime = config.hostmem_dim, config.hostmem_prime
        if len(self.spec) != self.heads or self.heads * self.dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        if not (self.spec and min(map(len, self.spec)) >= 1
                and self.prime + max(map(len, self.spec)) - 1 <= self.rows):
            raise ValueError("host-memory rows must hold the hash range and the reserved rows")
        k_, r_, d_, s_ = self.heads, self.rows, self.dim, HOSTMEM_SLOTS
        self.entries = e_ = batch_size * seq_len * k_
        self.lr0 = VALUE_EMBED_LR * (config.n_embd / 768) ** -0.5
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
        self.compact = HOSTMEM_COMPACT
        if self.compact:   # (90) bf16 master/read copy, bf16 m, fp32 row second moment
            layout = {"shadow.bf16": ((k_ * r_, d_), torch.bfloat16),
                      "m.bf16": ((k_ * r_, d_), torch.bfloat16),
                      "v.f32": ((k_ * r_,), torch.float32)}
        else:
            layout = {"state.i32": ((k_ * r_, 2 * d_), torch.int32),
                      "shadow.bf16": ((k_ * r_, d_), torch.bfloat16)}
        layout.update({"grads.bf16": ((s_, world, e_, d_), torch.bfloat16),
                       "index.i64": ((s_, world, world + 1 + 2 * e_), torch.int64)})
        self._layout = layout
        if rank == 0:
            for fname, (shape, dtype) in layout.items():
                with open(self.dir / fname, "wb") as handle:   # sparse: the tables start at zero
                    handle.truncate(math.prod(shape) * torch.empty((), dtype=dtype).element_size())
        self._barrier()
        maps = {fname: torch.from_file(str(self.dir / fname), shared=True, size=math.prod(shape),
                                       dtype=dtype).view(shape)
                for fname, (shape, dtype) in layout.items()}
        self._shadow, self._grads = maps["shadow.bf16"], maps["grads.bf16"]
        self._state = maps.get("state.i32")
        self._m16, self._vrow = maps.get("m.bf16"), maps.get("v.f32")
        index = maps["index.i64"]
        self._offsets = index[..., :world + 1]
        self._keys = index[..., world + 1:world + 1 + e_]
        self._pos = index[..., world + 1 + e_:]
        # First touch of the owned rows (local pages), then map every shared page this rank reads.
        lo, hi = rank * r_ // world, (rank + 1) * r_ // world
        for k in range(k_):
            for owned in ((self._shadow, self._m16, self._vrow) if self.compact else (self._state, self._shadow)):
                owned[k * r_ + lo:k * r_ + hi].zero_()
        self._grads[:, rank].zero_()
        index[:, rank].zero_()
        self._barrier()
        for shared in (self._shadow, self._grads, index):
            flat = shared.view(-1)
            flat[::4096 // flat.element_size()].float().sum()
        self._head_offsets = torch.arange(k_, dtype=torch.int64) * r_
        self._host_rows = torch.zeros((e_, d_), dtype=torch.bfloat16)
        c = HOSTMEM_CHUNK
        self._acc = torch.zeros((e_, d_))                       # owner sums of one update, grown on demand
        self._rowbuf = torch.zeros((c, 2 * d_), dtype=torch.int32)
        self._m, self._v, self._den = (torch.zeros((c, d_)) for _ in range(3))
        self._bf = torch.zeros((c, d_), dtype=torch.bfloat16)
        if self.compact:   # (90) row-update buffers and the stochastic-rounding noise source (seeded per rank)
            self._w32, self._vr, self._dr = torch.zeros((c, d_)), torch.zeros(c), torch.zeros((c, 1))
            self._noise = torch.zeros((c, d_), dtype=torch.int32)
            self._m16b = torch.zeros((c, d_), dtype=torch.bfloat16)
            self._rng = torch.Generator().manual_seed(90_000 + rank)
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
        shm_bytes = sum(math.prod(shape) * torch.empty((), dtype=dtype).element_size()
                        for shape, dtype in layout.values())
        print0(f"hostmem: {k_} heads x [{r_}, {d_}] ({k_ * r_ * d_:,} parameters), orders "
               f"{[len(h) for h in self.spec]}, lr {self.lr0:.6f} x lrm, {HOSTMEM_STALENESS} steps stale, "
               f"{'compact' if self.compact else 'fp32-master'} state {shm_bytes / 1e9:.1f} GB, in {self.dir}")

    @staticmethod
    def _fresh_stats() -> dict:
        return {"jobs": 0, "aggregate": 0.0, "apply": 0.0, "busy_max": 0.0, "gathers": 0, "gather": 0.0,
                "wait": 0.0, "rows": 0}

    def _barrier(self) -> None:
        if self.world > 1:
            dist.barrier(group=self.group)

    # -- main thread ----------------------------------------------------------
    @torch.no_grad()
    def gather(self, cpu_inputs: torch.Tensor) -> torch.Tensor:
        """At the publish of batch j: its rows from the tables after update j-1-L, into device leaf mem[j % 2]."""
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
        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows).add_(self._head_offsets).view(-1)
        torch.index_select(self._shadow, 0, keys, out=self._host_rows)
        self.mem = self._mems[j % 2]
        self.mem.copy_(self._host_rows.view(self.mem.shape))
        self._pending.append(keys)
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
        self._stats = self._fresh_stats()
        return line

    @torch.no_grad()
    def export(self) -> dict:
        """bf16 tables under the scoring model's parameter names (rank 0, after drain)."""
        threads = torch.get_num_threads()
        torch.set_num_threads(max(threads, min(16, os.cpu_count() or 1)))
        try:
            return {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone()
                    for k in range(self.heads)}
        finally:
            torch.set_num_threads(threads)

    def close(self) -> None:
        """Drop the shared-memory views; rank 0 removes the run's directory."""
        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = None
        if self.rank == 0:
            self.remove_files()

    def remove_files(self) -> None:
        """Delete the run's shared-memory files (rank 0; idempotent; also at exit and on SIGTERM)."""
        if not self.dir.is_dir():
            return
        for item in self.dir.iterdir():
            item.unlink(missing_ok=True)
        self.dir.rmdir()

    @torch.no_grad()
    def _apply_compact(self, uniq, n_keys, step_size, bias2_sqrt, beta1, beta2) -> None:
        """(90) Compact-state step on the owned touched rows: bf16 master, bf16 m, fp32 row second moment
        v_row <- beta2 v_row + (1 - beta2) mean_j g_j^2; w <- SR_bf16(w - step_size m / (sqrt(v_row) / bias2 + eps))."""
        c = HOSTMEM_CHUNK
        for u0 in range(0, n_keys, c):
            u1 = min(n_keys, u0 + c)
            n = u1 - u0
            rows, g = uniq[u0:u1], self._acc[u0:u1]
            w, m, vr, den = self._w32[:n], self._m[:n], self._vr[:n], self._dr[:n]
            torch.index_select(self._shadow, 0, rows, out=self._bf[:n])
            w.copy_(self._bf[:n])
            torch.index_select(self._m16, 0, rows, out=self._m16b[:n])
            m.copy_(self._m16b[:n])
            m.lerp_(g, 1.0 - beta1)
            torch.index_select(self._vrow, 0, rows, out=vr)
            vr.mul_(beta2).add_(g.square().mean(dim=1), alpha=1.0 - beta2)
            torch.sqrt(vr.unsqueeze(1), out=den)
            den.div_(bias2_sqrt).add_(HOSTMEM_EPS)
            w.addcdiv_(m, den, value=-step_size)
            # stochastic rounding to bf16: add uniform noise below the kept 16 bits, then truncate them
            noise = self._noise[:n]
            noise.random_(0, 1 << 16, generator=self._rng)
            bits = w.view(torch.int32)
            bits.add_(noise).bitwise_and_(-65536)
            self._bf[:n].copy_(w)        # exact: the low 16 bits are zero
            self._m16b[:n].copy_(m)
            self._shadow.index_copy_(0, rows, self._bf[:n])
            self._m16.index_copy_(0, rows, self._m16b[:n])
            self._vrow.index_copy_(0, rows, vr)

    @torch.no_grad()
    def export_fp8(self, block: int) -> dict | None:
        """(90) FP8 checkpoint tables, after drain() on every rank: each rank quantizes the row blocks that start in
        its owned range into shared files (in parallel), then rank 0 returns the scoring parameters/buffers as
        views of those files. Collective: every rank must call it."""
        k_, r_, d_, w_ = self.heads, self.rows, self.dim, self.world
        nb = -(-r_ // block)
        if self.rank == 0:
            for k in range(k_):
                for fname, nbytes in ((f"export.{k}.f8", r_ * d_), (f"export.{k}.scale", nb * 4)):
                    with open(self.dir / fname, "wb") as handle:
                        handle.truncate(nbytes)
        self._barrier()
        q8 = [torch.from_file(str(self.dir / f"export.{k}.f8"), shared=True, size=r_ * d_, dtype=torch.uint8)
              .view(r_, d_) for k in range(k_)]
        scales = [torch.from_file(str(self.dir / f"export.{k}.scale"), shared=True, size=nb, dtype=torch.float32)
                  for k in range(k_)]
        lo, hi = self.rank * r_ // w_, (self.rank + 1) * r_ // w_
        b0, b1 = -(-lo // block), -(-hi // block)       # blocks whose first row this rank owns
        step = max(1, (1 << 20) // block)                # blocks per quantization chunk
        for k in range(k_):
            base = k * r_
            for c0 in range(b0, b1, step):
                c1 = min(b1, c0 + step)
                r0, r1 = c0 * block, min(r_, c1 * block)
                q, sc = quantize_fp8_rows(self._shadow[base + r0:base + r1], block)
                q8[k][r0:r1].copy_(q.view(torch.uint8))
                scales[k][c0:c1].copy_(sc)
        self._barrier()
        if self.rank != 0:
            return None
        out = {}
        for k in range(k_):
            out[f"hostmem.{k}.weight"] = q8[k].view(torch.float8_e4m3fn)
            out[f"hostmem.{k}.scale"] = scales[k]
        return out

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
        owner = (keys % r_) * w_ // r_
        order = torch.sort(owner.to(torch.uint8), stable=True).indices
        self._offsets[p, r, 0] = 0
        torch.cumsum(torch.bincount(owner, minlength=w_), 0, out=self._offsets[p, r, 1:])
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
            if GRAD_GUARD:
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
        (beta1, beta2), t = HOSTMEM_BETAS, self.updates
        step_size, bias2_sqrt = self.lr0 * lrm / (1.0 - beta1 ** t), math.sqrt(1.0 - beta2 ** t)
        state = self._state
        if self.compact:
            self._apply_compact(uniq, n_keys, step_size, bias2_sqrt, beta1, beta2)
        for u0 in range(0, 0 if self.compact else n_keys, c):
            u1 = min(n_keys, u0 + c)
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
            torch.sqrt(v, out=den)
            den.div_(bias2_sqrt).add_(HOSTMEM_EPS)
            w.addcdiv_(m, den, value=-step_size)
            state.index_copy_(0, rows, packed)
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
        cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None, mn: torch.Tensor | None = None,
    ):
        x = scale[0] * x + scale[1] * x0
        x = x + self.attn(norm(x), cos, sin, ve)
        x = x + self.mlp(norm(x), mn)
        return x

    def forward_glue(
        self, x: torch.Tensor, x0: torch.Tensor, skip: torch.Tensor | None,
        scale: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
        mn: torch.Tensor | None = None, skip_w: torch.Tensor | None = None,
    ):
        """Same block as `forward` (with the U-skip add folded in) on the NKI glue kernels. (90) mn: the normed
        memory rows of the MLP route (blocks with mlp.mem_fc); skip_w: idea B's fp32 (s0, s1, w) for this decoder block
        (skip is unscaled; the weight is applied inside the mix-norm kernels)."""
        b, t, c = x.shape
        flat = (b * t, c)
        attn = self.attn
        if skip_w is not None and attn.pm_qkv_ready(x):
            raise NotImplementedError("(90) idea B needs the unfused mix-norm path (MEGA_PRE off)")
        if mn is not None:
            if not (self.mlp.use_fp8 and MLP_RECOMPUTE_HIDDEN) or attn.pm_qkv_ready(x):
                raise NotImplementedError("(90) the memory MLP route runs on the FP8 recompute kernels only")
            mn2 = mn.reshape(b * t, -1)
            mw = self.mlp.mem_fc.weight
        if self.mlp.use_fp8 and attn.pm_qkv_ready(x):
            cos2d, sin2d = attn.rope_tables
            r, q, k, v = _MixQkvPM.apply(x.view(flat), x0.view(flat), None if skip is None else skip.view(flat),
                                         scale, attn.c_qkv.weight, None if ve is None else ve.reshape(flat),
                                         None if ve is None else attn.ve_lam(), cos2d, sin2d)
            y = _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(attn.head_dim))
            if attn.pm_ready(x):
                return _ProjAddNormMlp.apply(y, attn.c_proj.weight, r, self.mlp.c_fc.weight,
                                             self.mlp.c_proj.weight).view(b, t, c)
            a = attn.pm_out(y, v, b, t, c)
            r2, h2 = _AddNorm.apply(r, a.reshape(flat))
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
        if skip_w is not None and skip is not None:   # (90) idea B
            r, h, rstd_m = _MixNormW.apply(x.view(flat), x0.view(flat), skip.view(flat), skip_w)
        else:
            r, h, rstd_m = _MixNorm.apply(x.view(flat), x0.view(flat),
                                          None if skip is None else skip.view(flat), scale)
        nsrc = (r, rstd_m) if NORM_RECOMPUTE else ()
        if self.mlp.use_fp8 and self.attn.pm_ready(x):
            y = self.attn.pm_heads(h.view(b, t, c), ve, *nsrc)
            if mn is not None:
                return _ProjAddNormMlpMem.apply(y, self.attn.c_proj.weight, r, self.mlp.c_fc.weight,
                                                self.mlp.c_proj.weight, mn2, mw).view(b, t, c)
            return _ProjAddNormMlp.apply(y, self.attn.c_proj.weight, r, self.mlp.c_fc.weight,
                                         self.mlp.c_proj.weight).view(b, t, c)
        self.attn.norm_src = nsrc
        a = self.attn(h.view(b, t, c), cos, sin, ve)
        r2, h2 = _AddNorm.apply(r, a.view(flat))
        if mn is not None:
            return _Fp8MlpMem.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight, mn2, mw).view(b, t, c)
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
        if HOSTMEM_EXTERNAL:
            self.hostmem = nn.ModuleList()
        elif config.hostmem_fp8_block:   # (90) FP8 tables with block scales
            self.hostmem = nn.ModuleList(
                [HostFp8Table(config.hostmem_rows, config.hostmem_dim, config.hostmem_fp8_block, _HOSTMEM_BUILD_DEVICE)
                 for _ in range(config.hostmem_heads)])
        else:
            self.hostmem = nn.ModuleList(
                [HostEmbedding(config.hostmem_rows, config.hostmem_dim, _weight=torch.zeros(
                    config.hostmem_rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
                 for _ in range(config.hostmem_heads)])
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
        # (90) MEM_HEAD: per-head gain of the memory rows added before the final norm (zero-initialized)
        self.mem_head_gain = nn.Parameter(torch.zeros(config.hostmem_heads)) if config.mem_head_gain else None
        # (90) idea B: raw U-net skip weights, one per decoder block that reads a skip
        self.skip_weights = (nn.Parameter(torch.zeros((config.n_layer - 1) // 2)) if config.skip_weights else None)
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
            if not isinstance(table, HostFp8Table):   # (90) FP8 tables are built zero
                torch.nn.init.zeros_(table.weight)
        for proj in self.ve_proj:
            torch.nn.init.orthogonal_(proj.weight, gain=1.0)
            proj.weight.mul_(math.sqrt(proj.weight.shape[0] / proj.weight.shape[1]))
        for block in self.transformer.h:
            if block.attn.ve_lambdas is not None:
                block.attn.ve_lambdas.fill_(0.5)
            if block.attn.mem_gain is not None:
                block.attn.mem_gain.zero_()
            if block.attn.mem_proj is not None:
                block.attn.mem_proj.weight.zero_()
            if block.mlp.mem_fc is not None:
                block.mlp.mem_fc.weight.zero_()
        if self.mem_head_gain is not None:
            self.mem_head_gain.zero_()
        for block in self.transformer.h:
            if block.attn.mem_ctx is not None:
                block.attn.mem_ctx.zero_()
        if self.skip_weights is not None:
            self.skip_weights.zero_()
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

        if self.config.bounded_scalars:   # (90) raw values whose bounded maps give s0 = 1, s1 = 0.05
            a0, b0 = scale_raw_init(tuple(self.config.scalar_bounds))
            self.block_scales[:, 0].fill_(a0)
            self.block_scales[:, 1].fill_(b0)
        else:
            self.block_scales[:, 0].fill_(1.0)
            self.block_scales[:, 1].fill_(0.05)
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
        # (90) memory projections: one [1536, 512] Muon unit each (the [4608, 512] MLP matrix as three row blocks, so
        # every memory matrix shares one unit shape and their owner chunks pack last, as PackedAnvilAdamW requires)
        for block in self.transformer.h:
            if block.attn.mem_proj is not None:
                matrix_specs.append((block.attn.mem_proj.weight, 1))
            if block.mlp.mem_fc is not None:
                matrix_specs.append((block.mlp.mem_fc.weight, block.mlp.mem_fc.weight.shape[0] // self.config.n_embd))

        by_unit: dict[tuple[int, int], list] = {}
        for param, split in matrix_specs:
            unit = (param.shape[0] // split, param.shape[1])
            by_unit.setdefault(unit, []).append((param, split))

        dmodel_lr_scale = (self.config.n_embd / 768) ** -0.5
        ve_params = [ve.weight for ve in self.value_embeds] + [ng.weight for ng in self.ngram_embeds]
        embed_params = list(self.transformer.wte.parameters()) + (ve_params if VALUE_EMBED_LR is None else [])
        ve_lambdas = [b.attn.ve_lambdas for b in self.transformer.h if b.attn.ve_lambdas is not None]
        ve_lambdas += [b.attn.mem_gain for b in self.transformer.h if b.attn.mem_gain is not None]
        if self.mem_head_gain is not None:
            ve_lambdas.append(self.mem_head_gain)
        ve_lambdas += [b.attn.mem_ctx for b in self.transformer.h if b.attn.mem_ctx is not None]
        if self.skip_weights is not None:
            ve_lambdas.append(self.skip_weights)
        aux_params: list[torch.Tensor] = []
        if self.bigram is not None:
            embed_params.append(self.bigram.embed.weight)
            aux_params.append(self.bigram.scale)
        if self.smear is not None:
            aux_params.append(self.smear.gate)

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

    def scales(self) -> torch.Tensor:
        """[L, 2] (s0, s1) as the forward uses them: (90) bounded maps of the raw parameters, else (89) s0 frozen
        at 1 when RESID_SCALE_FROZEN, else the raw parameters."""
        bs = self.block_scales
        if self.config.bounded_scalars:
            return bounded_scales(bs, tuple(self.config.scalar_bounds))
        if RESID_SCALE_FROZEN:
            # 89: s0 = 1 in r = s0*(x + skip) + s1*x0; only the x0 mix s1 is learned (see RESID_SCALE_FROZEN)
            return torch.cat([torch.ones_like(bs[:, :1]), bs[:, 1:]], dim=1)
        return bs

    def hostmem_lookup(self, idx: torch.Tensor) -> torch.Tensor:
        """[B, T, K*d] bf16 host-memory rows of idx through the scoring tables (rows hashed on the CPU)."""
        if len(self.hostmem) == 0:
            raise RuntimeError("the host-memory tables live in HostMemory during training; pass mem")
        c = self.config
        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows)
        rows = rows.permute(2, 0, 1).contiguous()
        # The tables are host-resident (HostEmbedding): gather on the CPU, then move the small [B, T, K*d] result.
        return torch.cat([table(rows[k]) for k, table in enumerate(self.hostmem)], dim=-1).to(idx.device)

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
        mem_k = mem_n = None
        c90 = self.config
        if self.config.hostmem_heads:
            # Host-memory rows (40): gathered by HostMemory in training, by the scoring tables otherwise.
            mem = (self.hostmem_lookup(idx) if mem is None else mem).to(COMPUTE_DTYPE)
            mem_k = mem   # 88: [B, T, K*d] before padding, for the per-head gains
            # (90) normed rows for the projection routes
            mem_n = mem_norm(mem_k) if (c90.mem_attn_proj or c90.mem_mlp) else None
            if _NAN_TRACE_ON[0]:
                _NAN_TRACE.append(_absmax(mem.detach()))
            if mem.shape[-1] < self.config.n_embd:   # K*d < n_embd: zeros pad the remaining value dims
                mem = F.pad(mem, (0, self.config.n_embd - mem.shape[-1]))
            ng = mem if ng is None else ng + mem
            mem_out = mem if HOSTMEM_OUT else None
            mem_all = mem if HOSTMEM_ALL_LAYERS else None
        elif mem is not None:
            raise ValueError("mem was given to a model without host-memory heads")

        scale_mat = self.scales()
        scales = scale_mat.unbind(0)
        # (90) every block's bounded memory gains from one stacked map: per-block maps cost ~0.06 s per update in
        # tiny device launches (bounded-01: 0.94 s against base-01's 0.88 s)
        block_gains = None
        if self.config.bounded_scalars and HOSTMEM_HEAD_GAINS and mem_all is not None:
            raws = [b.attn.mem_gain for b in self.blocks if b.attn.mem_gain is not None]
            if raws:
                block_gains = iter(bounded_gain(torch.stack(raws), tuple(self.config.scalar_bounds)[3])
                                   .to(mem_k.dtype).unbind(0))
        # Pair early block outputs with late block inputs, leaving at least one
        # intervening block. The final pair is block 0 -> block 6 at depth 7.
        skip_pairs = (len(self.blocks) - 1) // 2
        encoder_outputs: list[torch.Tensor] = []
        use_glue = self.use_nki_glue and x.device.type == "neuron"
        dec_s3 = None
        if self.skip_weights is not None and use_glue:   # (90) idea B: (s0, s1, w) of every decoder block in one op
            w_all = 2.0 * torch.sigmoid(2.0 * self.skip_weights)
            dec_s3 = torch.cat([scale_mat[len(self.blocks) - skip_pairs:], w_all[:, None]], dim=1).float().unbind(0)
        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):
            skip = encoder_outputs.pop() if layer_idx >= len(self.blocks) - skip_pairs else None
            skip_w = None
            if skip is not None and self.skip_weights is not None:   # (90) idea B
                a = self.skip_weights[layer_idx - (len(self.blocks) - skip_pairs)]
                if dec_s3 is not None:
                    skip_w = dec_s3[layer_idx - (len(self.blocks) - skip_pairs)]   # applied inside _MixNormW
                else:
                    skip = _skip_scaled(skip, a)
            vi = block.attn.ve_index
            ve = ves[vi] if ves is not None and vi is not None else None
            if ng is not None and ve is not None and layer_idx < self.config.value_embeds:
                ve = ve + ng
            gain = block.attn.mem_gain
            if gain is not None and mem_all is not None and HOSTMEM_HEAD_GAINS:
                # 88: per-head gated memory as the value input (lambda (1, 1)) or added to the value embedding
                g_b = None if block_gains is None else next(block_gains)
                if block.attn.mem_ctx is not None:   # (90) idea A: context-gated memory
                    g_c = block.attn.gain().to(mem_k.dtype) if g_b is None else g_b
                    if use_glue:
                        ve = _CtxGate.apply(x, mem_k, g_c, block.attn.mem_ctx, ve)
                    else:
                        ve = _ctx_gated_mem(x, mem_k, g_c, block.attn.mem_ctx, self.config.n_embd, ve)
                elif GATED_MEM_KERNEL and use_glue and g_b is not None:
                    ve = _CtxGate.apply(x, mem_k, g_b, _zero_gate(g_b.shape[0], x.device), ve)
                elif GATED_MEM_COMPILED and use_glue and g_b is not None:
                    ve = (_compiled("gated_mem_value", _gated_mem_value)(mem_k, g_b, self.config.n_embd) if ve is None
                          else _compiled("gated_mem_add", _gated_mem_add)(ve, mem_k, g_b))
                else:
                    gm = block.attn.gated_mem(mem_k, self.config.n_embd, g_b)
                    ve = gm if ve is None else ve + gm
            elif gain is not None and mem_all is not None:
                # 87c: v + g * mem (no value embedding) or the value embedding plus g * mem
                ve = mem_all if ve is None else ve + gain.to(ve.dtype) * mem_all
            if block.attn.mem_proj is not None and mem_n is not None:   # (90) R1: memory into all heads' values
                if MEM_ATTN_COMPILED and ve is not None and use_glue:
                    ve = _compiled("mem_attn_add", _mem_attn_add)(ve, mem_n, block.attn.mem_proj.weight)
                else:
                    pv = block.attn.mem_proj(mem_n)
                    ve = pv if ve is None else ve + pv
            if _NAN_DUMP_ON[0] and layer_idx == len(self.blocks) - 1:
                cpu = lambda v: None if v is None else v.detach().cpu()  # noqa: E731
                dump = {"layer_idx": layer_idx, "x": cpu(x), "x0": cpu(x0), "skip": cpu(skip), "scale": cpu(scale),
                        "ve": cpu(ve), "block": {k: v.detach().cpu() for k, v in block.state_dict().items()}}
            _OPSTATS_ON[0] = _NAN_DUMP_ON[0] and layer_idx == len(self.blocks) - 1
            mn = mem_n if block.mlp.mem_fc is not None else None   # (90) MEM_MLP
            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve, mn, skip_w)
            else:
                if skip is not None:
                    x = x + skip
                x = block(x, x0, scale, cos, sin, ve, mn)
            if layer_idx < skip_pairs:
                encoder_outputs.append(x)
            _OPSTATS_ON[0] = False
            if _NAN_DUMP_ON[0] and layer_idx == len(self.blocks) - 1:
                dump["out"] = x.detach().cpu()
                torch.save(dump, os.path.join(os.environ["NAN_DUMP_DIR"], "block-dump.pt"))
                print(f"nandump: saved block {layer_idx} inputs/output (out finite {bool(torch.isfinite(dump['out']).all())})",
                      flush=True)
            if _NAN_TRACE_ON[0]:
                _NAN_TRACE.append(_absmax(x.detach()))
        if mem_out is not None:
            x = x + mem_out.view_as(x)
        if self.mem_head_gain is not None and mem_k is not None:
            # (90) MEM_HEAD: gated rows into the residual stream before the final norm and LM head
            k = self.mem_head_gain.shape[0]
            hg = (bounded_gain(self.mem_head_gain, tuple(self.config.scalar_bounds)[3]) if self.config.bounded_scalars
                  else self.mem_head_gain)
            b_, t_, kd = mem_k.shape
            x = x + F.pad((mem_k.view(b_, t_, k, kd // k) * hg.to(mem_k.dtype).view(1, 1, k, 1)).view(b_, t_, kd),
                          (0, x.shape[-1] - kd))

        if targets is not None and self.use_nki_glue and x.device.type == "neuron" and HEAD_FUSED:
            if HEAD_CHUNKS > 1:
                return _HeadCEChunked.apply(x, self.lm_head.weight, targets)
            return _HeadCE.apply(x, self.lm_head.weight, targets)
        if targets is not None and self.use_nki_glue and x.device.type == "neuron":
            logits = self.compiled_head(x, self.lm_head.weight)
            return _SoftcapCE.apply(logits.view(-1, logits.size(-1)),
                                    targets.reshape(-1).to(torch.int32))
        if targets is not None and self.compiled_tail is not None:
            return self.compiled_tail(x, self.lm_head.weight, targets)
        x = norm(x)
        logits = self.lm_head(x)
        if self.needs_vocab_slice:
            logits = logits[..., :self.config.vocab_size]
        logits = logits.float()
        logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
        if targets is None:
            return logits
        return _loss_tail_eager(logits, targets)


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
        for block in model.blocks:
            block.mlp.use_fp8 = True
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


def build_config(depth: int = DEPTH, n_embd: int = N_EMBD) -> GPTConfig:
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
        hostmem_heads=len(HOSTMEM_HEADS),
        hostmem_rows=HOSTMEM_ROWS if HOSTMEM_HEADS else 0,
        hostmem_dim=HOSTMEM_DIM if HOSTMEM_HEADS else 0,
        hostmem_prime=HOSTMEM_PRIME if HOSTMEM_HEADS else 0,
        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),
        use_ortho_init=USE_ORTHO_INIT,
        bounded_scalars=BOUNDED_SCALARS,
        mem_attn_proj=MEM_ATTN and bool(HOSTMEM_HEADS),
        mem_head_gain=MEM_HEAD and bool(HOSTMEM_HEADS),
        mem_mlp=MEM_MLP and bool(HOSTMEM_HEADS),
        hostmem_fp8_block=HOSTMEM_FP8_BLOCK_ROWS if HOSTMEM_HEADS else 0,
        scalar_bounds=SCALAR_BOUNDS,
        mem_ctx_gate=MEM_CTX_GATE and bool(HOSTMEM_HEADS),
        skip_weights=SKIP_WEIGHTS,
    )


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
# (89) Commit bound: a matrix whose weights move by more than ANVIL_MAX_STEP x lr x sqrt(3) in any element during one
# update is restored like a non-finite one. Normal steps move at most ~0.23 x effective lr (replay_core89.py); attempts
# 01 and 04 moved blocks 0-1 c_fc from max 3.75 to 18.2 within ~20 updates at ~5,480 (loss 2.59 -> 11.7).
ANVIL_MAX_STEP = 4.0
ANVIL_FAST_BETA = 0.85
ANVIL_SLOW_BETA = 0.98
ANVIL_FAST_WEIGHT = 0.4385
ANVIL_ENGAGE_STEP = 514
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
        n = len(chunks)
        if n > world:
            raise ValueError(f"{n} Muon chunks exceed {world} ranks")
        # (90) Padded slots may end any unit's last chunk (depth 20: the [1536, 1536] out-projections, 6 per chunk,
        # and the [1536, 512] memory matrices leave partial chunks). A pad holds zero weights, zero gradients and so a
        # zero Anvil update; zero_grad clears every pad region of the shared gradient buffer.
        pads = [((index + 1) * chunk - pad * unit[0] * unit[1], (index + 1) * chunk)
                for index, (unit, _, pad) in enumerate(chunks) if pad]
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
        state = {"chunk": chunk, "count": n, "live": live, "order": order,
                 "grads_buf": grads_buf, "grad_views": views,
                 "pads": pads,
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
            state.update(own_ids=[id(param) for _, param, _ in members])
            state.update(own_unit=unit, own_k=k, master=master, group=group,
                         velocity=torch.zeros(2, k, *unit, dtype=p0.dtype, device=p0.device),
                         second=torch.zeros(k, *state_cols, dtype=torch.float32, device=p0.device))
        self._muon = state
        print0(f"packed muon: {len(order)} matrices in {n} chunks of {chunk} elements over {world} ranks; "
               f"units {[(c[0], len(c[1]), c[2]) for c in chunks]}")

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
                # Only bytes no backward overwrites: views fed by AccumulateGrad and the chunk pads
                # (the buffer holds all-gather scratch after the step; unowned chunks are never read).
                _DIRECT_GRAD.clear()
                _DIRECT_WRITTEN.clear()
                for param, view in mu["grad_views"]:
                    if id(param) in self.direct_ids:
                        _DIRECT_GRAD[id(param)] = view
                    else:
                        view.zero_()
                for start, end in mu["pads"]:
                    mu["grads_buf"][start:end].zero_()
            else:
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

    @torch.no_grad()
    def prewarm_collectives(self) -> None:
        """(88) Run each per-update collective once on zero buffers while device memory is still empty, so the
        runtime loads its collective resources (512 MiB allocations) before activations and cached blocks fill
        HBM: at 28 blocks the first Muon reduce-scatter failed to load after the first backward (deep-long-01).
        Numerically inert: every buffer written here is zero now and is overwritten before it is read."""
        world = self.world
        avg = dist.ReduceOp.AVG
        tab = self._tables
        if tab is not None:
            shards = tab["grad"].view(len(tab["params"]), -1)
            zeros = torch.zeros(tab["params"][0].numel(), dtype=TABLE_GRAD_DTYPE, device=shards.device)
            dist.reduce_scatter_tensor(shards[0], zeros, op=avg)
            del zeros
            dist.all_gather_into_tensor(tab["gathered"], torch.zeros(tab["gathered"].numel() // world,
                                        dtype=tab["gathered"].dtype, device=shards.device))
        mu = self._muon
        if mu is not None:
            dist.reduce_scatter_tensor(mu["grad"], mu["grads_buf"], op=avg)
            dist.all_gather_into_tensor(mu["gathered"], mu["idle_out"])
            mu["grads_buf"].zero_()
        small = [p for _, params in self._small_groups for p in params]
        if small:
            flat = torch.cat([torch.zeros_like(p).reshape(-1) for p in small])   # sync_gradients' dtype and size
            dist.all_reduce(flat, op=avg)
            flat.cpu()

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
                mu["lr"].copy_(mu["lr_host"])
                self._sched_last = key
            if "master" in mu:
                core = _compiled("anvil_owner", _anvil_owner_core) if mu["neuron"] else _anvil_owner_core
                watch = _NAN_OPT_ON[0] and _DUMP_PARAM_ID[0] in mu.get("own_ids", ())
                snap = _snapshot((mu["master"], mu["velocity"], mu["second"]), mu["neuron"]) if GRAD_GUARD else None
                if watch:
                    pre = {"g": mu["grad"].view(mu["own_k"], *mu["own_unit"]).cpu().clone(),
                           "master": mu["master"].cpu().clone(), "velocity": mu["velocity"].cpu().clone(),
                           "second": mu["second"].cpu().clone(), "lr": mu["lr"].cpu().clone(), "step": step,
                           "slot": mu["own_ids"].index(_DUMP_PARAM_ID[0])}
                out = core(mu["grad"].view(mu["own_k"], *mu["own_unit"]), mu["master"],
                           mu["velocity"], mu["second"], mu["lr"][0], mu["lr"][1:],
                           _guard_counter("muon", mu["master"].device))
                if GRAD_GUARD:
                    out = _commit_or_restore("muon_skip", snap, (mu["master"], mu["velocity"], mu["second"]),
                                             (0, 1, 0), mu["neuron"], mu["lr"][0] * (ANVIL_MAX_STEP * 3 ** 0.5))
                if watch:
                    after = mu["master"].cpu()
                    per = [int((~torch.isfinite(after[i])).sum()) for i in range(after.shape[0])]
                    g = pre["g"]
                    print(f"optdump rank {self.rank} step {step} slot {pre['slot']} grad nonfinite "
                          f"{[int((~torch.isfinite(g[i])).sum()) for i in range(g.shape[0])]} grad absmax "
                          f"{[float(torch.nan_to_num(g[i]).abs().max()) for i in range(g.shape[0])]} "
                          f"master nonfinite after {per}", flush=True)
                    if any(per) and not os.path.exists(os.path.join(os.environ["NAN_DUMP_DIR"], "owner-core-inputs.pt")):
                        torch.save(pre, os.path.join(os.environ["NAN_DUMP_DIR"], "owner-core-inputs.pt"))
                        print(f"optdump: saved owner-core inputs of step {step}", flush=True)
            else:
                out = mu["idle_out"]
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
    torch.save({
        "model_state": model_state,
        "model_config": asdict(model.config),
        "meta": meta,
    }, path)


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
_EDU_START = re.compile(r"^(chapter\s+\d|lesson\s+\d|unit\s+\d|course unit|module\s+\d|introduction\s*:)", re.I)


def _select_documents(docs):
    """(kept documents, textbook-style documents among them) under the fixed text rule above."""
    kept, edu = [], []
    for doc in docs:
        words = len(doc.split())
        if words < SELECT_MIN_WORDS:
            continue
        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0] >= 128:
            continue
        kept.append(doc)
        if SELECT_EDU_REPEAT and _EDU_START.match(doc.lstrip()):
            edu.append(doc)
    return kept, edu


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
    batches = _document_batches("train", rank, world_size, tokenizer_batch_size)
    bos = tokenizer.get_bos_token_id()
    row_capacity = seq_len + 1
    epoch = 0
    stream: list[int] = []
    repeats: deque = deque()   # (release batch index, textbook-style documents) for the delayed second pass
    batch_index = 0
    while True:
        row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
        for row_idx in range(batch_size):
            while len(stream) < row_capacity:
                docs, epoch = next(batches)
                docs, edu = _select_documents(docs)
                batch_index += 1
                if edu:
                    repeats.append((batch_index + SELECT_EDU_DELAY, edu))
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
              for _ in range(NGRAM_TABLES if NGRAM_COMPACT else 0)])
            for _ in range(2)]
    rows = _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size)
    published = [0]

    def publish(item):
        global _EMB_COMPACT, _NGRAM_COMPACT
        cpu_inputs, cpu_targets, epoch, (ids, ngram) = item
        inputs, targets, compact, ngram_bufs = sets[published[0] % 2]
        published[0] += 1
        # Host-memory rows of this batch (44), gathered on the CPU into its parity's leaf before the copies below
        # drain the device.
        mem = hostmem.gather(cpu_inputs) if hostmem is not None else None
        inputs.copy_(cpu_inputs)
        targets.copy_(cpu_targets)
        if ids is not None:
            compact[0].copy_(ids[0])
            compact[1].copy_(ids[1])
        if ngram is not None:
            for dev_bufs, cpu_bufs in zip(ngram_bufs, ngram):
                for d, c in zip(dev_bufs, cpu_bufs):
                    d.copy_(c)
        # Read by the next training forward (the batch these buffers now hold). The training loop
        # prefetches a whole update's batches, so it re-selects each batch's ids with `use_batch`.
        _EMB_COMPACT = compact if ids is not None else None
        _NGRAM_COMPACT = ngram_bufs if ngram is not None else None
        return inputs, targets, {"epoch": epoch, "compact": _EMB_COMPACT, "ngram": _NGRAM_COMPACT, "mem": mem}

    if prefetch <= 0:
        for item in rows:
            yield publish(item)
    ready: queue.Queue = queue.Queue(maxsize=prefetch)

    def produce():
        try:
            for item in rows:
                ready.put(item)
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


def use_batch(state: dict) -> None:
    """Point the compact-embedding paths at this batch's ids before its forward."""
    global _EMB_COMPACT, _NGRAM_COMPACT
    _EMB_COMPACT = state["compact"]
    _NGRAM_COMPACT = state["ngram"]


def resolve_batch(world_size: int, device_batch_size: int, global_batch_tokens: int) -> tuple[int, int]:
    """Validate uniform rank batches and return micro tokens and accumulation steps."""
    if min(world_size, device_batch_size, global_batch_tokens) <= 0:
        raise ValueError("World size, device batch and global token batch must be positive")
    micro_tokens = device_batch_size * SEQ_LEN * world_size
    if global_batch_tokens % micro_tokens:
        raise ValueError(f"Global batch {global_batch_tokens} must be a positive multiple of micro tokens {micro_tokens}")
    return micro_tokens, global_batch_tokens // micro_tokens


def main() -> None:
    if NAN_OPT_FROM >= 0:
        print0("NAN_OPT_FROM set: owner-core watch on the last block's mlp.c_fc")
    if NAN_DUMP_STEP >= 0:
        _install_opstats(("_MixNorm", "_MixQkvPM", "_Fp8QkvRopePM", "_FastAttentionPM", "_Proj8PM", "_ProjPM",
                          "_XsaMergePM", "_AddNorm", "_Fp8Mlp", "_ProjAddNormMlp"))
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
    device_type = detect_device_type(args.device_type)
    _ddp, rank, _local_rank, world_size, device = init_runtime(device_type)
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)

    print0(f"device={device} dtype={COMPUTE_DTYPE} world_size={world_size}")
    print0(f"training target={args.num_steps} steps max_seconds={args.max_train_seconds} official_budget={TRAIN_TIME_BUDGET_SECONDS}s")

    tokenizer = ensure_tokenizer(build_if_missing=False)
    config = build_config()
    print0(f"model_config={asdict(config)}")
    global HOSTMEM_EXTERNAL
    HOSTMEM_EXTERNAL = config.hostmem_heads > 0   # the training GPT holds no host-memory tables
    model = GPT(config)
    model.init_weights()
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
                (end - start, SEQ_LEN, config.hostmem_heads * config.hostmem_dim), dtype=torch.bfloat16,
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
    reserve_seconds = CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0)
    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
    optimizer = model.setup_optimizer()
    if isinstance(optimizer, PackedAnvilAdamW):
        optimizer.direct_ids = direct_wgrad_ids(model, device)
        print0(f"direct weight gradients: {len(optimizer.direct_ids)} Muon matrices")
        if PREWARM_COLLECTIVES and device.type == "neuron":
            optimizer.prewarm_collectives()
            print0("collectives prewarmed")
    sync_gradients = make_gradient_sync(model, optimizer)
    distributed = dist.is_available() and dist.is_initialized()
    ema_params = [
        ("transformer.wte.weight", model.transformer.wte.weight),
        ("lm_head.weight", model.lm_head.weight),
    ]
    packed = isinstance(optimizer, PackedAnvilAdamW)
    _DUMP_PARAM_ID[0] = id(model.blocks[-1].mlp.c_fc.weight)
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

    synchronize(device)
    while step < num_steps:
        t0 = time.monotonic()
        if step == 0:
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
        optimizer.zero_grad(set_to_none=True)
        _NAN_TRACE.clear()
        _NAN_DUMP_ON[0] = step == NAN_DUMP_STEP and rank == 0
        _NAN_OPT_ON[0] = NAN_OPT_FROM >= 0 and step >= NAN_OPT_FROM
        _NAN_TRACE_ON[0] = ((bool(NAN_TRACE) and step >= NAN_TRACE)
                            or (HEALTH_TRACE_EVERY > 0 and step % HEALTH_TRACE_EVERY == 0))
        last_loss = None
        for x, y, loader_state in batches:
            use_batch(loader_state)
            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=loader_state["mem"])
            last_loss = loss.detach()
            (loss if grad_accum_steps == 1 else loss / grad_accum_steps).backward()

        # The FP8 weight copies are only read by the forward/backward: free them (~0.9 GB at width
        # 1536) before the gradient-sync buffers are allocated. The next forward rebuilds them.
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        sync_gradients()
        lrm = lr_multiplier(step, synced_progress)
        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        mu_trace = getattr(optimizer, "_muon", None) if _NAN_TRACE_ON[0] else None
        if mu_trace is not None:   # local Muon gradients per owner chunk, before the step reuses the buffer
            _NAN_TRACE.append(_absmax(mu_trace["grads_buf"][:mu_trace["count"] * mu_trace["chunk"]]
                                      .view(mu_trace["count"], -1), dim=1))
        optimizer.step()
        if step == 0:
            late_ema.prime()
        late_ema.update(step, synced_progress)
        model.fp8_stale = True
        # Next update's batches. A host-to-device copy drains the device queue, so it is issued here,
        # where the step synchronizes anyway, instead of inside the micro-step loop (41's profile: the
        # host stalled ~240 ms per micro-step and the device idled while it caught up). The copies
        # target the buffer sets this update has finished with. Same batches in the same order.
        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        synchronize(device)
        record_step_boundary(step)
        if hostmem is not None:
            hostmem.push(step, lrm)
        dt = time.monotonic() - t0
        recent_step_times.append(dt)
        train_loss = float(last_loss.item())
        if _NAN_TRACE_ON[0]:
            nan_trace_report(step, train_loss, optimizer, rank, model)
        if HEALTH_TRACE_EVERY > 0 and step % HEALTH_TRACE_EVERY == 0:
            grad_guard_report(step, rank)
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
        if bad:
            raise RuntimeError(f"bad loss detected: {train_loss}")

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
    if hostmem is not None:
        # The update of the final step completes on every rank before anything is checkpointed.
        hostmem.drain()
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
    hostmem_state = None
    if hostmem is not None:
        # (90) FP8 tables are quantized by every rank in parallel (collective); bf16 tables are rank 0's copy
        hostmem_state = (hostmem.export_fp8(config.hostmem_fp8_block) if config.hostmem_fp8_block
                         else hostmem.export() if rank == 0 else None)
    if rank == 0:
        save_checkpoint(checkpoint_path, model, {
            "step": step,
            "total_train_tokens": total_train_tokens,
            "budget_elapsed_before_save": budget_elapsed_before_save,
            "world_size": world_size,
            "late_ema_samples": late_ema.samples,
            **({} if hostmem is None else {"hostmem_updates": hostmem.updates}),
        }, extra_state=hostmem_state)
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
            print(f"hostmem:           {hostmem.heads} x {hostmem.rows}x{hostmem.dim} host tables "
                  f"({hostmem.heads * hostmem.rows * hostmem.dim / 1e6:.1f}M parameters), {hostmem.updates} updates")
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
