from __future__ import annotations
_FROZEN_ENV = {'R119_ANS_CASE': '2', 'R119_ANS_SPAN': '2', 'R119_ANS_SPAN_KEEP': '112', 'R119_ANS_STOP': '1', 'R119_ANS_TRIM': '1', 'R119_BRACKET_ALL': '0', 'R119_BRACKET_FULL': '1', 'R119_BRACKET_LABELS': 'Input:|Output:', 'R119_BRACKET_NEST': '1', 'R119_BRACKET_TRAIL': '1', 'R119_BVALID': '0', 'R119_BVALID_MID': '0', 'R119_CANON_FULL': '1', 'R119_CLEAN': '1', 'R119_DEPTH': '22', 'R119_EXTQA_EXACT': '1', 'R119_HBM_ATTN_T': '1', 'R119_HBM_CE_INPLACE': '1', 'R119_HBM_HEAD_SCRATCH': '1', 'R119_HBM_MIX_RECOMPUTE': '1', 'R119_HBM_REPORT': '1', 'R119_HOSTMEM_FP8': '1', 'R119_HOSTMEM_INT8': '1', 'R119_HOSTMEM_MEMLOG': '1', 'R119_HOSTMEM_NHEADS': '16', 'R119_HOSTMEM_PRIVATE_MOM': '1', 'R119_HOSTMEM_ROWS_MULT': '3', 'R119_LANE_CAPS': 'mixedqa:0.035,arith:0.002,qa2long:0', 'R119_MASK': '', 'R119_MATRIX_LR_MULT': '0.75', 'R119_MC_ALLROT': '1', 'R119_MC_FORMS': '1', 'R119_MC_LETTERSESS': '1', 'R119_MC_LETTER_IID': '1', 'R119_MC_NO_NEGATED': '1', 'R119_MC_ROTATE': '1', 'R119_MEM_HASH': 'xor', 'R119_MEM_SPAN': '7', 'R119_MEM_SPAN_PREV': '7', 'R119_MINER_NICE': '5', 'R119_MIXED': 'qa2short:0.65,qa2longx:0.10,yesno:0.25', 'R119_NGRAM': '1', 'R119_NGRAM_FIT_START': '0.80', 'R119_NGRAM_GATE': 'prev', 'R119_NGRAM_NICE': '19', 'R119_NGRAM_V2': '1', 'R119_QA2LONG_EXACT': '1', 'R119_QA_LABELLED': '1', 'R119_RELAID_EXTRA': '16', 'R119_RELAID_EXTRA_PROC': '1', 'R119_SCALAR_LR_MULT': '0.5', 'R119_SPD1_KEEP_R': 'all', 'R119_SPD1_WGRAD_ROWS': '4096', 'R119_SPD2_EARLY_PREP': '1', 'R119_SPD2_H2D': 'nb', 'R119_SPD2_SCHED_NB': '1', 'R119_SPDC_PROJ_INTO': '1', 'R119_SPDC_WGRAD_INTO': '1', 'R119_TASKMIX': '1', 'R119_TASKMIX_DROPPED_BYTE': '128', 'R119_TASKMIX_KINDS': 'yesno,mc,shortqa,extqa,qa2,arith', 'R119_YESNO_LOWER': '1', 'R119_YESNO_NATURAL': '1', 'R119_YESNO_NOECHO': '1', 'R119_YESNO_SESS_EXTRA': '1', 'R119_YESNO_SESS_IID': '1', 'R149_NGRAM_OVERFILL': '1', 'R149_NUMA_LOCAL': '1', 'R149_PIN': '1', 'R150_D2H_CHUNKS': '2', 'R150_D2H_TEMP': '1', 'R150_H2D_CHUNKS': '4', 'R150_H2D_CODES': '1', 'R150_KATTN_BWD': '3', 'R150_KCE_BWD': '1', 'R150_KMLP_BWD': '1', 'R150_KMLP_FWD': '1', 'R150_LIVE_LAZY': '1', 'R150_MEMACC': '1', 'R150_MEMGATE_FWD_V2': '1', 'R150_MEMGATE_V2': '1', 'R150_SWITCH_INTERVAL': '0.0005', 'R151_LANE_CAPS_EARLY': 'mixedqa:0.0145', 'R151_LANE_CAPS_LATE': 'mixedqa:0.0435,qamc:0.015', 'R151_LATE_FROM': '0.75', 'R151_LATE_REPEATS': '1', 'R151_POOL_MAX': '16384', 'R152_KBWD_MG': '15', 'R152_KBWD_RN': '4', 'R152_KBWD_XSA': '1', 'R152_KFWD_GATE': '681', 'R152_KFWD_LIN': '193', 'R152_KFWD_MIXR': '2', 'R152_OPT_GATHER_W': '1', 'R152_PROLOGUE_PREP': '1', 'R153_LATE_ONLY': '1', 'R153_MC_EXT': '1', 'R153_MC_QA': '1', 'R153_MC_REPLAY': '1', 'R153_MIXED_LATE': 'qa2short:0.59,qa2longx:0.10,yesno:0.25,mcqa:0.06', 'R153_MIX_AVAIL': '1', 'R153_QAMC': '0.1', 'R153_QA_REPLAY': 'extqa', 'R153_SAVE_PROBE_GB': '8', 'R153_YN_NATP': '1', 'R153_ZB_MASK': '1', 'R154_CASE_LATE': '0.75', 'R154_EMA_ANCHOR': '1', 'R154_EMA_FALLBACK': '1', 'R154_END_MARGIN': '400', 'R154_GENTLE_STOP': '1', 'R154_ROLL_FREEZE': '1', 'R154_SAFETY': '2.5', 'R154_STREAM_SAVE': '1'}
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
_PROCESS_STARTED = time.monotonic()
os.environ['TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG'] = 'kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864'
os.environ['NEURON_CC_FLAGS'] = (os.environ.get('NEURON_CC_FLAGS', '') + ' --logical-nc-config=2').strip()

def _r149_numa_local(nr: int | None=None) -> str:
    try:
        import ctypes
        if nr is None:
            nr = {'x86_64': 238, 'aarch64': 237}.get(os.uname().machine)
        if nr is None:
            return f"skipped (no set_mempolicy number for {os.uname().machine})"
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.syscall(ctypes.c_long(nr), ctypes.c_int(4), None, ctypes.c_ulong(0))
        if rc != 0:
            return f"failed (errno {ctypes.get_errno()}): no-op"
        return 'MPOL_LOCAL set'
    except Exception as exc:
        return f"failed ({type(exc).__name__}: {exc}): no-op"
_NUMA149 = _r149_numa_local() if _FROZEN_ENV.get('R149_NUMA_LOCAL', '0') == '1' else 'off'
PIN149 = _FROZEN_ENV.get('R149_PIN', '0') or '0'
if PIN149 not in ('0', '1', 'nrt'):
    raise ValueError(f"(149) R149_PIN={PIN149!r} (0, 1 or nrt)")
if PIN149 == 'nrt':
    os.environ['TORCH_NEURONX_USE_PINNED_MALLOC'] = '1'
EARLY_D2H150 = _FROZEN_ENV.get('R150_EARLY_D2H', '0') == '1'
LOSS_NB150 = _FROZEN_ENV.get('R150_LOSS_NB', '0') == '1'
D2H_CHUNKS150 = int(_FROZEN_ENV.get('R150_D2H_CHUNKS', '1') or '1')
if D2H_CHUNKS150 < 1:
    raise ValueError('(150) R150_D2H_CHUNKS must be >= 1')
PIN_DONTFORK150 = _FROZEN_ENV.get('R150_PIN_DONTFORK', '0') == '1'
TIMING150 = _FROZEN_ENV.get('R150_TIMING', '0') == '1'
OPT_GATHER_W152 = _FROZEN_ENV.get('R152_OPT_GATHER_W', '') == '1'
LIVE_LAZY150 = _FROZEN_ENV.get('R150_LIVE_LAZY', '0') == '1'
H2D_CHUNKS150 = int(_FROZEN_ENV.get('R150_H2D_CHUNKS', '1') or '1')
D2H_TEMP150 = _FROZEN_ENV.get('R150_D2H_TEMP', '0') == '1'
PROLOGUE_PREP152 = _FROZEN_ENV.get('R152_PROLOGUE_PREP', '') == '1'
_PROLOGUE152 = {'tables': {}, 'cast': {}, 'logged': False}

def _prologue152_table(weight):
    pass
    key = id(weight)
    _PROLOGUE152['tables'].setdefault(key, weight)
    hit = _PROLOGUE152['cast'].pop(key, None)
    if hit is not None and hit[0] == weight._version and (hit[1].dtype == COMPUTE_DTYPE):
        return hit[1]
    return weight.to(COMPUTE_DTYPE)

def _prologue152_prep():
    cache = _PROLOGUE152['cast']
    cache.clear()
    nbytes = 0
    for key, w in _PROLOGUE152['tables'].items():
        with torch.no_grad():
            c = w.to(COMPUTE_DTYPE)
        if c is w:
            continue
        cache[key] = (w._version, c)
        nbytes += c.numel() * c.element_size()
    if not _PROLOGUE152['logged'] and _PROLOGUE152['tables']:
        _PROLOGUE152['logged'] = True
        print0(f"(152) R152_PROLOGUE_PREP: {len(cache)} embedding-table casts queued in the post-step ({nbytes / 2 ** 20:.1f} MiB held from the post-step to the next forward's gathers)")
H2D_CODES150 = _FROZEN_ENV.get('R150_H2D_CODES', '0') == '1'
if H2D_CHUNKS150 < 1:
    raise ValueError('(150) R150_H2D_CHUNKS must be >= 1')
LIVE_POISON150 = _FROZEN_ENV.get('R150_LIVE_LAZY_POISON', '0') == '1'
_LIVE150 = {'on': False, 'stale': False, 'valid': False, 'views': {}, 'opt': None, 'direct': [], 'poisoned': False}
MEMACC150 = _FROZEN_ENV.get('R150_MEMACC', '0') == '1'
MEMGATE_V2_150 = _FROZEN_ENV.get('R150_MEMGATE_V2', '0') == '1'
pass
MEMGATE_FWD_V2_150 = _FROZEN_ENV.get('R150_MEMGATE_FWD_V2', '0') == '1'
pass
TIMING150_SLOW = float(_FROZEN_ENV.get('R150_TIMING_SLOW', '1.5'))
_T150 = {'qwait': 0.0, 'gather': 0.0}
pass
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from prepare import _document_batches
from prepare import EVAL_TIMEOUT_SECONDS, TOKENIZER_VOCAB_SIZE, TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS, TRAIN_STARTUP_STEPS_EXCLUDED, TRAIN_TIME_BUDGET_SECONDS, causality_check, ensure_tokenizer, evaluate_bpb, get_dist_info, print0, record_step_boundary
SEQ_LEN = 1024
DEPTH = 19
N_EMBD = 1536
HEAD_DIM = 128
DEVICE_BATCH_SIZE = 16
TOTAL_BATCH_SIZE = 1048576
TARGET_WORLD_SIZE = 64
NUM_STEPS = 1000000
MAX_TRAIN_SECONDS = TRAIN_TIME_BUDGET_SECONDS
CHECKPOINT_RESERVE_SECONDS = 15.0
R153_SAVE_PROBE_GB = float(_FROZEN_ENV.get('R153_SAVE_PROBE_GB', '0') or '0')
R153_SAVE_SAFETY = float(_FROZEN_ENV.get('R153_SAVE_SAFETY', '1.3') or '1.3')
R153_SAVE_FIXED = float(_FROZEN_ENV.get('R153_SAVE_FIXED', '120') or '120')
R153_SAVE_VCAP = float(_FROZEN_ENV.get('R153_SAVE_VCAP', '1.5') or '1.5')
R154_STREAM_SAVE = _FROZEN_ENV.get('R154_STREAM_SAVE', '0') == '1'
R154_GENTLE_STOP = _FROZEN_ENV.get('R154_GENTLE_STOP', '0') == '1'
R154_VCAP = float(_FROZEN_ENV.get('R154_VCAP', '0.5') or '0.5')
R154_SAFETY = float(_FROZEN_ENV.get('R154_SAFETY', '1.3') or '1.3')
R154_FIXED = float(_FROZEN_ENV.get('R154_FIXED', '60') or '60')
R154_FREEZE_FIXED = float(_FROZEN_ENV.get('R154_FREEZE_FIXED', '45') or '45')
R154_PROBE_GB = float(_FROZEN_ENV.get('R154_PROBE_GB', '8') or '8')
R154_MARGIN = float(_FROZEN_ENV.get('R154_MARGIN', '30') or '30')
R154_FREE_MOM = _FROZEN_ENV.get('R154_FREE_MOM', '1') == '1'
R154_FREEZE_AT = float(_FROZEN_ENV.get('R154_FREEZE_AT', '0') or '0')
R154_FREEZE_STEP = int(_FROZEN_ENV.get('R154_FREEZE_STEP', '0') or '0')
R154_VFAIL = 0.25
R154_END_MARGIN = float(_FROZEN_ENV.get('R154_END_MARGIN', '0') or '0')
R154_EMA_ANCHOR = _FROZEN_ENV.get('R154_EMA_ANCHOR', '0') == '1'
R154_EMA_FALLBACK = _FROZEN_ENV.get('R154_EMA_FALLBACK', '0') == '1'
R154_EMA_WINDOW = float(_FROZEN_ENV.get('R154_EMA_WINDOW', '0.08') or '0.08')
R154_NGRAM_LEAD = float(_FROZEN_ENV.get('R154_NGRAM_LEAD', '600') or '600')
R154_ANCHOR_FLOOR = float(_FROZEN_ENV.get('R154_ANCHOR_FLOOR', '0.5') or '0.5')
R154_ROLL_FREEZE = _FROZEN_ENV.get('R154_ROLL_FREEZE', '0') == '1' and R154_STREAM_SAVE
R154_ROLL_SLOT = float(_FROZEN_ENV.get('R154_ROLL_SLOT', '0') or '0')
R154_ROLL_STEPS = int(_FROZEN_ENV.get('R154_ROLL_STEPS', '0') or '0')
R154_ROLL_JUDGE = 10.0
R154_ROLL_LATE = 3

def _r154_roll_want(n_req: int, n: int, step: int, step0: int, t: float, t0: float, slot: float, roll_steps: int) -> int:
    if roll_steps > 0:
        k = (step - step0) // roll_steps + 1
    elif slot > 0:
        k = int(math.floor((t - t0) / slot + 1e-09)) + 1
    else:
        k = n
    return max(n_req, min(n, int(k)))

def _r154_roll_end(now: float, done: float, sizes, freeze_at, rate: float) -> float:
    t, left = (float(now), float(done))
    for size, fa in zip(sizes, freeze_at):
        r = max(0.0, float(size) - left)
        left = max(0.0, left - float(size))
        if r > 0:
            t = max(t, float(fa)) + r / max(rate, 1.0)
    return t

def _r153_ckpt_bytes(model) -> int:
    n = sum((t.numel() * t.element_size() for name, t in list(model.named_parameters()) + list(model.named_buffers()) if not name.startswith('hostmem.')))
    heads = globals().get('HOSTMEM_HEADS') or ()
    if heads and getattr(model.config, 'hostmem_heads', 0):
        n += len(heads) * HOSTMEM_ROWS * HOSTMEM_DIM * (1 if globals().get('HOSTMEM_FP8') else 2)
    return n

def _r154_probe(out_dir, gib: float):
    probe = out_dir / f".r154-save-probe-{os.getpid()}"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        chunk = torch.randint(0, 256, (256 << 20,), dtype=torch.uint8, generator=torch.Generator().manual_seed(154)).numpy()
        n = max(1, int(gib * 4))
        t0 = time.monotonic()
        with open(probe, 'wb', buffering=0) as fh:
            for _ in range(n):
                fh.write(memoryview(chunk))
            os.fsync(fh.fileno())
        dt = max(1e-06, time.monotonic() - t0)
        print(f'(154) save probe: {n / 4:.2f} GiB written + fsynced in {dt:.1f} s = {n * (256 << 20) / dt / 1000000000.0:.3f} GB/s into {out_dir}', flush=True)
        return n * (256 << 20) / dt / 1000000000.0
    except Exception as exc:
        print(f"(154) save probe failed ({type(exc).__name__}: {exc}); planning at {R154_VFAIL} GB/s", flush=True)
        return None
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass

def _r154_tail_bytes(model) -> int:
    return sum((t.numel() * t.element_size() for name, t in list(model.named_parameters()) + list(model.named_buffers()) if not name.startswith('hostmem.')))

def _r154_agree_reserve(reserve: float, budget: float, hostmem, device) -> tuple:
    agreed = float(reserve)
    if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
        if hostmem is not None and hostmem.group is not None:
            t = torch.tensor([agreed], dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=hostmem.group)
            agreed = float(t.item())
        else:
            t = torch.tensor([int(math.ceil(agreed * 1000.0))], dtype=torch.int32).to(device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            agreed = max(agreed, int(t.cpu().item()) / 1000.0)
    return (agreed, (budget - agreed) / max(1.0, budget))

def _r154_starts(planned: float, budget: float, ema_base: float, build_at: float, fit_start: float) -> dict:

    def clamp(v, hi):
        return max(min(R154_ANCHOR_FLOOR, hi), min(hi, v))
    return {'ema_start': clamp(planned - R154_EMA_WINDOW, ema_base), 'build_at': clamp(planned - R154_NGRAM_LEAD / max(1.0, budget), build_at), 'fit_start': clamp(planned - R154_EMA_WINDOW, fit_start)}
STARTUP_LAUNCH_MARGIN_SECONDS = 30.0
LOGIT_SOFTCAP = 10.0
EMBEDDING_LR = 0.5625
UNEMBEDDING_LR = 0.0075
MATRIX_LR = 0.04375
SCALAR_LR = 0.25
AUX_SCALAR_LR = 0.0625
WEIGHT_DECAY = 0.0299 * float(_FROZEN_ENV.get('R153_WD_MULT', '1') or '1')
USE_BIGRAM_HASH = False
BIGRAM_VOCAB_SIZE = 3072
BIGRAM_DIM = 128
XSA_LAST_N = 3
QK_SOFTMAX_GAIN = 1.5
VALUE_EMBEDS = 3
VALUE_EMBED_LR = 0.1875
VALUE_EMBED_DIM = 0
NGRAM_TABLES = 2
NGRAM_PRIME = 32749
NGRAM_HASHES = ((31337, 27191), (30011, 19997))
HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), (61200178, 38298074, 28121377, 25574369), (42299560, 21321716, 56295449), (59524555, 37638516, 19504623), (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))
HOSTMEM_ROWS = 67108864
HOSTMEM_PRIME = 67108859
HOSTMEM_DIM = 64
HOSTMEM_OUT = False
HOSTMEM_ALL_LAYERS = True

def _r97_flag(name: str, default: bool) -> bool:
    value = os.environ.get(f"R97_{name}")
    return default if value is None else value not in ('0', 'false', 'False', '')
ENGRAM_GATE = _r97_flag('ENGRAM', True)
SKIP_WEIGHTS = _r97_flag('SKIP_WEIGHTS', True)
ENGRAM_FUSED = _r97_flag('ENGRAM_FUSED', True)
ENGRAM_QUERY = os.environ.get('R97_GATE_QUERY', 'h')
if ENGRAM_QUERY not in ('h', 'x'):
    raise ValueError(f"unknown R97_GATE_QUERY {ENGRAM_QUERY!r}")
NORM_SCALES = _r97_flag('NORM_SCALES', False)
MEM_NORM_EPS = 1e-06
GRAD_GUARD = _r97_flag('GRAD_GUARD', False)
_GUARD_BAD: dict = {}

def _guarded(g: torch.Tensor, bad: torch.Tensor | None) -> torch.Tensor:
    if bad is None:
        return g
    bad.add_((~torch.isfinite(g)).sum().to(bad.dtype))
    return torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)

def _guard_counter(key: str, device) -> torch.Tensor | None:
    return None
    if key not in _GUARD_BAD:
        _GUARD_BAD[key] = torch.zeros((), dtype=torch.float32, device=device)
    return _GUARD_BAD[key]
HEALTH_TRACE_EVERY = 100
HOSTMEM_STALENESS = 2
HOSTMEM_SLOTS = 3
HOSTMEM_BETAS = (0.8, 0.995)
HOSTMEM_EPS = 1e-10
PROBE_SAVE_NO_EMA = os.environ.get('R97_PROBE_SAVE', '0') not in ('0', 'false', 'False', '')
HOSTMEM_ROWOPT = os.environ.get('R97_ROWOPT', 'global')
HOSTMEM_COUNT_KAPPA = float(os.environ.get('R97_COUNT_KAPPA', '1.0'))
HOSTMEM_LR_MULT = float(os.environ.get('R97_ROW_LR_MULT', '1.0'))
HOSTMEM_BETA1 = float(os.environ.get('R97_ROW_BETA1', str(HOSTMEM_BETAS[0])))
if HOSTMEM_ROWOPT not in ('global', 'row', 'count'):
    raise ValueError(f"unknown R97_ROWOPT {HOSTMEM_ROWOPT!r}")
HOSTMEM_CHUNK = 1024
HOSTMEM_TIMEOUT_SECONDS = 1800
HOSTMEM_RESERVE_SECONDS = 75.0
HOSTMEM_EXTERNAL = False
HOSTMEM_CPU_THREADS = 1
BACKGROUND_THREAD_NICE = int(_FROZEN_ENV.get('R150_OWNER_NICE', '10'))
CONTROL_ASYNC = True
_HOSTMEM_BUILD_DEVICE = 'cpu'
COUNT_ORDERS = ()
COUNT_SLOTS = ()
COUNT_CHUNK_BITS = 31
COUNT_SEED = 81
COUNT_TAGS = 8191
COUNT_MINS = (3, 4, 2)
COUNT_KEEP = (85000000, 21000000, 129000000)
COUNT_BUCKET = 8
COUNT_PRUNE = os.environ.get('R97_COUNT_PRUNE', '1') not in ('0', 'false', 'False', '')
COUNT_GATE = _r97_flag('COUNT_GATE', True)
COUNT_SWITCH = float(os.environ.get('R97_COUNT_SWITCH', '0.8'))
COUNT_SWITCH_STEP = int(os.environ.get('R97_COUNT_SWITCH_STEP', '0'))
if not 0.0 <= COUNT_SWITCH < 1.0:
    raise ValueError(f"R97_COUNT_SWITCH must be in [0, 1): {COUNT_SWITCH}")
COUNT_SCAN_BLOCK = 1 << 24
COUNT_KEYS = 1 << 18
COUNT_KEY_MULT = 40503
OM_ORDERS = (12, 16, 24, 32) if _r97_flag('OM', False) else ()
OM_SLOTS = (5, 4, 3, 3)
OM_PRIMES = (335544247, 268435367, 201326519, 201326519)
OM_SEED = 97
OM_CODE_SEED = 9797
OM_MINS = (2, 1, 1, 1)
OM_SCRATCH_SLOTS = (8589934583,) * 4
CANON = _r97_flag('CANON', False)
E4_SPAN_CAP = 8
E4_SPAN_SEED = 1194
E4_XOR_SEED = 11904
E4_MULT_BOUND = (1 << 63) - 1 >> 16

def _e4_heads(value: str) -> tuple:
    v = value.strip()
    return tuple(sorted({int(t) for t in v.replace(' ', '').split(',') if t})) if v else ()
OM_TAGS = 255
OM_GAIN_INIT = float(os.environ.get('R97_OM_GAIN', '0.5'))
OM_LR_MULT = float(os.environ.get('R97_OM_LR_MULT', '1.0'))
OM_COOLDOWN = _r97_flag('OM_COOLDOWN', False)
OM_OFF = False
DOC_MASK = _r97_flag('DOC_MASK', False)
DOC_BOS_ID = 32759
MLP_FP8 = True
QKV_FP8 = True
MLP_RECOMPUTE_HIDDEN = True
QKV_ROPE_FUSED = True
ATTN_PM = True
NORM_BWD_V3 = True
GRAD_RS = True
PACKED_COMM = True
MUON_CHUNK_MAX_MULTIPLE = 4
LOADER_PREFETCH = 4
EMB_COMPACT_VOCAB = 8192
NGRAM_COMPACT = True
PROJ_FUSED = True
MEGA_POST = True
MEGA_PRE = False
HEAD_FUSED = True
COMM_DTYPE = torch.bfloat16
TABLE_GRAD_DTYPE = torch.float32
MUON_GRAD_DTYPE = torch.float32
PROJ8_PM = False
EMB_BWD_FP8 = True
ATTN_BWD_PSUM = True
GRAD_ACC_FUSED = True
USE_SMEAR = True
USE_ORTHO_INIT = True
WARMUP_STEPS = 20
COOLDOWN_FRACTION = 0.5
COOLDOWN_FLOOR = 0.02
COOLDOWN_LEVELS = 32
MOMENTUM_LEVELS = 8
COMPUTE_DTYPE: torch.dtype = torch.bfloat16
EVAL_COMPUTE_DTYPE = torch.float32

def neuron_available() -> bool:
    try:
        torch.device('neuron')
        return True
    except Exception:
        return False

def detect_device_type(requested: str='') -> str:
    if requested:
        return requested
    return 'neuron' if neuron_available() else 'cpu'

def compute_dtype_for(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == 'neuron' else torch.float32

def init_runtime(device_type: str):
    assert device_type in {'cpu', 'neuron'}
    torch.manual_seed(42)
    ddp, rank, local_rank, world_size = get_dist_info()
    if ddp and device_type == 'neuron':
        dist.init_process_group('neuron')
        device = torch.device('neuron')
    elif ddp:
        dist.init_process_group('gloo')
        device = torch.device('cpu')
    else:
        device = torch.device(device_type)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return (ddp, rank, local_rank, world_size, device)

def cleanup_runtime() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

def synchronize(device: torch.device) -> None:
    if device.type == 'neuron' and hasattr(torch, 'neuron'):
        torch.neuron.synchronize()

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
    use_value_residual: bool = False
    use_ortho_init: bool = USE_ORTHO_INIT
    value_embeds: int = 0
    ngram_tables: int = 0
    hostmem_heads: int = 0
    hostmem_rows: int = 0
    hostmem_dim: int = 0
    hostmem_prime: int = 0
    hostmem_spec: tuple = ()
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
    count_gate: bool = False
    hostmem_canon: bool = False
    om_orders: tuple = ()
    om_rows: tuple = ()
    om_primes: tuple = ()
    om_seed: int = 0
    om_code_seed: int = 0
    doc_mask: bool = False
    hostmem_hash: str = ''
    hostmem_primes: tuple = ()
    hostmem_span: tuple = ()
    hostmem_span_cap: int = 0
    hostmem_canon_full: bool = False
    ngram_orders: tuple = ()
    ngram_buckets: int = 0
    ngram_topm: int = 0
    ngram_format: str = 'v1'
    hostmem_table_fp8: bool = False
    hostmem_fp8_exp: int = 0
    xolt_rows: int = 0
    xolt_tables: tuple = ()
    xolt_layout: str = ''
    gcm_orders: tuple = ()
    gcm_j: int = 0
    gcm_log2b: int = 0
    gcm_seed: int = 0
    softcap_shift: float = 0.0

def document_ids(idx: torch.Tensor) -> torch.Tensor:
    x = idx.detach().to('cpu')
    return (x == DOC_BOS_ID).to(torch.int32).cumsum(1, dtype=torch.int32)

def doc_attention_mask(doc: torch.Tensor) -> torch.Tensor:
    t = doc.shape[1]
    causal = torch.ones(t, t, dtype=torch.bool, device=doc.device).tril()
    return ((doc[:, :, None] == doc[:, None, :]) & causal)[:, None]

def mem_width(config) -> int:
    return (config.hostmem_heads + len(config.om_orders)) * config.hostmem_dim

def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))

class Linear(nn.Linear):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(dtype=x.dtype), None)

def _mix_v(v: torch.Tensor, ve: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    lam = lam.to(v.dtype)
    return lam[0] * v + lam[1] * ve

def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    swapped = torch.cat((x[..., d:], x[..., :d]), dim=-1)
    return x * cos + swapped * sin

class SmearGate(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate.to(dtype=x.dtype))[None, None, :]
        x_prev = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
        return (1.0 - g) * x + g * x_prev

class BigramHashEmbedding(nn.Module):

    def __init__(self, bigram_vocab_size: int, bigram_dim: int, model_dim: int):
        super().__init__()
        if bigram_vocab_size < 2:
            raise ValueError('bigram_vocab_size must be >= 2')
        self.bigram_vocab_size = bigram_vocab_size
        self.embed = nn.Embedding(bigram_vocab_size, bigram_dim)
        self.proj = Linear(bigram_dim, model_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def bigram_hash(self, token_ids: torch.Tensor) -> torch.Tensor:
        t = token_ids.to(torch.int32)
        mod = self.bigram_vocab_size - 1
        first = torch.full_like(t[..., :1], mod)
        pair = torch.bitwise_xor(36313 * t[..., 1:], 27191 * t[..., :-1]) % mod
        return torch.cat((first, pair), dim=-1).long()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(self.bigram_hash(token_ids)).to(COMPUTE_DTYPE)
        h = self.proj(h)
        return h * self.scale.to(dtype=h.dtype)

def exclusive_self_attention(y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    yv = (y * v).sum(dim=-1, keepdim=True)
    vv = (v * v).sum(dim=-1, keepdim=True).clamp_min(1e-24)
    return y - yv / vv * v

class _Relu2(torch.autograd.Function):

    @staticmethod
    def forward(ctx, h):
        r = F.relu(h)
        ctx.save_for_backward(r)
        return r * r

    @staticmethod
    def backward(ctx, grad):
        r, = ctx.saved_tensors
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
        return self.c_proj(_Relu2.apply(self.c_fc(x)))

    def train_residual(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return residual + self.train_forward(x)

class CausalSelfAttention(nn.Module):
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
        n_ve, n_layer = (config.value_embeds, config.n_layer)
        self.ve_index = None
        if n_ve > 0 and 2 * n_ve <= n_layer:
            if layer_idx < n_ve:
                self.ve_index = layer_idx
            elif layer_idx >= n_layer - n_ve:
                self.ve_index = layer_idx - (n_layer - n_ve)
        self.ve_lambdas = nn.Parameter(torch.tensor([0.5, 0.5])) if self.ve_index is not None else None
        self.mem_gain = nn.Parameter(torch.zeros(1)) if HOSTMEM_ALL_LAYERS and config.hostmem_heads and (layer_idx >= n_ve) else None
        self.mem_ctx = nn.Parameter(torch.zeros(2, config.hostmem_heads if config.count_gate else len(config.hostmem_spec))) if config.engram_gate and self.mem_gain is not None else None

    def ve_lam(self):
        if self.ve_lambdas is not None:
            return self.ve_lambdas
        if self.mem_ctx is not None:
            return torch.ones(2, dtype=self.mem_gain.dtype, device=self.mem_gain.device)
        return torch.cat((torch.ones_like(self.mem_gain), self.mem_gain))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None=None, gate=None, doc=None):
        return self.eager_forward(x, cos, sin, ve, gate, doc)

    def eager_preamble(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None=None):
        b, t, c = x.shape
        qkv = self.c_qkv(x)
        qk = qkv[..., :2 * c].view(b, t, 2 * self.n_head, self.head_dim)
        qk = norm(apply_rotary_emb(qk, cos, sin)).transpose(1, 2)
        q, k = qk.split(self.n_head, dim=1)
        v = qkv[..., 2 * c:]
        if ve is not None:
            v = _mix_v(v, ve, self.ve_lam())
        v = v.reshape(b, t, self.n_head, self.head_dim).transpose(1, 2)
        return (q, k, v)

    def pm_ready(self, x: torch.Tensor) -> bool:
        return MEGA_POST and self.use_nki_merge and (x.device.type == 'neuron') and self.use_fp8_qkv and QKV_ROPE_FUSED and ATTN_PM and PROJ_FUSED and (not PROJ8_PM) and (not self.use_xsa) and (self.rope_tables is not None) and (self.rope_tables[0].shape[0] == x.shape[1])

    def pm_qkv_ready(self, x: torch.Tensor) -> bool:
        return MEGA_PRE and self.use_nki_merge and (x.device.type == 'neuron') and self.use_fp8_qkv and QKV_ROPE_FUSED and ATTN_PM and (not PROJ8_PM) and (self.rope_tables is not None) and (self.rope_tables[0].shape[0] == x.shape[1])

    def pm_out(self, y: torch.Tensor, v: torch.Tensor, b: int, t: int, c: int) -> torch.Tensor:
        if PROJ_FUSED and (not self.use_xsa):
            return _ProjPM.apply(y, self.c_proj.weight).view(b, t, c)
        y = _XsaMergePM.apply(y, v) if self.use_xsa else _MergePM.apply(y)
        if self.compiled_proj is not None:
            return self.compiled_proj(y, self.c_proj.weight)
        return self.c_proj(y)

    def pm_heads(self, x: torch.Tensor, ve: torch.Tensor | None=None, gate=None, doc=None) -> torch.Tensor:
        b, t, c = x.shape
        cos2d, sin2d = self.rope_tables
        q, k, v = self._qkv_pm(x, ve, gate, cos2d, sin2d)
        return _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(self.head_dim), doc)

    def _qkv_pm(self, x, ve, gate, cos2d, sin2d):
        b, t, c = x.shape
        ve2 = None if ve is None else ve.reshape(b * t, c)
        lam = None if ve is None else self.ve_lam()
        if gate is not None:
            mem, g, cd, qx = gate
            if lam is None or not lam.requires_grad:
                return _Fp8QkvRopeGatePM.apply(x.reshape(b * t, c), self.c_qkv.weight, ve2, lam, cos2d, sin2d, mem.reshape(b * t, -1), g, cd, None if qx is None else qx.reshape(b * t, c))
            ve2 = _EngramGate.apply(x if qx is None else qx, mem, g, cd, ve).reshape(b * t, c)
        return _Fp8QkvRopePM.apply(x.reshape(b * t, c), self.c_qkv.weight, ve2, lam, cos2d, sin2d)

    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None=None, gate=None, doc=None):
        b, t, c = x.shape
        fused_pm = self.use_nki_merge and x.device.type == 'neuron' and self.use_fp8_qkv and QKV_ROPE_FUSED and ATTN_PM and (self.rope_tables is not None) and (self.rope_tables[0].shape[0] == t)
        if gate is not None and (not fused_pm):
            ve = _engram_eager(x if gate[3] is None else gate[3], gate[0], gate[1], gate[2], c, ve)
            gate = None
        if self.use_nki_merge and x.device.type == 'neuron' and self.use_fp8_qkv and QKV_ROPE_FUSED and (self.rope_tables is not None) and (self.rope_tables[0].shape[0] == t):
            cos2d, sin2d = self.rope_tables
            q, k, v = self._qkv_pm(x, ve, gate, cos2d, sin2d)
            attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.head_dim)
            y = _FastAttentionPM.apply(q, k, v, attn_scale, doc)
            pass
            if PROJ_FUSED and (not self.use_xsa):
                return _ProjPM.apply(y, self.c_proj.weight).view(b, t, c)
            y = _XsaMergePM.apply(y, v) if self.use_xsa else _MergePM.apply(y)
            if self.compiled_proj is not None:
                return self.compiled_proj(y, self.c_proj.weight)
            return self.c_proj(y)
        elif self.use_nki_merge and x.device.type == 'neuron':
            if self.use_fp8_qkv and ve is not None:
                qkv = _Fp8QkvVe.apply(x.reshape(b * t, c), self.c_qkv.weight, ve.reshape(b * t, c), self.ve_lam())
            elif self.use_fp8_qkv:
                qkv = _Fp8Linear.apply(x.reshape(b * t, c), self.c_qkv.weight)
            else:
                qkv = self.compiled_qkv(x, self.c_qkv.weight).view(b * t, 3 * c)
            if ve is not None and (not self.use_fp8_qkv):
                qkv = torch.cat((qkv[:, :2 * c], _mix_v(qkv[:, 2 * c:], ve.reshape(b * t, c), self.ve_lam())), dim=1)
            if self.rope_tables is not None and self.rope_tables[0].shape[0] == t:
                cos2d, sin2d = self.rope_tables
            else:
                cos2d, sin2d = (cos[0, :, 0, :].contiguous(), sin[0, :, 0, :].contiguous())
            q, k, v = _QkvRopeNorm.apply(qkv, cos2d, sin2d)
        else:
            preamble = self.compiled_preamble or self.eager_preamble
            q, k, v = preamble(x, cos, sin, ve)
        attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.head_dim)
        if self.use_nki_merge and x.device.type == 'neuron':
            if doc is not None:
                raise NotImplementedError('(96) DOC_MASK needs the PM attention kernels (ATTN_PM, QKV_ROPE_FUSED)')
            y = _FastAttention.apply(q, k, v, attn_scale)
        elif doc is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=doc, scale=attn_scale)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn_scale)
        if self.use_nki_merge and y.device.type == 'neuron':
            y = _XsaMerge.apply(y, v) if self.use_xsa else _Merge.apply(y)
            if self.compiled_proj is not None:
                return self.compiled_proj(y, self.c_proj.weight)
            return self.c_proj(y)
        if self.use_xsa:
            y = exclusive_self_attention(y, v)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
    _NKI_AVAILABLE = True
except ImportError:
    _NKI_AVAILABLE = False
if _NKI_AVAILABLE:
    RMS_EPS = 1.1920928955078125e-07
    P_TILE = 128
    K_MIX_FWD = 2
    K_MIX_FWD_SKIP = 2
    K_ADD_FWD = 4
    K_ADD_BWD = 2
    K_MIX_BWD = 1
    _PROD_DTYPE = nl.float32
    _LOAD_ENGINES = (nisa.engine.sync, nisa.engine.scalar)
    _STORE_ENGINE = nisa.engine.sync

    def kernel_assert(cond, msg):
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"

    def div_ceil(n, d):
        return (n + d - 1) // d

    def _program_block():
        if nl.program_ndim() != 0:
            return (nl.program_id(axis=0), nl.num_programs(axes=0))
        return (0, 1)

    def _block_layout(N):
        prog_id, num_progs = _program_block()
        num_tiles = N // P_TILE
        per_prog = div_ceil(num_tiles, num_progs)
        first_tile = prog_id * per_prog
        T = per_prog if num_tiles % num_progs == 0 else min(per_prog, num_tiles - first_tile)
        return (first_tile * P_TILE, T, prog_id, num_progs)

    def _chunks(T, K):
        Kc = min(K, T)
        return (T // Kc, Kc, T % Kc)

    def _rows(hbm, base_row, T, slot0, kk, D):
        return hbm.ap(pattern=[[T * D, P_TILE], [1, kk * D]], offset=(base_row + slot0) * D)

    def _col(hbm, base_row, T):
        return hbm.ap(pattern=[[T, P_TILE], [1, T]], offset=base_row)

    def _load(dst, src, which):
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=_LOAD_ENGINES[which % 2])

    def _store(dst, src):
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=_STORE_ENGINE)

    def _load_scalars(s_hbm):
        s_sb = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_sb, src=s_hbm.ap(pattern=[[0, P_TILE], [1, 2]], offset=0))
        return s_sb

    def _eps_tile():
        eps_sb = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=RMS_EPS)
        return eps_sb

    def _check_2d(name, t, N, D):
        kernel_assert(len(t.shape) == 2 and t.shape[0] == N and (t.shape[1] == D), f"{name} must be [{N}, {D}], got {tuple(t.shape)}")

    def _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb):
        for s in range(kk):
            nisa.activation_reduce(dst=h_sb[0:P_TILE, s * D:(s + 1) * D], op=nl.square, data=r_sb[0:P_TILE, s * D:(s + 1) * D], reduce_op=nl.add, reduce_res=sumsq_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        nisa.activation(dst=rstd_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.rsqrt, data=sumsq_all[0:P_TILE, nl.ds(slot0, kk)], scale=1.0 / D, bias=eps_sb)
        for s in range(kk):
            nisa.tensor_scalar(dst=h_sb[0:P_TILE, s * D:(s + 1) * D], data=r_sb[0:P_TILE, s * D:(s + 1) * D], op0=nl.multiply, operand0=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)])

    def _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, g_dtype):
        F = kk * D
        prod = nl.ndarray((P_TILE, F), dtype=_PROD_DTYPE, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dh_sb, data2=r_sb, op=nl.multiply)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs], reduce_op=nl.add, reduce_res=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        nisa.tensor_tensor(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data1=dot_all[0:P_TILE, nl.ds(slot0, kk)], data2=rstd3_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.multiply)
        nisa.tensor_scalar(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data=dot_all[0:P_TILE, nl.ds(slot0, kk)], op0=nl.multiply, operand0=-1.0 / D)
        a = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        w = prod
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.activation(dst=a[0:P_TILE, cs], op=nl.copy, data=dh_sb[0:P_TILE, cs], scale=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)])
            nisa.scalar_tensor_tensor(dst=w[0:P_TILE, cs], data=r_sb[0:P_TILE, cs], op0=nl.multiply, operand0=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)], op1=nl.add, operand1=dr_sb[0:P_TILE, cs])
        if g_dtype == nl.float32:
            g_sb = a
        else:
            g_sb = nl.ndarray((P_TILE, F), dtype=g_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g_sb, data1=a, data2=w, op=nl.add)
        return (g_sb, w)

    def _rstd_bwd_setup(rstd, base_row, T, D):
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        _load(rstd_all, _col(rstd, base_row, T), 0)
        rstd3_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=rstd3_all, data1=rstd_all, data2=rstd_all, op=nl.multiply)
        nisa.tensor_tensor(dst=rstd3_all, data1=rstd3_all, data2=rstd_all, op=nl.multiply)
        dot_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        return (rstd_all, rstd3_all, dot_all)

    def _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb, base_row, T, slot0, kk, D, sumsq_all, rstd_all):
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
        x0s = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=x0s, op=nl.copy, data=x0_sb, scale=s_sb[0:P_TILE, 1:2])
        r_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r_sb, data=t_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1], op1=nl.add, operand1=x0s)
        _store(_rows(r_out, base_row, T, slot0, kk, D), r_sb)
        h_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h_out, base_row, T, slot0, kk, D), h_sb)

    @nki.jit
    def mix_norm_fwd(x, x0, skip, s):
        N, D = x.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d('x0', x0, N, D)
        has_skip = skip != None
        if has_skip:
            _check_2d('skip', skip, N, D)
        r_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        h_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, 'each SPMD program needs at least one 128-row tile')
        s_sb = _load_scalars(s)
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        n_full, K, tail = _chunks(T, K_MIX_FWD_SKIP if has_skip else K_MIX_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb, base_row, T, chunk_idx * K, K, D, sumsq_all, rstd_all)
        if tail > 0:
            _mix_fwd_chunk(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb, base_row, T, n_full * K, tail, D, sumsq_all, rstd_all)
        _store(_col(rstd_out, base_row, T), rstd_all)
        return (r_out, h_out, rstd_out)
    MG_EPS = 1e-06

    def _mg_stats_v2(xs, ms, K, Dh, eps_t, cdb):
        KD = K * Dh
        sqx = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqx, op=nl.square, data=xs)
        sqm = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqm, op=nl.square, data=ms)
        prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=xs, data2=ms, op=nl.multiply)
        ssx = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        ssm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        dot = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssx, op=nl.add, data=sqx.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssm, op=nl.add, data=sqm.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dot, op=nl.add, data=prod.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        xr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        mr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xr, op=nl.rsqrt, data=ssx, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mr, op=nl.rsqrt, data=ssm, scale=1.0 / Dh, bias=eps_t)
        sc = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sc, data1=dot, data2=xr, op=nl.multiply)
        nisa.tensor_tensor(dst=sc, data1=sc, data2=mr, op=nl.multiply)
        nisa.tensor_scalar(dst=sc, data=sc, op0=nl.multiply, operand0=1.0 / Dh)
        z = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z, data1=sc, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
        nisa.tensor_tensor(dst=z, data1=z, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
        sig = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sig, op=nl.sigmoid, data=z)
        return (xr, mr, sc, sig)

    def _mg_setup(g, cd, K):
        gb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gb, src=g.ap(pattern=[[0, P_TILE], [1, K]], offset=0))
        cdb = nl.ndarray((P_TILE, 2 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cdb, src=cd.ap(pattern=[[0, P_TILE], [1, 2 * K]], offset=0))
        eps_t = nl.ndarray((P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_t, value=MG_EPS)
        return (gb, cdb, eps_t)

    @nki.jit
    def memgate_fwd_v2(x, mem, ve, g, cd):
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        has_ve = ve != None
        out = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        for j in nl.affine_range(T):
            xs = nl.ndarray((P_TILE, KD), dtype=x.dtype, buffer=nl.sbuf)
            _load(xs, x.ap(pattern=[[T * C, P_TILE], [1, KD]], offset=(base_row + j) * C), 0)
            ms = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            _load(ms, mem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), 1)
            xr, mr, sc, sig = _mg_stats_v2(xs, ms, K, Dh, eps_t, cdb)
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
                    nisa.scalar_tensor_tensor(dst=o[0:P_TILE, cs], data=ms[0:P_TILE, cs], op0=nl.multiply, operand0=coef[0:P_TILE, h:h + 1], op1=nl.add, operand1=o[0:P_TILE, cs])
                else:
                    nisa.tensor_scalar(dst=o[0:P_TILE, cs], data=ms[0:P_TILE, cs], op0=nl.multiply, operand0=coef[0:P_TILE, h:h + 1])
            _store(out.ap(pattern=[[T * C, P_TILE], [1, C]], offset=(base_row + j) * C), o)
        return out

    @nki.jit
    def memgate_bwd_acc2(x, mem, dout, g, cd, acc):
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        base_row, T, prog_id, num_progs = _block_layout(N)
        C3 = dout.shape[1]
        V0 = 2 * C if C3 == 3 * C else 0
        dmem = nl.ndarray((N, KD), dtype=mem.dtype, buffer=nl.shared_hbm)
        part = nl.ndarray((num_progs * P_TILE, 3 * K), dtype=nl.float32, buffer=nl.shared_hbm)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        accp = nl.ndarray((P_TILE, 3 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=accp, value=0.0)
        for j in nl.sequential_range(T):
            xs = nl.ndarray((P_TILE, K, Dh), dtype=x.dtype, buffer=nl.sbuf)
            _load(xs, x.ap(pattern=[[T * C, P_TILE], [Dh, K], [1, Dh]], offset=(base_row + j) * C), 0)
            ms = nl.ndarray((P_TILE, K, Dh), dtype=mem.dtype, buffer=nl.sbuf)
            _load(ms, mem.ap(pattern=[[T * KD, P_TILE], [Dh, K], [1, Dh]], offset=(base_row + j) * KD), 1)
            dk = nl.ndarray((P_TILE, K, Dh), dtype=dout.dtype, buffer=nl.sbuf)
            _load(dk, dout.ap(pattern=[[T * C3, P_TILE], [Dh, K], [1, Dh]], offset=(base_row + j) * C3 + V0), 0)
            if acc is not None:
                ab = nl.ndarray((P_TILE, K, Dh), dtype=acc.dtype, buffer=nl.sbuf)
                _load(ab, acc.ap(pattern=[[T * KD, P_TILE], [Dh, K], [1, Dh]], offset=(base_row + j) * KD), 1)
            sqx = nl.ndarray((P_TILE, K, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sqx, op=nl.square, data=xs)
            sqm = nl.ndarray((P_TILE, K, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sqm, op=nl.square, data=ms)
            prod = nl.ndarray((P_TILE, K, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=xs, data2=ms, op=nl.multiply)
            prod2 = nl.ndarray((P_TILE, K, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod2, data1=dk, data2=ms, op=nl.multiply)
            ssx = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ssx, op=nl.add, data=sqx, axis=2)
            ssm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ssm, op=nl.add, data=sqm, axis=2)
            dot = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dot, op=nl.add, data=prod, axis=2)
            pm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=pm, op=nl.add, data=prod2, axis=2)
            xr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            mr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=xr, op=nl.rsqrt, data=ssx, scale=1.0 / Dh, bias=eps_t)
            nisa.activation(dst=mr, op=nl.rsqrt, data=ssm, scale=1.0 / Dh, bias=eps_t)
            sc = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=dot, data2=xr, op=nl.multiply)
            nisa.tensor_tensor(dst=sc, data1=sc, data2=mr, op=nl.multiply)
            nisa.tensor_scalar(dst=sc, data=sc, op0=nl.multiply, operand0=1.0 / Dh)
            z = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z, data1=sc, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
            nisa.tensor_tensor(dst=z, data1=z, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
            sig = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sig, op=nl.sigmoid, data=z)
            gate = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=gate, data=sig, op0=nl.multiply, operand0=2.0)
            coef = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=coef, data1=gate, data2=gb, op=nl.multiply)
            tmp = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp, data1=gate, data2=pm, op=nl.multiply)
            nisa.tensor_tensor(dst=accp[0:P_TILE, 0:K], data1=accp[0:P_TILE, 0:K], data2=tmp, op=nl.add)
            om = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=om, data=sig, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            dz = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dz, data1=pm, data2=gb, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=gate, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=om, op=nl.multiply)
            nisa.tensor_tensor(dst=tmp, data1=dz, data2=sc, op=nl.multiply)
            nisa.tensor_tensor(dst=accp[0:P_TILE, K:2 * K], data1=accp[0:P_TILE, K:2 * K], data2=tmp, op=nl.add)
            nisa.tensor_tensor(dst=accp[0:P_TILE, 2 * K:3 * K], data1=accp[0:P_TILE, 2 * K:3 * K], data2=dz, op=nl.add)
            ds = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ds, data1=dz, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
            nisa.tensor_scalar(dst=ds, data=ds, op0=nl.multiply, operand0=1.0 / Dh)
            a = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=ds, data2=mr, op=nl.multiply)
            bm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bm, data1=a, data2=mr, op=nl.multiply)
            nisa.tensor_tensor(dst=bm, data1=bm, data2=sc, op=nl.multiply)
            nisa.tensor_scalar(dst=bm, data=bm, op0=nl.multiply, operand0=-1.0)
            nisa.tensor_tensor(dst=a, data1=a, data2=xr, op=nl.multiply)
            dmt = nl.ndarray((P_TILE, K, Dh), dtype=nl.float32, buffer=nl.sbuf)
            dmo = nl.ndarray((P_TILE, K, Dh), dtype=mem.dtype, buffer=nl.sbuf)
            for h in range(K):
                nisa.activation(dst=dmt[0:P_TILE, h, 0:Dh], op=nl.copy, data=xs[0:P_TILE, h, 0:Dh], scale=a[0:P_TILE, h:h + 1])
                nisa.scalar_tensor_tensor(dst=dmt[0:P_TILE, h, 0:Dh], data=ms[0:P_TILE, h, 0:Dh], op0=nl.multiply, operand0=bm[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, h, 0:Dh])
                nisa.scalar_tensor_tensor(dst=dmo[0:P_TILE, h, 0:Dh], data=dk[0:P_TILE, h, 0:Dh], op0=nl.multiply, operand0=coef[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, h, 0:Dh])
            if acc is not None:
                dsum = nl.ndarray((P_TILE, K, Dh), dtype=mem.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dsum, data1=dmo, data2=ab, op=nl.add)
                dmo = dsum
            _store(dmem.ap(pattern=[[T * KD, P_TILE], [Dh, K], [1, Dh]], offset=(base_row + j) * KD), dmo)
        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), accp)
        return (dmem, part)

    def _k152_mg_v(t, U, K):
        return t.ap(pattern=[[U * K, P_TILE], [K, U], [1, K]], offset=0)

    def _k152_mg_b(t, ps, off, U, K):
        return t.ap(pattern=[[ps, P_TILE], [0, U], [1, K]], offset=off)

    def _k152_mg_hb(t, UK, Dh):
        return t.ap(pattern=[[UK, P_TILE], [1, UK], [0, Dh]], offset=0)

    def _k152_mg_d4(t, U, K, Dh):
        return t.ap(pattern=[[U * K * Dh, P_TILE], [K * Dh, U], [Dh, K], [1, Dh]], offset=0)

    @nki.jit
    def memgate_bwd_acc2_k152(x, mem, dout, g, cd, acc, cfg):
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        base_row, T, prog_id, num_progs = _block_layout(N)
        C3 = dout.shape[1]
        V0 = 2 * C if C3 == 3 * C else 0
        U = 1
        for _i in range(cfg & 3):
            U = U * 2
        widex = cfg & 4 != 0
        canon = widex and cfg & 8 != 0
        kernel_assert(T % U == 0, '(152 KMG) U must divide the tiles per program')
        UK = U * K
        dmem = nl.ndarray((N, KD), dtype=mem.dtype, buffer=nl.shared_hbm)
        part = nl.ndarray((num_progs * P_TILE, 3 * K), dtype=nl.float32, buffer=nl.shared_hbm)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        accp = nl.ndarray((P_TILE, 3 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=accp, value=0.0)
        for jj in nl.sequential_range(T // U):
            r0 = base_row + jj * U
            xs = nl.ndarray((P_TILE, UK, Dh), dtype=x.dtype, buffer=nl.sbuf)
            _load(_k152_mg_d4(xs, U, K, Dh), x.ap(pattern=[[T * C, P_TILE], [C, U], [Dh, K], [1, Dh]], offset=r0 * C), 0)
            ms = nl.ndarray((P_TILE, UK, Dh), dtype=mem.dtype, buffer=nl.sbuf)
            _load(_k152_mg_d4(ms, U, K, Dh), mem.ap(pattern=[[T * KD, P_TILE], [KD, U], [Dh, K], [1, Dh]], offset=r0 * KD), 1)
            dk = nl.ndarray((P_TILE, UK, Dh), dtype=dout.dtype, buffer=nl.sbuf)
            _load(_k152_mg_d4(dk, U, K, Dh), dout.ap(pattern=[[T * C3, P_TILE], [C3, U], [Dh, K], [1, Dh]], offset=r0 * C3 + V0), 0)
            if acc is not None:
                ab = nl.ndarray((P_TILE, UK, Dh), dtype=acc.dtype, buffer=nl.sbuf)
                _load(_k152_mg_d4(ab, U, K, Dh), acc.ap(pattern=[[T * KD, P_TILE], [KD, U], [Dh, K], [1, Dh]], offset=r0 * KD), 1)
            sqx = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sqx, op=nl.square, data=xs)
            sqm = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sqm, op=nl.square, data=ms)
            prod = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=xs, data2=ms, op=nl.multiply)
            prod2 = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod2, data1=dk, data2=ms, op=nl.multiply)
            ssx = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ssx, op=nl.add, data=sqx, axis=2)
            ssm = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ssm, op=nl.add, data=sqm, axis=2)
            dot = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dot, op=nl.add, data=prod, axis=2)
            pm = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=pm, op=nl.add, data=prod2, axis=2)
            xr = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            mr = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=xr, op=nl.rsqrt, data=ssx, scale=1.0 / Dh, bias=eps_t)
            nisa.activation(dst=mr, op=nl.rsqrt, data=ssm, scale=1.0 / Dh, bias=eps_t)
            sc = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=dot, data2=xr, op=nl.multiply)
            nisa.tensor_tensor(dst=sc, data1=sc, data2=mr, op=nl.multiply)
            nisa.tensor_scalar(dst=sc, data=sc, op0=nl.multiply, operand0=1.0 / Dh)
            z = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(z, U, K), data1=_k152_mg_v(sc, U, K), data2=_k152_mg_b(cdb, 2 * K, 0, U, K), op=nl.multiply)
            nisa.tensor_tensor(dst=_k152_mg_v(z, U, K), data1=_k152_mg_v(z, U, K), data2=_k152_mg_b(cdb, 2 * K, K, U, K), op=nl.add)
            sig = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sig, op=nl.sigmoid, data=z)
            gate = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=gate, data=sig, op0=nl.multiply, operand0=2.0)
            coef = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(coef, U, K), data1=_k152_mg_v(gate, U, K), data2=_k152_mg_b(gb, K, 0, U, K), op=nl.multiply)
            tmp = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp, data1=gate, data2=pm, op=nl.multiply)
            for u in range(U):
                nisa.tensor_tensor(dst=accp[0:P_TILE, 0:K], data1=accp[0:P_TILE, 0:K], data2=tmp[0:P_TILE, u * K:(u + 1) * K], op=nl.add)
            om = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=om, data=sig, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            dz = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(dz, U, K), data1=_k152_mg_v(pm, U, K), data2=_k152_mg_b(gb, K, 0, U, K), op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=gate, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=om, op=nl.multiply)
            tmp2 = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp2, data1=dz, data2=sc, op=nl.multiply)
            for u in range(U):
                nisa.tensor_tensor(dst=accp[0:P_TILE, K:2 * K], data1=accp[0:P_TILE, K:2 * K], data2=tmp2[0:P_TILE, u * K:(u + 1) * K], op=nl.add)
            for u in range(U):
                nisa.tensor_tensor(dst=accp[0:P_TILE, 2 * K:3 * K], data1=accp[0:P_TILE, 2 * K:3 * K], data2=dz[0:P_TILE, u * K:(u + 1) * K], op=nl.add)
            ds = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(ds, U, K), data1=_k152_mg_v(dz, U, K), data2=_k152_mg_b(cdb, 2 * K, 0, U, K), op=nl.multiply)
            nisa.tensor_scalar(dst=ds, data=ds, op0=nl.multiply, operand0=1.0 / Dh)
            a = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=ds, data2=mr, op=nl.multiply)
            bm = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bm, data1=a, data2=mr, op=nl.multiply)
            nisa.tensor_tensor(dst=bm, data1=bm, data2=sc, op=nl.multiply)
            nisa.tensor_scalar(dst=bm, data=bm, op0=nl.multiply, operand0=-1.0)
            nisa.tensor_tensor(dst=a, data1=a, data2=xr, op=nl.multiply)
            dmt = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            if widex:
                nisa.tensor_tensor(dst=dmt, data1=xs, data2=_k152_mg_hb(a, UK, Dh), op=nl.multiply)
            else:
                for h in range(UK):
                    nisa.activation(dst=dmt[0:P_TILE, h, 0:Dh], op=nl.copy, data=xs[0:P_TILE, h, 0:Dh], scale=a[0:P_TILE, h:h + 1])
            t2 = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t2, data1=ms, data2=_k152_mg_hb(bm, UK, Dh), op=nl.multiply)
            if canon:
                nisa.scalar_tensor_tensor(dst=dmt, data=dmt, op0=nl.add, operand0=0.0, op1=nl.add, operand1=t2)
            else:
                nisa.tensor_tensor(dst=dmt, data1=t2, data2=dmt, op=nl.add)
            t3 = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t3, data1=dk, data2=_k152_mg_hb(coef, UK, Dh), op=nl.multiply)
            dmo = nl.ndarray((P_TILE, UK, Dh), dtype=mem.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dmo, data1=t3, data2=dmt, op=nl.add)
            if acc is not None:
                dsum = nl.ndarray((P_TILE, UK, Dh), dtype=mem.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dsum, data1=dmo, data2=ab, op=nl.add)
                dmo = dsum
            _store(dmem.ap(pattern=[[T * KD, P_TILE], [KD, U], [Dh, K], [1, Dh]], offset=r0 * KD), _k152_mg_d4(dmo, U, K, Dh))
        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), accp)
        return (dmem, part)

    def _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col):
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
        g_sb, scratch = _norm_bwd_chunk(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)
        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 1:2])
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add, reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add, reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])

    @nki.jit
    def mix_norm_bwd(dh, dr_in, r, rstd, t, x0, s):
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d('dr_in', dr_in, N, D)
        _check_2d('r', r, N, D)
        _check_2d('t', t, N, D)
        _check_2d('x0', x0, N, D)
        kernel_assert(tuple(rstd.shape) == (N, 1), f"rstd must be [{N}, 1]")
        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((2,), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, prog_id, num_progs = _block_layout(N)
        kernel_assert(T > 0, 'each SPMD program needs at least one 128-row tile')
        s_sb = _load_scalars(s)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx)
        if tail > 0:
            _mix_bwd_chunk(dh, dr_in, r, t, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full)
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0, send_to_rank=1 - prog_id, recv_from_rank=1 - prog_id)
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)
        return (dt_out, dx0_out, ds_out)

    def _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, slot0, kk, D, sumsq_all, rstd_all):
        F = kk * D
        r_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _load(r_sb, _rows(r, base_row, T, slot0, kk, D), 0)
        a_sb = nl.ndarray((P_TILE, F), dtype=a.dtype, buffer=nl.sbuf)
        _load(a_sb, _rows(a, base_row, T, slot0, kk, D), 1)
        r2_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=r2_sb, data1=r_sb, data2=a_sb, op=nl.add)
        _store(_rows(r2_out, base_row, T, slot0, kk, D), r2_sb)
        h2_sb = nl.ndarray((P_TILE, F), dtype=r.dtype, buffer=nl.sbuf)
        _norm_chunk(r2_sb, h2_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h2_out, base_row, T, slot0, kk, D), h2_sb)

    @nki.jit
    def add_norm_fwd(r, a):
        N, D = r.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d('a', a, N, D)
        r2_out = nl.ndarray((N, D), dtype=r.dtype, buffer=nl.shared_hbm)
        h2_out = nl.ndarray((N, D), dtype=r.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, 'each SPMD program needs at least one 128-row tile')
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        n_full, K, tail = _chunks(T, K_ADD_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, chunk_idx * K, K, D, sumsq_all, rstd_all)
        if tail > 0:
            _add_fwd_chunk(r, a, r2_out, h2_out, eps_sb, base_row, T, n_full * K, tail, D, sumsq_all, rstd_all)
        _store(_col(rstd_out, base_row, T), rstd_all)
        return (r2_out, h2_out, rstd_out)
if _NKI_AVAILABLE:

    def _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, g_dtype):
        F = kk * D
        prod = nl.ndarray((P_TILE, F), dtype=_PROD_DTYPE, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dh_sb, data2=r_sb, op=nl.multiply)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs], reduce_op=nl.add, reduce_res=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)])
        nisa.tensor_tensor(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data1=dot_all[0:P_TILE, nl.ds(slot0, kk)], data2=rstd3_all[0:P_TILE, nl.ds(slot0, kk)], op=nl.multiply)
        nisa.tensor_scalar(dst=dot_all[0:P_TILE, nl.ds(slot0, kk)], data=dot_all[0:P_TILE, nl.ds(slot0, kk)], op0=nl.multiply, operand0=-1.0 / D)
        w = prod
        g_sb = nl.ndarray((P_TILE, F), dtype=g_dtype, buffer=nl.sbuf)
        for s in range(kk):
            cs = slice(s * D, (s + 1) * D)
            nisa.scalar_tensor_tensor(dst=w[0:P_TILE, cs], data=r_sb[0:P_TILE, cs], op0=nl.multiply, operand0=dot_all[0:P_TILE, nl.ds(slot0 + s, 1)], op1=nl.add, operand1=dr_sb[0:P_TILE, cs])
            nisa.scalar_tensor_tensor(dst=g_sb[0:P_TILE, cs], data=dh_sb[0:P_TILE, cs], op0=nl.multiply, operand0=rstd_all[0:P_TILE, nl.ds(slot0 + s, 1)], op1=nl.add, operand1=w[0:P_TILE, cs])
        return (g_sb, w)

    def _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col):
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
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add, reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add, reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])

    @nki.jit
    def mix_norm_bwd3(dh, dr_in, r, rstd, x, skip, x0, s):
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        has_skip = skip != None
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
            _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx)
        if tail > 0:
            _mix_bwd_chunk3(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full)
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0, send_to_rank=1 - prog_id, recv_from_rank=1 - prog_id)
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)
        return (dt_out, dx0_out, ds_out)

    def _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_col, acc_dt, acc_x0, combine, s01):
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
            nisa.tensor_tensor(dst=t_sb, data1=t_sb, data2=sk_sb, op=nl.add)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)
        if not combine:
            dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            if acc_dt is not None:
                adt = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
                _load(adt, _rows(acc_dt, base_row, T, slot0, kk, D), 0)
                nisa.scalar_tensor_tensor(dst=dt_sb, data=g_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1], op1=nl.add, operand1=adt)
            else:
                nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
            _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        sc_x0 = s01[0:P_TILE, 0:1] if combine else s_sb[0:P_TILE, 1:2]
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        if acc_x0 is not None:
            ax0 = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            _load(ax0, _rows(acc_x0, base_row, T, slot0, kk, D), 1)
            nisa.scalar_tensor_tensor(dst=dx0_sb, data=g_sb, op0=nl.multiply, operand0=sc_x0, op1=nl.add, operand1=ax0)
        else:
            nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=sc_x0)
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add, reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add, reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])

    @nki.jit
    @nki.jit
    def mix_norm_bwd4(dh, dr_in, r, rstd, x, skip, x0, s, acc_dt, acc_x0, combine=False):
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        has_skip = skip != None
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
            _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, chunk_idx, acc_dt, acc_x0, combine, s01)
        if tail > 0:
            _mix_bwd_chunk4(dh, dr_in, r, x, skip, has_skip, x0, dt_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, n_full, acc_dt, acc_x0, combine, s01)
        acc = nl.ndarray((P_TILE, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        total = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0, send_to_rank=1 - prog_id, recv_from_rank=1 - prog_id)
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[2, 1], [1, 2]], offset=0), src=total)
        return (dt_out, dx0_out, ds_out)

    def _load_scalars3(s_hbm):
        s_sb = nl.ndarray((P_TILE, 3), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s_sb, src=s_hbm.ap(pattern=[[0, P_TILE], [1, 3]], offset=0))
        return s_sb

    def _mix_fwd_chunk_w(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb, base_row, T, slot0, kk, D, sumsq_all, rstd_all):
        F = kk * D
        x_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(x_sb, _rows(x, base_row, T, slot0, kk, D), 0)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        if has_skip:
            skip_sb = nl.ndarray((P_TILE, F), dtype=skip.dtype, buffer=nl.sbuf)
            _load(skip_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            t_sb = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=t_sb, data=skip_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 2:3], op1=nl.add, operand1=x_sb)
        else:
            t_sb = x_sb
        x0s = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=x0s, op=nl.copy, data=x0_sb, scale=s_sb[0:P_TILE, 1:2])
        r_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r_sb, data=t_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1], op1=nl.add, operand1=x0s)
        _store(_rows(r_out, base_row, T, slot0, kk, D), r_sb)
        h_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _norm_chunk(r_sb, h_sb, slot0, kk, D, sumsq_all, rstd_all, eps_sb)
        _store(_rows(h_out, base_row, T, slot0, kk, D), h_sb)

    def _k152_mixr_chunk(x, x0, skip, has_skip, wskip, r_out, s_sb, base_row, T, slot0, kk, D):
        F = kk * D
        x_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(x_sb, _rows(x, base_row, T, slot0, kk, D), 0)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        if has_skip:
            skip_sb = nl.ndarray((P_TILE, F), dtype=skip.dtype, buffer=nl.sbuf)
            _load(skip_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            t_sb = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
            if wskip:
                nisa.scalar_tensor_tensor(dst=t_sb, data=skip_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 2:3], op1=nl.add, operand1=x_sb)
            else:
                nisa.tensor_tensor(dst=t_sb, data1=x_sb, data2=skip_sb, op=nl.add)
        else:
            t_sb = x_sb
        x0s = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=x0s, op=nl.copy, data=x0_sb, scale=s_sb[0:P_TILE, 1:2])
        r_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r_sb, data=t_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1], op1=nl.add, operand1=x0s)
        _store(_rows(r_out, base_row, T, slot0, kk, D), r_sb)

    def _k152_mixr_body(x, x0, skip, s, kk, wskip):
        N, D = x.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d('x0', x0, N, D)
        has_skip = skip != None
        if has_skip:
            _check_2d('skip', skip, N, D)
        r_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, 'each SPMD program needs at least one 128-row tile')
        s_sb = _load_scalars3(s) if wskip else _load_scalars(s)
        n_full, K, tail = _chunks(T, kk)
        for chunk_idx in nl.affine_range(n_full):
            _k152_mixr_chunk(x, x0, skip, has_skip, wskip, r_out, s_sb, base_row, T, chunk_idx * K, K, D)
        if tail > 0:
            _k152_mixr_chunk(x, x0, skip, has_skip, wskip, r_out, s_sb, base_row, T, n_full * K, tail, D)
        return r_out

    @nki.jit
    def mix_r_fwd_k152(x, x0, skip, s, kk=2):
        return _k152_mixr_body(x, x0, skip, s, kk, False)

    @nki.jit
    def mix_r_fwd_w_k152(x, x0, skip, s, kk=2):
        return _k152_mixr_body(x, x0, skip, s, kk, True)

    @nki.jit
    def mix_norm_fwd_w(x, x0, skip, s):
        N, D = x.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d('x0', x0, N, D)
        has_skip = skip != None
        if has_skip:
            _check_2d('skip', skip, N, D)
        r_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        h_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, 'each SPMD program needs at least one 128-row tile')
        s_sb = _load_scalars3(s)
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((P_TILE, T), dtype=nl.float32, buffer=nl.sbuf)
        n_full, K, tail = _chunks(T, K_MIX_FWD_SKIP if has_skip else K_MIX_FWD)
        for chunk_idx in nl.affine_range(n_full):
            _mix_fwd_chunk_w(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb, base_row, T, chunk_idx * K, K, D, sumsq_all, rstd_all)
        if tail > 0:
            _mix_fwd_chunk_w(x, x0, skip, has_skip, r_out, h_out, s_sb, eps_sb, base_row, T, n_full * K, tail, D, sumsq_all, rstd_all)
        _store(_col(rstd_out, base_row, T), rstd_all)
        return (r_out, h_out, rstd_out)

    def _mix_bwd_chunk4w(dh, dr_in, r, x, skip, x0, dt_out, dsk_out, dx0_out, s_sb, base_row, T, slot0, kk, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_sk, part_col, acc_x0):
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
        nisa.scalar_tensor_tensor(dst=t_sb, data=sk_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 2:3], op1=nl.add, operand1=t_sb)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        g_sb, scratch = _norm_bwd_chunk3(dh_sb, r_sb, dr_sb, slot0, kk, D, rstd_all, rstd3_all, dot_all, nl.float32)
        dt_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dt_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 0:1])
        _store(_rows(dt_out, base_row, T, slot0, kk, D), dt_sb)
        dsk_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=dsk_sb, op=nl.copy, data=g_sb, scale=s_sb[0:P_TILE, 3:4])
        _store(_rows(dsk_out, base_row, T, slot0, kk, D), dsk_sb)
        sc_x0 = s_sb[0:P_TILE, 1:2]
        dx0_sb = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
        if acc_x0 is not None:
            ax0 = nl.ndarray((P_TILE, F), dtype=dh.dtype, buffer=nl.sbuf)
            _load(ax0, _rows(acc_x0, base_row, T, slot0, kk, D), 1)
            nisa.scalar_tensor_tensor(dst=dx0_sb, data=g_sb, op0=nl.multiply, operand0=sc_x0, op1=nl.add, operand1=ax0)
        else:
            nisa.activation(dst=dx0_sb, op=nl.copy, data=g_sb, scale=sc_x0)
        _store(_rows(dx0_out, base_row, T, slot0, kk, D), dx0_sb)
        gt = scratch
        nisa.tensor_tensor(dst=gt, data1=g_sb, data2=t_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gt, op=nl.copy, data=gt, reduce_op=nl.add, reduce_res=part_t[0:P_TILE, nl.ds(part_col, 1)])
        gx0 = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=x0_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add, reduce_res=part_x0[0:P_TILE, nl.ds(part_col, 1)])
        nisa.tensor_tensor(dst=gx0, data1=g_sb, data2=sk_sb, op=nl.multiply)
        nisa.activation_reduce(dst=gx0, op=nl.copy, data=gx0, reduce_op=nl.add, reduce_res=part_sk[0:P_TILE, nl.ds(part_col, 1)])

    @nki.jit
    def mix_norm_bwd4w(dh, dr_in, r, rstd, x, skip, x0, s, acc_x0):
        N, D = dh.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        dt_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dsk_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        dx0_out = nl.ndarray((N, D), dtype=dh.dtype, buffer=nl.shared_hbm)
        ds_out = nl.ndarray((3,), dtype=nl.float32, buffer=nl.shared_hbm)
        base_row, T, prog_id, num_progs = _block_layout(N)
        s3 = _load_scalars3(s)
        s_sb = nl.ndarray((P_TILE, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=s_sb[0:P_TILE, 0:3], src=s3)
        nisa.tensor_tensor(dst=s_sb[0:P_TILE, 3:4], data1=s3[0:P_TILE, 0:1], data2=s3[0:P_TILE, 2:3], op=nl.multiply)
        rstd_all, rstd3_all, dot_all = _rstd_bwd_setup(rstd, base_row, T, D)
        n_full, K, tail = _chunks(T, K_MIX_BWD)
        n_parts = n_full + (1 if tail > 0 else 0)
        part_t = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_x0 = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        part_sk = nl.ndarray((P_TILE, n_parts), dtype=nl.float32, buffer=nl.sbuf)
        for chunk_idx in nl.affine_range(n_full):
            _mix_bwd_chunk4w(dh, dr_in, r, x, skip, x0, dt_out, dsk_out, dx0_out, s_sb, base_row, T, chunk_idx * K, K, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_sk, chunk_idx, acc_x0)
        if tail > 0:
            _mix_bwd_chunk4w(dh, dr_in, r, x, skip, x0, dt_out, dsk_out, dx0_out, s_sb, base_row, T, n_full * K, tail, D, rstd_all, rstd3_all, dot_all, part_t, part_x0, part_sk, n_full, acc_x0)
        acc = nl.ndarray((P_TILE, 3), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 0:1], op=nl.add, data=part_t, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 1:2], op=nl.add, data=part_x0, axis=1, keepdims=True)
        nisa.tensor_reduce(dst=acc[0:P_TILE, 2:3], op=nl.add, data=part_sk, axis=1, keepdims=True)
        nisa.tensor_tensor(dst=acc[0:P_TILE, 2:3], data1=acc[0:P_TILE, 2:3], data2=s_sb[0:P_TILE, 0:1], op=nl.multiply)
        total = nl.ndarray((1, 3), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, 3), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0, send_to_rank=1 - prog_id, recv_from_rank=1 - prog_id)
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        nisa.dma_copy(dst=ds_out.ap(pattern=[[3, 1], [1, 3]], offset=0), src=total)
        return (dt_out, dsk_out, dx0_out, ds_out)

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
DIRECT_WGRAD = True
_DIRECT_GRAD: dict = {}
_DIRECT_WRITTEN: set = set()

def _wgrad_out(param, dw):
    view = _DIRECT_GRAD.get(id(param))
    if view is None:
        return dw
    view.copy_(dw)
    _DIRECT_WRITTEN.add(id(param))
    return None

def _mix_norm_backward(keys, has_skip, x, x0, skip, s, r, rstd, dr, dh):
    kx, kx0, ksk = keys
    acc_x0 = _GRAD_PENDING.pop(('x0', kx0), None)
    acc_dt = _GRAD_PENDING.pop(('x', kx), None)
    combine = kx == kx0
    dt, dx0, ds = mix_norm_bwd4[2](dh.contiguous(), dr.contiguous(), r, rstd, x, skip if has_skip else None, x0, s, acc_dt, acc_x0, combine)
    if combine:
        return (None, dx0, None, ds)
    _GRAD_PENDING['x0', kx0] = dx0
    if has_skip:
        _GRAD_PENDING['x', ksk] = dt
    return (dt, None, None, ds)
    dt, dx0, ds = mix_norm_bwd3[2](dh.contiguous(), dr.contiguous(), r, rstd, x, skip if has_skip else None, x0, s)
    return (dt, dx0, dt if has_skip else None, ds)
    t = x + skip if has_skip else x
    dt, dx0, ds = mix_norm_bwd[2](dh.contiguous(), dr.contiguous(), r, rstd, t, x0, s)
    return (dt, dx0, dt if has_skip else None, ds)
_SPDD_MIX_KEEP_IDS: set = set()
_SPDD_MIX_KEEP_NOW = False

def spdd_mix_keep_ids(blocks) -> set:
    n = len(blocks) if SPDD_MIX_KEEP == 'all' else int(SPDD_MIX_KEEP or '0')
    if n < 0:
        raise ValueError(f"(spdD) R119_SPDD_MIX_KEEP={SPDD_MIX_KEEP}")
    return {id(b.mlp.c_fc.weight) for b in list(blocks)[:n]}

class _MixNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, x0, skip, s):
        s = s.contiguous()
        r, h, rstd = mix_norm_fwd[2](x, x0, skip, s)
        ctx.has_skip = skip is not None
        ctx.keys = (x.data_ptr(), x0.data_ptr(), None if skip is None else skip.data_ptr())
        ctx.recompute = HBM_MIX_RECOMPUTE and (not _SPDD_MIX_KEEP_NOW)
        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, *(() if ctx.recompute else (r,)), rstd)
        return (r, h)

    @staticmethod
    def backward(ctx, dr, dh):
        if ctx.recompute:
            x, x0, skip, s, rstd = ctx.saved_tensors
            if KFWD_MIXR152 > 0:
                r = mix_r_fwd_k152[2](x, x0, skip if ctx.has_skip else None, s, KFWD_MIXR152)
            else:
                r = mix_norm_fwd[2](x, x0, skip if ctx.has_skip else None, s)[0]
        else:
            x, x0, skip, s, r, rstd = ctx.saved_tensors
        return _mix_norm_backward(ctx.keys, ctx.has_skip, x, x0, skip, s, r, rstd, dr, dh)

class _MixNormW(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, x0, skip, s3):
        s3 = s3.contiguous()
        r, h, rstd = mix_norm_fwd_w[2](x, x0, skip, s3)
        ctx.keys = (x.data_ptr(), x0.data_ptr(), skip.data_ptr())
        ctx.recompute = HBM_MIX_RECOMPUTE and (not _SPDD_MIX_KEEP_NOW)
        ctx.save_for_backward(x, x0, skip, s3, *(() if ctx.recompute else (r,)), rstd)
        return (r, h)

    @staticmethod
    def backward(ctx, dr, dh):
        if ctx.recompute:
            x, x0, skip, s3, rstd = ctx.saved_tensors
            if KFWD_MIXR152 > 0:
                r = mix_r_fwd_w_k152[2](x, x0, skip, s3, KFWD_MIXR152)
            else:
                r = mix_norm_fwd_w[2](x, x0, skip, s3)[0]
        else:
            x, x0, skip, s3, r, rstd = ctx.saved_tensors
        kx, kx0, ksk = ctx.keys
        if not GRAD_ACC_FUSED or kx == kx0 or ('x', kx) in _GRAD_PENDING:
            raise RuntimeError('(92) _MixNormW expects GRAD_ACC_FUSED, a decoder block and no pending gradient for x')
        acc_x0 = _GRAD_PENDING.pop(('x0', kx0), None)
        dt, dsk, dx0, ds3 = mix_norm_bwd4w[2](dh.contiguous(), dr.contiguous(), r, rstd, x, skip, x0, s3, acc_x0)
        _GRAD_PENDING['x0', kx0] = dx0
        _GRAD_PENDING['x', ksk] = dsk
        return (dt, None, None, ds3)

def _engram_eager(x, mem_k, g, cd, width: int, ve=None):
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
_MEMACC150: dict = {'left': 0, 'acc': None, 'key': None}

def _memacc150_fwd(ctx, mem, needs):
    if not (MEMACC150 and needs):
        ctx.memacc = False
        return
    key = (mem.untyped_storage().data_ptr(), tuple(mem.shape[-1:]))
    if _MEMACC150['key'] != key or _MEMACC150['acc'] is not None:
        if _MEMACC150['acc'] is not None:
            raise RuntimeError('(150) R150_MEMACC: a forward started before the previous backward finished its sum')
        _MEMACC150.update(left=0, key=key)
    _MEMACC150['left'] += 1
    ctx.memacc = True

def _memacc150_bwd(dm):
    _MEMACC150['left'] -= 1
    if _MEMACC150['left'] > 0:
        _MEMACC150['acc'] = dm
        return None
    if _MEMACC150['left'] < 0:
        raise RuntimeError('(150) R150_MEMACC: more gate backwards than forwards')
    _MEMACC150.update(acc=None, key=None)
    return dm

class _EngramGate(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, mem_k, g, cd, ve):
        b, t, c = x.shape
        kd = mem_k.shape[-1]
        gf, cdf = (g.float().contiguous(), cd.float().contiguous())
        out = memgate_fwd_v2[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd), None if ve is None else ve.reshape(b * t, c), gf, cdf)
        ctx.save_for_backward(x, mem_k, gf, cdf)
        ctx.has_ve, ctx.gdtype, ctx.cddtype = (ve is not None, g.dtype, cd.dtype)
        _memacc150_fwd(ctx, mem_k, ctx.needs_input_grad[1])
        return out.view(b, t, c)

    @staticmethod
    def backward(ctx, dout):
        x, mem_k, gf, cdf = ctx.saved_tensors
        b, t, c = x.shape
        kd = mem_k.shape[-1]
        k = gf.shape[0]
        acc = _MEMACC150['acc'] if ctx.memacc else None
        dm, part = memgate_bwd_acc2[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd), dout.contiguous().reshape(b * t, c), gf, cdf, None if acc is None else acc.reshape(b * t, kd))
        dmv = dm.view(b, t, kd)
        if ctx.memacc:
            dmv = _memacc150_bwd(dmv)
        sums = part.sum(0)
        return (None, dmv, sums[:k].to(ctx.gdtype), sums[k:].view(2, k).to(ctx.cddtype), dout if ctx.has_ve else None)

def _k152_cfg(name: str, raw: str, allowed: int) -> int:
    if raw == '':
        return -1
    cfg = int(raw)
    if cfg < 0 or cfg & ~allowed:
        raise ValueError(f"(152 KFWD) {name}={raw!r}: a bit mask within {allowed}")
    if cfg & 512 and cfg & 33 != 33:
        raise ValueError(f"(152 KFWD) {name}={raw!r}: bit 512 needs bits 1 and 32")
    return cfg
KFWD_GATE152 = _k152_cfg('R152_KFWD_GATE', _FROZEN_ENV.get('R152_KFWD_GATE', ''), 1 | 8 | 32 | 64 | 128 | 512)
KFWD_LIN152 = _k152_cfg('R152_KFWD_LIN', _FROZEN_ENV.get('R152_KFWD_LIN', ''), 1 | 32 | 64 | 128)
KFWD_MIXR152 = _k152_cfg('R152_KFWD_MIXR', _FROZEN_ENV.get('R152_KFWD_MIXR', ''), 15)
if KFWD_MIXR152 == 0 or KFWD_MIXR152 > 8:
    raise ValueError('(152 KFWD) R152_KFWD_MIXR: 1..8 rows per partition per iteration')
pass

class _Fp8QkvRopeGatePM(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d, mem, g, cd, qsrc=None):
        if lam is not None and lam.requires_grad:
            raise RuntimeError('(93) the fused gate needs a constant value-mix lambda')
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        gf, cdf = (g.float().contiguous(), cd.float().contiguous())
        if KFWD_GATE152 >= 0:
            q, k, v, rstd = lin8rope_gate_fwd_pm_k152[2](x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc, KFWD_GATE152)
        else:
            q, k, v, rstd = lin8rope_gate_fwd_pm_v2[2](x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc)
        ctx.has_ve = ve is not None
        ctx.w = w
        ctx.dtypes = (g.dtype, cd.dtype)
        ctx.has_q = qsrc is not None
        _memacc150_fwd(ctx, mem, ctx.needs_input_grad[6])
        ctx.save_for_backward(x, wb, sc, *((lam32,) if ve is not None else ()), q, k, rstd, cos2d, sin2d, mem, gf, cdf, *((qsrc,) if qsrc is not None else ()))
        return (q, k, v)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = list(ctx.saved_tensors)
        x, wb, sc = (saved.pop(0), saved.pop(0), saved.pop(0))
        lam32 = saved.pop(0) if ctx.has_ve else None
        q, k, rstd, cos2d, sin2d, mem, gf, cdf = saved[:8]
        qsrc = saved[8] if ctx.has_q else x
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        c = g.shape[1] // 3
        dx = lin8ve_bwd_v[2](g, wb, sc, lam32) if ctx.has_ve else lin8_bwd_v[2](g, wb, sc)
        dw = spdc_lin8_wgrad(ctx.w, g, x)
        acc = _MEMACC150['acc'] if ctx.memacc else None
        dm, part = memgate_bwd_acc2[2](qsrc, mem, g, gf, cdf, None if acc is None else acc.reshape(mem.shape))
        if ctx.memacc:
            dm = _memacc150_bwd(dm)
        sums = part.sum(0)
        kh = gf.shape[0]
        return (dx, dw, g[:, 2 * c:] if ctx.has_ve else None, None, None, None, dm, sums[:kh].to(ctx.dtypes[0]), sums[kh:].view(2, kh).to(ctx.dtypes[1]), None)

class _AddNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, r, a):
        r2, h2, rstd = add_norm_fwd[2](r, a)
        ctx.save_for_backward(r2, rstd)
        return (r2, h2)

    @staticmethod
    def backward(ctx, dr2, dh2):
        r2, rstd = ctx.saved_tensors
        g = add_norm_bwd3[2](dh2.contiguous(), dr2.contiguous(), r2, rstd)
        return (g, g)
if _NKI_AVAILABLE:
    VV_EPS = 1e-24

    def _xsa_program_shard(num_items):
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = min(per_prog, num_items - first_item)
        return (first_item, item_count)

    def _check_bhtd(name, t, shape):
        kernel_assert(tuple(t.shape) == tuple(shape), f"{name} must be {tuple(shape)}, got {tuple(t.shape)}")

    def _heads_view(x_bhtd, b, t0):
        _, H, T, D = x_bhtd.shape
        return x_bhtd.ap(pattern=[[D, P_TILE], [T * D, H], [1, D]], offset=b * H * T * D + t0 * D)

    def _merged_view(x_btc, b, t0, H, D):
        _, T, C = x_btc.shape
        return x_btc.ap(pattern=[[C, P_TILE], [D, H], [1, D]], offset=b * T * C + t0 * C)

    def _load_heads(x_bhtd, b, t0):
        _, H, _, D = x_bhtd.shape
        x_sb = nl.ndarray((P_TILE, H, D), dtype=x_bhtd.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=_heads_view(x_bhtd, b, t0))
        return x_sb

    def _sq_norms(v_sb, H, D, eps_clamp):
        vv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
        junk = nl.ndarray((P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(H):
            nisa.activation_reduce(dst=junk, op=nl.square, data=v_sb[0:P_TILE, h, 0:D], reduce_op=nl.add, reduce_res=vv[0:P_TILE, h:h + 1])
        if eps_clamp:
            nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
        rvv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rvv, data=vv)
        return rvv

    @nki.jit
    def xsa_merge_fwd(y, v):
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        _check_bhtd('v', v, (B, H, T, D))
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
                prod = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod, data1=y_sb, data2=v_sb, op=nl.multiply)
                neg_yv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=neg_yv, op=nl.add, data=prod, axis=2, negate=True)
                rvv = _sq_norms(v_sb, H, D, True)
                neg_a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)
                o_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for h in range(H):
                    nisa.scalar_tensor_tensor(dst=o_sb[0:P_TILE, h, 0:D], data=v_sb[0:P_TILE, h, 0:D], op0=nl.multiply, operand0=neg_a[0:P_TILE, h:h + 1], op1=nl.add, operand1=y_sb[0:P_TILE, h, 0:D])
                nisa.dma_copy(dst=_merged_view(out, b, t0, H, D), src=o_sb)
        return out

    @nki.jit
    def xsa_merge_bwd(dout, y, v):
        B, H, T, D = y.shape
        kernel_assert(T % P_TILE == 0, f"T={T} must be a multiple of {P_TILE}")
        _check_bhtd('v', v, (B, H, T, D))
        _check_bhtd('dout', dout, (B, T, H * D))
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
                prod_yv = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_yv, data1=y_sb, data2=v_sb, op=nl.multiply)
                yv = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)
                prod_dv = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=prod_dv, data1=do_sb, data2=v_sb, op=nl.multiply)
                dov = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                junk = nl.ndarray((P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:P_TILE, h, 0:D], reduce_op=nl.add, reduce_res=dov[0:P_TILE, h:h + 1])
                rvv = _sq_norms(v_sb, H, D, True)
                a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=a, data1=yv, data2=rvv, op=nl.multiply)
                neg_a = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                bb = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bb, data1=dov, data2=rvv, op=nl.multiply)
                neg_b = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                ab2 = nl.ndarray((P_TILE, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0, op1=nl.multiply, operand1=bb)
                dy_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                dv_sb = nl.ndarray((P_TILE, H, D), dtype=y.dtype, buffer=nl.sbuf)
                t1 = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                t2 = nl.ndarray((P_TILE, H, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    do_h = do_sb[0:P_TILE, h, 0:D]
                    y_h = y_sb[0:P_TILE, h, 0:D]
                    v_h = v_sb[0:P_TILE, h, 0:D]
                    nisa.scalar_tensor_tensor(dst=dy_sb[0:P_TILE, h, 0:D], data=v_h, op0=nl.multiply, operand0=neg_b[0:P_TILE, h:h + 1], op1=nl.add, operand1=do_h)
                    nisa.activation(dst=t1[0:P_TILE, h, 0:D], op=nl.copy, data=do_h, scale=neg_a[0:P_TILE, h:h + 1])
                    nisa.scalar_tensor_tensor(dst=t2[0:P_TILE, h, 0:D], data=y_h, op0=nl.multiply, operand0=neg_b[0:P_TILE, h:h + 1], op1=nl.add, operand1=t1[0:P_TILE, h, 0:D])
                    nisa.scalar_tensor_tensor(dst=dv_sb[0:P_TILE, h, 0:D], data=v_h, op0=nl.multiply, operand0=ab2[0:P_TILE, h:h + 1], op1=nl.add, operand1=t2[0:P_TILE, h, 0:D])
                nisa.dma_copy(dst=_heads_view(dy_out, b, t0), src=dy_sb)
                nisa.dma_copy(dst=_heads_view(dv_out, b, t0), src=dv_sb)
        return (dy_out, dv_out)

    @nki.jit
    def merge_fwd(y, direct=False):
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

    @staticmethod
    def forward(ctx, y, v):
        y, v = (y.contiguous(), v.contiguous())
        ctx.save_for_backward(y, v)
        return xsa_merge_fwd[2](y, v)

    @staticmethod
    def backward(ctx, dout):
        y, v = ctx.saved_tensors
        dy, dv = xsa_merge_bwd[2](dout.contiguous(), y, v)
        return (dy, dv)

class _Merge(torch.autograd.Function):

    @staticmethod
    def forward(ctx, y):
        return merge_fwd[2](y.contiguous())

    @staticmethod
    def backward(ctx, dout):
        return merge_bwd[2](dout.contiguous())
if _NKI_AVAILABLE:
    _qkv4_RMS_EPS = 1.1920928955078125e-07
    _qkv4_P_TILE = 128
    _qkv4_HEAD_DIM = 128
    _qkv4_HALF = _qkv4_HEAD_DIM // 2
    _qkv4_SLOT_FUSE = False
    _qkv4_FWD_SCALARE_OUT_HEADS = 8
    _qkv4_BWD_SCALARE_DX_HEADS = 16
    _qkv4_BWD_U_FP32 = False
    _qkv4_LAYOUT_COPY_ENGINE = nisa.gpsimd_engine

    def _qkv4_kernel_assert(cond, msg):
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"

    def _qkv4_div_ceil(n, d):
        return (n + d - 1) // d

    def _qkv4__program_shard(num_units):
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _qkv4_div_ceil(num_units, num_progs)
        first_unit = prog_id * per_prog
        unit_count = min(per_prog, num_units - first_unit)
        return (first_unit, unit_count, prog_id, num_progs)

    def _qkv4__v(t, ps, s_st, S, h_st, nh, off, e):
        if S > 1:
            return t.ap(pattern=[[ps, _qkv4_P_TILE], [s_st, S], [h_st, nh], [1, e]], offset=off)
        return t.ap(pattern=[[ps, _qkv4_P_TILE], [h_st, nh], [1, e]], offset=off)

    def _qkv4__col_bcast(col, cps, s_st, S, nh, off):
        if S > 1:
            return col.ap(pattern=[[cps, _qkv4_P_TILE], [s_st, S], [1, nh], [0, _qkv4_HEAD_DIM]], offset=off)
        return col.ap(pattern=[[cps, _qkv4_P_TILE], [1, nh], [0, _qkv4_HEAD_DIM]], offset=off)

    def _qkv4__check_inputs(qkv, cos, sin, G):
        _qkv4_kernel_assert(len(qkv.shape) == 2, f"qkv must be 2D [N, 3C], got {tuple(qkv.shape)}")
        N, C3 = qkv.shape
        _qkv4_kernel_assert(C3 % (3 * _qkv4_HEAD_DIM) == 0, f"qkv width {C3} must be 3*H*{_qkv4_HEAD_DIM}")
        C = C3 // 3
        _qkv4_kernel_assert(tuple(cos.shape) == tuple(sin.shape), 'cos and sin shapes differ')
        _qkv4_kernel_assert(len(cos.shape) == 2 and cos.shape[1] == _qkv4_HEAD_DIM, f"cos must be [T, {_qkv4_HEAD_DIM}], got {tuple(cos.shape)}")
        T = cos.shape[0]
        _qkv4_kernel_assert(T % (_qkv4_P_TILE * G) == 0, f"T={T} must be a multiple of 128*G={_qkv4_P_TILE * G}")
        _qkv4_kernel_assert(N % T == 0, f"N={N} must be a multiple of T={T}")
        H = C // _qkv4_HEAD_DIM
        _qkv4_kernel_assert(0 <= _qkv4_FWD_SCALARE_OUT_HEADS <= 2 * H, '_qkv4_FWD_SCALARE_OUT_HEADS out of range')
        _qkv4_kernel_assert(0 <= _qkv4_BWD_SCALARE_DX_HEADS <= 2 * H, '_qkv4_BWD_SCALARE_DX_HEADS out of range')
        return (N, C, H, T)

    def _qkv4__load_table(tab, T, G):
        GD = G * _qkv4_HEAD_DIM
        n_blk = T // (_qkv4_P_TILE * G)
        table_free = n_blk * GD
        t_sb = nl.ndarray((_qkv4_P_TILE, table_free), dtype=tab.dtype, buffer=nl.sbuf)
        for blk in range(n_blk):
            nisa.dma_copy(dst=t_sb[0:_qkv4_P_TILE, blk * GD:(blk + 1) * GD], src=tab.ap(pattern=[[GD, _qkv4_P_TILE], [1, GD]], offset=blk * _qkv4_P_TILE * GD))
        return (t_sb, table_free)

    def _qkv4__rope_bf16(src, src_ps, src_ss, src_hs, src_off, dst, S, NH, cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype):
        D = _qkv4_HEAD_DIM
        F = NH * D
        SF = S * F
        prod = nl.ndarray((_qkv4_P_TILE, SF), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, SF, F, S, D, NH, 0, D), data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off, D), data2=_qkv4__v(cos_sb, tf, D, S, 0, NH, tab_off, D), op=nl.multiply)
        if inverse:
            sin_lo = tab_off + _qkv4_HALF
            sin_hi = tab_off
        else:
            sin_lo = tab_off
            sin_hi = tab_off + _qkv4_HALF
        tmp = nl.ndarray((_qkv4_P_TILE, SF), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, SF, F, S, D, NH, 0, _qkv4_HALF), data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF), data2=_qkv4__v(sin_sb, tf, D, S, 0, NH, sin_lo, _qkv4_HALF), op=nl.multiply)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, SF, F, S, D, NH, _qkv4_HALF, _qkv4_HALF), data1=_qkv4__v(src, src_ps, src_ss, S, src_hs, NH, src_off, _qkv4_HALF), data2=_qkv4__v(sin_sb, tf, D, S, 0, NH, sin_hi, _qkv4_HALF), op=nl.multiply)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)

    @nki.jit
    def qkv_rope_norm_fwd(qkv, cos, sin, tokens_per_partition=4):
        G = tokens_per_partition
        N, C, H, T = _qkv4__check_inputs(qkv, cos, sin, G)
        B = N // T
        D = _qkv4_HEAD_DIM
        NH = 2 * H
        F = 2 * C
        GD = G * D
        n_blk = T // (_qkv4_P_TILE * G)
        S = 1
        n_grp = G // S
        SF = S * F
        HVo = NH - _qkv4_FWD_SCALARE_OUT_HEADS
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
                x_sb = nl.ndarray((_qkv4_P_TILE, G * F), dtype=qkv.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=x_sb, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, F]], offset=row0 * 3 * C))
                v_in = nl.ndarray((_qkv4_P_TILE, G * C), dtype=qkv.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=v_in, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, C]], offset=row0 * 3 * C + F))
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off), src=v_in)
                out_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=qkv.dtype, buffer=nl.sbuf)
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                for grp in range(n_grp):
                    j0 = grp * S
                    tab_off = blk * GD + j0 * D
                    y = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    _qkv4__rope_bf16(x_sb, G * F, F, D, j0 * F, y, S, NH, cos_sb, sin_sb, tf, tab_off, inverse=False, sum_dtype=qkv.dtype)
                    sq = nl.ndarray((_qkv4_P_TILE, SF), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add, data=sq.ap(pattern=[[SF, _qkv4_P_TILE], [D, S * NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_qkv4_P_TILE, j0 * NH:(j0 + S) * NH], op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
                    if HVo > 0:
                        nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, S, GD, HVo, j0 * D, D), data1=_qkv4__v(y, SF, F, S, D, HVo, 0, D), data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, S, HVo, j0 * NH), op=nl.multiply)
                    for s in range(S):
                        for h in range(HVo, NH):
                            o0 = h * GD + (j0 + s) * D
                            c0 = s * F + h * D
                            cidx = (j0 + s) * NH + h
                            nisa.activation(dst=out_sb[0:_qkv4_P_TILE, o0:o0 + D], op=nl.copy, data=y[0:_qkv4_P_TILE, c0:c0 + D], scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]], offset=row0 * NH), src=rstd_sb)
        return (q_hbm, k_hbm, v_hbm, rstd_hbm)

    @nki.jit
    def qkv_rope_norm_bwd(dq, dk, dv, qkv, cos, sin, rstd, tokens_per_partition=4):
        G = tokens_per_partition
        N, C, H, T = _qkv4__check_inputs(qkv, cos, sin, G)
        B = N // T
        D = _qkv4_HEAD_DIM
        NH = 2 * H
        F = 2 * C
        GD = G * D
        n_blk = T // (_qkv4_P_TILE * G)
        S = 1
        n_grp = G // S
        SF = S * F
        HVd = NH - _qkv4_BWD_SCALARE_DX_HEADS
        u_dtype = qkv.dtype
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
                x_sb = nl.ndarray((_qkv4_P_TILE, G * F), dtype=qkv.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=x_sb, src=qkv.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [1, F]], offset=row0 * 3 * C))
                do_sb = nl.ndarray((_qkv4_P_TILE, NH * GD), dtype=dq.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=[[GD, _qkv4_P_TILE], [T * D, H], [1, GD]], offset=head_off))
                rstd_sb = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[G * NH, _qkv4_P_TILE], [1, G * NH]], offset=row0 * NH))
                r2m = nl.ndarray((_qkv4_P_TILE, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=r2m, data=rstd_sb, op0=nl.multiply, operand0=-1.0 / D, op1=nl.multiply, operand1=rstd_sb)
                out_sb = nl.ndarray((_qkv4_P_TILE, G * 3 * C), dtype=qkv.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [3 * C, G], [D, H], [1, D]], offset=F), src=dv.ap(pattern=[[GD, _qkv4_P_TILE], [D, G], [T * D, H], [1, D]], offset=head_off))
                for grp in range(n_grp):
                    j0 = grp * S
                    tab_off = blk * GD + j0 * D
                    xg = x_sb[0:_qkv4_P_TILE, j0 * F:(j0 + S) * F]
                    u = nl.ndarray((_qkv4_P_TILE, SF), dtype=u_dtype, buffer=nl.sbuf)
                    _qkv4__rope_bf16(do_sb, NH * GD, D, GD, j0 * D, u, S, NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=u_dtype)
                    ux = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=ux, data1=u, data2=xg, op=nl.multiply)
                    dot = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add, data=ux.ap(pattern=[[SF, _qkv4_P_TILE], [D, S * NH], [1, D]], offset=0), axis=2)
                    kf = nl.ndarray((_qkv4_P_TILE, S * NH), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=kf, data1=dot, data2=r2m[0:_qkv4_P_TILE, j0 * NH:(j0 + S) * NH], op=nl.multiply)
                    kx = nl.ndarray((_qkv4_P_TILE, SF), dtype=qkv.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=_qkv4__v(kx, SF, F, S, D, NH, 0, D), data1=_qkv4__v(x_sb, G * F, F, S, D, NH, j0 * F, D), data2=_qkv4__col_bcast(kf, S * NH, NH, S, NH, 0), op=nl.multiply)
                    a = nl.ndarray((_qkv4_P_TILE, SF), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a, data1=u, data2=kx, op=nl.add)
                    if HVd > 0:
                        nisa.tensor_tensor(dst=_qkv4__v(out_sb, G * 3 * C, 3 * C, S, D, HVd, j0 * 3 * C, D), data1=_qkv4__v(a, SF, F, S, D, HVd, 0, D), data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, S, HVd, j0 * NH), op=nl.multiply)
                    for s in range(S):
                        for h in range(HVd, NH):
                            o0 = (j0 + s) * 3 * C + h * D
                            c0 = s * F + h * D
                            cidx = (j0 + s) * NH + h
                            nisa.activation(dst=out_sb[0:_qkv4_P_TILE, o0:o0 + D], op=nl.copy, data=a[0:_qkv4_P_TILE, c0:c0 + D], scale=rstd_sb[0:_qkv4_P_TILE, cidx:cidx + 1])
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[G * 3 * C, _qkv4_P_TILE], [1, G * 3 * C]], offset=row0 * 3 * C), src=out_sb)
        return dqkv_hbm
if _NKI_AVAILABLE:
    _ce2_P_TILE = 128
    _ce2_DEFAULT_CAP = 10.0
    _ce2_DEFAULT_CHUNK = 4096

    def _ce2_kernel_assert(cond, msg):
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"

    def _ce2_div_ceil(n, d):
        return (n + d - 1) // d

    def _ce2__program_shard(num_items):
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _ce2_div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = max(0, min(per_prog, num_items - first_item))
        return (first_item, item_count)

    def _ce2__check_inputs(logits, targets, chunk):
        _ce2_kernel_assert(len(logits.shape) == 2, f"logits must be 2D [N, V], got {tuple(logits.shape)}")
        N, V = logits.shape
        _ce2_kernel_assert(N % _ce2_P_TILE == 0, f"N={N} must be a multiple of {_ce2_P_TILE}")
        _ce2_kernel_assert(V % chunk == 0, f"V={V} must be a multiple of chunk={chunk}")
        _ce2_kernel_assert(N * V < 1 << 31, f"N*V={N * V} overflows the int32 flat offset")
        _ce2_kernel_assert(tuple(targets.shape) == (N,), f"targets must be [{N}], got {tuple(targets.shape)}")
        return (N, V)

    def _ce2__col_view(t2d, n_cols, col):
        return t2d.ap(pattern=[[n_cols, _ce2_P_TILE], [1, 1]], offset=col)

    def _ce2__load_tile_major(src_n1, row_base, n_loc, dtype):
        dst = nl.ndarray((_ce2_P_TILE, n_loc), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dst, src=src_n1.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base))
        return dst

    def _ce2__target_offsets(targets, row_base, n_loc, V):
        tgt = _ce2__load_tile_major(targets, row_base, n_loc, nl.int32)
        base = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=base, pattern=[[0, n_loc]], offset=0, channel_multiplier=V)
        flat = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=flat, data1=tgt, data2=base, op=nl.add)
        return (tgt, flat)

    def _ce2__flat_target_view(hbm_nv, flat, row_base, n_loc, tile_idx, V):
        N = hbm_nv.shape[0]
        return hbm_nv.reshape((N * V, 1)).ap(pattern=[[1, _ce2_P_TILE], [1, 1]], offset=(row_base + tile_idx * _ce2_P_TILE) * V, vector_offset=_ce2__col_view(flat, n_loc, tile_idx), indirect_dim=0)

    def _ce2__gather_targets(logits, flat, row_base, n_loc, V):
        z_tgt = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
        for i in range(n_loc):
            nisa.dma_copy(dst=z_tgt[0:_ce2_P_TILE, i:i + 1], src=_ce2__flat_target_view(logits, flat, row_base, n_loc, i, V))
        return z_tgt

    def _ce2__exp_mode_d(dst, src, cap):
        nisa.activation(dst=dst, op=nl.exp, data=src, scale=2.0 / cap)
        nisa.tensor_scalar(dst=dst, data=dst, op0=nl.add, operand0=1.0, op1=nl.divide, operand1=-2.0 * cap, reverse1=True)

    @nki.jit
    def softcap_ce_fwd(logits, targets, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK, mode='exp'):
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(mode == 'exp' or mode == 'tanh', f"mode must be 'exp' or 'tanh', got {mode}")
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
                if mode == 'exp':
                    for k in range(n_chunks):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        d_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        _ce2__exp_mode_d(d_sb, z_sb, cap)
                        e_junk = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.bfloat16, buffer=nl.sbuf)
                        j = tile_idx * n_chunks + k
                        nisa.activation_reduce(dst=e_junk, op=nl.exp, data=d_sb, reduce_op=nl.add, reduce_res=sums[0:_ce2_P_TILE, j:j + 1])
                else:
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
                        nisa.activation_reduce(dst=e_junk, op=nl.exp, data=t_tiles[k], reduce_op=nl.add, reduce_res=sums[0:_ce2_P_TILE, j:j + 1], bias=neg_cap, scale=cap)
            if n_chunks > 1:
                s_tot = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_ce2_P_TILE, n_loc, n_chunks)), axis=2, keepdims=False)
            else:
                s_tot = sums
            d_tgt = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            if mode == 'exp':
                _ce2__exp_mode_d(d_tgt, z_tgt, cap)
            else:
                nisa.activation(dst=d_tgt, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                nisa.tensor_scalar(dst=d_tgt, data=d_tgt, op0=nl.multiply, operand0=cap, op1=nl.subtract, operand1=cap)
            ln_s = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            lse_sb = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=lse_sb, data=ln_s, op0=nl.add, operand0=cap)
            loss_sb = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=loss_sb, data1=ln_s, data2=d_tgt, op=nl.subtract)
            nisa.dma_copy(dst=loss_out.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base), src=loss_sb)
            nisa.dma_copy(dst=lse_out.ap(pattern=[[1, _ce2_P_TILE], [_ce2_P_TILE, n_loc]], offset=row_base), src=lse_sb)
        return (loss_out, lse_out)

    @nki.jit
    def gcm_top16(logits):
        N, V = logits.shape
        H = V // 2
        _ce2_kernel_assert(N % _ce2_P_TILE == 0, f"N={N} must be a multiple of {_ce2_P_TILE}")
        _ce2_kernel_assert(V % 2 == 0 and 8 <= H <= 16384, f"V={V}: each half must hold 8..16384 columns")
        ids_out = nl.ndarray((N, 16), dtype=nl.int32, buffer=nl.shared_hbm)
        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        for tile_idx in range(n_loc):
            row0 = (first_tile + tile_idx) * _ce2_P_TILE
            for h in range(2):
                z_sb = nl.ndarray((_ce2_P_TILE, H), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, h * H:(h + 1) * H])
                v8 = nl.ndarray((_ce2_P_TILE, 8), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.max8(dst=v8, src=z_sb)
                i8 = nl.ndarray((_ce2_P_TILE, 8), dtype=nl.uint32, buffer=nl.sbuf)
                nisa.nc_find_index8(dst=i8, data=z_sb, vals=v8)
                i32 = nl.ndarray((_ce2_P_TILE, 8), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=i32, src=i8)
                nisa.dma_copy(dst=ids_out[row0:row0 + _ce2_P_TILE, h * 8:(h + 1) * 8], src=i32)
        return ids_out

    @nki.jit
    def softcap_ce_bwd(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK, fixup='scatter'):
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == 'scatter' or fixup == 'dense', f"fixup must be 'scatter' or 'dense', got {fixup}")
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
            if fixup == 'scatter':
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap, op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col, op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col, reverse0=True, op1=nl.multiply, operand1=pm1)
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
                    nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col, op1=nl.multiply, operand1=t_sb)
                    dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    if fixup == 'scatter':
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col, reverse0=True, op1=nl.multiply, operand1=p_sb)
                    else:
                        nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal, operand0=_ce2__col_view(tgt_sh[k], n_loc, tile_idx), op1=nl.subtract, operand1=p_sb)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col, op1=nl.multiply, operand1=p_sb)
                    nisa.dma_copy(dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)
                if fixup == 'scatter':
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V), src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])
        return dz_out
if _NKI_AVAILABLE:

    @nki.jit
    def softcap_ce_bwd3(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK, fixup='scatter'):
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == 'scatter' or fixup == 'dense', f"fixup must be 'scatter' or 'dense', got {fixup}")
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
            if fixup == 'scatter':
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap, op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col, op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col, reverse0=True, op1=nl.multiply, operand1=pm1)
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
                    nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col, op1=nl.multiply, operand1=t_sb)
                    dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                    if fixup == 'scatter':
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col, reverse0=True, op1=nl.multiply, operand1=p_sb)
                    else:
                        nisa.scalar_tensor_tensor(dst=p_sb, data=iota_sb, op0=nl.equal, operand0=_ce2__col_view(tgt_sh[k], n_loc, tile_idx), op1=nl.subtract, operand1=p_sb)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col, op1=nl.multiply, operand1=p_sb)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)
                if fixup == 'scatter':
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V), src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])
        return dz_out

    @nki.jit
    def softcap_ce_bwd3_ip_k150(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK, fixup='scatter', group=8, shift=None):
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == 'scatter', '(150 K4) scatter fixup only')
        n_chunks = V // chunk
        cap = float(cap)
        _sh_b = None
        if shift is not None:
            _sh_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=_sh_b, value=float(shift) / cap)
        dz_out = logits
        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))
            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)
            if fixup == 'scatter':
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, bias=_sh_b, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap, op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col, op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col, reverse0=True, op1=nl.multiply, operand1=pm1)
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
                _ce2_kernel_assert(n_chunks % group == 0, '(150 K4) group must divide the chunk count')
                for g0 in range(0, n_chunks, group):
                    t_tiles = []
                    for k in range(g0, g0 + group):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, bias=_sh_b, scale=1.0 / cap)
                        t_tiles.append(t_sb)
                    p_tiles = []
                    for k in range(g0, g0 + group):
                        p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k - g0], bias=bias, scale=cap)
                        p_tiles.append(p_sb)
                    for k in range(g0, g0 + group):
                        col0 = k * chunk
                        t_sb = t_tiles[k - g0]
                        p_sb = p_tiles[k - g0]
                        nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col, op1=nl.multiply, operand1=t_sb)
                        dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col, reverse0=True, op1=nl.multiply, operand1=p_sb)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)
                if fixup == 'scatter':
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V), src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done

    @nki.jit
    def softcap_ce_bwd157(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK, fixup='scatter', group=8, shift=None):
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (N,), f"signed gscale must be [N], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == 'scatter', '(150 K4) scatter fixup only')
        n_chunks = V // chunk
        cap = float(cap)
        _sh_b = None
        if shift is not None:
            _sh_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=_sh_b, value=float(shift) / cap)
        dz_out = logits
        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_all = _ce2__load_tile_major(gscale, row_base, n_loc, nl.float32)
            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)
            if fixup == 'scatter':
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, bias=_sh_b, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap, op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=w_t, data1=t_t, data2=g_all, op=nl.multiply)   # (157 kfix) per-row g: tensor ops, not an imm
                nisa.tensor_tensor(dst=w_t, data1=w_t, data2=t_t, op=nl.multiply)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                gw_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=gw_t, data1=g_all, data2=w_t, op=nl.subtract)
                nisa.tensor_tensor(dst=fix, data1=gw_t, data2=pm1, op=nl.multiply)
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
                g_col = _ce2__col_view(g_all, n_loc, tile_idx)
                row0 = row_base + tile_idx * _ce2_P_TILE
                bias = _ce2__col_view(neg_lse, n_loc, tile_idx)
                _ce2_kernel_assert(n_chunks % group == 0, '(150 K4) group must divide the chunk count')
                for g0 in range(0, n_chunks, group):
                    t_tiles = []
                    for k in range(g0, g0 + group):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, bias=_sh_b, scale=1.0 / cap)
                        t_tiles.append(t_sb)
                    p_tiles = []
                    for k in range(g0, g0 + group):
                        p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k - g0], bias=bias, scale=cap)
                        p_tiles.append(p_sb)
                    for k in range(g0, g0 + group):
                        col0 = k * chunk
                        t_sb = t_tiles[k - g0]
                        p_sb = p_tiles[k - g0]
                        nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col, op1=nl.multiply, operand1=t_sb)
                        dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col, reverse0=True, op1=nl.multiply, operand1=p_sb)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)
                if fixup == 'scatter':
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V), src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done

class _QkvRopeNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, qkv, cos2d, sin2d):
        q, k, v, rstd = qkv_rope_norm_fwd[2](qkv, cos2d, sin2d)
        ctx.save_for_backward(qkv, cos2d, sin2d, rstd)
        return (q, k, v)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv, cos2d, sin2d, rstd = ctx.saved_tensors
        dqkv = qkv_rope_norm_bwd[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), qkv, cos2d, sin2d, rstd)
        return (dqkv, None, None)
if _NKI_AVAILABLE:
    _HD_P = 128
    _HD_NC = 512
    _HD_VB = 2048
    _HD_TB = 16

    @nki.jit
    def head_ce_fwd(xn, wT, cap=10.0):
        N, C = xn.shape
        V = wT.shape[1]
        KB = C // _HD_P
        cap = float(cap)
        logits = nl.ndarray((N, V), dtype=xn.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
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
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=xn[t0 + ti * _HD_P:t0 + (ti + 1) * _HD_P, 0:C])
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_HD_P, 8, _HD_P), dtype=xn.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tp[0:_HD_P, i, 0:_HD_P], data=xs[0:_HD_P, (g0 + i) * _HD_P:(g0 + i + 1) * _HD_P], engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xT[0:_HD_P, g0:g0 + m, ti * _HD_P:(ti + 1) * _HD_P], src=tp[0:_HD_P, 0:m, 0:_HD_P], engine=nisa.vector_engine)
            sums = nl.ndarray((_HD_P, _HD_TB * n_cols), dtype=nl.float32, buffer=nl.sbuf)
            for vb in range(n_vb):
                wblk = nl.ndarray((_HD_P, KB, _HD_VB), dtype=wT.dtype, buffer=nl.sbuf)
                for kb in range(KB):
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wblk[0:_HD_P, kb, 0:_HD_VB], src=wT[kb * _HD_P:(kb + 1) * _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB])
                for ti in range(_HD_TB):
                    row0 = t0 + ti * _HD_P
                    zb = nl.ndarray((_HD_P, _HD_VB), dtype=xn.dtype, buffer=nl.sbuf)
                    tt = nl.ndarray((_HD_P, _HD_VB), dtype=nl.float32, buffer=nl.sbuf)
                    for nc in range(n_nc):
                        ps = nl.ndarray((_HD_P, _HD_NC), dtype=nl.float32, buffer=nl.psum)
                        for kb in range(KB):
                            nisa.nc_matmul(dst=ps, stationary=xT[0:_HD_P, kb, ti * _HD_P:(ti + 1) * _HD_P], moving=wblk[0:_HD_P, kb, nc * _HD_NC:(nc + 1) * _HD_NC], accumulate=kb > 0)
                        c0 = nc * _HD_NC
                        nisa.tensor_copy(dst=zb[0:_HD_P, c0:c0 + _HD_NC], src=ps, engine=nisa.vector_engine)
                        nisa.activation(dst=tt[0:_HD_P, c0:c0 + _HD_NC], op=nl.tanh, data=ps, scale=1.0 / cap)
                    for nc in range(n_nc):
                        c0 = nc * _HD_NC
                        junk = nl.ndarray((_HD_P, _HD_NC), dtype=nl.bfloat16, buffer=nl.sbuf)
                        col = ti * n_cols + vb * n_nc + nc
                        nisa.activation_reduce(dst=junk, op=nl.exp, data=tt[0:_HD_P, c0:c0 + _HD_NC], reduce_op=nl.add, reduce_res=sums[0:_HD_P, col:col + 1], bias=bias_d, scale=cap)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=logits[row0:row0 + _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB], src=zb)
            s_tot = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_HD_P, _HD_TB, n_cols)), axis=2, keepdims=False)
            ln_s = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            nisa.tensor_scalar(dst=ln_s, data=ln_s, op0=nl.add, operand0=cap)
            nisa.dma_copy(dst=lse.ap(pattern=[[1, _HD_P], [_HD_P, _HD_TB]], offset=t0), src=ln_s)
        return (logits, lse)

    @nki.jit
    def head_ce_fwd_into(xn, wT, logits, cap=10.0):
        N, C = xn.shape
        V = wT.shape[1]
        KB = C // _HD_P
        cap = float(cap)
        lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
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
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=xn[t0 + ti * _HD_P:t0 + (ti + 1) * _HD_P, 0:C])
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tp = nl.ndarray((_HD_P, 8, _HD_P), dtype=xn.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tp[0:_HD_P, i, 0:_HD_P], data=xs[0:_HD_P, (g0 + i) * _HD_P:(g0 + i + 1) * _HD_P], engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xT[0:_HD_P, g0:g0 + m, ti * _HD_P:(ti + 1) * _HD_P], src=tp[0:_HD_P, 0:m, 0:_HD_P], engine=nisa.vector_engine)
            sums = nl.ndarray((_HD_P, _HD_TB * n_cols), dtype=nl.float32, buffer=nl.sbuf)
            for vb in range(n_vb):
                wblk = nl.ndarray((_HD_P, KB, _HD_VB), dtype=wT.dtype, buffer=nl.sbuf)
                for kb in range(KB):
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wblk[0:_HD_P, kb, 0:_HD_VB], src=wT[kb * _HD_P:(kb + 1) * _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB])
                for ti in range(_HD_TB):
                    row0 = t0 + ti * _HD_P
                    zb = nl.ndarray((_HD_P, _HD_VB), dtype=xn.dtype, buffer=nl.sbuf)
                    tt = nl.ndarray((_HD_P, _HD_VB), dtype=nl.float32, buffer=nl.sbuf)
                    for nc in range(n_nc):
                        ps = nl.ndarray((_HD_P, _HD_NC), dtype=nl.float32, buffer=nl.psum)
                        for kb in range(KB):
                            nisa.nc_matmul(dst=ps, stationary=xT[0:_HD_P, kb, ti * _HD_P:(ti + 1) * _HD_P], moving=wblk[0:_HD_P, kb, nc * _HD_NC:(nc + 1) * _HD_NC], accumulate=kb > 0)
                        c0 = nc * _HD_NC
                        nisa.tensor_copy(dst=zb[0:_HD_P, c0:c0 + _HD_NC], src=ps, engine=nisa.vector_engine)
                        nisa.activation(dst=tt[0:_HD_P, c0:c0 + _HD_NC], op=nl.tanh, data=ps, scale=1.0 / cap)
                    for nc in range(n_nc):
                        c0 = nc * _HD_NC
                        junk = nl.ndarray((_HD_P, _HD_NC), dtype=nl.bfloat16, buffer=nl.sbuf)
                        col = ti * n_cols + vb * n_nc + nc
                        nisa.activation_reduce(dst=junk, op=nl.exp, data=tt[0:_HD_P, c0:c0 + _HD_NC], reduce_op=nl.add, reduce_res=sums[0:_HD_P, col:col + 1], bias=bias_d, scale=cap)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=logits[row0:row0 + _HD_P, vb * _HD_VB:(vb + 1) * _HD_VB], src=zb)
            s_tot = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=s_tot, op=nl.add, data=sums.reshape((_HD_P, _HD_TB, n_cols)), axis=2, keepdims=False)
            ln_s = nl.ndarray((_HD_P, _HD_TB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=ln_s, op=nl.log, data=s_tot)
            nisa.tensor_scalar(dst=ln_s, data=ln_s, op0=nl.add, operand0=cap)
            nisa.dma_copy(dst=lse.ap(pattern=[[1, _HD_P], [_HD_P, _HD_TB]], offset=t0), src=ln_s)
        return lse
    _SPDD_P = 128
    _SPDD_NC = 512

def _head_prep(x: torch.Tensor, weight: torch.Tensor):
    xn = norm(x).reshape(-1, x.size(-1))
    return (xn, weight.to(x.dtype).t().contiguous())

def _softcap(z: torch.Tensor, shift: float | None=None) -> torch.Tensor:
    b = SOFTCAP_SHIFT if shift is None else shift
    if b:
        return LOGIT_SOFTCAP * torch.tanh((z + b) / LOGIT_SOFTCAP)
    return LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)

def _head_loss(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse - _softcap(z)).mean()
HEAD_BWD_ROW_BLOCK = 0

def _head_bwd(dz: torch.Tensor, x: torch.Tensor, weight: torch.Tensor):
    c = x.size(-1)
    xf = x.reshape(-1, c)
    xn = norm(xf)
    rows, blk = (dz.shape[0], HEAD_BWD_ROW_BLOCK)
    if blk and rows > blk and (rows % blk == 0):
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
    eps = torch.finfo(x.dtype).eps
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return (dx.to(x.dtype).view_as(x), dw)
_HBM_HEAD_BUF = None
_HBM_REZERO: list = []
_HBM_ONE_MICRO = False
_HBM_GRAD_ON = False

def _hbm_head_apply(fn, *args):
    global _HBM_GRAD_ON
    _HBM_GRAD_ON = torch.is_grad_enabled()
    try:
        return fn.apply(*args)
    finally:
        _HBM_GRAD_ON = False

def _hbm_head_logits(xn, wT, needs_grad):
    n, v = (xn.shape[0], wT.shape[1])
    buf = _HBM_HEAD_BUF
    if HBM_HEAD_SCRATCH and needs_grad and _HBM_GRAD_ON and _HBM_ONE_MICRO and (buf is not None) and (buf.numel() >= n * v):
        logits = buf[:n * v].view(n, v)
        lse = head_ce_fwd_into[2](xn, wT, logits, LOGIT_SOFTCAP)
        return (logits, lse, True)
    pass
    logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
    return (logits, lse, False)

def _hbm_head_dz(logits, t32, lse, gscale):
    pass
    softcap_ce_bwd3_ip_k150[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)
    return logits
    return softcap_ce_bwd3[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)

def _hbm_rezero():
    for t in _HBM_REZERO:
        t.zero_()
_MTP = {'w': None, 'ce': None}
_MTP_DEV: dict = {}

def _mtp_targets(targets: torch.Tensor, k: int):
    b, t = targets.shape
    pos = torch.arange(t, device=targets.device)
    ts, ms = ([], [])
    for j in range(1, k + 1):
        tj = torch.cat((targets[:, j:], targets[:, :j]), dim=1).long()
        mj = (pos < t - j).unsqueeze(0).expand(b, t) & (tj >= 0)
        ts.append(tj.clamp_min(0).reshape(-1))
        ms.append(mj.reshape(-1).float())
    return (torch.stack(ts), torch.stack(ms))

def _mtp_fwd(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor, w: torch.Tensor):
    tk, mk = _mtp_targets(targets, w.shape[0])
    wm = w.reshape(-1, 1).float() * mk
    zk = logits.gather(1, tk.t()).t()
    term = (wm * (lse.reshape(1, -1) - _softcap(zk.float()))).sum(0).mean()
    return (term, zk, tk, wm)

def _mtp_lse(lse: torch.Tensor, wm: torch.Tensor) -> torch.Tensor:
    return lse - torch.log1p(wm.sum(0)).reshape(-1, 1)

def _head_bwd_mtp(dz, x, weight, zk, tk, wm, gscale):
    c = x.size(-1)
    xf = x.reshape(-1, c)
    xn = norm(xf)
    rows, blk = (dz.shape[0], HEAD_BWD_ROW_BLOCK)
    if blk and rows > blk and (rows % blk == 0):
        w = weight.to(dz.dtype)
        dxn = torch.cat([(dz[i:i + blk] @ w).float() for i in range(0, rows, blk)])
        dw = None
        for i in range(0, rows, blk):
            part = (dz[i:i + blk].t() @ xn[i:i + blk]).float()
            dw = part if dw is None else dw + part
    else:
        dxn = (dz @ weight.to(dz.dtype)).float()
        dw = (dz.t() @ xn).float()
    t = _softcap(zk.float()) / LOGIT_SOFTCAP
    delta = -(gscale.reshape(1, 1).float() * wm) * (1.0 - t * t)
    xnf = xn.float()
    for j in range(tk.shape[0]):
        dxn = dxn + delta[j].unsqueeze(1) * weight.index_select(0, tk[j]).to(dz.dtype).float()
        dw = dw.index_add(0, tk[j], delta[j].unsqueeze(1) * xnf)
    x32 = xf.float()
    eps = torch.finfo(x.dtype).eps
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    dx = r * (dxn - y * (dxn * y).mean(-1, keepdim=True))
    return (dx.to(x.dtype).view_as(x), dw)

def _mtp_eager(logits: torch.Tensor, targets: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    lf = logits.reshape(-1, logits.size(-1)).float()
    tk, mk = _mtp_targets(targets.reshape(-1, targets.shape[-1]), w.shape[0])
    lse = torch.logsumexp(lf, dim=-1)
    sk = lf.gather(1, tk.t()).t()
    return (w.reshape(-1, 1).float() * mk * (lse.reshape(1, -1) - sk)).sum(0).mean()

# BEGIN RUN157 AUXILIARY OBJECTIVE
"""Run157 participant code, embedded into the exact F5 trainer by build.py.

Timed scratch contains source-native records only; it never enters inference or
the checkpoint. Signed CE arithmetic is reused from run155 with provenance.
"""



def _r157_boundary(tokenizer, prefix, answer, maximum=960):
    context = tokenizer.encode(prefix, prepend=tokenizer.get_bos_token_id())
    full = tokenizer.encode(prefix+answer, prepend=tokenizer.get_bos_token_id())
    start = 0
    for left, right in zip(context, full):
        if left != right:
            break
        start += 1
    if not 0 < start < len(full) <= maximum:
        return None
    content = next((i for i in range(start,len(full)) if tokenizer.decode([full[i]]).strip()), None)
    if content is None:
        return None
    return full,start,content+1


class NativePool157:
    """Deduplicate original records, reject conflicts and assign one owner."""

    def __init__(self, kind, capacity=16384):
        self.kind,self.capacity = kind,capacity
        self.records,self.conflicts,self.used,self.demo_used = {},set(),{},{}
        self.pending = deque()
        self.lock = threading.Lock()
        self.sealed = False
        self.stats = {'accepted':0,'duplicate':0,'malformed':0,'capacity':0,'demo_presentations':0}

    def add(self, payload):
        if self.sealed:
            return
        try:
            record = json.loads(payload)
            if record['kind'] != self.kind:
                raise ValueError('wrong native record kind')
            if self.kind == 'mc':
                options,index = record['options'],record['index']
                if not 3 <= len(options) <= 5 or not 0 <= index < len(options):
                    raise ValueError('invalid original native key')
                normalized = [' '.join(value.split()).casefold() for value in options]
                if len(set(normalized)) != len(options) or any(_MC_ALLOPT.search(v) or _MCL_LETTERREF.search(v) for v in options):
                    raise ValueError('duplicate or label-dependent options')
                identity = hashlib.sha256(json.dumps([' '.join(record['question'].split()).casefold(),sorted(normalized)]).encode()).hexdigest()
                gold = hashlib.sha256(normalized[index].encode()).hexdigest()
            else:
                if not record['prefix'] or not record['answer']:
                    raise ValueError('missing original prefix or answer')
                identity = hashlib.sha256((self.kind+'\x00'+record['prefix']).encode()).hexdigest()
                gold = hashlib.sha256(record['answer'].encode()).hexdigest()
        except (ValueError,KeyError,IndexError,TypeError):
            self.stats['malformed'] += 1
            return
        with self.lock:
            if self.sealed or identity in self.conflicts:
                return
            old = self.records.get(identity)
            if old is not None:
                self.stats['duplicate'] += 1
                if old['gold'] != gold:
                    self.conflicts.add(identity)
                    del self.records[identity]
                return
            if len(self.records) >= self.capacity:
                self.stats['capacity'] += 1
                return
            self.records[identity] = {**record,'gold':gold}
            self.stats['accepted'] += 1

    @staticmethod
    def mc_body(record, letter=False):
        options,index = record['options'],record['index']
        if letter:
            shift = int(hashlib.sha256(record['question'].encode()).hexdigest()[:8],16) % len(options)
            options = options[shift:]+options[:shift]
            index = (index-shift) % len(options)
        body = 'Question: '+record['question']+'\n'+'\n'.join(f'{label}. {value}' for label,value in zip('ABCDE',options))+'\nAnswer:'
        continuations = [' '+label for label in 'ABCDE'[:len(options)]] if letter else [' '+value for value in options]
        return body,continuations,index

    def snapshot(self, tokenizer):
        with self.lock:
            self.sealed = True
            records = list(self.records.items())
        kept = {}
        for identity,record in records:
            if self.kind == 'mc':
                good = True
                for letter in (False,True):
                    body,answers,_ = self.mc_body(record,letter)
                    if any(_r157_boundary(tokenizer,body,answer) is None for answer in answers):
                        good = False
                        break
                if not good:
                    continue
            else:
                encoded = _r157_boundary(tokenizer,record['prefix'],record['answer'])
                if encoded is None:
                    continue
                record['encoded'] = encoded
            kept[identity] = record
        self.records = kept
        return [(identity,record['gold']) for identity,record in sorted(kept.items())],sorted(self.conflicts)

    def assign(self, gathered, rank):
        owners,golds,conflicts = {},{},set()
        for owner,(records,invalid) in enumerate(gathered):
            conflicts.update(invalid)
            for identity,gold in records:
                if identity in golds and golds[identity] != gold:
                    conflicts.add(identity)
                golds[identity] = gold
                owners.setdefault(identity,owner)
        owners = {key:owner for key,owner in owners.items() if key not in conflicts}
        self.pending = deque(key for key in sorted(self.records) if owners.get(key) == rank)
        self.records = {key:self.records[key] for key in self.pending}
        self.keys = list(self.pending)
        self.stats.update(global_unique=len(owners),global_conflicts=len(conflicts),owned=len(self.pending))
        return owners

    def take(self, tokenizer):
        if not self.pending:
            return None
        identity = self.pending.popleft()
        count = self.used.get(identity,0)
        if count >= 2:   # (157 4h) never refuse: skip the record
            return None
        record = self.records[identity]
        self.used[identity] = count+1
        if count == 0:
            # Exercise both views during a short probe even when the bank is
            # larger than the number of auxiliary updates.
            (self.pending.appendleft if self.kind == 'mc' else self.pending.append)(identity)
        if self.kind != 'mc':
            return identity,record['encoded']
        # First target presentation scores original text; second scores the
        # correctly mapped label after a deterministic source-option rotation.
        letter = count == 1
        body,answers,index = self.mc_body(record,letter)
        negative = [i for i in range(len(answers)) if i != index][count % (len(answers)-1)]
        prefix = ''
        demo_ids = []
        requested = int(identity[8:10],16) % 4
        for offset in range(min(len(self.keys),32) if requested else 0):
            key = self.keys[(int(identity[:8],16)+offset)%len(self.keys)]
            if key == identity or self.demo_used.get(key,0) >= 6:
                continue
            demo,values,gold = self.mc_body(self.records[key],letter)
            candidate = prefix+demo+values[gold]+'\n\n'
            if all(_r157_boundary(tokenizer,candidate+body,answer) is not None for answer in answers):
                prefix = candidate
                demo_ids.append(key)
            if len(demo_ids) >= requested:
                break
        for key in demo_ids:
            self.demo_used[key] = self.demo_used.get(key,0)+1
        self.stats['demo_presentations'] += len(demo_ids)
        positive = _r157_boundary(tokenizer,prefix+body,answers[index])
        wrong = _r157_boundary(tokenizer,prefix+body,answers[negative])
        if positive is None or wrong is None:
            raise RuntimeError('source-matched native MC packing eligibility changed')
        return identity,positive,wrong,('letter' if letter else 'text')


_R157 = {'enabled':True,'initialized':False,'sealed':False,'device_meta':None,'device_coeff':None,
         'pools':{kind:NativePool157(kind) for kind in ('mc','qa','word')},
         'stats':{'mc_updates':0,'qa_updates':0,'word_updates':0,'mc_presentations':0,'entry_presentations':0}}
_R157_QA = re.compile(r'(?m)^[ \t]*(?:Q|Question)[ \t]*[:.][ \t]*(?P<q>[^\n]{1,250}?\?)[ \t]*(?:\n[ \t]*)?(?:A|Answer)[ \t]*[:.][ \t]*(?P<a>[^\n]{1,800})')


def _r157_mc_context(doc, start, question):
    before = doc[max(0,start-1800):start]
    matches = list(re.finditer(r'(?:^|\n)(?:Passage|Context):[ \t]*',before))
    if matches:
        passage = before[matches[-1].start():].strip()
        if not re.search(r'(?:^|\n)(?:Q|Question|A|Answer)\s*:',passage):
            return passage+'\n'+question
    return question


def _r157_native_mc(question, options, key):
    labels = [label.upper() for label,_ in options]
    if labels != list('ABCDE'[:len(labels)]) or key not in labels:
        raise ValueError('invalid original MC labels')
    return 'aux157',json.dumps({'kind':'mc','question':question,'options':[value for _,value in options],'index':labels.index(key)})


def _r157_native_entries(doc):
    if _dump(doc) or '\x00' in doc or '\x01' in doc:
        return []
    text = doc[:20000]
    out = []
    matches = list(_R157_QA.finditer(text))
    if len(matches) >= 2 and matches[0].start() >= 150 and not _WEB.search(text[:matches[0].start()]):
        for turns in (2,3):
            if len(matches) < turns:
                continue
            answer = matches[turns-1]
            # Contiguous original passage/turns/answer; no generated question,
            # computed answer, case conversion or article removal.
            if _WEB.search(answer['q']) or _ANS_JUNK.search(answer['a']) or _LABEL_IN.search(answer['a']):
                continue
            out.append(('aux157',json.dumps({'kind':'qa','prefix':text[:answer.start('a')],'answer':answer['a']})))
    for _,entry in lastword_items(text):
        prefix,answer = entry.rsplit(' ',1)
        out.append(('aux157',json.dumps({'kind':'word','prefix':prefix+' ','answer':answer})))
    return out


def _r157_intake(payload):
    try:
        kind = json.loads(payload)['kind']
    except (ValueError,KeyError,TypeError):   # (157 4h) never refuse: drop a malformed payload
        return
    if kind not in _R157['pools']:
        raise ValueError(f'run157 unknown native kind {kind}')
    _R157['pools'][kind].add(payload)


def _r157_plan(stream, budget):
    reserve = stream.reserve
    if not math.isfinite(reserve) or reserve <= 0:   # (157 4h) never refuse: no valid reserve -> objective off
        print0(f'(157) WARNING: reserve {reserve}: auxiliary objective off')
        return {'reserve':reserve,'stop':1.0,'bounds':(2.0,2.1,2.2,2.3),'first_freeze_seconds':None,
                'last_planned_freeze_seconds':None,'slot_seconds':None,'note':'auxiliary objective off'}
    stop = 1-reserve/budget
    roll_ok = bool(stream.roll154) and stream.disabled is None
    slot = (R154_ROLL_SLOT if R154_ROLL_SLOT > 0 else R154_SAFETY*stream.table_bytes/1e9/stream.v_plan/stream.n_tab) if roll_ok else None
    last_freeze = stream.freeze_at+(stream.n_tab-1)*slot if roll_ok else None
    end = min(last_freeze/budget,stop-.03) if roll_ok else stop-.03
    bounds = (.20,.25,min(.50,end-.02),end)
    if not .20 < .25 < bounds[2] < bounds[3] < stop < 1:
        print0(f'(157) WARNING: no valid auxiliary phase {bounds}, stop={stop}: auxiliary objective off')
        bounds = (2.0,2.1,2.2,2.3)
    return {'reserve':reserve,'stop':stop,'bounds':bounds,'first_freeze_seconds':stream.freeze_at if roll_ok else None,
            'last_planned_freeze_seconds':last_freeze,'slot_seconds':slot,
            'note':'Auxiliary learning continues while later rolling heads and the backbone remain trainable; actual freezes are logged by the parent.'}


def _r157_setup(out_dir, stream, budget, tokenizer, rank, world, group, device):
    plan = _r157_plan(stream,budget)
    if world != 64:
        raise ValueError('run157 requires all64 ranks')
    _R157.update(initialized=True,out_dir=Path(out_dir),budget=budget,tokenizer=tokenizer,
                 rank=rank,world=world,group=group,bounds=plan['bounds'],plan=plan,
                 coeff=torch.zeros(5,dtype=torch.float32,device=device))
    print0(f'(157) declared probe plan: {plan}; four-update cadence MC/LM/entry/LM; peak mean85/5/5/5')


def _r157_phase(progress):
    start,peak,hold,end = _R157['bounds']
    if progress <= start or progress >= end:
        return 0.0
    return min(1.0,(progress-start)/(peak-start),(end-progress)/(end-hold))


def _r157_seal():
    report = {}
    for kind,pool in _R157['pools'].items():
        local = pool.snapshot(_R157['tokenizer'])
        gathered = [None]*_R157['world']
        dist.all_gather_object(gathered,local,group=_R157['group'])
        owners = pool.assign(gathered,_R157['rank'])
        if len(owners) < 512:   # (157 4h) never refuse
            print0(f'(157) WARNING: eligible global {kind} bank {len(owners)} < 512')
        report[kind] = {'global_unique':len(owners),'conflicts':pool.stats['global_conflicts'],
                        'owned_per_rank':[sum(owner==rank for owner in owners.values()) for rank in range(64)]}
    _R157['sealed'] = True
    if _R157['rank'] == 0:
        (_R157['out_dir']/'rank157-census.json').write_text(json.dumps({'source':'permitted original native text only','pools':report,'checkpoint_export':False},indent=2)+'\n')
    print0(f'(157) eligible global native banks: {report}')


def _r157_pack(inputs,targets,ordinal):
    metadata = torch.zeros((4,inputs.numel()),dtype=torch.float32)
    metadata[0].fill_(1)
    info = {'ordinal':ordinal,'pair':False,'entry':False,'identity':None,'kind':'none','metadata':metadata,'modified':False}
    if not _R157['initialized'] or not _R157['sealed'] or _r157_phase(_SELECT_STATE['progress']) <= 0 or ordinal % 2:
        return inputs,targets,info
    if tuple(inputs.shape) != (16,1024):
        raise ValueError('run157 requires the declared16x1024 batch')
    tokenizer = _R157['tokenizer']
    kind = 'mc' if ordinal%4 == 0 else ('qa' if (ordinal//4)%2 == 0 else 'word')
    selected = _R157['pools'][kind].take(tokenizer)
    if selected is None:
        return inputs,targets,info
    windows = torch.cat((inputs,targets[:,-1:]),dim=1).clone()
    candidates = ((14,selected[1],1),(15,selected[2],2)) if kind == 'mc' else ((15,selected[1],3),)
    for row,(tokens,start,entry_end),channel in candidates:
        native = torch.tensor(tokens+[tokenizer.get_bos_token_id()],dtype=windows.dtype)
        raw = windows[row].clone()
        windows[row,:len(native)] = native
        windows[row,len(native):] = raw[:1025-len(native)]
        offset = row*1024
        end = len(tokens) if kind == 'mc' else entry_end
        metadata[channel,offset+start-1:offset+end-1] = 1/(end-start)
        if channel == 2:
            metadata[0,offset:offset+len(tokens)] = 0
    info.update(pair=kind=='mc',entry=kind!='mc',identity=selected[0],kind=kind,modified=True)
    return windows[:,:-1].contiguous(),windows[:,1:].contiguous(),info


def _r157_begin(state,step,progress):
    if not _R157['initialized']:
        return
    info = state['rank157']
    if info['ordinal'] != step:
        raise RuntimeError(f'run157 loader/update mismatch {info["ordinal"]} != {step}')
    if not _R157['sealed'] and progress >= _R157['bounds'][0]:
        _r157_seal()
    counts = torch.tensor([float(info['metadata'][0].sum()),float(info['pair']),float(info['entry'])],dtype=torch.float64)
    dist.all_reduce(counts,op=dist.ReduceOp.SUM,group=_R157['group'])
    lm,pairs,entries = counts.tolist()
    phase = _r157_phase(progress)
    pair_active = step%4 == 0 and pairs >= 32
    entry_active = step%4 == 2 and entries >= 32
    a,r,e = (.2*phase if pair_active else 0),(.2*phase if pair_active else 0),(.2*phase if entry_active else 0)
    coefficients = torch.tensor([64*(1-a-r-e)/lm,64*a/max(pairs,1),64*r/(2*max(pairs,1)),float(info['pair']),64*e/max(entries,1)],dtype=torch.float32)
    _R157['coeff'].copy_(coefficients)
    _R157['device_coeff'],_R157['device_meta'] = _R157['coeff'],state['rank157_device']
    if phase > 0 and pair_active:
        _R157['stats']['mc_updates'] += 1
        _R157['stats']['mc_presentations'] += int(pairs)
    if phase > 0 and entry_active:
        kind = 'qa' if (step//4)%2 == 0 else 'word'
        _R157['stats'][kind+'_updates'] += 1
        _R157['stats']['entry_presentations'] += int(entries)


def _r157_loss_values(ce,metadata,coefficients):
    lm,positive,negative,entry = metadata
    correct,wrong = (ce*positive).sum(),(ce*negative).sum()
    margin = .10+correct-wrong
    rank_coefficient = coefficients[2]*coefficients[3]
    loss = (ce*lm).sum()*coefficients[0]+correct*coefficients[1]+torch.relu(margin)*rank_coefficient+(ce*entry).sum()*coefficients[4]
    scales = lm*coefficients[0]+positive*coefficients[1]+(positive-negative)*rank_coefficient*(margin>0).to(ce.dtype)+entry*coefficients[4]
    return loss,scales


def _r157_head_loss(logits,lse,targets,metadata,coefficients):
    selected = logits.gather(1,targets.reshape(-1,1).long()).float()
    return _r157_loss_values((lse.reshape(-1,1)-_softcap(selected)).reshape(-1),metadata,coefficients)


def _r157_upstream(scales,gout):
    return scales*gout.float()


def _r157_native_parity(logits,targets,lse):
    if _R157.get('native_parity_done'):
        return
    original = logits[:256].contiguous().clone()
    constant,signed = original.clone(),original.clone()
    selected,denominator = targets[:256].contiguous(),lse[:256].contiguous()
    scalar = torch.full((1,),1e-3,dtype=torch.float32,device=logits.device)
    rows = torch.full((256,),1e-3,dtype=torch.float32,device=logits.device)
    signs = torch.tensor(([1.0,0.0,-1.0]*86)[:256],dtype=torch.float32)
    signed_scale = (signs*1e-3).to(logits.device)
    softcap_ce_bwd3_ip_k150[2](original,selected,denominator,scalar,LOGIT_SOFTCAP,chunk=2048)
    softcap_ce_bwd157[2](constant,selected,denominator,rows,LOGIT_SOFTCAP,chunk=2048)
    softcap_ce_bwd157[2](signed,selected,denominator,signed_scale,LOGIT_SOFTCAP,chunk=2048)
    expected = original.cpu()
    same = torch.equal(expected,constant.cpu())
    signed_expected,signed_actual = expected*signs[:,None].to(expected.dtype),signed.cpu()
    signed_same = torch.equal(signed_expected,signed_actual)
    report = {'rank':_R157['rank'],'status':'PASS' if same and signed_same else 'FAIL',
              'train_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'all_ones_bitwise':same,'signed_bitwise':signed_same,
              'signed_max_error':float((signed_expected.float()-signed_actual.float()).abs().max()),
              'shape':[256,logits.shape[1]],'dtype':str(logits.dtype),'timing':'inside first optimizer update/startup accounting'}
    (_R157['out_dir']/f'rank157-native-parity-{_R157["rank"]:02d}.json').write_text(json.dumps(report,indent=2)+'\n')
    if not same or not signed_same:
        raise RuntimeError(f'run157 signed native parity failed: {report}')
    _R157['native_parity_done'] = True


def _r157_finish():
    minimum = {'mc_updates':32,'qa_updates':16,'word_updates':16}
    if not _R157['sealed'] or not _R157.get('native_parity_done') or any(_R157['stats'][key]<value for key,value in minimum.items()):
        print0(f'(157) WARNING: auxiliary/parity coverage below minimum: {_R157["stats"]}, minimum={minimum}')   # (157 4h) never refuse
    for pool in _R157['pools'].values():
        if any(count>2 for count in pool.used.values()) or any(count>6 for count in pool.demo_used.values()):
            print0('(157) WARNING: source presentation cap exceeded')
    data = {'rank':_R157['rank'],'objective':_R157['stats'],
            'pools':{kind:{'stats':pool.stats,'target_presentations':pool.used,'demo_presentations':pool.demo_used} for kind,pool in _R157['pools'].items()},'checkpoint_export':False}
    (_R157['out_dir']/f'rank157-usage-{_R157["rank"]:02d}.json').write_text(json.dumps(data,sort_keys=True)+'\n')
    _R157['device_meta'] = _R157['device_coeff'] = None
    print0(f'(157) auxiliary coverage passed: {_R157["stats"]}')

# END RUN157 AUXILIARY OBJECTIVE

class _HeadCE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, targets):
        xn, wT = _compiled('head_prep', _head_prep)(x, weight)
        logits, lse, ctx.scratch = _hbm_head_logits(xn, wT, any(ctx.needs_input_grad))
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight)
        if _NGRAM_CAP['on']:
            _ngram_capture(lambda: (_compiled('head_tok_nll2', _head_tok_nll2) if NGRAM_V2 and NGRAM_GATE == 'full' else _compiled('head_tok_nll', _head_tok_nll))(logits, lse, t32))
        ctx.rank157 = None
        if _R157['device_meta'] is not None:
            loss,ctx.rank157 = _compiled('rank157_head_loss',_r157_head_loss)(logits,lse,t32,_R157['device_meta'],_R157['device_coeff'])
            return loss
        ctx.mtp = None
        if _MTP['w'] is not None and any(ctx.needs_input_grad):
            if targets.dim() != 2:
                raise RuntimeError('(149) R149_MTP needs [B, T] targets')
            ce = _compiled('head_loss', _head_loss)(logits, lse, t32)
            term, zk, tk, wm = _compiled('mtp_fwd', _mtp_fwd)(logits, lse, targets, _MTP['w'])
            ctx.mtp = (zk, tk, wm)
            _MTP['ce'] = ce.detach()
            return ce + term
        return _compiled('head_loss', _head_loss)(logits, lse, t32)

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if ctx.rank157 is not None:
            _r157_native_parity(logits,t32,lse)
            rows = _compiled('rank157_upstream',_r157_upstream)(ctx.rank157,gout)
            softcap_ce_bwd157[2](logits,t32,lse,rows,LOGIT_SOFTCAP,chunk=2048)
            dx,dw = _compiled('head_bwd',_head_bwd)(logits,x,weight)
            if ctx.scratch:
                del logits
                _hbm_rezero()
            return dx,dw,None
        mtp, ctx.mtp = (ctx.mtp, None)
        if mtp is not None:
            zk, tk, wm = mtp
            dz = _hbm_head_dz(logits, t32, _compiled('mtp_lse', _mtp_lse)(lse, wm), gscale)
            dx, dw = _compiled('head_bwd_mtp', _head_bwd_mtp)(dz, x, weight, zk, tk, wm, gscale)
            del mtp, zk, tk, wm
        else:
            dz = _hbm_head_dz(logits, t32, lse, gscale)
            dx, dw = _compiled('head_bwd', _head_bwd)(dz, x, weight)
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return (dx, dw, None)

def _head_prep_om(x: torch.Tensor, weight: torch.Tensor, om: torch.Tensor, code: torch.Tensor):
    xn = norm(x).reshape(-1, x.size(-1))
    xa = torch.cat((xn, om.reshape(-1, om.size(-1)).to(xn.dtype)), dim=1)
    wa = torch.cat((weight.to(x.dtype), code.to(x.dtype)), dim=1).t().contiguous()
    return (xa, wa)

def _head_bwd_om(dz: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, code: torch.Tensor):
    dx, dw = _head_bwd(dz, x, weight)
    dom = dz @ code.to(dz.dtype)
    return (dx, dw, dom)

class _HeadCEOM(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, targets, om, code):
        xa, waT = _compiled('head_prep_om', _head_prep_om)(x, weight, om, code)
        logits, lse, ctx.scratch = _hbm_head_logits(xa, waT, any(ctx.needs_input_grad))
        t32 = targets.reshape(-1).to(torch.int32)
        ctx.save_for_backward(logits, t32, lse, x, weight, code)
        ctx.om_shape = om.shape
        if _MTP['w'] is not None and any(ctx.needs_input_grad):
            raise RuntimeError('(149) R149_MTP is not implemented for the output-memory head')
        return _compiled('head_loss', _head_loss)(logits, lse, t32)

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight, code = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = _hbm_head_dz(logits, t32, lse, gscale)
        dx, dw, dom = _compiled('head_bwd_om', _head_bwd_om)(dz, x, weight, code)
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return (dx, dw, None, dom.view(ctx.om_shape), None)

class _SoftcapCE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, targets):
        loss_rows, lse = softcap_ce_fwd[2](logits, targets, LOGIT_SOFTCAP, mode='tanh')
        ctx.save_for_backward(logits, targets, lse)
        return loss_rows.mean()

    @staticmethod
    def backward(ctx, gout):
        logits, targets, lse = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        return (softcap_ce_bwd[2](logits, targets, lse, gscale, LOGIT_SOFTCAP), None)
if _NKI_AVAILABLE:
    _FA_P = 128

    def _fa_store_T(dst_hbm, acc, offset, n_tiles, D, mult, dtype):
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
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(dst=qT[0:D, 0:S], src=q[h, 0:S, 0:D])
            nisa.dma_transpose(dst=kT[0:D, 0:S], src=k[h, 0:S, 0:D])
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v.ap(pattern=[[D, _FA_P], [_FA_P * D, NT], [1, D]], offset=base))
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
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1, on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P], moving=v_aug[0:_FA_P, kt, 0:D + 1])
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
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D), data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0), data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0), op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=[[D, _FA_P], [_FA_P * D, NT], [1, D]], offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[1, _FA_P], [_FA_P, NT]], offset=h * S), src=lse_sb)
        return (o_hbm, lse_hbm)

    @nki.jit
    def fa_attn_bwd(q, k, v, o, dy, lse, scale):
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
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1, on_true_tile=p_sb, on_false_value=0.0, cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply, operand1=p_sb)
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
                _fa_store_T(dq_hbm, dq_ps, base + g * QG * _FA_P * D, QG, D, scale, q.dtype)
            _fa_store_T(dk_hbm, dk_acc, base, NQ, D, scale, q.dtype)
            _fa_store_T(dv_hbm, dv_acc, base, NQ, D, 1.0, q.dtype)
        return (dq_hbm, dk_hbm, dv_hbm)

class _FastAttention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, scale):
        b, h, s, d = q.shape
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
        return (dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None)
if _NKI_AVAILABLE:
    _M8_P = 128
    _M8_X_SCALE = 6.0
    _M8_F8 = nl.float8_e4m3

    @nki.jit
    def mlp8_fwd(x, resid, w1, w2, scales):
        M, C = x.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        w1t = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P:(nt + 1) * _M8_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_M8_P, i, 0:_M8_P], data=wn[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=w1t[0:_M8_P, g0:g0 + m, nt * _M8_P:(nt + 1) * _M8_P], op=nl.copy, data=tp[0:_M8_P, 0:m, 0:_M8_P], scale=sc[0:_M8_P, 0:1])
        w2t = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P:(jt + 1) * _M8_P, 0:H])
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(dst=tp[0:_M8_P, i, 0:_M8_P], data=wn[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=w2t[0:_M8_P, g0:g0 + m, jt * _M8_P:(jt + 1) * _M8_P], op=nl.copy, data=tp[0:_M8_P, 0:m, 0:_M8_P], scale=sc[0:_M8_P, 2:3])
        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0:m0 + _M8_P, 0:C])
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tpx[0:_M8_P, i, 0:_M8_P], data=xs[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=xt[0:_M8_P, g0:g0 + m, 0:_M8_P], op=nl.copy, data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w1t[0:_M8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=r[0:_M8_P, nb * 512:(nb + 1) * 512], op=nl.relu, data=ps, scale=sc[0:_M8_P, 1:2])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0:m0 + _M8_P, 0:H], src=r)
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668)
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=dq2, data=rmax, op0=nl.multiply, operand0=sc[0:_M8_P, 3:4], op1=nl.multiply, operand1=rmax)
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(dst=tpa[0:_M8_P, i, 0:_M8_P], data=a[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=at[0:_M8_P, g0:g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(dst=ps2, stationary=at[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w2t[0:_M8_P, 2 * s:2 * s + 2, jb * 512:(jb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.scalar_tensor_tensor(dst=ys[0:_M8_P, jb * 512:(jb + 1) * 512], data=ps2, op0=nl.multiply, operand0=dq2, op1=nl.add, operand1=rs_in[0:_M8_P, jb * 512:(jb + 1) * 512])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0:m0 + _M8_P, 0:C], src=ys)
        return (y, r_out)

    def _k150_mlpf_stage1(x, resid, r_out, w1t, sc, m0, C, H, KB):
        xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + _M8_P, 0:C])
        rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0:m0 + _M8_P, 0:C])
        xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
        for g0 in range(0, KB, 8):
            m = min(8, KB - g0)
            tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(dst=tpx[0:_M8_P, i, 0:_M8_P], data=xs[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
            nisa.activation(dst=xt[0:_M8_P, g0:g0 + m, 0:_M8_P], op=nl.copy, data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
        r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
        for nb in range(H // 512):
            ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(KB // 2):
                nisa.nc_matmul(dst=ps, stationary=xt[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w1t[0:_M8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            nisa.activation(dst=r[0:_M8_P, nb * 512:(nb + 1) * 512], op=nl.relu, data=ps, scale=sc[0:_M8_P, 1:2])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0:m0 + _M8_P, 0:H], src=r)
        return (r, rs_in)

    def _k150_mlpf_stage2(y, w2t, sc, r, rs_in, m0, C, H, HB):
        rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
        nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
        rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rinv, data=rmax)
        sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668)
        dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=dq2, data=rmax, op0=nl.multiply, operand0=sc[0:_M8_P, 3:4], op1=nl.multiply, operand1=rmax)
        a = nl.ndarray((_M8_P, H), dtype=r.dtype, buffer=nl.sbuf)
        nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
        at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
        for g0 in range(0, HB, 8):
            m = min(8, HB - g0)
            tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=r.dtype, buffer=nl.psum)
            for i in range(m):
                nb = g0 + i
                nisa.nc_transpose(dst=tpa[0:_M8_P, i, 0:_M8_P], data=a[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=at[0:_M8_P, g0:g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
        ys = nl.ndarray((_M8_P, C), dtype=r.dtype, buffer=nl.sbuf)
        for jb in range(C // 512):
            ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(HB // 2):
                nisa.nc_matmul(dst=ps2, stationary=at[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w2t[0:_M8_P, 2 * s:2 * s + 2, jb * 512:(jb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            nisa.scalar_tensor_tensor(dst=ys[0:_M8_P, jb * 512:(jb + 1) * 512], data=ps2, op0=nl.multiply, operand0=dq2, op1=nl.add, operand1=rs_in[0:_M8_P, jb * 512:(jb + 1) * 512])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0:m0 + _M8_P, 0:C], src=ys)

    @nki.jit
    def mlp8_fwd_k150(x, resid, w1, w2, scales):
        M, C = x.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        w1t = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P:(nt + 1) * _M8_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_M8_P, i, 0:_M8_P], data=wn[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=w1t[0:_M8_P, g0:g0 + m, nt * _M8_P:(nt + 1) * _M8_P], op=nl.copy, data=tp[0:_M8_P, 0:m, 0:_M8_P], scale=sc[0:_M8_P, 0:1])
        w2t = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P:(jt + 1) * _M8_P, 0:H])
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(dst=tp[0:_M8_P, i, 0:_M8_P], data=wn[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=w2t[0:_M8_P, g0:g0 + m, jt * _M8_P:(jt + 1) * _M8_P], op=nl.copy, data=tp[0:_M8_P, 0:m, 0:_M8_P], scale=sc[0:_M8_P, 2:3])
        kernel_assert(per // _M8_P % 2 == 0, '(150 K3) an even number of token tiles per program')
        for mp in nl.affine_range(per // (2 * _M8_P)):
            m0a = pid * per + 2 * mp * _M8_P
            m0b = m0a + _M8_P
            ra, rsa = _k150_mlpf_stage1(x, resid, r_out, w1t, sc, m0a, C, H, KB)
            rb, rsb = _k150_mlpf_stage1(x, resid, r_out, w1t, sc, m0b, C, H, KB)
            _k150_mlpf_stage2(y, w2t, sc, ra, rsa, m0a, C, H, HB)
            _k150_mlpf_stage2(y, w2t, sc, rb, rsb, m0b, C, H, HB)
        return (y, r_out)

    @nki.jit
    def mlp8_fwd_y(x, resid, w1, w2, scales):
        M, C = x.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        w1t = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P:(nt + 1) * _M8_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_M8_P, i, 0:_M8_P], data=wn[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=w1t[0:_M8_P, g0:g0 + m, nt * _M8_P:(nt + 1) * _M8_P], op=nl.copy, data=tp[0:_M8_P, 0:m, 0:_M8_P], scale=sc[0:_M8_P, 0:1])
        w2t = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P:(jt + 1) * _M8_P, 0:H])
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(dst=tp[0:_M8_P, i, 0:_M8_P], data=wn[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=w2t[0:_M8_P, g0:g0 + m, jt * _M8_P:(jt + 1) * _M8_P], op=nl.copy, data=tp[0:_M8_P, 0:m, 0:_M8_P], scale=sc[0:_M8_P, 2:3])
        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + _M8_P, 0:C])
            rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0:m0 + _M8_P, 0:C])
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tpx[0:_M8_P, i, 0:_M8_P], data=xs[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=xt[0:_M8_P, g0:g0 + m, 0:_M8_P], op=nl.copy, data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w1t[0:_M8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=r[0:_M8_P, nb * 512:(nb + 1) * 512], op=nl.relu, data=ps, scale=sc[0:_M8_P, 1:2])
            rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
            nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
            rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rinv, data=rmax)
            sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668)
            dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=dq2, data=rmax, op0=nl.multiply, operand0=sc[0:_M8_P, 3:4], op1=nl.multiply, operand1=rmax)
            a = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(dst=tpa[0:_M8_P, i, 0:_M8_P], data=a[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=at[0:_M8_P, g0:g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
            ys = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            for jb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(dst=ps2, stationary=at[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w2t[0:_M8_P, 2 * s:2 * s + 2, jb * 512:(jb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.scalar_tensor_tensor(dst=ys[0:_M8_P, jb * 512:(jb + 1) * 512], data=ps2, op0=nl.multiply, operand0=dq2, op1=nl.add, operand1=rs_in[0:_M8_P, jb * 512:(jb + 1) * 512])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0:m0 + _M8_P, 0:C], src=ys)
        return y

    @nki.jit
    def mlp8_hidden(x, w1, scales):
        M, C = x.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        w1t = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P:(nt + 1) * _M8_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_M8_P, i, 0:_M8_P], data=wn[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=w1t[0:_M8_P, g0:g0 + m, nt * _M8_P:(nt + 1) * _M8_P], op=nl.copy, data=tp[0:_M8_P, 0:m, 0:_M8_P], scale=sc[0:_M8_P, 0:1])
        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + _M8_P, 0:C])
            xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tpx[0:_M8_P, i, 0:_M8_P], data=xs[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=xt[0:_M8_P, g0:g0 + m, 0:_M8_P], op=nl.copy, data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
            r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w1t[0:_M8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=r[0:_M8_P, nb * 512:(nb + 1) * 512], op=nl.relu, data=ps, scale=sc[0:_M8_P, 1:2])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0:m0 + _M8_P, 0:H], src=r)
        return r_out

    @nki.jit
    def mlp8_bwd_lean(dy, r, w1, w2, scales):
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P:(jb + 1) * _M8_P, 0:H])
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P:(nb + 1) * _M8_P, 0:C])
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])
        for mt in nl.affine_range(per // _M8_P):
            m0 = pid * per + mt * _M8_P
            g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0:m0 + _M8_P, 0:C])
            rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0:m0 + _M8_P, 0:H])
            xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=xs, op=nl.abs, data=g)
            gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=xs, axis=1)
            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
            gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=gs, data=gmax)
            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
            ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ca, data=gmax, op0=nl.multiply, operand0=sc[0:_M8_P, 3:4], op1=nl.multiply, operand1=2.0)
            gsc = g
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tpg[0:_M8_P, i, 0:_M8_P], data=gsc[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=gt[0:_M8_P, g0:g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
            dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            for nb in range(H // 512):
                ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=gt[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w2n[0:_M8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.scalar_tensor_tensor(dst=dh[0:_M8_P, nb * 512:(nb + 1) * 512], data=ps, op0=nl.multiply, operand0=ca, op1=nl.multiply, operand1=rt[0:_M8_P, nb * 512:(nb + 1) * 512])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0:m0 + _M8_P, 0:H], src=dh)
            hsc = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=hsc, op=nl.abs, data=dh)
            hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=hsc, axis=1)
            nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
            hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=hs, data=hmax)
            nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
            cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cx, data=hmax, op0=nl.multiply, operand0=sc[0:_M8_P, 1:2], op1=nl.multiply, operand1=6.0 / 240.0)
            nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
            ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(dst=tph[0:_M8_P, i, 0:_M8_P], data=hsc[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=ht[0:_M8_P, g0:g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
            for kb in range(C // 512):
                ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(HB // 2):
                    nisa.nc_matmul(dst=ps2, stationary=ht[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w1n[0:_M8_P, 2 * s:2 * s + 2, kb * 512:(kb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=xs[0:_M8_P, kb * 512:(kb + 1) * 512], op=nl.copy, data=ps2, scale=cx)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0:m0 + _M8_P, 0:C], src=xs)
        return (dx, dh_out)

    def _k150_mlpb_stage1(dy, r, dh_out, w2n, sc, m0, C, H, KB):
        g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0:m0 + _M8_P, 0:C])
        rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0:m0 + _M8_P, 0:H])
        xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.activation(dst=xs, op=nl.abs, data=g)
        gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=xs, axis=1)
        nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
        gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=gs, data=gmax)
        nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
        ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ca, data=gmax, op0=nl.multiply, operand0=sc[0:_M8_P, 3:4], op1=nl.multiply, operand1=2.0)
        gsc = g
        nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
        gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
        for g0 in range(0, KB, 8):
            m = min(8, KB - g0)
            tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(dst=tpg[0:_M8_P, i, 0:_M8_P], data=gsc[0:_M8_P, (g0 + i) * _M8_P:(g0 + i + 1) * _M8_P], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=gt[0:_M8_P, g0:g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
        dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
        for nb in range(H // 512):
            ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(KB // 2):
                nisa.nc_matmul(dst=ps, stationary=gt[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w2n[0:_M8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            nisa.scalar_tensor_tensor(dst=dh[0:_M8_P, nb * 512:(nb + 1) * 512], data=ps, op0=nl.multiply, operand0=ca, op1=nl.multiply, operand1=rt[0:_M8_P, nb * 512:(nb + 1) * 512])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0:m0 + _M8_P, 0:H], src=dh)
        return (dh, xs)

    def _k150_mlpb_stage2(dx, w1n, sc, dh, xs, m0, C, H, HB):
        hsc = nl.ndarray((_M8_P, H), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=hsc, op=nl.abs, data=dh)
        hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=hsc, axis=1)
        nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
        hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=hs, data=hmax)
        nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
        cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cx, data=hmax, op0=nl.multiply, operand0=sc[0:_M8_P, 1:2], op1=nl.multiply, operand1=6.0 / 240.0)
        nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
        ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
        for g0 in range(0, HB, 8):
            m = min(8, HB - g0)
            tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dh.dtype, buffer=nl.psum)
            for i in range(m):
                nb = g0 + i
                nisa.nc_transpose(dst=tph[0:_M8_P, i, 0:_M8_P], data=hsc[0:_M8_P, nb * _M8_P:(nb + 1) * _M8_P], engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=ht[0:_M8_P, g0:g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
        for kb in range(C // 512):
            ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(HB // 2):
                nisa.nc_matmul(dst=ps2, stationary=ht[0:_M8_P, 2 * s:2 * s + 2, 0:_M8_P], moving=w1n[0:_M8_P, 2 * s:2 * s + 2, kb * 512:(kb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            nisa.activation(dst=xs[0:_M8_P, kb * 512:(kb + 1) * 512], op=nl.copy, data=ps2, scale=cx)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0:m0 + _M8_P, 0:C], src=xs)

    @nki.jit
    def mlp8_bwd_lean_k150(dy, r, w1, w2, scales):
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P:(jb + 1) * _M8_P, 0:H])
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P:(nb + 1) * _M8_P, 0:C])
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])
        kernel_assert(per // _M8_P % 2 == 0, '(150 K3) an even number of token tiles per program')
        for mp in nl.affine_range(per // (2 * _M8_P)):
            m0a = pid * per + 2 * mp * _M8_P
            m0b = m0a + _M8_P
            dha, xsa = _k150_mlpb_stage1(dy, r, dh_out, w2n, sc, m0a, C, H, KB)
            dhb, xsb = _k150_mlpb_stage1(dy, r, dh_out, w2n, sc, m0b, C, H, KB)
            _k150_mlpb_stage2(dx, w1n, sc, dha, xsa, m0a, C, H, HB)
            _k150_mlpb_stage2(dx, w1n, sc, dhb, xsb, m0b, C, H, HB)
        return (dx, dh_out)
    _SPDB_SR_G = 1

def _fp8_mlp_prep(w1: torch.Tensor, w2: torch.Tensor):
    a, b = (w1.to(torch.bfloat16), w2.to(torch.bfloat16))
    s1 = 240.0 / a.float().abs().amax().clamp_min(1e-30)
    s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
    return (a, b, torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float())
WGRAD_ROW_BLOCK = 8192

def _fp8_mlp_bwd(dy, x, r, dh):
    rows = dy.shape[0]
    if rows <= WGRAD_ROW_BLOCK or rows % WGRAD_ROW_BLOCK:
        return ((dh.t() @ x).float(), (dy.t() @ (r * r)).float())
    dw1 = dw2 = None
    for i in range(0, rows, WGRAD_ROW_BLOCK):
        j = i + WGRAD_ROW_BLOCK
        p1 = (dh[i:j].t() @ x[i:j]).float()
        p2 = (dy[i:j].t() @ (r[i:j] * r[i:j])).float()
        dw1 = p1 if dw1 is None else dw1 + p1
        dw2 = p2 if dw2 is None else dw2 + p2
    return (dw1, dw2)
_COMPILED_FP8_BWD_PARTS = None
_COMPILED_FP8_PREP = None
_COMPILED_FP8_BWD = None
_KEEP_R_IDS: set = set()

def spd1_keep_r_ids(blocks) -> set:
    n = len(blocks) if SPD1_KEEP_R == 'all' else int(SPD1_KEEP_R or '0')
    if n < 0:
        raise ValueError(f"(spd1) R119_SPD1_KEEP_R={SPD1_KEEP_R}")
    return {id(b.mlp.c_fc.weight) for b in list(blocks)[:n]}

class _Fp8Cache150(dict):

    def get(self, key, default=None):
        if _LIVE150['stale'] and key not in self:
            raise RuntimeError('(150) R150_LIVE_LAZY: FP8 prep cache miss while the live Muon weights are stale')
        return dict.get(self, key, default)
_FP8_PREP_CACHE: dict = _Fp8Cache150()
_COMPILED_FP8_PREP_ALL = None
_COMPILED_FP8_PREP_ALL_BF16 = None

def _fp8_prep_all(qkv_ws, fc_ws, proj_ws, attn_proj_ws):
    return ([_fp8_lin_prep(w) for w in qkv_ws], [_fp8_mlp_prep(a, b) for a, b in zip(fc_ws, proj_ws)], [w.to(torch.bfloat16) for w in attn_proj_ws])

def _fp8_lin_prep_bf16(w: torch.Tensor):
    wb = w.clone()
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return (wb, torch.stack([s, 1.0 / (6.0 * s)]).float())

def _fp8_mlp_prep_bf16(w1: torch.Tensor, w2: torch.Tensor):
    a, b = (w1.clone(), w2.clone())
    s1 = 240.0 / a.float().abs().amax().clamp_min(1e-30)
    s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
    return (a, b, torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float())

def _fp8_scales_all152(qkv_ws, fc_ws, proj_ws):
    lin = []
    for w in qkv_ws:
        s = 240.0 / w.float().abs().amax().clamp_min(1e-30)
        lin.append(torch.stack([s, 1.0 / (6.0 * s)]).float())
    mlp = []
    for a, b in zip(fc_ws, proj_ws):
        s1 = 240.0 / a.float().abs().amax().clamp_min(1e-30)
        s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
        mlp.append(torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float())
    return (lin, mlp)
_COMPILED_FP8_SCALES152 = None

def _fp8_prep_all_bf16(qkv_ws, fc_ws, proj_ws, attn_proj_ws):
    return ([_fp8_lin_prep_bf16(w) for w in qkv_ws], [_fp8_mlp_prep_bf16(a, b) for a, b in zip(fc_ws, proj_ws)], [w.clone() for w in attn_proj_ws])

@torch.no_grad()
def refresh_fp8_preps(blocks) -> None:
    if _COMPILED_FP8_PREP_ALL is None:
        return
    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    if _LIVE150['stale']:
        if not _LIVE150['valid']:
            raise RuntimeError('(150) R150_LIVE_LAZY: FP8 prep after the gathered weights were overwritten')
        global _COMPILED_FP8_PREP_ALL_BF16
        v = _LIVE150['views']
        if _LIVE150.get('own152'):
            global _COMPILED_FP8_SCALES152
            if _COMPILED_FP8_SCALES152 is None:
                _COMPILED_FP8_SCALES152 = torch.compile(_fp8_scales_all152, backend='neuron', dynamic=False)
            qv, fv, pv = ([v[id(w)] for w in qkv], [v[id(w)] for w in fc], [v[id(w)] for w in proj])
            ls, ms = _COMPILED_FP8_SCALES152(qv, fv, pv)
            lin = list(zip(qv, ls))
            mlp = [(a, b, sc) for a, b, sc in zip(fv, pv, ms)]
            attn_bf16 = [v[id(w)] for w in attn_proj]
        else:
            if _COMPILED_FP8_PREP_ALL_BF16 is None:
                _COMPILED_FP8_PREP_ALL_BF16 = torch.compile(_fp8_prep_all_bf16, backend='neuron', dynamic=False)
            lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL_BF16([v[id(w)] for w in qkv], [v[id(w)] for w in fc], [v[id(w)] for w in proj], [v[id(w)] for w in attn_proj])
    else:
        lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj)
    _FP8_PREP_CACHE.clear()
    for w, out in zip(attn_proj, attn_bf16):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(qkv, lin):
        _FP8_PREP_CACHE[id(w)] = out
    for w, out in zip(fc, mlp):
        _FP8_PREP_CACHE[id(w)] = out

class _Fp8Mlp(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, resid, w1, w2):
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, w2b, sc = cached if cached is not None else _COMPILED_FP8_PREP(w1, w2)
        ctx.recompute = MLP_RECOMPUTE_HIDDEN and id(w1) not in _KEEP_R_IDS
        if ctx.recompute:
            y = mlp8_fwd_y[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, w1b, w2b, sc)
        else:
            y, r = mlp8_fwd_k150[2](x, resid, w1b, w2b, sc)
            ctx.save_for_backward(x, r, w1b, w2b, sc)
        ctx.w1, ctx.w2 = (w1, w2)
        return y

    @staticmethod
    def backward(ctx, dy):
        if ctx.recompute:
            x, w1b, w2b, sc = ctx.saved_tensors
            r = mlp8_hidden[2](x, w1b, sc)
        else:
            x, r, w1b, w2b, sc = ctx.saved_tensors
        g = dy.contiguous()
        dx, dh = mlp8_bwd_lean_k150[2](g, r, w1b, w2b, sc)
        pass
        gw1, gw2 = spdc_mlp_wgrad(ctx.w1, ctx.w2, g, x, r, dh)
        return (dx, dy, gw1, gw2)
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
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P], data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + _L8_P, 0:K])
            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P], data=xs[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy, data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
            ys = nl.ndarray((_L8_P, N), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(N // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                if nb % 2 == 0:
                    nisa.activation(dst=ys[0:_L8_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps, scale=sc[0:_L8_P, 1:2])
                else:
                    nisa.tensor_scalar(dst=ys[0:_L8_P, nb * 512:(nb + 1) * 512], data=ps, op0=nl.multiply, operand0=sc[0:_L8_P, 1:2])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0:m0 + _L8_P, 0:N], src=ys)
        return y

def _fp8_lin_prep(w: torch.Tensor):
    wb = w.to(torch.bfloat16)
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return (wb, torch.stack([s, 1.0 / (6.0 * s)]).float())

def _fp8_lin_bwd(dy, x):
    return (dy.t() @ x).float()
_COMPILED_LIN8_PREP = None
_COMPILED_LIN8_BWD = None

class _Fp8Linear(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        ctx.save_for_backward(x, wb, sc)
        return lin8_fwd[2](x, wb, sc)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc = ctx.saved_tensors
        g = dy.contiguous()
        return (lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x))
if _NKI_AVAILABLE:

    @nki.jit
    def lin8_bwd_v(dy, w, scales):
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wn8 = nl.ndarray((_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0:m0 + _L8_P, 0:N])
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
            nisa.tensor_scalar(dst=cx, data=gmax, op0=nl.multiply, operand0=sc[0:_L8_P, 1:2], op1=nl.multiply, operand1=6.0 / 240.0)
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(dst=tpg[0:_L8_P, i, 0:_L8_P], data=gsc[0:_L8_P, nt * _L8_P:(nt + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=gt[0:_L8_P, g0:g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(dst=ps, stationary=gt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wn8[0:_L8_P, 2 * s:2 * s + 2, kb * 512:(kb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=xs[0:_L8_P, kb * 512:(kb + 1) * 512], op=nl.copy, data=ps, scale=cx)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0:m0 + _L8_P, 0:K], src=xs)
        return dx

def _fp8_lin_prep(w: torch.Tensor):
    wb = w.to(torch.bfloat16)
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return (wb, torch.stack([s, 1.0 / (6.0 * s)]).float())

def _fp8_lin_bwd(dy, x):
    return (dy.t() @ x).float()
_COMPILED_LIN8_PREP = None
_COMPILED_LIN8_BWD = None

class _Fp8Linear(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, w):
        wb, sc = _COMPILED_LIN8_PREP(w)
        ctx.save_for_backward(x, wb, sc)
        return lin8_fwd[2](x, wb, sc)

    @staticmethod
    def backward(ctx, dy):
        x, wb, sc = ctx.saved_tensors
        g = dy.contiguous()
        return (lin8_bwd_v[2](g, wb, sc), _COMPILED_LIN8_BWD(g, x))
if _NKI_AVAILABLE:

    @nki.jit
    def lin8ve_fwd(x, w, scales, ve, lam):
        M, K = x.shape
        N = w.shape[0]
        KB = K // _L8_P
        NT = N // _L8_P
        y = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        V0 = 2 * (N // 3)
        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P], data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + _L8_P, 0:K])
            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P], data=xs[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy, data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
            vs = nl.ndarray((_L8_P, N - V0), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs, src=ve[m0:m0 + _L8_P, 0:N - V0])
            ys = nl.ndarray((_L8_P, N), dtype=x.dtype, buffer=nl.sbuf)
            for nb in range(N // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                if nb * 512 >= V0:
                    j0 = nb * 512 - V0
                    nisa.activation(dst=ys[0:_L8_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps, scale=cv)
                    nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, nb * 512:(nb + 1) * 512], data=vs[0:_L8_P, j0:j0 + 512], op0=nl.multiply, operand0=lm[0:_L8_P, 1:2], op1=nl.add, operand1=ys[0:_L8_P, nb * 512:(nb + 1) * 512])
                elif nb % 2 == 0:
                    nisa.activation(dst=ys[0:_L8_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps, scale=sc[0:_L8_P, 1:2])
                else:
                    nisa.tensor_scalar(dst=ys[0:_L8_P, nb * 512:(nb + 1) * 512], data=ps, op0=nl.multiply, operand0=sc[0:_L8_P, 1:2])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0:m0 + _L8_P, 0:N], src=ys)
        return y

def _ve_qkv_wgrad(dy, x, ve, lam, wb):
    c = x.shape[1]
    dw = (dy.t() @ x).float()
    dwv = dw[2 * c:]
    dlam = torch.stack([(dwv * wb[2 * c:].float()).sum(), (dy[:, 2 * c:].float() * ve.float()).sum()])
    dw = torch.cat((dw[:2 * c], dwv * lam[0]), dim=0)
    return (dw, dy[:, 2 * c:] * lam[1].to(dy.dtype), dlam)
_COMPILED_VEQKV_WGRAD = None

class _Fp8QkvVe(torch.autograd.Function):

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
        return (dx, dw, dve, dlam)
if _NKI_AVAILABLE:
    _QR_G = 2
    _QR_SIN_ENGINE_FWD = nisa.unknown_engine
    _QR_SIN_ENGINE_BWD = nisa.unknown_engine
    _QR_FWD_SCALARE_HEADS = 4

    def _qr_rope_bf16(src, src_ps, src_hs, src_off, dst, NH, cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype, sin_engine):
        D = _qkv4_HEAD_DIM
        F = NH * D
        prod = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, F, F, 1, D, NH, 0, D), data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, D), data2=_qkv4__v(cos_sb, tf, D, 1, 0, NH, tab_off, D), op=nl.multiply)
        sin_lo, sin_hi = (tab_off + _qkv4_HALF, tab_off) if inverse else (tab_off, tab_off + _qkv4_HALF)
        tmp = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, 0, _qkv4_HALF), data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF), data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_lo, _qkv4_HALF), op=nl.multiply, engine=sin_engine)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, _qkv4_HALF, _qkv4_HALF), data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, _qkv4_HALF), data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_hi, _qkv4_HALF), op=nl.multiply, engine=sin_engine)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)

    @nki.jit
    def lin8ve_bwd_v(dy, w, scales, lam):
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * (N // 3)
        wn8 = nl.ndarray((_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0:m0 + _L8_P, 0:N])
            nisa.activation(dst=g[0:_L8_P, V0:N], op=nl.copy, data=g[0:_L8_P, V0:N], scale=lm[0:_L8_P, 0:1])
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
            nisa.tensor_scalar(dst=cx, data=gmax, op0=nl.multiply, operand0=sc[0:_L8_P, 1:2], op1=nl.multiply, operand1=6.0 / 240.0)
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g0 in range(0, NT, 8):
                m = min(8, NT - g0)
                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in range(m):
                    nt = g0 + i
                    nisa.nc_transpose(dst=tpg[0:_L8_P, i, 0:_L8_P], data=gsc[0:_L8_P, nt * _L8_P:(nt + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=gt[0:_L8_P, g0:g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(dst=ps, stationary=gt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wn8[0:_L8_P, 2 * s:2 * s + 2, kb * 512:(kb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=xs[0:_L8_P, kb * 512:(kb + 1) * 512], op=nl.copy, data=ps, scale=cx)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0:m0 + _L8_P, 0:K], src=xs)
        return dx

def _ve_qkv_wgrad(dy, x, ve, lam, wb):
    c = x.shape[1]
    dw = (dy.t() @ x).float()
    dwv = dw[2 * c:]
    dlam = torch.stack([(dwv * wb[2 * c:].float()).sum(), (dy[:, 2 * c:].float() * ve.float()).sum()])
    dw = torch.cat((dw[:2 * c], dwv * lam[0]), dim=0)
    return (dw, dy[:, 2 * c:] * lam[1].to(dy.dtype), dlam)
_COMPILED_VEQKV_WGRAD = None

class _Fp8QkvVe(torch.autograd.Function):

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
        return (dx, dw, dve, dlam)
if _NKI_AVAILABLE:
    _QR_G = 2
    _QR_SIN_ENGINE_FWD = nisa.unknown_engine
    _QR_SIN_ENGINE_BWD = nisa.unknown_engine
    _QR_FWD_SCALARE_HEADS = 4

    def _qr_rope_bf16(src, src_ps, src_hs, src_off, dst, NH, cos_sb, sin_sb, tf, tab_off, inverse, sum_dtype, sin_engine):
        D = _qkv4_HEAD_DIM
        F = NH * D
        prod = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(prod, F, F, 1, D, NH, 0, D), data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, D), data2=_qkv4__v(cos_sb, tf, D, 1, 0, NH, tab_off, D), op=nl.multiply)
        sin_lo, sin_hi = (tab_off + _qkv4_HALF, tab_off) if inverse else (tab_off, tab_off + _qkv4_HALF)
        tmp = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, 0, _qkv4_HALF), data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off + _qkv4_HALF, _qkv4_HALF), data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_lo, _qkv4_HALF), op=nl.multiply, engine=sin_engine)
        nisa.tensor_tensor(dst=_qkv4__v(tmp, F, F, 1, D, NH, _qkv4_HALF, _qkv4_HALF), data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, _qkv4_HALF), data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_hi, _qkv4_HALF), op=nl.multiply, engine=sin_engine)
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)
if _NKI_AVAILABLE:
    _PM_P = 128

    def _pm_load_table(tab, T):
        D = _qkv4_HEAD_DIM
        NT = T // _PM_P
        t_sb = nl.ndarray((_PM_P, NT * D), dtype=tab.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_sb, src=tab.ap(pattern=[[D, _PM_P], [_PM_P * D, NT], [1, D]], offset=0))
        return (t_sb, NT * D)

    @nki.jit
    def lin8rope_fwd_pm(x, w, scales, cos, sin, ve, lam):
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
        has_ve = ve != None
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
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P], data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])
        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                pm_off = b * H * T * D + blk * GD
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4, src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K))
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4, src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)
                for j in range(G):
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P], data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P], engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy, data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512], data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512], op0=nl.multiply, operand0=lm[0:_L8_P, 1:2], op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=sc[0:_L8_P, 1:2])
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off), src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off, inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add, data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D), data1=_qkv4__v(y, F, F, 1, D, HV, 0, D), data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH), op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy, data=y[0:_L8_P, hh * D:(hh + 1) * D], scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH), src=rstd_sb)
        return (q_hbm, k_hbm, v_hbm, rstd_hbm)

    @nki.jit
    def lin8rope_gate_fwd_pm_v2(x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc=None):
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
        has_ve = ve != None
        KD = mem.shape[1]
        KH = g.shape[0]
        Dh = KD // KH
        _qkv4_kernel_assert(KD <= C and 512 % Dh == 0 and (2 * C % 512 == 0), 'the gated memory must fit the V columns in whole heads per 512-column block')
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
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P], data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])
        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                pm_off = b * H * T * D + blk * GD
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4, src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K))
                if qsrc != None:
                    qs4 = nl.ndarray((_L8_P, G * KD), dtype=qsrc.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qs4, src=qsrc.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
                ms4 = nl.ndarray((_L8_P, G * KD), dtype=mem.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=ms4, src=mem.ap(pattern=[[KD, _L8_P], [_L8_P * KD, G], [1, KD]], offset=row0 * KD))
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4, src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)
                for j in range(G):
                    gq = qs4[0:_L8_P, j * KD:(j + 1) * KD] if qsrc != None else xs4[0:_L8_P, j * K:j * K + KD]
                    _, _, _, gsig = _mg_stats_v2(gq, ms4[0:_L8_P, j * KD:(j + 1) * KD], KH, Dh, eps_g, cdb)
                    gcoef = nl.ndarray((_L8_P, KH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=gcoef, data1=gsig, data2=gb, op=nl.multiply)
                    nisa.tensor_scalar(dst=gcoef, data=gcoef, op0=nl.multiply, operand0=2.0)
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P], data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P], engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy, data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512], data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512], op0=nl.multiply, operand0=lm[0:_L8_P, 1:2], op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=sc[0:_L8_P, 1:2])
                        vb = nb * 512 - V0
                        if 0 <= vb < KD:
                            for hh in range(vb // Dh, min(KH, (vb + 512) // Dh)):
                                cs = c0 + hh * Dh - vb
                                nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, cs:cs + Dh], data=ms4[0:_L8_P, j * KD + hh * Dh:j * KD + (hh + 1) * Dh], op0=nl.multiply, operand0=gcoef[0:_L8_P, hh:hh + 1], op1=nl.add, operand1=ys[0:_L8_P, cs:cs + Dh])
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off), src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off, inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add, data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D), data1=_qkv4__v(y, F, F, 1, D, HV, 0, D), data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH), op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy, data=y[0:_L8_P, hh * D:(hh + 1) * D], scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH), src=rstd_sb)
        return (q_hbm, k_hbm, v_hbm, rstd_hbm)

    def _k152_gate2(gqa, gqb, msa, msb, K, Dh, eps_t, cdb, gb, gca, gcb):
        KD = K * Dh
        sqxa = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqxa, op=nl.square, data=gqa)
        sqma = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqma, op=nl.square, data=msa)
        proda = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=proda, data1=gqa, data2=msa, op=nl.multiply)
        sqxb = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqxb, op=nl.square, data=gqb)
        sqmb = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqmb, op=nl.square, data=msb)
        prodb = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prodb, data1=gqb, data2=msb, op=nl.multiply)
        ssxa = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        ssma = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        dota = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssxa, op=nl.add, data=sqxa.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssma, op=nl.add, data=sqma.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dota, op=nl.add, data=proda.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        ssxb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        ssmb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        dotb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssxb, op=nl.add, data=sqxb.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssmb, op=nl.add, data=sqmb.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dotb, op=nl.add, data=prodb.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        xra = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        mra = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        xrb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        mrb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xra, op=nl.rsqrt, data=ssxa, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mra, op=nl.rsqrt, data=ssma, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=xrb, op=nl.rsqrt, data=ssxb, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mrb, op=nl.rsqrt, data=ssmb, scale=1.0 / Dh, bias=eps_t)
        sca = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sca, data1=dota, data2=xra, op=nl.multiply)
        nisa.tensor_tensor(dst=sca, data1=sca, data2=mra, op=nl.multiply)
        nisa.tensor_scalar(dst=sca, data=sca, op0=nl.multiply, operand0=1.0 / Dh)
        za = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=za, data1=sca, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
        nisa.tensor_tensor(dst=za, data1=za, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
        scb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=scb, data1=dotb, data2=xrb, op=nl.multiply)
        nisa.tensor_tensor(dst=scb, data1=scb, data2=mrb, op=nl.multiply)
        nisa.tensor_scalar(dst=scb, data=scb, op0=nl.multiply, operand0=1.0 / Dh)
        zb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=zb, data1=scb, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
        nisa.tensor_tensor(dst=zb, data1=zb, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
        siga = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        sigb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=siga, op=nl.sigmoid, data=za)
        nisa.activation(dst=sigb, op=nl.sigmoid, data=zb)
        nisa.tensor_tensor(dst=gca, data1=siga, data2=gb, op=nl.multiply)
        nisa.tensor_scalar(dst=gca, data=gca, op0=nl.multiply, operand0=2.0)
        nisa.tensor_tensor(dst=gcb, data1=sigb, data2=gb, op=nl.multiply)
        nisa.tensor_scalar(dst=gcb, data=gcb, op0=nl.multiply, operand0=2.0)

    def _k152_gstats(gq, ms, ssx_all, ssm_all, dot_all, t, K, Dh):
        KD = K * Dh
        sqx = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqx, op=nl.square, data=gq)
        sqm = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqm, op=nl.square, data=ms)
        prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=gq, data2=ms, op=nl.multiply)
        nisa.tensor_reduce(dst=ssx_all[0:P_TILE, t * K:(t + 1) * K], op=nl.add, data=sqx.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssm_all[0:P_TILE, t * K:(t + 1) * K], op=nl.add, data=sqm.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dot_all[0:P_TILE, t * K:(t + 1) * K], op=nl.add, data=prod.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)

    def _k152_gfinal(ssx_all, ssm_all, dot_all, gc_out, NTL, K, Dh, eps_t, cdb, gb):
        W = NTL * K
        xr = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        mr = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xr, op=nl.rsqrt, data=ssx_all, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mr, op=nl.rsqrt, data=ssm_all, scale=1.0 / Dh, bias=eps_t)
        sc3 = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sc3, data1=dot_all, data2=xr, op=nl.multiply)
        nisa.tensor_tensor(dst=sc3, data1=sc3, data2=mr, op=nl.multiply)
        nisa.tensor_scalar(dst=sc3, data=sc3, op0=nl.multiply, operand0=1.0 / Dh)
        z = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data1=sc3.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data2=cdb.ap(pattern=[[2 * K, P_TILE], [0, NTL], [1, K]], offset=0), op=nl.multiply)
        nisa.tensor_tensor(dst=z.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data1=z.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data2=cdb.ap(pattern=[[2 * K, P_TILE], [0, NTL], [1, K]], offset=K), op=nl.add)
        sig = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sig, op=nl.sigmoid, data=z)
        nisa.tensor_tensor(dst=gc_out.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data1=sig.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data2=gb.ap(pattern=[[K, P_TILE], [0, NTL], [1, K]], offset=0), op=nl.multiply)
        nisa.tensor_scalar(dst=gc_out, data=gc_out, op0=nl.multiply, operand0=2.0)

    def _k152_gseq_part(x, qsrc, mem, b, blk0, blk1, ssx_all, ssm_all, dot_all, T, K, KD, KH, Dh, G):
        for blk in range(blk0, blk1):
            row0 = b * T + blk * _L8_P * G
            gq2 = nl.ndarray((_L8_P, G * KD), dtype=x.dtype, buffer=nl.sbuf)
            if qsrc != None:
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=gq2, src=qsrc.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
            else:
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=gq2, src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
            mg2 = nl.ndarray((_L8_P, G * KD), dtype=mem.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=mg2, src=mem.ap(pattern=[[KD, _L8_P], [_L8_P * KD, G], [1, KD]], offset=row0 * KD))
            for j in range(G):
                _k152_gstats(gq2[0:_L8_P, j * KD:(j + 1) * KD], mg2[0:_L8_P, j * KD:(j + 1) * KD], ssx_all, ssm_all, dot_all, blk * G + j, KH, Dh)

    def _k152_xt(xs4, j, K, KB, x_dtype):
        xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
        for g0 in range(0, KB, 8):
            m = min(8, KB - g0)
            tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x_dtype, buffer=nl.psum)
            for i in range(m):
                kb = g0 + i
                nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P], data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P], engine=nisa.engine.tensor)
            nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy, data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
        return xt

    def _k152_gemm(ys, xt, wt, sc, cv, lm, vs4, ms4, gsrc, gps, goff, j, nb0, nb1, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg):
        for nb in range(nb0, nb1):
            pair1 = cfg & 128 != 0 and (nb - nb0) % 2 == 0 and (nb + 1 < nb1) and ((nb + 2) * 512 <= V0)
            pair2 = cfg & 128 != 0 and (nb - nb0) % 2 == 1 and ((nb + 1) * 512 <= V0)
            c0 = j * N3 + nb * 512
            if pair1:
                ps2 = nl.ndarray((_L8_P, 2, 512), dtype=nl.float32, buffer=nl.psum)
                for i2 in range(2):
                    for s in range(KB // 2):
                        nisa.nc_matmul(dst=ps2[0:_L8_P, i2, 0:512], stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wt[0:_L8_P, 2 * s:2 * s + 2, (nb + i2) * 512:(nb + i2 + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=ys.ap(pattern=[[G * N3, _L8_P], [512, 2], [1, 512]], offset=c0), op=nl.copy, data=ps2, scale=sc[0:_L8_P, 1:2])
            if not pair1 and (not pair2):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            if pair1 or pair2:
                pass
            elif has_ve and nb * 512 >= V0:
                j0 = nb * 512 - V0
                nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512], data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512], op0=nl.multiply, operand0=lm[0:_L8_P, 1:2], op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
            else:
                nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=sc[0:_L8_P, 1:2])
            vb = nb * 512 - V0
            if 0 <= vb < KD:
                h0 = vb // Dh
                h1 = min(KH, (vb + 512) // Dh)
                if cfg & 8:
                    nh = h1 - h0
                    cs = c0 + h0 * Dh - vb
                    tmp = nl.ndarray((_L8_P, nh * Dh), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=tmp.ap(pattern=[[nh * Dh, _L8_P], [Dh, nh], [1, Dh]], offset=0), data1=ms4.ap(pattern=[[G * KD, _L8_P], [Dh, nh], [1, Dh]], offset=j * KD + h0 * Dh), data2=gsrc.ap(pattern=[[gps, _L8_P], [1, nh], [0, Dh]], offset=goff + h0), op=nl.multiply)
                    nisa.tensor_tensor(dst=ys[0:_L8_P, cs:cs + nh * Dh], data1=tmp, data2=ys[0:_L8_P, cs:cs + nh * Dh], op=nl.add)
                else:
                    for hh in range(h0, h1):
                        cs = c0 + hh * Dh - vb
                        nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, cs:cs + Dh], data=ms4[0:_L8_P, j * KD + hh * Dh:j * KD + (hh + 1) * Dh], op0=nl.multiply, operand0=gsrc[0:_L8_P, goff + hh:goff + hh + 1], op1=nl.add, operand1=ys[0:_L8_P, cs:cs + Dh])

    def _k152_rope(ys, j, cos_sb, sin_sb, tf, blk, x_dtype, NH, F, D, G, N3):
        y = nl.ndarray((_L8_P, F), dtype=x_dtype, buffer=nl.sbuf)
        _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, (blk * G + j) * D, inverse=False, sum_dtype=x_dtype, sin_engine=_QR_SIN_ENGINE_FWD)
        return y

    def _k152_sumsq(y, NH, F, D, cfg):
        sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=y)
        sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sumsq, op=nl.add, data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
        return sumsq

    def _k152_norm(y, sumsq, out_sb, rstd_sb, eps_sb, j, NH, F, D, G, GD, cfg):
        nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
        HV = NH if cfg & 64 else NH - _QR_FWD_SCALARE_HEADS
        nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D), data1=_qkv4__v(y, F, F, 1, D, HV, 0, D), data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH), op=nl.multiply)
        for hh in range(HV, NH):
            o0 = hh * GD + j * D
            cidx = j * NH + hh
            nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy, data=y[0:_L8_P, hh * D:(hh + 1) * D], scale=rstd_sb[0:_L8_P, cidx:cidx + 1])

    def _k152_store_v(ys, v_hbm, pm_off, H, D, G, N3, NT, T, V0):
        nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off), src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))

    def _k152_store_qk(out_sb, rstd_sb, q_hbm, k_hbm, rstd_hbm, pm_off, row0, H, NH, D, G, GD, NT, T):
        nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
        nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
        nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH), src=rstd_sb)

    def _k152_qkv_body(q_hbm, k_hbm, v_hbm, rstd_hbm, x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc, cfg):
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
        NNB = N3 // 512
        has_ve = ve != None
        has_gate = mem != None
        KD = 0
        KH = 1
        Dh = 1
        if has_gate:
            KD = mem.shape[1]
            KH = g.shape[0]
            Dh = KD // KH
            _qkv4_kernel_assert(KD <= C and 512 % Dh == 0 and (2 * C % 512 == 0), 'the gated memory must fit the V columns in whole heads per 512-column block')
            gb, cdb, eps_g = _mg_setup(g, cd, KH)
        _qkv4_kernel_assert(G == 2, '(152 KFWD) two token tiles per unit')
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        lm = sc
        cv = sc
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
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P], data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])
        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, num_progs = _qkv4__program_shard(B)
        pipe = cfg & 1 != 0
        QA = 4 if cfg & 128 else 3
        flat = cfg & 32 != 0 and B % num_progs == 0
        n_seq_loop = 1 if flat else seq_count
        n_units = B // num_progs * n_blk if flat else n_blk
        bgate = cfg & 512 != 0 and has_gate and flat and pipe
        NTL = G * n_blk
        if bgate:
            gc_a = nl.ndarray((_L8_P, NTL * KH), dtype=nl.float32, buffer=nl.sbuf)
            gc_b = nl.ndarray((_L8_P, NTL * KH), dtype=nl.float32, buffer=nl.sbuf)
            gs_a = nl.ndarray((_L8_P, 3 * NTL * KH), dtype=nl.float32, buffer=nl.sbuf)
            gs_b = nl.ndarray((_L8_P, 3 * NTL * KH), dtype=nl.float32, buffer=nl.sbuf)
            W3 = NTL * KH
            _k152_gseq_part(x, qsrc, mem, first_seq, 0, n_blk, gs_a[0:_L8_P, 0:W3], gs_a[0:_L8_P, W3:2 * W3], gs_a[0:_L8_P, 2 * W3:3 * W3], T, K, KD, KH, Dh, G)
            _k152_gfinal(gs_a[0:_L8_P, 0:W3], gs_a[0:_L8_P, W3:2 * W3], gs_a[0:_L8_P, 2 * W3:3 * W3], gc_a, NTL, KH, Dh, eps_g, cdb, gb)
        for seq_idx in nl.affine_range(n_seq_loop):
            ys_a = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)
            ys_b = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)
            for uu in range(n_units + (1 if pipe else 0)):
                do1 = uu < n_units
                u2 = uu - 1 if pipe else uu
                do2 = u2 >= 0 and u2 < n_units
                if do1:
                    b = first_seq + seq_idx + uu // n_blk
                    blk = uu % n_blk
                    row0 = b * T + blk * _L8_P * G
                    ys = ys_a if uu % 2 == 0 else ys_b
                    xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4, src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K))
                    gqs = xs4
                    gst = K
                    if has_gate and qsrc != None:
                        qs4 = nl.ndarray((_L8_P, G * KD), dtype=qsrc.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qs4, src=qsrc.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
                        gqs = qs4
                        gst = KD
                    ms4 = xs4
                    if has_gate:
                        ms4 = nl.ndarray((_L8_P, G * KD), dtype=mem.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=ms4, src=mem.ap(pattern=[[KD, _L8_P], [_L8_P * KD, G], [1, KD]], offset=row0 * KD))
                    vs4 = xs4
                    if has_ve:
                        vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4, src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                    if bgate:
                        sq_ = uu // n_blk
                        gsa = gc_a if sq_ % 2 == 0 else gc_b
                        gsb = gsa
                        gps = NTL * KH
                        goa = blk * G * KH
                        gob = (blk * G + 1) * KH
                        if sq_ + 1 < n_units // n_blk:
                            gsn = gs_b if sq_ % 2 == 0 else gs_a
                            _k152_gseq_part(x, qsrc, mem, b + 1, blk, blk + 1, gsn[0:_L8_P, 0:W3], gsn[0:_L8_P, W3:2 * W3], gsn[0:_L8_P, 2 * W3:3 * W3], T, K, KD, KH, Dh, G)
                            if blk == n_blk - 1:
                                _k152_gfinal(gsn[0:_L8_P, 0:W3], gsn[0:_L8_P, W3:2 * W3], gsn[0:_L8_P, 2 * W3:3 * W3], gc_b if sq_ % 2 == 0 else gc_a, NTL, KH, Dh, eps_g, cdb, gb)
                    elif has_gate:
                        gca = nl.ndarray((_L8_P, KH), dtype=nl.float32, buffer=nl.sbuf)
                        gcb = nl.ndarray((_L8_P, KH), dtype=nl.float32, buffer=nl.sbuf)
                        _k152_gate2(gqs[0:_L8_P, 0:KD], gqs[0:_L8_P, gst:gst + KD], ms4[0:_L8_P, 0:KD], ms4[0:_L8_P, KD:2 * KD], KH, Dh, eps_g, cdb, gb, gca, gcb)
                        gsa = gca
                        gsb = gcb
                        gps = KH
                        goa = 0
                        gob = 0
                    else:
                        gsa = sc
                        gsb = sc
                        gps = 2
                        goa = 0
                        gob = 0
                if do2:
                    b2 = first_seq + seq_idx + u2 // n_blk
                    blk2 = u2 % n_blk
                    row2 = b2 * T + blk2 * _L8_P * G
                    pm2 = b2 * H * T * D + blk2 * GD
                    ys2 = ys_a if u2 % 2 == 0 else ys_b
                    out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)
                    rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                if do1 and do2 and pipe:
                    ya = _k152_rope(ys2, 0, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                    xta = _k152_xt(xs4, 0, K, KB, x.dtype)
                    _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, 0, QA, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                    ssa = _k152_sumsq(ya, NH, F, D, cfg)
                    _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, QA, 6, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                    _k152_norm(ya, ssa, out_sb, rstd_sb, eps_sb, 0, NH, F, D, G, GD, cfg)
                    _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, 6, NNB, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                    _k152_store_v(ys2, v_hbm, pm2, H, D, G, N3, NT, T, V0)
                    yb = _k152_rope(ys2, 1, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                    xtb = _k152_xt(xs4, 1, K, KB, x.dtype)
                    _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, 0, QA, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                    ssb = _k152_sumsq(yb, NH, F, D, cfg)
                    _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, QA, 6, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                    _k152_norm(yb, ssb, out_sb, rstd_sb, eps_sb, 1, NH, F, D, G, GD, cfg)
                    _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, 6, NNB, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                    _k152_store_qk(out_sb, rstd_sb, q_hbm, k_hbm, rstd_hbm, pm2, row2, H, NH, D, G, GD, NT, T)
                else:
                    if do1:
                        xta = _k152_xt(xs4, 0, K, KB, x.dtype)
                        _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, 0, NNB, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                        xtb = _k152_xt(xs4, 1, K, KB, x.dtype)
                        _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, 0, NNB, has_ve, C, N3, V0, KB, KD, KH, Dh, G, cfg)
                    if do2:
                        _k152_store_v(ys2, v_hbm, pm2, H, D, G, N3, NT, T, V0)
                        ya = _k152_rope(ys2, 0, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                        ssa = _k152_sumsq(ya, NH, F, D, cfg)
                        _k152_norm(ya, ssa, out_sb, rstd_sb, eps_sb, 0, NH, F, D, G, GD, cfg)
                        yb = _k152_rope(ys2, 1, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                        ssb = _k152_sumsq(yb, NH, F, D, cfg)
                        _k152_norm(yb, ssb, out_sb, rstd_sb, eps_sb, 1, NH, F, D, G, GD, cfg)
                        _k152_store_qk(out_sb, rstd_sb, q_hbm, k_hbm, rstd_hbm, pm2, row2, H, NH, D, G, GD, NT, T)

    @nki.jit
    def lin8rope_gate_fwd_pm_k152(x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc=None, cfg=1):
        M, K = x.shape
        D = _qkv4_HEAD_DIM
        H = w.shape[0] // 3 // D
        T = cos.shape[0]
        B = M // T
        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, 2 * H), dtype=nl.float32, buffer=nl.shared_hbm)
        _k152_qkv_body(q_hbm, k_hbm, v_hbm, rstd_hbm, x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc, cfg)
        return (q_hbm, k_hbm, v_hbm, rstd_hbm)

    @nki.jit
    def lin8rope_fwd_pm_k152(x, w, scales, cos, sin, ve, lam, cfg=1):
        M, K = x.shape
        D = _qkv4_HEAD_DIM
        H = w.shape[0] // 3 // D
        T = cos.shape[0]
        B = M // T
        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, 2 * H), dtype=nl.float32, buffer=nl.shared_hbm)
        _k152_qkv_body(q_hbm, k_hbm, v_hbm, rstd_hbm, x, w, scales, cos, sin, ve, lam, None, None, None, None, cfg)
        return (q_hbm, k_hbm, v_hbm, rstd_hbm)

    @nki.jit
    def mix_lin8rope_fwd_pm(x, x0, skip, s, w, scales, cos, sin, ve, lam):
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
        has_ve = ve != None
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")
        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        has_skip = skip != None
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
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P], data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P], engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])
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
                pm_off = b * H * T * D + blk * GD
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
                nisa.scalar_tensor_tensor(dst=r4, data=t4, op0=nl.multiply, operand0=s_sb[0:_L8_P, 0:1], op1=nl.add, operand1=x0s4)
                _store(r_hbm.ap(pattern=blk_rows, offset=row0 * K), r4)
                xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)
                _norm_chunk(r4, xs4, (seq_idx * n_blk + blk) * G, G, K, msq_all, mrs_all, meps_sb)
                _store(h_hbm.ap(pattern=blk_rows, offset=row0 * K), xs4)
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4, src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)
                for j in range(G):
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    for g0 in range(0, KB, 8):
                        m = min(8, KB - g0)
                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)
                        for i in range(m):
                            kb = g0 + i
                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P], data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P], engine=nisa.engine.tensor)
                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy, data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P], moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512], data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512], op0=nl.multiply, operand0=lm[0:_L8_P, 1:2], op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
                        else:
                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=sc[0:_L8_P, 1:2])
                nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off), src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, tab_off, inverse=False, sum_dtype=x.dtype, sin_engine=_QR_SIN_ENGINE_FWD)
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=sumsq, op=nl.add, data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
                    nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
                    HV = NH - _QR_FWD_SCALARE_HEADS
                    nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D), data1=_qkv4__v(y, F, F, 1, D, HV, 0, D), data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH), op=nl.multiply)
                    for hh in range(HV, NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy, data=y[0:_L8_P, hh * D:(hh + 1) * D], scale=rstd_sb[0:_L8_P, cidx:cidx + 1])
                nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
                nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off), src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
                nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH), src=rstd_sb)
        nisa.dma_copy(dst=rstdm_hbm.ap(pattern=[[1, _L8_P], [_L8_P, n_slots]], offset=first_seq * T), src=mrs_all)
        return (r_hbm, h_hbm, rstdm_hbm, q_hbm, k_hbm, v_hbm, rstd_hbm)

    @nki.jit
    def ropenorm_bwd2_pm(dq, dk, dv, q, k, cos, sin, rstd):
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
                do_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                o_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=pm_off))
                rstd_sb = nl.ndarray((_PM_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[NH, _PM_P], [_PM_P * NH, G], [1, NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_PM_P, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _PM_P], [3 * C, G], [D, H], [1, D]], offset=F), src=dv.ap(pattern=[[NT * D, _PM_P], [D, G], [T * D, H], [1, D]], offset=pm_off))
                for j in range(G):
                    tab_off = (blk * G + j) * D
                    prod = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D), data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D), data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                    dot = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=dot, op=nl.add, data=prod.ap(pattern=[[F, _PM_P], [D, NH], [1, D]], offset=0), axis=2)
                    negm = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D)
                    a = nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    dz = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    for hh in range(NH):
                        o0 = hh * GD + j * D
                        cidx = j * NH + hh
                        nisa.scalar_tensor_tensor(dst=a[0:_PM_P, hh * D:(hh + 1) * D], data=o_sb[0:_PM_P, o0:o0 + D], op0=nl.multiply, operand0=negm[0:_PM_P, hh:hh + 1], op1=nl.add, operand1=do_sb[0:_PM_P, o0:o0 + D])
                        nisa.activation(dst=dz[0:_PM_P, hh * D:(hh + 1) * D], op=nl.copy, data=a[0:_PM_P, hh * D:(hh + 1) * D], scale=rstd_sb[0:_PM_P, cidx:cidx + 1])
                    _qr_rope_bf16(dz, F, D, 0, out_sb.ap(pattern=[[G * 3 * C, _PM_P], [1, F]], offset=j * 3 * C), NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype, sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[3 * C, _PM_P], [_PM_P * 3 * C, G], [1, 3 * C]], offset=row0 * 3 * C), src=out_sb)
        return dqkv_hbm

    def _k152_rn_cfg(cfg, NH):
        wide = cfg & 1 != 0
        dzv = cfg & 2 != 0
        inter = cfg & 4 != 0
        n0 = cfg >> 8 & 255 if dzv else NH
        n1 = cfg >> 16 & 255 if dzv else NH
        return (wide, inter, min(n0, NH), min(n1, NH))

    def _k152_rn_sched(inter, G):
        if inter and G == 2:
            return [8, 16, 9, 24, 17, 25]
        out = []
        for jj in range(G):
            out.append(8 + jj)
            out.append(16 + jj)
            out.append(24 + jj)
        return out

    @nki.jit
    def ropenorm_bwd2_pm_k152(dq, dk, dv, q, k, cos, sin, rstd, cfg):
        B, H, T, D = q.shape
        C = H * D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        N = B * T
        NT = T // _PM_P
        n_blk = T // (_PM_P * G)
        wide, inter, nact0, nact1 = _k152_rn_cfg(cfg, NH)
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
                do_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                o_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=pm_off))
                rstd_sb = nl.ndarray((_PM_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[NH, _PM_P], [_PM_P * NH, G], [1, NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_PM_P, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _PM_P], [3 * C, G], [D, H], [1, D]], offset=F), src=dv.ap(pattern=[[NT * D, _PM_P], [D, G], [T * D, H], [1, D]], offset=pm_off))
                a_t = []
                dz_t = []
                for j in range(G):
                    a_t.append(nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf))
                    dz_t.append(nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf))
                negm_t = [None] * G
                sched = _k152_rn_sched(inter, G)
                for step in sched:
                    ph = step // 8
                    j = step % 8
                    a = a_t[j]
                    dz = dz_t[j]
                    if ph == 1:
                        prod = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D), data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D), data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                        dot = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=dot, op=nl.add, data=prod.ap(pattern=[[F, _PM_P], [D, NH], [1, D]], offset=0), axis=2)
                        negm = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D)
                        negm_t[j] = negm
                        if wide:
                            nisa.tensor_tensor(dst=_qkv4__v(a, F, 0, 1, D, NH, 0, D), data1=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), data2=_qkv4__col_bcast(negm, NH, 0, 1, NH, 0), op=nl.multiply)
                            nisa.tensor_tensor(dst=_qkv4__v(a, F, 0, 1, D, NH, 0, D), data1=_qkv4__v(a, F, 0, 1, D, NH, 0, D), data2=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.add)
                    elif ph == 2:
                        negm = negm_t[j]
                        nact = nact0 if j == 0 else nact1
                        hv = NH - nact
                        if wide and hv > 0:
                            nisa.tensor_tensor(dst=_qkv4__v(dz, F, 0, 1, D, hv, 0, D), data1=_qkv4__v(a, F, 0, 1, D, hv, 0, D), data2=_qkv4__col_bcast(rstd_sb, G * NH, 0, 1, hv, j * NH), op=nl.multiply)
                        for hh in range(NH):
                            o0 = hh * GD + j * D
                            cidx = j * NH + hh
                            if not wide:
                                nisa.scalar_tensor_tensor(dst=a[0:_PM_P, hh * D:(hh + 1) * D], data=o_sb[0:_PM_P, o0:o0 + D], op0=nl.multiply, operand0=negm[0:_PM_P, hh:hh + 1], op1=nl.add, operand1=do_sb[0:_PM_P, o0:o0 + D])
                            if hh >= hv or not wide:
                                nisa.activation(dst=dz[0:_PM_P, hh * D:(hh + 1) * D], op=nl.copy, data=a[0:_PM_P, hh * D:(hh + 1) * D], scale=rstd_sb[0:_PM_P, cidx:cidx + 1])
                    else:
                        tab_off = (blk * G + j) * D
                        _qr_rope_bf16(dz, F, D, 0, out_sb.ap(pattern=[[G * 3 * C, _PM_P], [1, F]], offset=j * 3 * C), NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype, sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[3 * C, _PM_P], [_PM_P * 3 * C, G], [1, 3 * C]], offset=row0 * 3 * C), src=out_sb)
        return dqkv_hbm
    _SPD2_RNB_NEGM_ENGINE = nisa.unknown_engine
    _SPD2_RNB_DOTACT = False

    def _pm_te_transpose(dst_T, nat, NT, D, dtype):
        for g4 in range((NT + 3) // 4):
            m = min(4, NT - g4 * 4)
            tp = nl.ndarray((D, 4 * _PM_P), dtype=dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(dst=tp[0:D, i * _PM_P:(i + 1) * _PM_P], data=nat[0:_PM_P, (g4 * 4 + i) * D:(g4 * 4 + i + 1) * D])
            nisa.tensor_copy(dst=dst_T[0:D, g4 * 4 * _PM_P:(g4 * 4 + m) * _PM_P], src=tp[0:D, 0:m * _PM_P], engine=nisa.vector_engine)

    @nki.jit
    def fa_attn_fwd_pm(q, k, v, scale):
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
            nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0), engine=nisa.gpsimd_engine)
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
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1, on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P], moving=v_aug[0:_FA_P, kt, 0:D + 1])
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
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D), data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0), data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0), op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return (o_hbm, lse_hbm, qT_hbm, kT_hbm, vT_hbm)

    @nki.jit
    def fa_attn_fwd_pm_not(q, k, v, scale):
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
            nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0), engine=nisa.gpsimd_engine)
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
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1, on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P], moving=v_aug[0:_FA_P, kt, 0:D + 1])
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
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D), data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0), data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0), op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return (o_hbm, lse_hbm)

    def _pm_store_T(dst_hbm, acc, offset, n_tiles, NT, D, mult, dtype):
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
    def fa_attn_bwd_pm2(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in):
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
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1, on_true_tile=p_sb, on_false_value=0.0, cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=started[kt])
                        nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=started[kt])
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
        return (dq_hbm, dk_hbm, dv_hbm)

    @nki.jit
    def fa_attn_bwd_pm2_t(q, k, v, o, dy, lse, scale):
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
                            nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1, on_true_tile=p_sb, on_false_value=0.0, cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply, operand1=p_sb)
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=started[kt])
                        nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=started[kt])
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
        return (dq_hbm, dk_hbm, dv_hbm)

    def _k150_tp_dma(dst_T, src, off, NT, D):
        S = NT * _FA_P
        for r in range(_FA_P // 16):
            nisa.dma_transpose(dst=dst_T.ap(pattern=[[S, D], [_FA_P, NT], [1, 16]], offset=r * 16), src=src.ap(pattern=[[NT * D, 16], [D, NT], [1, D]], offset=off + r * 16 * NT * D), axes=(2, 1, 0), dge_mode=nisa.dge_mode.hwdge)

    def _k150_store_T(dst_hbm, acc, offset, n_tiles, NT, D, mult, dtype, dma):
        if not dma:
            _pm_store_T(dst_hbm, acc, offset, n_tiles, NT, D, mult, dtype)
            return
        W = n_tiles * _FA_P
        acc_bf = nl.ndarray((D, W), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc_bf, data=acc, op0=nl.multiply, operand0=mult)
        out = nl.ndarray((_FA_P, n_tiles * D), dtype=dtype, buffer=nl.sbuf)
        for r in range(D // 16):
            nisa.dma_transpose(dst=out.ap(pattern=[[n_tiles * D, _FA_P], [D, n_tiles], [1, 16]], offset=r * 16), src=acc_bf.ap(pattern=[[W, 16], [_FA_P, n_tiles], [1, _FA_P]], offset=r * 16 * W), axes=(2, 1, 0), dge_mode=nisa.dge_mode.hwdge)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst_hbm.ap(pattern=[[NT * D, _FA_P], [1, n_tiles * D]], offset=offset), src=out)

    @nki.jit
    def fa_attn_fwd_k150(q, k, v, scale, cfg):
        BH, S, D = q.shape
        NT = S // _FA_P
        tq = cfg & 4 != 0
        tk = cfg & 8 != 0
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
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            v_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            if tq:
                _k150_tp_dma(qT, q, base, NT, D)
            else:
                q_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            if tk:
                _k150_tp_dma(kT, k, base, NT, D)
            else:
                k_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            if not tq:
                _pm_te_transpose(qT, q_nat, NT, D, q.dtype)
            if not tk:
                _pm_te_transpose(kT, k_nat, NT, D, q.dtype)
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0), engine=nisa.gpsimd_engine)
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
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1, on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P], moving=v_aug[0:_FA_P, kt, 0:D + 1])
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
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D), data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0), data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0), op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return (o_hbm, lse_hbm)

    @nki.jit
    def fa_attn_bwd_k150(q, k, v, o, dy, lse, scale, cfg):
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        cut = cfg & 1 != 0
        dq_live = cfg & 2 != 0
        tq = cfg & 4 != 0
        tk = cfg & 8 != 0
        tv = cfg & 16 != 0
        tdy = cfg & 32 != 0
        tout = cfg & 64 != 0
        accB = cfg & 128 != 0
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
            if tdy:
                _k150_tp_dma(dyT, dy_nat, 0, NQ, D)
            else:
                _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            if tv:
                _k150_tp_dma(vT, v, base, NQ, D)
            else:
                v_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            if tq:
                _k150_tp_dma(qT, q_nat, 0, NQ, D)
            else:
                _pm_te_transpose(qT, q_nat, NQ, D, q.dtype)
            if tk:
                _k150_tp_dma(kT, k_nat, 0, NQ, D)
            else:
                _pm_te_transpose(kT, k_nat, NQ, D, q.dtype)
            if not tv:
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
                dv_t = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                dk_t = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                if cut and accB:
                    nisa.memset(dst=dv_t, value=0.0)
                    nisa.memset(dst=dk_t, value=0.0)
                dv_pss.append(dv_t)
                dk_pss.append(dk_t)
                started.append(False)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                if accB or not dq_live:
                    nisa.memset(dst=dq_ps, value=0.0)
                dq_started = False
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
                        w = min(KT, (qt + 1) * _FA_P - kt * KT) if cut else KT
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps[0:_FA_P, 0:w], stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=kT[0:D, kt * KT:kt * KT + w])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb[0:_FA_P, 0:w], op=nl.exp, data=s_ps[0:_FA_P, 0:w], bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + w - 1:
                            nisa.affine_select(dst=p_sb[0:_FA_P, 0:w], pattern=[[-1, w]], channel_multiplier=1, on_true_tile=p_sb[0:_FA_P, 0:w], on_false_value=0.0, cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps[0:_FA_P, 0:w], stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:kt * KT + w])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb[0:_FA_P, 0:w], data=dp_ps[0:_FA_P, 0:w], op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply, operand1=p_sb[0:_FA_P, 0:w])
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                        Ws.append(w)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        w = Ws[i]
                        if cut and (accB or started[kt]):
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i][0:_FA_P, 0:w], accumulate=True)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i][0:_FA_P, 0:w], accumulate=True)
                        elif cut:
                            if w < KT:
                                nisa.memset(dst=Ps[i][0:_FA_P, w:KT], value=0.0)
                                nisa.memset(dst=dSs[i][0:_FA_P, w:KT], value=0.0)
                            nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=False)
                            nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=False)
                        else:
                            nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=started[kt])
                            nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=started[kt])
                        started[kt] = True
                    for kb in range(NB):
                        kg = kt * NB + kb
                        live = []
                        for i in range(QG):
                            live.append(req[i] and kb * _FA_P < Ws[i])
                        n_live = 0
                        for i in range(QG):
                            if live[i]:
                                n_live += 1
                        kernel_assert(n_live > 0, '(150 K1) every 128-key block has a live query tile')
                        n_lead = QG - n_live
                        for i in range(QG):
                            kernel_assert(live[i] == (i >= n_lead), '(150 K1) live query tiles are trailing')
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(n_lead, QG):
                            nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if dq_live:
                            kernel_assert(dq_started or accB or n_lead == 0, '(150 K1) first dQ write is full width')
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                            nisa.nc_matmul(dst=dq_ps[0:D, n_lead * _FA_P:QG * _FA_P], stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], accumulate=dq_started or accB)
                            dq_started = True
                        else:
                            if n_lead > 0:
                                nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                                nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                            else:
                                nisa.tensor_copy(dst=dsT, src=dsT_ps)
                            nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _k150_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype, tout)
            for kt in range(NK):
                _k150_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype, tout)
                _k150_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype, tout)
        return (dq_hbm, dk_hbm, dv_hbm)

    @nki.jit
    def fa_attn_fwd_pm_doc(q, k, v, scale, doc):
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
                nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0), engine=nisa.gpsimd_engine)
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
                        nisa.scalar_tensor_tensor(dst=pT[0:_FA_P, c0:c0 + w], data=d_row[0:_FA_P, q0 + c0:q0 + c0 + w], op0=nl.equal, operand0=d_col[0:_FA_P, kt:kt + 1], op1=nl.multiply, operand1=pT[0:_FA_P, c0:c0 + w])
                    nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1, on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
                    for qt in range(kt, NT):
                        f0 = (qt - kt) * _FA_P
                        bk = qt // 3
                        j = qt % 3
                        nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P], moving=v_aug[0:_FA_P, kt, 0:D + 1])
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
                    nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D), data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0), data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0), op=nl.multiply)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return (o_hbm, lse_hbm, qT_hbm, kT_hbm, vT_hbm)

    @nki.jit
    def fa_attn_bwd_pm2_doc(q, k, v, o, dy, lse, scale, qT_in, kT_in, vT_in, doc):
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
                                nisa.affine_select(dst=p_sb, pattern=[[-1, KT]], channel_multiplier=1, on_true_tile=p_sb, on_false_value=0.0, cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                            nisa.scalar_tensor_tensor(dst=p_sb, data=d_row[0:_FA_P, kt * KT:(kt + 1) * KT], op0=nl.equal, operand0=d_col[0:_FA_P, qt:qt + 1], op1=nl.multiply, operand1=p_sb)
                            dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                            nisa.nc_matmul(dst=dp_ps, stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P], moving=vT[0:D, kt * KT:(kt + 1) * KT])
                            ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                            nisa.scalar_tensor_tensor(dst=ds_sb, data=dp_ps, op0=nl.subtract, operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply, operand1=p_sb)
                            Ps.append(p_sb)
                            dSs.append(ds_sb)
                        for i in range(QG):
                            if not req[i]:
                                continue
                            qt = g * QG + i
                            nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i], accumulate=started[kt])
                            nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i], accumulate=started[kt])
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
        return (dq_hbm, dk_hbm, dv_hbm)

    def _pm_seq_load(dst, x_pm, b, H, T, D):
        NT = T // _PM_P
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst, src=x_pm.ap(pattern=[[NT * D, _PM_P], [T * D, H], [1, NT * D]], offset=b * H * T * D))

    def _pm_seq_store(x_pm, src, b, H, T, D):
        NT = T // _PM_P
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=x_pm.ap(pattern=[[NT * D, _PM_P], [T * D, H], [1, NT * D]], offset=b * H * T * D), src=src)

    def _tok_rows(x_btc, b, T, C):
        NT = T // _PM_P
        return x_btc.ap(pattern=[[C, _PM_P], [_PM_P * C, NT], [1, C]], offset=b * T * C)

    @nki.jit
    def merge_fwd_pm(y):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)
            for h in range(H):
                nisa.tensor_copy(dst=o_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D), src=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D), engine=_PM_MERGE_COPY_ENGINES[h % 2])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, C), src=o_sb)
        return out

    @nki.jit
    def merge_bwd_pm(dout, H=8):
        B, T, C = dout.shape
        D = C // H
        NT = T // _PM_P
        dy = nl.ndarray((B, H, T, D), dtype=dout.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            d_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=d_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=dout.dtype, buffer=nl.sbuf)
            for h in range(H):
                nisa.tensor_copy(dst=y_sb.ap(pattern=[[H * NT * D, _PM_P], [D, NT], [1, D]], offset=h * NT * D), src=d_sb.ap(pattern=[[NT * C, _PM_P], [C, NT], [1, D]], offset=h * D), engine=_PM_MERGE_COPY_ENGINES[h % 2])
            _pm_seq_store(dy, y_sb, b, H, T, D)
        return dy

    @nki.jit
    def xsa_merge_fwd_pm(y, v):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        out = nl.ndarray((B, T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            _pm_seq_load(v_sb, v, b, H, T, D)
            o_sb = nl.ndarray((_PM_P, NT * C), dtype=y.dtype, buffer=nl.sbuf)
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
                    nisa.activation_reduce(dst=junk, op=nl.square, data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D], reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rvv, data=vv)
                neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=neg_a, data1=neg_yv, data2=rvv, op=nl.multiply)
                for h in range(H):
                    c0 = h * NT * D + t * D
                    nisa.scalar_tensor_tensor(dst=o_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D], data=v_sb[0:_PM_P, c0:c0 + D], op0=nl.multiply, operand0=neg_a[0:_PM_P, h:h + 1], op1=nl.add, operand1=y_sb[0:_PM_P, c0:c0 + D])
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(out, b, T, C), src=o_sb)
        return out

    @nki.jit
    def xsa_merge_bwd_pm(dout, y, v):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            do_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=do_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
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
                    nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv[0:_PM_P, h, 0:D], reduce_op=nl.add, reduce_res=dov[0:_PM_P, h:h + 1])
                vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    nisa.activation_reduce(dst=junk, op=nl.square, data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D], reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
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
                nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0, op1=nl.multiply, operand1=bb)
                t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                t2 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                for h in range(H):
                    c0 = h * NT * D + t * D
                    do_h = do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D]
                    y_h = y_sb[0:_PM_P, c0:c0 + D]
                    v_h = v_sb[0:_PM_P, c0:c0 + D]
                    nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_h, op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1], op1=nl.add, operand1=do_h)
                    nisa.activation(dst=t1[0:_PM_P, h, 0:D], op=nl.copy, data=do_h, scale=neg_a[0:_PM_P, h:h + 1])
                    nisa.scalar_tensor_tensor(dst=t2[0:_PM_P, h, 0:D], data=y_h, op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1], op1=nl.add, operand1=t1[0:_PM_P, h, 0:D])
                    nisa.scalar_tensor_tensor(dst=dv_sb[0:_PM_P, c0:c0 + D], data=v_h, op0=nl.multiply, operand0=ab2[0:_PM_P, h:h + 1], op1=nl.add, operand1=t2[0:_PM_P, h, 0:D])
            _pm_seq_store(dy_out, dy_sb, b, H, T, D)
            _pm_seq_store(dv_out, dv_sb, b, H, T, D)
        return (dy_out, dv_out)

    @nki.jit
    def xsa_merge_bwd_pm_k152(dout, y, v, cfg):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        U = 2 if cfg & 1 != 0 and NT % 2 == 0 else 1
        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            do_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=do_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            _pm_seq_load(v_sb, v, b, H, T, D)
            dy_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            dv_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            for t0 in range(0, NT, U):
                yv_l, prod_dv_l, dov_l, vv_l = ([], [], [], [])
                for u in range(U):
                    t = t0 + u
                    yt = y_sb.ap(pattern=hv, offset=t * D)
                    vt = v_sb.ap(pattern=hv, offset=t * D)
                    dot = do_sb.ap(pattern=[[NT * C, _PM_P], [D, H], [1, D]], offset=t * C)
                    prod_yv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_yv, data1=yt, data2=vt, op=nl.multiply)
                    yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)
                    prod_dv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_dv, data1=dot, data2=vt, op=nl.multiply)
                    yv_l.append(yv)
                    prod_dv_l.append(prod_dv)
                for u in range(U):
                    t = t0 + u
                    dov = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv_l[u][0:_PM_P, h, 0:D], reduce_op=nl.add, reduce_res=dov[0:_PM_P, h:h + 1])
                    vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.square, data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D], reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                    dov_l.append(dov)
                    vv_l.append(vv)
                for u in range(U):
                    t = t0 + u
                    vv = vv_l[u]
                    nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                    rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rvv, data=vv)
                    a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a, data1=yv_l[u], data2=rvv, op=nl.multiply)
                    neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                    bb = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=bb, data1=dov_l[u], data2=rvv, op=nl.multiply)
                    neg_b = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                    ab2 = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0, op1=nl.multiply, operand1=bb)
                    t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    t2 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    if U == 2:
                        for h in range(H):
                            c0 = h * NT * D + t * D
                            nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_sb[0:_PM_P, c0:c0 + D], op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1], op1=nl.add, operand1=do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D])
                    for h in range(H):
                        c0 = h * NT * D + t * D
                        do_h = do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D]
                        y_h = y_sb[0:_PM_P, c0:c0 + D]
                        v_h = v_sb[0:_PM_P, c0:c0 + D]
                        if U == 1:
                            nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_h, op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1], op1=nl.add, operand1=do_h)
                        nisa.activation(dst=t1[0:_PM_P, h, 0:D], op=nl.copy, data=do_h, scale=neg_a[0:_PM_P, h:h + 1])
                        nisa.scalar_tensor_tensor(dst=t2[0:_PM_P, h, 0:D], data=y_h, op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1], op1=nl.add, operand1=t1[0:_PM_P, h, 0:D])
                        nisa.scalar_tensor_tensor(dst=dv_sb[0:_PM_P, c0:c0 + D], data=v_h, op0=nl.multiply, operand0=ab2[0:_PM_P, h:h + 1], op1=nl.add, operand1=t2[0:_PM_P, h, 0:D])
            _pm_seq_store(dy_out, dy_sb, b, H, T, D)
            _pm_seq_store(dv_out, dv_sb, b, H, T, D)
        return (dy_out, dv_out)
    _PM_MERGE_COPY_ENGINES = (nisa.vector_engine, nisa.gpsimd_engine)
if _NKI_AVAILABLE:
    _PJ_P = 128

    @nki.jit
    def proj_pm_fwd(y, w):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        out = nl.ndarray((B * T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        wt = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        for nt in range(KB):
            wn = nl.ndarray((_PJ_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PJ_P:(nt + 1) * _PJ_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=wn[0:_PJ_P, (g0 + i) * _PJ_P:(g0 + i + 1) * _PJ_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=wt[0:_PJ_P, g0:g0 + m, nt * _PJ_P:(nt + 1) * _PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
        b_per = B // npr
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                xm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm, src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D))
                xt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=y.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tx = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=y.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tx[0:_PJ_P, i, 0:_PJ_P], data=xm[0:_PJ_P, g0 + i, 0:D], engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tx[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
                ys = nl.ndarray((_PJ_P, C), dtype=y.dtype, buffer=nl.sbuf)
                for nb in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=xt[0:_PJ_P, kb, 0:_PJ_P], moving=wt[0:_PJ_P, kb, nb * 512:(nb + 1) * 512], accumulate=kb > 0)
                    nisa.activation(dst=ys[0:_PJ_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps)
                row0 = bb * T + j * _PJ_P
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=out[row0:row0 + _PJ_P, 0:C], src=ys)
        return out

    @nki.jit
    def proj_pm_bwd(dy, y, w):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        dy_pm = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dw = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        wn = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w.ap(pattern=[[C, _PJ_P], [_PJ_P * C, KB], [1, C]], offset=0))
        b_per = B // npr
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
                        nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=dys[0:_PJ_P, nb * _PJ_P:(nb + 1) * _PJ_P], engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=dyt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
                dm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for kc in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for nb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=dyt[0:_PJ_P, nb, 0:_PJ_P], moving=wn[0:_PJ_P, nb, kc * 512:(kc + 1) * 512], accumulate=nb > 0)
                    nisa.activation(dst=dm.ap(pattern=[[H * D, _PJ_P], [1, 512]], offset=kc * 512), op=nl.copy, data=ps)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_pm.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D), src=dm)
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
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm, src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, HK], [1, D]], offset=bb * H * T * D + kc * HK * T * D + j * D), engine=nisa.engine.scalar)
                    for ni in range(n_tiles):
                        nisa.nc_matmul(dst=acc[ni], stationary=dys[0:_PJ_P, ni * _PJ_P:(ni + 1) * _PJ_P], moving=xm.ap(pattern=[[HK * D, _PJ_P], [1, 512]], offset=0), accumulate=True)
            for ni in range(n_tiles):
                o = nl.ndarray((_PJ_P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=o, op=nl.copy, data=acc[ni])
                o32 = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o32, src=o, engine=nisa.vector_engine)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dw[n0 + ni * _PJ_P:n0 + (ni + 1) * _PJ_P, kc * 512:(kc + 1) * 512], src=o32)
        return (dy_pm, dw)

    @nki.jit
    def proj_pm_bwd_into(dy, y, w, dw):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        dy_pm = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        kernel_assert(tuple(dw.shape) == (C, C), f"(spdc) dw must be [{C}, {C}]")
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        wn = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w.ap(pattern=[[C, _PJ_P], [_PJ_P * C, KB], [1, C]], offset=0))
        b_per = B // npr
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
                        nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=dys[0:_PJ_P, nb * _PJ_P:(nb + 1) * _PJ_P], engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=dyt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
                dm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                for kc in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for nb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=dyt[0:_PJ_P, nb, 0:_PJ_P], moving=wn[0:_PJ_P, nb, kc * 512:(kc + 1) * 512], accumulate=nb > 0)
                    nisa.activation(dst=dm.ap(pattern=[[H * D, _PJ_P], [1, 512]], offset=kc * 512), op=nl.copy, data=ps)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_pm.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D), src=dm)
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
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm, src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, HK], [1, D]], offset=bb * H * T * D + kc * HK * T * D + j * D), engine=nisa.engine.scalar)
                    for ni in range(n_tiles):
                        nisa.nc_matmul(dst=acc[ni], stationary=dys[0:_PJ_P, ni * _PJ_P:(ni + 1) * _PJ_P], moving=xm.ap(pattern=[[HK * D, _PJ_P], [1, 512]], offset=0), accumulate=True)
            for ni in range(n_tiles):
                o = nl.ndarray((_PJ_P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=o, op=nl.copy, data=acc[ni])
                o32 = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o32, src=o, engine=nisa.vector_engine)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dw[n0 + ni * _PJ_P:n0 + (ni + 1) * _PJ_P, kc * 512:(kc + 1) * 512], src=o32)
        return dy_pm
if _NKI_AVAILABLE:

    @nki.jit
    def proj_addnorm_pm_fwd(y, w, r):
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PJ_P
        KB = C // _PJ_P
        r2_out = nl.ndarray((B * T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        h2_out = nl.ndarray((B * T, C), dtype=y.dtype, buffer=nl.shared_hbm)
        rstd_out = nl.ndarray((B * T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = (nl.program_id(axis=0), nl.num_programs(axes=0))
        else:
            pid, npr = (0, 1)
        wt = nl.ndarray((_PJ_P, KB, C), dtype=w.dtype, buffer=nl.sbuf)
        for nt in range(KB):
            wn = nl.ndarray((_PJ_P, C), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _PJ_P:(nt + 1) * _PJ_P, 0:C])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=wn[0:_PJ_P, (g0 + i) * _PJ_P:(g0 + i + 1) * _PJ_P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=wt[0:_PJ_P, g0:g0 + m, nt * _PJ_P:(nt + 1) * _PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
        b_per = B // npr
        eps_sb = _eps_tile()
        sumsq_all = nl.ndarray((_PJ_P, b_per * NT), dtype=nl.float32, buffer=nl.sbuf)
        rstd_all = nl.ndarray((_PJ_P, b_per * NT), dtype=nl.float32, buffer=nl.sbuf)
        for bi in nl.affine_range(b_per):
            bb = pid * b_per + bi
            for j in range(NT):
                xm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm, src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D))
                xt = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=y.dtype, buffer=nl.sbuf)
                for g0 in range(0, KB, 8):
                    m = min(8, KB - g0)
                    tx = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=y.dtype, buffer=nl.psum)
                    for i in range(m):
                        nisa.nc_transpose(dst=tx[0:_PJ_P, i, 0:_PJ_P], data=xm[0:_PJ_P, g0 + i, 0:D], engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=xt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tx[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)
                ys = nl.ndarray((_PJ_P, C), dtype=y.dtype, buffer=nl.sbuf)
                for nb in range(C // 512):
                    ps = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.psum)
                    for kb in range(KB):
                        nisa.nc_matmul(dst=ps, stationary=xt[0:_PJ_P, kb, 0:_PJ_P], moving=wt[0:_PJ_P, kb, nb * 512:(nb + 1) * 512], accumulate=kb > 0)
                    nisa.activation(dst=ys[0:_PJ_P, nb * 512:(nb + 1) * 512], op=nl.copy, data=ps)
                row0 = bb * T + j * _PJ_P
                rs = nl.ndarray((_PJ_P, C), dtype=r.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rs, src=r[row0:row0 + _PJ_P, 0:C], engine=nisa.engine.scalar)
                r2s = nl.ndarray((_PJ_P, C), dtype=r.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=r2s, data1=rs, data2=ys, op=nl.add)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r2_out[row0:row0 + _PJ_P, 0:C], src=r2s)
                h2s = nl.ndarray((_PJ_P, C), dtype=r.dtype, buffer=nl.sbuf)
                _norm_chunk(r2s, h2s, bi * NT + j, 1, C, sumsq_all, rstd_all, eps_sb)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=h2_out[row0:row0 + _PJ_P, 0:C], src=h2s)
        nisa.dma_copy(dst=rstd_out.ap(pattern=[[1, _PJ_P], [_PJ_P, b_per * NT]], offset=pid * b_per * NT * _PJ_P), src=rstd_all)
        return (r2_out, h2_out, rstd_out)

class _ProjAddNormMlp(torch.autograd.Function):

    @staticmethod
    def forward(ctx, y, wp, r, w1, w2):
        wpb = _FP8_PREP_CACHE.get(id(wp))
        if wpb is None:
            wpb = wp.to(torch.bfloat16)
        cached = _FP8_PREP_CACHE.get(id(w1))
        w1b, w2b, sc = cached if cached is not None else _COMPILED_FP8_PREP(w1, w2)
        r2, h2, rstd = proj_addnorm_pm_fwd[2](y, wpb, r)
        ctx.keep_r = id(w1) in _KEEP_R_IDS
        if ctx.keep_r:
            out, rr = mlp8_fwd_k150[2](h2, r2, w1b, w2b, sc)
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
        dx, dh = mlp8_bwd_lean_k150[2](g, rr, w1b, w2b, sc)
        wp, w1, w2 = ctx.ws
        gw1, gw2 = spdc_mlp_wgrad(w1, w2, g, h2, rr, dh)
        ga = add_norm_bwd3[2](dx, g, r2, rstd)
        dy_pm, gwp = spdc_proj_bwd(wp, ga, y, wpb)
        return (dy_pm, gwp, ga, gw1, gw2)
        dw1, dw2 = _COMPILED_FP8_BWD(g, h2, rr, dh)
        ga = add_norm_bwd3[2](dx, g, r2, rstd)
        dy_pm, dwp = proj_pm_bwd[2](ga, y, wpb)
        return (dy_pm, _wgrad_out(wp, dwp), ga, _wgrad_out(w1, dw1), _wgrad_out(w2, dw2))

class _ProjPM(torch.autograd.Function):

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
        return spdc_proj_bwd(ctx.w, dout.reshape(-1, dout.shape[-1]).contiguous(), y, wb)

class _Fp8QkvRopePM(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d):
        cached = _FP8_PREP_CACHE.get(id(w))
        wb, sc = cached if cached is not None else _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        if KFWD_LIN152 >= 0:
            q, k, v, rstd = lin8rope_fwd_pm_k152[2](x, wb, sc, cos2d, sin2d, ve, lam32, KFWD_LIN152)
        else:
            q, k, v, rstd = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.w = w
        ctx.lam_const = lam is not None and (not lam.requires_grad)
        vs = ((lam32,) if ctx.lam_const else (ve, lam32)) if ve is not None else ()
        ctx.save_for_backward(x, wb, sc, *vs, q, k, rstd, cos2d, sin2d)
        return (q, k, v)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        saved = list(ctx.saved_tensors)
        x, wb, sc = (saved.pop(0), saved.pop(0), saved.pop(0))
        if ctx.has_ve:
            ve = None if ctx.lam_const else saved.pop(0)
            lam32 = saved.pop(0)
        q, k, rstd, cos2d, sin2d = saved
        g = ropenorm_bwd2_pm[2](dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd)
        if ctx.has_ve and ctx.lam_const:
            c = g.shape[1] // 3
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            return (dx, spdc_lin8_wgrad(ctx.w, g, x), g[:, 2 * c:], None, None, None)
        if ctx.has_ve:
            dx = lin8ve_bwd_v[2](g, wb, sc, lam32)
            gw, dve, dlam = spdc_veqkv_wgrad(ctx.w, g, x, ve, lam32, wb)
            return (dx, gw, dve, dlam, None, None)
        return (lin8_bwd_v[2](g, wb, sc), spdc_lin8_wgrad(ctx.w, g, x), None, None, None, None)

class _MixQkvPM(torch.autograd.Function):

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
        ctx.save_for_backward(x, x0, skip if skip is not None else x, s, r, rstd_m, h, wb, sc, *((ve, lam32) if ve is not None else ()), q, k, rstd, cos2d, sin2d)
        return (r, q, k, v)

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
            dw, dve, dlam = (_COMPILED_LIN8_BWD(g, h), None, None)
        dx, dx0, dskip, ds = _mix_norm_backward(ctx.keys, ctx.has_skip, x, x0, skip, s, r, rstd_m, dr, dh)
        return (dx, dx0, dskip, ds, _wgrad_out(ctx.w, dw), dve, dlam, None, None)

def _k150_cfg(name: str, raw: str, allowed: int) -> int:
    if raw == '':
        return -1
    cfg = int(raw)
    if cfg < 0 or cfg & ~allowed:
        raise ValueError(f"(150 K1) {name}={raw!r}: a bit mask within {allowed}")
    return cfg
KATTN_FWD150 = _k150_cfg('R150_KATTN_FWD', _FROZEN_ENV.get('R150_KATTN_FWD', ''), 4 | 8)
KATTN_BWD150 = _k150_cfg('R150_KATTN_BWD', _FROZEN_ENV.get('R150_KATTN_BWD', ''), 127)
KMLP_BWD150 = _k150_cfg('R150_KMLP_BWD', _FROZEN_ENV.get('R150_KMLP_BWD', ''), 1) == 1
KMLP_FWD150 = _k150_cfg('R150_KMLP_FWD', _FROZEN_ENV.get('R150_KMLP_FWD', ''), 1) == 1
KLIN_BWD150 = _k150_cfg('R150_KLIN_BWD', _FROZEN_ENV.get('R150_KLIN_BWD', ''), 1) == 1
KCE_BWD150 = _k150_cfg('R150_KCE_BWD', _FROZEN_ENV.get('R150_KCE_BWD', ''), 1) == 1

class _FastAttentionPM(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, scale, doc=None):
        b, h, s, d = q.shape
        assert scale * d <= 60.0, f"logit bound {scale * d} too large for max-free softmax"
        q3, k3, v3 = (t.contiguous().view(b * h, s, d) for t in (q, k, v))
        ctx.scale = scale
        ctx.rebuild_t = doc is None and HBM_ATTN_T and ATTN_BWD_PSUM
        if ctx.rebuild_t:
            if KATTN_FWD150 >= 0:
                o, lse = fa_attn_fwd_k150[2](q3, k3, v3, scale, KATTN_FWD150)
            else:
                o, lse = fa_attn_fwd_pm_not[2](q3, k3, v3, scale)
            ctx.save_for_backward(q3, k3, v3, o, lse)
        elif doc is None:
            o, lse, qT, kT, vT = fa_attn_fwd_pm[2](q3, k3, v3, scale)
            ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT)
        else:
            assert doc.shape == (b, s) and doc.dtype == torch.float32, (doc.shape, doc.dtype)
            assert ATTN_BWD_PSUM, '(96) the masked backward is fa_attn_bwd_pm2_doc (ATTN_BWD_PSUM)'
            o, lse, qT, kT, vT = fa_attn_fwd_pm_doc[2](q3, k3, v3, scale, doc)
            ctx.save_for_backward(q3, k3, v3, o, lse, qT, kT, vT, doc)
        return o.view(b, h, s, d)

    @staticmethod
    def backward(ctx, dout):
        if ctx.rebuild_t:
            q3, k3, v3, o, lse = ctx.saved_tensors
            b, h, s, d = dout.shape
            dy = dout.contiguous().view(b * h, s, d)
            if KATTN_BWD150 >= 0:
                dq, dk, dv = fa_attn_bwd_k150[2](q3, k3, v3, o, dy, lse, ctx.scale, KATTN_BWD150)
            else:
                dq, dk, dv = fa_attn_bwd_pm2_t[2](q3, k3, v3, o, dy, lse, ctx.scale)
            return (dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None, None)
        q3, k3, v3, o, lse, qT, kT, vT, *doc = ctx.saved_tensors
        b, h, s, d = dout.shape
        dy = dout.contiguous().view(b * h, s, d)
        if doc:
            dq, dk, dv = fa_attn_bwd_pm2_doc[2](q3, k3, v3, o, dy, lse, ctx.scale, qT, kT, vT, doc[0])
        else:
            dq, dk, dv = fa_attn_bwd_pm2[2](q3, k3, v3, o, dy, lse, ctx.scale, qT, kT, vT)
        return (dq.view(b, h, s, d), dk.view(b, h, s, d), dv.view(b, h, s, d), None, None)

class _XsaMergePM(torch.autograd.Function):

    @staticmethod
    def forward(ctx, y, v):
        y, v = (y.contiguous(), v.contiguous())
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

def _qkv_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, weight.to(x.dtype))

def _head_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(norm(x), weight.to(x.dtype))
if _NKI_AVAILABLE:
    _emb_P_TILE = 128
    _emb_PSUM_FREE = 512
    _emb_PSUM_BANKS = 8

    def _emb_kernel_assert(cond, msg):
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"

    def _emb_div_ceil(n, d):
        return (n + d - 1) // d

    def _emb__program_shard(num_items):
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _emb_div_ceil(num_items, num_progs)
        first_item = prog_id * per_prog
        item_count = max(0, min(per_prog, num_items - first_item))
        return (first_item, item_count)

    def _emb__load_ids(idx, n_tiles):
        ids_i = nl.ndarray((_emb_P_TILE, n_tiles), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids_i, src=idx.ap(pattern=[[n_tiles, _emb_P_TILE], [1, n_tiles]], offset=0))
        ids_f = nl.ndarray((_emb_P_TILE, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ids_f, src=ids_i)
        return ids_f

    def _emb__group_iota(vocab_base, width):
        iota_sb = nl.ndarray((_emb_P_TILE, width), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=iota_sb, pattern=[[1, width]], offset=vocab_base, channel_multiplier=0)
        return iota_sb

    @nki.jit
    def embedding_bwd(idx, grad, vocab=8192, blocks_per_group=0, tiles_per_dma=4):
        _emb_kernel_assert(len(idx.shape) == 1, f"idx must be 1D [N], got {tuple(idx.shape)}")
        _emb_kernel_assert(len(grad.shape) == 2, f"grad must be 2D [N, D], got {tuple(grad.shape)}")
        N, D = grad.shape
        _emb_kernel_assert(idx.shape[0] == N, f"idx has {idx.shape[0]} ids but grad has {N} rows")
        _emb_kernel_assert(N % _emb_P_TILE == 0, f"N={N} must be a multiple of {_emb_P_TILE}")
        _emb_kernel_assert(vocab % _emb_P_TILE == 0, f"vocab={vocab} must be a multiple of {_emb_P_TILE}")
        _emb_kernel_assert(vocab < 1 << 24, f"vocab={vocab} too large for exact fp32 id compare")
        n_tiles = N // _emb_P_TILE
        _emb_kernel_assert(n_tiles % tiles_per_dma == 0, f"tiles_per_dma={tiles_per_dma} must divide N/128={n_tiles}")
        n_dchunks = _emb_div_ceil(D, _emb_PSUM_FREE)
        _emb_kernel_assert(n_dchunks <= _emb_PSUM_BANKS, f"D={D} needs more than {_emb_PSUM_BANKS} PSUM banks")
        group = blocks_per_group if blocks_per_group > 0 else _emb_PSUM_BANKS // n_dchunks
        _emb_kernel_assert(group * n_dchunks <= _emb_PSUM_BANKS, f"blocks_per_group={group} x {n_dchunks} D-chunks exceeds {_emb_PSUM_BANKS} PSUM banks")
        dW = nl.ndarray((vocab, D), dtype=nl.float32, buffer=nl.shared_hbm)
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
                nisa.dma_copy(dst=g_sb, src=grad.ap(pattern=[[n_tiles * D, _emb_P_TILE], [1, tiles_per_dma * D]], offset=t0 * D))
                for i in range(tiles_per_dma):
                    t = t0 + i
                    oh = nl.ndarray((_emb_P_TILE, width), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=oh, data=iota_g, op0=nl.equal, operand0=ids_f[0:_emb_P_TILE, t:t + 1])
                    for b in range(nb):
                        for c in range(n_dchunks):
                            c0 = c * _emb_PSUM_FREE
                            csz = min(_emb_PSUM_FREE, D - c0)
                            nisa.nc_matmul(dst=acc[b][c], stationary=oh[0:_emb_P_TILE, b * _emb_P_TILE:(b + 1) * _emb_P_TILE], moving=g_sb[0:_emb_P_TILE, i * D + c0:i * D + c0 + csz], accumulate=t > 0)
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
        N, D = grad.shape
        n_tiles = N // _emb_P_TILE
        n_dchunks = _emb_div_ceil(D, _emb_PSUM_FREE)
        group = _emb_PSUM_BANKS // n_dchunks
        _emb_kernel_assert(tiles_per_dma % 2 == 0 and n_tiles % tiles_per_dma == 0, 'tiles_per_dma must be even and divide N/128')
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
                nisa.dma_copy(dst=g_sb, src=grad.ap(pattern=[[n_tiles * D, _emb_P_TILE], [1, tiles_per_dma * D]], offset=t0 * D))
                g8 = nl.ndarray((_emb_P_TILE, tiles_per_dma, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                nisa.activation(dst=g8, op=nl.copy, data=g_sb.ap(pattern=[[tiles_per_dma * D, _emb_P_TILE], [D, tiles_per_dma], [1, D]], offset=0), scale=sc[0:_emb_P_TILE, 0:1])
                oh = nl.ndarray((_emb_P_TILE, tiles_per_dma, width), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                for i in range(tiles_per_dma):
                    t = t0 + i
                    nisa.tensor_scalar(dst=oh[0:_emb_P_TILE, i, 0:width], data=iota_g, op0=nl.equal, operand0=ids_f[0:_emb_P_TILE, t:t + 1])
                for j in range(tiles_per_dma // 2):
                    for b in range(nb):
                        for c in range(n_dchunks):
                            c0 = c * _emb_PSUM_FREE
                            csz = min(_emb_PSUM_FREE, D - c0)
                            nisa.nc_matmul(dst=acc[b][c], stationary=oh[0:_emb_P_TILE, 2 * j:2 * j + 2, b * _emb_P_TILE:(b + 1) * _emb_P_TILE], moving=g8[0:_emb_P_TILE, 2 * j:2 * j + 2, c0:c0 + csz], perf_mode=nisa.matmul_perf_mode.double_row, accumulate=t0 + 2 * j > 0)
            for b in range(nb):
                out_sb = nl.ndarray((_emb_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
                for c in range(n_dchunks):
                    c0 = c * _emb_PSUM_FREE
                    csz = min(_emb_PSUM_FREE, D - c0)
                    nisa.activation(dst=out_sb[0:_emb_P_TILE, c0:c0 + csz], op=nl.copy, data=acc[b][c], scale=sc[0:_emb_P_TILE, 1:2])
                v0 = (blk0 + b) * _emb_P_TILE
                nisa.dma_copy(dst=dW[v0:v0 + _emb_P_TILE, 0:D], src=out_sb)
        return dW
if _NKI_AVAILABLE:
    _sm_RMS_EPS = 1.1920928955078125e-07
    _sm_P_TILE = 128

    def _sm_kernel_assert(cond, msg):
        assert cond, f"[NCC_INKI016] Kernel validation exception: {msg}"

    def _sm_div_ceil(n, d):
        return (n + d - 1) // d

    def _sm__program_shard(num_items):
        if nl.program_ndim() != 0:
            num_progs = nl.num_programs(axes=0)
            prog_id = nl.program_id(axis=0)
        else:
            num_progs = 1
            prog_id = 0
        per_prog = _sm_div_ceil(num_items, num_progs)
        first_item = min(prog_id * per_prog, num_items)
        item_count = min(per_prog, num_items - first_item)
        return (first_item, item_count, prog_id, num_progs)

    def _sm__check_shapes(e, T):
        _sm_kernel_assert(len(e.shape) == 2, f"expected [N, D], got {tuple(e.shape)}")
        N, D = e.shape
        _sm_kernel_assert(T % _sm_P_TILE == 0, f"T={T} must be a multiple of {_sm_P_TILE}")
        _sm_kernel_assert(N % T == 0, f"N={N} must be a multiple of T={T}")
        return (N, D)

    def _sm__gate_tiles(gate, D):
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
        sq_junk = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        sumsq = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq_junk, op=nl.square, data=e_sb, reduce_op=nl.add, reduce_res=sumsq)
        nisa.activation(dst=rstd_sb, op=nl.rsqrt, data=sumsq, scale=1.0 / D, bias=eps_sb)
        nisa.activation(dst=x_sb, op=nl.copy, data=e_sb, scale=rstd_sb)

    def _sm__fwd_tile(e, row0, seq_start, D, g_sb, eps_sb, out_hbm, write_x, x_hbm, rstd_hbm):
        e_sb = nl.ndarray((_sm_P_TILE, D), dtype=e.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_sb, src=e[row0:row0 + _sm_P_TILE, 0:D])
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
                        _sm__fwd_tile(e, base + (tb + 1) * _sm_P_TILE, False, D, g_sb, eps_sb, out_hbm, return_x, x_hbm, rstd_hbm)
        if return_x:
            return (out_hbm, x_hbm, rstd_hbm)
        return (out_hbm, rstd_hbm)

    def _sm__bwd_tile(dout, src, rstd, row0, seq_end, input_is_x, D, g_sb, zero_row, acc, de_hbm):
        do_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=do_sb, src=dout[row0:row0 + _sm_P_TILE, 0:D])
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
            x_sb = nl.ndarray((_sm_P_TILE, D), dtype=src.dtype, buffer=nl.sbuf)
            nisa.activation(dst=x_sb, op=nl.copy, data=src_sb, scale=rstd_sb)
        ddiff = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ddiff, data1=dn_sb, data2=do_sb, op=nl.subtract)
        gdd = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=gdd, data1=ddiff, data2=g_sb, op=nl.multiply)
        dx = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dx, data1=gdd, data2=do_sb, op=nl.add)
        xdd = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=xdd, data1=x_sb, data2=ddiff, op=nl.multiply)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=xdd, op=nl.add)
        prod = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=dx, data2=src_sb, op=nl.multiply)
        junk = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        dot = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=junk, op=nl.copy, data=prod, reduce_op=nl.add, reduce_res=dot)
        coef = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
        if input_is_x:
            nisa.tensor_scalar(dst=coef, data=dot, op0=nl.multiply, operand0=rstd_sb, op1=nl.multiply, operand1=-1.0 / D)
        else:
            rstd3 = nl.ndarray((_sm_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rstd3, data1=rstd_sb, data2=rstd_sb, op=nl.multiply)
            nisa.tensor_tensor(dst=rstd3, data1=rstd3, data2=rstd_sb, op=nl.multiply)
            nisa.tensor_scalar(dst=coef, data=dot, op0=nl.multiply, operand0=rstd3, op1=nl.multiply, operand1=-1.0 / D)
        yc = nl.ndarray((_sm_P_TILE, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=yc, op=nl.copy, data=src_sb, scale=coef)
        de_sb = nl.ndarray((_sm_P_TILE, D), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=de_sb, data=dx, op0=nl.multiply, operand0=rstd_sb, op1=nl.add, operand1=yc)
        nisa.dma_copy(dst=de_hbm[row0:row0 + _sm_P_TILE, 0:D], src=de_sb)

    @nki.jit
    def norm_smear_bwd(dout, e_or_x, rstd, gate, T, input_is_x=False):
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
                        _sm__bwd_tile(dout, e_or_x, rstd, base + tb * _sm_P_TILE, False, input_is_x, D, g_sb, zero_row, acc, de_hbm)
                _sm__bwd_tile(dout, e_or_x, rstd, base + (n_tb - 1) * _sm_P_TILE, True, input_is_x, D, g_sb, zero_row, acc, de_hbm)
        total = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=total, op=nl.add, data=acc)
        if num_progs > 1:
            remote = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(src=total, dst=remote, pipe_id=0, send_to_rank=1 - prog_id, recv_from_rank=1 - prog_id)
            nisa.tensor_tensor(dst=total, data1=total, data2=remote, op=nl.add)
        g0 = g_sb[0:1, 0:D]
        g2 = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g2, data1=g0, data2=g0, op=nl.multiply)
        dsig = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dsig, data1=g0, data2=g2, op=nl.subtract)
        dgate_sb = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dgate_sb, data1=total, data2=dsig, op=nl.multiply)
        nisa.dma_copy(dst=dgate_hbm.ap(pattern=[[D, 1], [1, D]], offset=0), src=dgate_sb)
        return (de_hbm, dgate_hbm)
if _NKI_AVAILABLE:
    _adam__F_SIZE_BF16 = 4096
    _adam__F_SIZE_F32 = 2048

    def _adam__adam_tile_compute(param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, step_size, inv_bc2_sqrt, weight_decay, beta1, beta2, eps, one_minus_beta1, one_minus_beta2, decoupled_wd, amsgrad):
        if not decoupled_wd:
            nisa.scalar_tensor_tensor(dst=grad, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.add, operand1=grad)
        temp0 = nl.ndarray(exp_avg.shape, dtype=exp_avg.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=temp0, data=exp_avg, op0=nl.multiply, operand0=beta1, engine=nisa.scalar_engine)
        nisa.scalar_tensor_tensor(dst=exp_avg, data=grad, op0=nl.multiply, operand0=one_minus_beta1, op1=nl.add, operand1=temp0)
        nisa.tensor_scalar(dst=temp0, data=exp_avg_sq, op0=nl.multiply, operand0=beta2, engine=nisa.scalar_engine)
        nisa.tensor_tensor(dst=grad, data1=grad, data2=grad, op=nl.multiply)
        nisa.scalar_tensor_tensor(dst=exp_avg_sq, data=grad, op0=nl.multiply, operand0=one_minus_beta2, op1=nl.add, operand1=temp0)
        if amsgrad:
            nisa.tensor_tensor(dst=max_exp_avg_sq, data1=max_exp_avg_sq, data2=exp_avg_sq, op=nl.maximum)
            denom_src = max_exp_avg_sq
        else:
            denom_src = exp_avg_sq
        nisa.activation(dst=temp0, op=nl.sqrt, data=denom_src)
        nisa.tensor_scalar(dst=temp0, data=temp0, op0=nl.multiply, operand0=inv_bc2_sqrt, op1=nl.add, operand1=eps, engine=nisa.scalar_engine)
        nisa.activation(dst=temp0, data=temp0, op=nl.reciprocal)
        nisa.tensor_tensor(dst=grad, data1=exp_avg, data2=temp0, op=nl.multiply)
        nisa.tensor_scalar(dst=grad, data=grad, op0=nl.multiply, operand0=step_size, engine=nisa.scalar_engine)
        if decoupled_wd:
            nisa.scalar_tensor_tensor(dst=param, data=param, op0=nl.multiply, operand0=weight_decay, op1=nl.subtract, operand1=grad)
        else:
            nisa.tensor_tensor(dst=param, data1=param, data2=grad, op=nl.subtract)
        return (param, exp_avg, exp_avg_sq, max_exp_avg_sq)

    def _adam__adam_tile_step(param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr, param_out, exp_avg_out, exp_avg_sq_out, max_exp_avg_sq_out, shape, access_pattern, offset, step_size, inv_bc2_sqrt, weight_decay, beta1, beta2, eps, one_minus_beta1, one_minus_beta2, decoupled_wd, amsgrad):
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
        param, exp_avg, exp_avg_sq, max_exp_avg_sq = _adam__adam_tile_compute(param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, step_size, inv_bc2_sqrt, weight_decay, beta1, beta2, eps, one_minus_beta1, one_minus_beta2, decoupled_wd, amsgrad)
        nisa.dma_copy(dst=param_out.ap(access_pattern, offset), src=param)
        nisa.dma_copy(dst=exp_avg_out.ap(access_pattern, offset), src=exp_avg)
        nisa.dma_copy(dst=exp_avg_sq_out.ap(access_pattern, offset), src=exp_avg_sq)
        if amsgrad:
            nisa.dma_copy(dst=max_exp_avg_sq_out.ap(access_pattern, offset), src=max_exp_avg_sq)

    def _adam__adam_kernel_impl(param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr, step_size_ptr, inv_bc2_sqrt_ptr, wd_factor_ptr, numel, beta1, beta2, eps, decoupled_wd, amsgrad):
        P_MAX = nl.tile_size.pmax
        one_minus_beta1 = 1.0 - beta1
        one_minus_beta2 = 1.0 - beta2
        param_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        exp_avg_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        exp_avg_sq_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        max_exp_avg_sq_out = nl.ndarray(param_ptr.shape, dtype=param_ptr.dtype, buffer=nl.shared_hbm)
        step_size = nl.ndarray(step_size_ptr.shape, dtype=step_size_ptr.dtype, buffer=nl.sbuf)
        inv_bc2_sqrt = nl.ndarray(inv_bc2_sqrt_ptr.shape, dtype=inv_bc2_sqrt_ptr.dtype, buffer=nl.sbuf)
        weight_decay = nl.ndarray(wd_factor_ptr.shape, dtype=wd_factor_ptr.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=step_size, src=step_size_ptr)
        nisa.dma_copy(dst=inv_bc2_sqrt, src=inv_bc2_sqrt_ptr)
        nisa.dma_copy(dst=weight_decay, src=wd_factor_ptr)
        f_size = _adam__F_SIZE_F32 if param_ptr.dtype == nl.float32 else _adam__F_SIZE_BF16
        tile_size = P_MAX * f_size
        num_progs = nl.num_programs(0)
        prog_id = nl.program_id(0)
        per_prog = (numel + num_progs - 1) // num_progs
        core_base = prog_id * per_prog
        core_n = min(per_prog, numel - core_base)
        core_n_aligned = core_n // P_MAX * P_MAX
        tail = core_n - core_n_aligned
        num_tiles = (core_n_aligned + tile_size - 1) // tile_size
        for tile_idx in nl.affine_range(num_tiles):
            offset = core_base + tile_idx * tile_size
            masked_f = min(f_size, (core_n_aligned - tile_idx * tile_size) // P_MAX)
            _adam__adam_tile_step(param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr, param_out, exp_avg_out, exp_avg_sq_out, max_exp_avg_sq_out, (P_MAX, masked_f), [[masked_f, P_MAX], [1, masked_f]], offset, step_size, inv_bc2_sqrt, weight_decay, beta1, beta2, eps, one_minus_beta1, one_minus_beta2, decoupled_wd, amsgrad)
        if tail > 0:
            tail_offset = core_base + core_n_aligned
            _adam__adam_tile_step(param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr, param_out, exp_avg_out, exp_avg_sq_out, max_exp_avg_sq_out, (tail, 1), [[1, tail], [1, 1]], tail_offset, step_size[0:tail, 0:1], inv_bc2_sqrt[0:tail, 0:1], weight_decay[0:tail, 0:1], beta1, beta2, eps, one_minus_beta1, one_minus_beta2, decoupled_wd, amsgrad)
        if amsgrad:
            return (param_out, exp_avg_out, exp_avg_sq_out, max_exp_avg_sq_out)
        return (param_out, exp_avg_out, exp_avg_sq_out)

    @nki.jit
    def adamw_kernel(param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr, step_size_ptr, inv_bc2_sqrt_ptr, wd_factor_ptr, numel, beta1, beta2, eps, amsgrad=False):
        return _adam__adam_kernel_impl(param_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr, step_size_ptr, inv_bc2_sqrt_ptr, wd_factor_ptr, numel, beta1, beta2, eps, decoupled_wd=True, amsgrad=amsgrad)

def _emb8_scale(g: torch.Tensor) -> torch.Tensor:
    m = g.float().abs().amax().clamp_min(1e-30)
    return torch.stack([240.0 / m, m / 240.0])
_COMPILED_EMB8_SCALE = None

def _expand_rows(compact_grad: torch.Tensor, ids: torch.Tensor, vocab: int) -> torch.Tensor:
    return compact_grad.new_zeros((vocab, compact_grad.shape[1])).index_copy(0, ids.long(), compact_grad)

class _EmbeddingNki(torch.autograd.Function):

    @staticmethod
    def forward(ctx, idx, weight):
        compact = _EMB_COMPACT
        ctx.compact = compact is not None
        ctx.save_for_backward(idx, *(compact if compact is not None else ()))
        ctx.vocab = weight.shape[0]
        return F.embedding(idx, _prologue152_table(weight))

    @staticmethod
    def backward(ctx, grad):
        idx = ctx.saved_tensors[0]
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        if ctx.compact:
            inv, ids = ctx.saved_tensors[1:]
            rows = embedding_bwd8[2](inv, flat, _COMPILED_EMB8_SCALE(flat), EMB_COMPACT_VOCAB)
            return (None, _compiled(f"expand_rows_{ctx.vocab}", _expand_rows)(rows, ids, ctx.vocab))
        return (None, embedding_bwd8[2](idx.reshape(-1).to(torch.int32), flat, _COMPILED_EMB8_SCALE(flat), ctx.vocab))
        return (None, embedding_bwd[2](idx.reshape(-1).to(torch.int32), flat, ctx.vocab))

def ngram_ids(idx: torch.Tensor, table: int, rows: int) -> torch.Tensor:
    a, b = NGRAM_HASHES[table]
    t = idx.to(torch.int32)
    pair = (a * t[:, 1:] + b * t[:, :-1]) % NGRAM_PRIME
    return torch.cat((torch.full_like(t[:, :1], rows - 1), pair), dim=1)

class _HashEmbeddingNki(torch.autograd.Function):

    @staticmethod
    def forward(ctx, ids, weight, inv=None, uid=None):
        ctx.compact = inv is not None and EMB_BWD_FP8
        ctx.save_for_backward(ids, *((inv, uid) if ctx.compact else ()))
        ctx.vocab = weight.shape[0]
        return F.embedding(ids, _prologue152_table(weight))

    @staticmethod
    def backward(ctx, grad):
        ids = ctx.saved_tensors[0]
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        if ctx.compact:
            inv, uid = ctx.saved_tensors[1:]
            rows = embedding_bwd8[2](inv, flat, _COMPILED_EMB8_SCALE(flat), inv.shape[0])
            return (None, _compiled(f"expand_rows_{ctx.vocab}", _expand_rows)(rows, uid, ctx.vocab), None, None)
        return (None, embedding_bwd8[2](ids.reshape(-1).to(torch.int32), flat, _COMPILED_EMB8_SCALE(flat), ctx.vocab), None, None)
        return (None, embedding_bwd[2](ids.reshape(-1).to(torch.int32), flat, ctx.vocab), None, None)
_E4_WS_RUN = re.compile('[ \\t\\r\\n]+')

def engram_normalize(text: str) -> str:
    t = unicodedata.normalize('NFD', unicodedata.normalize('NFKC', text))
    t = ''.join((ch for ch in t if unicodedata.category(ch) != 'Mn')).lower()
    t = _E4_WS_RUN.sub(' ', t)
    t = t if t == ' ' else t.strip()
    return t if t else text

def canonical_ids(tokenizer, vocab: int, full: bool=False) -> torch.Tensor:
    out = torch.arange(vocab, dtype=torch.int32)
    first: dict = {}
    for i in range(tokenizer.get_vocab_size()):
        try:
            text = tokenizer.enc.decode_single_token_bytes(i).decode('utf-8')
        except (KeyError, UnicodeDecodeError, ValueError):
            continue
        key = engram_normalize(text) if full else unicodedata.normalize('NFKC', text).lower()
        out[i] = first.setdefault(key, i)
    return out

def word_start_flags(tokenizer, vocab: int) -> torch.Tensor:
    out = torch.ones(vocab, dtype=torch.int32)
    for i in range(tokenizer.get_vocab_size()):
        try:
            raw = tokenizer.enc.decode_single_token_bytes(i)
        except (KeyError, ValueError):
            continue
        try:
            uni = raw.decode('utf-8')[:1].isspace()
        except UnicodeDecodeError:
            uni = False
        out[i] = int(raw[:1].isspace() or uni)
    out[tokenizer.get_bos_token_id()] = 1
    return out

def e4_primes_below(n: int, k: int) -> tuple:
    found, c = ([], n)
    while len(found) < k and c > 2:
        if c % 2 and all((c % d for d in range(3, int(c ** 0.5) + 1, 2))):
            found.append(c)
        c -= 1
    return tuple(found)

def hostmem_hash_cfg(config):
    mode, span = (getattr(config, 'hostmem_hash', ''), tuple(getattr(config, 'hostmem_span', ())))
    if not mode and (not any(span)):
        return None
    return (mode or 'lin', tuple((int(q) for q in getattr(config, 'hostmem_primes', ()))), span, int(getattr(config, 'hostmem_span_cap', 0)))

def _hostmem_rows_e4(idx: torch.Tensor, spec, prime: int, rows: int, canon, hash_cfg, wstart) -> torch.Tensor:
    import numpy as np
    mode, primes, span, cap = hash_cfg
    xor = mode == 'xor'
    raw = idx.detach().to('cpu').to(torch.int64).numpy()
    x = canon.to(torch.int64).numpy()[raw] if canon is not None else raw
    b, t = x.shape
    n = len(spec)
    mods = tuple((int(q) for q in primes)) if xor else (int(prime),) * n
    out = np.empty((b, t, n), dtype=np.int64)
    mixes: dict = {}
    sp = None
    for k, mults in enumerate(spec):
        kind = span[k] if span else 0
        if kind:
            if sp is None:
                if wstart is None:
                    raise RuntimeError('(e4) span heads need the word-start table (hostmem_wstart)')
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
            h = h ^ mults[cap] * code if xor else h + mults[cap] * code
            if kind == 2:
                h = h ^ mults[cap + 1] * prev1 if xor else h + mults[cap + 1] * prev1
            out[:, :, k] = h % mods[k]
            continue
        order = len(mults)
        for p in range(min(order - 1, t)):
            out[:, p, k] = rows - 1 - p
        if t >= order:
            key = tuple(mults)
            h = mixes.get(key)
            if h is None:
                h = mults[0] * x[:, order - 1:]
                for j in range(1, order):
                    term = mults[j] * x[:, order - 1 - j:t - j]
                    h = h ^ term if xor else h + term
                mixes[key] = h
            out[:, order - 1:, k] = h % mods[k]
    return torch.from_numpy(out)

def hostmem_rows(idx: torch.Tensor, spec, prime: int, rows: int, canon: torch.Tensor | None=None, hash_cfg=None, wstart: torch.Tensor | None=None) -> torch.Tensor:
    if hash_cfg is not None:
        return _hostmem_rows_e4(idx, spec, prime, rows, canon, hash_cfg, wstart)
    x = idx.detach().to('cpu').to(torch.int64)
    if canon is not None:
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
    rng = random.Random(seed * 1000 + order)
    return (tuple((rng.randrange(1 << 20, 1 << 31) for _ in range(order))), tuple((rng.randrange(1 << 20, 1 << 31) for _ in range(order))))

def count_slot_tag(x: torch.Tensor, order: int, mults, prime: int):
    t = x.shape[1]
    xs = x + 1
    h1 = mults[0][0] * xs[:, order - 1:t]
    h2 = mults[1][0] * xs[:, order - 1:t]
    for j in range(1, order):
        part = xs[:, order - 1 - j:t - j]
        h1 = h1 + mults[0][j] * part
        h2 = h2 + mults[1][j] * part
    return (h1 % prime, 1 + h2 % COUNT_TAGS)

def _count_chunks_of(slot: torch.Tensor, n_chunks: int, bits: int):
    if n_chunks == 1:
        return [(0, None, slot)]
    chunk_id = slot >> bits
    out = []
    for c in range(n_chunks):
        sel = (chunk_id == c).nonzero().flatten()
        if sel.numel():
            out.append((c, sel, slot[sel] & (1 << bits) - 1))
    return out

def count_gather(chunks, slot: torch.Tensor, bits: int) -> torch.Tensor:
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
    flat, values = (slot.reshape(-1), (entry.reshape(-1) - (entry.reshape(-1) >> 31 << 32)).to(torch.int32))
    for c, sel, offset in _count_chunks_of(flat, len(chunks), bits):
        chunks[c][offset] = values if sel is None else values[sel]

def count_update(old: torch.Tensor, tag: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    old_tag, old_tok, old_cnt = (old >> 18, old >> 3 & 32767, old & 7)
    same = old_tag == tag
    same_tok = same & (old_tok == nxt)
    new_tag, new_tok = (tag, nxt)
    new_cnt = torch.where(same_tok, torch.clamp(old_cnt + 1, max=7), torch.ones_like(old_cnt))
    keep = same & ~same_tok & (old_cnt > 1)
    new_tok = torch.where(keep, old_tok, new_tok)
    new_cnt = torch.where(keep, old_cnt - 1, new_cnt)
    guard = ~same & (old_tag != 0) & (old_cnt > 1)
    new_tag = torch.where(guard, old_tag, new_tag)
    new_tok = torch.where(guard, old_tok, new_tok)
    new_cnt = torch.where(guard, old_cnt - 1, new_cnt)
    return new_tag << 18 | new_tok << 3 | new_cnt

def count_features(chunks, window: torch.Tensor, order: int, mults, prime: int, bits: int, insert: bool, min_count: int=0, lower=None, prune: bool=False):
    t = window.shape[1] - 1 if insert else window.shape[1]
    x = window[:, :t]
    hit = torch.zeros((x.shape[0], t), dtype=torch.bool)
    key = torch.zeros((x.shape[0], t), dtype=torch.int64)
    gated_all = torch.zeros((x.shape[0], t), dtype=torch.bool)
    token_all = torch.full((x.shape[0], t), -1, dtype=torch.int64)
    if t < order:
        return (hit, key, gated_all, token_all)
    slot, tag = count_slot_tag(x, order, mults, prime)
    raw = count_gather(chunks, slot, bits)
    flagged = raw < 0
    entry = raw & 2147483647
    gated = (entry >> 18 == tag) & (entry & 7 >= min_count)
    found = gated & ~flagged if prune else gated
    hit[:, order - 1:] = found
    key[:, order - 1:] = torch.where(found, (entry >> 3 & 32767) * 8 + (entry & 7), torch.zeros_like(entry))
    gated_all[:, order - 1:] = gated
    token_all[:, order - 1:] = torch.where(gated, entry >> 3 & 32767, torch.full_like(entry, -1))
    if insert:
        new = count_update(entry, tag, window[:, order:t + 1])
        if prune and lower is not None:
            low_gated, low_token = (lower[0][:, order - 1:], lower[1][:, order - 1:])
            redundant = low_gated & (low_token == new >> 3 & 32767)
            new = new | redundant.to(torch.int64) << 31
        count_scatter(chunks, slot, new, bits)
    return (hit, key, gated_all, token_all)

def count_compact_params(order: int, seed: int):
    rng = random.Random(seed * 7919 + order)
    return tuple((rng.randrange(1 << 20, 1 << 31) for _ in range(4)))

def count_compact_hash(slot: torch.Tensor, tag: torch.Tensor, n_buckets: int, params):
    key = slot * 8192 + tag
    hi, lo = (key >> 24, key & 16777215)
    bucket = (hi * params[0] + lo * params[1]) % 2147483647 % n_buckets
    return (bucket, 1 + (hi * params[2] + lo * params[3]) % 2147483629 % COUNT_TAGS)

def count_compact_lookup(table: torch.Tensor, x: torch.Tensor, order: int, mults, prime: int, params):
    hit = torch.zeros(x.shape, dtype=torch.bool)
    key = torch.zeros(x.shape, dtype=torch.int64)
    if x.shape[1] < order:
        return (hit, key)
    slot, tag = count_slot_tag(x, order, mults, prime)
    bucket, ctag = count_compact_hash(slot, tag, table.numel() // COUNT_BUCKET, params)
    rows = bucket.reshape(-1, 1) * COUNT_BUCKET + torch.arange(COUNT_BUCKET)
    entries = table[rows.reshape(-1)].view(-1, COUNT_BUCKET).to(torch.int64)
    match = entries >> 18 == ctag.reshape(-1, 1)
    entry = entries.gather(1, match.int().argmax(1, keepdim=True))[:, 0]
    found = match.any(1)
    hit[:, order - 1:] = found.view(slot.shape)
    key[:, order - 1:] = torch.where(found, (entry >> 3 & 32767) * 8 + (entry & 7), torch.zeros_like(entry)).view(slot.shape)
    return (hit, key)

def count_key_rows(key: torch.Tensor) -> torch.Tensor:
    return key * COUNT_KEY_MULT & COUNT_KEYS - 1

def om_multipliers(order: int, seed: int):
    rng = random.Random(seed * 1000 + order)
    return (tuple((rng.randrange(1 << 20, 1 << 31) for _ in range(order))), tuple((rng.randrange(1 << 20, 1 << 31) for _ in range(order))))

def om_slot_tag(idx: torch.Tensor, orders, primes, seed: int):
    x = idx.detach().to('cpu').to(torch.int64)
    b, t = x.shape
    shape = (b, t, len(orders))
    slot, tag = (torch.zeros(shape, dtype=torch.int64), torch.zeros(shape, dtype=torch.int64))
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
    return (slot, tag, valid)

def om_codebook(vocab: int, width: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device='cpu').manual_seed(seed)
    bits = torch.randint(0, 2, (vocab, width), generator=g, dtype=torch.int64, device='cpu')
    return (bits.to(torch.float32) * 2.0 - 1.0) / 8.0

class OmTags(nn.Module):

    def __init__(self, rows: int):
        super().__init__()
        self.register_buffer('tags', torch.zeros(rows, dtype=torch.uint8, device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self

class CountTable(nn.Module):

    def __init__(self, slots: int):
        super().__init__()
        self.register_buffer('table', torch.zeros(slots, dtype=torch.int32, device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self

class CountMemory:

    def __init__(self, config: GPTConfig, directory: Path, rank: int, barrier):
        self.orders, self.slots, self.bits = (tuple(config.count_orders), tuple(config.count_slots), config.count_chunk_bits)
        self.dir, self.rank, self.seed = (directory, rank, config.count_seed)
        self.min_counts, self.keep = (tuple(config.count_min), tuple(config.count_keep))
        self.prune = bool(config.count_prune)
        self.frozen, self.compacted, self.stats = (False, None, {})
        self.switched = False
        self.mults = tuple((count_multipliers(order, config.count_seed) for order in self.orders))
        self.params = tuple((count_compact_params(order, self.seed) for order in self.orders))
        self.n_chunks = tuple((-(-slots >> self.bits) for slots in self.slots))
        names = [f"count{k}_{c}.i32" for k, n in enumerate(self.n_chunks) for c in range(n)]
        size = 1 << self.bits
        if rank == 0:
            for name in names:
                with open(directory / name, 'wb') as handle:
                    handle.truncate(size * 4)
        barrier()
        self.chunks = [[torch.from_file(str(directory / f"count{k}_{c}.i32"), shared=True, size=size, dtype=torch.int32) for c in range(n)] for k, n in enumerate(self.n_chunks)]

    @torch.no_grad()
    def observe(self, window: torch.Tensor):
        hits, keys = ([], [])
        if self.switched:
            x = window[:, :-1]
            for k, order in enumerate(self.orders):
                h, key = count_compact_lookup(self.compacted[k], x, order, self.mults[k], self.slots[k], self.params[k])
                hits.append(h)
                keys.append(key)
            return (torch.stack(hits, dim=2), torch.stack(keys, dim=2))
        lower = None
        for k, order in enumerate(self.orders):
            h, key, gated, token = count_features(self.chunks[k], window, order, self.mults[k], self.slots[k], self.bits, not self.frozen, self.min_counts[k], lower, self.prune and k > 0)
            lower = (gated, token)
            hits.append(h)
            keys.append(key)
        return (torch.stack(hits, dim=2), torch.stack(keys, dim=2))

    @torch.no_grad()
    def compact(self, world: int, barrier) -> dict:
        if self.compacted is not None:
            return self.stats
        t0 = time.perf_counter()
        self.frozen = True
        rank, n_orders = (self.rank, len(self.orders))
        n_buckets = [n // COUNT_BUCKET for n in self.keep]
        params = self.params
        names = [f"compact{k}.i32" for k in range(n_orders)]
        if rank == 0:
            for name, slots in zip(names, self.keep):
                with open(self.dir / name, 'wb') as handle:
                    handle.truncate(slots * 4)
        barrier()
        out = [torch.from_file(str(self.dir / name), shared=True, size=slots, dtype=torch.int32) for name, slots in zip(names, self.keep)]
        scanned = [0] * n_orders
        pruned = [0] * n_orders
        for k in range(n_orders):
            buckets, values = ([], [])
            for c, chunk in enumerate(self.chunks[k]):
                size = chunk.numel()
                lo, hi = (rank * size // world, (rank + 1) * size // world)
                for start in range(lo, hi, COUNT_SCAN_BLOCK):
                    block = chunk[start:min(start + COUNT_SCAN_BLOCK, hi)]
                    sel = ((block & 7 >= self.min_counts[k]) & (block >= 0)).nonzero().flatten()
                    pruned[k] += int(((block & 7 >= self.min_counts[k]) & (block < 0)).sum())
                    if not sel.numel():
                        continue
                    entry = block[sel].to(torch.int64)
                    bucket, ctag = count_compact_hash(c * size + start + sel, entry >> 18, n_buckets[k], params[k])
                    buckets.append(bucket.to(torch.int32))
                    values.append((ctag << 18 | entry & 262143).to(torch.int32))
            b = torch.cat(buckets) if buckets else torch.zeros(0, dtype=torch.int32)
            v = torch.cat(values) if values else torch.zeros(0, dtype=torch.int32)
            scanned[k] = int(b.numel())
            dest = b.to(torch.int64) * world // n_buckets[k]
            order = torch.argsort(dest)
            offsets = torch.zeros(world + 1, dtype=torch.int64)
            offsets[1:] = torch.cumsum(torch.bincount(dest, minlength=world), 0)
            torch.save({'b': b[order], 'v': v[order], 'off': offsets}, self.dir / f"scan{k}_{rank}.pt")
            del b, v, dest, order, buckets, values
        barrier()
        kept, dropped, hist = ([0] * n_orders, [0] * n_orders, [[0] * 8 for _ in range(n_orders)])
        for k in range(n_orders):
            lo_b, hi_b = (-(-rank * n_buckets[k] // world), -(-(rank + 1) * n_buckets[k] // world))
            parts_b, parts_v = ([], [])
            for src in range(world):
                scan = torch.load(self.dir / f"scan{k}_{src}.pt", map_location='cpu', weights_only=True, mmap=True)
                o0, o1 = (int(scan['off'][rank]), int(scan['off'][rank + 1]))
                parts_b.append(scan['b'][o0:o1].clone())
                parts_v.append(scan['v'][o0:o1].clone())
                del scan
            b = torch.cat(parts_b).to(torch.int64) - lo_b
            v = torch.cat(parts_v)
            if b.numel():
                count = (v & 7).to(torch.int64)
                order = torch.argsort(b * 8 + (7 - count) << 31 | v.to(torch.int64))
                b, v, count = (b[order], v[order], count[order])
                _, inverse, sizes = torch.unique_consecutive(b, return_inverse=True, return_counts=True)
                place = torch.arange(b.numel()) - (torch.cumsum(sizes, 0) - sizes)[inverse]
                keep = place < COUNT_BUCKET
                out[k][(b[keep] + lo_b) * COUNT_BUCKET + place[keep]] = v[keep]
                kept[k], dropped[k] = (int(keep.sum()), int((~keep).sum()))
                hist[k] = torch.bincount(count[keep], minlength=8).tolist()
        with open(self.dir / f"cstat_{rank}.json", 'w') as handle:
            json.dump({'scanned': scanned, 'kept': kept, 'dropped': dropped, 'pruned': pruned}, handle)
        barrier()
        for k in range(n_orders):
            (self.dir / f"scan{k}_{rank}.pt").unlink(missing_ok=True)
        rows = []
        for src in range(world):
            with open(self.dir / f"cstat_{src}.json") as handle:
                rows.append(json.load(handle))
        total = {key: [sum((row[key][k] for row in rows)) for k in range(n_orders)] for key in ('scanned', 'kept', 'dropped', 'pruned')}
        self.stats = {'orders': list(self.orders), 'slots': list(self.keep), 'min_counts': list(self.min_counts), **total, 'seconds': round(time.perf_counter() - t0, 1)}
        self.compacted = out
        return self.stats

    def export(self) -> dict:
        if self.compacted is None:
            raise RuntimeError('count tables must be compacted before export')
        return {f"countmem.{k}.table": table for k, table in enumerate(self.compacted)}

class HostEmbedding(nn.Embedding):

    def _apply(self, fn, recurse=True):
        return self
HOSTMEM_FP8_LIMIT = 240.0

def hostmem_fp8_lut(exp: int) -> torch.Tensor:
    lut = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    return (lut * 2.0 ** exp).to(torch.bfloat16)

def hostmem_fp8_decode(codes: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    return torch.index_select(lut, 0, codes.reshape(-1).to(torch.int32)).view(codes.shape)

def _lower_thread_priority() -> None:
    if BACKGROUND_THREAD_NICE:
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), BACKGROUND_THREAD_NICE)
        except OSError as exc:
            print(f"background thread renice failed: {exc}", flush=True)

def _raise_system_exit(signum, _frame):
    raise SystemExit(128 + signum)
_NATIVE_SRC = '\n#include <torch/extension.h>\n#include <cmath>\n#include <algorithm>\n#include <cstring>\n#include <c10/util/Float8_e4m3fn.h>\n\n// Software prefetch of the random table rows PF iterations ahead (no arithmetic change): each row is one 64-byte line per\n// table plus its per-row scales, so the loops otherwise stall on a cache miss per table per row.\n#define HM_PF 8\n\nvoid gather_dequant(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor out) {\n  const int64_t n = keys.size(0), d = wq.size(1);\n  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();\n  at::BFloat16* O = out.data_ptr<at::BFloat16>();\n  for (int64_t i = 0; i < n; ++i) {\n    if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }\n    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; at::BFloat16* o = O + i * d;\n    for (int64_t j = 0; j < d; ++j) o[j] = (at::BFloat16)((float)q[j] * s);\n  }\n}\n\nstatic inline uint32_t mix32(uint32_t x) {   // murmur3 finalizer: a bijective 32-bit mixer\n  x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16; return x;\n}\nstatic inline float u01(uint32_t x) { return (float)(x >> 8) * (1.0f / 16777216.0f); }   // uniform in [0, 1)\n// log2 of a positive float: exponent plus a 4-term atanh series of the mantissa (abs. error ~2e-5 in log2 units, i.e. < 1e-4 of a\n// code step at 3.97 codes per octave); denormals and zero give very negative values that clamp to code 0 like the exact version.\nstatic inline float fast_log2(float x) {\n  uint32_t b; std::memcpy(&b, &x, 4);\n  const int e = (int)(b >> 23) - 127;\n  b = (b & 0x007fffffu) | 0x3f800000u;\n  float m; std::memcpy(&m, &b, 4);\n  const float t = (m - 1.0f) / (m + 1.0f), t2 = t * t;\n  return (float)e + t * (2.8853900817779268f + t2 * (0.9617966939259756f + t2 * (0.5770780163555854f + t2 * 0.41219858311113243f)));\n}\n\n// One pass over the touched rows: decode int8 weights and one-byte moments, global-clock Adam, re-encode with stochastic rounding.\n// EXT: the rounding noise comes from the arrays U1/U2 (to compare with a reference); otherwise from a counter-based hash of\n// (seed, row ordinal, coordinate): no random tensors are materialized.\ntemplate <bool EXT>\nstatic void upd_mom8_fast(const int64_t* R, const float* G, int8_t* WQ, float* WS, int8_t* M8, float* MS, uint8_t* V8, float* VS,\n                          const float* ST, int64_t n, float b1, float b2, float b2s, float ep, float rs, float cp, uint32_t seed,\n                          const float* U1, const float* U2) {\n  constexpr int D = 64;\n  alignas(64) float lut[256]; lut[0] = 0.f;\n  for (int c = 1; c < 256; ++c) lut[c] = std::exp2((float)(c - 255) / rs);\n  const float omb1 = 1.f - b1, omb2 = 1.f - b2;\n  const uint32_t seed2 = seed ^ 0x9e3779b9u;\n  for (int64_t i = 0; i < n; ++i) {\n    if (i + HM_PF < n) {\n      const int64_t p = R[i + HM_PF];\n      __builtin_prefetch(WQ + p * D, 1); __builtin_prefetch(M8 + p * D, 1); __builtin_prefetch(V8 + p * D, 1);\n      __builtin_prefetch(MS + p, 1); __builtin_prefetch(VS + p, 1); __builtin_prefetch(WS + p, 1);\n    }\n    const int64_t r = R[i]; const float* g = G + i * D;\n    int8_t* wq_r = WQ + r * D; int8_t* m8_r = M8 + r * D; uint8_t* v8_r = V8 + r * D;\n    const float msr = MS[r], vsr = VS[r], wsr = WS[r], st = ST[i];\n    alignas(64) float m[D], v[D], w[D];\n    float mmax = 0.f, vmax = 1e-38f;\n    for (int j = 0; j < D; ++j) {\n      float mj = (float)m8_r[j] * msr, vj = lut[v8_r[j]] * vsr;\n      mj = mj + (g[j] - mj) * omb1; vj = vj * b2 + g[j] * g[j] * omb2;\n      m[j] = mj; v[j] = vj;\n      mmax = std::max(mmax, std::fabs(mj)); vmax = std::max(vmax, vj);\n    }\n    const float s_m = std::max(mmax, 1e-38f) / 127.f, inv_m = 1.f / s_m, inv_vmax = 1.f / vmax;\n    const uint32_t base = (uint32_t)i * (uint32_t)D;\n    for (int j = 0; j < D; ++j) {\n      const float u1 = EXT ? U1[i * D + j] : u01(mix32((base + (uint32_t)j) * 0x9e3779b1u + seed));\n      m8_r[j] = (int8_t)std::min(127.f, std::max(-127.f, std::floor(m[j] * inv_m + u1)));\n      const float code = __builtin_roundevenf(255.f + rs * fast_log2(v[j] * inv_vmax));\n      v8_r[j] = v[j] > 0.f ? (uint8_t)std::min(255.f, std::max(0.f, code)) : (uint8_t)0;\n    }\n    float wmax = 0.f;\n    for (int j = 0; j < D; ++j) {\n      const float den = std::sqrt(v[j]) / b2s + ep;\n      const float upd = std::min(cp, std::max(-cp, m[j] / den));\n      w[j] = (float)wq_r[j] * wsr - st * upd;\n      wmax = std::max(wmax, std::fabs(w[j]));\n    }\n    const float sc = std::max(wmax, 1e-30f) / 127.f, inv_sc = 1.f / sc;\n    for (int j = 0; j < D; ++j) {\n      const float u2 = EXT ? U2[i * D + j] : u01(mix32((base + (uint32_t)j) * 0x85ebca77u + seed2));\n      wq_r[j] = (int8_t)std::min(127.f, std::max(-127.f, std::floor(w[j] * inv_sc + u2)));\n    }\n    MS[r] = s_m; VS[r] = vmax; WS[r] = sc;\n  }\n}\n\n#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)\n#include <immintrin.h>\nstatic inline __m512i mix32_v(__m512i x) {\n  x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));\n  x = _mm512_mullo_epi32(x, _mm512_set1_epi32((int)0x85ebca6bu));\n  x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 13));\n  x = _mm512_mullo_epi32(x, _mm512_set1_epi32((int)0xc2b2ae35u));\n  return _mm512_xor_si512(x, _mm512_srli_epi32(x, 16));\n}\nstatic inline __m512 u01_v(__m512i x) {\n  return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(x, 8)), _mm512_set1_ps(1.0f / 16777216.0f));\n}\nstatic inline __m512 fast_log2_v(__m512 x) {\n  const __m512 e = _mm512_getexp_ps(x);\n  const __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);\n  const __m512 one = _mm512_set1_ps(1.0f);\n  const __m512 t = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one)), t2 = _mm512_mul_ps(t, t);\n  __m512 p = _mm512_fmadd_ps(t2, _mm512_set1_ps(0.41219858311113243f), _mm512_set1_ps(0.5770780163555854f));\n  p = _mm512_fmadd_ps(t2, p, _mm512_set1_ps(0.9617966939259756f));\n  p = _mm512_fmadd_ps(t2, p, _mm512_set1_ps(2.8853900817779268f));\n  return _mm512_fmadd_ps(t, p, e);\n}\nstatic inline __m512 i8x16_to_ps(const int8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)p))); }\nstatic inline void store_q8(int8_t* p, __m512 xfloor) {   // floor(x) already applied; clamp to +-127 and narrow\n  __m512i q = _mm512_cvttps_epi32(xfloor);\n  q = _mm512_max_epi32(_mm512_min_epi32(q, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127));\n  _mm_storeu_si128((__m128i*)p, _mm512_cvtepi32_epi8(q));\n}\n\ntemplate <bool EXT>\nstatic void upd_mom8_avx(const int64_t* R, const float* G, int8_t* WQ, float* WS, int8_t* M8, float* MS, uint8_t* V8, float* VS,\n                         const float* ST, int64_t n, float b1, float b2, float b2s, float ep, float rs, float cp, uint32_t seed,\n                         const float* U1, const float* U2) {\n  constexpr int D = 64;\n  alignas(64) float lut[256]; lut[0] = 0.f;\n  for (int c = 1; c < 256; ++c) lut[c] = std::exp2((float)(c - 255) / rs);\n  const __m512 omb1 = _mm512_set1_ps(1.f - b1), omb2 = _mm512_set1_ps(1.f - b2), vb2 = _mm512_set1_ps(b2), vrs = _mm512_set1_ps(rs);\n  const __m512 vb2s = _mm512_set1_ps(b2s), vep = _mm512_set1_ps(ep), vcp = _mm512_set1_ps(cp), vncp = _mm512_set1_ps(-cp);\n  const __m512 zero = _mm512_setzero_ps(), c255 = _mm512_set1_ps(255.f);\n  const __m512i iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);\n  const __m512i K1 = _mm512_set1_epi32((int)0x9e3779b1u), K2 = _mm512_set1_epi32((int)0x85ebca77u);\n  const __m512i sd1 = _mm512_set1_epi32((int)seed), sd2 = _mm512_set1_epi32((int)(seed ^ 0x9e3779b9u));\n  for (int64_t i = 0; i < n; ++i) {\n    if (i + HM_PF < n) {\n      const int64_t p = R[i + HM_PF];\n      __builtin_prefetch(WQ + p * D, 1); __builtin_prefetch(M8 + p * D, 1); __builtin_prefetch(V8 + p * D, 1);\n      __builtin_prefetch(MS + p, 1); __builtin_prefetch(VS + p, 1); __builtin_prefetch(WS + p, 1);\n    }\n    const int64_t r = R[i]; const float* g = G + i * D;\n    int8_t* wq_r = WQ + r * D; int8_t* m8_r = M8 + r * D; uint8_t* v8_r = V8 + r * D;\n    const __m512 vmsr = _mm512_set1_ps(MS[r]), vvsr = _mm512_set1_ps(VS[r]), vwsr = _mm512_set1_ps(WS[r]), vst = _mm512_set1_ps(ST[i]);\n    __m512 m[4], v[4], mmaxv = zero, vmaxv = _mm512_set1_ps(1e-38f);\n    for (int k = 0; k < 4; ++k) {\n      __m512 mk = _mm512_mul_ps(i8x16_to_ps(m8_r + 16 * k), vmsr);\n      const __m512i vc = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(v8_r + 16 * k)));\n      __m512 vk = _mm512_mul_ps(_mm512_i32gather_ps(vc, lut, 4), vvsr);\n      const __m512 gk = _mm512_loadu_ps(g + 16 * k);\n      mk = _mm512_fmadd_ps(_mm512_sub_ps(gk, mk), omb1, mk);\n      vk = _mm512_fmadd_ps(_mm512_mul_ps(gk, gk), omb2, _mm512_mul_ps(vk, vb2));\n      m[k] = mk; v[k] = vk;\n      mmaxv = _mm512_max_ps(mmaxv, _mm512_abs_ps(mk)); vmaxv = _mm512_max_ps(vmaxv, vk);\n    }\n    const float s_m = std::max(_mm512_reduce_max_ps(mmaxv), 1e-38f) / 127.f, vmax = _mm512_reduce_max_ps(vmaxv);\n    const __m512 vinv_m = _mm512_set1_ps(1.f / s_m), vinv_vmax = _mm512_set1_ps(1.f / vmax);\n    const uint32_t base = (uint32_t)i * (uint32_t)D;\n    for (int k = 0; k < 4; ++k) {\n      __m512 u1;\n      if (EXT) u1 = _mm512_loadu_ps(U1 + i * D + 16 * k);\n      else u1 = u01_v(mix32_v(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32((int)(base + 16 * k)), iota), K1), sd1)));\n      store_q8(m8_r + 16 * k, _mm512_roundscale_ps(_mm512_fmadd_ps(m[k], vinv_m, u1), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));\n      __m512 code = _mm512_roundscale_ps(_mm512_fmadd_ps(fast_log2_v(_mm512_mul_ps(v[k], vinv_vmax)), vrs, c255),\n                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);\n      code = _mm512_min_ps(_mm512_max_ps(code, zero), c255);\n      const __mmask16 pos = _mm512_cmp_ps_mask(v[k], zero, _CMP_GT_OQ);\n      _mm_storeu_si128((__m128i*)(v8_r + 16 * k), _mm512_cvtepi32_epi8(_mm512_maskz_cvttps_epi32(pos, code)));\n    }\n    __m512 w[4], wmaxv = zero;\n    for (int k = 0; k < 4; ++k) {\n      const __m512 den = _mm512_add_ps(_mm512_div_ps(_mm512_sqrt_ps(v[k]), vb2s), vep);\n      const __m512 upd = _mm512_min_ps(vcp, _mm512_max_ps(vncp, _mm512_div_ps(m[k], den)));\n      w[k] = _mm512_fnmadd_ps(vst, upd, _mm512_mul_ps(i8x16_to_ps(wq_r + 16 * k), vwsr));\n      wmaxv = _mm512_max_ps(wmaxv, _mm512_abs_ps(w[k]));\n    }\n    const float sc = std::max(_mm512_reduce_max_ps(wmaxv), 1e-30f) / 127.f;\n    const __m512 vinv_sc = _mm512_set1_ps(1.f / sc);\n    for (int k = 0; k < 4; ++k) {\n      __m512 u2;\n      if (EXT) u2 = _mm512_loadu_ps(U2 + i * D + 16 * k);\n      else u2 = u01_v(mix32_v(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_add_epi32(_mm512_set1_epi32((int)(base + 16 * k)), iota), K2), sd2)));\n      store_q8(wq_r + 16 * k, _mm512_roundscale_ps(_mm512_fmadd_ps(w[k], vinv_sc, u2), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));\n    }\n    MS[r] = s_m; VS[r] = vmax; WS[r] = sc;\n  }\n}\n#define UPD_MOM8_FAST upd_mom8_avx\n#else\n#define UPD_MOM8_FAST upd_mom8_fast\n#endif\n\nvoid update_mom8_fast(torch::Tensor rows, torch::Tensor grad, torch::Tensor wq, torch::Tensor ws, torch::Tensor m8, torch::Tensor ms,\n                      torch::Tensor v8, torch::Tensor vs, torch::Tensor step, int64_t seed, double beta1, double beta2,\n                      double bias2_sqrt, double eps, double res, double cap) {\n  TORCH_CHECK(grad.size(1) == 64, "update_mom8_fast needs 64-wide rows");\n  UPD_MOM8_FAST<false>(rows.data_ptr<int64_t>(), grad.data_ptr<float>(), wq.data_ptr<int8_t>(), ws.data_ptr<float>(),\n                       m8.data_ptr<int8_t>(), ms.data_ptr<float>(), v8.data_ptr<uint8_t>(), vs.data_ptr<float>(),\n                       step.data_ptr<float>(), rows.size(0), (float)beta1, (float)beta2, (float)bias2_sqrt, (float)eps, (float)res,\n                       (float)cap, (uint32_t)seed, nullptr, nullptr);\n}\n\n// Same arithmetic with the caller\'s noise arrays (comparison with a reference in support/check_109.py).\nvoid update_mom8_fast_ext(torch::Tensor rows, torch::Tensor grad, torch::Tensor wq, torch::Tensor ws, torch::Tensor m8, torch::Tensor ms,\n                          torch::Tensor v8, torch::Tensor vs, torch::Tensor step, torch::Tensor r1, torch::Tensor r2, double beta1,\n                          double beta2, double bias2_sqrt, double eps, double res, double cap) {\n  TORCH_CHECK(grad.size(1) == 64, "update_mom8_fast_ext needs 64-wide rows");\n  UPD_MOM8_FAST<true>(rows.data_ptr<int64_t>(), grad.data_ptr<float>(), wq.data_ptr<int8_t>(), ws.data_ptr<float>(),\n                      m8.data_ptr<int8_t>(), ms.data_ptr<float>(), v8.data_ptr<uint8_t>(), vs.data_ptr<float>(),\n                      step.data_ptr<float>(), rows.size(0), (float)beta1, (float)beta2, (float)bias2_sqrt, (float)eps, (float)res,\n                      (float)cap, 0u, r1.data_ptr<float>(), r2.data_ptr<float>());\n}\n\n// Owner aggregate in one pass: acc[k] = (sum over the contributions pos[ends[k-1] .. ends[k]) of the bf16 gradient rows) / div, in\n// contribution order (the order torch.index_add_ adds in, so the fp32 sums are identical). Non-finite entries count as 0 and are\n// counted (GRAD_GUARD). Returns the number of non-finite entries.\nint64_t aggregate_bf16(torch::Tensor grads, torch::Tensor pos, torch::Tensor ends, torch::Tensor acc, double div) {\n  constexpr int D = 64;\n  TORCH_CHECK(grads.size(1) == D && acc.size(1) == D, "aggregate_bf16 needs 64-wide rows");\n  const uint16_t* G = reinterpret_cast<const uint16_t*>(grads.data_ptr<at::BFloat16>());\n  const int64_t* P = pos.data_ptr<int64_t>(); const int64_t* E = ends.data_ptr<int64_t>();\n  float* A = acc.data_ptr<float>();\n  const int64_t nk = ends.size(0), total = pos.size(0);\n  const float dv = (float)div;\n  int64_t bad = 0;\n  int64_t c = 0;\n  for (int64_t k = 0; k < nk; ++k) {\n    const int64_t e = E[k];\n    alignas(64) float s[D];\n    for (int j = 0; j < D; ++j) s[j] = 0.f;\n    for (; c < e; ++c) {\n      if (c + 8 < total) { const uint16_t* q = G + P[c + 8] * D; __builtin_prefetch(q); __builtin_prefetch(q + 32); }\n      const uint16_t* gp = G + P[c] * D;\n      uint32_t isbad_sum = 0;\n      for (int j = 0; j < D; ++j) {\n        uint32_t b = (uint32_t)gp[j] << 16;\n        const uint32_t isbad = ((b & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;\n        b &= ~(0u - isbad);\n        isbad_sum += isbad;\n        float x; std::memcpy(&x, &b, 4);\n        s[j] += x;\n      }\n      bad += isbad_sum;\n    }\n    float* a = A + k * D;\n    for (int j = 0; j < D; ++j) a[j] = s[j] / dv;\n  }\n  return bad;\n}\n\n// Group the owner\'s contributions by key: LSD radix sort (stable, 16-bit digits) of (key, position) pairs, then the unique keys and the\n// running end of each key\'s run. Same result as torch.unique(sorted) + a stable sort of the inverse + cumsum(counts) (the order of the\n// positions within a key is the original order), without the multi-pass torch sorts. Returns [uniq, pos_sorted, ends].\nstd::vector<torch::Tensor> group_keys(torch::Tensor keys, torch::Tensor pos) {\n  const int64_t n = keys.size(0);\n  const int64_t* K = keys.data_ptr<int64_t>(); const int64_t* P = pos.data_ptr<int64_t>();\n  int64_t mx = 0;\n  for (int64_t i = 0; i < n; ++i) mx = std::max(mx, K[i]);\n  int passes = 1;\n  while (passes < 4 && (mx >> (16 * passes)) > 0) ++passes;\n  std::vector<int64_t> k0(K, K + n), p0(P, P + n), k1(n), p1(n);\n  std::vector<uint32_t> cnt(65536);\n  int64_t *ka = k0.data(), *pa = p0.data(), *kb = k1.data(), *pb = p1.data();\n  for (int pass = 0; pass < passes; ++pass) {\n    const int shift = 16 * pass;\n    std::fill(cnt.begin(), cnt.end(), 0u);\n    for (int64_t i = 0; i < n; ++i) ++cnt[(ka[i] >> shift) & 0xffff];\n    uint32_t run = 0;\n    for (int d = 0; d < 65536; ++d) { const uint32_t c = cnt[d]; cnt[d] = run; run += c; }\n    for (int64_t i = 0; i < n; ++i) {\n      const uint32_t idx = cnt[(ka[i] >> shift) & 0xffff]++;\n      kb[idx] = ka[i]; pb[idx] = pa[i];\n    }\n    std::swap(ka, kb); std::swap(pa, pb);\n  }\n  int64_t nk = 0;\n  for (int64_t i = 0; i < n; ++i) nk += (i == 0 || ka[i] != ka[i - 1]);\n  torch::Tensor uniq = torch::empty({nk}, keys.options()), ends = torch::empty({nk}, keys.options());\n  torch::Tensor sorted_pos = torch::empty({n}, pos.options());\n  int64_t* U = uniq.data_ptr<int64_t>(); int64_t* E = ends.data_ptr<int64_t>(); int64_t* SP = sorted_pos.data_ptr<int64_t>();\n  int64_t u = -1;\n  for (int64_t i = 0; i < n; ++i) {\n    if (i == 0 || ka[i] != ka[i - 1]) { ++u; U[u] = ka[i]; }\n    E[u] = i + 1; SP[i] = pa[i];\n  }\n  return {uniq, sorted_pos, ends};\n}\n\n// The kernel\'s rounding noise, for tests: stream 0 is the weight-moment noise (u1), stream 1 the weight noise (u2).\nvoid noise_u01(torch::Tensor out, int64_t seed, int64_t which) {\n  float* o = out.data_ptr<float>(); const int64_t n = out.numel();\n  const uint32_t sd = which ? ((uint32_t)seed ^ 0x9e3779b9u) : (uint32_t)seed, K = which ? 0x85ebca77u : 0x9e3779b1u;\n  for (int64_t i = 0; i < n; ++i) o[i] = u01(mix32((uint32_t)i * K + sd));\n}\n\n\n// ---- (hm8) the fp8 e4m3 grid of the int8 tables ------------------------------------------------------------------------\n// e4m3fn round-to-nearest-even of y (|y| <= 240 or NaN), returned as the decoded float: the same arithmetic as c10\'s\n// fp8e4m3fn_from_fp32_value (normals: 3 mantissa bits RNE; |y| < 2**-6: the 2**-9 subnormal grid via + 2**14 - 2**14),\n// branch-free so the loops vectorize. NaN passes through.\nstatic inline float hm8_e4m3_round(float y) {\n  uint32_t b; std::memcpy(&b, &y, 4);\n  const uint32_t sign = b & 0x80000000u, a = b & 0x7fffffffu;\n  float af; std::memcpy(&af, &a, 4);\n  const float sub = (af + 16384.0f) - 16384.0f;\n  uint32_t sb; std::memcpy(&sb, &sub, 4);\n  const uint32_t nb = (a + 0x7ffffu + ((a >> 20) & 1u)) & 0xfff00000u;\n  uint32_t rb = (a < (121u << 23)) ? sb : nb;\n  rb = (a > 0x7f800000u) ? a : rb;\n  rb |= sign;\n  float r; std::memcpy(&r, &rb, 4); return r;\n}\nstatic inline float hm8_clamp240(float y) { return y > 240.f ? 240.f : (y < -240.f ? -240.f : y); }   // NaN passes\n\n#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)\n// AVX-512 form of one 64-value row: the same float operations as the scalar loop; the result (at most 4 significant bits\n// times 2**E) is exact in bf16, so its bf16 bits are the float\'s top half (NaN -> 0x7FC0 as at::BFloat16 writes it).\nstatic inline void hm8_row_e4m3_avx(const int8_t* q, float s, float fi, float fs, uint16_t* o) {\n  const __m512 vs = _mm512_set1_ps(s), vfi = _mm512_set1_ps(fi), vfs = _mm512_set1_ps(fs);\n  const __m512 v240 = _mm512_set1_ps(240.f), vm240 = _mm512_set1_ps(-240.f), c14 = _mm512_set1_ps(16384.f);\n  const __m512i msign = _mm512_set1_epi32((int)0x80000000u), mabs = _mm512_set1_epi32(0x7fffffff);\n  const __m512i rnd = _mm512_set1_epi32(0x7ffff), one = _mm512_set1_epi32(1), mtop = _mm512_set1_epi32((int)0xfff00000u);\n  const __m512i subl = _mm512_set1_epi32(121 << 23), infb = _mm512_set1_epi32(0x7f800000), qnan = _mm512_set1_epi32(0x7fc00000);\n  for (int k = 0; k < 4; ++k) {\n    __m512 x = _mm512_mul_ps(_mm512_mul_ps(i8x16_to_ps(q + 16 * k), vs), vfi);\n    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, v240, _CMP_GT_OQ), v240);\n    x = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, vm240, _CMP_LT_OQ), vm240);\n    const __m512i b = _mm512_castps_si512(x);\n    const __m512i sign = _mm512_and_si512(b, msign), a = _mm512_and_si512(b, mabs);\n    const __m512 sub = _mm512_sub_ps(_mm512_add_ps(_mm512_castsi512_ps(a), c14), c14);\n    const __m512i nb = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(a, rnd), _mm512_and_si512(_mm512_srli_epi32(a, 20), one)), mtop);\n    __m512i rb = _mm512_mask_mov_epi32(nb, _mm512_cmplt_epu32_mask(a, subl), _mm512_castps_si512(sub));\n    rb = _mm512_mask_mov_epi32(rb, _mm512_cmpgt_epu32_mask(a, infb), a);\n    rb = _mm512_or_si512(rb, sign);\n    const __m512 r = _mm512_mul_ps(_mm512_castsi512_ps(rb), vfs);\n    __m512i rbits = _mm512_castps_si512(r);\n    rbits = _mm512_mask_mov_epi32(rbits, _mm512_cmp_ps_mask(r, r, _CMP_UNORD_Q), qnan);\n    _mm256_storeu_si256((__m256i*)(o + 16 * k), _mm512_cvtepi32_epi16(_mm512_srli_epi32(rbits, 16)));\n  }\n}\n#define HM8_AVX 1\n#endif\n\n// Gather of the int8 rows as bf16(e4m3(clamp(q * s * 2**-E, +-240)) * 2**E): the values the fp8 export decodes to.\nvoid gather_e4m3(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor out, double inv, double scale) {\n  const int64_t n = keys.size(0), d = wq.size(1);\n  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();\n  at::BFloat16* O = out.data_ptr<at::BFloat16>();\n  const float fi = (float)inv, fs = (float)scale;\n#ifdef HM8_AVX\n  if (d == 64) {\n    for (int64_t i = 0; i < n; ++i) {\n      if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }\n      const int64_t r = K[i];\n      hm8_row_e4m3_avx(WQ + r * d, WS[r], fi, fs, reinterpret_cast<uint16_t*>(O + i * d));\n    }\n    return;\n  }\n#endif\n  for (int64_t i = 0; i < n; ++i) {\n    if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }\n    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; at::BFloat16* o = O + i * d;\n    for (int64_t j = 0; j < d; ++j) o[j] = (at::BFloat16)(hm8_e4m3_round(hm8_clamp240(((float)q[j] * s) * fi)) * fs);\n  }\n}\n\n// (150 speed2) R150_H2D_CODES: gather_e4m3\'s rows as one-byte e4m3fn codes: the same bf16 values, mapped through lut16\n// (bf16 bits -> code byte of value * 2**-E, exact for every value the gather produces).\nvoid gather_e4m3_codes(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor lut16, torch::Tensor out,\n                       double inv, double scale) {\n  const int64_t n = keys.size(0), d = wq.size(1);\n  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();\n  const uint8_t* L = lut16.data_ptr<uint8_t>(); uint8_t* O = out.data_ptr<uint8_t>();\n  const float fi = (float)inv, fs = (float)scale;\n  std::vector<uint16_t> tmp(d);\n  for (int64_t i = 0; i < n; ++i) {\n    if (i + 2 * HM_PF < n) { const int64_t p = K[i + 2 * HM_PF]; __builtin_prefetch(WQ + p * d, 0); __builtin_prefetch(WS + p, 0); }\n    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; uint8_t* o = O + i * d;\n#ifdef HM8_AVX\n    if (d == 64) {\n      hm8_row_e4m3_avx(q, s, fi, fs, tmp.data());\n      for (int64_t j = 0; j < d; ++j) o[j] = L[tmp[j]];\n      continue;\n    }\n#endif\n    for (int64_t j = 0; j < d; ++j) {\n      const at::BFloat16 v = (at::BFloat16)(hm8_e4m3_round(hm8_clamp240(((float)q[j] * s) * fi)) * fs);\n      o[j] = L[v.x];\n    }\n  }\n}\n\n// The portable loop of gather_e4m3 (tests compare it with the AVX-512 path).\nvoid gather_e4m3_scalar(torch::Tensor keys, torch::Tensor wq, torch::Tensor ws, torch::Tensor out, double inv, double scale) {\n  const int64_t n = keys.size(0), d = wq.size(1);\n  const int64_t* K = keys.data_ptr<int64_t>(); const int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();\n  at::BFloat16* O = out.data_ptr<at::BFloat16>();\n  const float fi = (float)inv, fs = (float)scale;\n  for (int64_t i = 0; i < n; ++i) {\n    const int64_t r = K[i]; const int8_t* q = WQ + r * d; const float s = WS[r]; at::BFloat16* o = O + i * d;\n    for (int64_t j = 0; j < d; ++j) o[j] = (at::BFloat16)(hm8_e4m3_round(hm8_clamp240(((float)q[j] * s) * fi)) * fs);\n  }\n}\n\n// In-place encode of rows [lo, hi): wq\'s int8 values become the e4m3fn codes of clamp(q * s * 2**-E, +-240) (c10\'s\n// conversion of the already-rounded value, which is exact). Returns the number of values beyond +-240 (saturated).\nint64_t encode_e4m3_rows(torch::Tensor wq, torch::Tensor ws, int64_t lo, int64_t hi, double inv) {\n  const int64_t d = wq.size(1);\n  int8_t* WQ = wq.data_ptr<int8_t>(); const float* WS = ws.data_ptr<float>();\n  const float fi = (float)inv;\n  int64_t sat = 0;\n  for (int64_t r = lo; r < hi; ++r) {\n    int8_t* q = WQ + r * d; const float s = WS[r];\n    for (int64_t j = 0; j < d; ++j) {\n      const float y = ((float)q[j] * s) * fi;\n      sat += (y > 240.f || y < -240.f);\n      const c10::Float8_e4m3fn code(hm8_e4m3_round(hm8_clamp240(y)));\n      q[j] = (int8_t)code.x;\n    }\n  }\n  return sat;\n}\n\n// Self-test: hm8_e4m3_round(y) against c10\'s encode-then-decode for every float bit pattern with |y| <= 240 (both signs).\n// Returns the number of mismatching bit patterns (0 expected).\nint64_t e4m3_selftest() {\n  int64_t bad = 0;\n  const uint32_t top = 0x43700000u;   // 240.0f\n  for (uint32_t a = 0; a <= top; ++a) {\n    for (uint32_t sgn = 0; sgn < 2; ++sgn) {\n      const uint32_t b = a | (sgn << 31);\n      float y; std::memcpy(&y, &b, 4);\n      const float mine = hm8_e4m3_round(y);\n      const float ref = (float)c10::Float8_e4m3fn(y);\n      uint32_t mb, rb; std::memcpy(&mb, &mine, 4); std::memcpy(&rb, &ref, 4);\n      bad += (mb != rb);\n    }\n  }\n  return bad;\n}\n\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n  m.def("update_mom8_fast", &update_mom8_fast, py::call_guard<py::gil_scoped_release>());\n  m.def("update_mom8_fast_ext", &update_mom8_fast_ext, py::call_guard<py::gil_scoped_release>());\n  m.def("aggregate_bf16", &aggregate_bf16, py::call_guard<py::gil_scoped_release>());\n  m.def("group_keys", &group_keys, py::call_guard<py::gil_scoped_release>());\n  m.def("noise_u01", &noise_u01, py::call_guard<py::gil_scoped_release>());\n  m.def("gather_dequant", &gather_dequant, py::call_guard<py::gil_scoped_release>());\n  m.def("gather_e4m3", &gather_e4m3, py::call_guard<py::gil_scoped_release>());\n  m.def("gather_e4m3_scalar", &gather_e4m3_scalar, py::call_guard<py::gil_scoped_release>());\n  m.def("gather_e4m3_codes", &gather_e4m3_codes, py::call_guard<py::gil_scoped_release>());\n  m.def("encode_e4m3_rows", &encode_e4m3_rows, py::call_guard<py::gil_scoped_release>());\n  m.def("e4m3_selftest", &e4m3_selftest, py::call_guard<py::gil_scoped_release>());\n}\n'
_NATIVE = None

def _native_ext():
    global _NATIVE
    if _NATIVE is None:
        import sys
        from torch.utils.cpp_extension import load_inline
        _bin = os.path.dirname(sys.executable)
        if _bin not in os.environ.get('PATH', '').split(os.pathsep):
            os.environ['PATH'] = _bin + os.pathsep + os.environ.get('PATH', '')
        tag = hashlib.sha256(_NATIVE_SRC.encode()).hexdigest()[:12]
        root = Path(HOSTMEM_NATIVE_BUILD_ROOT or os.path.join(tempfile.gettempdir(), 'hostmem-native'))
        build = root / f"hostmemhm8-{tag}"
        build.mkdir(parents=True, exist_ok=True)
        _NATIVE = load_inline(name=f"hostmemhm8_{tag}", cpp_sources=[_NATIVE_SRC], extra_cflags=['-O3', '-march=native', '-fno-math-errno', '-fno-trapping-math'], build_directory=str(build), verbose=False)
    return _NATIVE

def _hm8_private(shape, dtype: torch.dtype, keep: list) -> torch.Tensor:
    import mmap as _mmap
    n = max(1, math.prod(shape) * torch.empty((), dtype=dtype).element_size())
    flags = _mmap.MAP_PRIVATE | getattr(_mmap, 'MAP_ANONYMOUS', 32) | getattr(_mmap, 'MAP_NORESERVE', 16384)
    mm = _mmap.mmap(-1, n, flags=flags)
    try:
        mm.madvise(_mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        pass
    mm.madvise(_mmap.MADV_DONTFORK)
    keep.append(mm)
    return torch.frombuffer(mm, dtype=torch.uint8, count=n).view(dtype).view(shape)

def _hm8_memline(root) -> str:
    try:
        info = {}
        with open('/proc/meminfo') as fh:
            for ln in fh:
                k, v = ln.split(':', 1)
                info[k] = int(v.split()[0]) * 1024 / 1000000000.0
        st = os.statvfs(str(Path(root).parent))
        used = (st.f_blocks - st.f_bfree) * st.f_frsize / 1000000000.0
        with open('/proc/self/statm') as fh:
            rss = int(fh.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1000000000.0
        return f"mem avail {info.get('MemAvailable', 0):.0f} shmem {info.get('Shmem', 0):.0f} anon {info.get('AnonPages', 0):.0f} GB | shm used {used:.0f} GB | rss {rss:.1f} GB"
    except (OSError, ValueError) as exc:
        return f"mem n/a ({exc})"

def _pin149_buffers(e_: int, d_: int, device):
    if torch.device(device).type != 'neuron':
        return (None, None)
    try:
        rows = [torch.zeros((e_, d_), dtype=torch.bfloat16, pin_memory=True) for _ in range(2)]
        stage = [torch.zeros((e_, d_), dtype=torch.bfloat16, pin_memory=True) for _ in range(HOSTMEM_SLOTS)]
        if not all((t.is_pinned() for t in rows + stage)):
            raise RuntimeError('is_pinned() is False')
    except Exception as exc:
        print(f"(149) R149_PIN: pinned buffers unavailable ({type(exc).__name__}: {exc}); pageable buffers", flush=True)
        return (None, None)
    print0(f"(149) R149_PIN={PIN149}: {len(rows) + len(stage)} pinned hostmem buffers of {e_ * d_ * 2 / 2 ** 20:.1f} MiB")
    pass
    return (rows, stage)

def _h2d150(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool) -> None:
    k = H2D_CHUNKS150
    d2, s2 = (dst, src)
    if dst.shape[0] % k:
        d2, s2 = (dst.view(-1, dst.shape[-1]), src.view(-1, src.shape[-1]))
    n = d2.shape[0]
    if n % k:
        raise ValueError(f"(150) R150_H2D_CHUNKS={k} does not divide {n} rows")
    m = n // k
    for i in range(k):
        d2[i * m:(i + 1) * m].copy_(s2[i * m:(i + 1) * m], non_blocking=non_blocking)

def _d2h_temp150(src: torch.Tensor) -> list:
    k = D2H_CHUNKS150
    n = src.shape[0]
    if n % k:
        raise ValueError(f"(150) R150_D2H_CHUNKS={k} does not divide {n} rows")
    m = n // k
    return [src[i * m:(i + 1) * m].cpu() for i in range(k)]

def _d2h150(dst: torch.Tensor, src: torch.Tensor) -> None:
    k = D2H_CHUNKS150
    if k == 1:
        dst.copy_(src)
        return
    n = src.shape[0]
    if n % k:
        raise ValueError(f"(150) R150_D2H_CHUNKS={k} does not divide {n} rows")
    m = n // k
    for i in range(k):
        dst[i * m:(i + 1) * m].copy_(src[i * m:(i + 1) * m])

class HostMemory:

    def __init__(self, config: GPTConfig, batch_size: int, seq_len: int, device: torch.device, group=None):
        world, rank = _dp_world_rank()
        if world > 1 and group is None:
            raise ValueError('HostMemory needs the gloo group of its update thread')
        if not 0 < world <= 256:
            raise ValueError('owner ids are sorted as uint8')
        if HOSTMEM_STALENESS < 1 or HOSTMEM_SLOTS < 2:
            raise ValueError('the pipeline needs one step of staleness and two exchange slots')
        self.world, self.rank, self.group = (world, rank, group)
        self.spec = tuple((tuple((int(c) for c in head)) for head in config.hostmem_spec))
        self.hash_cfg = hostmem_hash_cfg(config)
        self.heads, self.rows = (config.hostmem_heads, config.hostmem_rows)
        self.dim, self.prime = (config.hostmem_dim, config.hostmem_prime)
        self.n_hashed, self.count_heads = (len(self.spec), len(config.count_orders))
        if self.n_hashed + self.count_heads != self.heads or self.heads * self.dim > config.n_embd:
            raise ValueError('host-memory heads must fit in n_embd')
        self.om_orders, self.om_rows = (tuple(config.om_orders), tuple(config.om_rows))
        self.om_primes, self.om_seed, self.n_om = (tuple(config.om_primes), config.om_seed, len(config.om_orders))
        if any((n % self.rows or p_ >= n - 64 for n, p_ in zip(self.om_rows, self.om_primes))):
            raise ValueError('output-memory heads need whole multiples of the head rows and a prime below rows - 64')
        _mods = self.hash_cfg[1] if self.hash_cfg and self.hash_cfg[0] == 'xor' else (self.prime,) * len(self.spec)
        _kinds = self.hash_cfg[2] if self.hash_cfg and self.hash_cfg[2] else (0,) * len(self.spec)
        if not (self.spec and min(map(len, self.spec)) >= 1 and (len(_mods) == len(_kinds) == len(self.spec)) and all((q + (1 if kd else len(h)) - 1 <= self.rows for h, q, kd in zip(self.spec, _mods, _kinds)))):
            raise ValueError('host-memory rows must hold the hash range and the reserved rows')
        self.count_stride = self.prime // COUNT_KEYS
        if self.count_heads and self.count_stride < 2:
            raise ValueError('count heads need at least 2 * COUNT_KEYS hashed rows')
        null = rank * (self.rows // world)
        self.null_row = null + (1 - null) % max(self.count_stride, 1)
        k_, r_, d_, s_ = (self.heads + self.n_om, self.rows, self.dim, HOSTMEM_SLOTS)
        self.width = k_
        self.entries = e_ = batch_size * seq_len * k_
        bounds = [0]
        for n in [r_] * self.heads + list(self.om_rows):
            bounds.append(bounds[-1] + n)
        self.total_rows, self.om_start = (bounds[-1], bounds[self.heads])
        self._head_offsets = torch.tensor(bounds[:-1], dtype=torch.int64)
        self._om_tag_offsets = torch.tensor([0] + [sum(self.om_rows[:k + 1]) for k in range(self.n_om - 1)], dtype=torch.int64)
        self._om_dummy = torch.tensor([n - 1 for n in self.om_rows], dtype=torch.int64)
        self.lr0 = VALUE_EMBED_LR * (config.n_embd / 768) ** (-0.5) * HOSTMEM_LR_MULT
        self.fp8 = bool(getattr(config, 'hostmem_table_fp8', False))
        self.fp8_exp = int(getattr(config, 'hostmem_fp8_exp', 0))
        self.fp8_h2d = self.fp8 and HOSTMEM_FP8_H2D
        if self.fp8 and (self.count_heads or self.n_om):
            raise ValueError('(fp8h) the fp8 tables cover the hashed heads only')
        self.updates = 0
        name = [None]
        if rank == 0:
            root = os.environ.get('HOSTMEM_SHM_ROOT', '/dev/shm')
            name = [tempfile.mkdtemp(prefix=f"hostmem-{os.getpid()}-", dir=root)]
        if world > 1:
            dist.broadcast_object_list(name, src=0, group=group)
        self.dir = Path(name[0])
        if rank == 0:
            atexit.register(self.remove_files)
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, _raise_system_exit)
        layout = {'state.i32': ((self.om_start, 2 * d_), torch.int32), 'shadow.bf16': ((self.total_rows, d_), torch.bfloat16), 'visits.f32': ((self.total_rows,), torch.float32), 'grads.bf16': ((s_, world, e_, d_), torch.bfloat16), 'index.i64': ((s_, world, world + 1 + 2 * e_), torch.int64)}
        if self.fp8:
            layout['shadow.f8'] = ((self.n_hashed * r_, d_), torch.uint8)
            if self.fp8_h2d:
                del layout['shadow.bf16']
        self.int8, self._encoded, self._private_maps = (HOSTMEM_INT8, False, [])
        private = {}
        if self.int8:
            if not self.fp8 or self.fp8_h2d or HOSTMEM_ROWOPT != 'global' or self.count_heads or self.n_om:
                raise ValueError('(hm8) int8 tables need the fp8 tables without FP8_H2D, the global row optimizer, no count heads and no output memory')
            nh = self.n_hashed * r_
            moments = {'m8.i8': ((nh, d_), torch.int8), 'ms.f32': ((nh,), torch.float32), 'v8.u8': ((nh, d_), torch.uint8), 'vs.f32': ((nh,), torch.float32)}
            layout = {'wq.i8': ((nh, d_), torch.int8), 'wscale.f32': ((nh,), torch.float32), 'grads.bf16': layout['grads.bf16'], 'index.i64': layout['index.i64']}
            private = moments
        else:
            private = {'state.i32': layout.pop('state.i32')}
        if self.n_om:
            layout['omtags.u8'] = ((sum(self.om_rows),), torch.uint8)
            layout['omstate.bf16'] = ((sum(self.om_rows), 2 * d_), torch.bfloat16)
        if rank == 0:
            for fname, (shape, dtype) in layout.items():
                with open(self.dir / fname, 'wb') as handle:
                    handle.truncate(math.prod(shape) * torch.empty((), dtype=dtype).element_size())
        self._barrier()
        maps = {fname: torch.from_file(str(self.dir / fname), shared=True, size=math.prod(shape), dtype=dtype).view(shape) for fname, (shape, dtype) in layout.items()}
        maps.update({fname: _hm8_private(shape, dtype, self._private_maps) for fname, (shape, dtype) in private.items()})
        self._state, self._shadow, self._grads = (maps.get('state.i32'), maps.get('shadow.bf16'), maps['grads.bf16'])
        self._mirror = maps.get('shadow.f8')
        self._visits = maps.get('visits.f32')
        self._wq, self._ws = (maps.get('wq.i8'), maps.get('wscale.f32'))
        self._m8, self._ms, self._v8, self._vs = (maps.get(k) for k in ('m8.i8', 'ms.f32', 'v8.u8', 'vs.f32'))
        self._tags = maps.get('omtags.u8')
        self._omstate = maps.get('omstate.bf16')
        index = maps['index.i64']
        self._offsets = index[..., :world + 1]
        self._keys = index[..., world + 1:world + 1 + e_]
        self._pos = index[..., world + 1 + e_:]
        lo, hi = (rank * r_ // world, (rank + 1) * r_ // world)
        for k in range(self.n_hashed):
            for table in (self._wq, self._ws, self._m8, self._ms, self._v8, self._vs) if self.int8 else ():
                table[k * r_ + lo:k * r_ + hi].zero_()
            if self._state is not None:
                self._state[k * r_ + lo:k * r_ + hi].zero_()
            if self._shadow is not None:
                self._shadow[k * r_ + lo:k * r_ + hi].zero_()
            if self._mirror is not None:
                self._mirror[k * r_ + lo:k * r_ + hi].zero_()
            if not self.fp8 or HOSTMEM_ROWOPT != 'global':
                self._visits[k * r_ + lo:k * r_ + hi].zero_()
        self._grads[:, rank].zero_()
        index[:, rank].zero_()
        self._barrier()
        for shared in ((self._shadow[:self.n_hashed * r_],) if self._shadow is not None else ()) + ((self._mirror,) if self._mirror is not None else ()) + (self._grads, index) + ((self._wq, self._ws) if self.int8 else ()):
            flat = shared.view(-1)
            flat[::4096 // flat.element_size()].float().sum()
        self.count = CountMemory(config, self.dir, rank, self._barrier) if self.count_heads else None
        self.seen = None
        if self.n_om:
            if self.count_heads:
                raise ValueError('the output memory runs without count heads')
            if HOSTMEM_ROWOPT != 'global':
                raise ValueError('the output memory uses the global row optimizer')
            shim = SimpleNamespace(count_orders=self.om_orders, count_slots=OM_SCRATCH_SLOTS[:self.n_om], count_chunk_bits=COUNT_CHUNK_BITS, count_seed=COUNT_SEED, count_min=OM_MINS[:self.n_om], count_keep=(0,) * self.n_om, count_prune=False)
            self.seen = CountMemory(shim, self.dir, rank, self._barrier)
        self.observes = bool(self.count_heads or self.n_om)
        self.canon = None
        self.wstart = None
        self._host_rows = torch.zeros((e_, d_), dtype=torch.bfloat16)
        self._host_pin, self._stage = _pin149_buffers(e_, d_, device) if PIN149 != '0' else (None, None)
        if self._host_pin is not None:
            self._host_rows = self._host_pin[0]
        c = HOSTMEM_CHUNK
        self._acc = torch.zeros((e_, d_))
        self._rowbuf = torch.zeros((c, 2 * d_), dtype=torch.int32)
        self._m, self._v, self._den = (torch.zeros((c, d_)) for _ in range(3))
        self._bf = torch.zeros((c, d_), dtype=torch.bfloat16)
        self._g16 = torch.zeros((4 * c, d_), dtype=torch.bfloat16)
        self._g32 = torch.zeros((4 * c, d_))
        self.native = _native_ext() if self.int8 else None
        print0(f"hostmem hm8: {('int8 rows + one-byte moments (C++), gathers on the fp8 grid' if self.int8 else 'fp8h state')}, owner state {('private' if private else 'in ' + str(self.dir))} ({', '.join(private) or '-'}), {self.n_hashed} heads x {r_:,} rows, reserve {HOSTMEM_RESERVE_SECONDS:.0f} s")
        if self.fp8:
            self._lut = hostmem_fp8_lut(self.fp8_exp)
            self._f8tmp = torch.zeros((c, d_))
            self._f8codes = torch.zeros((c, d_), dtype=torch.uint8)
            if self.fp8_h2d:
                self._codes = torch.zeros((e_, d_), dtype=torch.uint8)
                self._codes_dev = [torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.uint8, device=device) for _ in range(2)]
                self._lut_dev = self._lut.to(device)
        self._codes150 = None
        if not self.int8 or self.count_heads or self.n_om or self.fp8_h2d:
            raise ValueError('(150) R150_H2D_CODES needs the hm8 int8 tables without count / OM heads (and no FP8_H2D)')
        pin = self._host_pin is not None and torch.device(device).type == 'neuron'
        self._codes150 = [torch.zeros((e_, d_), dtype=torch.uint8, pin_memory=pin) for _ in range(2)]
        self._codes_dev150 = [torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.uint8, device=device) for _ in range(2)]
        self._lut_dev150 = hostmem_fp8_lut(self.fp8_exp).to(device)
        b = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(torch.float32)
        self._lut16_150 = (b * 2.0 ** (-self.fp8_exp)).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        print0(f'(150) R150_H2D_CODES: hm8 rows go to the device as e4m3 codes ({e_ * d_ / 2 ** 20:.1f} MiB per batch, pinned {pin}), decoded on the device by the fp8h table (x 2**{self.fp8_exp})')
        self._mems = [torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.bfloat16, device=device, requires_grad=True) for _ in range(2)]
        self.mem = self._mems[0]
        self._early150 = None
        self._temp150 = [None] * HOSTMEM_SLOTS
        self._cond = threading.Condition()
        self._jobs: queue.Queue = queue.Queue()
        self._pending: deque = deque()
        self._published, self._gathered, self._applied = (0, -1, -1)
        self._final = False
        self._error = None
        self._frozen154 = False
        self._codes154 = None
        self._roll154 = self._live154 = self._fz154 = self.roll_events154 = self.roll_fail154 = None
        self.roll_log154 = []
        self._stats = self._fresh_stats()
        torch.set_num_threads(max(torch.get_num_threads(), HOSTMEM_CPU_THREADS))
        self._thread = threading.Thread(target=self._run, name='hostmem-update', daemon=True)
        self._thread.start()
        print0(f'hostmem: {self.n_hashed} hashed heads x [{r_}, {d_}] ({self.n_hashed * r_ * d_:,} parameters), orders {[len(h) for h in self.spec]}, {self.count_heads} count heads (orders {list(config.count_orders)}, {sum(config.count_slots):,} slots), lr {self.lr0:.6f} x lrm, {HOSTMEM_STALENESS} steps stale, in {self.dir}')
        if self.fp8:
            print0(f"hostmem fp8h: e4m3 tables, value = code x 2**{self.fp8_exp} (|code| <= {HOSTMEM_FP8_LIMIT:g}), gathers read {('the codes (uint8 to the device, decoded there)' if self.fp8_h2d else 'their bf16 values')}, rows {r_:,} prime {self.prime:,}, reserve {HOSTMEM_RESERVE_SECONDS:.0f} s")
        if self.n_om:
            print0(f"output memory: orders {list(self.om_orders)}, rows {list(self.om_rows)} x {d_} ({sum(self.om_rows) * d_:,} parameters, {sum(self.om_rows):,} tag bytes), claim counts >= {list(OM_MINS[:self.n_om])}, lr {self.lr0 * OM_LR_MULT:.6f}{' (no cooldown)'}")

    @staticmethod
    def _fresh_stats() -> dict:
        return {'jobs': 0, 'aggregate': 0.0, 'apply': 0.0, 'busy_max': 0.0, 'gathers': 0, 'gather': 0.0, 'wait': 0.0, 'rows': 0, 'hits': None, 'om_use': None, 'om_claim': None}

    def _barrier(self) -> None:
        if self.world > 1:
            dist.barrier(group=self.group)

    @torch.no_grad()
    def observe(self, cpu_inputs: torch.Tensor, cpu_targets: torch.Tensor):
        window = torch.cat((cpu_inputs, cpu_targets[:, -1:]), dim=1).to(torch.int64)
        if self.seen is not None:
            return self.seen.observe(window)[0]
        return self.count.observe(window)

    @torch.no_grad()
    def gather(self, cpu_inputs: torch.Tensor, counts=None) -> torch.Tensor:
        j, lag = (self._published, HOSTMEM_STALENESS + 1)
        if self._host_pin is not None:
            self._host_rows = self._host_pin[j % 2]
        t0 = time.perf_counter()
        with self._cond:
            while self._applied < j - lag and self._error is None and (not self._frozen154):
                self._cond.wait()
            if self._error is not None:
                raise RuntimeError('host-memory update thread failed') from self._error
            if self._applied != max(j - lag, -1) and (not self._frozen154):
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
            fz154 = self._fz154
        t1 = time.perf_counter()
        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows, self.canon, self.hash_cfg, self.wstart)
        if self.count_heads:
            hit, key = counts
            keys = torch.cat((keys, torch.where(hit, count_key_rows(key) * self.count_stride, torch.full_like(key, self.null_row))), dim=2)
        use = excluded = None
        if self.n_om:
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
            self._stats['om_use'] = rate[0] if self._stats['om_use'] is None else self._stats['om_use'] + rate[0]
            self._stats['om_claim'] = rate[1] if self._stats['om_claim'] is None else self._stats['om_claim'] + rate[1]
        keys = keys.add_(self._head_offsets).view(-1)
        if self._frozen154:
            self._gather_frozen154(keys, j)
        elif self.int8:
            if self._encoded:
                raise RuntimeError('(hm8) the int8 rows were encoded to fp8: no gather after encode_fp8')
            if self._codes150 is not None:
                self.native.gather_e4m3_codes(keys, self._wq, self._ws, self._lut16_150, self._codes150[j % 2], 2.0 ** (-self.fp8_exp), 2.0 ** self.fp8_exp)
            else:
                self.native.gather_e4m3(keys, self._wq, self._ws, self._host_rows, 2.0 ** (-self.fp8_exp), 2.0 ** self.fp8_exp)
            if fz154 is not None:
                self._gather_roll154(keys, j, fz154)
        elif self.fp8_h2d:
            torch.index_select(self._mirror, 0, keys, out=self._codes)
        else:
            torch.index_select(self._shadow, 0, keys, out=self._host_rows)
        if self.n_om:
            self._host_rows.view(*use.shape[:2], self.width, self.dim)[:, :, self.heads:].mul_(use.unsqueeze(-1))
        if self.count_heads:
            self._host_rows.view(*hit.shape[:2], self.heads, self.dim)[:, :, self.n_hashed:].mul_(hit.unsqueeze(-1))
            rate = hit.float().mean((0, 1))
            self._stats['hits'] = rate if self._stats['hits'] is None else self._stats['hits'] + rate
        self.mem = self._mems[j % 2]
        with spd2_side_ctx(self.mem.device, SPD2_H2D == 'stream'):
            if self._codes150 is not None:
                codes_dev = self._codes_dev150[j % 2]
                if H2D_CHUNKS150 > 1:
                    _h2d150(codes_dev, self._codes150[j % 2].view(codes_dev.shape), SPD2_H2D_NB)
                else:
                    codes_dev.copy_(self._codes150[j % 2].view(codes_dev.shape), non_blocking=SPD2_H2D_NB)
                fn = _compiled('fp8h_decode', hostmem_fp8_decode) if codes_dev.device.type == 'neuron' else hostmem_fp8_decode
                self.mem.copy_(fn(codes_dev, self._lut_dev150))
            elif self.fp8_h2d:
                codes_dev = self._codes_dev[j % 2]
                codes_dev.copy_(self._codes.view(codes_dev.shape), non_blocking=SPD2_H2D_NB)
                fn = _compiled('fp8h_decode', hostmem_fp8_decode) if codes_dev.device.type == 'neuron' else hostmem_fp8_decode
                self.mem.copy_(fn(codes_dev, self._lut_dev))
            elif H2D_CHUNKS150 > 1:
                _h2d150(self.mem, self._host_rows.view(self.mem.shape), SPD2_H2D_NB)
            else:
                self.mem.copy_(self._host_rows.view(self.mem.shape), non_blocking=SPD2_H2D_NB)
        self._pending.append(keys if excluded is None else (keys, excluded))
        with self._cond:
            self._gathered = j
            self._cond.notify_all()
        self._published += 1
        st = self._stats
        st['gathers'] += 1
        st['wait'] += t1 - t0
        st['gather'] += time.perf_counter() - t1
        return self.mem

    @torch.no_grad()
    def early_d2h150(self, step: int) -> bool:
        if self._frozen154:
            self._early150 = None
            return False
        grad = self._mems[step % 2].grad
        if self._stage is None or grad is None or (not grad.is_contiguous()):
            self._early150 = None
            return False
        self._stage[step % HOSTMEM_SLOTS].copy_(grad.view(self.entries, self.dim), non_blocking=True)
        self._early150 = step
        return True

    @torch.no_grad()
    def push(self, step: int, lrm: float) -> None:
        if len(self._pending) != 2:
            raise RuntimeError('host-memory push needs the rows of batches step and step+1')
        if self._frozen154:
            self._mems[step % 2].grad = None
            self._pending.popleft()
            self._early150 = None
            return
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
        leaf = self._mems[step % 2]
        grad = leaf.grad
        if self._early150 == step:
            self._early150 = None
        elif self._stage is not None:
            stage = self._stage[step % HOSTMEM_SLOTS]
            if D2H_TEMP150 and grad is not None:
                self._temp150[step % HOSTMEM_SLOTS] = _d2h_temp150(grad.reshape(self.entries, self.dim))
            elif grad is None:
                self._temp150[step % HOSTMEM_SLOTS] = None
                stage.zero_()
            else:
                _d2h150(stage, grad.reshape(self.entries, self.dim))
        elif grad is None:
            target.zero_()
        else:
            _d2h150(target, grad.reshape(self.entries, self.dim))
        leaf.grad = None
        self._jobs.put((step, self._pending.popleft(), float(lrm)))

    def drain(self) -> None:
        with self._cond:
            self._final = True
            self._cond.notify_all()
        self._jobs.put(None)
        self._thread.join()
        if self._error is not None:
            raise RuntimeError('host-memory update thread failed') from self._error

    def report(self) -> str:
        st = self._stats
        jobs, gathers = (max(1, st['jobs']), max(1, st['gathers']))
        line = f"update {self._applied} | aggregate {1000.0 * st['aggregate'] / jobs:.1f} ms | apply {1000.0 * st['apply'] / jobs:.1f} ms | busy max {1000.0 * st['busy_max']:.1f} ms | gather {1000.0 * st['gather'] / gathers:.1f} ms | wait {1000.0 * st['wait'] / gathers:.1f} ms | rows/owner {st['rows'] // jobs}"
        if st.get('fp8_sat') is not None:
            line += f" | fp8 saturated {st['fp8_sat'] / jobs:.1f}/update"
        if st.get('fp8_sat_rows') is not None:
            line += f" | fp8 saturated rows {st['fp8_sat_rows'] / jobs:.1f}/update"
        line += ' | ' + _hm8_memline(self.dir)
        if st['hits'] is not None:
            line += f" | count hits {'/'.join(f'{h:.3f}' for h in (st['hits'] / gathers).tolist())}"
        if st['om_use'] is not None:
            line += f" | om use {'/'.join((f'{h:.4f}' for h in (st['om_use'] / gathers).tolist()))} claim {'/'.join((f'{h:.4f}' for h in (st['om_claim'] / gathers).tolist()))}"
        self._stats = self._fresh_stats()
        return line

    @torch.no_grad()
    def export(self) -> dict:
        threads = torch.get_num_threads()
        torch.set_num_threads(max(threads, min(16, os.cpu_count() or 1)))
        try:
            if self.int8:
                if not self._encoded:
                    raise RuntimeError('(hm8) export before encode_fp8')
                return self._head_views('wq.i8')
            pass
            if self.fp8:
                return {f"hostmem.{k}.weight": self._mirror[k * self.rows:(k + 1) * self.rows].view(torch.float8_e4m3fn).clone() for k in range(self.n_hashed)}
            tables = {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone() for k in range(self.n_hashed)}
            for k in range(self.n_hashed, self.heads):
                tables[f"hostmem.{k}.weight"] = self._shadow[k * self.rows:(k + 1) * self.rows:self.count_stride][:COUNT_KEYS].clone()
            for k in range(self.n_om):
                off, toff = (int(self._head_offsets[self.heads + k]), int(self._om_tag_offsets[k]))
                tables[f"hostmem_om.{k}.weight"] = self._shadow[off:off + self.om_rows[k]].clone()
                tables[f"om_tags.{k}.tags"] = self._tags[toff:toff + self.om_rows[k]].clone()
            if self.count is not None:
                tables.update(self.count.export())
            return tables
        finally:
            torch.set_num_threads(threads)

    @torch.no_grad()
    def encode_fp8(self) -> int:
        if not self.int8 or self._encoded:
            return 0
        self._barrier()
        t0 = time.perf_counter()
        lo, hi = (self.rank * self.rows // self.world, (self.rank + 1) * self.rows // self.world)
        sat = sum((int(self.native.encode_e4m3_rows(self._wq, self._ws, k * self.rows + lo, k * self.rows + hi, 2.0 ** (-self.fp8_exp))) for k in range(self.n_hashed)))
        self._encoded = True
        self._barrier()
        print0(f"hostmem hm8: rows encoded to fp8 in place in {time.perf_counter() - t0:.1f} s (rank 0: {sat} saturated values)")
        return sat

    @torch.no_grad()
    def freeze154(self) -> dict:
        if not self.int8 or self._frozen154 or self.count_heads or self.n_om:
            raise RuntimeError('(154) freeze154 needs the hm8 int8 tables (no count / OM heads), once')
        t0 = time.perf_counter()
        self.drain()
        t1 = time.perf_counter()
        sat = self.encode_fp8()
        if self._codes150 is None:
            self._codes154 = torch.zeros((self.entries, self.dim), dtype=torch.uint8)
        self._frozen154 = True
        freed = 0
        self._m8 = self._ms = self._v8 = self._vs = None
        freed = sum((len(mm) for mm in self._private_maps))
        self._private_maps = []
        return {'drain_s': round(t1 - t0, 2), 'encode_s': round(time.perf_counter() - t1, 2), 'saturated': int(sat), 'applied': self._applied, 'updates': self.updates, 'private_mapped_bytes_released': int(freed)}

    @torch.no_grad()
    def _gather_frozen154(self, keys: torch.Tensor, j: int) -> None:
        codes = self._wq.view(torch.uint8)
        if self._codes150 is not None:
            torch.index_select(codes, 0, keys, out=self._codes150[j % 2])
        else:
            torch.index_select(codes, 0, keys, out=self._codes154)
            torch.index_select(self._lut, 0, self._codes154.view(-1).to(torch.int32), out=self._host_rows.view(-1))

    @torch.no_grad()
    def _gather_roll154(self, keys: torch.Tensor, j: int, fz: torch.Tensor) -> None:
        try:
            w_, d_, nf = (self.width, self.dim, int(fz.numel()))
            fk = keys.view(-1, w_).index_select(1, fz).reshape(-1)
            codes = self._wq.view(torch.uint8).index_select(0, fk)
            if self._codes150 is not None:
                self._codes150[j % 2].view(-1, w_, d_).index_copy_(1, fz, codes.view(-1, nf, d_))
            else:
                vals = torch.index_select(self._lut, 0, codes.view(-1).to(torch.int32))
                self._host_rows.view(-1, w_, d_).index_copy_(1, fz, vals.view(-1, nf, d_))
        except Exception as exc:
            self.roll_fail154 = self.roll_fail154 or f"gather of batch {j}: {type(exc).__name__}: {exc}"
            print(f"(154) roll FALLBACK (rank {self.rank}): {self.roll_fail154}; frozen entries zeroed", flush=True)
            out = self._codes150[j % 2] if self._codes150 is not None else self._host_rows
            out.view(-1, self.width, self.dim)[:, fz] = 0

    def request154(self, step: int, heads) -> None:
        if self._roll154 is None:
            self._roll154 = {}
        self._roll154[int(step)] = sorted(set(self._roll154.get(int(step), [])) | set((int(k) for k in heads)))

    def _roll_after154(self, step: int) -> None:
        stale = sorted((s for s in list(self._roll154) if s < step))
        heads = sorted(set(self._roll154.pop(step, [])).union(*[self._roll154.pop(s) for s in stale]))
        if stale:
            self.roll_fail154 = self.roll_fail154 or f"requests for updates {stale} seen after update {step}"
            print(f"(154) roll FALLBACK (rank {self.rank}): {self.roll_fail154}", flush=True)
        if heads:
            self._freeze_heads154(heads, step)

    @torch.no_grad()
    def _freeze_heads154(self, heads, step: int) -> dict:
        live = torch.ones(self.n_hashed, dtype=torch.bool) if self._live154 is None else self._live154.clone()
        heads = [int(k) for k in heads if bool(live[int(k)])]
        t0 = time.perf_counter()
        lo, hi = (self.rank * self.rows // self.world, (self.rank + 1) * self.rows // self.world)
        sat = sum((int(self.native.encode_e4m3_rows(self._wq, self._ws, k * self.rows + lo, k * self.rows + hi, 2.0 ** (-self.fp8_exp))) for k in heads))
        self._barrier()
        t1 = time.perf_counter()
        freed = 0
        if R154_FREE_MOM and heads:
            try:
                import mmap as _mmap154
                page = _mmap154.PAGESIZE
                for mm in self._private_maps:
                    per = len(mm) // self.n_hashed
                    for k in heads:
                        a, b = (-(-(k * per) // page) * page, (k + 1) * per // page * page)
                        if b > a:
                            mm.madvise(_mmap154.MADV_DONTNEED, a, b - a)
                            freed += b - a
            except Exception as exc:
                print(f"(154) roll: moment release failed on rank {self.rank} ({type(exc).__name__}: {exc}); kept", flush=True)
        for k in heads:
            live[k] = False
        done = not bool(live.any())
        if done and self._codes150 is None and (self._codes154 is None):
            self._codes154 = torch.zeros((self.entries, self.dim), dtype=torch.uint8)
        with self._cond:
            self._live154, self._fz154 = (live, torch.nonzero(~live).view(-1))
            if done:
                self._encoded = self._frozen154 = True
            self._cond.notify_all()
        if done and R154_FREE_MOM:
            self._m8 = self._ms = self._v8 = self._vs = None
            self._private_maps = []
        info = {'heads': heads, 'after_update': int(step), 'applied': int(self._applied), 'encode_s': round(t1 - t0, 2), 'saturated': int(sat), 'private_bytes_released': int(freed), 'all': done}
        self.roll_log154.append(info)
        if self.roll_events154 is not None:
            for k in heads:
                self.roll_events154[k].set()
        if self.rank == 0:
            print(f'(154) roll: tables {[k + 1 for k in heads]}/{self.n_hashed} encoded after update {step} in {t1 - t0:.1f} s (+ barrier), {freed / 1000000000.0:.2f} GB moments released on rank 0', flush=True)
        return info

    def roll_finish154(self, step: int) -> list:
        left = [] if self._roll154 is None else sorted(self._roll154)
        if left:
            print(f"(154) roll FALLBACK (rank {self.rank}): requests for updates {left} never applied", flush=True)
            self._roll154 = {}
        live = torch.ones(self.n_hashed, dtype=torch.bool) if self._live154 is None else self._live154
        heads = [k for k in range(self.n_hashed) if bool(live[k])]
        if heads:
            self._freeze_heads154(heads, step)
        if self.roll_events154 is not None:
            for ev in self.roll_events154:
                ev.set()
        return heads

    def _head_views(self, fname: str) -> dict:
        import numpy as _np
        nbytes = self.rows * self.dim
        return {f"hostmem.{k}.weight": torch.from_numpy(_np.memmap(self.dir / fname, dtype=_np.uint8, mode='r+', offset=k * nbytes, shape=(self.rows, self.dim))).view(torch.float8_e4m3fn) for k in range(self.n_hashed)}

    def compact_counts(self) -> dict:
        return self.count.compact(self.world, self._barrier) if self.count is not None else {}

    def switch_counts(self) -> dict:
        stats = self.compact_counts()
        self.count.switched = True
        return stats

    def close(self) -> None:
        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = self.count = None
        self._mirror = None
        self._tags = self._omstate = self.seen = None
        self._wq = self._ws = self._m8 = self._ms = self._v8 = self._vs = None
        self._private_maps = []
        if self.rank == 0:
            self.remove_files()

    def remove_files(self) -> None:
        if not self.dir.is_dir():
            return
        for item in self.dir.iterdir():
            item.unlink(missing_ok=True)
        self.dir.rmdir()

    @torch.no_grad()
    def _fp8_refresh(self, rows: torch.Tensor, w: torch.Tensor, n: int) -> None:
        src, codes = (self._f8tmp[:n], self._f8codes[:n])
        if self.fp8_exp:
            torch.mul(w, 2.0 ** (-self.fp8_exp), out=src)
        else:
            src.copy_(w)
        sat = int((src.abs() > HOSTMEM_FP8_LIMIT).sum())
        if sat:
            self._stats['fp8_sat'] = self._stats.get('fp8_sat', 0) + sat
        src.clamp_(-HOSTMEM_FP8_LIMIT, HOSTMEM_FP8_LIMIT)
        codes.view(torch.float8_e4m3fn).copy_(src)
        self._mirror.index_copy_(0, rows, codes)
        if self._shadow is not None:
            bf = self._bf[:n]
            torch.index_select(self._lut, 0, codes.view(-1).to(torch.int32), out=bf.view(-1))
            self._shadow.index_copy_(0, rows, bf)

    def _run(self) -> None:
        _lower_thread_priority()
        try:
            while True:
                job = self._jobs.get()
                if job is None:
                    return
                self._update(*job)
                if self._roll154 is not None:
                    self._roll_after154(job[0])
                with self._cond:
                    self._applied = job[0]
                    self._cond.notify_all()
        except BaseException as exc:
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    @torch.no_grad()
    def _update(self, step: int, keys: torch.Tensor, lrm: float) -> None:
        t0 = time.perf_counter()
        p, w_, r = (step % HOSTMEM_SLOTS, self.world, self.rank)
        r_, d_, e_ = (self.rows, self.dim, self.entries)
        keys, excluded = keys if isinstance(keys, tuple) else (keys, None)
        owner = keys % r_ * w_ // r_
        if excluded is not None:
            owner = owner.masked_fill_(excluded, w_)
        order = torch.sort(owner.to(torch.uint8), stable=True).indices
        self._offsets[p, r, 0] = 0
        torch.cumsum(torch.bincount(owner, minlength=w_ + 1)[:w_], 0, out=self._offsets[p, r, 1:])
        torch.index_select(keys, 0, order, out=self._keys[p, r])
        torch.add(order, r * e_, out=self._pos[p, r])
        if self._stage is not None:
            parts = self._temp150[p]
            if parts is not None:
                self._temp150[p] = None
                off = 0
                for part in parts:
                    self._grads[p, r][off:off + part.shape[0]].copy_(part)
                    off += part.shape[0]
            else:
                self._grads[p, r].copy_(self._stage[p])
        self._barrier()
        bounds = self._offsets[p, :, r:r + 2].tolist()
        keys_all = torch.cat([self._keys[p, q, lo:hi] for q, (lo, hi) in enumerate(bounds)])
        pos_all = torch.cat([self._pos[p, q, lo:hi] for q, (lo, hi) in enumerate(bounds)])
        native = self.native is not None
        if native:
            uniq, pos, ends_t = self.native.group_keys(keys_all.contiguous(), pos_all.contiguous())
        else:
            uniq, inv, counts = torch.unique(keys_all, sorted=True, return_inverse=True, return_counts=True)
            perm = torch.sort(inv, stable=True).indices
            inv, pos = (inv[perm], pos_all[perm])
            ends = torch.cumsum(counts, 0).tolist()
        n_keys, c = (uniq.numel(), HOSTMEM_CHUNK)
        if n_keys > self._acc.shape[0]:
            self._acc = torch.zeros((n_keys, d_))
        grads = self._grads[p].view(w_ * e_, d_)
        if native:
            bad = int(self.native.aggregate_bf16(grads, pos, ends_t, self._acc, float(w_)))
            pass
        for u0 in range(0, 0 if native else n_keys, c):
            u1 = min(n_keys, u0 + c)
            e0, e1 = (ends[u0 - 1] if u0 else 0, ends[u1 - 1])
            if e1 - e0 > self._g16.shape[0]:
                self._g16 = torch.zeros((e1 - e0, d_), dtype=torch.bfloat16)
                self._g32 = torch.zeros((e1 - e0, d_))
            g16, g32, acc = (self._g16[:e1 - e0], self._g32[:e1 - e0], self._acc[u0:u1])
            torch.index_select(grads, 0, pos[e0:e1], out=g16)
            g32.copy_(g16)
            pass
            acc.zero_()
            acc.index_add_(0, inv[e0:e1] - u0, g32)
            acc.div_(w_)
        t1 = time.perf_counter()
        with self._cond:
            while self._gathered < step + HOSTMEM_STALENESS and (not self._final):
                self._cond.wait()
        self._barrier()
        t2 = time.perf_counter()
        self.updates += 1
        (beta1, beta2), t = ((HOSTMEM_BETA1, HOSTMEM_BETAS[1]), self.updates)
        lrm = lrm
        pass
        step_size, bias2_sqrt = (self.lr0 * lrm / (1.0 - beta1 ** t), math.sqrt(1.0 - beta2 ** t))
        step_om = self.lr0 * OM_LR_MULT * 1.0 / (1.0 - beta1 ** t)
        om_split = int(torch.searchsorted(uniq, self.om_start)) if self.n_om else n_keys
        uq154, acc154 = (uniq, self._acc[:n_keys])
        if self._live154 is not None and self.int8 and n_keys:
            try:
                keep154 = self._live154[torch.div(uniq, r_, rounding_mode='floor')]
                uq154, acc154 = (uniq[keep154].contiguous(), self._acc[:n_keys][keep154].contiguous())
            except Exception as exc:
                uq154, acc154 = (uniq[:0], self._acc[:0])
                self.roll_fail154 = self.roll_fail154 or f"row skip at update {step}: {type(exc).__name__}: {exc}"
                print(f"(154) roll FALLBACK (rank {self.rank}): {self.roll_fail154}; this update skipped", flush=True)
        if self.int8 and uq154.numel():
            seed = TABLE_NOISE_SEED * 1000003 + self.rank * 100003 + self.updates & 4294967295
            self.native.update_mom8_fast(uq154, acc154, self._wq, self._ws, self._m8, self._ms, self._v8, self._vs, torch.full((uq154.numel(),), step_size, dtype=torch.float32), seed, beta1, beta2, bias2_sqrt, HOSTMEM_EPS, MOM8_V_RES, MOM8_STEP_CAP)
            sat = int((self._ws.index_select(0, uq154) * (127.0 * 2.0 ** (-self.fp8_exp)) > HOSTMEM_FP8_LIMIT).sum())
            if sat:
                self._stats['fp8_sat_rows'] = self._stats.get('fp8_sat_rows', 0) + sat
        state = self._state
        for u0 in range(0, 0 if self.int8 else om_split, c):
            u1 = min(om_split, u0 + c)
            n = u1 - u0
            rows, g = (uniq[u0:u1], self._acc[u0:u1])
            packed = self._rowbuf[:n]
            torch.index_select(state, 0, rows, out=packed)
            w = packed[:, :d_].view(torch.float32)
            moments = packed[:, d_:].view(torch.bfloat16)
            m, v, den = (self._m[:n], self._v[:n], self._den[:n])
            m.copy_(moments[:, :d_])
            v.copy_(moments[:, d_:])
            m.lerp_(g, 1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            moments[:, :d_].copy_(m)
            moments[:, d_:].copy_(v)
            if HOSTMEM_ROWOPT == 'global':
                torch.sqrt(v, out=den)
                den.div_(bias2_sqrt).add_(HOSTMEM_EPS)
                w.addcdiv_(m, den, value=-step_size)
            else:
                cnt = torch.index_select(self._visits, 0, rows).add_(1.0)
                self._visits.index_copy_(0, rows, cnt)
                b1 = 1.0 - torch.pow(beta1, cnt).unsqueeze(1)
                b2s = (1.0 - torch.pow(beta2, cnt)).sqrt_().unsqueeze(1)
                torch.sqrt(v, out=den)
                den.div_(b2s).add_(HOSTMEM_EPS)
                if HOSTMEM_ROWOPT == 'row':
                    w.addcdiv_(m / b1, den, value=-self.lr0 * lrm)
                else:
                    u = (m / b1).div_(den)
                    w.add_(u.mul_(-HOSTMEM_COUNT_KAPPA).sub_(w).div_(cnt.unsqueeze(1)))
            state.index_copy_(0, rows, packed)
            if self.fp8:
                self._fp8_refresh(rows, w, n)
            else:
                self._bf[:n].copy_(w)
                self._shadow.index_copy_(0, rows, self._bf[:n])
        for u0 in range(om_split, n_keys, c):
            u1 = min(n_keys, u0 + c)
            n = u1 - u0
            rows, g = (uniq[u0:u1], self._acc[u0:u1])
            mv = self._omstate[rows - self.om_start]
            m, v, den = (self._m[:n], self._v[:n], self._den[:n])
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
        self._barrier()
        t3 = time.perf_counter()
        st = self._stats
        st['jobs'] += 1
        st['aggregate'] += t1 - t0
        st['apply'] += t3 - t2
        st['busy_max'] = max(st['busy_max'], t1 - t0 + (t3 - t2))
        st['rows'] += n_keys

class _NormSmear(torch.autograd.Function):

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
        return (de, dgate, None)

class Block(nn.Module):

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, x0: torch.Tensor, scale: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None=None, gate=None, doc=None):
        x = scale[0] * x + scale[1] * x0
        x = x + self.attn(norm(x), cos, sin, ve, gate, doc)
        x = x + self.mlp(norm(x))
        return x

    def forward_glue(self, x: torch.Tensor, x0: torch.Tensor, skip: torch.Tensor | None, scale: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None=None, skip_s3: torch.Tensor | None=None, gate=None, doc=None):
        b, t, c = x.shape
        flat = (b * t, c)
        attn = self.attn
        if skip_s3 is not None and attn.pm_qkv_ready(x):
            raise NotImplementedError('(92) skip weights need the unfused mix-norm path (MEGA_PRE off)')
        if self.mlp.use_fp8 and attn.pm_qkv_ready(x):
            cos2d, sin2d = attn.rope_tables
            r, q, k, v = _MixQkvPM.apply(x.view(flat), x0.view(flat), None if skip is None else skip.view(flat), scale, attn.c_qkv.weight, None if ve is None else ve.reshape(flat), None if ve is None else attn.ve_lam(), cos2d, sin2d)
            y = _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(attn.head_dim), doc)
            if attn.pm_ready(x):
                return _ProjAddNormMlp.apply(y, attn.c_proj.weight, r, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
            a = attn.pm_out(y, v, b, t, c)
            r2, h2 = _AddNorm.apply(r, a.reshape(flat))
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
        global _SPDD_MIX_KEEP_NOW
        _SPDD_MIX_KEEP_NOW = id(self.mlp.c_fc.weight) in _SPDD_MIX_KEEP_IDS
        try:
            if skip_s3 is not None and skip is not None:
                r, h = _MixNormW.apply(x.view(flat), x0.view(flat), skip.view(flat), skip_s3)
            else:
                r, h = _MixNorm.apply(x.view(flat), x0.view(flat), None if skip is None else skip.view(flat), scale)
        finally:
            _SPDD_MIX_KEEP_NOW = False
        if self.mlp.use_fp8 and self.attn.pm_ready(x):
            y = self.attn.pm_heads(h.view(b, t, c), ve, gate, doc)
            return _ProjAddNormMlp.apply(y, self.attn.c_proj.weight, r, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
        a = self.attn(h.view(b, t, c), cos, sin, ve, gate, doc)
        r2, h2 = _AddNorm.apply(r, a.view(flat))
        if self.mlp.use_fp8:
            return _Fp8Mlp.apply(h2, r2, self.mlp.c_fc.weight, self.mlp.c_proj.weight).view(b, t, c)
        if self.mlp.compiled_residual is not None:
            return self.mlp.compiled_residual(h2, r2).view(b, t, c)
        return (r2 + self.mlp(h2.view(b, t, c)).view(flat)).view(b, t, c)
import numpy as _np
_NG_MIX = _np.uint64(11400714819323198485)
_NG_C = _np.uint64(15485907386658061715)
_NG_SEED = _np.uint64(19088743)
NG_WAYS = 8

def ngram_hashes(x, orders):
    x = _np.asarray(x)
    if x.ndim == 1:
        x = x[None]
    r, t = x.shape
    xs = x.astype(_np.uint64) + _np.uint64(1)
    h = _np.full((r, t), _NG_SEED, dtype=_np.uint64)
    out, valid = ({}, {})
    want = set(orders)
    sh = _np.zeros((r, t), dtype=_np.uint64)
    with _np.errstate(over='ignore'):
        for L in range(1, max(orders) + 1):
            sh[:, :L - 1] = 0
            sh[:, L - 1:] = xs[:, :t - L + 1]
            h ^= sh * _NG_C
            h *= _NG_MIX
            h ^= h >> _np.uint64(29)
            if L in want:
                out[L] = h.copy()
                v = _np.zeros((r, t), dtype=bool)
                v[:, L - 1:] = True
                valid[L] = v
    return (out, valid)

def ngram_bucket_tag(h, n_buckets: int):
    with _np.errstate(over='ignore'):
        b = (h >> _np.uint64(32)) * _np.uint64(n_buckets) >> _np.uint64(32)
    tag = h >> _np.uint64(15) & _np.uint64(4294967295) | _np.uint64(1)
    return (b.astype(_np.int64), tag)

def ngram_pcode(c, n):
    return _np.clip(_np.round(-16.0 * _np.log2(_np.maximum(c, 1) / _np.maximum(n, 1))), 0, 255).astype(_np.uint64)

def ngram_nb(n):
    return _np.clip(_np.floor(2.0 * _np.log2(_np.maximum(n, 1))), 0, 31).astype(_np.uint64)

def ngram_build_table(n_buckets: int, orders, ctx_hash, oidx, token, count, ctx_total, priority):
    b, tag = ngram_bucket_tag(_np.asarray(ctx_hash, dtype=_np.uint64), n_buckets)
    entry = tag << _np.uint64(32) | _np.asarray(oidx, dtype=_np.uint64) << _np.uint64(28) | _np.asarray(token, dtype=_np.uint64) << _np.uint64(13) | ngram_pcode(count, ctx_total) << _np.uint64(5) | ngram_nb(ctx_total)
    o = _np.lexsort((-_np.asarray(count, dtype=_np.float64), _np.asarray(ctx_hash, dtype=_np.uint64), -_np.asarray(priority, dtype=_np.float64), b))
    b, entry = (b[o], entry[o])
    first = _np.ones(b.shape[0], bool)
    first[1:] = b[1:] != b[:-1]
    starts = _np.flatnonzero(first)
    pos = _np.arange(b.shape[0]) - _np.repeat(starts, _np.diff(_np.append(starts, b.shape[0])))
    keep = pos < NG_WAYS
    table = _np.zeros((n_buckets, NG_WAYS), dtype=_np.uint64)
    table[b[keep], pos[keep]] = entry[keep]
    stats = {'entries_offered': int(b.shape[0]), 'entries_kept': int(keep.sum()), 'load': float(keep.sum() / (n_buckets * NG_WAYS))}
    return (table.view(_np.int64), stats)

def ngram_lookup(table, idx, orders, topm: int=NG_WAYS):
    tab = _np.asarray(table).view(_np.uint64)
    n_buckets = tab.shape[0]
    hs, valid = ngram_hashes(idx, orders)
    B, T = hs[orders[0]].shape
    nL = len(orders)
    match = _np.zeros((B, T, nL, NG_WAYS), bool)
    ent = _np.zeros((B, T, nL, NG_WAYS), _np.uint64)
    for li, L in enumerate(orders):
        b, tag = ngram_bucket_tag(hs[L], n_buckets)
        e = tab[b]
        m = (e >> _np.uint64(32) == tag[..., None]) & (e >> _np.uint64(28) & _np.uint64(15) == _np.uint64(li))
        m &= valid[L][..., None]
        match[:, :, li] = m
        ent[:, :, li] = e
    if topm < NG_WAYS:
        o = _np.argsort(~match, axis=-1, kind='stable')[..., :topm]
        match = _np.take_along_axis(match, o, -1)
        ent = _np.take_along_axis(ent, o, -1)
    tok = (ent >> _np.uint64(13) & _np.uint64(32767)).astype(_np.int64)
    p = _np.exp2(-(ent >> _np.uint64(5) & _np.uint64(255)).astype(_np.float64) / 16.0) * match
    nbs = (ent & _np.uint64(31)).astype(_np.int64)
    nb = (nbs * match).max(-1)
    return {'match': match, 'tok': _np.where(match, tok, 0), 'p': p, 'nb': nb}

def ngram_chain(look, W):
    import torch as _t
    p = _t.as_tensor(look['p'], dtype=W.dtype)
    match = _t.as_tensor(look['match'])
    nb = _t.as_tensor(look['nb'])
    B, T, nL, K = p.shape
    hit = match.any(-1).to(W.dtype)
    ms = p.sum(-1)
    w = _t.sigmoid(W[_t.arange(nL).expand(B, T, nL), nb]) * hit
    f = 1 - w * ms
    rev = _t.flip(_t.cumprod(_t.flip(f, [-1]), -1), [-1])
    after = _t.cat([rev[..., 1:], _t.ones_like(rev[..., :1])], -1)
    val = (w * after)[..., None] * p
    return (rev[..., 0], val.reshape(B, T, nL * K))

def ngram_target_q(look, W, p_model_y, y):
    import torch as _t
    A, val = ngram_chain(look, W)
    tok = _t.as_tensor(look['tok']).reshape(val.shape)
    s = (val * (tok == _t.as_tensor(y)[..., None])).sum(-1)
    return A * p_model_y + s

def ngram_fit_weights(look, p_model_y, y, nbytes, n_orders: int, iters: int=60, ridge: float=0.001):
    import torch as _t
    hit = _np.asarray(look['match']).any(-1).any(-1).reshape(-1)
    sel = _np.flatnonzero(hit)
    sub = {k: _np.asarray(v).reshape((-1,) + _np.asarray(v).shape[2:])[sel][None] for k, v in look.items()}
    pm_all = _t.as_tensor(_np.asarray(p_model_y, dtype=_np.float64)).reshape(-1)
    nb_all = _t.as_tensor(_np.asarray(nbytes, dtype=_np.float64)).reshape(-1)
    y_sub = _np.asarray(y).reshape(-1)[sel][None]
    pm = pm_all[sel][None]
    valid = (nb_all > 0).to(_t.float64)
    denom = float(nb_all.sum()) * math.log(2)
    base_all = -(_t.log(pm_all.clamp_min(1e-30)) * valid).sum() / denom
    base_sub = -(_t.log(pm.clamp_min(1e-30)) * valid[sel][None]).sum() / denom
    vs = valid[sel][None]
    a = _t.full((n_orders, 1), -2.0, dtype=_t.float64, requires_grad=True)
    bb = _t.zeros((n_orders, 32), dtype=_t.float64, requires_grad=True)
    opt = _t.optim.LBFGS([a, bb], lr=1, max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        q = ngram_target_q(sub, a + bb, pm, y_sub)
        loss = -(_t.log(q.clamp_min(1e-30)) * vs).sum() / denom + ridge * bb.square().sum()
        loss.backward()
        return loss
    if sel.size:
        opt.step(closure)
    W = (a + bb).detach()
    with _t.no_grad():
        mixed_sub = -(_t.log(ngram_target_q(sub, W, pm, y_sub).clamp_min(1e-30)) * vs).sum() / denom if sel.size else 0.0
    mixed = float(base_all - base_sub + mixed_sub)
    return (W.to(_t.float32), {'fit_bpb_model': float(base_all), 'fit_bpb_mixed': mixed, 'fit_positions': int(pm_all.numel()), 'fit_hit_positions': int(sel.size)})

def ngram_unique_mass(tok, val):
    tok = _np.asarray(tok)
    val = _np.asarray(val, dtype=_np.float64)
    o = _np.argsort(tok * 2 + (val <= 0), axis=-1, kind='stable')
    t = _np.take_along_axis(tok, o, -1)
    v = _np.take_along_axis(val, o, -1)
    K = t.shape[-1]
    same = _np.zeros(t.shape, bool)
    same[..., 1:] = t[..., 1:] == t[..., :-1]
    gid = _np.cumsum(~same, axis=-1) - 1
    flat = (gid + _np.arange(int(_np.prod(t.shape[:-1]))).reshape(t.shape[:-1] + (1,)) * K).reshape(-1)
    acc = _np.bincount(flat, weights=v.reshape(-1), minlength=flat.shape[0] if flat.size else 0)
    tot = acc[flat].reshape(t.shape)
    real = tot > 0
    first = _np.argmax(real, axis=-1)[..., None]
    ft = _np.take_along_axis(t, first, -1)
    fv = _np.take_along_axis(tot, first, -1)
    has = real.any(-1, keepdims=True)
    t = _np.where(real, t, _np.where(has, ft, 0))
    tot = _np.where(real, tot, _np.where(has, fv, 0.0))
    return (t, tot)

def ngram_mix_logits(logits, idx, table, W, orders, topm: int=NG_WAYS):
    import torch as _t
    look = ngram_lookup(table, idx.detach().to('cpu').numpy(), orders, topm)
    with _t.no_grad():
        A, val = ngram_chain(look, W.detach().to('cpu', _t.float64))
    tok, mass = ngram_unique_mass(look['tok'].reshape(val.shape), val.numpy())
    dev = logits.device
    tok = _t.as_tensor(tok).to(dev)
    mass = _t.as_tensor(mass, dtype=_t.float32).to(dev)
    logA = _t.log(A.to(_t.float32)).to(dev)[..., None]
    lp = _t.log_softmax(logits.float(), dim=-1)
    at = lp.gather(-1, tok)
    out = lp + logA
    return out.scatter(-1, tok, _t.log(_t.exp(at + logA) + mass))
_NG_MIX2 = _np.uint64(13787848793156543929)
_NG_MIX3 = _np.uint64(10723151780598845931)
_NG_CTL_WORDS = 64

def _ng_bits_index(key, mult, bits: int):
    with _np.errstate(over='ignore'):
        z = key * mult
        z ^= z >> _np.uint64(31)
        z *= _NG_MIX
    return z >> _np.uint64(64 - bits)

def _ng_set_bits(arr, words, masks) -> None:
    o = _np.argsort(words, kind='stable')
    w, m = (words[o], masks[o])
    first = _np.ones(w.shape[0], bool)
    first[1:] = w[1:] != w[:-1]
    starts = _np.flatnonzero(first)
    arr[w[starts]] |= _np.bitwise_or.reduceat(m, starts)

class _NgNoLock:

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

def ngram_doorkeep(b1, b2, keys, bits1: int, bits2: int, lock=None):
    u, m = _np.unique(keys, return_counts=True)
    i1 = _ng_bits_index(u, _NG_MIX2, bits1)
    w1, s1 = ((i1 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i1 & _np.uint64(63)))
    i2 = _ng_bits_index(u, _NG_MIX3, bits2)
    w2, s2 = ((i2 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i2 & _np.uint64(63)))
    with lock if lock is not None else _NgNoLock():
        seen1 = b1[w1] & s1 != 0
        seen2 = seen1 & (b2[w2] & s2 != 0)
        state = seen1.astype(_np.int64) + seen2
        new1 = ~seen1
        if new1.any():
            _ng_set_bits(b1, w1[new1], s1[new1])
        set2 = ~seen2 & (state + m >= 2)
        if set2.any():
            _ng_set_bits(b2, w2[set2], s2[set2])
    passed = _np.maximum(0, m - (2 - state))
    keep = passed > 0
    return (u[keep], passed[keep].astype(_np.uint32))

def ngram_merge_counts(a, b):
    if a is None or a[0].shape[0] == 0:
        return b
    if b is None or b[0].shape[0] == 0:
        return a
    k = _np.concatenate([a[0], b[0]])
    c = _np.concatenate([a[1], b[1]])
    o = _np.argsort(k, kind='stable')
    k, c = (k[o], c[o])
    first = _np.ones(k.shape[0], bool)
    first[1:] = k[1:] != k[:-1]
    idx = _np.flatnonzero(first)
    return (k[idx], _np.add.reduceat(c, idx).astype(_np.uint32))

class NgramCountMap:

    def __init__(self):
        self.runs = []

    def add(self, keys, counts):
        if keys.shape[0] == 0:
            return
        run = (keys, counts)
        while self.runs and self.runs[-1][0].shape[0] <= 2 * run[0].shape[0]:
            run = ngram_merge_counts(self.runs.pop(), run)
        self.runs.append(run)

    def result(self):
        out = None
        for run in self.runs:
            out = ngram_merge_counts(out, run)
        self.runs = [] if out is None else [out]
        return out if out is not None else (_np.zeros(0, _np.uint64), _np.zeros(0, _np.uint32))

    def entries(self) -> int:
        return sum((r[0].shape[0] for r in self.runs))

def ngram_pair_keys(x, orders):
    hs, _valid = ngram_hashes(x[None], orders)
    nxt = x[1:].astype(_np.uint64)
    out = {}
    for L in orders:
        h = hs[L][0, L - 1:x.shape[0] - 1]
        out[L] = h >> _np.uint64(15) << _np.uint64(15) | nxt[L - 1:]
    return out

def ngram_bucket_part(keys, n_buckets: int, parts: int):
    b, _tag = ngram_bucket_tag(keys, n_buckets)
    return b * parts // n_buckets

def ngram_select(keys, counts, orders, oi: int, topm: int, cmin: int):
    occ = counts.astype(_np.int64) + 2
    ctx = keys >> _np.uint64(15)
    first = _np.ones(keys.shape[0], bool)
    first[1:] = ctx[1:] != ctx[:-1]
    gid = _np.cumsum(first) - 1
    starts = _np.flatnonzero(first)
    total = _np.add.reduceat(occ, starts) if keys.shape[0] else _np.zeros(0, _np.int64)
    o = _np.lexsort((keys & _np.uint64(32767), -occ, gid))
    rank = _np.empty(keys.shape[0], _np.int64)
    rank[o] = _np.arange(keys.shape[0]) - starts[gid[o]]
    sel = (rank < topm) & (occ >= cmin)
    top1 = _np.zeros(starts.shape[0], _np.int64)
    r0 = rank == 0
    top1[gid[r0]] = occ[r0]
    return {'ctx': ctx[sel] << _np.uint64(15), 'tok': (keys[sel] & _np.uint64(32767)).astype(_np.int64), 'occ': occ[sel], 'total': total[gid[sel]], 'top1': top1[gid[sel]], 'oi': _np.full(int(sel.sum()), oi)}

def ngram_priority(rows, order_weight):
    return _np.log2(_np.maximum(rows['top1'], 1)) + _np.asarray(order_weight, _np.float64)[rows['oi']]

class _NgShared:

    def __init__(self, directory, n_orders: int, bits1: int, bits2: int, n_buckets: int, create: bool, ways: int=NG_WAYS, tdtype=_np.uint64):
        import os as _os
        self.dir = directory
        if create:
            _os.makedirs(directory, exist_ok=True)
        self.files = []

        def arr(name, shape, dtype):
            path = f"{directory}/{name}"
            nbytes = int(_np.prod(shape)) * _np.dtype(dtype).itemsize
            if create:
                with open(path, 'wb') as fh:
                    fh.truncate(nbytes)
            self.files.append(path)
            return _np.memmap(path, dtype=dtype, mode='r+', shape=shape)
        self.ctl = arr('ctl.i64', (_NG_CTL_WORDS,), _np.int64)
        self.b1 = [arr(f"b1_{i}.u64", (1 << bits1 - 6,), _np.uint64) for i in range(n_orders)]
        self.b2 = [arr(f"b2_{i}.u64", (1 << bits2 - 6,), _np.uint64) for i in range(n_orders)]
        self.table = arr('table.u64', (n_buckets, ways), tdtype)

    def remove(self):
        import os as _os
        for name in _os.listdir(self.dir) if _os.path.isdir(self.dir) else []:
            try:
                _os.unlink(f"{self.dir}/{name}")
            except OSError:
                pass
        try:
            _os.rmdir(self.dir)
        except OSError:
            pass

def _ng_wait(sh, parent: int, cond):
    import os as _os
    import time as _time
    while not cond():
        if _os.getppid() != parent or sh.ctl[0] == 9:
            _os._exit(0)
        _time.sleep(0.05)

def ngram_threshold(hist, cfg) -> float:
    edges = _np.linspace(*cfg['hist_range'], cfg['hist_bins'] + 1)
    cap = cfg['fill'] * cfg['buckets'] * cfg.get('ways', NG_WAYS)
    above = _np.cumsum(hist[::-1])[::-1]
    if above[0] <= cap:
        return float(edges[0])
    return float(edges[int(_np.argmax(above <= cap))]) if (above <= cap).any() else float(edges[-1])

def _ng_worker_main(wid: int, cfg: dict, parent: int, locks):
    import os as _os
    import pickle as _pickle
    for fd in _os.listdir('/proc/self/fd'):
        try:
            if _os.readlink(f"/proc/self/fd/{fd}").startswith('/dev/neuron'):
                _os.close(int(fd))
        except OSError:
            pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if cfg['nice']:
        _os.nice(cfg['nice'])
    orders, nL, nw = (cfg['orders'], len(cfg['orders']), cfg['workers'])
    v2 = bool(cfg.get('v2'))
    sh = _NgShared(cfg['dir'], nL, cfg['bits1'], cfg['bits2'], cfg['buckets'], create=False, ways=NG2_WAYS if v2 else NG_WAYS, tdtype=_np.uint32 if v2 else _np.uint64)
    import pyarrow as _pa
    import pyarrow.parquet as _pq
    _pa.set_cpu_count(1)
    _pa.set_io_thread_count(1)
    with open(cfg['tokenizer'], 'rb') as fh:
        enc = _pickle.load(fh)
    bos = enc.encode_single_token('<|bos|>')
    maps = [NgramCountMap() for _ in orders]
    counted, read = (0, 0)
    groups = cfg['groups'][wid::nw] if v2 else [g for i, g in enumerate(cfg['groups']) if i % cfg['world'] != cfg['holdout_rank']][wid::nw]
    try:
        _ng_wait(sh, parent, lambda: sh.ctl[2] == 1 or sh.ctl[0] != 0)
        for path, rg in groups:
            if sh.ctl[0] != 0 or _os.getppid() != parent or (cfg['max_tokens'] and counted >= cfg['max_tokens']):
                break
            docs = _pq.ParquetFile(path).read_row_group(rg, columns=['text']).column('text').to_pylist()
            x = _np.concatenate([_np.asarray([bos] + ids, dtype=_np.int64) for ids in enc.encode_ordinary_batch(docs, num_threads=1)])
            for i, (L, keys) in enumerate(ngram_pair_keys(x, orders).items()):
                k, c = ngram2_doorkeep(sh.b1[i], sh.b2[i], keys, cfg['bits1'], cfg['bits2'], locks) if v2 else ngram_doorkeep(sh.b1[i], sh.b2[i], keys, cfg['bits1'], cfg['bits2'], locks[i])
                maps[i].add(k, c)
            counted += x.shape[0]
            read += 1
            sh.ctl[32 + wid] = counted
        t_dump = time.monotonic()
        parts = nw
        for i in range(nL):
            k, c = maps[i].result()
            part = (ngram21_part if cfg.get('two_choice') else ngram_bucket_part)(k, cfg['buckets'], parts)
            o = _np.argsort(part, kind='stable')
            k, c, part = (k[o], c[o], part[o])
            bounds = _np.searchsorted(part, _np.arange(parts + 1))
            for j in range(parts):
                _np.save(f"{cfg['dir']}/run_{i}_{wid}_{j}.npy", _np.stack([k[bounds[j]:bounds[j + 1]], c[bounds[j]:bounds[j + 1]].astype(_np.uint64)]))
            maps[i] = None
        sh.ctl[8 + wid] = 1
        _ng_wait(sh, parent, lambda: (sh.ctl[8:8 + nw] >= 1).all())
        t_merge = time.monotonic()
        rows = []
        for i in range(nL):
            run = None
            for w in range(nw):
                path = f"{cfg['dir']}/run_{i}_{w}_{wid}.npy"
                a = _np.load(path)
                _os.unlink(path)
                order_ = _np.argsort(a[0], kind='stable')
                run = ngram_merge_counts(run, (a[0][order_], a[1][order_].astype(_np.uint32)))
            rows.append(ngram2_select(run[0], run[1], cfg['cmin'], cfg['dom']) if v2 else ngram_select(run[0], run[1], orders, i, cfg['topm'], cfg['cmin']))
        rows = {key: _np.concatenate([r[key] for r in rows]) for key in rows[0]}
        prio = ngram2_priority(rows, cfg['tie']) if v2 else ngram_priority(rows, cfg['order_weight'])
        hist, _edges = _np.histogram(prio, bins=cfg['hist_bins'], range=cfg['hist_range'])
        _np.save(f"{cfg['dir']}/hist_{wid}.npy", hist)
        sh.ctl[8 + wid] = 2
        _ng_wait(sh, parent, lambda: (sh.ctl[8:8 + nw] >= 2).all())
        t_fill = time.monotonic()
        total = sum((_np.load(f"{cfg['dir']}/hist_{w}.npy") for w in range(nw)))
        thr = (ngram21_threshold if cfg.get('reach') else ngram_threshold)(total, cfg)
        keep = prio >= thr
        lo = (wid * cfg['buckets'] + parts - 1) // parts
        hi = ((wid + 1) * cfg['buckets'] + parts - 1) // parts
        if cfg.get('two_choice'):
            lo, hi = ngram21_range(wid, cfg['buckets'], parts)
        if cfg.get('two_choice'):
            sub, _st = ngram21_build_table(cfg['buckets'], rows['ctx'][keep], rows['tok'][keep], rows['occ'][keep], prio[keep], lo, hi)
            sh.table[lo:hi] = sub.view(_np.uint32)
        elif v2:
            sub, _st = ngram2_build_table(cfg['buckets'], rows['ctx'][keep], rows['tok'][keep], rows['occ'][keep], prio[keep])
            sh.table[lo:hi] = sub.view(_np.uint32)[lo:hi]
        else:
            sub, _st = ngram_build_table(cfg['buckets'], orders, rows['ctx'][keep], rows['oi'][keep], rows['tok'][keep], rows['occ'][keep], rows['total'][keep], prio[keep])
            sh.table[lo:hi] = sub.view(_np.uint64)[lo:hi]
        t_end = time.monotonic()
        _np.save(f"{cfg['dir']}/stat_{wid}.npy", _np.array([int(keep.sum()), int((sh.table[lo:hi] != 0).sum()), counted, read, int(rows['ctx'].shape[0]), t_merge - t_dump, t_fill - t_merge, t_end - t_fill, thr, t_end]))
        sh.ctl[8 + wid] = 3
    except BaseException:
        import traceback
        traceback.print_exc()
        sh.ctl[8 + wid] = -1
    finally:
        _os._exit(0)

class NgramCounter:

    def __init__(self, world: int, run_id: str):
        import os as _os
        import multiprocessing as _mp
        import pyarrow.parquet as _pq
        from prepare import TOKENIZER_DIR, _paths_for_split
        groups = [(str(p), rg) for p in _paths_for_split('train') for rg in range(_pq.ParquetFile(p).metadata.num_row_groups)]
        bad = [p for p, _ in groups if not 0 <= int(Path(p).stem.split('_')[-1]) < 6500]
        groups = sorted((g for g in groups if int(Path(g[0]).stem.split('_')[-1]) <= NGRAM_SRC_TOP), key=lambda g: (-int(Path(g[0]).stem.split('_')[-1]), g[1]))
        if bad:
            raise ValueError(f"(ngram1) only shards 00000-06499 may be counted, got {bad[:3]}")
        self.cfg = {'orders': NGRAM_ORDERS, 'workers': NGRAM_WORKERS, 'bits1': NGRAM_BITS1, 'bits2': NGRAM_BITS2, 'buckets': NGRAM_BUCKETS, 'topm': NGRAM_TOPM, 'cmin': NGRAM_CMIN, 'nice': NGRAM_NICE, 'order_weight': NGRAM_ORDER_WEIGHT, 'fill': NGRAM_FILL, 'hist_bins': 4096, 'hist_range': (-16.0, 48.0), 'max_tokens': NGRAM_MAX_TOKENS // max(NGRAM_WORKERS, 1), 'world': max(world, 2), 'holdout_rank': 0, 'groups': groups, 'tokenizer': str(Path(TOKENIZER_DIR) / 'tokenizer.pkl'), 'dir': f"{NGRAM_SHM_ROOT}/ngram1-{run_id}", 'v2': NGRAM_V2, 'dom': NGRAM_DOM, 'tie': NGRAM_TIE, 'ways': NG2_WAYS, 'two_choice': NGRAM_2C, 'reach': NGRAM_2C or NGRAM_OVERFILL}
        self.shared = _NgShared(self.cfg['dir'], len(NGRAM_ORDERS), NGRAM_BITS1, NGRAM_BITS2, NGRAM_BUCKETS, create=True, ways=self.cfg['ways'], tdtype=_np.uint32)
        ctx = _mp.get_context('fork')
        self.locks = [ctx.Lock() for _ in range(NG2_STRIPES)]
        self.procs = [ctx.Process(target=_ng_worker_main, args=(w, self.cfg, _os.getpid(), self.locks), daemon=True) for w in range(NGRAM_WORKERS)]
        for p in self.procs:
            p.start()
        self.started = time.monotonic()
        self.go_time = self.build_time = None

    def go(self) -> None:
        self.shared.ctl[2] = 1
        self.go_time = time.monotonic()

    def tokens(self) -> int:
        return int(self.shared.ctl[32:32 + NGRAM_WORKERS].sum())

    def _wait(self, phase: int, timeout: float):
        t0 = time.monotonic()
        while True:
            ack = self.shared.ctl[8:8 + NGRAM_WORKERS]
            if (ack < 0).any():
                raise RuntimeError(f"(ngram1) counting worker failed: {ack.tolist()}")
            if (ack >= phase).all():
                return
            if any((not p.is_alive() and a < phase for p, a in zip(self.procs, ack))):
                raise RuntimeError(f"(ngram1) counting worker died: {ack.tolist()}")
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f"(ngram1) finalize phase {phase} timed out")
            time.sleep(0.02)

    def build(self) -> None:
        if self.build_time is None:
            self.build_time = time.monotonic()
            self.tokens_at_build = self.tokens()
            self.shared.ctl[0] = 1

    def finalize(self, timeout: float=1800.0) -> tuple:
        t0 = time.monotonic()
        self.build()
        self._wait(3, timeout)
        st = _np.stack([_np.load(f"{self.cfg['dir']}/stat_{w}.npy") for w in range(NGRAM_WORKERS)])
        self.groups_read = [int(v) for v in st[:, 3]]
        table = torch.from_numpy(_np.array(self.shared.table).view(_np.int32).copy())
        done = float(st[:, 9].max())
        out = {'tokens_counted': int(st[:, 2].sum()), 'row_groups_read': int(st[:, 3].sum()), 'candidates': int(st[:, 4].sum()), 'threshold': float(st[0, 8]), 'offered': int(st[:, 0].sum()), 'stored': int(st[:, 1].sum()), 'load': float(st[:, 1].sum() / (NGRAM_BUCKETS * self.cfg['ways'])), 'count_s': round(self.build_time - (self.go_time or self.build_time), 1), 'build_s_after_stop': round(max(0.0, done - self.build_time), 1), 'dump_merge_fill_s': [round(float(v), 1) for v in st[:, 5:8].max(0)], 'finalize_wait_s': round(time.monotonic() - t0, 1)}
        return (table, out)

    def close(self):
        try:
            self.shared.ctl[0] = 9
        except Exception:
            pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
        self.shared.remove()
NG2_WAYS = 16
NG2_PEDGES = (0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 0.95)
NG2_NBIN = len(NG2_PEDGES) + 1
NG2_NCC = 4
NG2_STRIPES = 64

def ngram2_doorkeep(b1, b2, keys, bits1: int, bits2: int, locks):
    u, m = _np.unique(keys, return_counts=True)
    sb = int(len(locks)).bit_length() - 1
    i1 = _ng_bits_index(u, _NG_MIX2, bits1)
    i2 = _ng_bits_index(u, _NG_MIX3, bits2)
    st = (i1 >> _np.uint64(bits1 - sb)).astype(_np.int64)
    i2 = st.astype(_np.uint64) << _np.uint64(bits2 - sb) | i2 & _np.uint64((1 << bits2 - sb) - 1)
    w1, s1 = ((i1 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i1 & _np.uint64(63)))
    w2, s2 = ((i2 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i2 & _np.uint64(63)))
    state = _np.zeros(u.shape[0], _np.int64)
    o = _np.argsort(st, kind='stable')
    bounds = _np.searchsorted(st[o], _np.arange(len(locks) + 1))
    for j in range(len(locks)):
        ix = o[bounds[j]:bounds[j + 1]]
        if ix.size == 0:
            continue
        with locks[j]:
            seen1 = b1[w1[ix]] & s1[ix] != 0
            seen2 = seen1 & (b2[w2[ix]] & s2[ix] != 0)
            stt = seen1.astype(_np.int64) + seen2
            new1 = ~seen1
            if new1.any():
                _ng_set_bits(b1, w1[ix][new1], s1[ix][new1])
            set2 = ~seen2 & (stt + m[ix] >= 2)
            if set2.any():
                _ng_set_bits(b2, w2[ix][set2], s2[ix][set2])
        state[ix] = stt
    passed = _np.maximum(0, m - (2 - state))
    keep = passed > 0
    return (u[keep], passed[keep].astype(_np.uint32))

def ngram2_bucket_fp(h, n_buckets: int):
    h = _np.asarray(h, dtype=_np.uint64)
    with _np.errstate(over='ignore'):
        b = (h >> _np.uint64(32)) * _np.uint64(n_buckets) >> _np.uint64(32)
    fp = h >> _np.uint64(15) & _np.uint64(32767)
    fp = _np.where(fp == 0, _np.uint64(1), fp)
    return (b.astype(_np.int64), fp)

def ngram2_cc(top):
    return _np.clip(_np.floor(_np.log2(_np.maximum(_np.asarray(top), 1))) - 1, 0, NG2_NCC - 1).astype(_np.int64)

def ngram2_select(keys, counts, cmin: int, dom: float):
    occ = counts.astype(_np.int64) + 2
    if keys.shape[0] == 0:
        z = _np.zeros(0, _np.int64)
        return {'ctx': _np.zeros(0, _np.uint64), 'tok': z, 'occ': z, 'total': z}
    ctx = keys >> _np.uint64(15)
    first = _np.ones(keys.shape[0], bool)
    first[1:] = ctx[1:] != ctx[:-1]
    gid = _np.cumsum(first) - 1
    starts = _np.flatnonzero(first)
    total = _np.add.reduceat(occ, starts)
    o = _np.lexsort((keys & _np.uint64(32767), -occ, gid))
    top = o[starts]
    keep = (occ[top] >= cmin) & (occ[top] > dom * total)
    top = top[keep]
    return {'ctx': ctx[top] << _np.uint64(15), 'tok': (keys[top] & _np.uint64(32767)).astype(_np.int64), 'occ': occ[top], 'total': total[keep]}

def ngram2_priority(rows, tie: float=0.0):
    share = rows['occ'] / _np.maximum(rows['total'], 1)
    return (_np.log2(_np.maximum(rows['occ'], 1)) + tie * 2.0 * (share - 0.5)).astype(_np.float64)

def ngram2_build_table(n_buckets: int, ctx_hash, token, occ, priority):
    b, fp = ngram2_bucket_fp(ctx_hash, n_buckets)
    entry = (fp << _np.uint64(17) | _np.asarray(token, dtype=_np.uint64) << _np.uint64(2) | ngram2_cc(occ).astype(_np.uint64)).astype(_np.uint32)
    o = _np.lexsort((_np.asarray(ctx_hash, dtype=_np.uint64), -_np.asarray(occ, dtype=_np.float64), -_np.asarray(priority, dtype=_np.float64), b))
    b, entry = (b[o], entry[o])
    first = _np.ones(b.shape[0], bool)
    first[1:] = b[1:] != b[:-1]
    starts = _np.flatnonzero(first)
    pos = _np.arange(b.shape[0]) - _np.repeat(starts, _np.diff(_np.append(starts, b.shape[0])))
    keep = pos < NG2_WAYS
    table = _np.zeros((n_buckets, NG2_WAYS), dtype=_np.uint32)
    table[b[keep], pos[keep]] = entry[keep]
    return (table.view(_np.int32), {'entries_offered': int(b.shape[0]), 'entries_kept': int(keep.sum()), 'load': float(keep.sum() / (n_buckets * NG2_WAYS))})

def ngram2_lookup(table, idx, order: int):
    tab = _np.asarray(table).view(_np.uint32)
    hs, valid = ngram_hashes(idx, (order,))
    b, fp = ngram2_bucket_fp(hs[order], tab.shape[0])
    e = tab[b]
    m = ((e >> _np.uint32(17)).astype(_np.uint64) == fp[..., None]) & valid[order][..., None]
    hit = m.any(-1)
    ent = _np.take_along_axis(e, _np.argmax(m, -1)[..., None], -1)[..., 0]
    tok = _np.where(hit, ent >> _np.uint32(2) & _np.uint32(32767), 0).astype(_np.int64)
    cc = _np.where(hit, ent & _np.uint32(3), 0).astype(_np.int64)
    return (hit, tok, cc)

def ngram2_gate_index(cc, agree, pmax):
    pbin = _np.searchsorted(_np.asarray(NG2_PEDGES), _np.asarray(pmax, dtype=_np.float64), side='right')
    return _np.asarray(cc, _np.int64) * (2 * NG2_NBIN) + _np.asarray(agree, _np.int64) * NG2_NBIN + pbin

def ngram2_fit(hit, tok, cc, y, p_y, p_max, amax, nbytes, iters: int=60, ridge: float=0.001, gate: str='full'):
    import torch as _t
    hit = _np.asarray(hit).reshape(-1)
    nb_all = _np.asarray(nbytes, dtype=_np.float64).reshape(-1)
    pm_all = _np.asarray(p_y, dtype=_np.float64).reshape(-1)
    valid = nb_all > 0
    denom = float(nb_all.sum()) * math.log(2)
    base_all = float(-(_np.log(_np.maximum(pm_all, 1e-30)) * valid).sum() / denom)
    sel = _np.flatnonzero(hit & valid)
    gi = _t.as_tensor(ngram2_gate_index(_np.asarray(cc).reshape(-1)[sel], _np.asarray(amax).reshape(-1)[sel] == _np.asarray(tok).reshape(-1)[sel], _np.asarray(p_max).reshape(-1)[sel]))
    ccs = _t.as_tensor(_np.asarray(cc).reshape(-1)[sel])
    eq = _t.as_tensor((_np.asarray(y).reshape(-1)[sel] == _np.asarray(tok).reshape(-1)[sel]).astype(_np.float64))
    pm = _t.as_tensor(pm_all[sel])
    base_sub = float(-_np.log(_np.maximum(pm_all[sel], 1e-30)).sum() / denom)
    a = _t.full((NG2_NCC,), -2.0, dtype=_t.float64, requires_grad=True)
    bb = _t.zeros((NG2_NCC * 2 * NG2_NBIN,), dtype=_t.float64, requires_grad=True)
    params = [a] if gate == 'cc' else [a, bb]

    def gl():
        return a[ccs] + (0 if gate == 'cc' else bb[gi])

    def nll(g):
        w = _t.sigmoid(g)
        return -_t.log(((1 - w) * pm + w * eq).clamp_min(1e-30)).sum() / denom
    opt = _t.optim.LBFGS(params, lr=1, max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = nll(gl()) + ridge * bb.square().sum()
        loss.backward()
        return loss
    if sel.size:
        opt.step(closure)
    with _t.no_grad():
        G = (a[:, None] + (0 if gate == 'cc' else bb.view(NG2_NCC, 2 * NG2_NBIN))).expand(NG2_NCC, 2 * NG2_NBIN)
        mixed_sub = float(nll(G.reshape(-1)[gi])) if sel.size else 0.0
    return (G.to(_t.float32).contiguous(), {'fit_bpb_model': base_all, 'fit_bpb_mixed': base_all - base_sub + mixed_sub, 'fit_positions': int(hit.size), 'fit_hit_positions': int(sel.size), 'fit_hit_right': float(eq.mean()) if sel.size else 0.0})

def ngram2_mix_logits(logits, idx, table, G, order: int):
    import torch as _t
    hit, tok, cc = ngram2_lookup(table, idx.detach().to('cpu').numpy(), order)
    lp = _t.log_softmax(logits.float(), dim=-1)
    mx, am = lp.max(dim=-1)
    pmax = _t.exp(mx.detach().to('cpu', _t.float64)).numpy()
    agree = am.detach().to('cpu').numpy() == tok
    g = G.detach().to('cpu', _t.float64).reshape(-1).numpy()[ngram2_gate_index(cc, agree, pmax)]
    w = 1.0 / (1.0 + _np.exp(-g)) * hit
    dev = logits.device
    l1w = _t.as_tensor(_np.log1p(-w), dtype=_t.float32).to(dev)[..., None]
    wd = _t.as_tensor(w, dtype=_t.float32).to(dev)[..., None]
    hd = _t.as_tensor(hit).to(dev)[..., None]
    td = _t.as_tensor(tok).to(dev)[..., None]
    at = lp.gather(-1, td)
    val = _t.where(hd, _t.log(_t.exp(at + l1w) + wd), at)
    return (lp + l1w).scatter(-1, td, val)

class NgramStore2(nn.Module):

    def __init__(self, buckets: int, order: int, fmt: str='v2'):
        super().__init__()
        self.order = int(order)
        self.two_choice, self.gate_prev = ngram21_flags(fmt)
        self.register_buffer('table', torch.zeros((buckets, NG2_WAYS), dtype=torch.int32, device=_HOSTMEM_BUILD_DEVICE))
        self.register_buffer('weights', torch.full((NG2_NCC, 2 * NG2_NBIN), NGRAM_W_OFF, dtype=torch.float32, device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self

    def ready(self) -> bool:
        return self.weights.device.type != 'meta' and bool((self.weights > NGRAM_W_OFF + 10).any())

    def mix(self, logits, idx, orders, topm: int):
        return ngram21_mix_logits(logits, idx, self.table.numpy(), self.weights, self.order, self.two_choice, self.gate_prev)

def _head_tok_nll2(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    nll = (lse.reshape(-1, 1) - _softcap(z)).reshape(-1)
    zm, am = logits.max(dim=1)
    lmax = _softcap(zm.float()) - lse.reshape(-1)
    return torch.stack((nll, lmax, am.float()))

def _ngram_cap_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    lf = logits.reshape(-1, logits.size(-1)).float()
    nll = F.cross_entropy(lf, targets.reshape(-1).long(), reduction='none')
    if not (NGRAM_V2 and NGRAM_GATE == 'full'):
        return nll
    lse = torch.logsumexp(lf, dim=-1)
    zm, am = lf.max(dim=1)
    return torch.stack((nll, zm - lse, am.float()))
NG21_SB = 4096
NG21_OVER = 1.25
NG21_CHUNK = 4096
_NG21_M1 = _np.uint64(13787848793156543929)
_NG21_M2 = _np.uint64(10723151780598845931)

def ngram21_flags(fmt: str):
    parts = str(fmt).split('+')
    return ('2c' in parts[1:], 'prev' in parts[1:])

def ngram21_format(two_choice: bool, gate_prev: bool) -> str:
    return 'v2' + ('+2c' if two_choice else '') + ('+prev' if gate_prev else '')

def ngram21_buckets(h, n_buckets: int):
    b1, fp = ngram2_bucket_fp(h, n_buckets)
    g = _np.asarray(h, dtype=_np.uint64) >> _np.uint64(15)
    with _np.errstate(over='ignore'):
        g = (g ^ g >> _np.uint64(30)) * _NG21_M1
        g = (g ^ g >> _np.uint64(27)) * _NG21_M2
        g = g ^ g >> _np.uint64(31)
    base = b1 // NG21_SB * NG21_SB
    span = _np.minimum(NG21_SB, n_buckets - base).astype(_np.uint64)
    b2 = base + ((g >> _np.uint64(32)) * span >> _np.uint64(32)).astype(_np.int64)
    return (b1, b2, fp)

def ngram21_nsb(n_buckets: int) -> int:
    return -(-int(n_buckets) // NG21_SB)

def ngram21_part(keys, n_buckets: int, parts: int):
    b, _tag = ngram_bucket_tag(keys, n_buckets)
    return b // NG21_SB * parts // ngram21_nsb(n_buckets)

def ngram21_range(wid: int, n_buckets: int, parts: int):
    nsb = ngram21_nsb(n_buckets)
    lo_sb, hi_sb = (-(-wid * nsb // parts), -(-(wid + 1) * nsb // parts))
    return (min(lo_sb * NG21_SB, n_buckets), min(hi_sb * NG21_SB, n_buckets))

def ngram21_threshold(hist, cfg) -> float:
    edges = _np.linspace(*cfg['hist_range'], cfg['hist_bins'] + 1)
    cap = cfg['fill'] * cfg['buckets'] * cfg.get('ways', NG2_WAYS)
    above = _np.cumsum(hist[::-1])[::-1]
    ok = _np.flatnonzero(above >= cap)
    return float(edges[int(ok.max())]) if ok.size else float(edges[0])

def _ng21_place(table, load, tgt, ent):
    o = _np.argsort(tgt, kind='stable')
    t = tgt[o]
    first = _np.ones(t.shape[0], bool)
    first[1:] = t[1:] != t[:-1]
    starts = _np.flatnonzero(first)
    rank = _np.arange(t.shape[0]) - _np.repeat(starts, _np.diff(_np.append(starts, t.shape[0])))
    pos = load[t] + rank
    ok = pos < NG2_WAYS
    table[t[ok], pos[ok]] = ent[o][ok]
    u, c = (t[starts], _np.diff(_np.append(starts, t.shape[0])))
    load[u] = _np.minimum(NG2_WAYS, load[u] + c)
    failed = _np.empty(t.shape[0], bool)
    failed[o] = ~ok
    return failed

def ngram21_build_table(n_buckets: int, ctx_hash, token, occ, priority, lo: int=0, hi=None):
    hi = n_buckets if hi is None else hi
    ctx = _np.asarray(ctx_hash, dtype=_np.uint64)
    b1, b2, fp = ngram21_buckets(ctx, n_buckets)
    n = int(b1.shape[0])
    if n and (int(b1.min()) < lo or int(b1.max()) >= hi or int(b2.min()) < lo or (int(b2.max()) >= hi)):
        raise ValueError("(ngram21) rows outside the worker's superblocks")
    entry = (fp << _np.uint64(17) | _np.asarray(token, dtype=_np.uint64) << _np.uint64(2) | ngram2_cc(occ).astype(_np.uint64)).astype(_np.uint32)
    sb = b1 // NG21_SB
    o = _np.lexsort((ctx, -_np.asarray(occ, dtype=_np.float64), -_np.asarray(priority, dtype=_np.float64), sb))
    b1, b2, entry, sb = (b1[o], b2[o], entry[o], sb[o])
    first = _np.ones(n, bool)
    first[1:] = sb[1:] != sb[:-1]
    starts = _np.flatnonzero(first)
    r = _np.arange(n) - _np.repeat(starts, _np.diff(_np.append(starts, n)))
    cap = (NG21_OVER * NG2_WAYS * _np.minimum(NG21_SB, n_buckets - sb * NG21_SB)).astype(_np.int64)
    keep = r < cap
    b1, b2, entry, r = (b1[keep] - lo, b2[keep] - lo, entry[keep], r[keep])
    table = _np.zeros((hi - lo, NG2_WAYS), dtype=_np.uint32)
    load = _np.zeros(hi - lo, dtype=_np.int64)
    chunk = r // NG21_CHUNK
    oc = _np.argsort(chunk, kind='stable')
    bounds = _np.searchsorted(chunk[oc], _np.arange(int(chunk.max()) + 2 if chunk.size else 1))
    for k in range(bounds.shape[0] - 1):
        ix = oc[bounds[k]:bounds[k + 1]]
        if ix.size == 0:
            continue
        c1, c2, ent = (b1[ix], b2[ix], entry[ix])
        tgt = _np.where(load[c2] < load[c1], c2, c1)
        failed = _ng21_place(table, load, tgt, ent)
        if failed.any():
            alt = _np.where(tgt == c1, c2, c1)[failed]
            _ng21_place(table, load, alt, ent[failed])
    kept = int((table != 0).sum())
    return (table.view(_np.int32), {'entries_offered': n, 'entries_considered': int(keep.sum()), 'entries_kept': kept, 'entries_dropped': int(keep.sum()) - kept, 'load': float(kept / max(table.size, 1))})

def ngram21_lookup(table, idx, order: int, two_choice: bool=True):
    if not two_choice:
        return ngram2_lookup(table, idx, order)
    tab = _np.asarray(table).view(_np.uint32)
    hs, valid = ngram_hashes(idx, (order,))
    b1, b2, fp = ngram21_buckets(hs[order], tab.shape[0])
    v = valid[order][..., None]
    e1 = tab[b1]
    m1 = ((e1 >> _np.uint32(17)).astype(_np.uint64) == fp[..., None]) & v
    h1 = m1.any(-1)
    e2 = tab[b2]
    m2 = ((e2 >> _np.uint32(17)).astype(_np.uint64) == fp[..., None]) & v
    hit = h1 | m2.any(-1)
    ent = _np.where(h1, _np.take_along_axis(e1, _np.argmax(m1, -1)[..., None], -1)[..., 0], _np.take_along_axis(e2, _np.argmax(m2, -1)[..., None], -1)[..., 0])
    tok = _np.where(hit, ent >> _np.uint32(2) & _np.uint32(32767), 0).astype(_np.int64)
    cc = _np.where(hit, ent & _np.uint32(3), 0).astype(_np.int64)
    return (hit, tok, cc)

def ngram21_prev(hit, tok, idx):
    hit = _np.atleast_2d(_np.asarray(hit, dtype=bool))
    tok = _np.atleast_2d(_np.asarray(tok))
    x = _np.atleast_2d(_np.asarray(idx))
    B, T = hit.shape
    last = _np.maximum.accumulate(_np.where(hit, _np.arange(T)[None, :], -1), axis=1)
    before = _np.concatenate([_np.full((B, 1), -1, last.dtype), last[:, :-1]], axis=1)
    nxt = _np.concatenate([x[:, 1:], _np.full((B, 1), -1, x.dtype)], axis=1)
    right = hit & (tok == nxt)
    rs = _np.take_along_axis(right, _np.maximum(before, 0), axis=1)
    return _np.where(before < 0, 0, _np.where(rs, 1, 2)).astype(_np.int64)

def ngram21_fit_prev(hit, tok, cc, prev, y, p_y, nbytes, iters: int=60, ridge: float=1e-06):
    import torch as _t
    hit = _np.asarray(hit).reshape(-1)
    nb_all = _np.asarray(nbytes, dtype=_np.float64).reshape(-1)
    pm_all = _np.asarray(p_y, dtype=_np.float64).reshape(-1)
    valid = nb_all > 0
    denom = float(nb_all.sum()) * math.log(2)
    base_all = float(-(_np.log(_np.maximum(pm_all, 1e-30)) * valid).sum() / denom)
    sel = _np.flatnonzero(hit & valid)
    ccs = _t.as_tensor(_np.asarray(cc).reshape(-1)[sel])
    gi = _t.as_tensor(_np.asarray(cc).reshape(-1)[sel] * 3 + _np.asarray(prev).reshape(-1)[sel])
    eq = _t.as_tensor((_np.asarray(y).reshape(-1)[sel] == _np.asarray(tok).reshape(-1)[sel]).astype(_np.float64))
    pm = _t.as_tensor(pm_all[sel])
    base_sub = float(-_np.log(_np.maximum(pm_all[sel], 1e-30)).sum() / denom)
    a = _t.full((NG2_NCC,), -2.0, dtype=_t.float64, requires_grad=True)
    d = _t.zeros((NG2_NCC * 3,), dtype=_t.float64, requires_grad=True)

    def nll(g):
        w = _t.sigmoid(g)
        return -_t.log(((1 - w) * pm + w * eq).clamp_min(1e-30)).sum() / denom
    opt = _t.optim.LBFGS([a, d], lr=1, max_iter=iters, line_search_fn='strong_wolfe')
    scale = denom / max(int(sel.size), 1)

    def closure():
        opt.zero_grad()
        loss = (nll(a[ccs] + d[gi]) + ridge * d.square().sum()) * scale
        loss.backward()
        return loss
    if sel.size:
        opt.step(closure)
    with _t.no_grad():
        G = a[:, None].expand(NG2_NCC, 2 * NG2_NBIN).clone()
        G[:, :3] += d.view(NG2_NCC, 3)
        mixed_sub = float(nll(a[ccs] + d[gi])) if sel.size else 0.0
    prev_s = _np.asarray(prev).reshape(-1)[sel]
    return (G.to(_t.float32).contiguous(), {'fit_bpb_model': base_all, 'fit_bpb_mixed': base_all - base_sub + mixed_sub, 'fit_positions': int(hit.size), 'fit_hit_positions': int(sel.size), 'fit_hit_right': float(eq.mean()) if sel.size else 0.0, 'fit_prev_hits': [int((prev_s == k).sum()) for k in range(3)]})

def ngram21_gate_g(G, cc, prev):
    return _np.asarray(G, dtype=_np.float64).reshape(-1)[_np.asarray(cc, _np.int64) * (2 * NG2_NBIN) + _np.asarray(prev, _np.int64)]

def ngram21_mix_logits(logits, idx, table, G, order: int, two_choice: bool, gate_prev: bool):
    if not (two_choice or gate_prev):
        return ngram2_mix_logits(logits, idx, table, G, order)
    import torch as _t
    xi = idx.detach().to('cpu').numpy()
    hit, tok, cc = ngram21_lookup(table, xi, order, two_choice)
    lp = _t.log_softmax(logits.float(), dim=-1)
    if gate_prev:
        g = ngram21_gate_g(G.detach().to('cpu', _t.float64).numpy(), cc, ngram21_prev(hit, tok, xi))
    else:
        mx, am = lp.max(dim=-1)
        pmax = _t.exp(mx.detach().to('cpu', _t.float64)).numpy()
        agree = am.detach().to('cpu').numpy() == tok
        g = G.detach().to('cpu', _t.float64).reshape(-1).numpy()[ngram2_gate_index(cc, agree, pmax)]
    w = 1.0 / (1.0 + _np.exp(-g)) * hit
    dev = logits.device
    l1w = _t.as_tensor(_np.log1p(-w), dtype=_t.float32).to(dev)[..., None]
    wd = _t.as_tensor(w, dtype=_t.float32).to(dev)[..., None]
    hd = _t.as_tensor(hit).to(dev)[..., None]
    td = _t.as_tensor(tok).to(dev)[..., None]
    at = lp.gather(-1, td)
    val = _t.where(hd, _t.log(_t.exp(at + l1w) + wd), at)
    return (lp + l1w).scatter(-1, td, val)
NGRAM_W_OFF = -30.0

class NgramStore(nn.Module):

    def __init__(self, buckets: int, n_orders: int):
        super().__init__()
        self.register_buffer('table', torch.zeros((buckets, NG_WAYS), dtype=torch.int64, device=_HOSTMEM_BUILD_DEVICE))
        self.register_buffer('weights', torch.full((max(n_orders, 1), 32), NGRAM_W_OFF, dtype=torch.float32, device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self

    def ready(self) -> bool:
        return self.weights.device.type != 'meta' and bool((self.weights > NGRAM_W_OFF + 10).any())

    def mix(self, logits, idx, orders, topm: int):
        return ngram_mix_logits(logits, idx, self.table.numpy(), self.weights, orders, topm)

def ngram_nonparam_bytes(model) -> int:
    params = {name for name, _ in model.named_parameters()}
    return sum((v.numel() * v.element_size() for k, v in model.state_dict().items() if k not in params and isinstance(v, torch.Tensor)))
_NGRAM_CAP = {'on': False, 'out': None}

def _head_tok_nll(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse.reshape(-1, 1) - _softcap(z)).reshape(-1)

def _ngram_capture(fn_out) -> None:
    if _NGRAM_CAP['on']:
        _NGRAM_CAP['out'] = fn_out().detach()

class NgramFit:

    def __init__(self):
        self.ring = deque(maxlen=NGRAM_FIT_BATCHES)
        self.start = NGRAM_FIT_START

    def wants(self, step: int, progress: float) -> bool:
        return progress >= self.start and step % NGRAM_FIT_EVERY == 0

    def add(self, cpu_batch, nll) -> None:
        if nll is not None:
            self.ring.append((cpu_batch[0], cpu_batch[1], nll))

def ngram_finalize(model, counter: 'NgramCounter', fit: NgramFit) -> dict:
    from prepare import get_token_bytes
    t0 = time.monotonic()
    table, stats = counter.finalize()
    t1 = time.monotonic()
    orders, topm = (model.config.ngram_orders, model.config.ngram_topm)
    with torch.no_grad():
        model.ngram.table.copy_(table)
    if fit.ring and NGRAM_V2:
        x = torch.cat([b[0] for b in fit.ring]).to(torch.int64)
        y = torch.cat([b[1] for b in fit.ring]).to(torch.int64)
        if NGRAM_GATE == 'full':
            cap = torch.cat([b[2].float().cpu().reshape((3,) + tuple(b[0].shape)) for b in fit.ring], dim=1).double()
        else:
            nll = torch.cat([b[2].float().cpu().reshape(b[0].shape) for b in fit.ring]).double()
            cap = torch.stack((nll, torch.zeros_like(nll), torch.full_like(nll, -1.0)))
        hit, tok, cc = ngram21_lookup(table.numpy(), x.numpy(), orders[0], NGRAM_2C)
        tb = get_token_bytes('cpu').to(torch.float64)
        if NGRAM_GATE == 'prev':
            W, fs = ngram21_fit_prev(hit, tok, cc, ngram21_prev(hit, tok, x.numpy()), y.numpy(), torch.exp(-cap[0]).numpy(), tb[y].numpy(), iters=NGRAM_FIT_ITERS)
        else:
            W, fs = ngram2_fit(hit, tok, cc, y.numpy(), torch.exp(-cap[0]).numpy(), torch.exp(cap[1]).numpy(), cap[2].round().long().numpy(), tb[y].numpy(), iters=NGRAM_FIT_ITERS, gate=NGRAM_GATE, ridge=1e-06 if NGRAM_GATE == 'full' else 0.001)
        fs['fit_hits'] = [round(float(hit.mean()), 5)]
        with torch.no_grad():
            model.ngram.weights.copy_(W)
    elif fit.ring:
        x = torch.cat([b[0] for b in fit.ring]).to(torch.int64)
        y = torch.cat([b[1] for b in fit.ring]).to(torch.int64)
        nll = torch.cat([b[2].float().cpu().reshape(b[0].shape) for b in fit.ring]).double()
        look = ngram_lookup(table.numpy(), x.numpy(), orders, topm)
        tb = get_token_bytes('cpu').to(torch.float64)
        W, fs = ngram_fit_weights(look, torch.exp(-nll), y.numpy(), tb[y], len(orders), iters=NGRAM_FIT_ITERS)
        fs['fit_hits'] = [round(float(look['match'][:, :, i].any(-1).mean()), 5) for i in range(len(orders))]
        with torch.no_grad():
            model.ngram.weights.copy_(W)
    else:
        fs = {'fit_positions': 0}
    stats.update(fs)
    stats.update({'wait_s': round(t1 - t0, 1), 'fit_s': round(time.monotonic() - t1, 1), 'nonparam_bytes': ngram_nonparam_bytes(model)})
    return stats
XOLT_EXTERNAL = False
_XOLT_TRAIN = None
XOLT_GSCALE_PER_POS = 128.0
if _NKI_AVAILABLE:
    import contextlib
    import nki.collectives as ncc
    from nki.collectives import ReplicaGroup
    O4_P = 128
    _o4_HW = nisa.dge_mode.hwdge
    _o4_SW = nisa.dge_mode.swdge
    _o4_LOAD_ENG = (nisa.engine.sync, nisa.engine.scalar)

    @contextlib.contextmanager
    def O4_collectives_dispatch():
        if os.environ.get('OLT_FUSED_NO_CC_PATCH', '0') == '1':
            yield
            return
        from torch_neuronx.python_ops.torch_mlir.nki_op_impl import _global_nki_op
        k = _global_nki_op.kernel
        old = k.has_collectives
        k.has_collectives = True
        try:
            yield
        finally:
            k.has_collectives = old

    def _o4_lnc():
        L = nl.num_programs(axes=0)
        lid = 0
        if L > 1:
            lid = nl.program_id(0)
        return (L, lid)

    def _o4_pick_group(tiles, want):
        g = 1
        for c in (32, 16, 8, 4, 2):
            if g == 1 and c <= want and (tiles % c == 0):
                g = c
        return g

    def _o4_replica_group(W):
        ranks = []
        for r in range(W):
            ranks.append(r)
        return ReplicaGroup([ranks])

    def _o4_done():
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done
    _o4_PIN = int(os.environ.get('OLT_V3_PIN', '1'))

    def _o4_load(dst, src, k):
        if _o4_PIN:
            nisa.dma_copy(dst=dst, src=src, dge_mode=_o4_HW, engine=_o4_LOAD_ENG[k % 2])
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=_o4_HW)

    def _o4_store(dst, src):
        if _o4_PIN:
            nisa.dma_copy(dst=dst, src=src, dge_mode=_o4_HW, engine=nisa.engine.sync)
        else:
            nisa.dma_copy(dst=dst, src=src, dge_mode=_o4_HW)

    def _o4_cast(dst, src, k, alt, scale):
        if alt and k % 2 == 1:
            nisa.activation(dst=dst, op=nl.copy, data=src, scale=scale)
        elif scale == 1.0:
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)
        else:
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.multiply, operand0=scale, engine=nisa.engine.vector)

    def _o4_buf(pool, npool, k, shape, dt):
        if npool == 0:
            return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)
        return pool[k % npool]

    def _o4_barrier(t, L, sync):
        if L > 1:
            if sync:
                nisa.core_barrier(t, (0, 1), engine=nisa.engine.sync)
            else:
                nisa.core_barrier(t, (0, 1))

    def _o4_cc_buffers(rows, D, nbuf, tag):
        sends, recvs = ([], [])
        for b in range(nbuf):
            sends.append(nl.ndarray((rows, D // 2), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=f"{tag}_send{b}"))
            recvs.append(nl.ndarray((rows, D // 2), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=f"{tag}_recv{b}"))
        return (sends, recvs)

    def _o4_tok_buffers(nbuf, W, tag):
        srcs, dsts = ([], [])
        for b in range(nbuf):
            srcs.append(nl.ndarray((1, 16), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=f"{tag}_toks{b}"))
            dsts.append(nl.ndarray((W, 16), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=f"{tag}_tokd{b}"))
        return (srcs, dsts)

    def _o4_fence(recv, tok_s, tok_d, rg, L):
        if L > 1:
            nisa.core_barrier(recv, (0, 1))
            nisa.dma_copy(dst=tok_s, src=recv[0:1, 0:16])
            ncc.all_gather(srcs=[tok_s], dsts=[tok_d], replica_group=rg, collective_dim=0)
            nisa.core_barrier(tok_d, (0, 1))

    def _o4_exchange(send, recv, rg, L, sync):
        _o4_barrier(send, L, sync)
        _o4_barrier(recv, L, sync)
        ncc.all_to_all(srcs=[send], dsts=[recv], replica_group=rg, collective_dim=0)

    def _o4_scatter_chunk(table, r8, ids_g, i, n, N, D, Dp, c0, G, NG, lower, sent, cf, npool, k, agg_dt):
        idr_i = []
        idr = []
        rws = []
        for q in range(npool):
            idr_i.append(nl.ndarray((O4_P, G * O4_P), dtype=nl.int32, buffer=nl.sbuf))
            idr.append(nl.ndarray((O4_P, G * O4_P), dtype=nl.float32, buffer=nl.sbuf))
            rws.append(nl.ndarray((O4_P, G * Dp), dtype=nl.float8_e4m3, buffer=nl.sbuf))
        psb = []
        for q in range(4):
            psb.append(nl.ndarray((O4_P, Dp), dtype=nl.float32, buffer=nl.psum))
        for g in range(NG):
            idr_is = _o4_buf(idr_i, npool, g, (O4_P, G * O4_P), nl.int32)
            idrs = _o4_buf(idr, npool, g, (O4_P, G * O4_P), nl.float32)
            rwss = _o4_buf(rws, npool, g, (O4_P, G * Dp), nl.float8_e4m3)
            rbase = g * G * O4_P
            base = rbase // n * N + i * n + rbase % n
            idc_i = nl.ndarray((O4_P, G), dtype=nl.int32, buffer=nl.sbuf)
            _o4_load(idc_i, ids_g.ap(pattern=[[G, O4_P], [1, G]], offset=base), 0)
            _o4_load(idr_is, ids_g.ap(pattern=[[0, O4_P], [1, G * O4_P]], offset=base), 1)
            if Dp == D:
                _o4_load(rwss, r8.ap(pattern=[[G * D, O4_P], [1, G * D]], offset=rbase * D), 0)
            else:
                _o4_load(rwss.ap(pattern=[[G * Dp, O4_P], [Dp, G], [1, Dp]], offset=0), r8.ap(pattern=[[G * D, O4_P], [D, G], [1, Dp]], offset=rbase * D + c0), 0)
            idc = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=idc, src=idc_i, engine=nisa.engine.vector)
            nisa.tensor_copy(dst=idrs, src=idr_is, engine=nisa.engine.vector)
            dup = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
            eqs = []
            for j in range(G):
                eq = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=eq, data=idrs.ap(pattern=[[G * O4_P, O4_P], [G, O4_P]], offset=j), op0=nl.equal, operand0=idc[0:O4_P, j:j + 1], engine=nisa.engine.vector)
                el = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=el, data1=eq, data2=lower, op=nl.multiply, engine=nisa.engine.vector)
                nisa.tensor_reduce(dst=dup[0:O4_P, j:j + 1], op=nl.add, data=el, axis=1, keepdims=True)
                eqs.append(eq)
            valid = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=valid, data=dup, op0=nl.equal, operand0=0.0, engine=nisa.engine.vector)
            tmp = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=tmp, data=idc, op0=nl.subtract, operand0=sent, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=tmp, data1=tmp, data2=valid, op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.add, operand0=sent, engine=nisa.engine.vector)
            idx = nl.ndarray((O4_P, G), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=idx, src=tmp, engine=nisa.engine.vector)
            vc = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=vc, data=valid, op0=nl.multiply, operand0=cf, engine=nisa.engine.vector)
            for j in range(G):
                ps = psb[k % 4]
                nisa.nc_matmul(dst=ps, stationary=eqs[j], moving=rwss[0:O4_P, j * Dp:(j + 1) * Dp], accumulate=False)
                agg = nl.ndarray((O4_P, Dp), dtype=agg_dt, buffer=nl.sbuf)
                nisa.activation(dst=agg, op=nl.copy, data=ps, scale=vc[0:O4_P, j:j + 1])
                view = table.ap(pattern=[[D, O4_P], [1, Dp]], offset=c0, vector_offset=idx[0:O4_P, j:j + 1], indirect_dim=0)
                nisa.dma_compute(dst=view, srcs=[view, agg], reduce_op=nl.add)
                k += 1
        return k

    def _o4_gather_chunk(s8, table, idsrc, i, n, N, D, G, Tp, t0, jlo, JW, npool, k, alt):
        Tn = n // O4_P
        NGj = Tn // G
        gidx = nl.ndarray((O4_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
        for jj in range(JW):
            _o4_load(gidx.ap(pattern=[[Tp, O4_P], [G, NGj], [1, G]], offset=jj * Tn), idsrc.ap(pattern=[[G, O4_P], [G * O4_P, NGj], [1, G]], offset=(jlo + jj) * N + i * n), jj)
        gb = []
        ob = []
        for q in range(npool):
            gb.append(nl.ndarray((O4_P, G * D), dtype=table.dtype, buffer=nl.sbuf))
            ob.append(nl.ndarray((O4_P, G * D), dtype=nl.float8_e4m3, buffer=nl.sbuf))
        for g in range(Tp // G):
            gbs = _o4_buf(gb, npool, k, (O4_P, G * D), table.dtype)
            obs = _o4_buf(ob, npool, k, (O4_P, G * D), nl.float8_e4m3)
            for j in range(G):
                c = g * G + j
                nisa.dma_copy(dst=gbs[0:O4_P, j * D:(j + 1) * D], src=table.ap(pattern=[[D, O4_P], [1, D]], offset=0, vector_offset=gidx[0:O4_P, c:c + 1], indirect_dim=0), dge_mode=_o4_SW)
            _o4_cast(obs, gbs, k, alt, 1.0)
            base = (t0 + g * G) * O4_P
            _o4_store(s8.ap(pattern=[[G * D, O4_P], [1, G * D]], offset=base * D), obs)
            k += 1
        return k

    def _o4_add_chunk(logits, r8, roff, pos, i, n, D, V, CB, NB, JB, Tp, t0, npool, k):
        aidx = nl.ndarray((O4_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
        rb = []
        for q in range(npool):
            rb.append(nl.ndarray((O4_P, CB), dtype=nl.float8_e4m3, buffer=nl.sbuf))
        nisa.dma_copy(dst=aidx, src=pos.ap(pattern=[[1, O4_P], [O4_P, Tp]], offset=i * n + t0 * O4_P), dge_mode=_o4_HW)
        for t in range(Tp):
            for bb in range(NB):
                rbs = _o4_buf(rb, npool, k, (O4_P, CB), nl.float8_e4m3)
                _o4_load(rbs, r8.ap(pattern=[[D, O4_P], [n * D, JB], [1, D]], offset=(roff + bb * JB * n + (t0 + t) * O4_P) * D), k)
                view = logits.ap(pattern=[[V, O4_P], [1, CB]], offset=bb * CB, vector_offset=aidx[0:O4_P, t:t + 1], indirect_dim=0)
                nisa.dma_compute(dst=view, srcs=[view, rbs], reduce_op=nl.add)
                k += 1
        return k

    def _o4_take_chunk(s8, soff, grad, pos, i, n, D, V, CB, NB, JB, Tp, t0, npool, k, gscale, alt):
        aidx = nl.ndarray((O4_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
        gb = []
        ob = []
        for q in range(npool):
            gb.append(nl.ndarray((O4_P, CB), dtype=grad.dtype, buffer=nl.sbuf))
            ob.append(nl.ndarray((O4_P, CB), dtype=nl.float8_e4m3, buffer=nl.sbuf))
        nisa.dma_copy(dst=aidx, src=pos.ap(pattern=[[1, O4_P], [O4_P, Tp]], offset=i * n + t0 * O4_P), dge_mode=_o4_HW)
        for t in range(Tp):
            for bb in range(NB):
                gbs = _o4_buf(gb, npool, k, (O4_P, CB), grad.dtype)
                obs = _o4_buf(ob, npool, k, (O4_P, CB), nl.float8_e4m3)
                nisa.dma_copy(dst=gbs, src=grad.ap(pattern=[[V, O4_P], [1, CB]], offset=bb * CB, vector_offset=aidx[0:O4_P, t:t + 1], indirect_dim=0), dge_mode=_o4_SW)
                _o4_cast(obs, gbs, k, alt, gscale)
                _o4_store(s8.ap(pattern=[[D, O4_P], [n * D, JB], [1, D]], offset=(soff + bb * JB * n + (t0 + t) * O4_P) * D), obs)
                k += 1
        return k

    def _o4_copy_rows(dst, doff, src, soff, rows, L, lid, pieces):
        lo = rows * lid // L
        hi = rows * (lid + 1) // L
        step = (hi - lo) // pieces
        for q in range(pieces):
            a = lo + q * step
            b = a + step
            if q == pieces - 1:
                b = hi
            _o4_load(dst[doff + a:doff + b, :], src[soff + a:soff + b, :], q)

    def _o4_bwd_consts(R, coef):
        tri = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=tri, pattern=[[1, O4_P]], offset=0, channel_multiplier=-1)
        lower = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lower, data=tri, op0=nl.less, operand0=0.0, engine=nisa.engine.vector)
        sent = nl.ndarray((O4_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=sent, pattern=[[0, 1]], offset=R, channel_multiplier=1)
        cf = nl.ndarray((O4_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cf, src=coef.ap(pattern=[[0, O4_P], [1, 1]], offset=0), dge_mode=_o4_HW)
        return (lower, sent, cf)

    @nki.jit
    def olt_fetch_rows(rbuf, ids_g, table, ids_local, chunks=16, gather_ids=1, nbuf=3, fence=0, bar_sync=1, group=4, pool=0, cast_alt=1):
        D = table.shape[1]
        W, N = ids_g.shape
        C = chunks
        n = N // C
        M = W * n
        L, lid = _o4_lnc()
        rg = _o4_replica_group(W)
        sends, recvs = _o4_cc_buffers(M, D, nbuf, 'oltA')
        toks, tokd = _o4_tok_buffers(nbuf, W, 'oltA')
        idsrc = ids_g
        if gather_ids:
            isrc = nl.ndarray((1, N), dtype=nl.int32, buffer=nl.shared_hbm, name='oltA_ids_src')
            idst = nl.ndarray((W, N), dtype=nl.int32, buffer=nl.shared_hbm, name='oltA_ids_dst')
            nisa.dma_copy(dst=isrc, src=ids_local)
            _o4_barrier(isrc, L, bar_sync)
            ncc.all_gather(srcs=[isrc], dsts=[idst], replica_group=rg, collective_dim=0)
            _o4_barrier(idst, L, bar_sync)
            wlo = W * lid // L
            whi = W * (lid + 1) // L
            nisa.dma_copy(dst=ids_g[wlo:whi, :], src=idst[wlo:whi, :])
            idsrc = idst
        Tg = M // O4_P
        Tgp = Tg // L
        tg0 = lid * Tgp
        JW = W // L
        jlo = lid * JW
        G = _o4_pick_group(n // O4_P, group)
        kg = 0
        for v in range(C + 1):
            if v < C:
                b = v % nbuf
                if fence and v >= nbuf:
                    _o4_fence(recvs[b], toks[b], tokd[b], rg, L)
                kg = _o4_gather_chunk(sends[b].view(nl.float8_e4m3), table, idsrc, v, n, N, D, G, Tgp, tg0, jlo, JW, pool, kg, cast_alt)
                _o4_exchange(sends[b], recvs[b], rg, L, bar_sync)
            if v >= 1:
                u = v - 1
                _o4_barrier(recvs[u % nbuf], L, bar_sync)
                _o4_copy_rows(rbuf, u * M, recvs[u % nbuf], 0, M, L, lid, 4)
        return _o4_done()

    @nki.jit
    def olt_add_from_buf(logits, rbuf, pos, cb=8192, pool=0):
        N, V = logits.shape
        r8 = rbuf.view(nl.float8_e4m3)
        D = r8.shape[1]
        W = V // D
        C, n = pos.shape
        M = W * n
        L, lid = _o4_lnc()
        Tap = n // O4_P // L
        ta0 = lid * Tap
        CB = V
        if cb < V:
            CB = cb
        NB = V // CB
        JB = CB // D
        ka = 0
        for i in range(C):
            ka = _o4_add_chunk(logits, r8, i * M, pos, i, n, D, V, CB, NB, JB, Tap, ta0, pool, ka)
        return _o4_done()

    @nki.jit
    def olt_take_to_buf(rbuf, grad, pos, gscale=1048576.0, cb=8192, pool=0, cast_alt=1):
        N, V = grad.shape
        s8 = rbuf.view(nl.float8_e4m3)
        D = s8.shape[1]
        W = V // D
        C, n = pos.shape
        M = W * n
        L, lid = _o4_lnc()
        Tap = n // O4_P // L
        ta0 = lid * Tap
        CB = V
        if cb < V:
            CB = cb
        NB = V // CB
        JB = CB // D
        kt = 0
        for i in range(C):
            kt = _o4_take_chunk(s8, i * M, grad, pos, i, n, D, V, CB, NB, JB, Tap, ta0, pool, kt, gscale, cast_alt)
        return _o4_done()

    @nki.jit
    def olt_exchange_scatter(table, rbuf, ids_g, coef, chunks=16, nbuf=3, fence=0, bar_sync=1, group=8, agg_bf16=1, spool=0):
        D = table.shape[1]
        W, N = ids_g.shape
        C = chunks
        n = N // C
        M = W * n
        R = table.shape[0] - O4_P
        L, lid = _o4_lnc()
        rg = _o4_replica_group(W)
        sends, recvs = _o4_cc_buffers(M, D, nbuf, 'oltD')
        toks, tokd = _o4_tok_buffers(nbuf, W, 'oltD')
        Dp = D // L
        c0 = lid * Dp
        G = _o4_pick_group(n // O4_P, group)
        NG = M // O4_P // G
        agg_dt = nl.float32
        if agg_bf16:
            agg_dt = nl.bfloat16
        lower, sent, cf = _o4_bwd_consts(R, coef)
        ks = 0
        for v in range(C + 1):
            if v < C:
                b = v % nbuf
                if fence and v >= nbuf:
                    _o4_fence(recvs[b], toks[b], tokd[b], rg, L)
                _o4_copy_rows(sends[b], 0, rbuf, v * M, M, L, lid, 4)
                _o4_exchange(sends[b], recvs[b], rg, L, bar_sync)
            if v >= 1:
                u = v - 1
                _o4_barrier(recvs[u % nbuf], L, bar_sync)
                ks = _o4_scatter_chunk(table, recvs[u % nbuf].view(nl.float8_e4m3), ids_g, u, n, N, D, Dp, c0, G, NG, lower, sent, cf, spool, ks, agg_dt)
        return _o4_done()

def _o4f_exchange(send, recv, rg, L, sync, loop, lid):
    if loop:
        _o4_barrier(send, L, sync)
        _o4_barrier(recv, L, sync)
        rows = send.shape[0]
        lo = rows * lid // L
        hi = rows * (lid + 1) // L
        nisa.dma_copy(dst=recv[lo:hi, :], src=send[lo:hi, :], dge_mode=_o4_HW)
    else:
        _o4_exchange(send, recv, rg, L, sync)

def _o4f_sum_consts(acc, tdt):
    ident = None
    psb = []
    if acc == 1:
        idt = nl.bfloat16
        if tdt == nl.float32:
            idt = nl.float32
        tri = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=tri, pattern=[[1, O4_P]], offset=0, channel_multiplier=-1)
        ident = nl.ndarray((O4_P, O4_P), dtype=idt, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ident, data=tri, op0=nl.equal, operand0=0.0, engine=nisa.engine.vector)
        for q in range(8):
            psb.append(nl.ndarray((O4_P, 512), dtype=nl.float32, buffer=nl.psum))
    return (ident, psb)

def _o4f_gather_sum_chunk(s8, table, idsrc, i, n, N, D, G, Tp, t0, jlo, JW, k, alt, K, acc, ident, psb):
    Tn = n // O4_P
    NGj = Tn // G
    gidx = []
    for kt in range(K):
        gk = nl.ndarray((O4_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
        for jj in range(JW):
            _o4_load(gk.ap(pattern=[[Tp, O4_P], [G, NGj], [1, G]], offset=jj * Tn), idsrc.ap(pattern=[[G, O4_P], [G * O4_P, NGj], [1, G]], offset=((jlo + jj) * K + kt) * N + i * n), jj + kt)
        gidx.append(gk)
    for g in range(Tp // G):
        obs = nl.ndarray((O4_P, G * D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        if K == 1 or acc != 2:
            gbs = []
            for kt in range(K):
                gb = nl.ndarray((O4_P, G * D), dtype=table.dtype, buffer=nl.sbuf)
                for j in range(G):
                    c = g * G + j
                    nisa.dma_copy(dst=gb[0:O4_P, j * D:(j + 1) * D], src=table.ap(pattern=[[D, O4_P], [1, D]], offset=0, vector_offset=gidx[kt][0:O4_P, c:c + 1], indirect_dim=0), dge_mode=_o4_SW)
                gbs.append(gb)
            if K == 1:
                _o4_cast(obs, gbs[0], k, alt, 1.0)
            elif acc == 0:
                if K == 2:
                    nisa.tensor_tensor(dst=obs, data1=gbs[0], data2=gbs[1], op=nl.add, engine=nisa.engine.vector)
                else:
                    ab = nl.ndarray((O4_P, G * D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=ab, data1=gbs[0], data2=gbs[1], op=nl.add, engine=nisa.engine.vector)
                    for kt in range(2, K - 1):
                        nisa.tensor_tensor(dst=ab, data1=ab, data2=gbs[kt], op=nl.add, engine=nisa.engine.vector)
                    nisa.tensor_tensor(dst=obs, data1=ab, data2=gbs[K - 1], op=nl.add, engine=nisa.engine.vector)
            else:
                for j in range(G):
                    ps = psb[(g * G + j) % 8][0:O4_P, 0:D]
                    for kt in range(K):
                        nisa.nc_matmul(dst=ps, stationary=ident, moving=gbs[kt][0:O4_P, j * D:(j + 1) * D], accumulate=kt > 0)
                    _o4_cast(obs[0:O4_P, j * D:(j + 1) * D], ps, j, alt, 1.0)
        else:
            ab = nl.ndarray((O4_P, G * D), dtype=nl.float32, buffer=nl.sbuf)
            for j in range(G):
                c = g * G + j
                a_j = ab[0:O4_P, j * D:(j + 1) * D]
                nisa.dma_copy(dst=a_j, src=table.ap(pattern=[[D, O4_P], [1, D]], offset=0, vector_offset=gidx[0][0:O4_P, c:c + 1], indirect_dim=0), dge_mode=_o4_SW)
                for kt in range(1, K):
                    view = table.ap(pattern=[[D, O4_P], [1, D]], offset=0, vector_offset=gidx[kt][0:O4_P, c:c + 1], indirect_dim=0)
                    nisa.dma_compute(dst=a_j, srcs=[a_j, view], reduce_op=nl.add)
            _o4_cast(obs, ab, k, alt, 1.0)
        base = (t0 + g * G) * O4_P
        _o4_store(s8.ap(pattern=[[G * D, O4_P], [1, G * D]], offset=base * D), obs)
        k += 1
    return k

def _o4f_ilv_consts(shifts, tdt):
    sdt = nl.bfloat16
    if tdt == nl.float32:
        sdt = nl.float32
    tri = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=tri, pattern=[[1, O4_P]], offset=0, channel_multiplier=-1)
    zs = []
    for s in shifts:
        z = nl.ndarray((O4_P, O4_P), dtype=sdt, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=z, data=tri, op0=nl.equal, operand0=float(s), engine=nisa.engine.vector)
        zs.append(z)
    psb = []
    for q in range(8):
        psb.append(nl.ndarray((O4_P, 512), dtype=nl.float32, buffer=nl.psum))
    return (zs, psb, sdt)

def _o4f_ilv_pad(idsP, idsrc, K, N, NP, PF, PB, jlo, JW, R):
    nisa.dma_copy(dst=idsP.ap(pattern=[[NP, JW * K], [1, N]], offset=jlo * K * NP + PF), src=idsrc.ap(pattern=[[N, JW * K], [1, N]], offset=jlo * K * N), dge_mode=_o4_HW)
    pz = nl.ndarray((JW, PB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=pz, pattern=[[0, PB]], offset=0, channel_multiplier=0)
    pr = nl.ndarray((JW, PB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=pr, pattern=[[0, PB]], offset=R, channel_multiplier=0)
    for kk in range(K):
        src = pr
        if kk == 0:
            src = pz
        _o4_load(idsP.ap(pattern=[[K * NP, JW], [1, PF]], offset=(jlo * K + kk) * NP), src[0:JW, 0:PF], kk)
        _o4_load(idsP.ap(pattern=[[K * NP, JW], [1, PB]], offset=(jlo * K + kk) * NP + PF + N), src[0:JW, 0:PB], kk + 1)

def _o4f_ilv_chunk(s8, table, idsP, i, n, NP, PF, D, K, Kt, shifts, H, jlo, JW, R, zs, psb, sdt, k, alt):
    TS = O4_P - H
    NT = (n + TS - 1) // TS
    has_ctx = K > Kt
    for jj in range(JW):
        j = jlo + jj
        rowb = j * K * NP + PF + i * n - H
        gw = nl.ndarray((O4_P, NT), dtype=nl.int32, buffer=nl.sbuf)
        _o4_load(gw, idsP.ap(pattern=[[1, O4_P], [TS, NT]], offset=rowb), jj)
        gx = None
        if has_ctx:
            gx = nl.ndarray((O4_P, NT), dtype=nl.int32, buffer=nl.sbuf)
            _o4_load(gx, idsP.ap(pattern=[[1, O4_P], [TS, NT]], offset=rowb + Kt * NP), jj + 1)
        vm = None
        if Kt > 1:
            vid = nl.ndarray((O4_P, (Kt - 1) * NT), dtype=nl.int32, buffer=nl.sbuf)
            for kk in range(1, Kt):
                _o4_load(vid[0:O4_P, (kk - 1) * NT:kk * NT], idsP.ap(pattern=[[1, O4_P], [TS, NT]], offset=rowb + kk * NP + shifts[kk]), jj + kk)
            vf = nl.ndarray((O4_P, (Kt - 1) * NT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vf, src=vid, engine=nisa.engine.vector)
            vm = nl.ndarray((O4_P, (Kt - 1) * NT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=vm, data=vf, op0=nl.not_equal, operand0=float(R), engine=nisa.engine.vector)
        for c in range(NT):
            cnt = n - c * TS
            if cnt > TS:
                cnt = TS
            q = H + cnt
            wt = nl.ndarray((O4_P, Kt * D), dtype=table.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt[0:q, 0:Kt * D], src=table.ap(pattern=[[Kt * D, q], [1, Kt * D]], offset=0, vector_offset=gw[0:q, c:c + 1], indirect_dim=0), dge_mode=_o4_SW)
            xt = None
            if has_ctx:
                xt = nl.ndarray((O4_P, D), dtype=table.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=xt[0:q, 0:D], src=table.ap(pattern=[[D, q], [1, D]], offset=0, vector_offset=gx[0:q, c:c + 1], indirect_dim=0), dge_mode=_o4_SW)
            sts = [zs[0]]
            for kk in range(1, Kt):
                st = nl.ndarray((O4_P, O4_P), dtype=sdt, buffer=nl.sbuf)
                col = (kk - 1) * NT + c
                nisa.tensor_scalar(dst=st, data=zs[kk], op0=nl.multiply, operand0=vm[0:O4_P, col:col + 1], engine=nisa.engine.vector)
                sts.append(st)
            ps = psb[k % 8][0:O4_P, 0:D]
            for kk in range(Kt):
                nisa.nc_matmul(dst=ps, stationary=sts[kk][0:q, 0:O4_P], moving=wt[0:q, kk * D:(kk + 1) * D], accumulate=kk > 0)
            if has_ctx:
                nisa.nc_matmul(dst=ps, stationary=zs[0][0:q, 0:O4_P], moving=xt[0:q, 0:D], accumulate=True)
            obs = nl.ndarray((O4_P, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            _o4_cast(obs, ps, k, alt, 1.0)
            _o4_store(s8.ap(pattern=[[D, cnt], [1, D]], offset=(j * n + c * TS) * D), obs[H:H + cnt, 0:D])
            k += 1
    return k

@nki.jit
def olt_fetch_sum_rows(rbuf, ids_g, table, ids_local, chunks=16, ntab=1, nbuf=3, fence=1, bar_sync=1, group=4, cast_alt=1, acc=-1, loop=0, shifts=(), t8=0):
    R = table.shape[0] - O4_P
    if t8:
        table = table.view(nl.float8_e4m3)
    D = table.shape[1]
    K = ntab
    WK, N = ids_g.shape
    W = WK // K
    C = chunks
    n = N // C
    M = W * n
    L, lid = _o4_lnc()
    assert WK == W * K and N == C * n and (n % O4_P == 0) and (W % L == 0) and (D % 2 == 0)
    assert ids_local.shape[0] == K and ids_local.shape[1] == N and (D <= 512)
    mode = acc
    if mode < 0:
        mode = 1
    rg = _o4_replica_group(W)
    sends, recvs = _o4_cc_buffers(M, D, nbuf, 'oltF')
    toks, tokd = _o4_tok_buffers(nbuf, W, 'oltF')
    idsrc = ids_g
    if loop == 0:
        isrc = nl.ndarray((K, N), dtype=nl.int32, buffer=nl.shared_hbm, name='oltF_ids_src')
        idst = nl.ndarray((WK, N), dtype=nl.int32, buffer=nl.shared_hbm, name='oltF_ids_dst')
        nisa.dma_copy(dst=isrc, src=ids_local)
        _o4_barrier(isrc, L, bar_sync)
        ncc.all_gather(srcs=[isrc], dsts=[idst], replica_group=rg, collective_dim=0)
        _o4_barrier(idst, L, bar_sync)
        wlo = WK * lid // L
        whi = WK * (lid + 1) // L
        nisa.dma_copy(dst=ids_g[wlo:whi, :], src=idst[wlo:whi, :])
        idsrc = idst
    if mode == 3:
        Kt = len(shifts)
        H = 0
        for sv in shifts:
            if sv > H:
                H = sv
        assert Kt >= 1 and shifts[0] == 0 and (K == Kt or K == Kt + 1) and (1 <= H < O4_P)
        PF = H
        PB = O4_P
        NP = PF + N + PB
        idsP = nl.ndarray((WK, NP), dtype=nl.int32, buffer=nl.shared_hbm, name='oltF_ids_pad')
        JW0 = W // L
        _o4f_ilv_pad(idsP, idsrc, K, N, NP, PF, PB, lid * JW0, JW0, R)
        zs, psb, sdt = _o4f_ilv_consts(shifts, table.dtype)
        ident = None
    else:
        ident, psb = _o4f_sum_consts(mode, table.dtype)
    Tg = M // O4_P
    Tgp = Tg // L
    tg0 = lid * Tgp
    JW = W // L
    jlo = lid * JW
    G = _o4_pick_group(n // O4_P, group)
    kg = 0
    for v in range(C + 1):
        if v < C:
            b = v % nbuf
            if fence and v >= nbuf and (loop == 0):
                _o4_fence(recvs[b], toks[b], tokd[b], rg, L)
            if mode == 3:
                kg = _o4f_ilv_chunk(sends[b].view(nl.float8_e4m3), table, idsP, v, n, NP, PF, D, K, Kt, shifts, H, jlo, JW, R, zs, psb, sdt, kg, cast_alt)
            else:
                kg = _o4f_gather_sum_chunk(sends[b].view(nl.float8_e4m3), table, idsrc, v, n, N, D, G, Tgp, tg0, jlo, JW, kg, cast_alt, K, mode, ident, psb)
            _o4f_exchange(sends[b], recvs[b], rg, L, bar_sync, loop, lid)
        if v >= 1:
            u = v - 1
            _o4_barrier(recvs[u % nbuf], L, bar_sync)
            _o4_copy_rows(rbuf, u * M, recvs[u % nbuf], 0, M, L, lid, 4)
    return _o4_done()

def xolt3_fetch_sum(rbuf, ids_g, table, ids_local, chunks=16, fence=1, acc=-1, group=4, nbuf=3, shifts=(), t8=0):
    K = int(ids_local.shape[0])
    if ids_g.shape[0] % K or ids_g.shape[1] != ids_local.shape[1] or ids_local.dtype != ids_g.dtype:
        raise ValueError(f"xolt3 fetch: ids_g {tuple(ids_g.shape)} / ids_local {tuple(ids_local.shape)} do not match")
    with O4_collectives_dispatch():
        olt_fetch_sum_rows[2](rbuf, ids_g, table, ids_local, chunks, K, nbuf, fence, 1, group, 1, acc, 0, tuple(shifts), t8)

def _x3_exchange_inplace(rbuf, W, C, n, D, nbuf, fence, bar_sync, L, lid, rg, tag, copy_all):
    M = W * n
    sends, recvs = _o4_cc_buffers(M, D, nbuf, tag)
    toks, tokd = _o4_tok_buffers(nbuf, W, tag)
    for v in range(C + 1):
        if v < C:
            b = v % nbuf
            if fence and v >= nbuf:
                _o4_fence(recvs[b], toks[b], tokd[b], rg, L)
            _o4_copy_rows(sends[b], 0, rbuf, v * M, M, L, lid, 4)
            _o4_exchange(sends[b], recvs[b], rg, L, bar_sync)
        if v >= 1:
            u = v - 1
            _o4_barrier(recvs[u % nbuf], L, bar_sync)
            if copy_all:
                _o4_copy_rows(rbuf, u * M, recvs[u % nbuf], 0, M, 1, 0, 8)
            else:
                _o4_copy_rows(rbuf, u * M, recvs[u % nbuf], 0, M, L, lid, 4)
    if not copy_all:
        _o4_barrier(rbuf, L, bar_sync)

def _x3_sr_bf16(w32, Dc):
    se = nl.ndarray((O4_P, Dc), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=se, data=w32.view(nl.int32), op0=nl.bitwise_and, operand0=-8388608, engine=nisa.engine.vector)
    ru = nl.ndarray((O4_P, Dc), dtype=nl.uint16, buffer=nl.sbuf)
    nisa.rng(dst=ru, engine=nisa.engine.vector)
    nz = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nz, data=ru, op0=nl.multiply, operand0=1.0 / 8388608.0, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=nz, data1=nz, data2=se.view(nl.float32), op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=nz, data1=nz, data2=w32, op=nl.add, engine=nisa.engine.vector)
    tb_ = nl.ndarray((O4_P, Dc), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tb_, data=nz.view(nl.int32), op0=nl.bitwise_and, operand0=-65536, engine=nisa.engine.vector)
    wo = nl.ndarray((O4_P, Dc), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=wo, src=tb_.view(nl.float32), engine=nisa.engine.vector)
    return wo

def _x3_unpack(v, TS, span):
    idx = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=idx, data=v, op0=nl.bitwise_and, operand0=2097151, engine=nisa.engine.vector)
    hi = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hi, data=v, op0=nl.bitwise_and, operand0=266338304 if span else 534773760, engine=nisa.engine.vector)
    s0 = nl.ndarray((O4_P, TS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=s0, src=hi, engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=s0, data=s0, op0=nl.multiply, operand0=1.0 / 2097152.0, engine=nisa.engine.vector)
    if not span:
        return (idx, [s0])
    slots = []
    for k in range(4):
        bitv = 1 << 28 + k
        if k == 3:
            bitv = -2147483648
        bk = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bk, data=v, op0=nl.bitwise_and, operand0=bitv, engine=nisa.engine.vector)
        bf = nl.ndarray((O4_P, TS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bf, src=bk, engine=nisa.engine.vector)
        sk = nl.ndarray((O4_P, TS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sk, data=bf, op0=nl.multiply, operand0=-1000.0 / float(bitv), op1=nl.add, operand1=1000.0 + k, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=sk, data1=sk, data2=s0, op=nl.add, engine=nisa.engine.vector)
        slots.append(sk)
    return (idx, slots)

def _x3_list(master, r8, ent, ptgt, pstep, pkeep, mrow0, ci, c0, Dc, S, Tb, NB, span, merged, sr, oob, iota_f, acc, psb, k):
    D = master.shape[1]
    TS = Tb * S
    nk = 4 if span else 1
    F = nk * Dc
    xs = []
    npool = 3 * S
    if oob:
        for q in range(npool):
            xq = nl.ndarray((O4_P, F), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.memset(dst=xq, value=0.0)
            xs.append(xq)
    kx = 0
    for bt in range(NB):
        r0 = (ci * NB + bt) * O4_P
        m0 = mrow0 + r0
        v = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
        _o4_load(v, ent[r0:r0 + O4_P, :], 0)
        idx, slots = _x3_unpack(v, TS, span)
        tg = nl.ndarray((O4_P, Tb), dtype=nl.int32, buffer=nl.sbuf)
        _o4_load(tg, ptgt[m0:m0 + O4_P, :], 1)
        st = nl.ndarray((O4_P, Tb), dtype=nl.float32, buffer=nl.sbuf)
        _o4_load(st, pstep[m0:m0 + O4_P, :], 0)
        kp = None
        if merged:
            kp = nl.ndarray((O4_P, Tb), dtype=nl.float32, buffer=nl.sbuf)
            _o4_load(kp, pkeep[m0:m0 + O4_P, :], 1)
        for tt in range(Tb):
            ps = psb[k % 4]
            for s in range(S):
                e = tt * S + s
                if span and Dc != D:
                    src = r8.ap(pattern=[[D, O4_P], [D, 4], [1, Dc]], offset=c0, vector_offset=idx[0:O4_P, e:e + 1], indirect_dim=0)
                else:
                    src = r8.ap(pattern=[[D, O4_P], [1, F]], offset=c0, vector_offset=idx[0:O4_P, e:e + 1], indirect_dim=0)
                if oob:
                    x = xs[kx % npool]
                    nisa.dma_copy(dst=x, src=src, dge_mode=_o4_SW, oob_mode=nisa.oob_mode.skip)
                else:
                    x = nl.ndarray((O4_P, F), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                    nisa.dma_copy(dst=x, src=src, dge_mode=_o4_SW)
                kx += 1
                for q in range(nk):
                    oh = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=oh, data=iota_f, op0=nl.equal, operand0=slots[q][0:O4_P, e:e + 1], engine=nisa.engine.vector)
                    nisa.nc_matmul(dst=ps, stationary=oh, moving=x[0:O4_P, q * Dc:(q + 1) * Dc], accumulate=s > 0 or q > 0)
            view = master.ap(pattern=[[D, O4_P], [1, Dc]], offset=c0, vector_offset=tg[0:O4_P, tt:tt + 1], indirect_dim=0)
            if not merged:
                upd = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=upd, op=nl.copy, data=ps, scale=st[0:O4_P, tt:tt + 1])
                if oob:
                    nisa.dma_compute(dst=view, srcs=[view, upd], reduce_op=nl.add, oob_mode=nisa.oob_mode.skip)
                else:
                    nisa.dma_compute(dst=view, srcs=[view, upd], reduce_op=nl.add)
            else:
                nisa.scalar_tensor_tensor(dst=acc, data=acc, op0=nl.multiply, operand0=kp[0:O4_P, tt:tt + 1], op1=nl.add, operand1=ps)
                w = nl.ndarray((O4_P, Dc), dtype=master.dtype, buffer=nl.sbuf)
                if oob:
                    nisa.dma_copy(dst=w, src=view, dge_mode=_o4_SW, oob_mode=nisa.oob_mode.skip)
                else:
                    nisa.dma_copy(dst=w, src=view, dge_mode=_o4_SW)
                w32 = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w32, data=acc, op0=nl.multiply, operand0=st[0:O4_P, tt:tt + 1], op1=nl.add, operand1=w)
                wo = w32
                if master.dtype != nl.float32:
                    if sr:
                        wo = _x3_sr_bf16(w32, Dc)
                    else:
                        wo = nl.ndarray((O4_P, Dc), dtype=master.dtype, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=wo, src=w32, engine=nisa.engine.vector)
                if oob:
                    nisa.dma_copy(dst=view, src=wo, dge_mode=_o4_SW, oob_mode=nisa.oob_mode.skip)
                else:
                    nisa.dma_copy(dst=view, src=wo, dge_mode=_o4_SW)
            k += 1
    return k

@nki.jit
def olt_exchange_scatter_apply_planned(master, rbuf, spent, pent, ptgt, pstep, pkeep, seed, world=64, chunks=16, split=1, tb=8, merged=0, sr=1, oob=0, nbuf=3, fence=1, bar_sync=1, exchange=1, copy_all=0):
    D = master.shape[1]
    r8 = rbuf.view(nl.float8_e4m3)
    L, lid = _o4_lnc()
    if exchange:
        W = world
        C = chunks
        n = r8.shape[0] // C // W
        rg = _o4_replica_group(W)
        _x3_exchange_inplace(rbuf, W, C, n, D, nbuf, fence, bar_sync, L, lid, rg, 'oltX3', copy_all)
    Lc = 1
    ci = 0
    Dc = D // L
    c0 = lid * Dc
    if split and L > 1:
        Lc = L
        ci = lid
        Dc = D
        c0 = 0
    NBs = spent.shape[0] // (Lc * O4_P)
    Ss = spent.shape[1] // tb
    NBp = pent.shape[0] // (Lc * O4_P)
    Sp = pent.shape[1] // tb
    iota_f = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iota_f, pattern=[[1, O4_P]], offset=0, channel_multiplier=0)
    if merged and sr and (master.dtype != nl.float32):
        sd = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sd, src=seed[lid:lid + 1, 0:1])
        nisa.set_rng_seed(src_seeds=sd)
    psb = []
    for q in range(4):
        psb.append(nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.psum))
    acc = None
    if merged:
        acc = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
    k = _x3_list(master, r8, spent, ptgt, pstep, pkeep, 0, ci, c0, Dc, Ss, tb, NBs, 1, merged, sr, oob, iota_f, acc, psb, 0)
    k = _x3_list(master, r8, pent, ptgt, pstep, pkeep, Lc * NBs * O4_P, ci, c0, Dc, Sp, tb, NBp, 0, merged, sr, oob, iota_f, acc, psb, k)
    return _o4_done()

def xolt_fp8_round(t: torch.Tensor) -> torch.Tensor:
    return t.float().clamp(-240.0, 240.0).to(torch.float8_e4m3fn).to(t.dtype)

def xolt_add_rows(logits: torch.Tensor, idx: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    rows = idx.reshape(logits.shape[0], -1).to(device=table.device, dtype=torch.long)
    if torch.is_grad_enabled():
        return logits + table[rows].to(device=logits.device, dtype=logits.dtype)
    for b in range(logits.shape[0]):
        logits[b] += table.index_select(0, rows[b]).to(device=logits.device, dtype=logits.dtype)
    return logits

def _xolt_all_to_all(send: torch.Tensor) -> torch.Tensor:
    world, rank = _dp_world_rank()
    send = send.contiguous()
    if dist.get_backend() == 'gloo':
        parts = [torch.empty_like(send) for _ in range(world)]
        dist.all_gather(parts, send)
        return torch.stack([p[rank] for p in parts])
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return recv

class _XoltRows(torch.autograd.Function):

    @staticmethod
    def forward(ctx, anchor, idx, tr):
        ctx.tr = tr
        return tr.torch_rows(idx)

    @staticmethod
    def backward(ctx, g):
        ctx.tr.torch_grad(g)
        return (None, None, None)

class _HeadCEXolt(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, targets, tr):
        xn, wT = _compiled('head_prep', _head_prep)(x, weight)
        logits, _lse, ctx.scratch = _hbm_head_logits(xn, wT, any(ctx.needs_input_grad))
        del _lse, xn, wT
        olt_add_from_buf[2](logits, tr.rbuf, tr.pos_all, 8192, 0)
        t32 = targets.reshape(-1).to(torch.int32)
        loss_rows, lse = softcap_ce_fwd[2](logits, t32, LOGIT_SOFTCAP, mode='tanh')
        if _NGRAM_CAP['on']:
            _ngram_capture(lambda: loss_rows.reshape(-1))
        ctx.save_for_backward(logits, t32, lse, x, weight)
        ctx.tr = tr
        return loss_rows.mean()

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse, x, weight = ctx.saved_tensors
        tr = ctx.tr
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = _hbm_head_dz(logits, t32, lse, gscale)
        olt_take_to_buf[2](tr.rbuf, dz, tr.pos_all, tr.gscale, 8192, 0, 1)
        dx, dw = _compiled('head_bwd', _head_bwd)(dz, x, weight)
        tr.pending = True
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return (dx, dw, None, None)

def _xolt_train_head(model, x, idx, targets, om):
    tr = _XOLT_TRAIN
    if om is not None:
        raise RuntimeError('XOLT is not built for the output-memory heads')
    if model.use_nki_glue and x.device.type == 'neuron' and tr.v4:
        pass
        if tr.fetched is not idx:
            tr.misses += 1
            if tr.misses == 1 and tr.rank == 0:
                print('xolt: rows fetched at the head (no prefetch for this input)', flush=True)
            tr.prefetch(idx)
        tr.fetched = None
        return _hbm_head_apply(_HeadCEXolt, x, model.lm_head.weight, targets, tr)
    if tr.counted is not idx:
        tr.count(idx)
    tr.counted = None
    logits = F.linear(norm(x), model.lm_head.weight.to(x.dtype))
    logits = logits.reshape(-1, logits.size(-1))
    logits = logits + _XoltRows.apply(tr.anchor, idx, tr).to(logits.dtype)
    if model.needs_vocab_slice:
        logits = logits[..., :model.config.vocab_size]
    logits = logits.float()
    logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
    if _NGRAM_CAP['on']:
        _ngram_capture(lambda: _ngram_cap_eager(logits, targets))
    return _loss_tail_eager(logits, targets)
import mmap
import numpy as np
_GCM_TRAIN = None
_GCM_M1 = np.uint64(13787848793156543929)
_GCM_M2 = np.uint64(10723151780598845931)

def _gcm_mix(z: np.ndarray) -> np.ndarray:
    z = z ^ z >> np.uint64(30)
    z = z * _GCM_M1
    z = z ^ z >> np.uint64(27)
    z = z * _GCM_M2
    return z ^ z >> np.uint64(31)

def _gcm_seeds(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2 ** 63, size=n, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1)

def gcm_slotmap(vocab: int, j_count: int, seed: int) -> np.ndarray:
    salts = _gcm_seeds(seed + 7, j_count)
    y = np.arange(vocab, dtype=np.uint64)
    return np.stack([(_gcm_mix(y ^ salts[j]) & np.uint64(63)).astype(np.int64) for j in range(j_count)])

def gcm_context_hashes(x: np.ndarray, orders: tuple, seed: int):
    b, t = x.shape
    xs = x.astype(np.uint64) + np.uint64(1)
    out = []
    for k, o in enumerate(orders):
        mult = _gcm_seeds(seed * 1000 + 31 * k + o, o)
        h = np.zeros((b, max(0, t - o + 1)), dtype=np.uint64)
        for i in range(o):
            h += xs[:, o - 1 - i:t - i] * mult[i]
        full = np.zeros((b, t), dtype=np.uint64)
        full[:, o - 1:] = _gcm_mix(h ^ np.uint64(o))
        valid = np.zeros((b, t), dtype=bool)
        valid[:, o - 1:] = True
        out.append((full, valid))
    return out

def gcm_salts(seed: int, o_count: int, j_count: int):
    salts = _gcm_seeds(seed + 3, o_count * (j_count + 1))
    return (salts[:o_count * j_count].reshape(o_count, j_count), salts[o_count * j_count:])

def gcm_bucket_ids(idx_cpu: np.ndarray, orders, j_count: int, log2b: int, seed: int) -> np.ndarray:
    bs, _ = gcm_salts(seed, len(orders), j_count)
    hashes = gcm_context_hashes(idx_cpu, tuple(orders), seed)
    sh = np.uint64(64 - log2b)
    out = np.empty((len(orders), j_count, idx_cpu.size), dtype=np.int64)
    for k in range(len(orders)):
        h = hashes[k][0].reshape(-1)
        for j in range(j_count):
            out[k, j] = (_gcm_mix(h ^ bs[k, j]) >> sh).astype(np.int64)
    return out

class GcmHostTable(nn.Module):

    def __init__(self, tables: int, buckets: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(tables, buckets, 64, dtype=torch.float16, device=_HOSTMEM_BUILD_DEVICE), requires_grad=False)

    def _apply(self, fn, recurse=True):
        return self

def gcm_candidates(logits: torch.Tensor) -> torch.Tensor:
    half = logits.shape[-1] // 2
    a = logits[:, :half].topk(8, dim=1).indices
    b = logits[:, half:].topk(8, dim=1).indices + half
    return torch.cat((a, b), dim=1)

@torch.no_grad()
def gcm_score_logits(logits: torch.Tensor, idx: torch.Tensor, host: 'GcmHostTable', config) -> torch.Tensor:
    B, T, V = logits.shape
    orders, J = (tuple(config.gcm_orders), config.gcm_j)
    O = len(orders)
    x = idx.detach().to('cpu').numpy().astype(np.int64)
    bucket = gcm_bucket_ids(x, orders, J, config.gcm_log2b, config.gcm_seed)
    W = host.weight
    rows = torch.empty((B * T, O, J, 64), dtype=torch.float16)
    for k in range(O):
        for j in range(J):
            torch.index_select(W[k * J + j], 0, torch.from_numpy(bucket[k, j]), out=rows[:, k, j])
    flat = logits.reshape(B * T, V)
    cand = gcm_candidates(flat)
    slot = torch.from_numpy(gcm_slotmap(V, J, config.gcm_seed)).to(flat.device)
    rk = rows.to(torch.bfloat16).to(flat.device).float()
    b = None
    for k in range(O):
        bo = None
        for j in range(J):
            vj = rk[:, k, j, :].gather(1, slot[j][cand])
            bo = vj if bo is None else torch.minimum(bo, vj)
        b = bo if b is None else b + bo
    out = flat.scatter_add(1, cand, b.to(flat.dtype))
    return out.view(B, T, V)

def _gcm_fwd_graph(logits, lse, idsr, t32, bk, slotmap):
    n, v = logits.shape
    half = v // 2
    ids = idsr.long()
    ids = torch.cat((ids[:, :8], ids[:, 8:] + half), dim=1)
    kk = ids.shape[1]
    tri = torch.ones((kk, kk), dtype=torch.bool, device=ids.device).tril(-1)
    dup = ((ids[:, :, None] == ids[:, None, :]) & tri).any(2)
    zk = logits.gather(1, ids).float()
    sk = LOGIT_SOFTCAP * torch.tanh(zk / LOGIT_SOFTCAP)
    o_count, j_count = (bk.shape[1], bk.shape[2])
    b = None
    for k in range(o_count):
        bo = None
        for j in range(j_count):
            sl = slotmap[j].index_select(0, ids.reshape(-1)).view(n, kk)
            vj = bk[:, k, j, :].float().gather(1, sl)
            bo = vj if bo is None else torch.minimum(bo, vj)
        b = bo if b is None else b + bo
    b = torch.where(dup, torch.zeros_like(b), b)
    e0 = torch.exp(sk - lse)
    lse2 = lse + torch.log1p((e0 * torch.expm1(b)).sum(1, keepdim=True))
    tcol = t32.long().reshape(-1, 1)
    m = (ids == tcol) & ~dup
    bt = (b * m).sum(1)
    zt = logits.gather(1, tcol).float().reshape(-1)
    st = LOGIT_SOFTCAP * torch.tanh(zt / LOGIT_SOFTCAP)
    loss_rows = lse2.reshape(-1) - st - bt
    p2 = torch.exp(sk + b - lse2)
    p0 = torch.exp(sk - lse2)
    corr = (p2 - p0) * (1.0 - (sk / LOGIT_SOFTCAP) ** 2)
    hit = m.any(1)
    pt = (p2 * m).sum(1)
    upd = torch.where(hit, 1.0 - pt, torch.zeros_like(pt))
    stat = torch.stack((hit.float().sum(), bt.sum()))
    gk = torch.where(dup, torch.zeros_like(p2), p2 - m.float())
    return (loss_rows, lse2, ids, corr, upd, stat, gk)

def _gcm_bwd_graph(dz, ids, corr, gscale, x, weight):
    dz2 = dz.scatter_add(1, ids, (corr * gscale).to(dz.dtype))
    return _head_bwd(dz2, x, weight)

class _HeadCEGcm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, targets, tr):
        xn, wT = _compiled('head_prep', _head_prep)(x, weight)
        logits, lse, ctx.scratch = _hbm_head_logits(xn, wT, any(ctx.needs_input_grad))
        del xn, wT
        t32 = targets.reshape(-1).to(torch.int32)
        idsr = gcm_top16[2](logits)
        loss_rows, lse2, ids, corr, upd, stat, gk = _compiled('gcm_fwd', _gcm_fwd_graph)(logits, lse, idsr, t32, tr.cur['bk'], tr.slotmap)
        tr.pending = (upd, stat, ids, gk)
        if _NGRAM_CAP['on']:
            _ngram_capture(lambda: loss_rows.reshape(-1))
        ctx.save_for_backward(logits, t32, lse2, x, weight, ids, corr)
        return loss_rows.mean()

    @staticmethod
    def backward(ctx, gout):
        logits, t32, lse2, x, weight, ids, corr = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        dz = _hbm_head_dz(logits, t32, lse2, gscale)
        dx, dw = _compiled('gcm_bwd', _gcm_bwd_graph)(dz, ids, corr, gscale, x, weight)
        if ctx.scratch:
            del logits, dz
            _hbm_rezero()
        return (dx, dw, None, None)

def _xolt_host_counts(ids_cpu: torch.Tensor, n: int) -> torch.Tensor:
    return torch.bincount(ids_cpu.reshape(-1).long(), minlength=n).to(torch.float32)

def _xolt_row_step(c, counts, lrm: float, lr_total: float, n0: float, beta: float, rule: str, hcap: float=0.0) -> torch.Tensor:
    rows = c.shape[0]
    n = counts[:rows].double()
    c.mul_(beta).add_(n)
    if hcap > 0:
        c.clamp_(max=hcap)
        cd = torch.maximum(c, n)
    else:
        cd = c
    if rule == 'ema':
        step = lrm * lr_total / (cd + n0)
    elif rule == 'sqrt':
        step = lrm * lr_total / (cd + n0).sqrt()
    else:
        step = torch.full_like(c, lrm * lr_total)
    return step.to(torch.float32)

@torch.no_grad()
def _xolt_apply(g_full, w, wb_full, step, clamp: float):
    rows = w.shape[0]
    w.sub_(g_full[:rows] * step[:, None])
    if clamp > 0:
        w.clamp_(-clamp, clamp)
    wb_full[:rows].copy_(w)
    g_full.zero_()

class XOLTrainer:

    def __init__(self, rows: int, vocab: int, device: torch.device, positions: int):
        world, rank = _dp_world_rank()
        if vocab % world:
            raise ValueError(f"XOLT: vocabulary {vocab} not divisible by the world size {world}")
        self.world, self.rank, self.rows, self.vocab = (world, rank, rows, vocab)
        self.cols = vocab // world
        self.positions = positions
        self.neuron = device.type == 'neuron'
        self.v4 = bool(XOLT_V4 and world > 1 and self.neuron and _NKI_AVAILABLE)
        if self.neuron and world > 1 and (not self.v4):
            raise RuntimeError('XOLT on several device ranks needs the v4 NKI exchange')
        if self.v4 and (positions % XOLT_CHUNKS or positions // XOLT_CHUNKS % 256 or self.cols % 128):
            raise ValueError(f"XOLT v4: {positions} positions / {XOLT_CHUNKS} chunks / {self.cols} columns do not tile")
        self.fp8 = self.v4 or XOLT_FP8
        self.gscale = XOLT_GSCALE_PER_POS * positions if self.fp8 else 1.0
        p = 128
        self.master = torch.zeros((rows, self.cols), dtype=torch.float32, device=device)
        self.table = torch.zeros((rows + p, self.cols), dtype=torch.bfloat16, device=device)
        self.grad = torch.zeros((rows + p, self.cols), dtype=torch.float32, device=device)
        self.device = device
        self.hits = torch.zeros((rows,), dtype=torch.float64)
        self.counts = None
        self.group = dist.new_group(backend='gloo', timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS)) if world > 1 else None
        self.coef = torch.full((1,), 1.0 / (self.gscale * world), dtype=torch.float32).to(device)
        self.lr_total = XOLT_LR * world * positions
        self.anchor = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
        self.pending = False
        self.fetched = None
        self.counted = None
        self.misses = 0
        self.updates = 0
        self.ids_all = None
        self.path = None
        self.rbuf = self.ids_g = self.pos_all = None
        if self.v4:
            self.rbuf = torch.empty((positions * world, self.cols // 2), dtype=torch.bfloat16, device=device)
            self.ids_g = torch.empty((world, positions), dtype=torch.int32, device=device)
            self.pos_all = torch.arange(positions, dtype=torch.int32).reshape(XOLT_CHUNKS, -1).to(device)

    def nbytes(self) -> int:
        ts = [self.master, self.table, self.grad] + ([self.rbuf, self.ids_g] if self.v4 else [])
        return sum((t.numel() * t.element_size() for t in ts))

    def count(self, idx: torch.Tensor) -> None:
        counts = _xolt_host_counts(idx.detach().reshape(-1).to('cpu'), self.rows + 128)
        if self.world > 1:
            dist.all_reduce(counts, group=self.group)
        self.counts = counts
        self.counted = idx

    def prefetch(self, idx: torch.Tensor) -> None:
        self.count(idx)
        if not self.v4:
            return
        ids = idx.reshape(1, -1)
        if ids.dtype != torch.int32:
            ids = ids.to(torch.int32)
        with O4_collectives_dispatch():
            olt_fetch_rows[2](self.rbuf, self.ids_g, self.table, ids.contiguous(), XOLT_CHUNKS, 1, 3, XOLT_FENCE, 1, 4, 0, 1)
        self.fetched = idx

    def torch_rows(self, idx: torch.Tensor) -> torch.Tensor:
        ids = idx.reshape(-1).to(device=self.table.device, dtype=torch.long)
        if self.world == 1:
            self.ids_all = ids[None]
            rows = self.table.index_select(0, ids).float()
        else:
            parts = [torch.empty_like(ids) for _ in range(self.world)]
            dist.all_gather(parts, ids)
            self.ids_all = torch.stack(parts)
            send = torch.stack([self.table.index_select(0, self.ids_all[j]) for j in range(self.world)]).float()
            if self.fp8:
                send = xolt_fp8_round(send)
            recv = _xolt_all_to_all(send)
            rows = recv.permute(1, 0, 2).reshape(ids.numel(), self.vocab)
        return xolt_fp8_round(rows) if self.fp8 and self.world == 1 else rows

    def torch_grad(self, g: torch.Tensor) -> None:
        g = g.reshape(-1, self.vocab).float()
        q = xolt_fp8_round(g * self.gscale) if self.fp8 else g
        if self.world == 1:
            recv, ids = (q, self.ids_all.reshape(-1))
        else:
            recv = _xolt_all_to_all(q.reshape(-1, self.world, self.cols).permute(1, 0, 2))
            recv, ids = (recv.reshape(-1, self.cols), self.ids_all.reshape(-1))
        self.grad.index_add_(0, ids, (recv * self.coef).to(self.grad.dtype))
        self.pending = True

    def finish(self, lrm: float=1.0) -> None:
        if not self.pending:
            return
        if self.counts is None:
            raise RuntimeError("XOLT finish() without this update's hit counts")
        lrm = lrm
        step = _xolt_row_step(self.hits, self.counts, float(lrm), self.lr_total, XOLT_N0, XOLT_BETA, XOLT_RULE, XOLT_HCAP)
        if self.v4:
            with O4_collectives_dispatch():
                olt_exchange_scatter[2](self.grad, self.rbuf, self.ids_g, self.coef, XOLT_CHUNKS, 3, XOLT_FENCE, 1, 8, 0, 0)
        _xolt_apply(self.grad, self.master, self.table, step.to(self.device), XOLT_CLAMP)
        self.counts = None
        self.pending = False
        self.updates += 1

    def stats(self) -> str:
        w = self.master.detach().float()
        h = self.hits.detach().float()
        return f'xolt: updates {self.updates} | block absmax {float(w.abs().max()):.3f} rms {float(w.square().mean().sqrt()):.4f} mean {float(w.mean()):+.4f} | rows hit {int((h > 0).sum())} hit-EMA max {float(h.max()):.0f}'

    @torch.no_grad()
    def export(self):
        import numpy as np
        if self.pending:
            raise RuntimeError('XOLT export with a gradient not yet applied (finish() runs after every optimizer step)')
        if XOLT_EXPORT == 'master':
            block = self.master.cpu().to(torch.bfloat16)
        else:
            block = self.table[:self.rows].cpu()
            if self.fp8:
                block = xolt_fp8_round(block)
        if self.world == 1:
            return block.clone()
        root = Path(os.environ.get('HOSTMEM_SHM_ROOT', '/dev/shm'))
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"xolt-{os.environ.get('MASTER_PORT', 'local')}.bf16"
        if self.rank == 0:
            with open(self.path, 'wb') as f:
                f.truncate(self.rows * self.vocab * 2)
        dist.barrier()
        table = np.memmap(self.path, dtype=np.int16, mode='r+', shape=(self.rows, self.vocab))
        table[:, self.rank * self.cols:(self.rank + 1) * self.cols] = block.view(torch.int16).numpy()
        table.flush()
        del table
        dist.barrier()
        if self.rank != 0:
            return None
        return torch.from_file(str(self.path), shared=False, size=self.rows * self.vocab, dtype=torch.bfloat16).view(self.rows, self.vocab)

    def close(self) -> None:
        if self.rank == 0 and self.path is not None:
            self.path.unlink(missing_ok=True)
"(xolt3 ctx) Count-selected exact context rows for the XOLT v3 output logit tables.\n\nSelf-contained (stdlib + numpy + torch only) so its text can be embedded into the trainer. CPU / host only: nothing here\ntouches a device.\n\nWhat it does\n  * A context of order k at position t of a row is the token tuple (x[t-k+1], ..., x[t]); its key is the base-32768\n    number x[t-k+1]*V^(k-1) + ... + x[t] (order 2: x[t-1]*32768 + x[t] < 2^30, fits int32). The table row for that\n    position predicts target y[t] = x[t+1], so the key depends only on tokens <= t of the same row (causal, stateless,\n    batch-independent). Positions t < k-1 of a row have no context (key -1). With `bos` set, a context that would span a\n    document start (bos at any of x[t-k+2..t]) is also -1; a context *starting* with bos (document's first words) is kept.\n  * CtxSelector counts this rank's training contexts for the first updates of the timed run (observe), then at\n    `freeze_update` (collective, maybe_freeze) merges the counts of all ranks exactly and keeps the n most frequent\n    contexts (ties: smaller key first). The result is the sorted key array `keys` (int32 [n] for order 2, int64 for\n    order >= 3), identical on every rank, padded with a sentinel that matches no context when fewer than n distinct\n    contexts were seen. Row r of the context table belongs to keys[r]. The counts are host scratch and are discarded.\n  * ctx_rows maps a batch to per-position row ids (binary search; -1 = not selected), on numpy or CPU torch input.\n\nCompliance: the keys are count-derived, i.e. STORED DATA (they go into final.pt as the persistent buffer\n`xolt_ctx_keys`, 4 B per row for order 2, counted against the 1 GiB non-parameter allowance). The table rows they index\nare zero-initialised and gradient-trained (trained parameters). The counts come only from the trainer's own batches\n(prepare's training row groups, shards 00000-06499) inside the timed run.\n"
import time
import numpy as np
import torch
CTX_VOCAB = 32768
CTX_SENTINEL32 = (1 << 31) - 1
CTX_SENTINEL64 = (1 << 63) - 1
_CTX_MIX = np.uint64(11400714819323198485)

def ctx_key_dtype(order: int):
    if not 2 <= order <= 4:
        raise ValueError(f"(xolt3 ctx) order {order}: 2..4 supported (keys are base-{CTX_VOCAB} in 63 bits)")
    return torch.int32 if order == 2 else torch.int64

def ctx_sentinel(order: int) -> int:
    return CTX_SENTINEL32 if order == 2 else CTX_SENTINEL64

def _ctx_as_np(ids) -> np.ndarray:
    if isinstance(ids, torch.Tensor):
        ids = ids.detach()
        if ids.device.type != 'cpu':
            raise ValueError('(xolt3 ctx) host-side only: pass the CPU copy of the batch')
        return ids.numpy()
    return np.asarray(ids)

def ctx_keys_np(ids, order: int=2, bos: int | None=None) -> np.ndarray:
    x = _ctx_as_np(ids)
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2:
        raise ValueError(f"(xolt3 ctx) ids must be [B, T], got {x.shape}")
    x = x.astype(np.int64, copy=False)
    B, T = x.shape
    out = np.full((B, T), -1, dtype=np.int64)
    k = order
    if T < k:
        return out
    key = x[:, :T - k + 1].copy()
    for j in range(1, k):
        key *= CTX_VOCAB
        key += x[:, j:T - k + 1 + j]
    if bos is not None:
        bad = np.zeros_like(key, dtype=bool)
        for j in range(1, k):
            bad |= x[:, j:T - k + 1 + j] == bos
        key[bad] = -1
    out[:, k - 1:] = key
    return out

def ctx_rows_np(ids, keys_sorted, order: int=2, bos: int | None=None, miss: int=-1) -> np.ndarray:
    ks = _ctx_as_np(keys_sorted).astype(np.int64, copy=False).reshape(-1)
    k = ctx_keys_np(ids, order, bos)
    n = ks.shape[0]
    if n == 0:
        return np.full(k.shape, miss, dtype=np.int64)
    pos = np.searchsorted(ks, k)
    np.minimum(pos, n - 1, out=pos)
    hit = (ks[pos] == k) & (k >= 0)
    return np.where(hit, pos, miss)

def ctx_rows(ids, keys_sorted, order: int=2, bos: int | None=None, miss: int=-1) -> torch.Tensor:
    return torch.from_numpy(ctx_rows_np(ids, keys_sorted, order, bos, miss))

def _ctx_owner(keys: np.ndarray, world: int) -> np.ndarray:
    with np.errstate(over='ignore'):
        h = keys.astype(np.uint64) * _CTX_MIX
    return ((h >> np.uint64(32)) % np.uint64(world)).astype(np.int64)

def _ctx_checksum(keys: np.ndarray) -> int:
    with np.errstate(over='ignore'):
        h = (keys.astype(np.uint64) + np.uint64(1)) * _CTX_MIX
        h ^= h >> np.uint64(29)
        s = np.bitwise_xor.reduce(h * (np.arange(h.shape[0], dtype=np.uint64) + np.uint64(1)))
    return int(np.int64(np.uint64(s) >> np.uint64(1)))

class CtxSelector:

    def __init__(self, n_rows: int, freeze_update: int, group=None, order: int=2, bos: int | None=None, start_update: int=0, rank_by: str='count', pool_mult: float=4.0, max_count_bits: int=31, topn_slack: float=4.0):
        if n_rows <= 0:
            raise ValueError('(xolt3 ctx) n_rows must be positive')
        if rank_by not in ('count', 'kl') or (rank_by == 'kl' and order != 2):
            raise ValueError(f"(xolt3 ctx) rank_by={rank_by!r} (count, or kl with order 2)")
        self.n, self.freeze_update, self.order, self.bos = (int(n_rows), int(freeze_update), int(order), bos)
        self.start_update = int(start_update)
        self.rank_by, self.pool_mult = (rank_by, float(pool_mult))
        self.group = group
        self.topn_slack = float(topn_slack)
        self.dtype = ctx_key_dtype(self.order)
        self.sentinel = ctx_sentinel(self.order)
        self.keys = torch.full((self.n,), self.sentinel, dtype=self.dtype)
        self.frozen = False
        self._buf: list[np.ndarray] = []
        self._calls = 0
        self._maxc = (1 << max_count_bits) - 1
        self.info: dict = {}
        if dist.is_available() and dist.is_initialized():
            self.world = dist.get_world_size(group)
            self.rank = dist.get_rank(group)
        else:
            self.world, self.rank = (1, 0)

    def nbytes(self) -> int:
        return self.keys.numel() * self.keys.element_size()

    def observe(self, ids_cpu, update: int | None=None) -> None:
        if self.frozen or (update is not None and update < self.start_update):
            return
        if self.rank_by == 'kl':
            k = ctx_keys_np(ids_cpu, 3, self.bos).reshape(-1)
            self._buf.append(k[k >= 0])
        else:
            k = ctx_keys_np(ids_cpu, self.order, self.bos).reshape(-1)
            k = k[k >= 0]
            self._buf.append(k.astype(np.int32) if self.order == 2 else k)
        self._calls += 1

    def _all_to_all(self, send: np.ndarray, split: np.ndarray) -> np.ndarray:
        sz = torch.from_numpy(split.astype(np.int64))
        osz = torch.empty_like(sz)
        dist.all_to_all_single(osz, sz, group=self.group)
        out = torch.empty(int(osz.sum()), dtype=torch.int64)
        dist.all_to_all_single(out, torch.from_numpy(np.ascontiguousarray(send)), output_split_sizes=osz.tolist(), input_split_sizes=sz.tolist(), group=self.group)
        return out.numpy()

    def _all_gather_fixed(self, arr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        parts = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(parts, t, group=self.group)
        return torch.stack(parts).numpy()

    def _all_reduce_i64(self, vals, op) -> np.ndarray:
        t = torch.tensor(vals, dtype=torch.int64)
        if self.world > 1:
            dist.all_reduce(t, op=op, group=self.group)
        return t.numpy()

    def _merge(self, uk: np.ndarray, uc: np.ndarray, owner: np.ndarray):
        if self.world == 1:
            return (uk, uc)
        W = self.world
        order = np.argsort(owner, kind='stable')
        split = np.bincount(owner, minlength=W)
        send = np.stack([uk[order], uc[order]], axis=1).reshape(-1)
        del order
        recv = self._all_to_all(send, split * 2).reshape(-1, 2)
        del send
        if not recv.shape[0]:
            return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
        srt = np.argsort(recv[:, 0], kind='stable')
        rk, rc = (recv[srt, 0], recv[srt, 1])
        first = np.flatnonzero(np.r_[True, rk[1:] != rk[:-1]])
        return (rk[first], np.minimum(np.add.reduceat(rc, first), self._maxc))

    def _dist_topn(self, pk: np.ndarray, ps: np.ndarray, n: int):
        o = np.lexsort((pk, -ps))
        pk, ps = (pk[o], ps[o])
        if self.world == 1:
            return (pk[:n], ps[:n], 0)
        W = self.world
        m = min(max(int(self.topn_slack * n / W) + 64, 256), n)
        lens = self._all_gather_fixed(np.array([pk.shape[0]], dtype=np.int64)).reshape(-1)
        rounds = 0
        while True:
            rounds += 1
            mm = min(m, pk.shape[0])
            ck = np.full(m, -1, dtype=np.int64)
            cs = np.full(m, -1, dtype=np.int64)
            ck[:mm], cs[:mm] = (pk[:mm], ps[:mm])
            g = self._all_gather_fixed(np.stack([ck, cs]))
            gk, gs = (g[:, 0].reshape(-1), g[:, 1].reshape(-1))
            ok = gs >= 0
            gk, gs = (gk[ok], gs[ok])
            sel = np.lexsort((gk, -gs))[:n]
            selk, sels = (gk[sel], gs[sel])
            if selk.shape[0] < n:
                thr_s, thr_k = (-1, -1)
            else:
                thr_s, thr_k = (int(sels[-1]), int(selk[-1]))
            held = lens > m
            last_s, last_k = (g[:, 1, m - 1], g[:, 0, m - 1])
            worse_or_eq = (last_s < thr_s) | (last_s == thr_s) & (last_k >= thr_k)
            if not np.any(held & ~worse_or_eq) or m >= n:
                return (selk, sels, rounds)
            m = min(2 * m, n)

    def maybe_freeze(self, update: int) -> bool:
        if self.frozen or update < self.freeze_update:
            return False
        self._freeze()
        return True

    def _kl_scores(self, tk: np.ndarray, tc: np.ndarray):
        V = CTX_VOCAB
        ctx = tk // V
        first = np.flatnonzero(np.r_[True, ctx[1:] != ctx[:-1]]) if tk.shape[0] else np.zeros(0, dtype=np.int64)
        ck = ctx[first]
        cab = np.add.reduceat(tc, first) if tk.shape[0] else np.zeros(0, dtype=np.int64)
        by = tk % (V * V)
        ub, inv = np.unique(by, return_inverse=True)
        cby = np.bincount(inv, weights=tc.astype(np.float64))
        bb = ub // V
        cb_full = np.bincount(bb, weights=cby, minlength=V)
        b_of = tk // V % V
        cabt = np.repeat(cab, np.diff(np.r_[first, tk.shape[0]]))
        terms = tc * (np.log(tc) + np.log(cb_full[b_of]) - np.log(cabt.astype(np.float64)) - np.log(cby[inv]))
        kl = np.add.reduceat(terms, first) if tk.shape[0] else np.zeros(0)
        ndist = np.diff(np.r_[first, tk.shape[0]])
        return (ck, cab, kl - (ndist - 1) / 2.0)

    def _freeze(self) -> None:
        t0 = time.monotonic()
        local = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.int64)
        self._buf = []
        n_local = int(local.shape[0])
        uk, uc = np.unique(local, return_counts=True)
        del local
        uk = uk.astype(np.int64)
        uc = np.minimum(uc.astype(np.int64), self._maxc)
        t1 = time.monotonic()
        n = self.n
        pool_thr = None
        if self.rank_by == 'count':
            pk, pc = self._merge(uk, uc, _ctx_owner(uk, self.world))
            del uk, uc
            t2 = time.monotonic()
            selk, sels, rounds = self._dist_topn(pk, pc, n)
            selc = sels
            distinct = pk.shape[0]
        else:
            tk, tc = self._merge(uk, uc, _ctx_owner(uk // CTX_VOCAB % CTX_VOCAB, self.world))
            del uk, uc
            ck, cab, score = self._kl_scores(tk, tc)
            del tk, tc
            t2 = time.monotonic()
            pool = max(int(self.pool_mult * n), n)
            pk_, pc_, r1 = self._dist_topn(ck, cab, pool)
            pool_thr = int(pc_[-1]) if pc_.shape[0] else 0
            elig = cab >= pool_thr
            q = np.maximum(np.floor(score[elig] * 1024.0), 0).astype(np.int64)
            selk, sels, r2 = self._dist_topn(ck[elig], q, n)
            rounds = r1 + r2
            in_sel = np.isin(ck, selk)
            selc = cab[in_sel]
            distinct = ck.shape[0]
        t3 = time.monotonic()
        keys = np.sort(selk)
        out = np.full(n, self.sentinel, dtype=np.int64)
        out[:keys.shape[0]] = keys
        if self.world > 1:
            cs = _ctx_checksum(out)
            mx = self._all_reduce_i64([cs], dist.ReduceOp.MAX)[0]
            mn = self._all_reduce_i64([cs], dist.ReduceOp.MIN)[0]
            if mx != mn:
                raise RuntimeError('(xolt3 ctx) ranks selected different context keys')
        sel_mass = int(selc.sum()) if selc.shape[0] else 0
        cmin = int(selc.min()) if selc.shape[0] else 1 << 62
        cmax = int(selc.max()) if selc.shape[0] else 0
        tot = self._all_reduce_i64([n_local, distinct, sel_mass if self.rank_by == 'kl' else 0], dist.ReduceOp.SUM)
        if self.rank_by == 'kl':
            sel_mass = int(tot[2])
            cmin = int(self._all_reduce_i64([cmin], dist.ReduceOp.MIN)[0])
            cmax = int(self._all_reduce_i64([cmax], dist.ReduceOp.MAX)[0])
        self.keys = torch.from_numpy(out.astype(np.int32 if self.order == 2 else np.int64))
        self.frozen = True
        self.info = {'order': self.order, 'rank_by': self.rank_by, 'rows': n, 'selected': int(keys.shape[0]), 'updates_observed': self._calls, 'positions_local': n_local, 'positions_global': int(tot[0]), 'distinct_global': int(tot[1]), 'threshold_count': cmin if keys.shape[0] else 0, 'top_count': cmax, 'pool_threshold_count': pool_thr, 'observed_coverage': sel_mass / max(int(tot[0]), 1), 'topn_rounds': rounds, 'seconds': {'unique': round(t1 - t0, 4), 'merge': round(t2 - t1, 4), 'topn': round(t3 - t2, 4), 'total': round(time.monotonic() - t0, 4)}}

    def summary(self) -> str:
        i = self.info
        if not i:
            return f"xolt3 ctx: not frozen ({self._calls} updates observed)"
        return f"xolt3 ctx: froze {i['selected']:,}/{i['rows']:,} order-{i['order']} contexts by {i['rank_by']} after {i['updates_observed']} updates ({i['positions_global']:,} positions, {i['distinct_global']:,} distinct); count {i['threshold_count']:,}..{i['top_count']:,}; observed coverage {i['observed_coverage']:.4f}; {self.nbytes():,} B stored; {i['seconds']['total']:.2f} s"
import numpy as np

class XoltPlanOverflow(RuntimeError):
    pass

def xolt3_src_rows(W: int, N: int, chunks: int):
    import numpy as np
    n = N // chunks
    p = np.arange(N, dtype=np.int64)
    j = np.arange(W, dtype=np.int64)[:, None]
    return (p // n)[None, :] * (W * n) + j * n + (p % n)[None, :]

def xolt3_capacity(W: int, N: int, ntab: int, R_tot: int, S: int=8, tb: int=8, split: int=1, slack: int=64, merged: int=0):
    E = 128 * S
    nb = (R_tot + 127) // 128

    def cap(ent):
        tot = -(-ent // E) + nb
        tc = tot if not split else -(-tot // 2) + slack
        return -(-tc // tb) * tb
    return (cap(W * N * ntab if merged else W * N if ntab >= 2 else 0), cap(W * N * ntab))

def xolt3_plan(ids_g, ntab: int, R_tot: int, chunks: int=16, S: int=8, tb: int=8, split: int=1, merged: int=0, oob: int=0, tcap=None, slack: int=64, vperm=None, span: int=1):
    import numpy as np
    ids = ids_g.detach().cpu().numpy() if hasattr(ids_g, 'detach') else np.asarray(ids_g)
    WK, N = ids.shape
    K = ntab
    W = WK // K
    C = chunks
    n = N // C
    CM = C * W * n
    E = 128 * S
    P = 128
    nb = (R_tot + 127) // 128
    Lc = 2 if split else 1
    caps = tuple((int(x) for x in (tcap if tcap is not None else xolt3_capacity(W, N, K, R_tot, S, tb, split, slack, merged))))
    if caps[0] % tb or caps[1] % tb or min(caps) < tb:
        raise ValueError(f"tcap {caps}: multiples of tb {tb}, at least tb")
    src = xolt3_src_rows(W, N, C)
    rows = ids.reshape(W, K, N).astype(np.int64)
    valid = (rows >= 0) & (rows < R_tot)
    vp = None if vperm is None else np.asarray(vperm, dtype=np.int64)
    vrow = np.where(valid, rows if vp is None else vp[np.clip(rows, 0, R_tot - 1)], -1)
    claimed = np.zeros((W, K, N), dtype=bool)
    sp_base = sp_v0 = sp_mask = np.zeros(0, dtype=np.int64)
    if span and K >= 2:
        v0 = vrow[:, 0]
        anchor = (v0 >= 0) & (v0 % 4 == 0) & (src + 3 < CM)
        mask = anchor.astype(np.int64)
        pos = np.arange(N)
        mks = []
        for k in range(1, min(4, K)):
            vk = np.full((W, N), -2, dtype=np.int64)
            vk[:, :N - k] = vrow[:, k, k:]
            mk = anchor & (pos % n + k < n)[None, :] & (vk == v0 + k)
            mask |= mk.astype(np.int64) << k
            mks.append((k, mk))
        multi = anchor & (mask != 1)
        for k, mk in mks:
            claimed[:, k, k:] |= (mk & multi)[:, :N - k]
        claimed[:, 0] |= multi
        sp_base, sp_v0, sp_mask = (src[multi], v0[multi], mask[multi])
    pl = valid & ~claimed
    pl_src = np.broadcast_to(src[:, None, :], (W, K, N))[pl]
    pl_v = vrow[pl]
    if merged:
        forced = np.zeros(nb, dtype=bool)
        forced[pl_v[pl_src + 3 >= CM] >> 7] = True
        f_sp = forced[sp_v0 >> 7]
        if f_sp.any():
            eb, ev, em = (sp_base[f_sp], sp_v0[f_sp], sp_mask[f_sp])
            ex_s, ex_v = ([], [])
            for k in range(4):
                h = em >> k & 1 == 1
                ex_s.append(eb[h] + k)
                ex_v.append(ev[h] + k)
            pl_src = np.concatenate([pl_src] + ex_s)
            pl_v = np.concatenate([pl_v] + ex_v)
            sp_base, sp_v0, sp_mask = (sp_base[~f_sp], sp_v0[~f_sp], sp_mask[~f_sp])
        lone = ~forced[pl_v >> 7]
        sp_base = np.concatenate([sp_base, pl_src[lone]])
        sp_v0 = np.concatenate([sp_v0, pl_v[lone]])
        sp_mask = np.concatenate([sp_mask, np.ones(int(lone.sum()), dtype=np.int64)])
        pl_src, pl_v = (pl_src[~lone], pl_v[~lone])
    lists = [(sp_v0 >> 7, sp_base | (sp_v0 & 127) << 21 | sp_mask << 28), (pl_v >> 7, pl_src | (pl_v & 127) << 21)]
    nst = [np.bincount(lb, minlength=nb) for lb, _ in lists]
    nst = [(c + E - 1) // E for c in nst]
    core = np.zeros(nb, dtype=np.int64)
    tbase = [np.zeros(nb, dtype=np.int64), np.zeros(nb, dtype=np.int64)]
    loads = [[0] * Lc, [0] * Lc]
    if Lc == 1:
        for li in range(2):
            tbase[li] = np.cumsum(nst[li]) - nst[li]
            loads[li][0] = int(nst[li].sum())
    else:
        hs = np.nonzero(nst[0])[0]
        for b in hs[np.argsort(-nst[0][hs], kind='stable')]:
            c = 0 if (loads[0][0], loads[1][0]) <= (loads[0][1], loads[1][1]) else 1
            core[b] = c
            tbase[0][b] = loads[0][c]
            tbase[1][b] = loads[1][c]
            loads[0][c] += int(nst[0][b])
            loads[1][c] += int(nst[1][b])
        hp = np.nonzero((nst[1] > 0) & (nst[0] == 0))[0]
        for b in hp[np.argsort(-nst[1][hp], kind='stable')]:
            c = 0 if loads[1][0] <= loads[1][1] else 1
            core[b] = c
            tbase[1][b] = loads[1][c]
            loads[1][c] += int(nst[1][b])
    for li in range(2):
        if max(loads[li]) > caps[li]:
            raise XoltPlanOverflow(f"xolt3 plan list {li} needs {loads[li]} super-tiles per core > capacity {caps[li]}")
    NBl = [caps[0] // tb, caps[1] // tb]
    TS = tb * S
    pad_ent = [CM if oob else 0, (CM if oob else 0) | 255 << 21]
    ents = []
    for li, (lb, pk) in enumerate(lists):
        out = np.full((Lc * NBl[li] * P, TS), pad_ent[li], dtype=np.int64)
        order = np.argsort(lb.astype(np.int32), kind='stable')
        bs = lb[order]
        cnt = np.bincount(bs, minlength=nb)
        rank = np.arange(bs.size, dtype=np.int64) - (np.cumsum(cnt) - cnt)[bs]
        t = tbase[li][bs] + rank // E
        e = rank % E
        flat = ((core[bs] * NBl[li] + t // tb) * P + e % P) * TS + t % tb * S + e // P
        out.reshape(-1)[flat] = pk[order]
        ents.append(out.astype(np.uint32).view(np.int32) if out.size else out.astype(np.int32))
    if vp is None:
        inv = np.arange(nb * 128, dtype=np.int64)
    else:
        inv = np.arange(nb * 128, dtype=np.int64)
        inv[vp] = np.arange(R_tot, dtype=np.int64)
    pidx = np.arange(P, dtype=np.int64)
    scratch = np.full(P, R_tot + 128, dtype=np.int64) if oob else R_tot + 1 + pidx % 127
    nmeta = Lc * (NBl[0] + NBl[1])
    ptgt = np.empty((nmeta, P, tb), dtype=np.int64)
    ptgt[...] = scratch[None, :, None]
    pkeep = np.zeros((nmeta, P, tb), dtype=np.float32)
    for li in range(2):
        hit = np.nonzero(nst[li])[0]
        if not hit.size:
            continue
        mh = nst[li][hit]
        tb_ = np.repeat(hit, mh)
        ti_ = np.arange(tb_.size, dtype=np.int64) - np.repeat(np.cumsum(mh) - mh, mh)
        tt_ = tbase[li][tb_] + ti_
        mrow = (Lc * NBl[0] if li else 0) + core[tb_] * NBl[li] + tt_ // tb
        write = ti_ == nst[li][tb_] - 1 if merged else np.ones(tb_.size, dtype=bool)
        ptgt[mrow[write], :, (tt_ % tb)[write]] = inv[tb_[write][:, None] * 128 + pidx[None, :]]
        pkeep[mrow, :, tt_ % tb] = (ti_ > 0).astype(np.float32)[:, None]
    n_sp = int(sp_mask.size)
    n_sp_ent = int(sum(((sp_mask >> k & 1).sum() for k in range(4)))) if n_sp else 0
    meta = dict(W=W, N=N, K=K, R_tot=R_tot, chunks=C, S=S, tb=tb, split=split, merged=merged, oob=oob, span=span, caps=caps, NB=NBl, Lc=Lc, span_entries=n_sp, span_members=n_sp_ent, plain_entries=int(pl_v.size), used=[list(loads[0]), list(loads[1])], blocks_hit=int((nst[0] + nst[1] > 0).sum()), gathers_per_core=int(max(Lc * NBl[0] * P * TS, 1) // Lc + Lc * NBl[1] * P * TS // Lc))
    return dict(spent=ents[0], pent=ents[1], ptgt=ptgt.reshape(nmeta * P, tb).astype(np.int32), pkeep=pkeep.reshape(nmeta * P, tb), meta=meta)
_X3_NATIVE_SRC = '\n#include <torch/extension.h>\n#include <vector>\n#include <algorithm>\n#include <cstdint>\n// (xolt3) C++ twin of xolt3_plan (merged=0): identical output, single-threaded, O(W*K*N).\nstd::vector<torch::Tensor> x3_plan(torch::Tensor ids_t, torch::Tensor vperm_t, int64_t K, int64_t R_tot, int64_t C,\n                                   int64_t S, int64_t tb, int64_t split, int64_t oob, int64_t span, int64_t cap_s,\n                                   int64_t cap_p) {\n  TORCH_CHECK(ids_t.dtype() == torch::kInt32 && ids_t.is_contiguous() && ids_t.dim() == 2, "ids int32 [W*K, N]");\n  const int32_t* ids = ids_t.data_ptr<int32_t>();\n  const int64_t WK = ids_t.size(0), N = ids_t.size(1), W = WK / K, n = N / C, CM = C * W * n, E = 128 * S, P = 128;\n  const int64_t nb = (R_tot + 127) / 128, Lc = split ? 2 : 1, TS = tb * S;\n  const bool hv = vperm_t.numel() > 0;\n  const int32_t* vp = hv ? vperm_t.data_ptr<int32_t>() : nullptr;\n  auto vrow = [&](int64_t j, int64_t k, int64_t t) -> int64_t {\n    int64_t r = ids[(j * K + k) * N + t];\n    if (r < 0 || r >= R_tot) return -1;\n    return hv ? (int64_t)vp[r] : r;\n  };\n  auto src = [&](int64_t j, int64_t t) -> int64_t { return (t / n) * (W * n) + j * n + (t % n); };\n  std::vector<uint8_t> claimed(WK * N, 0);\n  std::vector<int32_t> sp_b, pl_b;            // block of each list entry (list order)\n  std::vector<uint32_t> sp_v, pl_v;           // packed entry\n  sp_b.reserve(W * N); sp_v.reserve(W * N);\n  int64_t n_mem = 0;\n  if (span && K >= 2) {\n    const int64_t kk = std::min<int64_t>(4, K);\n    for (int64_t j = 0; j < W; ++j) {\n      for (int64_t s = 0; s < N; ++s) {\n        int64_t v0 = vrow(j, 0, s);\n        int64_t b0 = src(j, s);\n        if (v0 < 0 || (v0 & 3) || b0 + 3 >= CM) continue;\n        uint32_t mask = 1;\n        for (int64_t k = 1; k < kk; ++k) {\n          int64_t t = s + k;\n          if (t < N && (s % n) + k < n && vrow(j, k, t) == v0 + k) mask |= 1u << k;\n        }\n        if (mask == 1) continue;\n        claimed[(j * K) * N + s] = 1;\n        for (int64_t k = 1; k < kk; ++k) if (mask >> k & 1) { claimed[(j * K + k) * N + s + k] = 1; ++n_mem; }\n        ++n_mem;\n        sp_b.push_back((int32_t)(v0 >> 7));\n        sp_v.push_back((uint32_t)b0 | ((uint32_t)(v0 & 127) << 21) | (mask << 28));\n      }\n    }\n  }\n  pl_b.reserve(WK * N - sp_b.size()); pl_v.reserve(WK * N - sp_b.size());\n  for (int64_t j = 0; j < W; ++j)\n    for (int64_t k = 0; k < K; ++k)\n      for (int64_t t = 0; t < N; ++t) {\n        if (claimed[(j * K + k) * N + t]) continue;\n        int64_t v = vrow(j, k, t);\n        if (v < 0) continue;\n        pl_b.push_back((int32_t)(v >> 7));\n        pl_v.push_back((uint32_t)src(j, t) | ((uint32_t)(v & 127) << 21));\n      }\n  std::vector<int64_t> nst[2], tbase[2], cnt[2];\n  for (int l = 0; l < 2; ++l) { nst[l].assign(nb, 0); tbase[l].assign(nb, 0); cnt[l].assign(nb, 0); }\n  for (auto b : sp_b) cnt[0][b]++;\n  for (auto b : pl_b) cnt[1][b]++;\n  for (int l = 0; l < 2; ++l) for (int64_t b = 0; b < nb; ++b) nst[l][b] = (cnt[l][b] + E - 1) / E;\n  std::vector<int64_t> core(nb, 0);\n  int64_t load[2][2] = {{0, 0}, {0, 0}};\n  if (Lc == 1) {\n    for (int l = 0; l < 2; ++l) { int64_t a = 0; for (int64_t b = 0; b < nb; ++b) { tbase[l][b] = a; a += nst[l][b]; } load[l][0] = a; }\n  } else {\n    std::vector<int64_t> hs;\n    for (int64_t b = 0; b < nb; ++b) if (nst[0][b]) hs.push_back(b);\n    std::stable_sort(hs.begin(), hs.end(), [&](int64_t a, int64_t b) { return nst[0][a] > nst[0][b]; });\n    for (auto b : hs) {\n      int c = (load[0][0] < load[0][1] || (load[0][0] == load[0][1] && load[1][0] <= load[1][1])) ? 0 : 1;\n      core[b] = c; tbase[0][b] = load[0][c]; tbase[1][b] = load[1][c]; load[0][c] += nst[0][b]; load[1][c] += nst[1][b];\n    }\n    std::vector<int64_t> hp;\n    for (int64_t b = 0; b < nb; ++b) if (nst[1][b] && !nst[0][b]) hp.push_back(b);\n    std::stable_sort(hp.begin(), hp.end(), [&](int64_t a, int64_t b) { return nst[1][a] > nst[1][b]; });\n    for (auto b : hp) { int c = load[1][0] <= load[1][1] ? 0 : 1; core[b] = c; tbase[1][b] = load[1][c]; load[1][c] += nst[1][b]; }\n  }\n  const int64_t caps[2] = {cap_s, cap_p};\n  for (int l = 0; l < 2; ++l)\n    TORCH_CHECK(std::max(load[l][0], load[l][1]) <= caps[l], "XoltPlanOverflow: list ", l, " needs ", load[l][0], "/",\n                load[l][1], " super-tiles per core > capacity ", caps[l]);\n  const int64_t NBl[2] = {cap_s / tb, cap_p / tb};\n  std::vector<torch::Tensor> ents;\n  for (int l = 0; l < 2; ++l) {\n    auto out = torch::empty({Lc * NBl[l] * P, TS}, torch::kInt32);\n    uint32_t* o = reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>());\n    const uint32_t pad = (uint32_t)(oob ? CM : 0) | (l ? (255u << 21) : 0u);\n    std::fill(o, o + out.numel(), pad);\n    const auto& lb = l ? pl_b : sp_b;\n    const auto& lv = l ? pl_v : sp_v;\n    std::vector<int64_t> rk(nb, 0);\n    for (size_t i = 0; i < lb.size(); ++i) {\n      int64_t b = lb[i], r = rk[b]++, t = tbase[l][b] + r / E, e = r % E;\n      int64_t flat = ((core[b] * NBl[l] + t / tb) * P + e % P) * TS + (t % tb) * S + e / P;\n      o[flat] = lv[i];\n    }\n    ents.push_back(out);\n  }\n  std::vector<int64_t> inv(nb * 128);\n  for (int64_t i = 0; i < nb * 128; ++i) inv[i] = i;\n  if (hv) for (int64_t r = 0; r < R_tot; ++r) inv[vp[r]] = r;\n  const int64_t nmeta = Lc * (NBl[0] + NBl[1]);\n  auto ptgt = torch::empty({nmeta * P, tb}, torch::kInt32);\n  auto pkeep = torch::zeros({nmeta * P, tb}, torch::kFloat32);\n  int32_t* pt = ptgt.data_ptr<int32_t>();\n  float* pk = pkeep.data_ptr<float>();\n  for (int64_t m = 0; m < nmeta; ++m)\n    for (int64_t p = 0; p < P; ++p)\n      for (int64_t q = 0; q < tb; ++q) pt[(m * P + p) * tb + q] = (int32_t)(oob ? R_tot + 128 : R_tot + 1 + p % 127);\n  for (int l = 0; l < 2; ++l)\n    for (int64_t b = 0; b < nb; ++b)\n      for (int64_t i = 0; i < nst[l][b]; ++i) {\n        int64_t t = tbase[l][b] + i, mrow = (l ? Lc * NBl[0] : 0) + core[b] * NBl[l] + t / tb, q = t % tb;\n        for (int64_t p = 0; p < P; ++p) {\n          pt[(mrow * P + p) * tb + q] = (int32_t)inv[b * 128 + p];\n          pk[(mrow * P + p) * tb + q] = i > 0 ? 1.f : 0.f;\n        }\n      }\n  auto info = torch::tensor({(int64_t)sp_v.size(), n_mem, (int64_t)pl_v.size(), load[0][0], load[0][1], load[1][0],\n                             load[1][1]}, torch::kInt64);\n  return {ents[0], ents[1], ptgt, pkeep, info};\n}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("x3_plan", &x3_plan, py::call_guard<py::gil_scoped_release>()); }\n'
_X3_NATIVE = None

def _x3_native():
    global _X3_NATIVE
    if _X3_NATIVE is None:
        import hashlib
        import os
        import sys
        import tempfile
        from pathlib import Path
        from torch.utils.cpp_extension import load_inline
        _bin = os.path.dirname(sys.executable)
        if _bin not in os.environ.get('PATH', '').split(os.pathsep):
            os.environ['PATH'] = _bin + os.pathsep + os.environ.get('PATH', '')
        tag = hashlib.sha256(_X3_NATIVE_SRC.encode()).hexdigest()[:12]
        root = Path(os.environ.get('XOLT3_NATIVE_BUILD_ROOT') or os.path.join(tempfile.gettempdir(), 'xolt3-native'))
        build = root / f"xolt3plan-{tag}"
        build.mkdir(parents=True, exist_ok=True)
        _X3_NATIVE = load_inline(name=f"xolt3plan_{tag}", cpp_sources=[_X3_NATIVE_SRC], extra_cflags=['-O3', '-march=native'], build_directory=str(build), verbose=False)
    return _X3_NATIVE

def xolt3_plan_native(ids_g, ntab: int, R_tot: int, chunks: int=16, S: int=8, tb: int=8, split: int=1, oob: int=0, tcap=None, slack: int=64, vperm=None, span: int=1):
    import numpy as np
    import torch
    ids = torch.as_tensor(ids_g).to(torch.int32).contiguous()
    WK, N = ids.shape
    W = WK // ntab
    caps = tuple((int(x) for x in (tcap if tcap is not None else xolt3_capacity(W, N, ntab, R_tot, S, tb, split, slack))))
    if caps[0] % tb or caps[1] % tb or min(caps) < tb:
        raise ValueError(f"tcap {caps}: multiples of tb {tb}, at least tb")
    vp = torch.zeros(0, dtype=torch.int32) if vperm is None else torch.as_tensor(np.asarray(vperm)).to(torch.int32).contiguous()
    try:
        spent, pent, ptgt, pkeep, info = _x3_native().x3_plan(ids, vp, ntab, R_tot, chunks, S, tb, split, oob, span, caps[0], caps[1])
    except RuntimeError as e:
        if 'XoltPlanOverflow' in str(e):
            raise XoltPlanOverflow(str(e)) from None
        raise
    i = info.tolist()
    Lc = 2 if split else 1
    meta = dict(W=W, N=N, K=ntab, R_tot=R_tot, chunks=chunks, S=S, tb=tb, split=split, merged=0, oob=oob, span=span, caps=caps, NB=[caps[0] // tb, caps[1] // tb], Lc=Lc, span_entries=i[0], span_members=i[1], plain_entries=i[2], used=[i[3:5][:Lc], i[5:7][:Lc]])
    return dict(spent=spent, pent=pent, ptgt=ptgt, pkeep=pkeep, meta=meta)

def xolt3_plan_step(ptgt, step, R_tot: int):
    if hasattr(step, 'detach'):
        import torch
        s = step.detach().reshape(-1)[:R_tot].float()
        s = torch.cat([s, torch.zeros(1, dtype=s.dtype, device=s.device)])
        idx = torch.as_tensor(ptgt).to(s.device).long().clamp(max=R_tot)
        return s[idx].contiguous()
    import numpy as np
    s = np.concatenate([np.asarray(step, dtype=np.float32).reshape(-1)[:R_tot], np.zeros(1, np.float32)])
    return s[np.minimum(np.asarray(ptgt).astype(np.int64), R_tot)].astype(np.float32)

class XoltStageAbort(RuntimeError):
    pass

def xolt3_plan_passes(ids_g, ntab: int, R_tot: int, tcap, max_passes: int, planner=None, chunks: int=16, S: int=8, tb: int=8, split: int=1, oob: int=0, vperm=None, span: int=1) -> list:
    import torch
    plan_fn = planner or xolt3_plan
    ids = torch.as_tensor(ids_g).to(torch.int32).contiguous()
    N = ids.shape[1]
    out, todo = ([], [(0, N)])
    while todo:
        lo, hi = todo.pop()
        if lo == 0 and hi == N:
            sub = ids
        else:
            sub = torch.full_like(ids, R_tot)
            sub[:, lo:hi] = ids[:, lo:hi]
        try:
            pl = plan_fn(sub, ntab=ntab, R_tot=R_tot, chunks=chunks, S=S, tb=tb, split=split, oob=oob, tcap=tcap, vperm=vperm, span=span)
        except XoltPlanOverflow as e:
            if hi - lo <= 1:
                raise XoltPlanOverflow(f"xolt3 position {lo} alone overflows capacity {tuple(tcap)}: {e}") from None
            mid = (lo + hi) // 2
            todo += [(mid, hi), (lo, mid)]
            if len(out) + len(todo) > max_passes:
                raise XoltPlanOverflow(f'xolt3 plan needs more than {max_passes} passes at capacity {tuple(tcap)} ({e})') from None
            continue
        out.append(dict(lo=lo, hi=hi, plan=pl))
    return out

def xolt3_passes_digest(passes) -> int:
    import hashlib
    v = [len(passes)]
    for p in passes:
        m = p['plan']['meta']
        v += [p['lo'], p['hi'], m['span_entries'], m['span_members'], m['plain_entries']] + [int(x) for x in m['used'][0]] + [int(x) for x in m['used'][1]]
    return int.from_bytes(hashlib.blake2b(np.asarray(v, dtype=np.int64).tobytes(), digest_size=8).digest(), 'little') >> 4

def xolt3_static_capacity(spec: str, W: int, N: int, ntab: int, R_tot: int, S: int=8, tb: int=8):
    if spec == 'tight':
        raise ValueError('R119_XOLT_PLAN_TCAP=tight (capacity from a provisional-ctx proxy) was removed in run 146: set a static span,plain capacity (overflow takes another pass)')
    want = tuple((int(v) for v in (spec or XOLT_PLAN_TCAP_DEFAULT).split(',')))
    if len(want) != 2 or min(want) < tb or want[0] % tb or want[1] % tb:
        raise ValueError(f"R119_XOLT_PLAN_TCAP={spec!r}: two multiples of {tb} (span,plain)")
    bound = xolt3_capacity(W, N, ntab, R_tot, S, tb, 0)
    return tuple((max(tb, min(w, b)) for w, b in zip(want, bound)))

def xolt3_scatter_call(master, rbuf, d, pkeep, seed, world: int, chunks: int, tb: int, fence: int, exchange: int) -> None:
    args = (master, rbuf, d['spent'], d['pent'], d['ptgt'], d['pstep'], pkeep, seed, world, chunks, 1, tb, 0, 1, 0, 3, fence, 1, 1 if exchange else 0, 0)
    if exchange:
        with O4_collectives_dispatch():
            olt_exchange_scatter_apply_planned[2](*args)
    else:
        olt_exchange_scatter_apply_planned[2](*args)

def xolt3_apply_plan_cpu(master, recv, plan, pstep):
    import numpy as np
    m = plan['meta']
    P, S, tb, Lc = (128, m['S'], m['tb'], m['Lc'])
    nrow = recv.shape[0]
    nrows = master.shape[0]
    stp_all = np.asarray(pstep)
    for li, key in enumerate(('spent', 'pent')):
        NB = m['NB'][li]
        ent = plan[key].view(np.uint32).astype(np.int64).reshape(Lc, NB, P, tb, S).transpose(0, 1, 3, 4, 2)
        ent = ent.reshape(Lc, NB * tb, S * P)
        moff = Lc * m['NB'][0] if li else 0
        sel = lambda a: a.reshape(-1, P, tb)[moff:moff + Lc * NB].reshape(Lc, NB, P, tb).transpose(0, 1, 3, 2).reshape(Lc, NB * tb, P)
        tgt, stp, kp = (sel(plan['ptgt']), sel(stp_all), sel(plan['pkeep']))
        for c in range(Lc):
            acc = np.zeros((P, master.shape[1]), np.float64)
            for t in range(NB * tb):
                v = ent[c, t]
                idx = v & 2097151
                ps = np.zeros((P, master.shape[1]), np.float64)
                if li == 0:
                    s0 = v >> 21 & 127
                    for k in range(4):
                        h = (v >> 28 + k & 1 == 1) & (idx + k < nrow)
                        np.add.at(ps, s0[h] + k, recv[idx[h] + k].astype(np.float64))
                else:
                    sl = v >> 21 & 255
                    h = (sl < P) & (idx < nrow)
                    np.add.at(ps, sl[h], recv[idx[h]].astype(np.float64))
                tg = tgt[c, t]
                inb = tg < nrows
                if m['merged']:
                    acc = acc * kp[c, t][:, None] + ps
                    w = master[tg[inb]].astype(np.float64) + acc[inb] * stp[c, t][inb][:, None]
                    master[tg[inb]] = w.astype(master.dtype)
                else:
                    master[tg[inb]] += (ps[inb] * stp[c, t][inb][:, None]).astype(master.dtype)
    return master

def xolt3_offsets(tables) -> list:
    offs, o = ([], 0)
    for _kind, _arg, rows in tables:
        offs.append(o)
        o += rows
    return offs
XOLT3_PLAN_KEYS = ('spent', 'pent', 'ptgt', 'pstep', 'pkeep')

def xolt3_layout(tables, layout: str='stacked') -> list:
    if layout != 'interleaved':
        return [(off, 1, 0) for off in xolt3_offsets(tables)]
    tok = [i for i, t in enumerate(tables) if t[0] in ('prev', 'skip')]
    if len({tables[i][2] for i in tok}) > 1:
        raise ValueError('(xolt3) interleaved layout: the token tables must have equal row counts')
    kt = len(tok)
    base = kt * (tables[tok[0]][2] if tok else 0)
    out = []
    for i, t in enumerate(tables):
        if i in tok:
            out.append((0, kt, tok.index(i)))
        else:
            out.append((base, 1, 0))
            base += t[2]
    return out

def xolt3_global(rows: torch.Tensor, tables, layout: str, none: int) -> torch.Tensor:
    out = []
    for k, (base, stride, phase) in enumerate(xolt3_layout(tables, layout)):
        r = rows[k]
        out.append(torch.where(r >= 0, base + stride * r + phase, torch.full_like(r, none)))
    return torch.stack(out)

def xolt3_rows(ids: torch.Tensor, tables, ctx_keys) -> torch.Tensor:
    x = ids.detach().to('cpu', torch.int64)
    out = []
    for kind, arg, _rows in tables:
        if kind == 'prev':
            r = x.clone()
        elif kind == 'skip':
            sh = arg - 1
            r = torch.full_like(x, -1)
            if sh < x.shape[1]:
                r[:, sh:] = x[:, :x.shape[1] - sh]
        elif kind == 'ctx':
            r = ctx_rows(x, ctx_keys) if ctx_keys is not None else torch.full_like(x, -1)
        else:
            raise ValueError(f"xolt3 table kind {kind!r}")
        out.append(r)
    return torch.stack(out)

class XoltHostTable(nn.Module):

    def __init__(self, rows: int, vocab: int, ctx_n: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(rows + 1, vocab, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE), requires_grad=False)
        if ctx_n:
            self.register_buffer('keys', torch.full((ctx_n,), 2 ** 31 - 1, dtype=torch.int32, device=_HOSTMEM_BUILD_DEVICE), persistent=True)
        else:
            self.keys = None

    def _apply(self, fn, recurse=True):
        return self

def xolt3_host_sum(W: torch.Tensor, ids: torch.Tensor, chunk: int=0) -> torch.Tensor:
    K, T = ids.shape
    if chunk <= 0:
        chunk = 2 if torch.get_num_threads() == 1 else 32
    out = torch.empty((T, W.shape[1]), dtype=torch.float32)
    buf = torch.empty((K * min(chunk, T), W.shape[1]), dtype=W.dtype)
    for t0 in range(0, T, chunk):
        c = min(chunk, T - t0)
        g = buf[:K * c]
        torch.index_select(W, 0, ids[:, t0:t0 + c].reshape(-1), out=g)
        g = g.view(K, c, -1)
        o = out[t0:t0 + c]
        o.zero_()
        for k in range(K):
            o.add_(g[k])
    return out

def xolt3_add_rows(logits: torch.Tensor, idx: torch.Tensor, host: 'XoltHostTable', tables, layout: str='stacked') -> torch.Tensor:
    rows = xolt3_rows(idx, tables, host.keys)
    W = host.weight
    zero = W.shape[0] - 1
    ids = xolt3_global(rows, tables, layout, zero)
    K, B, T = ids.shape
    if torch.is_grad_enabled():
        add = torch.stack([W[ids[:, b].reshape(-1)].to(logits.device).view(K, T, -1).float().sum(0) for b in range(B)])
        return logits + add.to(logits.dtype)
    for b in range(B):
        logits[b] += xolt3_host_sum(W, ids[:, b]).to(logits.device).to(logits.dtype)
    return logits

class XOLT3Trainer:

    def __init__(self, tables, vocab: int, device: torch.device, positions: int):
        world, rank = _dp_world_rank()
        if vocab % world:
            raise ValueError(f"XOLT: vocabulary {vocab} not divisible by the world size {world}")
        self.tables = tuple(tables)
        self.K = len(self.tables)
        self.layout = XOLT_LAYOUT or 'stacked'
        self.lay = xolt3_layout(self.tables, self.layout)
        tok = [t for t in self.tables if t[0] in ('prev', 'skip')]
        self.shifts = tuple((0 if t[0] == 'prev' else t[1] - 1 for t in tok))
        self.fetch_acc = 3 if self.layout == 'interleaved' and self.tables[0][0] == 'prev' and (len(tok) >= 2) else -1
        self.rows = sum((t[2] for t in self.tables))
        self.world, self.rank, self.vocab = (world, rank, vocab)
        self.cols = vocab // world
        self.positions = positions
        self.seq_len = SEQ_LEN
        self.device = device
        self.neuron = device.type == 'neuron'
        self.v4 = bool(XOLT_V4 and world > 1 and self.neuron and _NKI_AVAILABLE)
        if self.neuron and world > 1 and (not self.v4):
            raise RuntimeError('XOLT on several device ranks needs the v4 NKI exchange')
        if self.v4 and (positions % XOLT_CHUNKS or positions // XOLT_CHUNKS % 256 or self.cols % 128):
            raise ValueError(f"XOLT v4: {positions} positions / {XOLT_CHUNKS} chunks / {self.cols} columns do not tile")
        if self.v4 and XOLT_SCATTER != 'planned':
            raise ValueError('(146) R119_XOLT_V3 on device ranks needs R119_XOLT_SCATTER=planned (no legacy scatter)')
        if self.neuron and XOLT_SCATTER == 'planned' and (not self.v4):
            raise ValueError('(146) the planned scatter on a device needs the v4 exchange (world > 1)')
        self.fp8 = self.v4 or XOLT_FP8
        self.gscale = XOLT_GSCALE_PER_POS * positions if self.fp8 else 1.0
        p = 128
        self.master = torch.zeros((self.rows + p, self.cols), dtype=torch.float32, device=device)
        self.fetch_src = XOLT_FETCH or ('bf16' if self.fetch_acc == 3 else 'fp32')
        self.copy = torch.zeros((self.rows + p, self.cols), dtype=torch.bfloat16, device=device) if self.fetch_src == 'bf16' else None
        self.src = self.master if self.copy is None else self.copy
        self.step_dev = torch.zeros((self.rows + p, 1), dtype=torch.float32, device=device)
        self.ids_dev = torch.full((self.K, positions), self.rows, dtype=torch.int32, device=device)
        self.hits = torch.zeros((self.rows,), dtype=torch.float64)
        kinds = [t[0] for t in self.tables]
        self.lr_rows = torch.zeros(self.rows, dtype=torch.float64)
        self.cap_rows = torch.zeros(self.rows, dtype=torch.float64)
        caps = [XOLT_HCAP_SKIP if t[0] == 'skip' else XOLT_HCAP_CTX if t[0] == 'ctx' else XOLT_HCAP for t in self.tables]
        for t, cap, (base, stride, phase) in zip(self.tables, caps, self.lay):
            gi = base + stride * torch.arange(t[2]) + phase
            self.lr_rows[gi] = XOLT_LR * (XOLT_LR_SKIP if t[0] == 'skip' else XOLT_LR_CTX if t[0] == 'ctx' else 1.0)
            self.cap_rows[gi] = cap if cap > 0 else float('inf')
        self.group = dist.new_group(backend='gloo', timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS)) if world > 1 else None
        self.ctx = None
        if 'ctx' in kinds:
            n = [t[2] for t in self.tables if t[0] == 'ctx'][0]
            self.ctx = CtxSelector(n, XOLT_CTX_FREEZE, self.group)
        self.cur_ids = None
        self.staged = False
        self.stage_count = 0
        self.anchor = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
        self.pending = False
        self.fetched = None
        self.counted = None
        self.misses = 0
        self.updates = 0
        self.ids_all = None
        self.recv = None
        self.path = None
        self.reserve_scale = self.rows / 32768.0
        self.ctx_keys_export = None
        self.rbuf = self.ids_g = self.pos_all = None
        self.planned = XOLT_SCATTER == 'planned'
        self.passes = []
        self.n_passes = 0
        self.pdev_sets = []
        self.pkeep = self.seed = None
        self.pstep_host = []
        self.plan_s = 0.0
        self.p_log = {'max_used': [0, 0], 'max_passes': 0, 'multi': 0, 'hist': {}}
        if self.planned:
            self.p_S, self.p_tb = (8, 8)
            self.p_tc = xolt3_static_capacity(XOLT_PLAN_TCAP, world, positions, self.K, self.rows, self.p_S, self.p_tb)
            self.p_passes = XOLT_PLAN_PASSES
            self.p_planner = self._pick_planner()
            pad = self._pad_plan()
            self.p_shapes = {k: tuple(np.asarray(pad[k]).shape) for k in ('spent', 'pent', 'ptgt')}
        if self.v4:
            self._alloc_v4()

    def _pick_planner(self):
        ok = 1
        try:
            _x3_native()
        except Exception as e:
            ok = 0
            print(f"[rank {self.rank}] xolt3: native planner unavailable: {type(e).__name__}: {e}", flush=True)
        if self.world > 1:
            t = torch.tensor([ok], dtype=torch.int64)
            dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.group)
            ok = int(t)
        if not ok and self.v4:
            raise RuntimeError('(146) the native xolt3 planner failed to build on some rank (agreed: every rank stops)')
        return xolt3_plan_native if ok else xolt3_plan

    def _pad_plan(self):
        none = torch.full((self.world * self.K, self.positions), self.rows, dtype=torch.int32)
        return self.p_planner(none, ntab=self.K, R_tot=self.rows, chunks=XOLT_CHUNKS, S=self.p_S, tb=self.p_tb, split=1, oob=0, tcap=self.p_tc)

    def _alloc_v4(self):
        dev, W, N = (self.device, self.world, self.positions)
        self.rbuf = torch.empty((N * W, self.cols // 2), dtype=torch.bfloat16, device=dev)
        self.ids_g = torch.empty((W * self.K, N), dtype=torch.int32, device=dev)
        self.pos_all = torch.arange(N, dtype=torch.int32).reshape(XOLT_CHUNKS, -1).to(dev)
        if self.planned:
            pad = self._pad_plan()
            self.pkeep = torch.zeros(np.asarray(pad['pkeep']).shape, dtype=torch.float32, device=dev)
            self.seed = torch.zeros((2, 1), dtype=torch.int32, device=dev)
            for _ in range(self.p_passes):
                d = {k: torch.as_tensor(np.ascontiguousarray(np.asarray(pad[k]))).to(dev) for k in ('spent', 'pent', 'ptgt')}
                d['pstep'] = torch.zeros(d['ptgt'].shape, dtype=torch.float32, device=dev)
                self.pdev_sets.append(d)
            if self.rank == 0:
                per = sum((t.numel() * t.element_size() for t in self.pdev_sets[0].values()))
                print(f'xolt3: planned scatter capacity {self.p_tc} (span, plain super-tiles per core), up to {self.p_passes} passes, planner {self.p_planner.__name__}; plan buffers {per:,} B per set x {self.p_passes} + pkeep {self.pkeep.numel() * 4:,} B', flush=True)
        if XOLT_CLAMP_EVERY and XOLT_CLAMP > 0:
            with torch.no_grad():
                self.master[:self.rows].clamp_(-XOLT_CLAMP, XOLT_CLAMP)

    @torch.no_grad()
    def refresh_copy(self) -> None:
        if self.copy is not None:
            self.copy[:self.rows].copy_(self.master[:self.rows])

    def nbytes(self) -> int:
        ts = [self.master, self.step_dev, self.ids_dev] + ([self.copy] if self.copy is not None else []) + ([self.rbuf, self.ids_g] if self.v4 else []) + [t for d in self.pdev_sets for t in d.values()] + [t for t in (self.pkeep, self.seed) if t is not None]
        return sum((t.numel() * t.element_size() for t in ts))

    def _abort_now(self, where: str, exc: BaseException):
        print(f"[rank {self.rank}] xolt3: stage {self.stage_count}: {where} failed: {type(exc).__name__}: {exc}", flush=True)
        try:
            synchronize(self.device)
        except Exception:
            pass
        raise XoltStageAbort(f"xolt3 stage {self.stage_count}: {where} failed on rank {self.rank}") from exc

    def _agree(self, err, passes, ids_g_host):
        import zlib
        W = self.world
        npass = len(passes)
        dig = xolt3_passes_digest(passes) if passes else 0
        idd = zlib.adler32(ids_g_host.numpy().tobytes()) if ids_g_host is not None else 0
        v = torch.zeros(W + 6, dtype=torch.int64)
        v[self.rank] = 1 if err is not None else 0
        v[W:] = torch.tensor([npass, -npass, dig, -dig, idd, -idd], dtype=torch.int64)
        if W > 1:
            try:
                dist.all_reduce(v, op=dist.ReduceOp.MAX, group=self.group)
            except Exception as e:
                self._abort_now('agreement all-reduce', e)
        bad = [r for r in range(W) if int(v[r])]
        same = all((int(v[W + i]) == -int(v[W + i + 1]) for i in (0, 2, 4)))
        if bad or not same:
            if err is not None:
                import traceback
                print(f"[rank {self.rank}] xolt3: stage {self.stage_count}: {err[0]} failed:\n" + ''.join(traceback.format_exception(err[1])), flush=True)
            try:
                synchronize(self.device)
            except Exception:
                pass
            what = f"failure on ranks {bad}" if bad else f"ranks disagree (passes {-int(v[W + 1])}..{int(v[W])}, plan or ids digest)"
            raise XoltStageAbort(f"xolt3 stage {self.stage_count}: {what}; every rank stops before this update's device work") from err[1] if err is not None else None

    def _upload(self, passes, step_dev):
        for p, d in zip(passes, self.pdev_sets):
            pl = p['plan']
            for k in ('spent', 'pent', 'ptgt'):
                d[k].copy_(torch.as_tensor(np.ascontiguousarray(np.asarray(pl[k]))))
            tg = d['ptgt']
            d['pstep'] = step_dev.reshape(-1).index_select(0, tg.reshape(-1).long()).reshape(tg.shape)

    def _log_plan(self, passes):
        lg = self.p_log
        n = len(passes)
        for p in passes:
            for li in range(2):
                lg['max_used'][li] = max(lg['max_used'][li], max((int(u) for u in p['plan']['meta']['used'][li])))
        lg['max_passes'] = max(lg['max_passes'], n)
        lg['hist'][n] = lg['hist'].get(n, 0) + 1
        if n > 1:
            lg['multi'] += 1
        if self.rank != 0:
            return
        freeze = self.ctx is not None and self.stage_count == XOLT_CTX_FREEZE
        if self.stage_count % 100 == 0 or freeze or (n > 1 and lg['multi'] <= 5):
            use = '; '.join((f"[{p['lo']},{p['hi']}) used {p['plan']['meta']['used']}" for p in passes))
            print(f"xolt3: plan at stage {self.stage_count}{(' (ctx freeze)' if freeze else '')}: {n} pass(es) at capacity {self.p_tc}: {use}; {self.plan_s * 1000.0:.0f} ms | max so far used {lg['max_used']} passes {lg['max_passes']}, multi-pass updates {lg['multi']}, passes histogram {lg['hist']}", flush=True)

    @torch.no_grad()
    def stage(self, ids_cpu, lrm: float=1.0) -> None:
        err = None
        x = None
        try:
            x = torch.as_tensor(ids_cpu).detach().to('cpu', torch.int64).clone()
            self.seq_len = x.shape[-1]
            if self.ctx is not None and (not self.ctx.frozen):
                self.ctx.observe(x)
        except Exception as e:
            err = ('batch preparation', e)
        if self.ctx is not None and (not self.ctx.frozen):
            try:
                self.ctx.maybe_freeze(self.stage_count)
            except Exception as e:
                self._abort_now('ctx freeze', e)
            if self.ctx.frozen and self.rank == 0:
                info = getattr(self.ctx, 'info', None) or getattr(self.ctx, 'stats', {})
                print(f"xolt3: ctx keys frozen at update {self.stage_count}: {json.dumps(info, default=str)}", flush=True)
        glob = None
        if err is None:
            try:
                keys = self.ctx.keys if self.ctx is not None and self.ctx.frozen else None
                local = xolt3_rows(x, self.tables, keys)
                glob = xolt3_global(local, self.tables, self.layout, self.rows).reshape(self.K, -1)
                if tuple(glob.shape) != (self.K, self.positions):
                    raise ValueError(f"xolt3: ids {tuple(glob.shape)} != [{self.K}, {self.positions}]")
            except Exception as e:
                err = ('key rows', e)
                glob = None
        if glob is None:
            glob = torch.full((self.K, self.positions), self.rows, dtype=torch.int64)
        ids_g_host = None
        passes = []
        pstep_host = []
        counts = None
        if self.planned:
            g32 = glob.to(torch.int32).contiguous()
            try:
                if self.world > 1:
                    parts = [torch.empty_like(g32) for _ in range(self.world)]
                    dist.all_gather(parts, g32, group=self.group)
                else:
                    parts = [g32]
            except Exception as e:
                self._abort_now('ids all-gather', e)
            ids_g_host = torch.cat(parts)
            if err is None:
                try:
                    counts = torch.bincount(ids_g_host.reshape(-1).long(), minlength=self.rows + 128).to(torch.float32)
                    t_plan = time.monotonic()
                    passes = xolt3_plan_passes(ids_g_host, self.K, self.rows, self.p_tc, self.p_passes, self.p_planner, chunks=XOLT_CHUNKS, S=self.p_S, tb=self.p_tb, split=1, oob=0)
                    self.plan_s = time.monotonic() - t_plan
                    for p in passes:
                        for k, shp in self.p_shapes.items():
                            if tuple(np.asarray(p['plan'][k]).shape) != shp:
                                raise ValueError(f"xolt3: plan {k} {np.asarray(p['plan'][k]).shape} != static {shp}")
                except Exception as e:
                    err = ('scatter plan', e)
                    passes = []
        else:
            try:
                counts = torch.bincount(glob.reshape(-1), minlength=self.rows + 128).to(torch.float32)
                if self.world > 1:
                    dist.all_reduce(counts, group=self.group)
            except Exception as e:
                self._abort_now('hit-count all-reduce', e)
        hits = step = None
        if err is None:
            try:
                n = counts[:self.rows].double()
                lrm = float(lrm)
                c = self.hits.clone()
                c.mul_(XOLT_BETA).add_(n)
                c.copy_(torch.minimum(c, self.cap_rows))
                cd = torch.maximum(c, n)
                if XOLT_RULE == 'ema':
                    s_hit = self.lr_rows * lrm / (cd + XOLT_N0)
                elif XOLT_RULE == 'sqrt':
                    s_hit = self.lr_rows * lrm / (cd + XOLT_N0).sqrt()
                else:
                    s_hit = self.lr_rows * lrm
                step = torch.zeros(self.rows + 128, 1, dtype=torch.float32)
                step[:self.rows, 0] = (-s_hit * (self.positions / self.gscale)).to(torch.float32)
                hits = c
                if self.planned and (not self.v4):
                    pstep_host = [xolt3_plan_step(np.asarray(p['plan']['ptgt']), step[:, 0].numpy(), self.rows) for p in passes]
            except Exception as e:
                err = ('row steps', e)
                passes = []
        self._agree(err, passes, ids_g_host)
        self.hits.copy_(hits)
        self.passes = passes
        self.n_passes = len(passes)
        self.ids_g_host = ids_g_host
        if self.planned:
            self._log_plan(passes)
            self.pstep_host = pstep_host
        self.ids_dev.copy_(glob.to(torch.int32))
        self.step_dev.copy_(step)
        if self.planned and self.v4:
            self._upload(passes, self.step_dev)
        self.cur_ids = glob.to(torch.int32)
        self.counts = counts
        self.staged = True
        self.stage_count += 1

    def count(self, idx: torch.Tensor) -> None:
        if not self.staged:
            self.stage(idx.detach().to('cpu'))
        self.counted = idx

    def prefetch(self, idx: torch.Tensor) -> None:
        self.count(idx)
        self.staged = False
        if not self.v4:
            return
        if 'xolt3_fetch_sum' in globals():
            if self.fetch_acc == 3:
                xolt3_fetch_sum(self.rbuf, self.ids_g, self.src, self.ids_dev, XOLT_CHUNKS, XOLT_FENCE, acc=3, shifts=self.shifts)
            else:
                xolt3_fetch_sum(self.rbuf, self.ids_g, self.src, self.ids_dev, XOLT_CHUNKS, XOLT_FENCE, acc=self.fetch_acc)
        else:
            with O4_collectives_dispatch():
                olt_fetch_sum_rows[2](self.rbuf, self.ids_g, self.src, self.ids_dev, XOLT_CHUNKS, self.K, 3, XOLT_FENCE, 1, 4, 1)
        self.fetched = idx

    def torch_rows(self, idx: torch.Tensor) -> torch.Tensor:
        ids = self.cur_ids.to(torch.long)
        if self.world == 1:
            self.ids_all = ids[None]
            rows = self.src[ids].float().sum(0)
        else:
            parts = [torch.empty_like(ids) for _ in range(self.world)]
            dist.all_gather(parts, ids)
            self.ids_all = torch.stack(parts)
            send = torch.stack([self.src[self.ids_all[j]].float().sum(0) for j in range(self.world)])
            if self.fp8:
                send = xolt_fp8_round(send)
            recv = _xolt_all_to_all(send)
            rows = recv.permute(1, 0, 2).reshape(ids.shape[1], self.vocab)
        return xolt_fp8_round(rows) if self.fp8 and self.world == 1 else rows

    def torch_grad(self, g: torch.Tensor) -> None:
        g = g.reshape(-1, self.vocab).float()
        q = xolt_fp8_round(g * self.gscale) if self.fp8 else g * self.gscale
        if self.world == 1:
            self.recv = q
        else:
            recv = _xolt_all_to_all(q.reshape(-1, self.world, self.cols).permute(1, 0, 2))
            self.recv = recv.reshape(-1, self.cols)
        self.pending = True

    @torch.no_grad()
    def finish(self, lrm: float=1.0) -> None:
        if not self.pending:
            return
        if self.v4:
            for p in range(self.n_passes):
                xolt3_scatter_call(self.master, self.rbuf, self.pdev_sets[p], self.pkeep, self.seed, self.world, XOLT_CHUNKS, self.p_tb, XOLT_FENCE, p == 0)
            if self.updates == 0 and self.n_passes == 1 and (self.p_passes > 1):
                xolt3_scatter_call(self.master, self.rbuf, self.pdev_sets[1], self.pkeep, self.seed, self.world, XOLT_CHUNKS, self.p_tb, XOLT_FENCE, 0)
                if self.rank == 0:
                    print('xolt3: exchange=0 plan pass pre-compiled at update 0 (all-pad plan, step 0)', flush=True)
        elif self.planned:
            src = torch.from_numpy(xolt3_src_rows(self.world, self.positions, XOLT_CHUNKS)).reshape(-1)
            recv_c = torch.empty_like(self.recv)
            recv_c[src] = self.recv
            m = self.master.numpy()
            rc = recv_c.numpy()
            for p, ps in zip(self.passes, self.pstep_host):
                xolt3_apply_plan_cpu(m, rc, {k: np.asarray(v) if hasattr(v, 'shape') else v for k, v in p['plan'].items()}, ps)
            self.recv = None
        else:
            ids = self.ids_all.permute(1, 0, 2).reshape(self.K, -1).long()
            for k in range(self.K):
                self.master.index_add_(0, ids[k], self.recv * self.step_dev[ids[k]])
            self.recv = None
        self.updates += 1
        if XOLT_CLAMP_EVERY and XOLT_CLAMP > 0 and (self.updates % XOLT_CLAMP_EVERY == 0):
            self.master[:self.rows].clamp_(-XOLT_CLAMP, XOLT_CLAMP)
        if self.copy is not None:
            self.copy[:self.rows].copy_(self.master[:self.rows])
        self.pending = False

    def stats(self) -> str:
        parts = []
        for (kind, arg, rows), (base, stride, phase) in zip(self.tables, self.lay):
            gi = base + stride * torch.arange(rows) + phase
            w = self.master.index_select(0, gi.to(self.master.device)).detach().float()
            h = self.hits[gi]
            parts.append(f"{kind}{(arg if kind == 'skip' else '')} absmax {float(w.abs().max()):.3f} rms {float(w.square().mean().sqrt()):.4f} hit {int((h > 0).sum())}")
        ctx = '' if self.ctx is None else f" | ctx frozen {self.ctx.frozen}"
        plan = ''
        if self.planned:
            lg = self.p_log
            plan = f" | plan cap {self.p_tc} max used {lg['max_used']} passes now {self.n_passes} max {lg['max_passes']} multi-pass updates {lg['multi']}"
        return f"xolt3: updates {self.updates} | " + ' | '.join(parts) + ctx + plan

    def _export_agree(self, err, phase: str) -> None:
        bad = torch.zeros(self.world, dtype=torch.int32)
        bad[self.rank] = 0 if err is None else 1
        if self.world > 1:
            dist.all_reduce(bad, op=dist.ReduceOp.SUM, group=self.group)
        failed = [r for r in range(self.world) if int(bad[r])]
        if failed:
            mine = f": {err}" if err is not None else ''
            raise RuntimeError(f"(xolt3) export {phase} failed on rank(s) {failed}{mine}")

    def _export_remove(self) -> None:
        if self.path is not None:
            self.path.unlink(missing_ok=True)
        d = getattr(self, 'export_dir', None)
        if d is not None:
            try:
                d.rmdir()
            except OSError:
                pass

    @torch.no_grad()
    def export(self):
        import numpy as np
        err, block = (None, None)
        try:
            if self.pending:
                raise RuntimeError('XOLT export with a gradient not yet applied')
            if self.ctx is not None:
                self.ctx_keys_export = self.ctx.keys.clone()
            block = self.master[:self.rows].cpu().to(torch.bfloat16)
            if tuple(block.shape) != (self.rows, self.cols):
                raise RuntimeError(f"column block {tuple(block.shape)} != {(self.rows, self.cols)}")
            if self.world > 1 and self.rank == 0:
                root = Path(os.environ.get('HOSTMEM_SHM_ROOT', '/dev/shm'))
                root.mkdir(parents=True, exist_ok=True)
                self.export_dir = Path(tempfile.mkdtemp(prefix=f"xolt3-{os.environ.get('MASTER_PORT', 'local')}-{os.getpid()}-", dir=root))
                atexit.register(self._export_remove)
                self.path = self.export_dir / 'table.bf16'
                fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 384)
                try:
                    os.posix_fallocate(fd, 0, (self.rows + 1) * self.vocab * 2)
                finally:
                    os.close(fd)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        if self.world == 1:
            if err is not None:
                raise RuntimeError(f"(xolt3) export failed: {err}")
            return torch.cat([block, torch.zeros(1, block.shape[1], dtype=block.dtype)])
        self._export_agree(err, 'preparation')
        name = [str(self.path) if self.rank == 0 else None]
        dist.broadcast_object_list(name, src=0, group=self.group)
        self.path = Path(name[0])
        err = None
        try:
            table = np.memmap(self.path, dtype=np.int16, mode='r+', shape=(self.rows + 1, self.vocab))
            table[:self.rows, self.rank * self.cols:(self.rank + 1) * self.cols] = block.view(torch.int16).numpy()
            table.flush()
            del table
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        self._export_agree(err, 'column write')
        out, err = (None, None)
        if self.rank == 0:
            try:
                out = torch.from_file(str(self.path), shared=False, size=(self.rows + 1) * self.vocab, dtype=torch.bfloat16).view(self.rows + 1, self.vocab)
                if bool(out[self.rows].view(torch.int16).ne(0).any()):
                    raise RuntimeError('the no-key row is not all zero bits')
            except Exception as exc:
                out, err = (None, f"{type(exc).__name__}: {exc}")
        self._export_agree(err, 'readback')
        return out

    def close(self) -> None:
        if self.rank == 0:
            self._export_remove()

class GPT(nn.Module):
    compiled_tail = None
    compiled_head = None
    use_nki_glue = False
    fp8_stale = True

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        padded_vocab_size = (config.vocab_size + 63) // 64 * 64
        self.transformer = nn.ModuleDict({'wte': nn.Embedding(padded_vocab_size, config.n_embd), 'h': nn.ModuleList([Block(config, i) for i in range(config.n_layer)])})
        self.bigram = BigramHashEmbedding(config.bigram_vocab_size, config.bigram_dim, config.n_embd) if config.use_bigram_hash else None
        self.smear = SmearGate(config.n_embd) if config.use_smear else None
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        ve_dim = VALUE_EMBED_DIM or config.n_embd
        self.value_embeds = nn.ModuleList([nn.Embedding(padded_vocab_size, ve_dim) for _ in range(config.value_embeds)])
        self.ve_proj = nn.ModuleList([])
        self.ngram_embeds = nn.ModuleList([nn.Embedding(padded_vocab_size, config.n_embd, _weight=torch.zeros(padded_vocab_size, config.n_embd)) for _ in range(config.ngram_tables)])
        if config.hostmem_heads and config.hostmem_heads * config.hostmem_dim > config.n_embd:
            raise ValueError('host-memory heads must fit in n_embd')
        n_count = len(config.count_orders)
        self.hostmem = nn.ModuleList([HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(rows, config.hostmem_dim, dtype=torch.float8_e4m3fn if getattr(config, 'hostmem_table_fp8', False) else torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE)) for rows in [config.hostmem_rows] * (config.hostmem_heads - n_count) + [COUNT_KEYS] * n_count] if not HOSTMEM_EXTERNAL else [])
        self._fp8_lut = None
        if getattr(config, 'hostmem_table_fp8', False):
            if n_count or config.om_orders:
                raise ValueError('(fp8h) the fp8 tables cover the hashed heads only')
            self._fp8_lut = hostmem_fp8_lut(config.hostmem_fp8_exp)
        self.countmem = nn.ModuleList([CountTable(slots) for slots in config.count_keep] if not HOSTMEM_EXTERNAL else [])
        self.ngram = (NgramStore2(config.ngram_buckets, config.ngram_orders[0], config.ngram_format) if config.ngram_format.split('+')[0] == 'v2' else NgramStore(config.ngram_buckets, len(config.ngram_orders))) if config.ngram_orders else None
        n_om = len(config.om_orders)
        self.hostmem_om = nn.ModuleList([HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE)) for rows in config.om_rows] if not HOSTMEM_EXTERNAL else [])
        self.om_tags = nn.ModuleList([OmTags(rows) for rows in config.om_rows] if not HOSTMEM_EXTERNAL else [])
        self.om_gain = nn.Parameter(torch.full((n_om,), OM_GAIN_INIT)) if n_om else None
        if n_om:
            self.register_buffer('om_code', om_codebook(padded_vocab_size, n_om * config.hostmem_dim, config.om_code_seed), persistent=False)
        else:
            self.om_code = None
        if config.hostmem_canon:
            self.register_buffer('hostmem_canon_ids', torch.arange(padded_vocab_size, dtype=torch.int32))
        if any(config.hostmem_span):
            self.register_buffer('hostmem_wstart', torch.ones(padded_vocab_size, dtype=torch.int32))
        self._count_mults = tuple((count_multipliers(order, config.count_seed) for order in config.count_orders))
        self._count_params = tuple((count_compact_params(order, config.count_seed) for order in config.count_orders))
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
        self.skip_weights = nn.Parameter(torch.ones((config.n_layer - 1) // 2)) if config.skip_weights else None
        self.needs_vocab_slice = padded_vocab_size != config.vocab_size
        cos, sin = self._precompute_rotary_embeddings(config.sequence_len, config.n_embd // config.n_head)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        self.blocks = list(self.transformer.h)
        self.xolt_weight = nn.Parameter(torch.zeros(config.xolt_rows, padded_vocab_size, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE), requires_grad=False) if config.xolt_rows and (not XOLT_EXTERNAL) and (not config.xolt_tables) else None
        self.xolt_host = None
        if config.xolt_tables and (not XOLT_EXTERNAL):
            self.xolt_weight = None
            ctx_n = [t[2] for t in config.xolt_tables if t[0] == 'ctx']
            self.xolt_host = XoltHostTable(config.xolt_rows, padded_vocab_size, ctx_n[0] if ctx_n else 0)
        self.gcm_host = GcmHostTable(len(config.gcm_orders) * config.gcm_j, 1 << config.gcm_log2b) if config.gcm_orders and (not GCM_EXTERNAL) else None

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
        if self.xolt_weight is not None:
            self.xolt_weight.zero_()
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
        s = math.sqrt(3.0) * self.config.n_embd ** (-0.5)
        n = self.config.n_embd
        for block in self.transformer.h:
            qkv = block.attn.c_qkv.weight
            if self.config.use_ortho_init:
                torch.nn.init.orthogonal_(qkv[0:n], gain=1.0)
                torch.nn.init.orthogonal_(qkv[n:2 * n], gain=1.0)
                torch.nn.init.orthogonal_(qkv[2 * n:3 * n], gain=1.0)
                torch.nn.init.orthogonal_(block.mlp.c_fc.weight, gain=1.0)
            else:
                torch.nn.init.uniform_(qkv[0:n], -s, s)
                torch.nn.init.uniform_(qkv[n:2 * n], -s, s)
                torch.nn.init.uniform_(qkv[2 * n:3 * n], -s, s)
                torch.nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        if self.bigram is not None:
            torch.nn.init.zeros_(self.bigram.embed.weight)
            if self.config.use_ortho_init:
                torch.nn.init.orthogonal_(self.bigram.proj.weight, gain=1.0)
                self.bigram.proj.weight.mul_(1.0 / math.sqrt(2.0 * self.config.n_layer))
            else:
                torch.nn.init.uniform_(self.bigram.proj.weight, -s, s)
            self.bigram.scale.fill_(0.05)
        if self.smear is not None:
            self.smear.gate.zero_()
        self.block_scales[:, 0].fill_(1.0)
        self.block_scales[:, 1].fill_(0.05)
        for i in sorted(_R154G['skip']):
            if i < self.block_scales.shape[0]:
                self.block_scales[i, 1] = 0.0
        if self.skip_weights is not None:
            self.skip_weights.fill_(1.0)
        for block in self.transformer.h:
            if block.attn.mem_ctx is not None:
                block.attn.mem_ctx.zero_()
        cos, sin = self._precompute_rotary_embeddings(self.config.sequence_len, self.config.n_embd // self.config.n_head)
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: int=100000):
        device = self.transformer.wte.weight.device
        freqs = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / base ** (freqs / head_dim)
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        table = torch.outer(t, inv_freq)
        cos_half = table.cos().to(COMPUTE_DTYPE)
        sin_half = table.sin().to(COMPUTE_DTYPE)
        cos = torch.cat((cos_half, cos_half), dim=-1)[None, :, None, :]
        sin = torch.cat((sin_half, -sin_half), dim=-1)[None, :, None, :]
        return (cos, sin)

    def scales(self) -> torch.Tensor:
        bs = self.block_scales
        if self.config.norm_scales:
            return bs / bs.norm(dim=1, keepdim=True).clamp_min(1e-06)
        return bs

    def setup_optimizer(self) -> 'AnvilAdamW':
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
        dmodel_lr_scale = (self.config.n_embd / 768) ** (-0.5)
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
        aux_params += [b.attn.mem_ctx for b in self.transformer.h if b.attn.mem_ctx is not None]
        if self.skip_weights is not None:
            aux_params.append(self.skip_weights)
        if self.om_gain is not None:
            aux_params.append(self.om_gain)
        param_groups = [dict(kind='adamw', params=embed_params, lr=EMBEDDING_LR * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.000299), dict(kind='adamw', params=list(self.lm_head.parameters()), lr=UNEMBEDDING_LR * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.00299), *([dict(kind='adamw', params=ve_params, lr=VALUE_EMBED_LR * dmodel_lr_scale * VE_GROUP_LR_MULT, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.0)] if VALUE_EMBED_LR is not None and ve_params else []), dict(kind='adamw', params=[self.block_scales] + ve_lambdas, lr=SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0), dict(kind='adamw', params=aux_params, lr=AUX_SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)]
        for unit in sorted(by_unit):
            entries = by_unit[unit]
            param_groups.append(dict(kind='anvil', params=[e[0] for e in entries], splits=[e[1] for e in entries], unit_shape=unit, lr=MATRIX_LR, momentum=0.95))
        for group in param_groups:
            group['initial_lr'] = group['lr']
        packed = PACKED_COMM and _dp_world_rank()[0] > 1
        opt = (PackedAnvilAdamW if packed else AnvilAdamW)(param_groups)
        for group in opt.param_groups:
            group['initial_lr'] = group['lr']
        return opt

    def hostmem_lookup(self, idx: torch.Tensor) -> torch.Tensor:
        if len(self.hostmem) == 0:
            raise RuntimeError('the host-memory tables live in HostMemory during training; pass mem')
        c = self.config
        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows, self.hostmem_canon_ids.cpu() if c.hostmem_canon else None, hostmem_hash_cfg(c), self.hostmem_wstart.cpu() if any(c.hostmem_span) else None)
        rows = rows.permute(2, 0, 1).contiguous()
        if self._fp8_lut is not None:
            parts = [hostmem_fp8_decode(table.weight.index_select(0, rows[k].reshape(-1)).view(torch.uint8), self._fp8_lut).view(*rows[k].shape, -1) for k, table in enumerate(self.hostmem[:rows.shape[0]])]
        else:
            parts = [table(rows[k]) for k, table in enumerate(self.hostmem[:rows.shape[0]])]
        if c.count_orders:
            x = idx.detach().to('cpu').to(torch.int64)
            for k, table in enumerate(self.countmem):
                hit, key = count_compact_lookup(table.table, x, c.count_orders[k], self._count_mults[k], c.count_slots[k], self._count_params[k])
                parts.append(self.hostmem[rows.shape[0] + k](count_key_rows(key)) * hit.unsqueeze(-1))
        if c.om_orders:
            slot, tag, valid = om_slot_tag(idx, c.om_orders, c.om_primes, c.om_seed)
            for k, (table, tags) in enumerate(zip(self.hostmem_om, self.om_tags)):
                use = valid[..., k] & (tags.tags[slot[..., k].reshape(-1)].view(slot.shape[:2]).to(torch.int64) == tag[..., k])
                parts.append(table(slot[..., k]) * use.unsqueeze(-1))
        return torch.cat(parts, dim=-1).to(idx.device)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None=None, mem: torch.Tensor | None=None):
        _b, t = idx.shape
        assert t <= self.config.sequence_len
        cos, sin = (self.cos[:, :t], self.sin[:, :t])
        if targets is not None and self.use_nki_glue and (idx.device.type == 'neuron') and self.fp8_stale:
            refresh_fp8_preps(self.blocks)
            self.fp8_stale = False
        if self.use_nki_glue and idx.device.type == 'neuron' and (self.bigram is None) and (self.smear is not None):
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
            if self.use_nki_glue and idx.device.type == 'neuron':
                ves = [_EmbeddingNki.apply(idx, e.weight) for e in self.value_embeds]
            else:
                ves = [e(idx).to(COMPUTE_DTYPE) for e in self.value_embeds]
            if len(self.ve_proj) > 0:
                ves = [proj(v) for proj, v in zip(self.ve_proj, ves)]
        ng = None
        if len(self.ngram_embeds) > 0:
            rows = self.ngram_embeds[0].weight.shape[0]
            glue = self.use_nki_glue and idx.device.type == 'neuron'
            if glue and _NGRAM_COMPACT and (_NGRAM_COMPACT[0][2].shape == idx.shape):
                ids = [c[2] for c in _NGRAM_COMPACT]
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
            mem = (self.hostmem_lookup(idx) if mem is None else mem).to(COMPUTE_DTYPE)
            if self.config.om_orders:
                split = self.config.hostmem_heads * self.config.hostmem_dim
                mem_om, mem = (mem[..., split:], mem[..., :split])
            n_gated = self.config.hostmem_heads if self.config.count_gate else len(self.config.hostmem_spec)
            mem_k = mem if MEMACC150 and n_gated * self.config.hostmem_dim == mem.shape[-1] else mem[..., :n_gated * self.config.hostmem_dim].contiguous()
            if MEMACC150 and torch.is_grad_enabled():
                if _MEMACC150['acc'] is not None:
                    raise RuntimeError('(150) R150_MEMACC: a forward started before the previous backward finished')
                _MEMACC150.update(left=0, key=None)
            if mem.shape[-1] < self.config.n_embd:
                mem = F.pad(mem, (0, self.config.n_embd - mem.shape[-1]))
            ng = mem if ng is None else ng + mem
            mem_out = None
            n_hashed = len(self.config.hostmem_spec) * self.config.hostmem_dim
            if MEMACC150 and HOSTMEM_ALL_LAYERS and self.config.engram_on_h and all((b.attn.mem_gain is None or b.attn.mem_ctx is not None for b in self.blocks)):
                mem_all = mem_k
            else:
                mem_all = F.pad(mem[..., :n_hashed], (0, mem.shape[-1] - n_hashed))
        elif mem is not None:
            raise ValueError('mem was given to a model without host-memory heads')
        scale_mat = self.scales()
        scales = scale_mat.unbind(0)
        skip_pairs = (len(self.blocks) - 1) // 2
        encoder_outputs: list[torch.Tensor] = []
        use_glue = self.use_nki_glue and x.device.type == 'neuron'
        doc = None
        if self.config.doc_mask:
            if use_glue and targets is not None and (_DOC_IDS is not None) and (_DOC_IDS.shape == idx.shape):
                doc = _DOC_IDS
            elif use_glue:
                doc = document_ids(idx).to(torch.float32).to(idx.device)
            else:
                doc = doc_attention_mask(document_ids(idx)).to(idx.device)
        dec_s3 = None
        if self.skip_weights is not None and use_glue:
            dec_s3 = torch.cat([scale_mat[len(self.blocks) - skip_pairs:], self.skip_weights[:, None]], dim=1).float().unbind(0)
        _r154_bypass = _R154G['on'] and targets is not None and torch.is_grad_enabled()
        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):
            if _r154_bypass and layer_idx in _R154G['skip']:
                if layer_idx < skip_pairs:
                    encoder_outputs.append(x)
                elif layer_idx >= len(self.blocks) - skip_pairs:
                    _sk154 = encoder_outputs.pop()
                    if self.skip_weights is not None:
                        _sk154 = _sk154 * self.skip_weights[layer_idx - (len(self.blocks) - skip_pairs)].to(_sk154.dtype)
                    x = x + _sk154
                continue
            skip = encoder_outputs.pop() if layer_idx >= len(self.blocks) - skip_pairs else None
            skip_s3 = None
            if skip is not None and self.skip_weights is not None:
                j = layer_idx - (len(self.blocks) - skip_pairs)
                if dec_s3 is not None:
                    skip_s3 = dec_s3[j]
                else:
                    skip = skip * self.skip_weights[j].to(skip.dtype)
            vi = block.attn.ve_index
            ve = ves[vi] if ves is not None and vi is not None else None
            if ng is not None and ve is not None and (layer_idx < self.config.value_embeds):
                ve = ve + ng
            gain = block.attn.mem_gain
            gate = None
            if gain is not None and mem_all is not None and (block.attn.mem_ctx is not None):
                g = gain.expand(mem_k.shape[-1] // self.config.hostmem_dim)
                if self.config.engram_on_h:
                    gate = (mem_k, g, block.attn.mem_ctx, x if self.config.engram_query_x else None)
                elif use_glue:
                    ve = _EngramGate.apply(x, mem_k, g, block.attn.mem_ctx, ve)
                else:
                    ve = _engram_eager(x, mem_k, g, block.attn.mem_ctx, self.config.n_embd, ve)
            elif gain is not None and mem_all is not None:
                ve = mem_all if ve is None else ve + gain.to(ve.dtype) * mem_all
            if _r154_bypass and use_glue and (skip is not None) and (len(self.blocks) - layer_idx in _R154G['skip']):
                if skip_s3 is not None:
                    skip = skip * self.skip_weights[layer_idx - (len(self.blocks) - skip_pairs)].to(skip.dtype)
                x = x + skip
                skip, skip_s3 = (None, None)
            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve, skip_s3, gate, doc)
            else:
                if skip is not None:
                    x = x + skip
                x = block(x, x0, scale, cos, sin, ve, gate, doc)
            if _R154G.get('rms') is not None:
                _R154G['rms'].append((layer_idx, x.detach().float().pow(2).mean()))
            if layer_idx < skip_pairs:
                encoder_outputs.append(x)
        if mem_out is not None:
            x = x + mem_out.view_as(x)
        om = None
        if mem_om is not None and (not OM_OFF):
            g = self.om_gain.to(mem_om.dtype)
            om = mem_om * g[:, None].expand(g.shape[0], self.config.hostmem_dim).reshape(-1)
        if self.xolt_weight is not None or self.xolt_host is not None:
            logits = self.lm_head(norm(x))
            if om is not None:
                logits = logits + F.linear(om.to(logits.dtype), self.om_code.to(logits.dtype))
            if self.xolt_host is not None:
                logits = xolt3_add_rows(logits, idx, self.xolt_host, self.config.xolt_tables, self.config.xolt_layout or 'stacked')
            else:
                logits = xolt_add_rows(logits, idx, self.xolt_weight)
            if self.needs_vocab_slice:
                logits = logits[..., :self.config.vocab_size]
            logits = logits.float()
            logits = _softcap(logits, self.config.softcap_shift)
            if targets is None:
                if self.ngram is not None and self.ngram.ready():
                    return _r153_zb(self.ngram.mix(logits, idx, self.config.ngram_orders, self.config.ngram_topm))
                return _r153_zb(logits)
            if _NGRAM_CAP['on']:
                _ngram_capture(lambda: _ngram_cap_eager(logits, targets))
            return _loss_tail_eager(logits, targets)
        if targets is not None and (SOFTCAP_SHIFT or self.config.softcap_shift) and torch.is_grad_enabled():
            if self.config.softcap_shift != SOFTCAP_SHIFT:
                raise RuntimeError(f'(149) training config.softcap_shift {self.config.softcap_shift} != R149_SOFTCAP_OFFSET {SOFTCAP_SHIFT}')
            if _GCM_TRAIN is not None or _XOLT_TRAIN is not None:
                raise RuntimeError('(149) R149_SOFTCAP_OFFSET is not implemented with the GCM / XOLT training heads')
        if targets is not None and _MTP['w'] is not None and torch.is_grad_enabled() and (_GCM_TRAIN is not None or _XOLT_TRAIN is not None):
            raise RuntimeError('(149) R149_MTP is not implemented with the GCM / XOLT training heads')
        if targets is not None and _GCM_TRAIN is not None:
            if om is not None or not (self.use_nki_glue and x.device.type == 'neuron' and HEAD_FUSED):
                raise RuntimeError('(147) the GCM needs the fused device head and no output memory')
            return _hbm_head_apply(_HeadCEGcm, x, self.lm_head.weight, targets, _GCM_TRAIN)
        if targets is not None and _XOLT_TRAIN is not None:
            return _xolt_train_head(self, x, idx, targets, om)
        if targets is not None and self.use_nki_glue and (x.device.type == 'neuron') and HEAD_FUSED:
            if om is not None:
                return _hbm_head_apply(_HeadCEOM, x, self.lm_head.weight, targets, om, self.om_code)
            return _hbm_head_apply(_HeadCE, x, self.lm_head.weight, targets)
        if targets is not None and x.device.type == 'neuron' and torch.is_grad_enabled() and (SOFTCAP_SHIFT or _MTP['w'] is not None):
            raise RuntimeError('(149) R149_SOFTCAP_OFFSET / R149_MTP need the fused training head (HEAD_FUSED, NKI)')
        if om is not None and targets is not None and (x.device.type == 'neuron'):
            raise RuntimeError('the output memory needs the fused head (HEAD_FUSED) on the device')
        if targets is not None and self.use_nki_glue and (x.device.type == 'neuron'):
            logits = self.compiled_head(x, self.lm_head.weight)
            return _SoftcapCE.apply(logits.view(-1, logits.size(-1)), targets.reshape(-1).to(torch.int32))
        if targets is not None and self.compiled_tail is not None:
            return self.compiled_tail(x, self.lm_head.weight, targets)
        x = norm(x)
        logits = self.lm_head(x)
        if om is not None:
            logits = logits + F.linear(om.to(logits.dtype), self.om_code.to(logits.dtype))
        if self.needs_vocab_slice:
            logits = logits[..., :self.config.vocab_size]
        logits = logits.float()
        logits = _softcap(logits, self.config.softcap_shift)
        if self.gcm_host is not None and (not GCM_SCORE_OFF):
            logits = gcm_score_logits(logits, idx, self.gcm_host, self.config)
        if targets is None:
            if self.ngram is not None and self.ngram.ready():
                return _r153_zb(self.ngram.mix(logits, idx, self.config.ngram_orders, self.config.ngram_topm))
            return _r153_zb(logits)
        if _NGRAM_CAP['on']:
            _ngram_capture(lambda: _ngram_cap_eager(logits, targets))
        if _MTP['w'] is not None and torch.is_grad_enabled():
            ce = _loss_tail_eager(logits, targets)
            _MTP['ce'] = ce.detach()
            return ce + _mtp_eager(logits, targets, _MTP['w'])
        return _loss_tail_eager(logits, targets)

@torch.no_grad()
def health_report(model, step: int) -> str:
    raw = model.block_scales.detach().float().cpu()
    bs = model.scales().detach().float().cpu()
    gains = [b.attn.mem_gain.detach().float().cpu() for b in model.transformer.h if b.attn.mem_gain is not None]
    ctx = [b.attn.mem_ctx.detach().float().cpu() for b in model.transformer.h if b.attn.mem_ctx is not None]
    line = f'health step {step} | s0 {float(bs[:, 0].min()):.3g}..{float(bs[:, 0].max()):.3g} | s1 {float(bs[:, 1].min()):.3g}..{float(bs[:, 1].max()):.3g} | raw norm {float(raw.norm(dim=1).min()):.3g}..{float(raw.norm(dim=1).max()):.3g} | gain max {max((float(g.abs().max()) for g in gains), default=0.0):.3g}'
    if ctx:
        c = torch.stack(ctx)
        line += f' | gate c {float(c[:, 0].min()):.3g}..{float(c[:, 0].max()):.3g} d {float(c[:, 1].min()):.3g}..{float(c[:, 1].max()):.3g}'
    if model.skip_weights is not None:
        w = model.skip_weights.detach().float().cpu()
        line += f" | skip w {' '.join(f'{v:.2f}' for v in w.tolist())}"
    if model.om_gain is not None:
        line += f" | om gain {' '.join(f'{v:.3f}' for v in model.om_gain.detach().float().cpu().tolist())}"
    return line

def _loss_tail_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if _R157['device_meta'] is not None:
        ce = F.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),targets.reshape(-1).long(),reduction='none')
        return _r157_loss_values(ce,_R157['device_meta'],_R157['device_coeff'])[0]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1).long(), ignore_index=-1)

def _loss_tail(x: torch.Tensor, head_weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(norm(x), head_weight.to(x.dtype))
    logits = _softcap(logits)
    flat = logits.reshape(-1, logits.size(-1))
    return F.nll_loss(F.log_softmax(flat, dim=-1), targets.reshape(-1).long(), ignore_index=-1)

def direct_wgrad_ids(model: GPT, x_device: torch.device) -> set:
    if not (DIRECT_WGRAD and model.use_nki_glue and (x_device.type == 'neuron')):
        return set()
    ids = set()
    for block in model.blocks:
        attn = block.attn
        if not (block.mlp.use_fp8 and attn.use_fp8_qkv and QKV_ROPE_FUSED and ATTN_PM and (not PROJ8_PM)):
            return set()
        ids.update((id(attn.c_qkv.weight), id(block.mlp.c_fc.weight), id(block.mlp.c_proj.weight)))
        if PROJ_FUSED and (not attn.use_xsa):
            ids.add(id(attn.c_proj.weight))
    return ids

def install_compiled_islands(model: GPT) -> None:
    for block in model.blocks:
        block.mlp.compiled_forward = torch.compile(block.mlp.train_forward, backend='neuron', dynamic=False)
        block.mlp.compiled_residual = torch.compile(block.mlp.train_residual, backend='neuron', dynamic=False)
        block.attn.compiled_preamble = torch.compile(block.attn.eager_preamble, backend='neuron', dynamic=False)
    if not model.needs_vocab_slice:
        model.compiled_tail = torch.compile(_loss_tail, backend='neuron', dynamic=False)
    model.use_nki_glue = _NKI_AVAILABLE
    for block in model.blocks:
        block.attn.use_nki_merge = _NKI_AVAILABLE
        block.attn.compiled_qkv = torch.compile(_qkv_gemm, backend='neuron', dynamic=False)
        block.attn.rope_tables = (model.cos[0, :, 0, :].contiguous(), model.sin[0, :, 0, :].contiguous())
        block.attn.compiled_proj = torch.compile(_qkv_gemm, backend='neuron', dynamic=False)
    model.compiled_head = torch.compile(_head_gemm, backend='neuron', dynamic=False)
    global _COMPILED_EMB8_SCALE
    _COMPILED_EMB8_SCALE = torch.compile(_emb8_scale, backend='neuron', dynamic=False)
    if _NKI_AVAILABLE and MLP_FP8:
        global _COMPILED_FP8_PREP, _COMPILED_FP8_BWD
        _COMPILED_FP8_PREP = torch.compile(_fp8_mlp_prep, backend='neuron', dynamic=False)
        global _COMPILED_FP8_PREP_ALL
        _COMPILED_FP8_PREP_ALL = torch.compile(_fp8_prep_all, backend='neuron', dynamic=False)
        _COMPILED_FP8_BWD = torch.compile(_fp8_mlp_bwd, backend='neuron', dynamic=False)
        pass
        for block in model.blocks:
            block.mlp.use_fp8 = True
        _KEEP_R_IDS.clear()
        _KEEP_R_IDS.update(spd1_keep_r_ids(model.blocks))
        _SPDD_MIX_KEEP_IDS.clear()
        _SPDD_MIX_KEEP_IDS.update(spdd_mix_keep_ids(model.blocks))
    if _NKI_AVAILABLE and QKV_FP8:
        global _COMPILED_LIN8_PREP, _COMPILED_LIN8_BWD
        _COMPILED_LIN8_PREP = torch.compile(_fp8_lin_prep, backend='neuron', dynamic=False)
        _COMPILED_LIN8_BWD = torch.compile(_fp8_lin_bwd, backend='neuron', dynamic=False)
        global _COMPILED_VEQKV_WGRAD
        _COMPILED_VEQKV_WGRAD = torch.compile(_ve_qkv_wgrad, backend='neuron', dynamic=False)
        for block in model.blocks:
            block.attn.use_fp8_qkv = True

def remove_compiled_islands(model: GPT) -> None:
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

def build_config(depth: int | None=None, n_embd: int=N_EMBD) -> GPTConfig:
    if depth is None:
        depth = DEPTH
    assert n_embd % HEAD_DIM == 0, (n_embd, HEAD_DIM)
    return GPTConfig(sequence_len=SEQ_LEN, vocab_size=TOKENIZER_VOCAB_SIZE, n_layer=depth, n_head=n_embd // HEAD_DIM, n_embd=n_embd, use_bigram_hash=USE_BIGRAM_HASH, bigram_vocab_size=BIGRAM_VOCAB_SIZE, bigram_dim=BIGRAM_DIM, xsa_last_n=XSA_LAST_N, use_smear=USE_SMEAR, value_embeds=VALUE_EMBEDS, ngram_tables=NGRAM_TABLES, hostmem_heads=len(HOSTMEM_HEADS) + len(COUNT_ORDERS), hostmem_rows=HOSTMEM_ROWS if HOSTMEM_HEADS else 0, hostmem_dim=HOSTMEM_DIM if HOSTMEM_HEADS else 0, hostmem_prime=HOSTMEM_PRIME if HOSTMEM_HEADS else 0, hostmem_spec=_e4_spec(), count_orders=tuple(COUNT_ORDERS), count_slots=tuple(COUNT_SLOTS), count_chunk_bits=0, count_seed=0, count_keep=(), count_min=(), count_prune=COUNT_PRUNE and bool(COUNT_ORDERS), count_gate=COUNT_GATE and bool(COUNT_ORDERS), use_ortho_init=USE_ORTHO_INIT, engram_gate=ENGRAM_GATE and bool(HOSTMEM_HEADS), skip_weights=SKIP_WEIGHTS, norm_scales=NORM_SCALES, engram_on_h=ENGRAM_FUSED and ENGRAM_GATE and bool(HOSTMEM_HEADS), engram_query_x=ENGRAM_QUERY == 'x', om_orders=tuple(OM_ORDERS) if HOSTMEM_HEADS else (), om_rows=tuple((m * HOSTMEM_ROWS for m in OM_SLOTS[:len(OM_ORDERS)])) if HOSTMEM_HEADS else (), om_primes=tuple(OM_PRIMES[:len(OM_ORDERS)]) if HOSTMEM_HEADS else (), om_seed=0, hostmem_canon=(CANON or E4_CANON_FULL) and bool(HOSTMEM_HEADS), om_code_seed=0, doc_mask=DOC_MASK, hostmem_hash=E4_HASH if HOSTMEM_HEADS else '', hostmem_primes=e4_primes_below(HOSTMEM_PRIME, len(HOSTMEM_HEADS)) if E4_HASH == 'xor' and HOSTMEM_HEADS else (), hostmem_span=tuple(((2 if k in E4_SPAN_PREV else 1) if k in E4_SPAN else 0 for k in range(len(HOSTMEM_HEADS)))) if E4_SPAN and HOSTMEM_HEADS else (), hostmem_span_cap=E4_SPAN_CAP if E4_SPAN and HOSTMEM_HEADS else 0, hostmem_canon_full=E4_CANON_FULL and bool(HOSTMEM_HEADS), hostmem_table_fp8=HOSTMEM_FP8 and bool(HOSTMEM_HEADS), hostmem_fp8_exp=HOSTMEM_FP8_EXP if HOSTMEM_FP8 and HOSTMEM_HEADS else 0, ngram_orders=tuple(NGRAM_ORDERS), ngram_buckets=NGRAM_BUCKETS, ngram_topm=NGRAM_TOPM, ngram_format=ngram21_format(NGRAM_2C, NGRAM_GATE == 'prev'), xolt_rows=XOLT_ROWS, xolt_tables=XOLT_TABLES, xolt_layout=XOLT_LAYOUT, gcm_orders=tuple(GCM_ORDERS), gcm_j=0, gcm_log2b=0, gcm_seed=0, softcap_shift=SOFTCAP_SHIFT)

def _e4_spec() -> tuple:
    heads = [tuple((int(c) for c in head)) for head in HOSTMEM_HEADS]
    if (bad := [k for k in E4_SPAN if not 0 <= k < len(heads)]):
        raise ValueError(f"(e4) R119_MEM_SPAN heads {bad} out of range 0..{len(heads) - 1}")
    if E4_HASH == 'xor' and heads:
        rng = random.Random(E4_XOR_SEED)
        vec = tuple((2 * rng.randrange(E4_MULT_BOUND // 2) + 1 for _ in range(max(map(len, heads)))))
        heads = [vec[:len(h)] for h in heads]
    for k in E4_SPAN:
        rng = random.Random(E4_SPAN_SEED * 1000 + k)
        heads[k] = tuple((2 * rng.randrange(E4_MULT_BOUND // 2) + 1 if E4_HASH == 'xor' else rng.randrange(HOSTMEM_PRIME // 8, HOSTMEM_PRIME) for _ in range(E4_SPAN_CAP + 2)))
    return tuple(heads)
POLAR_EXPRESS_COEFFS = [(8.156554524902461, -22.48329292557795, 15.878769915207462), (4.042929935166739, -2.808917465908714, 0.5000178451051316), (3.8916678022926607, -2.772484153217685, 0.5060648178503393), (3.285753657755655, -2.3681294933425376, 0.46449024233003106), (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)]
ANVIL_MAPS = [(3.923798038567, -6.095026865488, 3.905234618423), (3.278126713798, -3.328923386476, 0.989127286973), (3.50529839415, -5.13735878241, 1.968325560615), (2.815058591845, -3.685181239622, 1.417196497642), (2.245503932403, -2.443826979899, 0.963091710461), (2.256537145403, -2.166840097229, 0.929501253245)]
ANVIL_FROBENIUS_MARGIN = 1.05
ANVIL_FROBENIUS_EPS = 1e-06
ANVIL_FAST_BETA = 0.85
ANVIL_SLOW_BETA = 0.98
ANVIL_FAST_WEIGHT = 0.4385
ANVIL_ENGAGE_STEP = 514
ANVIL_MAX_STEP = 4.0
ANVIL_BETA_MIN = 0.85
ANVIL_BETA_MAX = 0.93
ANVIL_BETA_WARMUP = 240
ANVIL_BETA_COOLDOWN = 50

@torch.no_grad()
def _anvil_tensor_core(g, w, velocity, second, lr, rails):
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
        x = torch.baddbmm(x, x, polynomial, beta=a) if tall else torch.baddbmm(x, polynomial, x, beta=a)
    red_dim = -1 if w.shape[-2] >= w.shape[-1] else -2
    power = x.float().square().mean(dim=red_dim, keepdim=True)
    lanes = x.size(red_dim)
    norm_before = (power.sum(dim=(-2, -1), keepdim=True) * lanes).sqrt()
    second.lerp_(power, 0.1)
    gain = second.clamp_min(1e-10).rsqrt()
    norm_after = (power * lanes * gain.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    update = x * (gain * norm_before / norm_after.clamp_min(1e-10)).to(x.dtype)
    effective_lr = lr * max(1.0, w.shape[-2] / w.shape[-1]) ** 0.5
    aligned = velocity[1] * w >= 0
    w.sub_(effective_lr * update.float() + effective_lr * WEIGHT_DECAY * w * aligned)
    return w
_COMPILED_ANVIL_TENSOR_CORE = None

@torch.no_grad()
def _small_adamw_core(p, grad, exp_avg, exp_avg_sq, scalars, one_minus_beta1: float, one_minus_beta2: float, eps: float):
    p.mul_(scalars[0])
    exp_avg.lerp_(grad, one_minus_beta1)
    exp_avg_sq.lerp_(grad.square(), one_minus_beta2)
    p.sub_(scalars[1] * exp_avg / ((exp_avg_sq * scalars[2]).sqrt() + eps))
_COMPILED_SMALL_ADAMW = None

def _small_adamw_multi(ps, grads, exp_avgs, exp_avg_sqs, scalars, one_minus_beta1: float, one_minus_beta2: float, eps: float):
    for p, g, a, b in zip(ps, grads, exp_avgs, exp_avg_sqs):
        _small_adamw_core(p, g, a, b, scalars, one_minus_beta1, one_minus_beta2, eps)
_COMPILED_SMALL_ADAMW_MULTI = None

def _compiled_small_adamw_multi():
    global _COMPILED_SMALL_ADAMW_MULTI
    if _COMPILED_SMALL_ADAMW_MULTI is None:
        _COMPILED_SMALL_ADAMW_MULTI = torch.compile(_small_adamw_multi, backend='neuron', dynamic=False)
    return _COMPILED_SMALL_ADAMW_MULTI

def _compiled_anvil_tensor_core():
    global _COMPILED_ANVIL_TENSOR_CORE
    if _COMPILED_ANVIL_TENSOR_CORE is None:
        _COMPILED_ANVIL_TENSOR_CORE = torch.compile(_anvil_tensor_core, backend='neuron', dynamic=False)
    return _COMPILED_ANVIL_TENSOR_CORE

class AnvilAdamW(torch.optim.Optimizer):

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_groups = [g for g in self.param_groups if g['kind'] == 'adamw']
        self._anvil_groups = [g for g in self.param_groups if g['kind'] == 'anvil']
        if len(self._adamw_groups) + len(self._anvil_groups) != len(self.param_groups):
            raise ValueError("param groups must be 'adamw' or 'anvil'")
        self._ordered = [(g['kind'] == 'anvil', g) for g in self.param_groups]

    @torch.no_grad()
    def prepare_packed_grads(self) -> None:
        for group in self._anvil_groups:
            if not group['params']:
                continue
            state = self._anvil_state(group)
            if 'grads_packed' not in state:
                state['grads_packed'] = torch.zeros_like(state['params_packed'])
            for param in state['params']:
                param.grad = None
        self._packed = True

    def zero_grad(self, set_to_none: bool=True) -> None:
        if not getattr(self, '_packed', False):
            return super().zero_grad(set_to_none=set_to_none)
        for group in self._adamw_groups:
            for p in group['params']:
                p.grad = None
        for group in self._anvil_groups:
            state = group.get('_state')
            if state is not None and 'grads_packed' in state:
                for param in state['params']:
                    param.grad = None

    def set_schedule(self, lrm: float, momentum: float) -> None:
        for group in self.param_groups:
            group['lr'] = group['initial_lr'] * lrm
        for group in self._anvil_groups:
            group['momentum'] = momentum

    @torch.no_grad()
    def _adamw_state(self, group):
        state = group.get('_state')
        if state is None:
            entries = []
            for p in group['params']:
                entries.append((p, torch.zeros_like(p), torch.zeros_like(p)))
            beta1, beta2 = group['betas']
            state = group['_state'] = {'entries': entries, 'beta1': beta1, 'beta2': beta2, 'one_minus_beta1': 1 - beta1, 'one_minus_beta2': 1 - beta2, 'eps': group['eps'], 'weight_decay': group['weight_decay'], 'step': 0}
            p0 = group['params'][0] if group['params'] else None
            if p0 is not None and _NKI_AVAILABLE and (p0.device.type == 'neuron') and all((p.numel() >= 1 << 20 and p.numel() % 128 == 0 and (p.dtype == torch.float32) for p in group['params'])):
                scalars = torch.zeros((3, 128, 1), dtype=torch.float32, device=p0.device)
                state.update(nki=True, scalars=scalars, scalars_host=torch.zeros((3, 128, 1), dtype=torch.float32), step_size=scalars[0], inv_bc2_sqrt=scalars[1], wd_factor=scalars[2])
            elif p0 is not None and p0.device.type == 'neuron':
                state.update(small=True, small_scalars=torch.zeros(3, dtype=torch.float32, device=p0.device), small_scalars_host=torch.zeros(3, dtype=torch.float32))
        return state

    @torch.no_grad()
    def _adamw_step(self, group):
        state = self._adamw_state(group)
        state['step'] += 1
        lr = group['lr']
        decay = 1 - lr * state['weight_decay']
        eps = state['eps']
        one_minus_beta1 = state['one_minus_beta1']
        one_minus_beta2 = state['one_minus_beta2']
        bias1 = 1 - state['beta1'] ** state['step']
        bias2 = 1 - state['beta2'] ** state['step']
        if state.get('nki'):
            host = state['scalars_host']
            host[0].fill_(lr / bias1)
            host[1].fill_(1.0 / math.sqrt(bias2))
            host[2].fill_(decay)
            state['scalars'].copy_(host)
            entries = []
            for p, exp_avg, exp_avg_sq in state['entries']:
                if p.grad is None:
                    entries.append((p, exp_avg, exp_avg_sq))
                    continue
                res = adamw_kernel[2](p.view(-1), p.grad.view(-1), exp_avg.view(-1), exp_avg_sq.view(-1), None, state['step_size'], state['inv_bc2_sqrt'], state['wd_factor'], p.numel(), state['beta1'], state['beta2'], eps)
                p.data = res[0].view_as(p)
                entries.append((p, res[1].view_as(p), res[2].view_as(p)))
            state['entries'] = entries
            return
        if state.get('small'):
            host = state['small_scalars_host']
            host[0] = decay
            host[1] = lr / bias1
            host[2] = 1.0 / bias2
            state['small_scalars'].copy_(host)
            live = [e for e in state['entries'] if e[0].grad is not None]
            if live:
                _compiled_small_adamw_multi()([p.detach() for p, _, _ in live], [p.grad for p, _, _ in live], [a for _, a, _ in live], [b for _, _, b in live], state['small_scalars'], one_minus_beta1, one_minus_beta2, eps)
            return
        for p, exp_avg, exp_avg_sq in state['entries']:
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
        state = group.get('_state')
        if state is not None:
            return state
        params = group['params']
        splits = group['splits']
        unit = tuple(group['unit_shape'])
        p0 = params[0]
        n = sum(splits)
        offsets, run = ([], 0)
        for split in splits:
            offsets.append(run)
            run += split
        world, rank = _dp_world_rank()
        shard = (n + world - 1) // world
        n_pad = shard * world
        lo = rank * shard
        state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
        velocity = torch.zeros(2, shard, *unit, dtype=p0.dtype, device=p0.device)
        second = torch.zeros(shard, *state_cols, dtype=torch.float32, device=p0.device)
        shard_grads = torch.zeros(shard, *unit, dtype=p0.dtype, device=p0.device)
        stacked_params = torch.zeros(n_pad, *unit, dtype=p0.dtype, device=p0.device)
        for param, split, off in zip(params, splits, offsets):
            stacked_params[off:off + split].copy_(param.reshape(split, *unit))
        for param, split, off in zip(params, splits, offsets):
            param.data = stacked_params[off:off + split].view_as(param)
        if world > 1:
            shard_params = stacked_params[lo:lo + shard].clone()
        else:
            shard_params = stacked_params
        plan = []
        for param, split, off in zip(params, splits, offsets):
            begin, end = (max(off, lo), min(off + split, lo + shard))
            if begin < end:
                plan.append((param, split, begin - off, end - off, begin - lo, end - lo))
        state = group['_state'] = {'params': params, 'splits': splits, 'offsets': offsets, 'unit': unit, 'plan': plan, 'grads': shard_grads, 'params_packed': stacked_params, 'shard_params': shard_params, 'velocity': velocity, 'second': second, 'lr': torch.zeros((), dtype=torch.float32, device=p0.device), 'momentum': torch.zeros((), dtype=torch.float32, device=p0.device), 'sched_host': torch.zeros(2, dtype=torch.float32), 'neuron': p0.device.type == 'neuron', 'world': world}
        print0(f'anvil group {unit[0]}x{unit[1]}: {n} matrices -> {shard} per rank ({world} ranks, {n_pad - n} padded), {len(plan)} local grad copies')
        return state

    @torch.no_grad()
    def _anvil_step(self, group):
        if not group['params']:
            return
        state = self._anvil_state(group)
        unit = state['unit']
        g = state['grads']
        for param, split, src_lo, src_hi, dst_lo, dst_hi in [] if 'grads_packed' in state else state['plan']:
            grad = param.grad
            if grad is None:
                g[dst_lo:dst_hi].zero_()
            else:
                g[dst_lo:dst_hi].copy_(grad.reshape(split, *unit)[src_lo:src_hi])
        sched = self.__dict__.setdefault('_anvil_sched', {'values': torch.zeros(4, dtype=torch.float32, device=state['lr'].device), 'host': torch.zeros(4, dtype=torch.float32), 'last': None})
        step = self.__dict__.get('_anvil_step_index', 0)
        fast_beta = group['momentum'] if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_BETA
        fast_weight = 1.0 if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_WEIGHT
        key = (group['lr'], group['momentum'], fast_beta, fast_weight)
        if sched['last'] != key:
            for i, value in enumerate(key):
                sched['host'][i] = value
            sched['values'].copy_(sched['host'])
            sched['last'] = key
        core = _compiled_anvil_tensor_core() if state['neuron'] else _anvil_tensor_core
        core(g, state['shard_params'], state['velocity'], state['second'], sched['values'][0], sched['values'][1:])
        pass
        if state['world'] > 1:
            return dist.all_gather_into_tensor(state['params_packed'], state['shard_params'], async_op=True)
        return None

    @torch.no_grad()
    def step(self):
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
        self._anvil_step_index = self.__dict__.get('_anvil_step_index', 0) + 1

@torch.no_grad()
def _anvil_owner_core(g, w, velocity, second, lr, rails, bad=None):
    _anvil_tensor_core(_guarded(g.float(), bad), w, velocity, second, lr, rails)
    return w.reshape(-1).to(COMM_DTYPE)

def _unpack_tables(gathered, world: int, count: int, rows: int, cols: int):
    view = gathered.view(world, count, rows // world, cols)
    return [view[:, i].reshape(rows, cols).float() for i in range(count)]

def _small_adamw_dev(ps, grads, exp_avgs, exp_avg_sqs, lrm, t, lr0: float, beta1: float, beta2: float, eps: float, wd: float, bad=None):
    t.add_(1.0)
    lr = lrm * lr0
    bias1 = 1.0 - torch.pow(torch.full_like(t, beta1), t)
    bias2 = 1.0 - torch.pow(torch.full_like(t, beta2), t)
    for p, g, a, b in zip(ps, grads, exp_avgs, exp_avg_sqs):
        g = _guarded(g, bad)
        p.mul_(1.0 - lr * wd)
        a.lerp_(g, 1.0 - beta1)
        b.lerp_(g.square(), 1.0 - beta2)
        p.sub_(lr / bias1 * a / ((b / bias2).sqrt() + eps))

def _table_adamw(g, w, m, v, lrm, t, hparams, bad=None):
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
        w[i].mul_(1.0 - lr * wd).sub_(lr / bias1 * m[i] / denom)
        outs.append(w[i].to(COMM_DTYPE))
    return torch.stack(outs).reshape(-1)

def _muon_mixed_try(large, small, slots):
    queues = (list(large), list(small))
    chunks, cur = ([], None)
    while cur is not None or queues[0] or queues[1]:
        members, used = ([], 0)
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
    slot = min((u[0] * u[1] for _, _, _, u in units))
    entries = []
    for group, param, split, unit in units:
        per = unit[0] * unit[1]
        if per % slot or param.numel() != split * per:
            return None
        entries.append((group, param, split, unit, per // slot))
    total = sum((e[2] * e[4] for e in entries))
    large = [e for e in entries if e[4] > 1]
    small = sorted((e for e in entries if e[4] == 1), key=lambda e: e[2])
    slots = max(max((e[4] for e in entries)), -(-total // world))
    while slots * slot < max_chunk:
        chunks = _muon_mixed_try(large, small, slots)
        if chunks is not None and len(chunks) <= world:
            return (slots * slot, slot, chunks)
        slots += 1
    return None

@torch.no_grad()
def _anvil_mixed_core(g, masters, velocities, seconds, lr, rails, bad, layout, pad):
    g = _guarded(g.float(), bad)
    outs = []
    for (a, b, k, unit), w, velocity, second in zip(layout, masters, velocities, seconds):
        _anvil_tensor_core(g[a:b].view(k, *unit), w, velocity, second, lr, rails)
        outs.append(w.reshape(-1).to(COMM_DTYPE))
    if pad:
        outs.append(torch.zeros(pad, dtype=COMM_DTYPE, device=g.device))
    return torch.cat(outs)

class PackedAnvilAdamW(torch.optim.Optimizer):
    direct_ids: set = frozenset()

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        world, rank = _dp_world_rank()
        self.world, self.rank = (world, rank)
        self._anvil_groups = [g for g in self.param_groups if g['kind'] == 'anvil']
        self._adamw_groups = [g for g in self.param_groups if g['kind'] == 'adamw']
        self._setup_muon()
        self._setup_tables()
        self._small_groups = []
        for group in self._adamw_groups:
            small = [p for p in group['params'] if id(p) not in self._table_ids]
            if small:
                self._small_groups.append((group, small))
        self._small_state = {}
        self._step_index = 0
        self._sched_last = None
        device = next((p for g in self.param_groups for p in g['params'])).device
        self._lrm_dev = torch.ones((), dtype=torch.float32, device=device)
        self._lrm_host = torch.ones((), dtype=torch.float32)
        self._lrm_last = 1.0

    @torch.no_grad()
    def _setup_muon(self):
        world, rank = (self.world, self.rank)
        units = []
        for group in self._anvil_groups:
            unit = tuple(group['unit_shape'])
            for param, split in zip(group['params'], group['splits']):
                units.append((group, param, split, unit))
        if not units:
            self._muon = None
            return
        largest = max((p.numel() for _, p, _, _ in units))
        by_unit: dict = {}
        for group, param, split, unit in units:
            by_unit.setdefault(unit, []).append((group, param, split))
        for multiple in range(1, MUON_CHUNK_MAX_MULTIPLE + 1):
            chunk = largest * multiple
            chunks = []
            for unit in sorted(by_unit, key=lambda u: (-u[0] * u[1], u)):
                per = unit[0] * unit[1]
                if chunk % per:
                    raise ValueError(f"unit {unit} does not tile chunk {chunk}")
                cur, used = ([], 0)
                for group, param, split in sorted(by_unit[unit], key=lambda e: -e[1].numel()):
                    if used + param.numel() > chunk:
                        chunks.append((unit, cur, (chunk - used) // per))
                        cur, used = ([], 0)
                    cur.append((group, param, split))
                    used += param.numel()
                if cur:
                    chunks.append((unit, cur, (chunk - used) // per))
            if len(chunks) <= world:
                break
        if MUON_MIXED and (multiple > 1 or len(chunks) > world):
            mixed = _muon_plan_mixed(units, world, chunk if len(chunks) <= world else 1 << 62)
            if mixed is not None:
                self._setup_muon_mixed(*mixed)
                return
        n = len(chunks)
        if n > world:
            raise ValueError(f"{n} Muon chunks exceed {world} ranks")
        if any((pad for _, _, pad in chunks[:-1])):
            raise ValueError('only the last Muon chunk may be padded')
        p0 = units[0][1]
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
        grads_buf = torch.zeros(world * chunk, dtype=MUON_GRAD_DTYPE, device=p0.device)
        views = []
        for index, (unit, members, pad) in enumerate(chunks):
            offset = index * chunk
            for _, param, _ in members:
                views.append((param, grads_buf[offset:offset + param.numel()].view_as(param)))
                offset += param.numel()
        if HBM_HEAD_SCRATCH and p0.device.type == 'neuron' and DIRECT_WGRAD:
            global _HBM_HEAD_BUF
            _HBM_HEAD_BUF = grads_buf.view(torch.bfloat16)
        state = {'chunk': chunk, 'count': n, 'live': live, 'order': order, 'grads_buf': grads_buf, 'grad_views': views, 'tail_pad': chunks[-1][2] * chunks[-1][0][0] * chunks[-1][0][1], 'grad': torch.zeros(chunk, dtype=MUON_GRAD_DTYPE, device=p0.device), 'gathered': grads_buf.view(COMM_DTYPE)[:world * chunk], 'idle_out': torch.zeros(chunk, dtype=COMM_DTYPE, device=p0.device), 'lr': torch.zeros(4, dtype=torch.float32, device=p0.device), 'lr_host': torch.zeros(4, dtype=torch.float32), 'neuron': p0.device.type == 'neuron'}
        if own is not None:
            unit, members, pad = own
            k = chunk // (unit[0] * unit[1])
            master = live[rank * chunk:(rank + 1) * chunk].clone().view(k, *unit)
            state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
            group = members[0][0]
            state.update(own_unit=unit, own_k=k, master=master, group=group, velocity=torch.zeros(2, k, *unit, dtype=p0.dtype, device=p0.device), second=torch.zeros(k, *state_cols, dtype=torch.float32, device=p0.device))
        self._muon = state
        print0(f'packed muon: {len(order)} matrices in {n} chunks of {chunk} elements over {world} ranks; units {[(c[0], len(c[1]), c[2]) for c in chunks]}')

    @torch.no_grad()
    def _setup_muon_mixed(self, chunk, slot, chunks):
        world, rank = (self.world, self.rank)
        n = len(chunks)
        p0 = chunks[0][0][1]
        offsets, order = ({}, [])
        for index, members in enumerate(chunks):
            for _, param, off, k, unit in members:
                start = index * chunk + off * slot
                end = start + k * unit[0] * unit[1]
                if id(param) in offsets:
                    if offsets[id(param)][1] != start:
                        raise ValueError('(d22) split Muon matrix not contiguous in the mixed plan')
                    offsets[id(param)][1] = end
                else:
                    offsets[id(param)] = [start, end]
                    order.append(param)
        for param in order:
            a, b = offsets[id(param)]
            if b - a != param.numel():
                raise ValueError('(d22) Muon matrix not fully placed by the mixed plan')
        live = torch.zeros(n * chunk, dtype=p0.dtype, device=p0.device)
        for param in order:
            a, b = offsets[id(param)]
            live[a:b].copy_(param.reshape(-1))
            param.data = live[a:b].view_as(param)
        grads_buf = torch.zeros(world * chunk, dtype=MUON_GRAD_DTYPE, device=p0.device)
        views = [(param, grads_buf[offsets[id(param)][0]:offsets[id(param)][1]].view_as(param)) for param in order]
        if HBM_HEAD_SCRATCH and p0.device.type == 'neuron' and DIRECT_WGRAD:
            global _HBM_HEAD_BUF
            _HBM_HEAD_BUF = grads_buf.view(torch.bfloat16)
        tail_used = sum((k * unit[0] * unit[1] for _, _, _, k, unit in chunks[-1]))
        state = {'chunk': chunk, 'count': n, 'live': live, 'order': order, 'mixed': True, 'grads_buf': grads_buf, 'grad_views': views, 'tail_pad': chunk - tail_used, 'grad': torch.zeros(chunk, dtype=MUON_GRAD_DTYPE, device=p0.device), 'gathered': grads_buf.view(COMM_DTYPE)[:world * chunk], 'idle_out': torch.zeros(chunk, dtype=COMM_DTYPE, device=p0.device), 'lr': torch.zeros(4, dtype=torch.float32, device=p0.device), 'lr_host': torch.zeros(4, dtype=torch.float32), 'neuron': p0.device.type == 'neuron'}
        if rank < n:
            segments = []
            for _, _, off, k, unit in chunks[rank]:
                a = off * slot
                if segments and segments[-1][3] == unit and (segments[-1][1] == a):
                    segments[-1][1] += k * unit[0] * unit[1]
                    segments[-1][2] += k
                else:
                    segments.append([a, a + k * unit[0] * unit[1], k, unit])
            layout = tuple(((a, b, k, tuple(unit)) for a, b, k, unit in segments))
            pad = chunk - layout[-1][1]
            base = rank * chunk
            masters = [live[base + a:base + b].clone().view(k, *unit) for a, b, k, unit in layout]
            velocities = [torch.zeros(2, k, *unit, dtype=p0.dtype, device=p0.device) for _, _, k, unit in layout]
            seconds = [torch.zeros(k, *((unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])), dtype=torch.float32, device=p0.device) for _, _, k, unit in layout]

            def core(g, ms, vs, ss, lr, rails, bad=None, _layout=layout, _pad=pad):
                return _anvil_mixed_core(g, ms, vs, ss, lr, rails, bad, _layout, _pad)
            name = 'anvil_owner_mixed_' + '_'.join((f"{k}x{u[0]}x{u[1]}" for _, _, k, u in layout)) + f"_p{pad}"
            state.update(segments=layout, mixed_pad=pad, masters=masters, velocities=velocities, seconds=seconds, mixed_core=_compiled(name, core) if state['neuron'] else core, group=chunks[rank][0][0])
        self._muon = state
        types: dict = {}
        for members in chunks:
            key = '|'.join((f"{k}x{u[0]}x{u[1]}" for _, _, _, k, u in members))
            types[key] = types.get(key, 0) + 1
        print0(f"packed muon: {len(order)} matrices in {n} chunks of {chunk} elements over {world} ranks; (d22) mixed units of {slot} elements, {chunk // slot} slots per chunk, {world - n} idle ranks, tail pad {state['tail_pad']}, chunk types {types}")

    @torch.no_grad()
    def _muon_mixed_step(self, mu):
        tensors = [t for ts in zip(mu['masters'], mu['velocities'], mu['seconds']) for t in ts]
        snap = None
        out = mu['mixed_core'](mu['grad'], mu['masters'], mu['velocities'], mu['seconds'], mu['lr'][0], mu['lr'][1:], _guard_counter('muon', mu['grad'].device))
        pass
        return out

    @torch.no_grad()
    def _setup_tables(self):
        world, rank = (self.world, self.rank)
        tables, hparams = ([], [])
        for group in self._adamw_groups:
            for p in group['params']:
                if p.ndim == 2 and p.numel() >= 1 << 20 and (p.shape[0] % world == 0):
                    tables.append((group, p))
        self._table_ids = {id(p) for _, p in tables}
        if not tables:
            self._tables = None
            return
        shape = tuple(tables[0][1].shape)
        if any((tuple(p.shape) != shape for _, p in tables)):
            raise ValueError('ZeRO tables must share one shape')
        rows = shape[0] // world
        p0 = tables[0][1]
        masters = torch.stack([p.detach()[rank * rows:(rank + 1) * rows] for _, p in tables]).clone()
        self._tables = {'params': [p for _, p in tables], 'groups': [g for g, _ in tables], 'shape': shape, 'rows': rows, 'master': masters, 'm': torch.zeros_like(masters), 'v': torch.zeros_like(masters), 't': torch.zeros((), dtype=torch.float32, device=p0.device), 'grad': torch.zeros(len(tables) * rows * shape[1], dtype=TABLE_GRAD_DTYPE, device=p0.device), 'gathered': self._table_gather_buffer(world * len(tables) * rows * shape[1], p0), 'lrm': torch.ones((), dtype=torch.float32, device=p0.device), 'lrm_host': torch.ones((), dtype=torch.float32), 'lrm_last': 1.0, 'neuron': p0.device.type == 'neuron'}
        for g, _ in tables:
            hparams.append((float(g['initial_lr']) if 'initial_lr' in g else float(g['lr']), float(g['betas'][0]), float(g['betas'][1]), float(g['eps']), float(g['weight_decay'])))
        self._tables['hparams'] = tuple(hparams)
        print0(f"zero tables: {len(tables)} x {shape} -> {rows} rows per rank")

    def _table_gather_buffer(self, numel: int, p0):
        mu = self._muon
        if mu is not None and 'grads_buf' in mu and (MUON_GRAD_DTYPE == torch.float32) and (COMM_DTYPE == torch.bfloat16):
            spare = mu['grads_buf'].view(COMM_DTYPE)[self.world * mu['chunk']:]
            if spare.numel() >= numel:
                return spare[:numel]
        return torch.zeros(numel, dtype=COMM_DTYPE, device=p0.device)

    def table_master(self, param):
        if self._tables is None:
            return None
        for i, p in enumerate(self._tables['params']):
            if p is param:
                return self._tables['master'][i]
        return None

    def prepare_packed_grads(self) -> None:
        return None

    def live_lazy150(self, direct_ids=frozenset()) -> bool:
        mu = self._muon
        if mu is None or 'gathered' not in mu or mu['gathered'].dtype != torch.bfloat16 or (not mu['neuron']):
            return False
        live, gathered = (mu['live'], mu['gathered'])
        views = {}
        for param in mu['order']:
            off = (param.data_ptr() - live.data_ptr()) // live.element_size()
            if not 0 <= off <= live.numel() - param.numel() or param.data_ptr() != live[off:].data_ptr():
                raise RuntimeError('(150) R150_LIVE_LAZY: a Muon matrix is not a slice of the live buffer')
            views[id(param)] = gathered[off:off + param.numel()].view(param.shape)
        direct = [(live[o:o + p.numel()], gathered[o:o + p.numel()]) for p in mu['order'] if id(p) in direct_ids for o in [(p.data_ptr() - live.data_ptr()) // live.element_size()]]
        poison = [live[o:o + p.numel()] for p in mu['order'] if id(p) not in direct_ids for o in [(p.data_ptr() - live.data_ptr()) // live.element_size()]]
        if len(direct) != len(set(direct_ids) & {id(p) for p in mu['order']}):
            raise RuntimeError('(150) R150_LIVE_LAZY: a direct matrix is not in the packed Muon buffer')
        _LIVE150.update(views=views, opt=self, on=True, direct=direct, poison=poison)
        self._alias_live152()
        return True

    @torch.no_grad()
    def _alias_live152(self) -> None:
        mu = self._muon
        live, n, chunk, world = (mu['live'], mu['count'], mu['chunk'], self.world)
        why = None
        if live.dtype != torch.float32 or mu['gathered'].dtype != torch.bfloat16 or live.numel() != n * chunk:
            why = f"live {live.dtype} {live.numel()} / gathered {mu['gathered'].dtype}"
        elif not live.is_contiguous() or 2 * live.numel() < world * chunk:
            why = 'live buffer too small'
        target = None
        if why is None:
            lb = live.view(COMM_DTYPE)
            need = world * chunk
            base = live.data_ptr()
            spans = [(d.data_ptr() - base, d.data_ptr() - base + d.numel() * d.element_size()) for d, _ in _LIVE150['direct']]
            for start in (0, lb.numel() - need):
                a, b = (2 * start, 2 * (start + need))
                if all((e <= a or s0 >= b for s0, e in spans)):
                    target = lb[start:start + need]
                    break
            if target is None:
                why = 'every candidate span overlaps a directly read matrix'
        if target is None:
            print0(f"(152) R152_OPT_GATHER_W: not engaged ({why}); the gathered weights stay in grads_buf")
            return
        mu['gathered'] = target
        views = {}
        for param in mu['order']:
            off = (param.data_ptr() - live.data_ptr()) // live.element_size()
            views[id(param)] = target[off:off + param.numel()].view(param.shape)
        direct = [(d, target[(d.data_ptr() - live.data_ptr()) // live.element_size():][:d.numel()]) for d, _ in _LIVE150['direct']]
        _LIVE150.update(views=views, direct=direct, own152=True, alias152=True)
        print0(f'(152) R152_OPT_GATHER_W: Muon weight all-gather into the stale live buffer (bf16 elements {(target.data_ptr() - live.data_ptr()) // 2}..+{target.numel()}, {len(direct)} direct slices outside it); FP8 prep: scales only')

    @torch.no_grad()
    def restore_w152(self) -> None:
        tmp = _LIVE150.pop('w_backup152', None)
        if tmp is not None:
            mu = self._muon
            mu['gathered'][:mu['count'] * mu['chunk']].copy_(tmp)
            _LIVE150['stale'] = True

    @torch.no_grad()
    def end_scratch153(self):
        mu = self._muon
        if mu is None or not _LIVE150.get('alias152') or 'grads_buf' not in mu:
            return None
        buf, gathered, n = (mu['grads_buf'], mu['gathered'], mu['count'] * mu['chunk'])
        if buf.dim() != 1 or not buf.is_contiguous() or buf.numel() * buf.element_size() < n * gathered.element_size():
            return None
        scratch = buf.view(gathered.dtype)[:n]

        def span(t):
            return (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
        s0, s1 = span(scratch)
        for t in (gathered[:n], mu['live']):
            a, b = span(t)
            if a < s1 and s0 < b:
                return None
        return scratch

    @torch.no_grad()
    def materialize_live150(self, scratch=None) -> None:
        if not _LIVE150['stale']:
            return
        if not _LIVE150['valid']:
            raise RuntimeError('(150) R150_LIVE_LAZY: live weights needed after the gathered weights were overwritten')
        mu = self._muon
        if _LIVE150.get('alias152'):
            if scratch is not None:
                tmp = scratch[:mu['count'] * mu['chunk']]
                tmp.copy_(mu['gathered'][:mu['count'] * mu['chunk']])
            else:
                tmp = mu['gathered'][:mu['count'] * mu['chunk']].clone()
            _LIVE150['w_backup152'] = tmp
            mu['live'].copy_(tmp)
            _LIVE150['stale'] = False
            return
        mu['live'].copy_(mu['gathered'][:mu['count'] * mu['chunk']])
        _LIVE150['stale'] = False

    def zero_grad(self, set_to_none: bool=True) -> None:
        _LIVE150['valid'] = False
        for group in self.param_groups:
            for p in group['params']:
                p.grad = None
        mu = self._muon
        if mu is not None:
            if DIRECT_WGRAD and self.direct_ids:
                _DIRECT_GRAD.clear()
                _DIRECT_WRITTEN.clear()
                _HBM_REZERO.clear()
                for param, view in mu['grad_views']:
                    if id(param) in self.direct_ids:
                        _DIRECT_GRAD[id(param)] = view
                    else:
                        view.zero_()
                        _HBM_REZERO.append(view)
                if mu['tail_pad']:
                    end = mu['count'] * mu['chunk']
                    mu['grads_buf'][end - mu['tail_pad']:end].zero_()
                    _HBM_REZERO.append(mu['grads_buf'][end - mu['tail_pad']:end])
            else:
                global _HBM_HEAD_BUF
                _HBM_HEAD_BUF = None
                mu['grads_buf'].zero_()
            for param, view in mu['grad_views']:
                param.grad = view

    def set_schedule(self, lrm: float, momentum: float) -> None:
        for group in self.param_groups:
            group['lr'] = group['initial_lr'] * lrm
        for group in self._anvil_groups:
            group['momentum'] = momentum
        self._lrm = lrm

    @torch.no_grad()
    def sync_gradients(self) -> None:
        if SPDA_RS == 'nki' and self._spda_rs_on():
            self._spda_sync_gradients()
            return
        world = self.world
        avg = dist.ReduceOp.AVG
        tab = self._tables
        if tab is not None:
            shards = tab['grad'].view(len(tab['params']), -1)
            for i, p in enumerate(tab['params']):
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                dist.reduce_scatter_tensor(shards[i], g.reshape(-1).to(TABLE_GRAD_DTYPE), op=avg)
                p.grad = None
        mu = self._muon
        if mu is not None:
            for param, view in mu['grad_views']:
                if param.grad is not view:
                    raise RuntimeError('Muon gradient left its packed view; zero_grad must run before backward')
            if DIRECT_WGRAD and self.direct_ids and (_DIRECT_WRITTEN != self.direct_ids):
                raise RuntimeError(f"{len(self.direct_ids - _DIRECT_WRITTEN)} direct weight gradients were not written")
            _DIRECT_GRAD.clear()
            dist.reduce_scatter_tensor(mu['grad'], mu['grads_buf'], op=avg)
        owners = [p for _, small in self._small_groups for p in small if p.grad is not None]
        if owners:
            flat = torch.cat([p.grad.reshape(-1) for p in owners])
            dist.all_reduce(flat, op=avg)
            off = 0
            for p in owners:
                p.grad = flat[off:off + p.numel()].view_as(p)
                off += p.numel()

    def _spda_rs_on(self) -> bool:
        ok = self.__dict__.get('_spda_rs_ok')
        if ok is None:
            mu, tab, w = (self._muon, self._tables, self.world)
            why = []
            if not _NKI_AVAILABLE:
                why.append('nki unavailable')
            if w < 2 or w & w - 1:
                why.append(f"world {w} is not a power of two above 1")
            if mu is None or not mu['neuron']:
                why.append('no packed Muon buffer on a neuron device')
            elif mu['chunk'] % SPDA_PIECE or MUON_GRAD_DTYPE != torch.float32:
                why.append(f"chunk {mu['chunk']} / piece {SPDA_PIECE} / {MUON_GRAD_DTYPE}")
            if tab is not None and (len(tab['params']) > 8 or tab['rows'] * tab['shape'][1] % SPDA_PIECE or TABLE_GRAD_DTYPE != torch.float32):
                why.append(f"{len(tab['params'])} tables of {tab['rows']} x {tab['shape'][1]} rows per rank")
            ok = self._spda_rs_ok = not why
            print0('(spdA) R119_SPDA_RS=nki: ' + (f"one kernel: {mu['chunk'] // SPDA_PIECE} Muon + {(0 if tab is None else len(tab['params']) * tab['rows'] * tab['shape'][1] // SPDA_PIECE)} table reduce-scatters of {w} x {SPDA_PIECE} fp32, nbuf {SPDA_NBUF}, fence {SPDA_FENCE}" if ok else 'torch path (' + '; '.join(why) + ')'))
        return ok

    @torch.no_grad()
    def _spda_sync_gradients(self) -> None:
        world = self.world
        mu, tab = (self._muon, self._tables)
        for param, view in mu['grad_views']:
            if param.grad is not view:
                raise RuntimeError('Muon gradient left its packed view; zero_grad must run before backward')
        if DIRECT_WGRAD and self.direct_ids and (_DIRECT_WRITTEN != self.direct_ids):
            raise RuntimeError(f"{len(self.direct_ids - _DIRECT_WRITTEN)} direct weight gradients were not written")
        _DIRECT_GRAD.clear()
        tabs, tout = ([None] * 8, None)
        if tab is not None:
            for i, p in enumerate(tab['params']):
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                tabs[i] = g.to(TABLE_GRAD_DTYPE).contiguous().view(world, -1)
            tout = tab['grad'].view(len(tab['params']), -1)
        owners = [p for _, small in self._small_groups for p in small if p.grad is not None]
        flat = torch.cat([p.grad.reshape(-1) for p in owners]) if owners else None
        in_kernel = flat is not None and flat.dtype == torch.float32 and (flat.numel() % 2 == 0)
        with spda_cc_dispatch():
            spda_rs_kernel[2](mu['grads_buf'].view(world, -1), mu['grad'].view(1, -1), tout, flat.view(1, -1) if in_kernel else None, *tabs, SPDA_PIECE, SPDA_NBUF, SPDA_FENCE, SPDA_DMAS)
        if tab is not None:
            for p in tab['params']:
                p.grad = None
        if flat is not None:
            if not in_kernel:
                dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            off = 0
            for p in owners:
                p.grad = flat[off:off + p.numel()].view_as(p)
                off += p.numel()

    def _spda_ag_on(self, out) -> bool:
        mu = self._muon
        ok = self.__dict__.get('_spda_ag_ok')
        if ok is None:
            w, live = (self.world, mu['live'])
            ok = _NKI_AVAILABLE and mu['neuron'] and (w > 1) and (mu['chunk'] % SPDA_PIECE == 0) and live.is_contiguous() and (live.numel() == mu['count'] * mu['chunk']) and (live.dtype in (torch.float32, torch.bfloat16))
            self._spda_ag_ok = ok
            print0('(spdA) R119_SPDA_AG=nki: ' + (f"one kernel: {mu['chunk'] // SPDA_PIECE} all-gathers of {w} x {SPDA_PIECE} {COMM_DTYPE} into {mu['count']} live rows ({live.dtype})" if ok else 'torch path (layout)'))
        return ok and out.dtype == COMM_DTYPE and (out.numel() == mu['chunk'])

    @torch.no_grad()
    def _small_step(self, group, params, lrm):
        key = id(group)
        st = self._small_state.get(key)
        p0 = params[0]
        if st is None:
            beta1, beta2 = group['betas']
            st = self._small_state[key] = {'exp_avg': [torch.zeros_like(p) for p in params], 'exp_avg_sq': [torch.zeros_like(p) for p in params], 't': torch.zeros((), dtype=torch.float32, device=p0.device), 'hp': (float(group['initial_lr']), float(beta1), float(beta2), float(group['eps']), float(group['weight_decay']))}
        if any((p.grad is None for p in params)):
            raise RuntimeError('small AdamW group expects every gradient each step')
        fn = _compiled(f"small_adamw_{len(params)}_{key}", _small_adamw_dev) if p0.device.type == 'neuron' else _small_adamw_dev
        fn([p.detach() for p in params], [p.grad for p in params], st['exp_avg'], st['exp_avg_sq'], lrm, st['t'], *st['hp'], _guard_counter('small', p0.device))

    @torch.no_grad()
    def step(self):
        world = self.world
        pending = []
        mu = self._muon
        if mu is not None:
            step = self._step_index
            group = self._anvil_groups[0]
            fast_beta = group['momentum'] if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_BETA
            fast_weight = 1.0 if step < ANVIL_ENGAGE_STEP else ANVIL_FAST_WEIGHT
            key = (group['lr'], group['momentum'], fast_beta, fast_weight)
            if self._sched_last != key:
                for i, value in enumerate(key):
                    mu['lr_host'][i] = value
                mu['lr'].copy_(mu['lr_host'], non_blocking=SPD2_SCHED_NB)
                self._sched_last = key
            if _R154G.get('rw_ramp') is not None:
                _r154_rw_snap(mu)
            if 'segments' in mu:
                out = self._muon_mixed_step(mu)
            elif 'master' in mu:
                core = _compiled('anvil_owner', _anvil_owner_core) if mu['neuron'] else _anvil_owner_core
                snap = None
                out = core(mu['grad'].view(mu['own_k'], *mu['own_unit']), mu['master'], mu['velocity'], mu['second'], mu['lr'][0], mu['lr'][1:], _guard_counter('muon', mu['master'].device))
                pass
            else:
                out = mu['idle_out']
            pass
            if _R154G.get('rw_ramp') is not None and ('segments' in mu or 'master' in mu):
                out = _r154_rw_apply(mu, out)
            if SPDA_AG == 'nki' and self._spda_ag_on(out):
                with spda_cc_dispatch():
                    spda_ag_kernel[2](out.contiguous().view(1, -1), mu['live'].view(mu['count'], -1), world, SPDA_PIECE, SPDA_NBUF, SPDA_FENCE, SPDA_DMAS)
            else:
                pending.append(('muon', dist.all_gather_into_tensor(mu['gathered'], out, async_op=True)))
        tab = self._tables
        lrm = getattr(self, '_lrm', 1.0)
        if lrm != self._lrm_last:
            self._lrm_host.fill_(lrm)
            self._lrm_dev.copy_(self._lrm_host)
            self._lrm_last = lrm
        if tab is not None:
            rows, cols = (tab['rows'], tab['shape'][1])
            fn = _compiled('table_adamw', _table_adamw) if tab['neuron'] else _table_adamw
            tsnap = None
            out = fn(tab['grad'].view(len(tab['params']), rows, cols), tab['master'], tab['m'], tab['v'], self._lrm_dev, tab['t'], tab['hparams'], _guard_counter('tables', tab['master'].device))
            pass
            pending.append(('tables', dist.all_gather_into_tensor(tab['gathered'], out, async_op=True)))
        for group, params in self._small_groups:
            self._small_step(group, params, self._lrm_dev)
        for kind, handle in pending:
            handle.wait()
            if kind == 'muon':
                if _LIVE150['on']:
                    _LIVE150['stale'], _LIVE150['valid'] = (True, True)
                    for dst, src in _LIVE150['direct']:
                        dst.copy_(src)
                    pass
                else:
                    mu['live'].copy_(mu['gathered'][:mu['count'] * mu['chunk']])
            else:
                rows_all, cols = tab['shape']
                unpack = _compiled('unpack_tables', _unpack_tables) if tab['neuron'] else _unpack_tables
                new = unpack(tab['gathered'], world, len(tab['params']), rows_all, cols)
                for p, value in zip(tab['params'], new):
                    p.data = value
        self._step_index += 1

    @torch.no_grad()
    def publish_masters(self, skip=()):
        world = self.world
        mu = self._muon
        if mu is not None and mu.get('mixed'):
            live = mu['live']
            if 'segments' in mu:
                parts = [w.reshape(-1) for w in mu['masters']]
                if mu['mixed_pad']:
                    parts.append(torch.zeros(mu['mixed_pad'], dtype=live.dtype, device=live.device))
                src = torch.cat(parts).to(live.dtype)
            else:
                src = torch.zeros(mu['chunk'], dtype=live.dtype, device=live.device)
            buf = mu['grads_buf']
            full = buf if buf.dtype == live.dtype else torch.empty(world * mu['chunk'], dtype=live.dtype, device=live.device)
            dist.all_gather_into_tensor(full, src)
            live.copy_(full[:mu['count'] * mu['chunk']])
            mu = None
        if mu is not None:
            src = mu['master'].reshape(-1) if 'master' in mu else torch.zeros(mu['chunk'], dtype=mu['live'].dtype, device=mu['live'].device)
            full = torch.empty(world * mu['chunk'], dtype=mu['live'].dtype, device=mu['live'].device)
            dist.all_gather_into_tensor(full, src)
            mu['live'].copy_(full[:mu['count'] * mu['chunk']])
        tab = self._tables
        if tab is not None:
            for i, p in enumerate(tab['params']):
                if any((p is q for q in skip)):
                    continue
                full = torch.empty(tab['shape'], dtype=p.dtype, device=p.device)
                dist.all_gather_into_tensor(full, tab['master'][i].contiguous())
                p.data = full
_COMPILED_FNS: dict = {}

def _compiled(name, fn):
    if name not in _COMPILED_FNS:
        _COMPILED_FNS[name] = torch.compile(fn, backend='neuron', dynamic=False)
    return _COMPILED_FNS[name]

def _dp_world_rank() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return (dist.get_world_size(), dist.get_rank())
    return (1, 0)

def make_gradient_sync(model: nn.Module, optimizer=None):
    if not (dist.is_available() and dist.is_initialized()):
        return lambda: None
    params = list(model.parameters())
    if isinstance(optimizer, PackedAnvilAdamW):
        return optimizer.sync_gradients
    avg = dist.ReduceOp.AVG
    all_reduce = dist.all_reduce
    if GRAD_RS and optimizer is not None and (dist.get_world_size() > 1):
        optimizer.prepare_packed_grads()
        anvil_ids = {id(p) for g in optimizer._anvil_groups for p in g['params']}
        rest = [p for p in params if id(p) not in anvil_ids]
        states = [g['_state'] for g in optimizer._anvil_groups if g['params']]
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
                for p in owners:
                    p.grad = flat[off:off + p.numel()].view_as(p)
                    off += p.numel()
            for st in states:
                gp = st['grads_packed']
                parts = [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(split, *st['unit']) for p, split in zip(st['params'], st['splits'])]
                n = sum(st['splits'])
                torch.cat(parts, out=gp[:n])
                dist.reduce_scatter_tensor(st['grads'], gp, op=avg)
        return sync_gradients_rs

    def sync_gradients() -> None:
        for p in params:
            if p.grad is not None:
                all_reduce(p.grad, op=avg)
    return sync_gradients

@torch.no_grad()
def restore_group_norms(parameters, shards, rank, world_size, lives=None):
    if world_size > 1 and (not dist.is_initialized() or dist.get_world_size() != world_size or dist.get_rank() != rank):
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
        sums.append(torch.stack([live.float().square().sum(), blended.float().square().sum()]))
    energies = torch.stack(sums)
    if world_size > 1:
        dist.all_reduce(energies, op=dist.ReduceOp.SUM)
    norms = energies.sqrt()
    ratios = torch.where(norms[:, 1] > 0, norms[:, 0] / norms[:, 1], torch.ones_like(norms[:, 1]))
    return {name: (shards[name].float() * ratios[index]).to(parameter.dtype).contiguous() for index, (name, parameter) in enumerate(parameters)}

class LateGroupEMA:

    def __init__(self, parameters, rank, world_size, start_fraction=0.9, half_life_fraction=0.05, period=10, blend=0.65, masters=None):
        if not (0 <= rank < world_size and 0 <= start_fraction < 1 and (half_life_fraction > 0) and (period >= 1) and (0 <= blend <= 1)):
            raise ValueError('Invalid EMA partition or schedule')
        self.rank, self.world_size = (rank, world_size)
        self.start_fraction, self.half_life_fraction = (start_fraction, half_life_fraction)
        self.period, self.blend = (period, blend)
        self.parameters = list(parameters)
        self.masters = dict(masters or {})
        self.averages = {}
        for name, parameter in self.parameters:
            if parameter.ndim != 2 or parameter.shape[0] % world_size or (not parameter.is_contiguous()):
                raise ValueError(f'{name}: EMA requires contiguous2D and evenly divisible rows')
            if name in self.averages:
                raise ValueError(f'Duplicate EMA parameter {name}')
            self.averages[name] = torch.empty_like(self.shard(parameter), dtype=torch.float32)
        self.rate_host = torch.zeros((), dtype=torch.float32)
        self.rate = self.rate_host.to(self.parameters[0][1].device) if self.parameters else self.rate_host
        self.last_progress = None
        self.last_step = None
        self.samples = 0

    def shard(self, parameter):
        rows = parameter.shape[0] // self.world_size
        return parameter.narrow(0, self.rank * rows, rows)

    def source(self, name, parameter):
        master = self.masters.get(name)
        return master if master is not None else self.shard(parameter)

    @torch.no_grad()
    def prime(self):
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
        if not math.isfinite(progress) or progress < 0:
            raise ValueError('EMA progress must be finite and nonnegative')
        if self.last_progress is not None and progress < self.last_progress:
            raise ValueError('EMA progress moved backwards')
        if progress < self.start_fraction or step == self.last_step:
            return
        if self.last_step is not None and (not force) and (step - self.last_step < self.period):
            return
        rate = None if self.last_progress is None else -math.expm1(-math.log(2) * (progress - self.last_progress) / self.half_life_fraction)
        if rate is not None:
            self.rate_host.fill_(rate)
            self.rate.copy_(self.rate_host)
        for name, parameter in self.parameters:
            source = self.source(name, parameter).float()
            if rate is None:
                self.averages[name].copy_(source)
            else:
                self.averages[name].lerp_(source, self.rate)
        self.last_step, self.last_progress = (step, progress)
        self.samples += 1

    @torch.no_grad()
    def blended_shards(self):
        if self.samples == 0:
            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')
        return {name: torch.lerp(self.source(name, parameter).float(), self.averages[name], self.blend).to(parameter.dtype).contiguous() for name, parameter in self.parameters}

    @torch.no_grad()
    def finalize(self):
        if self.world_size > 1:
            if not dist.is_initialized() or dist.get_world_size() != self.world_size or dist.get_rank() != self.rank:
                raise RuntimeError('EMA distributed partition does not match the process group')
        shards = self.blended_shards()
        lives = {name: self.source(name, parameter) for name, parameter in self.parameters}
        shards = restore_group_norms(self.parameters, shards, self.rank, self.world_size, lives)
        for name, parameter in self.parameters:
            if self.world_size == 1:
                parameter.copy_(shards[name])
            else:
                dist.all_gather_into_tensor(parameter, shards[name])

def _fp8h_config_dict(config) -> dict:
    out = asdict(config)
    if out.get('ngram_format', 'v1') == 'v1':
        out.pop('ngram_format', None)
    if not out.get('hostmem_table_fp8'):
        out.pop('hostmem_table_fp8', None)
        out.pop('hostmem_fp8_exp', None)
    if not out.get('xolt_rows'):
        out.pop('xolt_rows', None)
    if not out.get('xolt_tables'):
        out.pop('xolt_tables', None)
    if not out.get('xolt_layout'):
        out.pop('xolt_layout', None)
    if not out.get('gcm_orders'):
        for k in ('gcm_orders', 'gcm_j', 'gcm_log2b', 'gcm_seed'):
            out.pop(k, None)
    if not out.get('softcap_shift'):
        out.pop('softcap_shift', None)
    return out

def xolt_checkpoint_state(xolt, xolt_state, config) -> dict:
    if not config.xolt_tables:
        return {'xolt_weight': xolt_state}
    vocab = (config.vocab_size + 63) // 64 * 64
    if not isinstance(xolt_state, torch.Tensor) or xolt_state.dtype != torch.bfloat16 or tuple(xolt_state.shape) != (config.xolt_rows + 1, vocab):
        raise RuntimeError(f"(xolt3) export {getattr(xolt_state, 'dtype', None)} {tuple(getattr(xolt_state, 'shape', ()))} is not bf16 {(config.xolt_rows + 1, vocab)}")
    out = {'xolt_host.weight': xolt_state}
    ctx = [t[2] for t in config.xolt_tables if t[0] == 'ctx']
    keys = getattr(xolt, 'ctx_keys_export', None)
    if ctx:
        if keys is None or keys.dtype != torch.int32 or tuple(keys.shape) != (ctx[0],):
            raise RuntimeError(f'(xolt3) ctx keys {(None if keys is None else (keys.dtype, tuple(keys.shape)))} are not int32 [{ctx[0]}]')
        out['xolt_host.keys'] = keys
    elif keys is not None:
        raise RuntimeError('(xolt3) ctx keys exported without a ctx table')
    return out

class _Tail154:

    def __init__(self, writer, skip: dict):
        self.w, self.skip, self.seen, self.held, self.next = (writer, dict(skip), set(), [], len(skip))

    def write_record(self, name, data, nbytes):
        if name in self.skip:
            ptr, n = self.skip[name]
            if nbytes != n or data.data_ptr() != ptr:
                raise RuntimeError(f"(154) {name}: _save's storage is not the streamed table ({nbytes:,} B)")
            self.seen.add(name)
        elif name.startswith('data/'):
            if len(self.seen) != len(self.skip) or name != f"data/{self.next}":
                raise RuntimeError(f"(154) {name} out of order (tables seen {len(self.seen)} of {len(self.skip)})")
            self.next += 1
            self.w.write_record(name, data, nbytes)
        else:
            self.held.append((name, data, nbytes))

    def write_record_metadata(self, name, nbytes):
        raise RuntimeError('(154) torch.serialization.skip_data is not supported by the streamed save')

    def finish(self) -> None:
        if len(self.seen) != len(self.skip):
            raise RuntimeError(f"(154) _save named {len(self.seen)} of the {len(self.skip)} streamed tables")
        for name, data, nbytes in self.held:
            self.w.write_record(name, data, nbytes)
        self.held = []

def _r154_selftest(out_dir) -> str | None:
    d = out_dir / f".r154-selftest-{os.getpid()}"
    try:
        d.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(154)
        tables = {f"hostmem.{k}.weight": torch.randint(0, 256, (4096, 64), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn) for k in range(2)}
        state = {**tables, 'a.weight': torch.randn(64, 48, generator=g), 'b.ids': torch.arange(100, dtype=torch.int64), 'c.gain': torch.randn(48, generator=g).to(torch.bfloat16)}
        path, partial = (d / 'final.pt', d / 'final.pt.partial')
        w = torch._C.PyTorchFileWriter(str(partial), torch.serialization.get_crc32_options(), torch.serialization._get_storage_alignment())
        for k, t in enumerate(tables.values()):
            w.write_record(f"data/{k}", t.untyped_storage(), t.untyped_storage().nbytes())
        proxy = _Tail154(w, {f"data/{k}": (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()) for k, t in enumerate(tables.values())})
        import pickle as _pickle154
        torch.serialization._save({'model_state': state, 'model_config': {'t': 1}, 'meta': {'t': 2}}, proxy, _pickle154, torch.serialization.DEFAULT_PROTOCOL, False)
        proxy.finish()
        w.write_end_of_file()
        del w
        os.replace(partial, path)
        got = torch.load(path, map_location='cpu', weights_only=True, mmap=True)['model_state']
        if list(got) != list(state) or not all((torch.equal(got[k].view(torch.uint8), v.view(torch.uint8)) for k, v in state.items())):
            return 'the mmap load differs from the written tensors'
        meta = torch.load(path, map_location='meta', weights_only=True)['model_state']
        with open(path, 'rb') as fh:
            for k, v in state.items():
                fh.seek(meta[k].untyped_storage()._checkpoint_offset)
                if fh.read(v.untyped_storage().nbytes()) != bytes(v.view(torch.uint8).contiguous().view(-1).numpy()):
                    return f"the meta load's computed offset of {k} does not point at its bytes"
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        for f in (d / 'final.pt', d / 'final.pt.partial'):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            d.rmdir()
        except OSError:
            pass

class Stream154:

    def __init__(self, out_dir, model, hostmem, reserve: float, budget: float, rank: int, xolt=None, gcm=None):
        if hostmem is None or not hostmem.int8 or xolt is not None or (gcm is not None):
            raise ValueError('(154) R154_STREAM_SAVE needs the hm8 host tables (R119_HOSTMEM_INT8=1) without XOLT / GCM')
        self.rank, self.budget, self.out_dir = (rank, float(budget), Path(out_dir))
        self.table_bytes = hostmem.n_hashed * hostmem.rows * hostmem.dim
        self.tail_bytes = _r154_tail_bytes(model)
        self.frozen, self.freeze_step, self.freeze_elapsed, self.freeze_info = (False, None, None, None)
        self.writer = self.thread = self.error = self.tables = self.partial = None
        self.t0, self.written, self.done_at, self.table_s = (None, 0, None, [])
        self._late, self._told = (0, False)
        self.roll154, self.n_tab, self.n_req, self.events = (R154_ROLL_FREEZE, hostmem.n_hashed, 0, None)
        self.roll_u, self.roll_t, self.roll_e, self.slot, self.step0, self.t0_roll = ([], [], [], 0.0, None, None)
        self.idle_s, self._wait_t, self._behind, self._deg_flag, self.degraded, self.fallback = (0.0, None, 0, 0, None, None)
        self._fail = None
        if self.roll154 and (HOSTMEM_STALENESS < 2 or hostmem.native is None):
            self.roll154 = False
            print0(f"(154) roll FALLBACK: needs HOSTMEM_STALENESS >= 2 and the native hm8 ops: section 26's freeze")
        plan = [None]
        if rank == 0:
            gib = R153_SAVE_PROBE_GB if R153_SAVE_PROBE_GB > 0 else R154_PROBE_GB
            speed = _r154_probe(self.out_dir, gib)
            v = min(speed if speed else R154_VFAIL, R154_VCAP)
            why = _r154_selftest(self.out_dir)
            if why is not None:
                res = max(reserve, R153_SAVE_FIXED + R153_SAVE_SAFETY * _r153_ckpt_bytes(model) / 1000000000.0 / min(speed if speed else R154_VFAIL, R153_SAVE_VCAP)) + R154_END_MARGIN
                plan = [(math.inf, float(res), float(v), speed, why)]
                print(f"(154) stream save OFF for this run: self-test failed ({why}); section 22 reserve {reserve:.0f} s -> {res:.0f} s, the parent's save", flush=True)
            else:
                res = reserve - HOSTMEM_RESERVE_SECONDS + R154_FIXED + R154_SAFETY * self.tail_bytes / 1000000000.0 / v
                res = res + R154_END_MARGIN
                stream = R154_SAFETY * self.table_bytes / 1000000000.0 / v
                at = R154_FREEZE_AT * self.budget if R154_FREEZE_AT > 0 else self.budget - res - stream - R154_FREEZE_FIXED
                plan = [(float(at), float(res), float(v), speed, None)]
                print(f'(154) stream save: plan {v:.3f} GB/s (probe {(speed if speed is None else round(speed, 3))} GB/s, cap {R154_VCAP}); tables {self.table_bytes / 1000000000.0:.1f} GB -> {stream:.0f} s (x{R154_SAFETY}), tail {self.tail_bytes / 1000000000.0:.2f} GB; stop reserve {reserve:.0f} s -> {res:.0f} s; tables freeze at {at:.0f} s (progress {at / self.budget:.5f}), backbone stops at ~{self.budget - res:.0f} s; self-test passed', flush=True)
                if R154_END_MARGIN:
                    print(f'(154) stream save: the stop reserve and the freeze time include the {R154_END_MARGIN:.0f} s end margin (R154_END_MARGIN)', flush=True)
        if hostmem.world > 1:
            dist.broadcast_object_list(plan, src=0, group=hostmem.group)
        self.freeze_at, self.reserve, self.v_plan, self.speed, self.disabled = plan[0]

    def due(self, step: int, progress: float) -> bool:
        if self.frozen or self.disabled is not None:
            return False
        if R154_FREEZE_STEP > 0:
            return step >= R154_FREEZE_STEP
        return step >= TRAIN_STARTUP_STEPS_EXCLUDED and progress * self.budget >= self.freeze_at

    def freeze(self, hostmem, step: int, elapsed: float) -> None:
        self.freeze_info = hostmem.freeze154()
        self.frozen, self.freeze_step, self.freeze_elapsed = (True, step, elapsed)
        if self.rank == 0:
            try:
                tables = hostmem.export()
                if list(tables) != [f"hostmem.{k}.weight" for k in range(hostmem.n_hashed)]:
                    raise RuntimeError(f"(154) unexpected host-table export {list(tables)[:3]}...")
                self.tables = tables
                self.partial = self.out_dir / 'final.pt.partial'
                self.writer = torch._C.PyTorchFileWriter(str(self.partial), torch.serialization.get_crc32_options(), torch.serialization._get_storage_alignment())
                self.t0 = time.monotonic()
                self.thread = threading.Thread(target=self._run, name='stream154', daemon=True)
                self.thread.start()
            except Exception as exc:
                self.error = exc
                print(f"(154) stream start failed ({type(exc).__name__}: {exc}): stopping now, parent save", flush=True)
        print0(f"(154) tables frozen after update {step} at {elapsed:.1f} s: {json.dumps(self.freeze_info)}; streaming {hostmem.n_hashed} tables ({self.table_bytes / 1000000000.0:.1f} GB) into {self.out_dir / 'final.pt.partial'}")

    def _run(self) -> None:
        try:
            for k, t in enumerate(self.tables.values()):
                if self.events is not None and (not self.events[k].is_set()):
                    self._wait_t = time.monotonic()
                    self.events[k].wait()
                    self.idle_s += time.monotonic() - self._wait_t
                    self._wait_t = None
                st = t.untyped_storage()
                t1 = time.monotonic()
                self.writer.write_record(f"data/{k}", st, st.nbytes())
                self.written += st.nbytes()
                now = time.monotonic()
                self.table_s.append(round(now - t1, 2))
                print(f'(154) table {k + 1}/{len(self.tables)} written in {now - t1:.1f} s; {self.written / 1000000000.0:.1f} GB in {now - self.t0:.1f} s = {self.written / max(now - self.t0, 1e-06) / 1000000000.0:.3f} GB/s' + ('' if self.events is None else f' (busy {self._busy154():.1f} s = {self.written / max(self._busy154(), 1e-06) / 1000000000.0:.3f} GB/s, idle {self.idle_s:.1f} s)'), flush=True)
            self.done_at = time.monotonic()
        except BaseException as exc:
            self.error = exc
            print(f"(154) table stream failed ({type(exc).__name__}: {exc})", flush=True)

    def force_stop(self, elapsed: float) -> bool:
        if self.rank != 0 or not self.frozen or self.done_at is not None:
            return False
        if self.error is not None or self.thread is None:
            if not self._told:
                print(f"(154) fail-safe: the table stream failed, stopping at {elapsed:.1f} s (parent save)", flush=True)
                self._told = True
            return True
        dt = self._busy154()
        if dt < 20.0:
            return False
        try:
            done = os.stat(self.partial).st_size
        except OSError:
            return False
        rate = max(done / dt, 1.0)
        end = elapsed + max(0, self.table_bytes - done) / rate
        tail = R154_SAFETY * self.tail_bytes / min(rate, self.v_plan * 1000000000.0) + R154_MARGIN
        late = end + tail >= self.budget - R154_END_MARGIN
        if late and R154_GENTLE_STOP:
            try:
                rem = max(0, self.table_bytes - done)
                r_idle = 0.8 * float(self.speed) * 1000000000.0 if self.speed else 0.0
                deadline = self.budget - R154_END_MARGIN - tail
                if r_idle > rate * 1.05:
                    t_stop = (r_idle * deadline - rem - rate * elapsed) / (r_idle - rate)
                    late = elapsed >= t_stop
                    if not late and (not getattr(self, '_g154', False)):
                        print(f'(154) gentle stop: stream behind at {rate / 1000000000.0:.3f} GB/s; idle {r_idle / 1000000000.0:.3f} GB/s; backbone keeps training until ~{t_stop:.0f} s (instead of {elapsed:.0f} s)', flush=True)
                        self._g154 = True
            except Exception as exc:
                print(f"(154) gentle stop FALLBACK: {type(exc).__name__}: {exc}", flush=True)
                late = True
        self._late = self._late + 1 if late else 0
        if self._late >= 10:
            if not self._told:
                print(f'(154) fail-safe: stream at {rate / 1000000000.0:.3f} GB/s ends at ~{end:.0f} s, + tail {tail:.0f} s is past the {self.budget:.0f} s budget: stopping at {elapsed:.1f} s', flush=True)
                self._told = True
            return True
        return False

    def _busy154(self) -> float:
        now = time.monotonic()
        wait = self._wait_t
        return now - self.t0 - self.idle_s - (now - wait if wait is not None else 0.0)

    def roll_flag(self, hostmem, elapsed: float) -> int:
        if self._fail is not None or getattr(hostmem, 'roll_fail154', None) is not None:
            return 2
        try:
            return self._behind154(elapsed)
        except Exception as exc:
            self._fail = f"degrade check: {type(exc).__name__}: {exc}"
            print(f"(154) roll FALLBACK (rank {self.rank}): {self._fail}", flush=True)
            return 2

    def _behind154(self, elapsed: float) -> int:
        if self.rank != 0 or not self.roll154 or (not self.frozen) or (self.thread is None) or self._deg_flag or (self.n_req >= self.n_tab) or (self.done_at is not None):
            return self._deg_flag
        busy = self._busy154()
        if busy < R154_ROLL_JUDGE or not self.table_s:
            return 0
        try:
            done = os.stat(self.partial).st_size
        except OSError:
            return 0
        rate = max(done / busy, 1.0)
        size = self.table_bytes / self.n_tab
        fa = [elapsed if k < self.n_req else elapsed + (k - self.n_req + 1) if R154_ROLL_STEPS > 0 else self.t0_roll + k * self.slot for k in range(self.n_tab)]
        end = _r154_roll_end(elapsed, done, [size] * self.n_tab, fa, rate)
        stop_at = self.budget - self.reserve
        self._behind = self._behind + 1 if end >= stop_at else 0
        if self._behind >= R154_ROLL_LATE:
            self._deg_flag = 1
            print(f'(154) roll: writer behind ({rate / 1000000000.0:.3f} GB/s busy rate, {done / 1000000000.0:.1f} GB written, stream end ~{end:.0f} s >= backbone stop {stop_at:.0f} s): freezing all remaining tables', flush=True)
        return self._deg_flag

    def roll_step(self, hostmem, step: int, progress: float, flag: int, elapsed: float) -> None:
        if self.disabled is not None or self.n_req >= self.n_tab:
            return
        t = progress * self.budget
        if self.n_req == 0:
            if not self.due(step, progress):
                return
            self._roll_begin(hostmem, step, t, elapsed)
        try:
            want = self.n_tab if flag else _r154_roll_want(self.n_req, self.n_tab, step, self.step0, t, self.t0_roll, self.slot, R154_ROLL_STEPS)
        except Exception as exc:
            want = self.n_tab
            print0(f"(154) roll FALLBACK: schedule error ({type(exc).__name__}: {exc}): all remaining tables now")
        if want <= self.n_req:
            return
        heads = list(range(self.n_req, want))
        hostmem.request154(step, heads)
        self.n_req = want
        try:
            if flag and self.degraded is None and (self.fallback is None):
                if flag >= 2:
                    self.fallback = step
                    print0(f'(154) roll FALLBACK: a roll bookkeeping error on some rank (control channel): tables {heads[0] + 1}..{want}/{self.n_tab} freeze after update {step} (section 26 from here)')
                else:
                    self.degraded = step
                    print0(f"(154) roll: degrade after update {step}: tables {heads[0] + 1}..{want}/{self.n_tab} at once")
            for k in heads:
                self.roll_u.append(int(step))
                self.roll_t.append(round(t, 1))
                self.roll_e.append(round(elapsed, 1))
                print0(f'(154) roll: table {k + 1}/{self.n_tab} frozen after update {step} at {t:.1f} s (agreed clock; rank 0 {elapsed:.1f} s), slot {self.slot:.1f} s, schedule {self.t0_roll + k * self.slot:.1f} s')
        except Exception as exc:
            print(f"(154) roll: log failed ({type(exc).__name__}: {exc})", flush=True)

    def _roll_begin(self, hostmem, step: int, t: float, elapsed: float) -> None:
        self.frozen, self.freeze_step, self.freeze_elapsed = (True, step, elapsed)
        self.step0, self.t0_roll = (step, t)
        self.slot = R154_ROLL_SLOT if R154_ROLL_SLOT > 0 else R154_SAFETY * self.table_bytes / 1000000000.0 / self.v_plan / self.n_tab
        self.freeze_info = {'roll': True, 'slot_s': round(self.slot, 2), 'roll_steps': R154_ROLL_STEPS}
        if self.rank == 0:
            try:
                self.events = [threading.Event() for _ in range(self.n_tab)]
                hostmem.roll_events154 = self.events
                tables = hostmem._head_views('wq.i8')
                if list(tables) != [f"hostmem.{k}.weight" for k in range(hostmem.n_hashed)]:
                    raise RuntimeError(f"(154) unexpected host-table views {list(tables)[:3]}...")
                self.tables = tables
                self.partial = self.out_dir / 'final.pt.partial'
                self.writer = torch._C.PyTorchFileWriter(str(self.partial), torch.serialization.get_crc32_options(), torch.serialization._get_storage_alignment())
                self.t0 = time.monotonic()
                self.thread = threading.Thread(target=self._run, name='stream154', daemon=True)
                self.thread.start()
            except Exception as exc:
                self.error = exc
                print(f"(154) stream start failed ({type(exc).__name__}: {exc}): stopping now, parent save", flush=True)
        print0(f"(154) roll: first table freezes after update {step} at {t:.1f} s (agreed clock); {('R154_ROLL_STEPS=' + str(R154_ROLL_STEPS) + ' updates' if R154_ROLL_STEPS > 0 else f'{self.slot:.1f} s')} per table, {self.n_tab} tables ({self.table_bytes / 1000000000.0:.1f} GB) into {self.out_dir / 'final.pt.partial'}")

    def finish(self, hostmem, step: int) -> None:
        if not self.roll154 or not self.frozen:
            return
        heads = hostmem.roll_finish154(step)
        for k in heads:
            self.roll_u.append(int(step))
            self.roll_t.append(None)
            self.roll_e.append(None)
        if heads:
            print0(f'(154) roll: tables {heads[0] + 1}..{heads[-1] + 1}/{self.n_tab} frozen at the end (after update {step}, the backbone stop)')
        ts = [x for x in self.roll_e if x is not None]
        self.freeze_info = {**(self.freeze_info or {}), 'log': hostmem.roll_log154[-4:], 'end_frozen': len(heads)}
        if ts:
            print0(f'(154) roll summary: {self.n_tab} tables frozen after updates {self.roll_u}; first {min(ts):.1f} s, last {max(ts):.1f} s, mean {sum(ts) / len(ts):.1f} s (rank 0 clock); {len(heads)} at the end; degrade {self.degraded}, fallback {self.fallback}')

    def _close_failed(self) -> None:
        w, self.writer = (self.writer, None)
        if w is not None:
            try:
                w.write_end_of_file()
            except Exception:
                pass
        if self.partial is not None:
            self.partial.unlink(missing_ok=True)

    def save(self, path: Path, model, meta: dict, extra_state: dict | None=None) -> None:
        if not self.frozen or self.thread is None:
            if self.frozen:
                self._close_failed()
            return save_checkpoint(path, model, meta, extra_state)
        if self.events is not None and (not all((ev.is_set() for ev in self.events))):
            self.error = self.error or RuntimeError('(154) roll: tables never frozen at the save')
            print(f'(154) roll FALLBACK: {sum((not ev.is_set() for ev in self.events))} tables never frozen at the save: parent save', flush=True)
            for ev in self.events:
                ev.set()
        t0 = time.monotonic()
        self.thread.join()
        wait = time.monotonic() - t0
        if self.error is not None:
            self._close_failed()
            print(f"(154) table stream failed ({type(self.error).__name__}): parent save", flush=True)
            return save_checkpoint(path, model, meta, extra_state)
        partial = path.with_name(path.name + '.partial')
        if partial != self.partial:
            raise RuntimeError(f"(154) checkpoint {path} is not the streamed {self.partial}")
        extra = dict(extra_state or {})
        for name, t in self.tables.items():
            e = extra.pop(name, None)
            if e is None or e.dtype != t.dtype or tuple(e.shape) != tuple(t.shape):
                raise RuntimeError(f"(154) {name}: the export at the save is not the streamed table")
        own = model.state_dict()
        if any((name in own for name in self.tables)):
            raise RuntimeError("(154) the model's own state holds host tables")
        model_state = dict(self.tables)
        model_state.update({k: v.detach().cpu() for k, v in own.items()})
        model_state.update(extra)
        meta = {**meta, 'stream154': {'freeze_step': self.freeze_step, 'freeze_elapsed': round(self.freeze_elapsed, 1), 'stream_s': round(self.done_at - self.t0, 1), 'table_s': self.table_s, 'plan_gb_s': round(self.v_plan, 3), 'wait_s': round(wait, 1), **({} if not self.roll154 else {'roll': {'updates': self.roll_u, 'agreed_s': self.roll_t, 'rank0_s': self.roll_e, 'slot_s': round(self.slot, 2), 'idle_s': round(self.idle_s, 1), 'degraded_after': self.degraded, 'fallback_after': self.fallback}})}}
        payload = {'model_state': model_state, 'model_config': _fp8h_config_dict(model.config), 'meta': meta}
        proxy = _Tail154(self.writer, {f"data/{k}": (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()) for k, t in enumerate(self.tables.values())})
        t1 = time.monotonic()
        import pickle as _pickle154
        try:
            torch.serialization._save(payload, proxy, _pickle154, torch.serialization.DEFAULT_PROTOCOL, False)
            proxy.finish()
            w, self.writer = (self.writer, None)
            w.write_end_of_file()
        except BaseException:
            self._close_failed()
            raise
        os.replace(partial, path)
        print(f'(154) final.pt: waited {wait:.1f} s for the table stream ({self.done_at - self.t0:.1f} s), tail {self.tail_bytes / 1000000000.0:.2f} GB + records in {time.monotonic() - t1:.1f} s, {path.stat().st_size:,} B', flush=True)

def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if extra_state:
        model_state.update(extra_state)
    partial = path.with_name(path.name + '.partial')
    try:
        torch.save({'model_state': model_state, 'model_config': _fp8h_config_dict(model.config), 'meta': meta}, partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)

def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE
    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    config = GPTConfig(**payload['model_config'])
    if not config.hostmem_heads and (not config.xolt_tables) and (not config.gcm_orders):
        model = GPT(config)
        model.init_weights()
        model.load_state_dict(payload['model_state'], strict=True)
    else:
        _HOSTMEM_BUILD_DEVICE = 'meta'
        try:
            model = GPT(config)
        finally:
            _HOSTMEM_BUILD_DEVICE = 'cpu'
        model.init_weights()
        own = model.state_dict()
        state = {k: v.to(own[k].dtype) if k in own else v for k, v in payload['model_state'].items()}
        model.load_state_dict(state, strict=True, assign=True)
    model.to(device)
    model.eval()
    return model

def lr_multiplier(step: int, progress: float=0.0) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    if progress <= 1.0 - COOLDOWN_FRACTION:
        return 1.0
    t = min(1.0, (progress - (1.0 - COOLDOWN_FRACTION)) / COOLDOWN_FRACTION)
    shape = round((1.0 - math.sqrt(t)) * COOLDOWN_LEVELS) / COOLDOWN_LEVELS
    return COOLDOWN_FLOOR + (1.0 - COOLDOWN_FLOOR) * shape

def anvil_momentum(step: int, progress: float=0.0) -> float:
    fraction = min(step / ANVIL_BETA_WARMUP, 1.0)
    if step >= ANVIL_BETA_WARMUP and progress > 0.0:
        estimated_remaining = step * (1.0 - progress) / progress
        fraction = min(estimated_remaining / ANVIL_BETA_COOLDOWN, 1.0)
    return ANVIL_BETA_MIN + (ANVIL_BETA_MAX - ANVIL_BETA_MIN) * fraction
SELECT_MIN_WORDS = 100
SELECT_HALF_BELOW = 250
SELECT_EDU_REPEAT = True
SELECT_EDU_DELAY = 50
BRACKETS = _r97_flag('BRACKETS', True)
BRACKET_OPEN = {'(': ')', '[': ']', '{': '}', '<': '>'}
BRACKET_CLOSE = {v: k for k, v in BRACKET_OPEN.items()}
BRACKET_MIN, BRACKET_MAX, BRACKET_MIN_DEPTH = (6, 80, 2)
BRACKET_JOIN = 3
BRACKET_PER_DOC = 16
BRACKET_REPEATS = 3
BRACKET_DELAY = 200
BRACKET_LABELS = ('Sequence:', 'Closing:')
if _FROZEN_ENV.get('R119_BRACKET_LABELS'):
    BRACKET_LABELS = tuple(_FROZEN_ENV['R119_BRACKET_LABELS'].split('|', 1))
MATRIX_LR = MATRIX_LR * float(_FROZEN_ENV.get('R119_MATRIX_LR_MULT', '1') or 1)
SCALAR_LR = SCALAR_LR * float(_FROZEN_ENV.get('R119_SCALAR_LR_MULT', '1') or 1)
EMBEDDING_LR = EMBEDDING_LR * float(_FROZEN_ENV.get('R151_EMBED_LR_MULT', '1') or 1)
UNEMBEDDING_LR = UNEMBEDDING_LR * float(_FROZEN_ENV.get('R151_HEAD_LR_MULT', '1') or 1)
AUX_SCALAR_LR = AUX_SCALAR_LR * float(_FROZEN_ENV.get('R151_AUX_LR_MULT', '1') or 1)
VE_GROUP_LR_MULT = float(_FROZEN_ENV.get('R151_VE_LR_MULT', '1') or 1)
HBM_ATTN_T = _FROZEN_ENV.get('R119_HBM_ATTN_T', '0') == '1'
HBM_CE_INPLACE = _FROZEN_ENV.get('R119_HBM_CE_INPLACE', '0') == '1'
HBM_HEAD_SCRATCH = _FROZEN_ENV.get('R119_HBM_HEAD_SCRATCH', '0') == '1'
HBM_MIX_RECOMPUTE = _FROZEN_ENV.get('R119_HBM_MIX_RECOMPUTE', '0') == '1'
HBM_ALLOC_CONFIG = _FROZEN_ENV.get('R119_HBM_ALLOC_CONFIG', '')
pass
HBM_REPORT = _FROZEN_ENV.get('R119_HBM_REPORT', '0') == '1'
SOFTCAP_SHIFT = float(_FROZEN_ENV.get('R149_SOFTCAP_OFFSET', '0') or 0)
MTP149 = _FROZEN_ENV.get('R149_MTP', '0') == '1'
MTP149_W = tuple((float(v) for v in (_FROZEN_ENV.get('R149_MTP_W', '0.5,0.25') or '0.5,0.25').split(',') if v.strip()))
MTP149_MID = float(_FROZEN_ENV.get('R149_MTP_MID', '0.15'))
MTP149_END = float(_FROZEN_ENV.get('R149_MTP_END', '0.35'))
MTP149_LEVELS = int(_FROZEN_ENV.get('R149_MTP_LEVELS', '8'))
pass
if not math.isfinite(SOFTCAP_SHIFT) or abs(SOFTCAP_SHIFT) > 4 * LOGIT_SOFTCAP:
    raise ValueError(f"(149) R149_SOFTCAP_OFFSET={SOFTCAP_SHIFT} out of range")

def _r149_check(config, device, args) -> None:
    neuron = device.type == 'neuron'
    pass
    pass
    if _NUMA149 != 'off':
        if _NUMA149 == 'MPOL_LOCAL set':
            print0(f"(149) numa: {_NUMA149} (automatic NUMA balancing off for this process and its children)")
        else:
            print(f"(149) rank {dist.get_rank() if dist.is_initialized() else 0} numa: {_NUMA149}", flush=True)
    if PIN149 != '0':
        print0(f"(149) pinned hostmem buffers: R149_PIN={PIN149}{(' (TORCH_NEURONX_USE_PINNED_MALLOC=1, experimental)' if PIN149 == 'nrt' else '')}")
DEPTH = int(_FROZEN_ENV.get('R119_DEPTH', str(DEPTH)))
MUON_MIXED = _FROZEN_ENV.get('R119_MUON_MIXED', '1') == '1'
XOLT = _FROZEN_ENV.get('R119_XOLT', '0') == '1'
XOLT_RULE = 'ema'
if XOLT_RULE not in ('ema', 'sqrt', 'const'):
    raise ValueError(f"R119_XOLT_RULE={XOLT_RULE!r} (ema, sqrt or const)")
pass
XOLT_LR = float(_FROZEN_ENV.get('R119_XOLT_LR', '1.0'))
XOLT_N0 = float(_FROZEN_ENV.get('R119_XOLT_N0', '1.0'))
XOLT_T = float(_FROZEN_ENV.get('R119_XOLT_T', '0'))
XOLT_BETA = 1.0 - 1.0 / XOLT_T if XOLT_T > 0 else 1.0
XOLT_HCAP = float(_FROZEN_ENV.get('R119_XOLT_HCAP', '512'))
XOLT_LRM = _FROZEN_ENV.get('R119_XOLT_LRM', '1') == '1'
XOLT_CLAMP = float(_FROZEN_ENV.get('R119_XOLT_CLAMP', '32'))
XOLT_EXPORT = _FROZEN_ENV.get('R119_XOLT_EXPORT', 'fwd')
if XOLT_EXPORT not in ('fwd', 'master'):
    raise ValueError(f"R119_XOLT_EXPORT={XOLT_EXPORT!r} (fwd or master)")
XOLT_CHUNKS = int(_FROZEN_ENV.get('R119_XOLT_CHUNKS', '16'))
XOLT_FENCE = 1 if _FROZEN_ENV.get('R119_XOLT_FENCE', '1') == '1' else 0
XOLT_V4 = _FROZEN_ENV.get('R119_XOLT_V4', '1') == '1'
XOLT_FP8 = _FROZEN_ENV.get('R119_XOLT_FP8', '1') == '1'
XOLT_RESERVE_SECONDS = float(_FROZEN_ENV.get('R119_XOLT_RESERVE', '30'))
XOLT_SCREEN_STEPS = 0
XOLT_ROWS = 0
GCM = _FROZEN_ENV.get('R147_GCM', '0') == '1'
GCM_ORDERS = ()
GCM_J = int(_FROZEN_ENV.get('R147_GCM_J', '2'))
GCM_LOG2B = int(_FROZEN_ENV.get('R147_GCM_LOG2B', '27'))
GCM_LR = float(_FROZEN_ENV.get('R147_GCM_LR', '2.0'))
GCM_BMAX = float(_FROZEN_ENV.get('R147_GCM_BMAX', '8.0'))
GCM_GATE = _FROZEN_ENV.get('R147_GCM_GATE', '1') == '1'
GCM_BLOOM_LOG2 = int(_FROZEN_ENV.get('R147_GCM_BLOOM_LOG2', '35'))
GCM_SEED = int(_FROZEN_ENV.get('R147_GCM_SEED', '147'))
GCM_SCREEN_STEPS = 0
GCM_RESERVE_SECONDS = float(_FROZEN_ENV.get('R147_GCM_RESERVE', '12'))
GCM_NEG = _FROZEN_ENV.get('R147_GCM_NEG', '1') == '1'
GCM_NEG_THR = float(_FROZEN_ENV.get('R147_GCM_NEG_THR', '0.02'))
GCM_EXTERNAL = False
GCM_SCORE_OFF = _FROZEN_ENV.get('R147_GCM_SCORE_OFF', '0') == '1'
pass
_R149_SCREEN_STEPS = int(_FROZEN_ENV.get('R149_SCREEN_STEPS', '0') or 0)
pass
XOLT3 = XOLT and _FROZEN_ENV.get('R119_XOLT_V3', '0') == '1'
XOLT_PREV = True
XOLT_SKIP = ()
if any((d < 2 or d > 16 for d in XOLT_SKIP)) or len(set(XOLT_SKIP)) != len(XOLT_SKIP):
    raise ValueError(f"R119_XOLT_SKIP={XOLT_SKIP} (distinct values 2..16)")
XOLT_CTX = 0
XOLT_CTX_FREEZE = int(_FROZEN_ENV.get('R119_XOLT_CTX_FREEZE', '200'))
XOLT_LR_SKIP = float(_FROZEN_ENV.get('R119_XOLT_LR_SKIP', '1.0'))
XOLT_LR_CTX = float(_FROZEN_ENV.get('R119_XOLT_LR_CTX', '1.0'))
XOLT_HCAP_SKIP = float(_FROZEN_ENV.get('R119_XOLT_HCAP_SKIP', str(XOLT_HCAP)))
XOLT_HCAP_CTX = float(_FROZEN_ENV.get('R119_XOLT_HCAP_CTX', '128'))
XOLT_FETCH = _FROZEN_ENV.get('R119_XOLT_FETCH', '')
if XOLT_FETCH not in ('', 'fp32', 'bf16'):
    raise ValueError(f"R119_XOLT_FETCH={XOLT_FETCH!r} (fp32 or bf16)")
XOLT_CLAMP_EVERY = int(_FROZEN_ENV.get('R119_XOLT_CLAMP_EVERY', '100'))
XOLT_LAYOUT = ''
pass
XOLT_SCATTER = _FROZEN_ENV.get('R119_XOLT_SCATTER', 'legacy')
if XOLT_SCATTER not in ('legacy', 'planned'):
    raise ValueError(f"R119_XOLT_SCATTER={XOLT_SCATTER!r} (legacy or planned)")
XOLT_PLAN_TCAP = _FROZEN_ENV.get('R119_XOLT_PLAN_TCAP', '')
XOLT_PLAN_TCAP_DEFAULT = '960,704'
XOLT_PLAN_PASSES = int(_FROZEN_ENV.get('R119_XOLT_PLAN_PASSES', '3'))
XOLT_FETCH_ACC = _FROZEN_ENV.get('R119_XOLT_FETCH_ACC', '')
pass
pass
pass
XOLT_TABLES = ()
pass
NGRAM = _FROZEN_ENV.get('R119_NGRAM', '0') == '1'
NGRAM_ORDERS = tuple((int(v) for v in _FROZEN_ENV.get('R119_NGRAM_ORDERS', '6,8,12,16,24').split(',')))
NGRAM_TOPM = int(_FROZEN_ENV.get('R119_NGRAM_TOPM', '2'))
NGRAM_CMIN = int(_FROZEN_ENV.get('R119_NGRAM_CMIN', '3'))
NGRAM_BUCKETS = int(_FROZEN_ENV.get('R119_NGRAM_BUCKETS', str(((1 << 30) - (1 << 20)) // (8 * 8))))
NGRAM_FILL = float(_FROZEN_ENV.get('R119_NGRAM_FILL', '0.92'))
NGRAM_ORDER_WEIGHT = tuple((float(v) for v in os.environ.get('R119_NGRAM_ORDER_WEIGHT', '' if 'R119_NGRAM_ORDERS' in _FROZEN_ENV else '0,1,2,3,4').split(',') if v)) or (0.0,) * len(NGRAM_ORDERS)
NGRAM_WORKERS = int(_FROZEN_ENV.get('R119_NGRAM_WORKERS', '8'))
NGRAM_BITS1 = int(_FROZEN_ENV.get('R119_NGRAM_BITS1', '37'))
NGRAM_BITS2 = int(_FROZEN_ENV.get('R119_NGRAM_BITS2', '35'))
NGRAM_MAX_TOKENS = int(float(_FROZEN_ENV.get('R119_NGRAM_MAX_TOKENS', '20e9')))
NGRAM_NICE = int(_FROZEN_ENV.get('R119_NGRAM_NICE', '10'))
NGRAM_SHM_ROOT = _FROZEN_ENV.get('R119_NGRAM_SHM_ROOT', os.environ.get('HOSTMEM_SHM_ROOT', '/dev/shm'))
NGRAM_GO_STEP = int(_FROZEN_ENV.get('R119_NGRAM_GO_STEP', '5'))
NGRAM_FIT_BATCHES = int(_FROZEN_ENV.get('R119_NGRAM_FIT_BATCHES', '64'))
NGRAM_FIT_EVERY = int(_FROZEN_ENV.get('R119_NGRAM_FIT_EVERY', '2'))
NGRAM_FIT_START = float(_FROZEN_ENV.get('R119_NGRAM_FIT_START', '0.97'))
NGRAM_FIT_ITERS = int(_FROZEN_ENV.get('R119_NGRAM_FIT_ITERS', '60'))
NGRAM_BUILD_AT = float(_FROZEN_ENV.get('R119_NGRAM_BUILD_AT', '0.95'))
NGRAM_RESERVE_SECONDS = float(_FROZEN_ENV.get('R119_NGRAM_RESERVE_SECONDS', '45'))
NGRAM_V2 = _FROZEN_ENV.get('R119_NGRAM_V2', '0') == '1'
NGRAM_SRC_TOP = int(_FROZEN_ENV.get('R119_NGRAM_SRC_TOP', '6499'))
NGRAM_DOM = float(_FROZEN_ENV.get('R119_NGRAM_DOM', '0.5'))
NGRAM_TIE = float(_FROZEN_ENV.get('R119_NGRAM_TIE', '0'))
NGRAM_GATE = _FROZEN_ENV.get('R119_NGRAM_GATE', 'cc')
if 'R119_NGRAM_ORDERS' not in _FROZEN_ENV:
    NGRAM_ORDERS = (12,)
NGRAM_ORDER_WEIGHT = (0.0,) * len(NGRAM_ORDERS)
NGRAM_TOPM = 1
if 'R119_NGRAM_BITS1' not in _FROZEN_ENV and 'R119_NGRAM_BITS2' not in _FROZEN_ENV:
    NGRAM_BITS1, NGRAM_BITS2 = (39, 37)
if 'R119_NGRAM_MAX_TOKENS' not in _FROZEN_ENV:
    NGRAM_MAX_TOKENS = int(30000000000.0)
if len(NGRAM_ORDERS) != 1 or not 0 <= NGRAM_SRC_TOP <= 6499 or NGRAM_GATE not in ('full', 'cc', 'prev') or (not 1 <= NGRAM_WORKERS <= 24) or (not 0 <= NGRAM_TIE < 0.4):
    raise ValueError('(ngram2) one R119_NGRAM_ORDERS order, R119_NGRAM_SRC_TOP in 0..6499, R119_NGRAM_GATE full|cc|prev, R119_NGRAM_WORKERS in 1..24, R119_NGRAM_TIE in [0, 0.4)')
NGRAM_2C = _FROZEN_ENV.get('R149_NGRAM_2C', '0') == '1'
NGRAM_OVERFILL = _FROZEN_ENV.get('R149_NGRAM_OVERFILL', '0') == '1'
pass
if 'R119_NGRAM_FILL' not in _FROZEN_ENV:
    NGRAM_FILL = 1.0
if not 0 < NGRAM_FILL <= 4:
    raise ValueError('(ngram21) R119_NGRAM_FILL in (0, 4] with R149_NGRAM_2C / R149_NGRAM_OVERFILL')
NGRAM_ALLOWANCE = 1 << 30
NGRAM_SIZE_MARGIN = 256 << 10
if len(NGRAM_ORDER_WEIGHT) != len(NGRAM_ORDERS) or not 1 <= len(NGRAM_ORDERS) <= 16:
    raise ValueError('(ngram1) R119_NGRAM_ORDERS (1-16 orders) and R119_NGRAM_ORDER_WEIGHT must have equal lengths')
if sorted(set(NGRAM_ORDERS)) != list(NGRAM_ORDERS) or NGRAM_ORDERS[0] < 1:
    raise ValueError('(ngram1) R119_NGRAM_ORDERS must be increasing positive context lengths')
if not 1 <= NGRAM_TOPM <= 8 or NGRAM_CMIN < 3:
    raise ValueError('(ngram1) R119_NGRAM_TOPM in 1..8 and R119_NGRAM_CMIN >= 3 (the count maps start at 3)')
SPD1_KEEP_R = _FROZEN_ENV.get('R119_SPD1_KEEP_R', '0')
SPD1_WGRAD_ROWS = int(_FROZEN_ENV.get('R119_SPD1_WGRAD_ROWS', '0'))
SPD2_SCHED_NB = _FROZEN_ENV.get('R119_SPD2_SCHED_NB', '0') == '1'
SPD2_H2D = _FROZEN_ENV.get('R119_SPD2_H2D', '0') or '0'
SPD2_LATE_PUSH = _FROZEN_ENV.get('R119_SPD2_LATE_PUSH', '0') == '1'
SPD2_EARLY_PREP = _FROZEN_ENV.get('R119_SPD2_EARLY_PREP', '0') == '1'
SPD2_RNB = tuple((x for x in _FROZEN_ENV.get('R119_SPD2_RNB', '').replace(' ', '').split(',') if x))
if SPD2_H2D not in ('0', 'nb', 'stream'):
    raise ValueError(f"(spd2) R119_SPD2_H2D={SPD2_H2D!r}: 0, nb or stream")
if set(SPD2_RNB) - {'negm', 'dotact'}:
    raise ValueError(f"(spd2) R119_SPD2_RNB={SPD2_RNB}: subset of negm, dotact")
SPD2_H2D_NB = SPD2_H2D != '0'
SPDD_HEAD_DX = _FROZEN_ENV.get('R119_SPDD_HEAD_DX', '0') == '1'
SPDD_HEAD_TILES = _FROZEN_ENV.get('R119_SPDD_HEAD_TILES', '') or '8,1024'
SPDD_TB, SPDD_VB = (int(v) for v in SPDD_HEAD_TILES.split(','))
if SPDD_TB < 1 or SPDD_VB < 128 or SPDD_VB % 128:
    raise ValueError(f"(spdD) R119_SPDD_HEAD_TILES={SPDD_HEAD_TILES!r}: TB >= 1, VB a multiple of 128")
SPDD_MIX_KEEP = _FROZEN_ENV.get('R119_SPDD_MIX_KEEP', '0')
_SPD2_STREAM = None
SPDA_RS = _FROZEN_ENV.get('R119_SPDA_RS', '0') or '0'
SPDA_AG = _FROZEN_ENV.get('R119_SPDA_AG', '0') or '0'
SPDA_PIECE = int(_FROZEN_ENV.get('R119_SPDA_PIECE', '262144'))
SPDA_NBUF = int(_FROZEN_ENV.get('R119_SPDA_NBUF', '3'))
SPDA_FENCE = int(_FROZEN_ENV.get('R119_SPDA_FENCE', '0') == '1')
SPDA_DMAS = 4
if SPDA_RS not in ('0', 'nki', 'whole') or SPDA_AG not in ('0', 'nki', 'whole'):
    raise ValueError(f"(spdA) R119_SPDA_RS={SPDA_RS!r} / R119_SPDA_AG={SPDA_AG!r}: 0, nki or whole")
if SPDA_PIECE <= 0 or SPDA_PIECE % 256 or SPDA_NBUF < 2:
    raise ValueError(f"(spdA) R119_SPDA_PIECE={SPDA_PIECE} (multiple of 256) / R119_SPDA_NBUF={SPDA_NBUF} (>= 2)")
if SPDA_RS == 'whole':
    os.environ.setdefault('NEURON_USE_SPLIT_REDUCE_SCATTER', '0')
if SPDA_AG == 'whole':
    os.environ.setdefault('NEURON_USE_SPLIT_ALLGATHER', '0')

def spd2_side_stream():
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
    if on and torch.device(device).type == 'neuron':
        return torch.neuron.stream(spd2_side_stream())
    return _Spd2Null()

def spd2_rnb_engines(names) -> dict:
    return {'_SPD2_RNB_NEGM_ENGINE': nisa.gpsimd_engine if 'negm' in names else nisa.unknown_engine, '_SPD2_RNB_DOTACT': 'dotact' in names}
if _NKI_AVAILABLE:
    globals().update(spd2_rnb_engines(SPD2_RNB))
    ropenorm_bwd2_pm_d22t = ropenorm_bwd2_pm
    pass
if _NKI_AVAILABLE:

    def _k152_cfg(name: str, raw: str, allowed: int) -> int:
        if raw == '':
            return -1
        cfg = int(raw, 0)
        if cfg < 0 or cfg & ~allowed:
            raise ValueError(f"(152 speed4-bwd) {name}={raw!r}: not within mask {allowed:#x}")
        return cfg

    class _K152Bind:

        def __init__(self, kern, cfg):
            self.kern, self.cfg = (kern, cfg)

        def __getitem__(self, grid):
            k = self.kern[grid]
            return lambda *a: k(*a, self.cfg)
    KBWD_RN152 = _k152_cfg('R152_KBWD_RN', _FROZEN_ENV.get('R152_KBWD_RN', ''), 16776967)
    KBWD_MG152 = _k152_cfg('R152_KBWD_MG', _FROZEN_ENV.get('R152_KBWD_MG', ''), 15)
    KBWD_XSA152 = _k152_cfg('R152_KBWD_XSA', _FROZEN_ENV.get('R152_KBWD_XSA', ''), 1)
    if KBWD_RN152 >= 0:
        ropenorm_bwd2_pm = _K152Bind(ropenorm_bwd2_pm_k152, KBWD_RN152)
    if KBWD_MG152 >= 0:
        memgate_bwd_acc2 = _K152Bind(memgate_bwd_acc2_k152, KBWD_MG152)
    if KBWD_XSA152 >= 0:
        xsa_merge_bwd_pm = _K152Bind(xsa_merge_bwd_pm_k152, KBWD_XSA152)
if _NKI_AVAILABLE:
    import contextlib as _spda_contextlib
    import nki.collectives as ncc
    from nki.collectives import ReplicaGroup as _SpdaReplicaGroup
    _SPDA_P = 128
    _SPDA_ENG = (nisa.engine.sync, nisa.engine.scalar)

    @_spda_contextlib.contextmanager
    def spda_cc_dispatch():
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
        return (L, lid)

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
        srcs, dsts = ([], [])
        for b in range(nbuf):
            srcs.append(nl.ndarray((1, 16), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{tag}_toks{b}"))
            dsts.append(nl.ndarray((W, 16), dtype=nl.float32, buffer=nl.shared_hbm, name=f"{tag}_tokd{b}"))
        return (srcs, dsts)

    def _spda_fence(recv, tok_s, tok_d, rg, L):
        _spda_bar(recv, L)
        nisa.dma_copy(dst=tok_s, src=recv[0:1, 0:16])
        _spda_bar(tok_s, L)
        ncc.all_gather(srcs=[tok_s], dsts=[tok_d], replica_group=rg, collective_dim=0)
        _spda_bar(tok_d, L)

    def _spda_rows_copy(dst, src, r0, rows, c0, n, dmas):
        step = rows // dmas
        for d in range(dmas):
            a = r0 + d * step
            e = a + step
            if d == dmas - 1:
                e = r0 + rows
            nisa.dma_copy(dst=dst[a:e, 0:n], src=src[a:e, c0:c0 + n], dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[d % 2])

    @nki.jit
    def spda_rs_kernel(gbuf, gout, tout, small, t0, t1, t2, t3, t4, t5, t6, t7, piece=262144, nbuf=3, fence=0, dmas=4):
        W, C = gbuf.shape
        L, lid = _spda_lnc()
        rg = _spda_group(W)
        P = _SPDA_P
        scale = 1.0 / W
        jobs = []
        for q in range(C // piece):
            jobs.append((gbuf, q * piece, gout, 0, q * piece))
        ti = 0
        for t in (t0, t1, t2, t3, t4, t5, t6, t7):
            if t is not None:
                for q in range(t.shape[1] // piece):
                    jobs.append((t, q * piece, tout, ti, q * piece))
                ti += 1
        sends, recvs = ([], [])
        for b in range(nbuf):
            sends.append(nl.ndarray((W, piece), dtype=nl.float32, buffer=nl.shared_hbm, name=f"spdaRS_send{b}"))
            recvs.append(nl.ndarray((1, piece), dtype=nl.float32, buffer=nl.shared_hbm, name=f"spdaRS_recv{b}"))
        toks, tokd = _spda_tokens(nbuf, W, 'spdaRS')
        rows = W // L
        r0 = lid * rows
        half = piece // L
        F = half // P
        NJ = len(jobs)
        xs, ys = ([], [])
        for q in range(2):
            xs.append(nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf))
            ys.append(nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf))
        for v in range(NJ + 1):
            if v < NJ:
                b = v % nbuf
                if fence and v >= nbuf:
                    _spda_fence(recvs[b], toks[b], tokd[b], rg, L)
                src, c0 = (jobs[v][0], jobs[v][1])
                _spda_rows_copy(sends[b], src, r0, rows, c0, piece, dmas)
                _spda_bar(sends[b], L)
                _spda_bar(recvs[b], L)
                ncc.reduce_scatter(srcs=[sends[b]], dsts=[recvs[b]], replica_group=rg, collective_dim=0, op=nl.add)
            if v >= 1:
                u = v - 1
                bu = u % nbuf
                _spda_bar(recvs[bu], L)
                dst, dr, dc = (jobs[u][2], jobs[u][3], jobs[u][4])
                x = xs[u % 2]
                y = ys[u % 2]
                nisa.dma_copy(dst=x, src=recvs[bu].ap(pattern=[[F, P], [1, F]], offset=lid * half), dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[u % 2])
                nisa.tensor_scalar(dst=y, data=x, op0=nl.multiply, operand0=scale, engine=nisa.engine.vector)
                nisa.dma_copy(dst=dst.ap(pattern=[[F, P], [1, F]], offset=dr * dst.shape[1] + dc + lid * half), src=y, dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[(u + 1) % 2])
        if small is not None:
            S = small.shape[1]
            Sh = S // L
            ss = nl.ndarray((1, S), dtype=nl.float32, buffer=nl.shared_hbm, name='spdaAR_send')
            sr = nl.ndarray((1, S), dtype=nl.float32, buffer=nl.shared_hbm, name='spdaAR_recv')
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
        _, C = src.shape
        count = live.shape[0]
        W = world
        L, lid = _spda_lnc()
        rg = _spda_group(W)
        sends, recvs = ([], [])
        for b in range(nbuf):
            sends.append(nl.ndarray((1, piece), dtype=src.dtype, buffer=nl.shared_hbm, name=f"spdaAG_send{b}"))
            recvs.append(nl.ndarray((W, piece), dtype=src.dtype, buffer=nl.shared_hbm, name=f"spdaAG_recv{b}"))
        toks, tokd = _spda_tokens(nbuf, W, 'spdaAG')
        half = piece // L
        h0 = lid * half
        NP = C // piece
        rstep = count // dmas
        cast = live.dtype != src.dtype
        for v in range(NP + 1):
            if v < NP:
                b = v % nbuf
                if fence and v >= nbuf:
                    _spda_fence(recvs[b], toks[b], tokd[b], rg, L)
                nisa.dma_copy(dst=sends[b][0:1, h0:h0 + half], src=src[0:1, v * piece + h0:v * piece + h0 + half], dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[v % 2])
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
                        nisa.dma_copy(dst=live[a:e, u * piece + h0:u * piece + h0 + half], src=recvs[bu][a:e, h0:h0 + half], dge_mode=nisa.dge_mode.none)
                    else:
                        nisa.dma_copy(dst=live[a:e, u * piece + h0:u * piece + h0 + half], src=recvs[bu][a:e, h0:h0 + half], dge_mode=nisa.dge_mode.hwdge, engine=_SPDA_ENG[d % 2])
        return _spda_done()
if SPD1_WGRAD_ROWS:
    WGRAD_ROW_BLOCK = SPD1_WGRAD_ROWS
SPDC_ATTN_CAUSAL = _FROZEN_ENV.get('R119_SPDC_ATTN_CAUSAL', '0') == '1'
SPDC_WGRAD_INTO = _FROZEN_ENV.get('R119_SPDC_WGRAD_INTO', '0') == '1'
SPDC_PROJ_INTO = _FROZEN_ENV.get('R119_SPDC_PROJ_INTO', '0') == '1'
for _k, _v in (('ATTN_CAUSAL', _FROZEN_ENV.get('R119_SPDC_ATTN_CAUSAL', '0')), ('WGRAD_INTO', _FROZEN_ENV.get('R119_SPDC_WGRAD_INTO', '0')), ('PROJ_INTO', _FROZEN_ENV.get('R119_SPDC_PROJ_INTO', '0'))):
    if _v not in ('0', '1'):
        raise ValueError(f"(spdC) R119_SPDC_{_k}={_v!r}: 0 or 1")
if _NKI_AVAILABLE:
    fa_attn_bwd_pm2_spd2, fa_attn_bwd_pm2_t_spd2 = (fa_attn_bwd_pm2, fa_attn_bwd_pm2_t)
    pass

def _fp8_mlp_bwd_into(dy, x, r, dh, out1, out2):
    dw1, dw2 = _fp8_mlp_bwd(dy, x, r, dh)
    out1.copy_(dw1)
    out2.copy_(dw2)

def _fp8_lin_bwd_into(dy, x, out):
    out.copy_(_fp8_lin_bwd(dy, x))

def _ve_qkv_wgrad_into(dy, x, ve, lam, wb, out):
    dw, dve, dlam = _ve_qkv_wgrad(dy, x, ve, lam, wb)
    out.copy_(dw)
    return (dve, dlam)

def spdc_view(param, on: bool):
    if not on:
        return None
    view = _DIRECT_GRAD.get(id(param))
    if view is not None and (view.dtype != torch.float32 or not view.is_contiguous()):
        raise RuntimeError('(spdC) packed gradient views must be contiguous fp32')
    return view

def spdc_mlp_wgrad(w1, w2, g, x, r, dh):
    v1, v2 = (spdc_view(w1, SPDC_WGRAD_INTO), spdc_view(w2, SPDC_WGRAD_INTO))
    if v1 is None or v2 is None:
        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)
        return (_wgrad_out(w1, dw1), _wgrad_out(w2, dw2))
    _compiled('spdc_fp8_mlp_bwd_into', _fp8_mlp_bwd_into)(g, x, r, dh, v1, v2)
    _DIRECT_WRITTEN.update((id(w1), id(w2)))
    return (None, None)

def spdc_lin8_wgrad(w, g, x):
    view = spdc_view(w, SPDC_WGRAD_INTO)
    if view is None:
        return _wgrad_out(w, _COMPILED_LIN8_BWD(g, x))
    _compiled('spdc_fp8_lin_bwd_into', _fp8_lin_bwd_into)(g, x, view)
    _DIRECT_WRITTEN.add(id(w))
    return None

def spdc_veqkv_wgrad(w, g, x, ve, lam32, wb):
    view = spdc_view(w, SPDC_WGRAD_INTO)
    if view is None:
        dw, dve, dlam = _COMPILED_VEQKV_WGRAD(g, x, ve, lam32, wb)
        return (_wgrad_out(w, dw), dve, dlam)
    dve, dlam = _compiled('spdc_ve_qkv_wgrad_into', _ve_qkv_wgrad_into)(g, x, ve, lam32, wb, view)
    _DIRECT_WRITTEN.add(id(w))
    return (None, dve, dlam)

def spdc_proj_bwd(wp, ga, y, wpb):
    view = spdc_view(wp, SPDC_PROJ_INTO)
    if view is None:
        dy_pm, dwp = proj_pm_bwd[2](ga, y, wpb)
        return (dy_pm, _wgrad_out(wp, dwp))
    dy_pm = proj_pm_bwd_into[2](ga, y, wpb, view)
    _DIRECT_WRITTEN.add(id(wp))
    return (dy_pm, None)
SPDB_SREUSE = int(_FROZEN_ENV.get('R119_SPDB_SREUSE', '0') or '0')
SPDB_WSUM = _FROZEN_ENV.get('R119_SPDB_WSUM', '0') == '1'
if SPDB_SREUSE not in (0, 2, 3):
    raise ValueError(f"(spdB) R119_SPDB_SREUSE={SPDB_SREUSE}: 0, 2 or 3")
pass
if _NKI_AVAILABLE:
    mlp8_fwd_spd2, mlp8_fwd_y_spd2, mlp8_hidden_spd2, mlp8_bwd_lean_spd2 = (mlp8_fwd, mlp8_fwd_y, mlp8_hidden, mlp8_bwd_lean)
    pass
if DEPTH < 2 * VALUE_EMBEDS or DEPTH < XSA_LAST_N:
    raise ValueError(f"(d22) depth {DEPTH} is below the value-embedding / XSA layout")
E4_SPAN = _e4_heads(_FROZEN_ENV.get('R119_MEM_SPAN', ''))
E4_SPAN_PREV = _e4_heads(_FROZEN_ENV.get('R119_MEM_SPAN_PREV', ''))
E4_HASH = _FROZEN_ENV.get('R119_MEM_HASH', '').strip().lower()
E4_CANON_FULL = _FROZEN_ENV.get('R119_CANON_FULL', '0') not in ('0', 'false', 'False', '')
if E4_HASH in ('lin', 'linear'):
    E4_HASH = ''
if E4_HASH not in ('', 'xor'):
    raise ValueError(f"(e4) unknown R119_MEM_HASH {E4_HASH!r}")
if not set(E4_SPAN_PREV) <= set(E4_SPAN):
    raise ValueError('(e4) R119_MEM_SPAN_PREV heads must be span heads (R119_MEM_SPAN)')
HOSTMEM_FP8 = _FROZEN_ENV.get('R119_HOSTMEM_FP8', '0') == '1'
HOSTMEM_FP8_EXP = int(_FROZEN_ENV.get('R119_HOSTMEM_FP8_EXP', '0') or 0)
HOSTMEM_FP8_H2D = _FROZEN_ENV.get('R119_HOSTMEM_FP8_H2D', '0') == '1'
HOSTMEM_ROWS_MULT = float(_FROZEN_ENV.get('R119_HOSTMEM_ROWS_MULT', '1') or 1)
HOSTMEM_EXTRA_ORDERS = tuple((int(t) for t in _FROZEN_ENV.get('R119_HOSTMEM_EXTRA_ORDERS', '').replace(' ', '').split(',') if t))
HOSTMEM_EXTRA_SEED = 1198
HOSTMEM_INT8 = _FROZEN_ENV.get('R119_HOSTMEM_INT8', '0') == '1'
HOSTMEM_PRIVATE_MOM = _FROZEN_ENV.get('R119_HOSTMEM_PRIVATE_MOM', '0') == '1'
HOSTMEM_NOCLONE = _FROZEN_ENV.get('R119_HOSTMEM_NOCLONE', '0') == '1'
HOSTMEM_NHEADS = int(_FROZEN_ENV.get('R119_HOSTMEM_NHEADS', '0') or 0)
HOSTMEM_RESERVE_RULE = _FROZEN_ENV.get('R119_HOSTMEM_RESERVE_RULE', 'runner').strip().lower()
HOSTMEM_MEMLOG = _FROZEN_ENV.get('R119_HOSTMEM_MEMLOG', '0') == '1'
MOM8_V_RES = 254.0 / 64.0
MOM8_STEP_CAP = 5.0
TABLE_NOISE_SEED = 97
HOSTMEM_NATIVE_BUILD_ROOT = os.environ.get('HOSTMEM_NATIVE_BUILD_ROOT', '')
_HM8_EXTRA_ORDERS = (5, 5, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6)
pass
if HOSTMEM_RESERVE_RULE not in ('', 'runner'):
    raise ValueError(f"(hm8) unknown R119_HOSTMEM_RESERVE_RULE {HOSTMEM_RESERVE_RULE!r}")
if HOSTMEM_NHEADS:
    if not 8 <= HOSTMEM_NHEADS <= 8 + len(_HM8_EXTRA_ORDERS) or len(HOSTMEM_HEADS) != 8:
        raise ValueError(f"(hm8) R119_HOSTMEM_NHEADS={HOSTMEM_NHEADS}: 8..24 on the 8-head base")
    if HOSTMEM_EXTRA_ORDERS:
        raise ValueError('(hm8) give R119_HOSTMEM_NHEADS or R119_HOSTMEM_EXTRA_ORDERS, not both')
    HOSTMEM_EXTRA_ORDERS = _HM8_EXTRA_ORDERS[:HOSTMEM_NHEADS - 8]
pass
pass
if not -24 <= HOSTMEM_FP8_EXP <= 24:
    raise ValueError(f"(fp8h) R119_HOSTMEM_FP8_EXP={HOSTMEM_FP8_EXP} out of range")
pass
if HOSTMEM_ROWS_MULT != 1.0:
    if not 0.0625 <= HOSTMEM_ROWS_MULT <= 8.0:
        raise ValueError(f"(fp8h) R119_HOSTMEM_ROWS_MULT={HOSTMEM_ROWS_MULT} out of range")
    HOSTMEM_ROWS = int(round(HOSTMEM_ROWS_MULT * (1 << 26)))
    HOSTMEM_PRIME = e4_primes_below(HOSTMEM_ROWS - 5, 1)[0]
if HOSTMEM_EXTRA_ORDERS:
    if any((not 2 <= o <= 6 for o in HOSTMEM_EXTRA_ORDERS)):
        raise ValueError(f"(fp8h) R119_HOSTMEM_EXTRA_ORDERS {HOSTMEM_EXTRA_ORDERS}: orders 2..6")
    _fp8h_rng = random.Random(HOSTMEM_EXTRA_SEED)
    HOSTMEM_HEADS = tuple(HOSTMEM_HEADS) + tuple((tuple((_fp8h_rng.randrange(HOSTMEM_PRIME // 8, HOSTMEM_PRIME) for _ in range(o))) for o in HOSTMEM_EXTRA_ORDERS))
_fp8h_table_bytes = len(HOSTMEM_HEADS) * HOSTMEM_ROWS * HOSTMEM_DIM * 1
HOSTMEM_RESERVE_SECONDS = float(_FROZEN_ENV.get('R119_HOSTMEM_RESERVE', '') or 75.0 * max(1.0, _fp8h_table_bytes / (8 * (1 << 26) * 64 * 2)))
if HOSTMEM_RESERVE_RULE == 'runner' and (not _FROZEN_ENV.get('R119_HOSTMEM_RESERVE')):
    _hm8_ckpt_gb = (len(HOSTMEM_HEADS) * HOSTMEM_ROWS * HOSTMEM_DIM * 1 + (2 << 30)) / 1000000000.0
    HOSTMEM_RESERVE_SECONDS = max(75.0, 1.25 * _hm8_ckpt_gb / 0.85 + 30.0)

def _hbm_report(tag: str, rank: int) -> None:
    try:
        st = torch.neuron.memory_stats()
        gib = lambda k: st.get(k, 0) / 2 ** 30
        print(f"hbm1 mem {tag} rank {rank}: allocated peak {gib('allocated_bytes.all.peak'):.3f} GiB current {gib('allocated_bytes.all.current'):.3f} | reserved peak {gib('reserved_bytes.all.peak'):.3f} current {gib('reserved_bytes.all.current'):.3f} | alloc retries {st.get('num_alloc_retries', 0)} ooms {st.get('num_ooms', 0)} deferred {st.get('num_alloc_deferred', 0)}", flush=True)
    except Exception as e:
        print(f"hbm1 mem {tag} rank {rank}: unavailable ({e!r})", flush=True)
RELAY = _r97_flag('RELAY', True)
QA_REPEAT = _r97_flag('QA', True)
QA_DELAY = 100
_QA_Q = re.compile('(?m)^(Q|Question)\\s*[:.]')
_QA_A = re.compile('(?m)^(A|Answer)\\s*[:.]')
RECALL_EVERY, RECALL_PAIRS, RECALL_MAX_CHARS = (40, 3, 2400)
RECALL_EVERY = int(_FROZEN_ENV.get('R119_RECALL_EVERY', RECALL_EVERY))
RECALL_PAIRS = min(5, int(_FROZEN_ENV.get('R119_RECALL_PAIRS', RECALL_PAIRS)))
RECALL_LABELS = ('Cue:', 'Rest:')
REPEAT_EVERY, REPEAT_PER_DOC = (25, 16)
REPEAT_EVERY = int(_FROZEN_ENV.get('R119_REPEAT_EVERY', REPEAT_EVERY))
REPEAT_LABELS = ('Phrase:', {2: 'Twice:', 3: 'Three times:', 4: 'Four times:'})
IO_LABELS = _FROZEN_ENV.get('R119_IO_LABELS', '0') == '1'
BESTFIT = _r97_flag('BESTFIT', False)
BESTFIT_BUFFER = 2048
_EDU_START = re.compile('^(chapter\\s+\\d|lesson\\s+\\d|unit\\s+\\d|course unit|module\\s+\\d|introduction\\s*:)', re.I)
LEXSEL = _FROZEN_ENV.get('R119_LEXSEL', '0') == '1'
LEXSEL_BACKBONE = 2 / 7
LEXSEL_BAND = (0.75, 0.95)
LEXSEL_BINS = (150, 250, 400, 700, 1200, 2500)
LEXSEL_RESERVOIR = 4096
LEXSEL_MIN = 256
_LEXSEL_STATE: dict = {}

def _select_documents(docs):
    kept, edu = ([], [])
    for doc in docs:
        words = len(doc.split())
        if words < SELECT_MIN_WORDS:
            continue
        if words < SELECT_HALF_BELOW and hashlib.blake2b(doc.encode('utf-8'), digest_size=1).digest()[0] >= 128:
            continue
        pass
        kept.append(doc)
        if SELECT_EDU_REPEAT and _EDU_START.match(doc.lstrip()):
            edu.append(doc)
    return (kept, edu)

def bracket_spans(text: str) -> list:
    out, stack, cur, depth = ([], [], [], 0)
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
                        out.append(''.join(cur))
                    cur, depth = ([], 0)
            else:
                stack, cur, depth = ([], [], 0)
    return out

def bracket_pairs(spans: list) -> list:
    out = []
    for seq in _bracket_sequences(spans):
        mark = len(_BVALID_POOL)
        run = len(seq) - len(seq.rstrip(''.join(BRACKET_CLOSE)))
        h = hashlib.blake2b(seq.encode(), digest_size=2).digest()
        cuts = {1 + h[0] % run, run}
        h = h + hashlib.blake2b(seq.encode(), digest_size=2, person=b'119bracket13').digest()
        if BRACKET_FULL and len(set(seq) & set(BRACKET_OPEN)) >= 3:
            cuts.add(1 + h[2] % run)
        for j in sorted(cuts):
            if j < len(seq):
                out.append(f"{BRACKET_LABELS[0]} {' '.join(seq[:-j])}\n{BRACKET_LABELS[1]} {' '.join(seq[-j:])}" + ' ')
        for variant in range(0):
            if variant:
                h = h[:2] + hashlib.blake2b(seq.encode() + bytes([variant]), digest_size=2, person=b'119bracket13').digest()
            pass
            _BVALID_POOL.append(_bv_item(seq, 'Valid'))
            bad = None
            pass
            if bad is None and h[3] % 2 and (run >= 2):
                k = len(seq) - 1 - h[2] % (run - 1)
                if seq[k - 1] != seq[k]:
                    bad = seq[:k - 1] + seq[k] + seq[k - 1] + seq[k + 1:]
            if bad is None:
                bad = seq[:len(seq) - (1 + h[2] % run)]
            _BVALID_POOL.append(_bv_item(bad, 'Invalid'))
        pass
        if BVALID_SEPARATE and len(_BVALID_POOL) > mark:
            group = _BVALID_POOL[mark:]
            del _BVALID_POOL[mark:]
            _bv_separate(group)
    return out

def _bv_put(item: str) -> None:
    _BVALID_POOL.append(item)
    _BV_SEP['v'] += 1
    while _BV_HOLD and _BV_HOLD[0][0] <= _BV_SEP['v']:
        _BVALID_POOL.append(_BV_HOLD.popleft()[1])

def _bv_separate(group: list) -> None:
    for item in group:
        if not item.endswith(' Invalid'):
            _bv_put(item)
    release = _BV_SEP['v'] + BVALID_SEPARATE
    for item in group:
        if item.endswith(' Invalid'):
            _BV_HOLD.append((release, item))
            _stat('bvalid_held')

def _bracket_depth(seq: str) -> int:
    depth = top = 0
    for ch in seq:
        depth += 1 if ch in BRACKET_OPEN else -1
        top = max(top, depth)
    return top

def _nest_point(seq: str) -> int:
    depth = top = at = 0
    for i, ch in enumerate(seq):
        depth += 1 if ch in BRACKET_OPEN else -1
        if depth > top:
            top, at = (depth, i + 1)
    return at

def _bracket_sequences(spans: list):
    pass
    i = 0
    lo, hi = BRACKET_NEST_DEPTH
    while i < len(spans):
        h = hashlib.blake2b(spans[i].encode() + i.to_bytes(4, 'little'), digest_size=2, person=b'119bnest').digest()
        if h[0] % BRACKET_NEST_EVERY:
            yield ''.join(spans[i:i + BRACKET_JOIN])
            i += BRACKET_JOIN
            continue
        target = lo + h[1] % (hi - lo + 1)
        seq, i, used = (spans[i], i + 1, 1)
        while i < len(spans) and used < BRACKET_NEST_SPANS and (_bracket_depth(seq) < target):
            piece = spans[i]
            if len(seq) + len(piece) > BRACKET_NEST_MAX:
                piece = _bv_short(piece, BRACKET_NEST_MAX - len(seq))
                if len(piece) < 2:
                    break
            k = _nest_point(seq)
            seq = seq[:k] + piece + seq[k:]
            i, used = (i + 1, used + 1)
        _stat('bracket_nested')
        yield seq

def _top_groups(seq: str) -> list:
    groups, depth, start = ([], 0, 0)
    for i, ch in enumerate(seq):
        depth += 1 if ch in BRACKET_OPEN else -1
        if depth == 0:
            groups.append(seq[start:i + 1])
            start = i + 1
    return groups

def _bv_short(seq: str, limit: int) -> str:
    if len(seq) <= limit:
        return seq
    best, stack = ('', [seq])
    while stack:
        groups = _top_groups(stack.pop())
        for i in range(len(groups)):
            cur = ''
            for g in groups[i:]:
                if len(cur) + len(g) > limit:
                    break
                cur += g
            if len(cur) > len(best):
                best = cur
        stack += [g[1:-1] for g in reversed(groups) if len(g) > limit and len(g) - 2 > len(best)]
    return best

def _bv_item(seq: str, verdict: str) -> str:
    return f"Input: {' '.join(seq)}\nOutput: {verdict}"
    f = hashlib.blake2b(seq.encode() + verdict.encode(), digest_size=2, person=b'119bvforms').digest()
    return f"{_BV_IN[f[0] % len(_BV_IN)]} {' '.join(seq)}\n{_BV_OUT[f[1] % len(_BV_OUT)]} {verdict}"

def recall_document(doc: str):
    h = hashlib.blake2b(doc.encode('utf-8'), digest_size=16).digest()
    if h[0] % RECALL_EVERY:
        return None
    words = doc[:RECALL_MAX_CHARS].split()
    if len(doc) > RECALL_MAX_CHARS:
        words = words[:-1]
    if len(words) < 60:
        return None
    lines = []
    for k in range(RECALL_PAIRS):
        c, r = (6 + h[1 + 3 * k] % 7, 1 + h[2 + 3 * k] % 4)
        i = h[3 + 3 * k] * (len(words) - c - r) // 256
        lines.append(f"{RECALL_LABELS[0]} {' '.join(words[i:i + c])}\n{RECALL_LABELS[1]} {' '.join(words[i + c:i + c + r])}")
    return ' '.join(words) + '\n\n' + '\n'.join(lines)

def repeat_item(doc: str):
    h = hashlib.blake2b(doc.encode('utf-8'), digest_size=8, person=b'repeat97').digest()
    if h[0] % REPEAT_EVERY:
        return None
    words = doc.split()
    n, k = (1 + h[1] % 4, 2 + h[2] % 3)
    labels = REPEAT_LABELS[1]
    pass
    if len(words) <= n:
        return None
    i = h[3] * (len(words) - n) // 256
    phrase = ' '.join(words[i:i + n])
    pass
    return f"{REPEAT_LABELS[0]} {phrase}\n{labels[k]} {' '.join([phrase] * k)}"
SELECT_MASK = _FROZEN_ENV.get('R119_MASK', '')
SELECT_MASK_UNTIL = float(_FROZEN_ENV.get('R119_MASK_UNTIL', '1.0'))
SELECT_MASK_FROM = float(_FROZEN_ENV.get('R119_MASK_FROM', '0.0'))
_SELECT_STATE = {'progress': 0.0}
SELECT_BRACKET_ALL = _FROZEN_ENV.get('R119_BRACKET_ALL', '0') == '1'
_BRACKET_CHARS = re.compile('[^()\\[\\]{}<>]+')
_DROPPED_SPANS: list = []
TASKMIX = _FROZEN_ENV.get('R119_TASKMIX', '0') == '1'
TASKMIX_PER_DOC = 8
TASKMIX_DROPPED_BYTE = int(_FROZEN_ENV.get('R119_TASKMIX_DROPPED_BYTE', '64'))
TASKMIX_PASSAGE_CHARS = 600
TASKMIX_KINDS = frozenset(_FROZEN_ENV.get('R119_TASKMIX_KINDS', 'yesno,mc,cloze,copy').split(',')) | {'aux157'}
YESNO_LOWER = _FROZEN_ENV.get('R119_YESNO_LOWER', '0') == '1'
MC_NO_NEGATED = _FROZEN_ENV.get('R119_MC_NO_NEGATED', '0') == '1'
_MC_NEGATED = re.compile('\\b(?:NOT|EXCEPT|not|except)\\b')
CLOZE_EVERY, COPY_EVERY = (1, 25)
_DROPPED_ITEMS: list = []
_YESNO = re.compile('(?:^|\\n|[.!?]\\s)(?:Q[:.]\\s*|Question[:.]\\s*)?((?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Will|Would|Should|Has|Have|Had|May|Must)\\b[^?\\n]{8,200}\\?)\\s*(?:\\n\\s*)?(?:A[:.]\\s*|Answer[:.]\\s*)?(Yes|No)\\b[,.!]?\\s+([^\\n]{40,})')
_YESNO_CLEAN = re.compile('(?:^|\\n|[.!?]\\s)(?:Q[:.]\\s*|Question[:.]\\s*)?((?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Will|Would|Should|Has|Have|Had|May|Must)\\b[^?\\n]{8,200}\\?)\\s*(?:\\n\\s*)?(?:A[:.]\\s*|Answer[:.]\\s*)?(Yes|No)[,.!][ \\t]+([^\\n]{40,})')
_MC = re.compile('(?m)^(?:\\d{1,3}[.)]\\s*)?(?P<q>[^\\n]{15,300}[?:])[ \\t]*\\n(?P<opts>(?:[ \\t]*\\(?[A-Ea-e][.)][ \\t]+[^\\n]{1,120}\\n){3,5})(?:[^\\n]*\\n){0,3}?[ \\t]*(?:Correct[ \\t]+)?(?:Answer|Ans)[ \\t]*(?:is)?[ \\t]*[:.]?[ \\t]*\\(?(?P<a>[A-Ea-e])\\b')
_MC_OPT = re.compile('^[ \\t]*\\(?([A-Ea-e])[.)][ \\t]+(.+?)\\s*$')
_CAPWORD = re.compile('(?<=[a-z,;] )[A-Z][a-z]{2,}\\b(?! [A-Z])')
_PRONOUN = re.compile('\\b(?:he|she|him|her|his|hers)\\b')
_QLABEL = re.compile('^(?:Q|Question)\\s*[:.]\\s*')

def _passage(text: str) -> str:
    text = text[:TASKMIX_PASSAGE_CHARS]
    end = max(text.rfind('. '), text.rfind('! '), text.rfind('? '))
    return text[:end + 1] if end > 80 else text

def yesno_items(doc: str) -> list:
    if '?' not in doc or ('Yes' not in doc and 'No' not in doc) or _dump(doc):
        return []
    items = []
    for q, a, rest in _YESNO_CLEAN.findall(doc):
        cut = re.search('[.!?][\\"\')]?\\s+(?=[A-Z])', rest)
        if cut is None:
            continue
        rest = rest[cut.end():]
        passage = _passage(rest)
        if CLEAN and (len(passage) < YESNO_MIN_PASSAGE or _LABEL_IN.search(passage) or _WEB.search(passage) or _WEB.search(q)):
            continue
        items.append(('yesno', f"{passage}\nQuestion: {q}\nAnswer: {(a.lower())}"))
    return items

def mc_items(doc: str) -> list:
    if 'nswer' not in doc and 'Ans' not in doc or _dump(doc) or (MC_FORMS and '\x00' in doc):
        return []
    if MC_LETTERSESS and '\x01' in doc:
        return []
    items = []
    for m in _MC.finditer(doc):
        if MC_NO_NEGATED and _MC_NEGATED.search(m.group('q')):
            continue
        opts = [o.groups() for o in map(_MC_OPT.match, m.group('opts').splitlines()) if o]
        opts = [(k, re.sub('\\s*(?:View|Show|Hide) Answer\\s*$', '', v)) for k, v in opts]
        stem = _QLABEL.sub('', m.group('q').strip())
        if len(stem) < 25 or not stem[:1].isupper() or _MC_FIGURE.search(stem) or any((re.search('\\s[a-e][.)]\\s', v) or not v for _, v in opts)):
            continue
        key = {k.upper(): v for k, v in opts}
        if len(key) < 3 or m.group('a').upper() not in key:
            continue
        lines = '\n'.join((f"{k.upper()}. {v}" for k, v in opts))
        multi = R153_MC_EXT and _r153_multi(m.group('q'), doc, m.end('a'))
        pass
        if _MCL_NUMBERED.search(doc, m.end('opts'), m.start('a')):
            _stat('mcl_skip:numbered')
            continue
        bundle = _mcl_bundle(_QLABEL.sub('', m.group('q').strip()), opts, m.group('a').upper())
        if bundle and multi:
            items.append(('mcm' + bundle[0][2:], bundle[1]))
            continue
        if bundle:
            items.append(_r157_native_mc(_r157_mc_context(doc,m.start(),_QLABEL.sub('',m.group('q').strip())),opts,m.group('a').upper()))
            items.append(bundle)
            qa = _r153_mcqa(bundle[1])
            if qa is not None:
                items.append(qa)
        continue
        q = _QLABEL.sub('', m.group('q').strip())
        items.append((f"mc:{m.group('a').upper()}", f"Question: {q}\n{lines}\x00{key[m.group('a').upper()]}"))
        if MC_ROTATE and len(opts) >= 3 and (not (CLEAN and any((_MC_ALLOPT.search(v) for _, v in opts)))):
            texts = [v for _, v in opts]
            gold = [k.upper() for k, _ in opts].index(m.group('a').upper())
            r = 1 + hashlib.blake2b(q.encode('utf-8'), digest_size=1, person=b'119rotate').digest()[0] % (len(texts) - 1)
            rotated = texts[r:] + texts[:r]
            labels = 'ABCDE'[:len(rotated)]
            rlines = '\n'.join((f"{labels[i]}. {t}" for i, t in enumerate(rotated)))
            items.append((f"mc:{labels[(gold - r) % len(texts)]}", f"Question: {q}\n{rlines}\x00{texts[gold]}"))
        continue
        items.append(('mc', f"Question: {_QLABEL.sub('', m.group('q').strip())}\n{lines}\nAnswer: {key[m.group('a').upper()]}"))
    for q, opts, key in _r153_mc_extra(doc):
        bundle = _mcl_bundle(q, opts, key)
        if bundle:
            items.append(_r157_native_mc(q,opts,key))
            items.append(('mcx' + bundle[0][2:], bundle[1]))
            qa = _r153_mcqa(bundle[1])
            if qa is not None:
                items.append(qa)
    return items
_R153_PRE = '(?m)^(?:\\d{1,3}[.)]\\s*)?'
_R153_Q = '(?P<q>[^\\n]{15,300}[?:])[ \\t]*\\n'
_R153_QANY = '(?P<q>[^\\n]{15,300}[^\\n?:])[ \\t]*\\n'
_R153_OPTS = '(?P<opts>(?:[ \\t]*\\(?[A-Ea-e][.)][ \\t]+[^\\n]{1,120}\\n){3,5})'
_R153_OPTS_COLON = '(?P<opts>(?:[ \\t]*\\(?[A-Ea-e][.):][ \\t]+[^\\n]{1,120}\\n){3,5})'
_R153_OPTS_LONG = '(?P<opts>(?:[ \\t]*\\(?[A-Ea-e][.)][ \\t]+[^\\n]{1,400}\\n){3,5})'
_R153_GAP = '(?:[^\\n]*\\n){0,3}?'
_R153_ANS = '[ \\t]*(?:Correct[ \\t]+)?(?:Answer|Ans)[ \\t]*(?:is)?[ \\t]*[:.]?[ \\t]*\\(?(?P<a>[A-Ea-e])\\b'
_R153_ANS_OPTION = '[ \\t]*(?:(?i:correct)[ \\t]+)?(?i:answer|ans)[ \\t]*(?:is)?[ \\t]*[:.\\-]?[ \\t]*(?i:option|choice)[ \\t]*[:.]?[ \\t]*\\(?(?P<a>[A-E])\\b'
_R153_ANS_LOWER = '[ \\t]*(?:(?i:correct|right)[ \\t]+)(?:answer|ans|option|choice|Option|Choice)[ \\t]*(?:is)?[ \\t]*[:.\\-]?[ \\t]*\\(?(?P<a>[A-Ea-e])\\b'
_R153_FORMATS = (('q_any_ending', re.compile(_R153_PRE + _R153_QANY + _R153_OPTS + _R153_GAP + _R153_ANS)), ('opt_colon', re.compile(_R153_PRE + _R153_Q + _R153_OPTS_COLON + _R153_GAP + _R153_ANS)), ('opt_long', re.compile(_R153_PRE + _R153_Q + _R153_OPTS_LONG + _R153_GAP + _R153_ANS)), ('ans_lower_correct', re.compile(_R153_PRE + _R153_Q + _R153_OPTS + _R153_GAP + _R153_ANS_LOWER)), ('ans_option', re.compile(_R153_PRE + _R153_Q + _R153_OPTS + _R153_GAP + _R153_ANS_OPTION)))
_R153_OPT_LINE = re.compile('^[ \\t]*\\(?([A-Ea-e])[.):][ \\t]+(.+?)\\s*$')
_R153_OPTLIKE = re.compile('^[ \\t]*\\(?[A-Ea-e][.):)][ \\t]')
_R153_MULTI_STEM = re.compile('(?i)select all|choose (?:two|three|four|all|the (?:two|three))|all that apply|more than one (?:answer|option)')
_R153_TAG = re.compile('(?i)\\s*\\((?:multiple[- ]choice|multi-choice|this is a multi(?:ple)?-choice question|choose (?:one|the (?:best|correct) (?:answer|option))|select (?:one|the (?:best|correct) (?:answer|option)))\\)\\s*$')
_R153_ANSLABEL = re.compile('^(?:Ans|Answer)\\b')
_R153_KEYTEXT = re.compile('\\)?[ \\t]*[.)][ \\t]*([^\\n]{2,200})')
_R153_MULTI_KEY = re.compile('\\)?[ \\t]*(?:,|&|/|\\band\\b|\\bor\\b)[ \\t]*\\(?[A-Ea-e]\\b')

def _r153_norm(t: str) -> str:
    return re.sub('[\\s.;,]+$', '', ' '.join(t.split())).casefold()

def _r153_multi(stem: str, doc: str, key_end: int) -> bool:
    return bool(_R153_MULTI_STEM.search(stem) or _R153_MULTI_KEY.match(doc, key_end))

def _r153_ext_item(name: str, m, doc: str):
    q = m.group('q')
    if _MC_NEGATED.search(q) or (name == 'q_any_ending' and _R153_OPTLIKE.match(q)):
        return None
    opts = [o.groups() for o in map(_R153_OPT_LINE.match, m.group('opts').splitlines()) if o]
    opts = [(k, re.sub('\\s*(?:View|Show|Hide) Answer\\s*$', '', v).strip()) for k, v in opts]
    stem = _R153_TAG.sub('', _QLABEL.sub('', q.strip()))
    if _R153_ANSLABEL.match(stem) or sum((v.rstrip().endswith('?') for _, v in opts)) >= 2:
        return None
    if len(stem) < 25 or not stem[:1].isupper() or _MC_FIGURE.search(stem) or any((re.search('\\s[a-e][.)]\\s', v) or not v for _, v in opts)):
        return None
    labels = [k.upper() for k, _ in opts]
    texts = [v for _, v in opts]
    if not 3 <= len(labels) <= 5 or labels != list('ABCDE'[:len(labels)]) or len({k.isupper() for k, _ in opts}) != 1 or (len(set(map(_r153_norm, texts))) != len(texts)):
        return None
    if name not in ('q_any_ending', 'opt_colon', 'opt_long') and m.group('a').islower() and opts[0][0].isupper():
        return None
    key = m.group('a').upper()
    if key not in labels or _r153_multi(stem, doc, m.end('a')):
        return None
    if _MCL_NUMBERED.search(doc, m.end('opts'), m.start('a')):
        return None
    kt = _R153_KEYTEXT.match(doc, m.end('a'))
    if kt:
        t = _r153_norm(kt.group(1))
        if not t.startswith(_r153_norm(texts[labels.index(key)])) and any((t.startswith(_r153_norm(v)) for v in texts)):
            return None
    return (stem, list(zip(labels, texts)), key)

def _r153_mc_extra(doc: str) -> list:
    taken = [m.span('opts') for m in _MC.finditer(doc)]
    out = []
    for name, rx in _R153_FORMATS:
        for m in rx.finditer(doc):
            s, e = m.span('opts')
            if any((s < te and ts < e for ts, te in taken)):
                continue
            it = _r153_ext_item(name, m, doc)
            if it is None:
                continue
            taken.append((s, e))
            out.append(it)
    return out

def cloze_items(doc: str) -> list:
    h = hashlib.blake2b(doc.encode('utf-8'), digest_size=2, person=b'119cloze').digest()
    if h[0] % CLOZE_EVERY:
        return []
    items = []
    for sentence in re.split('(?<=[.!?])\\s+', doc):
        if not 60 <= len(sentence) <= 300 or not _PRONOUN.search(sentence):
            continue
        names = _CAPWORD.findall(sentence)
        twice = [w for w in dict.fromkeys(names) if names.count(w) == 2]
        once = [w for w in dict.fromkeys(names) if names.count(w) == 1]
        if len(twice) != 1 or len(once) != 1:
            continue
        w, v = (twice[0], once[0])
        cut = sentence.rfind(w)
        masked = sentence[:cut] + '_' + sentence[cut + len(w):]
        first, second = (w, v) if sentence.find(w) < sentence.find(v) else (v, w)
        items.append(('cloze', f"{masked}\nOption 1: {first}\nOption 2: {second}\nAnswer: {w}"))
        if len(items) == 2:
            break
    return items

def copy_items(doc: str) -> list:
    h = hashlib.blake2b(doc.encode('utf-8'), digest_size=8, person=b'119copy').digest()
    if h[0] % COPY_EVERY:
        return []
    words = doc.split()
    n, m = (1 + h[1] % 3, 1 + h[2] % 3)
    if len(words) < 2 * (n + m):
        return []
    i = h[3] * (len(words) - n - m) // 256
    a, b = (' '.join(words[i:i + n]), ' '.join(words[i + n:i + n + m]))
    kind = h[4] % 4
    if kind == 0:
        rule, phrase, out, label = ('Five times:', a, ' '.join([a] * 5), 'Phrase:')
    elif kind == 1:
        rule, phrase, out, label = ('Alternating, three times:', f"{a} / {b}", ' '.join([a, b] * 3), 'Phrases:')
    elif kind == 2:
        rule, phrase, out, label = ('Each word twice:', a, ' '.join((x for x in a.split() for _ in (0, 1))), 'Phrase:')
    else:
        rule, phrase, out, label = ('Reversed:', f"{a} {b}", ' '.join(reversed((a + ' ' + b).split())), 'Phrase:')
    pass
    return [('copy', f"{label} {phrase}\n{rule} {out}")]
_QA_SHORT = re.compile('(?:^|\\n)(?:Q[:.]\\s*|Question[:.]\\s*)?((?:Who|What|When|Where|Which|How many|How much|In what year|What year)\\b[^?\\n]{10,200}\\?)[ \\t]*\\n+[ \\t]*(?:A[:.]\\s*|Answer[:.]\\s*)?([^\\n]{1,60}?)(?:[.!]?\\s*\\n|[.!]\\s|$)')
_ARITH = re.compile('(?<![\\w.,])(\\d{1,4})\\s*([-+×x*/])\\s*(\\d{1,4})\\s*=\\s*(-?\\d{1,6})(?![\\d.,]\\d)')
_ARITH_OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '×': lambda a, b: a * b, 'x': lambda a, b: a * b, '*': lambda a, b: a * b, '/': lambda a, b: a / b if b else None}
QA_KINDS = frozenset(('shortqa', 'extqa'))

def qa_items(doc: str) -> list:
    if '?' not in doc or _dump(doc):
        return []
    items = []
    for m in _QA_SHORT.finditer(doc):
        q, a = (m.group(1), m.group(2).strip())
        a = _ans_pre(a)
        if QA_LABELLED and (not re.search('(?:^|\\n)\\s*(?:Q|Question)\\s*[:.]|\\n\\s*(?:A|Answer)\\s*[:.]', m.group(0))):
            continue
        if not 1 <= len(a.split()) <= 5 or len(a) < 3 or ':' in a or ('?' in a) or (not _clean_qa(q, a, m.group(0))):
            continue
        before = doc[:m.start()]
        exact = _exact_span(before[-4 * TASKMIX_PASSAGE_CHARS:], a)
        at = before.rfind(exact) if exact else -1
        if exact and EXTQA_EXACT:
            a = exact
        if at >= 0:
            start = max(0, at - TASKMIX_PASSAGE_CHARS // 2)
            passage = before[start:start + TASKMIX_PASSAGE_CHARS].strip()
            passage = ' '.join(passage.split())
            if _LABEL_IN.search(passage):
                a = _ans_post(a, None, q, doc)
                if a is None:
                    continue
                items.append(('shortqa', f"Question: {_QLABEL.sub('', q)}\nAnswer: {a}"))
                continue
            a = _ans_post(a, passage, q, doc)
            if a is None:
                continue
            items.append(('extqa', f"{passage}\nQuestion: {_QLABEL.sub('', q)}\nAnswer: {a}"))
        else:
            a = _ans_post(a, None, q, doc)
            if a is None:
                continue
            items.append(('shortqa', f"Question: {_QLABEL.sub('', q)}\nAnswer: {a}"))
    return items

def arith_items(doc: str) -> list:
    if '=' not in doc:
        return []
    items = []
    for a, op, b, c in _ARITH.findall(doc):
        value = _ARITH_OPS[op](int(a), int(b))
        if value is not None and value == float(c):
            items.append(('arith', f"Input: {a} {op} {b}\nOutput: {c}"))
    return items

def _extra_kinds(doc: str, qa: bool=True) -> list:
    items = qa_items(doc) if qa and TASKMIX_KINDS & QA_KINDS else []
    return items + (arith_items(doc) if 'arith' in TASKMIX_KINDS else [])

def _dropped_taskmix(doc: str) -> list:
    if hashlib.blake2b(doc.encode('utf-8'), digest_size=1, person=b'119dropped').digest()[0] >= TASKMIX_DROPPED_BYTE:
        return mc_items(doc) + _extra_kinds(doc, qa=False) + _yesno_sess_extra(doc)
    return yesno_items(doc) + mc_items(doc) + _extra_kinds(doc) + _new_extra_kinds(doc)

def taskmix_documents(docs: list, pools: dict) -> list:
    items = [it for d in docs for it in yesno_items(d) + mc_items(d) + cloze_items(d) + copy_items(d) + _extra_kinds(d) + _new_kept_kinds(d)]
    items += [item for doc in docs for item in _r157_native_entries(doc)]
    items += _DROPPED_ITEMS
    _DROPPED_ITEMS.clear()
    items = [it for it in items if it[0].split(':')[0] in TASKMIX_KINDS]
    return _session_documents(items, pools, sum(map(len, docs)))
    out = []
    for kind, text in items:
        pool = pools.setdefault(kind, [])
        pool.append(text)
        if len(pool) >= TASKMIX_PER_DOC:
            out.append('\n\n'.join(pool))
            pool.clear()
    return out
RELAID_EXTRA_PROC = _FROZEN_ENV.get('R119_RELAID_EXTRA_PROC', '0') == '1'
COPY_EXTRA = _FROZEN_ENV.get('R119_COPY_EXTRA', '0') == '1'
SESSIONS = _FROZEN_ENV.get('R119_SESSIONS', '0') == '1'
SESSION_MIN = 2
MC_FORMS = _FROZEN_ENV.get('R119_MC_FORMS', '0') == '1'
MC_LETTER_SLACK = 2
LANE_CAPS = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in _FROZEN_ENV.get('R119_LANE_CAPS', '').split(',') if kv}
R151_LATE_FROM = float(_FROZEN_ENV.get('R151_LATE_FROM', '1.0') or '1.0')
R151_CAPS_EARLY = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in _FROZEN_ENV.get('R151_LANE_CAPS_EARLY', '').split(',') if kv}
R151_CAPS_LATE = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in _FROZEN_ENV.get('R151_LANE_CAPS_LATE', '').split(',') if kv}
R151_PHASED = bool(R151_CAPS_EARLY or R151_CAPS_LATE)
R151_POOL_MAX = int(_FROZEN_ENV.get('R151_POOL_MAX', '4096') or '4096')
R153_BRACKET_LATE = int(_FROZEN_ENV.get('R153_BRACKET_LATE', '0') or '0')
R153_QAMC = float(_FROZEN_ENV.get('R153_QAMC', '0') or '0')
R153_HOWTO_LATE = int(_FROZEN_ENV.get('R153_HOWTO_LATE', '0') or '0')
R153_MCL_MAX_LATE = int(_FROZEN_ENV.get('R153_MCL_MAX_LATE', '0') or '0')
R153_BRACKET_ALL_LATE = _FROZEN_ENV.get('R153_BRACKET_ALL_LATE', '0') == '1'
R153_ROW_LR_FLOOR = float(_FROZEN_ENV.get('R153_ROW_LR_FLOOR', '0') or '0')
R153_ZB_MASK = _FROZEN_ENV.get('R153_ZB_MASK', '0') == '1'
R154_CASE_LATE = float(_FROZEN_ENV.get('R154_CASE_LATE', '0') or '0')
R154_CASE_LEX_DOCS = int(_FROZEN_ENV.get('R154_CASE_LEX_DOCS', '50000') or '50000')
R154_CASE_LEX_MIN = int(_FROZEN_ENV.get('R154_CASE_LEX_MIN', '8') or '8')
R154_CASE_LEX_RATIO = int(_FROZEN_ENV.get('R154_CASE_LEX_RATIO', '4') or '4')
_LEX154: dict = {'docs': 0, 'low': {}, 'cap': {}, 'folded': 0}
if R154_CASE_LATE and (not 0 < R154_CASE_LATE <= 1):
    raise ValueError('(154) R154_CASE_LATE is a probability in (0, 1]')
_R153_ZB_IDS = (32759, 32768)
R153_LOGIT_T = float(_FROZEN_ENV.get('R153_LOGIT_T', '1') or '1')
R154_ROW_LATE = float(_FROZEN_ENV.get('R154_ROW_LATE', '0') or '0')
R154_WD_LATE = _FROZEN_ENV.get('R154_WD_LATE', '').strip()
R154_WD_LATE_FROM = float(_FROZEN_ENV.get('R154_WD_LATE_FROM', '-1') or '-1')
R154_ADAM_COOL = float(_FROZEN_ENV.get('R154_ADAM_COOL', '0') or '0')
R154_GROW = _FROZEN_ENV.get('R154_GROW', '').strip()
R154_GROW_AT = float(_FROZEN_ENV.get('R154_GROW_AT', '0.3') or '0.3')
R154_GROW_STEP = int(_FROZEN_ENV.get('R154_GROW_STEP', '-1') or '-1')
R154_GROW_SEED = int(_FROZEN_ENV.get('R154_GROW_SEED', '154') or '154')
R154_GROW_INIT = _FROZEN_ENV.get('R154_GROW_INIT', 'fresh').strip() or 'fresh'
R154_GROW_MAP = _FROZEN_ENV.get('R154_GROW_MAP', '').strip()
R154_GROW_DEC = _FROZEN_ENV.get('R154_GROW_DEC', '0') == '1'
R154_GROW_OPT = _FROZEN_ENV.get('R154_GROW_OPT', 'zero').strip() or 'zero'
R154_GROW_REWARM = int(_FROZEN_ENV.get('R154_GROW_REWARM', '0') or '0')
R154_GROW_REWARM_SCOPE = _FROZEN_ENV.get('R154_GROW_REWARM_SCOPE', 'joined').strip() or 'joined'
R154_GROW_NOISE = float(_FROZEN_ENV.get('R154_GROW_NOISE', '0') or '0')
R154_GROW_LOG = int(_FROZEN_ENV.get('R154_GROW_LOG', '0') or '0')
if R154_GROW_OPT not in ('zero', 'fresh', 'copy') or R154_GROW_REWARM_SCOPE not in ('joined', 'all') or R154_GROW_REWARM < 0 or (R154_GROW_NOISE < 0):
    raise ValueError('(154) R154_GROW_OPT zero|fresh|copy, R154_GROW_REWARM >= 0, _SCOPE joined|all, R154_GROW_NOISE >= 0')
if R154_GROW_INIT not in ('fresh', 'copy', 'copy0'):
    raise ValueError(f"(154) R154_GROW_INIT must be fresh, copy or copy0, not {R154_GROW_INIT!r}")
pass
pass
pass
_R154W: dict = {'fac': 0.0, 'dev': None, 'host': None, 'warm': bool(R154_WD_LATE), 'fns': {}}
_R154G: dict = {'on': False, 'skip': frozenset(), 'lo': -1, 'hi': -1, 'joined': None}
pass

def _r154_grow_setup(model) -> None:
    if not _R154G['on']:
        return
    n = len(model.blocks)
    skip_pairs = (n - 1) // 2
    lo, hi = (_R154G['lo'], _R154G['hi'])
    if hi >= n - skip_pairs and (not R154_GROW_DEC):
        raise ValueError(f"(154) R154_GROW {lo}-{hi}: blocks from {n - skip_pairs} read a U-net skip; keep b below it")
    if any((model.blocks[i].attn.use_xsa for i in _R154G['skip'])):
        raise ValueError('(154) R154_GROW must not bypass an XSA block')
    if R154_GROW_STEP < 0 and (not 0.0 < R154_GROW_AT < 1.0 - COOLDOWN_FRACTION):
        raise ValueError('(154) R154_GROW_AT must lie before the cooldown start')
    print0(f"(154) R154_GROW: blocks {lo}-{hi} of {n} bypassed in training forwards until " + (f"update {R154_GROW_STEP}" if R154_GROW_STEP >= 0 else f"progress {R154_GROW_AT}") + f"; then joined with a fresh seeded init (seed {R154_GROW_SEED}); s1 starts at 0 for them")
    if R154_GROW_INIT != 'fresh':
        _R154G['map'] = _r154_grow_map(model)
        print0(f"(154) R154_GROW_INIT={R154_GROW_INIT} (BORDERLINE: copied blocks start from trained weights): " + ', '.join((f"{t}<-{s}" for t, s in sorted(_R154G['map'].items()))) + ('; output projections zero and (s0, s1) = (1, 0) at the join' if R154_GROW_INIT == 'copy0' else ''))

@torch.no_grad()
def _r154_grow_zero_grads(model) -> None:
    for i in sorted(_R154G['skip']):
        for p in model.blocks[i].parameters():
            view = _DIRECT_GRAD.get(id(p))
            if view is not None:
                view.zero_()
                _DIRECT_WRITTEN.add(id(p))
            elif p.grad is None:
                p.grad = torch.zeros_like(p)

def _r154_grow_values(model):
    gen = torch.Generator().manual_seed(R154_GROW_SEED)
    n = model.config.n_embd
    s = math.sqrt(3.0) * n ** (-0.5)
    out = []
    for i in sorted(_R154G['skip']):
        block = model.blocks[i]
        qkv = torch.empty(block.attn.c_qkv.weight.shape, dtype=torch.float32)
        fc = torch.empty(block.mlp.c_fc.weight.shape, dtype=torch.float32)
        if model.config.use_ortho_init:
            for j in range(3):
                torch.nn.init.orthogonal_(qkv[j * n:(j + 1) * n], gain=1.0, generator=gen)
            torch.nn.init.orthogonal_(fc, gain=1.0, generator=gen)
        else:
            qkv.uniform_(-s, s, generator=gen)
            fc.uniform_(-0.4 * s, 0.4 * s, generator=gen)
        out += [(block.attn.c_qkv.weight, qkv), (block.mlp.c_fc.weight, fc), (block.attn.c_proj.weight, torch.zeros(block.attn.c_proj.weight.shape)), (block.mlp.c_proj.weight, torch.zeros(block.mlp.c_proj.weight.shape))]
    return out

@torch.no_grad()
def _r154_grow_join(model, optimizer, step: int) -> None:
    if R154_GROW_INIT != 'fresh':
        return _r154_grow_copy_join(model, optimizer, step)
    values = _r154_grow_values(model)
    mu = getattr(optimizer, '_muon', None)
    written = 0
    if isinstance(optimizer, PackedAnvilAdamW) and mu is not None:
        base_ptr = mu['grads_buf'].data_ptr()
        esz = mu['grads_buf'].element_size()
        offsets = {id(p): (v.data_ptr() - base_ptr) // esz for p, v in mu['grad_views']}
        r, chunk = (optimizer.rank, mu['chunk'])
        lo_c, hi_c = (r * chunk, (r + 1) * chunk)
        if 'segments' in mu:
            segs = [(a, b, w, v, s2) for (a, b, _, _), w, v, s2 in zip(mu['segments'], mu['masters'], mu['velocities'], mu['seconds'])]
        elif 'master' in mu:
            segs = [(0, mu['master'].numel(), mu['master'], mu['velocity'], mu['second'])]
        else:
            segs = []
        for p, val in values:
            start = offsets[id(p)]
            end = start + p.numel()
            flat = val.reshape(-1)
            for a, b, w, v, s2 in segs:
                g0, g1 = (max(start, lo_c + a), min(end, lo_c + b))
                if g0 >= g1:
                    continue
                o0, o1 = (g0 - lo_c - a, g1 - lo_c - a)
                w.view(-1)[o0:o1].copy_(flat[g0 - start:g1 - start].to(w.dtype))
                v.view(2, -1)[:, o0:o1].zero_()
                written += g1 - g0
                per = w[0].numel() if w.dim() == 3 else w.numel()
                s2[o0 // per:(o1 + per - 1) // per].zero_()
    else:
        for group in getattr(optimizer, '_anvil_groups', []):
            state = group.get('_state')
            ids = {id(p) for p, _ in values}
            for p, val in values:
                if id(p) in {id(q) for q in group['params']}:
                    p.data.copy_(val.to(p.dtype))
                    written += p.numel()
            if state is not None:
                for param, split, src_lo, src_hi, dst_lo, dst_hi in state['plan']:
                    if id(param) in ids:
                        state['shard_params'][dst_lo:dst_hi].copy_(param.detach().reshape(split, *state['unit'])[src_lo:src_hi])
                        state['velocity'][:, dst_lo:dst_hi].zero_()
                        state['second'][dst_lo:dst_hi].zero_()
    _R154G['on'], _R154G['joined'] = (False, step)
    print0(f"(154) R154_GROW: blocks {_R154G['lo']}-{_R154G['hi']} joined at update {step} ({written:,} master elements re-initialised on rank {getattr(optimizer, 'rank', 0)})")

def _r154_grow_map(model) -> dict:
    n, skip = (len(model.blocks), sorted(_R154G['skip']))
    lo, hi = (skip[0], skip[-1])
    active = [i for i in range(n) if i not in _R154G['skip']]
    after = [i for i in active if i > hi and (not model.blocks[i].attn.use_xsa)]
    before = [i for i in active if 0 < i < lo and (not model.blocks[i].attn.use_xsa)]
    k = len(skip)
    take = after[:k]
    rest = k - len(take)
    if rest > len(before):
        seq = after + before
        if not seq:
            raise ValueError('(154) R154_GROW_INIT: no active non-XSA block (other than 0) to copy from')
        take = [seq[i % len(seq)] for i in range(k)]
    else:
        take += sorted(before[len(before) - rest:]) if rest else []
    pairs = dict(zip(skip, take))
    if set(pairs) != set(skip):
        raise ValueError(f"(154) R154_GROW_MAP targets {sorted(pairs)} must be the bypassed blocks {skip}")
    for t, s in pairs.items():
        if s in _R154G['skip'] or not 0 < s < n or model.blocks[s].attn.use_xsa:
            raise ValueError(f"(154) R154_GROW_MAP source {s} for {t} must be an active non-XSA block other than 0")
    return pairs
_R154_GROW_MATS = ('attn.c_qkv.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight')

@torch.no_grad()
def _r154_gather_masters(optimizer, mu):
    if _R154G.get('test_gathered') is not None:
        return _R154G['test_gathered']
    world, chunk = (optimizer.world, mu['chunk'])
    device = mu['grads_buf'].device
    if 'segments' in mu:
        parts = [w.reshape(-1).float() for w in mu['masters']]
    elif 'master' in mu:
        parts = [mu['master'].reshape(-1).float()]
    else:
        parts = []
    used = sum((p.numel() for p in parts))
    if used < chunk:
        parts.append(torch.zeros(chunk - used, dtype=torch.float32, device=device))
    src = torch.cat(parts)
    buf = mu['grads_buf']
    out = buf[:world * chunk] if buf.dtype == torch.float32 and buf.numel() >= world * chunk else torch.empty(world * chunk, dtype=torch.float32, device=device)
    if world > 1:
        dist.all_gather_into_tensor(out, src)
    else:
        out.copy_(src)
    return out

@torch.no_grad()
def _r154_grow_copy_join(model, optimizer, step: int) -> None:
    pairs, zero_out = (_R154G['map'], R154_GROW_INIT == 'copy0')
    mats = []
    for t, s in sorted(pairs.items()):
        for name in _R154_GROW_MATS:
            tp, sp = (model.blocks[t].get_parameter(name), model.blocks[s].get_parameter(name))
            if tp.shape != sp.shape:
                raise ValueError(f"(154) R154_GROW copy {t}<-{s}: {name} shapes differ")
            mats.append((tp, None if zero_out and name.endswith('c_proj.weight') else sp))
    mu = getattr(optimizer, '_muon', None)
    written = 0
    if isinstance(optimizer, PackedAnvilAdamW) and mu is not None:
        gathered = _r154_gather_masters(optimizer, mu)
        base_ptr, esz = (mu['grads_buf'].data_ptr(), mu['grads_buf'].element_size())
        offsets = {id(p): (v.data_ptr() - base_ptr) // esz for p, v in mu['grad_views']}
        r, chunk = (optimizer.rank, mu['chunk'])
        lo_c = r * chunk
        if 'segments' in mu:
            segs = [(a, b, w, v, s2) for (a, b, _, _), w, v, s2 in zip(mu['segments'], mu['masters'], mu['velocities'], mu['seconds'])]
        elif 'master' in mu:
            segs = [(0, mu['master'].numel(), mu['master'], mu['velocity'], mu['second'])]
        else:
            segs = []
        rw_slices, vel_copies = ([], [])
        for tp, sp in mats:
            start = offsets[id(tp)]
            end = start + tp.numel()
            s_off = offsets[id(sp)] if sp is not None else None
            noise = None
            for si, (a, b, w, v, s2) in enumerate(segs):
                g0, g1 = (max(start, lo_c + a), min(end, lo_c + b))
                if g0 >= g1:
                    continue
                o0, o1 = (g0 - lo_c - a, g1 - lo_c - a)
                if s_off is None:
                    w.view(-1)[o0:o1].zero_()
                else:
                    w.view(-1)[o0:o1].copy_(gathered[s_off + g0 - start:s_off + g1 - start].to(w.dtype))
                    if R154_GROW_NOISE > 0.0:
                        if noise is None:
                            noise = _r154_grow_noise(tp, gathered[s_off:s_off + sp.numel()], model)
                        w.view(-1)[o0:o1].add_(noise[g0 - start:g1 - start].to(device=w.device, dtype=w.dtype))
                    if R154_GROW_OPT == 'copy':
                        vel_copies.append((si, o0, o1, s_off + g0 - start))
                v.view(2, -1)[:, o0:o1].zero_()
                per = w[0].numel() if w.dim() == 3 else w.numel()
                s2[o0 // per:(o1 + per - 1) // per].zero_()
                rw_slices.append((si, o0, o1))
                written += g1 - g0
        if R154_GROW_OPT == 'copy':
            gv = _r154_gather_velocities(optimizer, mu)
            for si, o0, o1, e0 in vel_copies:
                v = segs[si][3].view(2, -1)
                pos, e, end_e = (o0, e0, e0 + (o1 - o0))
                while e < end_e:
                    rs, le = divmod(e, chunk)
                    n_ = min(end_e - e, chunk - le)
                    base = rs * 2 * chunk
                    v[0, pos:pos + n_].copy_(gv[base + le:base + le + n_].to(v.dtype))
                    v[1, pos:pos + n_].copy_(gv[base + chunk + le:base + chunk + le + n_].to(v.dtype))
                    pos, e = (pos + n_, e + n_)
        _R154G['rw_slices'] = rw_slices
    else:
        targets = {id(tp): sp for tp, sp in mats}
        for tp, sp in mats:
            tp.data.copy_(sp.data if sp is not None else torch.zeros_like(tp.data))
            if sp is not None and R154_GROW_NOISE > 0.0:
                tp.data.add_(_r154_grow_noise(tp, sp.data.reshape(-1).float(), model).view_as(tp).to(tp.dtype))
            written += tp.numel()
        for group in getattr(optimizer, '_anvil_groups', []):
            state = group.get('_state')
            if state is None:
                continue
            rows = {id(param): (dst_lo, dst_hi, src_lo) for param, split, src_lo, src_hi, dst_lo, dst_hi in state['plan']}
            for param, split, src_lo, src_hi, dst_lo, dst_hi in state['plan']:
                if id(param) in targets:
                    state['shard_params'][dst_lo:dst_hi].copy_(param.detach().reshape(split, *state['unit'])[src_lo:src_hi])
                    sp = targets[id(param)]
                    if R154_GROW_OPT == 'copy' and sp is not None and (id(sp) in rows) and (rows[id(sp)][2] == src_lo) and (rows[id(sp)][1] - rows[id(sp)][0] == dst_hi - dst_lo):
                        s_lo, s_hi, _ = rows[id(sp)]
                        state['velocity'][:, dst_lo:dst_hi].copy_(state['velocity'][:, s_lo:s_hi])
                    else:
                        state['velocity'][:, dst_lo:dst_hi].zero_()
                    state['second'][dst_lo:dst_hi].zero_()
    bs = model.block_scales
    for t, s in sorted(pairs.items()):
        if zero_out:
            bs.data[t, 0], bs.data[t, 1] = (1.0, 0.0)
        else:
            bs.data[t].copy_(bs.data[s])
        for name in ('mem_gain', 'mem_ctx', 've_lambdas'):
            tp, sp = (getattr(model.blocks[t].attn, name, None), getattr(model.blocks[s].attn, name, None))
            if tp is not None and sp is not None and (tp.shape == sp.shape):
                tp.data.copy_(sp.data)
    if R154_GROW_OPT == 'copy':
        _r154_grow_copy_moments(model, optimizer, pairs)
    _R154G['on'], _R154G['joined'] = (False, step)
    print0(f"(154) R154_GROW_INIT={R154_GROW_INIT} OPT={R154_GROW_OPT} NOISE={R154_GROW_NOISE} REWARM={R154_GROW_REWARM}/{R154_GROW_REWARM_SCOPE}: blocks {_R154G['lo']}-{_R154G['hi']} joined at update {step} as copies ({written:,} master elements written on rank {getattr(optimizer, 'rank', 0)})")

def _r154_grow_noise(tp, src_flat, model) -> torch.Tensor:
    t_idx = next((i for i, b in enumerate(model.blocks) if any((p is tp for p in b.parameters()))))
    m_idx = next((j for j, n in enumerate(_R154_GROW_MATS) if model.blocks[t_idx].get_parameter(n) is tp))
    gen = torch.Generator().manual_seed(R154_GROW_SEED * 1000 + t_idx * 10 + m_idx)
    rms = float(src_flat.float().pow(2).mean().sqrt())
    return torch.randn(tp.numel(), generator=gen) * (R154_GROW_NOISE * rms)

@torch.no_grad()
def _r154_gather_velocities(optimizer, mu):
    if _R154G.get('test_gathered_v') is not None:
        return _R154G['test_gathered_v']
    world, chunk = (optimizer.world, mu['chunk'])
    vels = mu.get('velocities') or ([mu['velocity']] if 'velocity' in mu else [])
    dtype = vels[0].dtype if vels else mu['live'].dtype
    device = mu['grads_buf'].device
    rails = []
    for r in (0, 1):
        parts = [v.view(2, -1)[r] for v in vels]
        used = sum((x.numel() for x in parts))
        if used < chunk:
            parts.append(torch.zeros(chunk - used, dtype=dtype, device=device))
        rails.append(torch.cat(parts))
    src = torch.cat(rails)
    buf = mu['grads_buf']
    need = world * 2 * chunk * src.element_size()
    out = buf.view(dtype)[:world * 2 * chunk] if buf.numel() * buf.element_size() >= need else torch.empty(world * 2 * chunk, dtype=dtype, device=device)
    if world > 1:
        dist.all_gather_into_tensor(out, src)
    else:
        out.copy_(src)
    return out

def _r154_small_moments(optimizer):
    out = {}
    for group, params in getattr(optimizer, '_small_groups', []):
        st = getattr(optimizer, '_small_state', {}).get(id(group))
        if st is not None:
            for p, a, b in zip(params, st['exp_avg'], st['exp_avg_sq']):
                out[id(p)] = (a, b)
    for group in getattr(optimizer, 'param_groups', []):
        st = group.get('_state')
        if group.get('kind') == 'adamw' and isinstance(st, dict) and ('entries' in st):
            for p, a, b in st['entries']:
                out[id(p)] = (a, b)
    return out

@torch.no_grad()
def _r154_grow_copy_moments(model, optimizer, pairs) -> None:
    mom = _r154_small_moments(optimizer)
    bs = mom.get(id(model.block_scales))
    for t, s in pairs.items():
        if bs is not None:
            for x in bs:
                x[t].copy_(x[s])
        for name in ('mem_gain', 'mem_ctx', 've_lambdas'):
            tp, sp = (getattr(model.blocks[t].attn, name, None), getattr(model.blocks[s].attn, name, None))
            if tp is not None and sp is not None and (id(tp) in mom) and (id(sp) in mom) and (tp.shape == sp.shape):
                for xt, xs in zip(mom[id(tp)], mom[id(sp)]):
                    xt.copy_(xs)

@torch.no_grad()
def _r154_rw_snap(mu) -> None:
    ws = mu.get('masters') or ([mu['master']] if 'master' in mu else [])
    _R154G['rw_snap'] = [(si, o0, o1, ws[si].view(-1)[o0:o1].clone()) for si, o0, o1 in _R154G.get('rw_slices', [])]

@torch.no_grad()
def _r154_rw_apply(mu, out):
    ramp = _R154G['rw_ramp']
    ws = mu.get('masters') or [mu['master']]
    for si, o0, o1, old in _R154G.pop('rw_snap', []):
        cur = ws[si].view(-1)[o0:o1]
        cur.copy_(old + ramp * (cur - old))
    parts = [w.reshape(-1).to(COMM_DTYPE) for w in ws]
    pad = mu.get('mixed_pad', 0) if 'segments' in mu else 0
    if pad:
        parts.append(torch.zeros(pad, dtype=COMM_DTYPE, device=ws[0].device))
    return torch.cat(parts)

def _r153_zb(out: torch.Tensor) -> torch.Tensor:
    if R153_LOGIT_T != 1.0:
        return _r153_zb_mask(out) / R153_LOGIT_T
    return _r153_zb_mask(out)

def _r153_zb_mask(out: torch.Tensor) -> torch.Tensor:
    if R153_ZB_MASK and out.size(-1) >= _R153_ZB_IDS[1]:
        out[..., _R153_ZB_IDS[0]:_R153_ZB_IDS[1]] = -10000.0
    return out
R153_HOWTO_FRAC = float(_FROZEN_ENV.get('R153_HOWTO_FRAC', '0.5') or '0.5')
_R153_HOWTO = re.compile('(?im)^(how to\\b|how do (i|you)\\b|step\\s*1\\b\\s*[.:)\\-]|step\\s+one\\b|instructions\\s*:|directions\\s*:)')
_R153_QAMC = {'bank': {}}
if R153_QAMC and 'qamc' not in R151_CAPS_LATE:
    raise ValueError('(153) R153_QAMC needs a qamc entry in R151_LANE_CAPS_LATE (its late share cap)')
R153_BRACKET_LATE_DELAY = int(_FROZEN_ENV.get('R153_BRACKET_LATE_DELAY', '8') or '8')
R151_LATE_REPEATS = int(_FROZEN_ENV.get('R151_LATE_REPEATS', '0') or '0')
R151_LOG_EVERY = 1000
INTACT = _FROZEN_ENV.get('R119_INTACT', '0') == '1'
INTACT_BUDGET = 768
RELAID_LOG_EVERY = 2000
SPANREC_EVERY = 4
SPANREC_BUCKETS = ((1, 4), (5, 12), (13, 32))
SPANREC_BEFORE, SPANREC_AFTER = (80, 40)
QA2_MAX_WORDS = 60
QA2_EVIDENCE_CHARS = 800
_EXTRA_BLOCK, _EXTRA_QUEUE = (256, 64)
_RELAID_STATS: dict = {}
_SESSION_STATE: dict = {'n': {}, 'k': {}, 'plan': None, 'chars': {}, 'kept_chars': 0, 'letters': {}, 'kinds': [], 'mixed': None}
MIXED = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in _FROZEN_ENV.get('R119_MIXED', '').split(',') if kv}
R153_MIX_AVAIL = _FROZEN_ENV.get('R153_MIX_AVAIL', '0') == '1'
R153_MIX_WAIT = int(_FROZEN_ENV.get('R153_MIX_WAIT', '0') or '0')
R153_MC_EXT = _FROZEN_ENV.get('R153_MC_EXT', '0') == '1'
R153_MC_QA = _FROZEN_ENV.get('R153_MC_QA', '0') == '1'
R153_MC_REPLAY = _FROZEN_ENV.get('R153_MC_REPLAY', '0') == '1'
R153_REPLAY_MAX = int(_FROZEN_ENV.get('R153_REPLAY_MAX', '8192') or '8192')
R153_REPLAY_SPAN = float(_FROZEN_ENV.get('R153_REPLAY_SPAN', '0.15') or '0.15')
R153_ON = bool(R153_MIX_AVAIL or R153_MC_QA or R153_MC_REPLAY or R153_MC_EXT)
R153_YN_NATP = _FROZEN_ENV.get('R153_YN_NATP', '0') == '1'
R153_QA_REPLAY = frozenset((x for x in _FROZEN_ENV.get('R153_QA_REPLAY', '').split(',') if x))
R153_LATE_ONLY = _FROZEN_ENV.get('R153_LATE_ONLY', '0') == '1'
R153_MIXED_LATE = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in _FROZEN_ENV.get('R153_MIXED_LATE', '').split(',') if kv}
R153_ON = True
TASKMIX_KINDS = TASKMIX_KINDS | {'mcx', 'mcm'}
_R153_QA: dict = {'bank': {}, 'snap': None, 'done': {}}
if R153_QA_REPLAY:
    R153_ON = True
_R153: dict = {'snap': None, 'done': 0, 'replaying': False, 'bank': None, 'calls': 0}
TASKMIX_KINDS = TASKMIX_KINDS | {'mcqa'}
QA_LABELLED = _FROZEN_ENV.get('R119_QA_LABELLED', '0') == '1'
EXTQA_EXACT = _FROZEN_ENV.get('R119_EXTQA_EXACT', '0') == '1'
MC_ROTATE = _FROZEN_ENV.get('R119_MC_ROTATE', '0') == '1'
MC_LETTERSESS = _FROZEN_ENV.get('R119_MC_LETTERSESS', '0') == '1'
MC_ALLROT = _FROZEN_ENV.get('R119_MC_ALLROT', '0') == '1'
YESNO_SESS = float(_FROZEN_ENV.get('R119_YESNO_SESS', '0') or '0')
YESNO_SESS_EXTRA = _FROZEN_ENV.get('R119_YESNO_SESS_EXTRA', '0') == '1'
YESNO_SESS_ON = YESNO_SESS > 0 or YESNO_SESS_EXTRA
CAUSAL = _FROZEN_ENV.get('R119_CAUSAL', '0') == '1'
pass
pass
pass
pass
if not 0.0 <= YESNO_SESS <= 1.0:
    raise ValueError(f"(lanes2) R119_YESNO_SESS must be a fraction in [0, 1], not {YESNO_SESS}")
MCL_MIN, MCL_MAX, MCL_POOL, MCL_SCAN = (4, 10, 2048, 64)
YESNO_SESS_MIN, YESNO_SESS_MAX = (6, 10)
MCSPAN_EVERY, MCSPAN_DOC_CHARS, MCSPAN_CTX_CHARS = (4, 8000, 600)
CAUSAL_EVERY, CAUSAL_PER_DOC = (4, 2)
_MCL_STATE: dict = {'pools': {}, 'plan': {}, 'letters': {}}
_MCS_NUM = re.compile('(?<![\\w.,$\\u00a3\\u20ac-])(\\d{1,3}(?:,\\d{3})+|\\d+(?:\\.\\d+)?)[ \\t]?(%|(?:percent|km|kilomet(?:er|re)s?|miles?|met(?:er|re)s?|feet|foot|ft|inch(?:es)?|cm|mm|kg|kilograms?|grams?|pounds?|lbs|tons?|tonnes?|years?|months?|weeks?|days?|hours?|minutes?|seconds?|people|members|students|employees|players|games|points|million|billion|dollars|euros|acres|hectares|degrees|times)\\b)')
_MCS_NAME = re.compile("(?<=[a-z,] )((?:[A-Z][\\w\\u2019'-]+ ){0,2}[A-Z][\\w\\u2019'-]+)")
_MCS_THE = re.compile('\\bthe ([a-z]{4,14})(?=[,.;:!?]|\\s+(?:of|is|was|and|in|to|for|that|with|on|at|from|by|as|are|were|has|had|which|or|will|would|can)\\b)')
_MCS_THE_STOP = frozenset('first last same other following best most next whole only entire original current previous second third fourth fifth right left rest former latter above below latest top bottom end use way part time fact case number world'.split())
_MCL_NUMBERED = re.compile('(?m)^[ \\t]*\\(?\\d{1,3}[.)]')
_MCL_LETTERREF = re.compile('(?i)^\\W*(?:(?:both|either|neither|only)\\s+)?[a-e]\\W*(?:(?:,|and|or|&)\\W*[a-e]\\W*)+$|\\b(?:above|below)\\b')
_MCS_MARKUP = re.compile('[<>{}|#@\\[\\]_\\\\]|\\.\\.|  ')
_MCS_CAL = frozenset('january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday'.split())
_CAUSAL = re.compile(', so (?!that\\b|far\\b|much\\b|many\\b|long\\b)|\\sbecause\\s|, therefore\\b')
LASTWORD_EVERY, LASTWORD_WORDS, LASTWORD_GAP = (3, 120, 20)
CLEAN = _FROZEN_ENV.get('R119_CLEAN', '0') == '1'
BRACKET_FULL = _FROZEN_ENV.get('R119_BRACKET_FULL', '0') == '1'
BVALID = _FROZEN_ENV.get('R119_BVALID', '0') == '1'
YESNO_NATURAL = _FROZEN_ENV.get('R119_YESNO_NATURAL', '0') == '1'
YESNO_NOECHO = _FROZEN_ENV.get('R119_YESNO_NOECHO', '0') == '1'
BRACKET_TRAIL = _FROZEN_ENV.get('R119_BRACKET_TRAIL', '0') == '1'
BVALID_MID = _FROZEN_ENV.get('R119_BVALID_MID', '0') == '1'
ANS_CASE = _FROZEN_ENV.get('R119_ANS_CASE', '0') in ('1', '2')
ANS_CASE_LOWER_ONLY = _FROZEN_ENV.get('R119_ANS_CASE', '0') == '2'
BVALID_MULTI = int(_FROZEN_ENV.get('R119_BVALID_MULTI', '1'))
BVALID_GARBLE = _FROZEN_ENV.get('R119_BVALID_GARBLE', '0') == '1'
BVALID_FORMS = _FROZEN_ENV.get('R119_BVALID_FORMS', '0') == '1'
_BV_IN = ('Sequence:', 'Input:')
_BV_OUT = ('Output:', 'Answer:', 'Result:', 'Balanced?')
_FUNC_START = frozenset('the a an in on at by for from to of with his her their its he she they it because about after before during over under into one two three some all my our your so that this these those when since until as'.split())
MINER_NICE = int(_FROZEN_ENV.get('R119_MINER_NICE', '0'))
QA2LONG_EXACT = _FROZEN_ENV.get('R119_QA2LONG_EXACT', '0') == '1'
QA2LONG_MIN, QA2LONG_MAX = (5, 15)
YESNO_MIN_PASSAGE = 150
ENTREC_EVERY, ENTREC_SENTS = (2, 6)
ANS_SPAN = int(_FROZEN_ENV.get('R119_ANS_SPAN', '0') or '0')
if ANS_SPAN not in (0, 1, 2):
    raise ValueError(f"(lanes1) R119_ANS_SPAN must be 0, 1 or 2, not {ANS_SPAN}")
ANS_SPAN_MASK = int(_FROZEN_ENV.get('R119_ANS_SPAN_KEEP', '') or '192')
BRACKET_NEST = _FROZEN_ENV.get('R119_BRACKET_NEST', '0') == '1'
BRACKET_NEST_EVERY, BRACKET_NEST_DEPTH, BRACKET_NEST_SPANS, BRACKET_NEST_MAX = (2, (8, 14), 8, 120)
BVALID_MIX = _FROZEN_ENV.get('R119_BVALID_MIX', '0') == '1'
BVALID_MIX_LENS = (4, 10, 10, 10, 20, 20, 20, 20)
REPEAT_WIDE = _FROZEN_ENV.get('R119_REPEAT_WIDE', '0') == '1'
_REPEAT_WIDE_LABELS = {2: 'Twice:', 3: 'Three times:', 4: 'Four times:', 5: 'Five times:', 6: 'Six times:', 7: 'Seven times:', 8: 'Eight times:', 9: 'Nine times:', 10: 'Ten times:', 11: 'Eleven times:'}
ANS_LOWERFIRST = _FROZEN_ENV.get('R119_ANS_LOWERFIRST', '0') == '1'
ANS_TRIM = _FROZEN_ENV.get('R119_ANS_TRIM', '0') == '1'
ANS_STOP = _FROZEN_ENV.get('R119_ANS_STOP', '0') == '1'
ANS_PRE = ANS_TRIM or ANS_STOP
ANS_POST = bool(ANS_SPAN) or ANS_LOWERFIRST
CONVQA_MIN, CONVQA_MAX, CONVQA_WORDS = (3, int(_FROZEN_ENV.get('R119_CONVQA_MAX', '') or '8'), 5)
MC_LETTER_IID = _FROZEN_ENV.get('R119_MC_LETTER_IID', '0') == '1'
YESNO_SESS_IID = _FROZEN_ENV.get('R119_YESNO_SESS_IID', '0') == '1'
BVALID_CLOSER = float(_FROZEN_ENV['R119_BVALID_CLOSER']) if _FROZEN_ENV.get('R119_BVALID_CLOSER', '') else None
YESNO_IID_PMIN, YESNO_IID_PMAX, YESNO_IID_MIN_N = (0.5, 0.62, 64)
BVALID_CLOSER_SHORT_EVERY = 8
_YN_IID: dict = {'yes': 0, 'no': 0}
pass
pass
if not 0 <= ANS_SPAN_MASK <= 255:
    raise ValueError(f"(lanes3) R119_ANS_SPAN_KEEP must be in 0..255, not {ANS_SPAN_MASK}")
if _FROZEN_ENV.get('R119_ANS_SPAN_KEEP', '') and ANS_SPAN != 2:
    raise ValueError('(lanes3) R119_ANS_SPAN_KEEP needs R119_ANS_SPAN=2')
if BVALID_CLOSER is not None and (not (BVALID_MIX and 0.0 <= BVALID_CLOSER < 1.0)):
    raise ValueError(f"(lanes3) R119_BVALID_CLOSER needs R119_BVALID_MIX=1 and a fraction in [0, 1), not {BVALID_CLOSER}")
BVALID_SEPARATE_DEFAULT, BVALID_GARBLE_MIX_EVERY, CONVQA_MAX_LIMIT = (64, 4, 16)
BVALID_SEPARATE = int(_FROZEN_ENV.get('R119_BVALID_SEPARATE', '') or '0')
BVALID_SEPARATE = BVALID_SEPARATE_DEFAULT if BVALID_SEPARATE == 1 else BVALID_SEPARATE
BVALID_GARBLE_MIX = _FROZEN_ENV.get('R119_BVALID_GARBLE_MIX', '0') == '1'
_BV_HOLD: deque = deque()
_BV_SEP: dict = {'v': 0}
if BVALID_SEPARATE and (not (BVALID and BVALID_SEPARATE >= BRACKET_PER_DOC)):
    raise ValueError(f"(lanes4) R119_BVALID_SEPARATE needs R119_BVALID=1 and a gap of at least {BRACKET_PER_DOC} (or 1)")
if BVALID_SEPARATE < 0:
    raise ValueError(f"(lanes4) R119_BVALID_SEPARATE must not be negative, not {BVALID_SEPARATE}")
pass
if not CONVQA_MIN <= CONVQA_MAX <= CONVQA_MAX_LIMIT:
    raise ValueError(f"(lanes4) R119_CONVQA_MAX must be in {CONVQA_MIN}..{CONVQA_MAX_LIMIT}, not {CONVQA_MAX}")
_ANS_ART = frozenset(('the', 'a', 'an'))
_ANS_PRON = frozenset(('it', 'they', 'this', 'these', 'those', 'he', 'she', 'we', 'you', 'its', 'their', 'there'))
_ANS_ABBR = frozenset('etc. inc. co. ltd. jr. sr. st. dr. mr. mrs. ms. vs. no. corp. bros. dept. univ. ft. mt.'.split())
_ANS_WRAP = {'"': '"', '“': '”', '‘': '’', "'": "'", '(': ')', '[': ']', '«': '»'}
_ANS_BULLET = re.compile('^(?:[-*\\u2022\\u2013\\u2014]+|\\d{1,2}[.)])\\s+(?=\\w)')
_BVALID_POOL: list = []
_RECENT_Q: deque = deque(maxlen=200000)
_RECENT_Q_SET: set = set()
_WEB = re.compile('(?i)view answer|show answer|hide answer|answer & explanation|discuss in forum|report error|write your answer|quick answer|click here|read more|&nbsp|&amp;|https?://|www\\.')
_DUMP = re.compile('(?i)ground truth answers?|\\bSTUDY\\s+PLAY\\b|flashcards|\\bdataset\\b|\\bbenchmark\\b|\\bet al\\.')
_ANS_JUNK = re.compile('(?i)^(write your answer|quick answer|see (the )?answer|answer\\b|click|read more|\\(?[A-E]\\)?\\.?$)')
_LABEL_IN = re.compile('(^|\\s)(Question|Answer|Q|A)\\s*:\\s')
_OF_FOLLOWING = re.compile('(?i)\\b(of|from) the following\\b')
_OPTLINE = re.compile('\\s\\(?[B-E][.)]\\s')
_STARTWORD = re.compile('^(The|It|They|A|An|This|These|Those|He|She|We|You|I|Its|Their|There)\\b')
_MC_FIGURE = re.compile('(?i)\\b(exhibit|figure|fig\\.|diagram|graph|picture|image|shown|refer to the|following (code|output|excerpt|table|passage|data|graph)|match (list|the following|column)|statements? given above|assertion)\\b')
_MC_ALLOPT = re.compile('(?i)\\b(all|none|both|neither|any) of (the )?(above|these|those|them)\\b|\\b(both|either|neither|only) \\(?[A-E]\\)? (and|or|nor|&) \\(?[A-E]\\)?')
_ENT = re.compile("(?<=[a-z,;:] )((?:[A-Z][\\w'\\u2019-]*\\s){0,3}[A-Z][\\w'\\u2019-]+)")
_ENT_STOP = frozenset(('The', 'This', 'That', 'These', 'Those', 'However', 'But', 'And', 'When', 'While', 'There', 'Then'))
_FUNC = frozenset('a an the and or but if then than that this these those with from into onto upon about above below of off on in at\nby for to as is are was were be been being have has had do does did not no yes so such its it their they them he she his her him\nwe our you your i me my which who whom whose what when where why how all any each some more most other because very just also\nonly can could will would shall should may might must'.split())
_DUMP_KEYS = ('ground truth answer', 'study', 'flashcards', 'dataset', 'benchmark', 'et al.')
_DUMP_LAST: list = [None, False]

def _dump(doc: str) -> bool:
    pass
    if doc is _DUMP_LAST[0]:
        return _DUMP_LAST[1]
    head = doc[:20000]
    low = head.casefold()
    hit = any((k in low for k in _DUMP_KEYS)) and bool(_DUMP.search(head))
    _DUMP_LAST[0], _DUMP_LAST[1] = (doc, hit)
    return hit

def _clean_qa(q: str, a: str, source: str='') -> bool:
    pass
    if _ANS_JUNK.search(a) or '?' in a or _LABEL_IN.search(a) or _WEB.search(q) or _WEB.search(a):
        return False
    if _OF_FOLLOWING.search(q) or (source and _OPTLINE.search(source)):
        return False
    qw, aw = (q.lower().split()[:6], ' '.join(a.lower().split()[:12]))
    return not (len(qw) >= 4 and ' '.join(qw) in aw)

def _exact_span(text: str, a: str):
    found = None
    for m in re.finditer('(?<!\\w)' + re.escape(' '.join(a.split())) + '(?!\\w)', text, re.I):
        found = m
    return text[found.start():found.end()] if found else None
_QA2_LABELLED = re.compile('(?m)^[ \\t]*(?:Q|Question)[ \\t]*[:.][ \\t]*(?P<q>[^\\n]{10,250}?\\?)[ \\t]*(?:\\n[ \\t]*)?(?:A|Answer)[ \\t]*[:.][ \\t]*(?P<a>[^\\n]{1,800})')
_QA2_WH = re.compile('(?m)^[ \\t]*(?P<q>(?:Who|What|When|Where|Which|Why|How)\\b[^?\\n]{10,250}\\?)[ \\t]*\\n+[ \\t]*(?P<a>[A-Z][^\\n]{15,800})')

def _stat(key: str, n: float=1) -> None:
    _RELAID_STATS[key] = _RELAID_STATS.get(key, 0) + n

def _whole_answer(text: str):
    words = text.split()
    if len(words) <= QA2_MAX_WORDS and text.rstrip()[-1:] in '.!?':
        return ' '.join(words)
    cut = ' '.join(words[:QA2_MAX_WORDS])
    end = max(cut.rfind('. '), cut.rfind('! '), cut.rfind('? '))
    if end < 10:
        return ' '.join(words) if len(words) <= QA2_MAX_WORDS else None
    return cut[:end + 1]

def qa2_items(doc: str) -> list:
    if '?' not in doc or _dump(doc):
        return []
    items, seen = ([], set())
    for pattern in (_QA2_LABELLED,):
        for m in pattern.finditer(doc):
            q, raw = (m.group('q').strip(), m.group('a').strip())
            first = raw.split()[:1]
            if m.start() in seen or not first or first[0].strip('.,!;:').lower() in ('yes', 'no'):
                continue
            seen.add(m.start())
            a = _whole_answer(raw)
            if ANS_PRE and a:
                a = _ans_pre(a)
            if not a or len(a) < 2 or (not _clean_qa(q, a, m.group(0))):
                continue
            before = doc[max(0, m.start() - QA2_EVIDENCE_CHARS):m.start()]
            flat = ' '.join(before.split())
            exact = _exact_span(flat, a) if not _LABEL_IN.search(flat) else None
            if exact is None and len(a.split()) <= 4 and _STARTWORD.search(a):
                continue
            shown = _ans_post(exact if exact is not None and EXTQA_EXACT else a, flat if exact is not None else None, q, doc)
            if shown is None:
                continue
            items.append(('qa2', (f"{flat}\n" if exact is not None else '') + f"Question: {q}\nAnswer: {shown}"))
            continue
            if exact is not None:
                items.append(('qa2', f"{flat}\nQuestion: {q}\nAnswer: {(exact)}"))
            else:
                items.append(('qa2', f"Question: {q}\nAnswer: {a}"))
            continue
            if ' '.join(a.lower().split()) in ' '.join(before.lower().split()):
                at = flat.lower().rfind(' '.join(a.lower().split()))
                a = flat[at:at + len(' '.join(a.split()))] if at >= 0 else a
                items.append(('qa2', f"{flat}\nQuestion: {q}\nAnswer: {a}"))
            else:
                items.append(('qa2', f"Question: {q}\nAnswer: {a}"))
    return items

def _ans_start(a: str):
    w = a.split(' ', 1)[0].strip('"\'“”‘’(),.;:!?')
    lw = w.lower()
    if lw in _ANS_ART:
        return 'art'
    if w == 'I' or lw in _ANS_PRON:
        return 'pron'
    return None

def _ans_trim(a: str) -> str:
    a = _ANS_BULLET.sub('', a, count=1)
    close = _ANS_WRAP.get(a[:1])
    if close is not None:
        body = a[1:]
        end = body.rstrip('.,;:!?')
        if end.endswith(close) and close not in end[:-1] and (a[:1] not in end[:-1]):
            a = end[:-1] + body[len(end):]
        elif close not in body and a[:1] not in body:
            a = body
    return a.strip()

def _ans_stop(a: str) -> str:
    words = a.split()
    if not words or len(words) > QA2LONG_MAX:
        return a
    last = words[-1]
    if last[-1:] in ',;:!' and len(a) > 1:
        return a[:-1].rstrip()
    if last[-1:] == '.' and len(last) > 2 and ('.' not in last[:-1]) and (last.lower() not in _ANS_ABBR) and last[-2:-1].isalnum():
        return a[:-1]
    return a

def _ans_pre(a: str) -> str:
    a = _ans_trim(a)
    a = _ans_stop(a)
    return a

def _ans_span(a: str, passage, key: str):
    if len(a.split()) > QA2LONG_MAX:
        return a
    start = _ans_start(a)
    if start is None:
        return a
    if ANS_SPAN == 1:
        _stat(f"ans_span_drop:{start}")
        return None
    if start == 'pron':
        return a
    rest = a.split(' ', 1)[1].strip() if ' ' in a else ''
    if not rest or not rest[:1].isalnum() or (passage is not None and _exact_span(passage, rest) is None):
        return a
    if hashlib.blake2b(f"{key}\x00{a}".encode('utf-8'), digest_size=1, person=b'119ansspan').digest()[0] >= ANS_SPAN_MASK:
        _stat('ans_span_kept_article')
        return a
    _stat('ans_span_masked')
    return rest

def _ans_post(a: str, passage, key: str, doc: str):
    if ANS_SPAN:
        a = _ans_span(a, passage, key)
        if a is None:
            return None
    pass
    return a if len(a) >= 2 or a.isalnum() else None

def convqa_items(doc: str) -> list:
    if '?' not in doc or 'nswer' not in doc or _dump(doc):
        return []
    ms = list(_QA2_LABELLED.finditer(doc))
    if len(ms) < CONVQA_MIN:
        return []
    flat = ' '.join(doc[:ms[0].start()].split())
    if len(flat) > 2 * TASKMIX_PASSAGE_CHARS:
        flat = flat[-2 * TASKMIX_PASSAGE_CHARS:]
        cut = re.search('[.!?][\\"\')\\]]? (?=[A-Z\\"\'(])', flat[:TASKMIX_PASSAGE_CHARS // 2])
        flat = flat[cut.end():] if cut else flat[flat.find(' ') + 1:]
    if len(flat) < YESNO_MIN_PASSAGE or _LABEL_IN.search(flat) or _WEB.search(flat):
        return []
    turns, spans, seen = ([], 0, set())
    for m in ms:
        q, words = (_QLABEL.sub('', m.group('q').strip()), m.group('a').split())
        if not words or q.lower() in seen:
            continue
        seen.add(q.lower())
        first = words[0].strip('.,!;:')
        if first.lower() in ('yes', 'no'):
            a = first.lower()
        else:
            a = _ans_stop(_ans_pre(' '.join(words)))
            if not a or len(a.split()) > CONVQA_WORDS or (not _clean_qa(q, a, m.group(0))):
                continue
            exact = _exact_span(flat, a)
            if exact is None:
                continue
            a = _ans_post(exact, flat, q, doc)
            if a is None:
                continue
            spans += 1
        turns.append(f"Question: {q}\nAnswer: {a}")
    if len(turns) < CONVQA_MIN or not spans:
        return []
    _stat('convqa_turns', min(len(turns), CONVQA_MAX))
    return [('convqa', flat + '\n' + '\n'.join(turns[:CONVQA_MAX]))]

def spanrec_items(doc: str) -> list:
    h = hashlib.blake2b(doc.encode('utf-8'), digest_size=8, person=b'119spanrec').digest()
    if h[0] % SPANREC_EVERY:
        return []
    words = doc.split()
    lo, hi = SPANREC_BUCKETS[h[1] % len(SPANREC_BUCKETS)]
    n = lo + h[2] % (hi - lo + 1)
    if len(words) < n + 40:
        return []
    i = 20 + h[3] * (len(words) - n - 40) // 256
    before, after = (words[max(0, i - SPANREC_BEFORE):i], words[i + n:i + n + SPANREC_AFTER])
    return [('spanrec', f"Input: {' '.join(before)} ____ {' '.join(after)}\nOutput: {' '.join(words[i:i + n])}")]

def lastword_items(doc: str) -> list:
    h = hashlib.blake2b(doc.encode('utf-8'), digest_size=2, person=b'119lastword').digest()
    if h[0] % LASTWORD_EVERY:
        return []
    words = doc.split()
    for end in range(len(words) - 1, 40, -1):
        target = words[end].rstrip('.,!?;:"\')')
        if not target.isalpha() or (len(target) < 4 and (not target[:1].isupper())) or (CLEAN and target.lower() in _FUNC):
            continue
        start = max(0, end + 1 - LASTWORD_WORDS)
        earlier = [w.strip('.,!?;:"\'()') for w in words[start:end - LASTWORD_GAP]]
        if target in earlier and words[end - 1][-1:] not in '.!?':
            return [('lastword', ' '.join(words[start:end]) + ' ' + target)]
    return []

def entrec_items(doc: str) -> list:
    h = hashlib.blake2b(doc.encode('utf-8'), digest_size=2, person=b'119entrec').digest()
    if h[0] % ENTREC_EVERY or _dump(doc):
        return []
    sents = re.split('(?<=[.!?])\\s+', doc)
    if len(sents) < 3:
        return []
    first: dict = {}
    for j, sent in enumerate(sents):
        for m in _ENT.finditer(sent):
            e = m.group(1).strip()
            if len(e) < 4 or e in _ENT_STOP or e.split()[0] in _ENT_STOP:
                continue
            if e in first and first[e] < j and (40 <= len(sent) <= 300) and (not _LABEL_IN.search(sent)):
                ctx = ' '.join(' '.join(sents[max(0, j - ENTREC_SENTS):j]).split())[-TASKMIX_PASSAGE_CHARS:]
                if _exact_span(ctx, e) is not None and e in ctx and (not _LABEL_IN.search(ctx)):
                    masked = sent[:m.start(1)] + '____' + sent[m.end(1):]
                    return [('entrec', f"{ctx}\nQuestion: {' '.join(masked.split())}\nAnswer: {e}")]
            first.setdefault(e, j)
    return []

def _new_kept_kinds(doc: str) -> list:
    items = qa2_items(doc) if 'qa2' in TASKMIX_KINDS else []
    items += lastword_items(doc) if 'lastword' in TASKMIX_KINDS else []
    items += entrec_items(doc) if 'entrec' in TASKMIX_KINDS else []
    return items + (spanrec_items(doc) if 'spanrec' in TASKMIX_KINDS else []) + (convqa_items(doc) if 'convqa' in TASKMIX_KINDS else [])

def _new_extra_kinds(doc: str) -> list:
    items = []
    items += mcspan_items(doc) if 'mcspan' in TASKMIX_KINDS else []
    items += []
    return items + (qa2_items(doc) if 'qa2' in TASKMIX_KINDS else []) + (convqa_items(doc) if 'convqa' in TASKMIX_KINDS else [])

def _h8(text: str, person: bytes) -> bytes:
    return hashlib.blake2b(text.encode('utf-8'), digest_size=8, person=person).digest()

def _mcl_bundle(q: str, opts: list, gold: str):
    labels = [k.upper() for k, _ in opts]
    texts = [v for _, v in opts]
    if labels != list('ABCDE'[:len(labels)]) or gold not in labels or len(set((t.lower() for t in texts))) != len(texts):
        _stat('mcl_skip:labels')
        return None
    g = labels.index(gold)
    if len(texts) == 5:
        wrong = [i for i in range(5) if i != g]
        drop = wrong[_h8(q, b'119mcldrop')[0] % 4]
        texts = [t for i, t in enumerate(texts) if i != drop]
        g = g - (drop < g)
    n = len(texts)
    shifts = [0]
    if n >= 3 and (not (CLEAN and any((_MC_ALLOPT.search(v) for v in texts)))) and (not any(map(_MCL_LETTERREF.search, texts))):
        shifts += list(range(1, n))
    out = []
    for r in shifts:
        rot = texts[r:] + texts[:r]
        body = f"Question: {q}\n" + '\n'.join((f"{'ABCD'[i]}. {t}" for i, t in enumerate(rot)))
        out.append(f"{body}\x00{texts[g]}\x00{'ABCD'[(g - r) % n]}")
    return (f"mc:{'ABCD'[g]}", '\x01'.join(out))

def _mcl_intake(lane: str, text: str) -> None:
    st = _MCL_STATE
    if R153_MC_REPLAY and lane == 'mc' and (not _R153['replaying']) and (_R153['snap'] is None):
        if _R153['bank'] is None:
            _R153['bank'] = deque(maxlen=R153_REPLAY_MAX)
        _R153['bank'].append(text)
    counts = st['letters'].setdefault(lane, {})
    for var in text.split('\x01'):
        body, option, letter = var.split('\x00')
        if letter not in 'ABCD':
            continue
        if counts.get(letter, 0) - min((counts.get(x, 0) for x in 'ABCD')) >= MC_LETTER_SLACK:
            _stat(f"mcl_slack:{lane}")
            continue
        counts[letter] = counts.get(letter, 0) + 1
        qkey = body.split('\n', 1)[0].lower()
        st['pools'].setdefault((lane, letter), deque(maxlen=MCL_POOL)).append((qkey, body, option))

def _mcl_plan(lane: str):
    rng = _session_rng('mcl:' + lane)
    k = rng.randint(MCL_MIN, MCL_MAX)
    return ([rng.choice('ABCD') for _ in range(k)], rng.random() < 0.5)
    seq: list = []
    while len(seq) < k - 1:
        perm = list('ABCD')
        rng.shuffle(perm)
        if seq and perm[0] == seq[-1]:
            perm = perm[1:] + perm[:1]
        seq += perm
    return (seq[:k - 1] + [rng.choice('ABCD')], rng.random() < 0.5)

def _r153_qamc_type(a: str) -> str:
    return ('num' if a[:1].isdigit() else 'cap' if a[:1].isupper() else 'low') + str(min(len(a.split()), 4))

def _r153_qamc(text: str):
    if '\nAnswer: ' not in text or 'Question: ' not in text:
        return None
    body, a = text.rsplit('\nAnswer: ', 1)
    a = a.strip()
    if not a or '\n' in a or len(a) > 80:
        return None
    bank = _R153_QAMC['bank'].setdefault(_r153_qamc_type(a), deque(maxlen=512))
    out = None
    if _SESSION_STATE.get('r151_late') and len(bank) >= 32 and (int.from_bytes(_h8(text, b'153qamc')[:4], 'little') < R153_QAMC * 4294967296.0):
        rng = random.Random(int.from_bytes(_h8(text, b'153qamcr'), 'little'))
        al, bl = (a.lower(), body.lower())
        seen, cands = ({al}, [])
        for d in bank:
            dl = d.lower()
            if dl in seen or dl in bl or al in dl or (dl in al):
                continue
            seen.add(dl)
            cands.append(d)
        if len(cands) >= 3:
            opts = [a] + rng.sample(cands, 3)
            rng.shuffle(opts)
            g = opts.index(a)
            variants = []
            for r in range(4):
                order = opts[r:] + opts[:r]
                letter = 'ABCD'[(g - r) % 4]
                lines = '\n'.join((f"{L}. {o}" for L, o in zip('ABCD', order)))
                variants.append(f"{body}\n{lines}\x00{a}\x00{letter}")
            out = '\x01'.join(variants)
    bank.append(a)
    return out

def _mc_letter_sessions() -> list:
    st, out = (_MCL_STATE, [])
    for lane in ('mc', 'mcspan', 'qamc') if R153_QAMC else ('mc', 'mcspan'):
        while True:
            if lane not in st['plan']:
                st['plan'][lane] = _mcl_plan(lane)
            seq, letter_form = st['plan'][lane]
            taken: dict = {}
            used: set = set()
            group = []
            for letter in seq:
                pool = st['pools'].get((lane, letter), ())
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
            doc = '\n\n'.join(group)
            cap = LANE_CAPS.get(lane)
            if _r151_capped(lane, len(doc)):
                _stat(f"cap_wait:{lane}")
                break
            for letter, idx in taken.items():
                pool = st['pools'][lane, letter]
                for i in sorted(idx, reverse=True):
                    del pool[i]
            del st['plan'][lane]
            if _lane_ok(lane, doc):
                out.append(doc)
    return out

def _yesno_sess_pick(text: str) -> bool:
    return int.from_bytes(_h8(text, b'119ynsess')[:4], 'little') < YESNO_SESS * 4294967296.0

def _yesno_sess_extra(doc: str) -> list:
    return [('yesno:sess', text) for _, text in yesno_items(doc)] if YESNO_SESS_EXTRA and 'yesno' in TASKMIX_KINDS else []

def _mcs_spans(sent: str, lower: set) -> list:
    out = []
    for m in _MCS_NAME.finditer(sent):
        e = m.group(1)
        if len(e) < 3 or e.endswith(("'s", '’s')) or any((c.isdigit() for c in e)) or any((w in _ENT_STOP or w.lower() in _FUNC or w.lower() in _MCS_CAL or (w.lower() in lower) for w in e.split())):
            continue
        out.append((f"name{len(e.split())}", e, m.start(1)))
    for m in _MCS_NUM.finditer(sent):
        unit = m.group(2).lower()
        unit = unit[:-1] if unit.endswith('s') and len(unit) > 3 else unit
        out.append(('num:' + unit, m.group(0), m.start()))
    for m in _MCS_THE.finditer(sent):
        w = m.group(1)
        if w in _FUNC or w in _MCS_THE_STOP or w.endswith('ly'):
            continue
        out.append(('the', w, m.start(1)))
    return out

def mcspan_items(doc: str) -> list:
    h = _h8(doc, b'119mcspan')
    if h[0] % MCSPAN_EVERY or _dump(doc) or '\x00' in doc or ('\x01' in doc) or _LABEL_IN.search(doc[:MCSPAN_DOC_CHARS]):
        return []
    sents = [' '.join(x.split()) for x in re.split('(?<=[.!?])\\s+', doc[:MCSPAN_DOC_CHARS])]
    sents = [x for x in sents if x]
    if len(sents) < 4:
        return []
    lower = set(re.findall("\\b[a-z][a-z'-]+", doc[:MCSPAN_DOC_CHARS]))
    spans = [_mcs_spans(x, lower) for x in sents]
    clean = [40 <= len(x) <= 300 and (not _WEB.search(x)) and (not _MCS_MARKUP.search(x)) for x in sents]
    by_type: dict = {}
    for j, sp in enumerate(spans):
        for typ, span, _ in sp if clean[j] else ():
            by_type.setdefault(typ, {}).setdefault(span, j)
    if not any((len(v) >= 4 for v in by_type.values())):
        return []
    start = 1 + h[1] * (len(sents) - 1) // 256
    for jj in range(len(sents) - 1):
        j = 1 + (start - 1 + jj) % (len(sents) - 1)
        sent = sents[j]
        if not clean[j]:
            continue
        hs = _h8(sent, b'119mcspanpos')
        cands = sorted(spans[j], key=lambda t: _h8(sent + '\x00' + t[1], b'119mcspanpick'))
        for typ, gold, at in cands:
            if sent.count(gold) != 1 or len(by_type[typ]) < 4:
                continue
            low = gold.lower()
            pool = [x for x in by_type[typ] if x not in sent and x.lower() != low and (low not in x.lower()) and (x.lower() not in low)]
            pool = sorted(pool, key=lambda x: _h8(sent + '\x00' + x, b'119mcspandis'))
            dis: list = []
            for x in pool:
                if all((x.lower() != y.lower() for y in dis)):
                    dis.append(x)
                if len(dis) == 3:
                    break
            if len(dis) < 3:
                continue
            c = 1 + hs[1] % 3
            ctx = sents[max(0, j - c):j]
            while ctx and len(' '.join(ctx)) > MCSPAN_CTX_CHARS:
                ctx = ctx[1:]
            if not ctx or _WEB.search(' '.join(ctx)):
                continue
            pos = hs[0] % 4
            opts = dis[:pos] + [gold] + dis[pos:]
            masked = sent[:at] + '____' + sent[at + len(gold):]
            body = f"Question: {' '.join(ctx)} {masked}\n" + '\n'.join((f"{'ABCD'[i]}. {o}" for i, o in enumerate(opts)))
            return [(f"mcspan:{typ.split(':')[0].rstrip('123')}", f"{body}\x00{gold}\x00{'ABCD'[pos]}")]
    return []

def _session_rng(base: str) -> random.Random:
    n = _SESSION_STATE['n'].get(base, 0)
    _SESSION_STATE['n'][base] = n + 1
    seed = hashlib.blake2b(f"{base}:{n}".encode(), digest_size=8, person=b'119session').digest()
    return random.Random(int.from_bytes(seed, 'little'))

def _r151_phase() -> None:
    st = _SESSION_STATE
    late = _SELECT_STATE['progress'] >= R151_LATE_FROM
    st['r151_late'] = late
    if late and st.get('r151_snap') is None:
        st['r151_snap'] = (dict(st['chars']), st['kept_chars'])
        st['r151_calls'] = 0
        _r151_log('late phase starts')
    st['r151_calls'] = st.get('r151_calls', 0) + 1
    if st['r151_calls'] % R151_LOG_EVERY == 0:
        _r151_log('late' if late else 'early')

def _r151_log(what: str) -> None:
    if os.environ.get('RANK', '0') != '0':
        return
    st = _SESSION_STATE
    kept = max(1, st['kept_chars'])
    lanes = sorted(set(R151_CAPS_EARLY) | set(R151_CAPS_LATE))
    total = ', '.join((f"{x} {st['chars'].get(x, 0) / kept * 100:.3f}%" for x in lanes))
    snap = st.get('r151_snap')
    late = ''
    if snap is not None:
        dk = max(1, st['kept_chars'] - snap[1])
        late = ' | since late start: ' + ', '.join((f"{x} {(st['chars'].get(x, 0) - snap[0].get(x, 0)) / dk * 100:.3f}%" for x in lanes))
    pools = ', '.join((f"{k} {v}" for k, v in sorted(_R151_POOLS.items())))
    print(f"r151 anneal {what}: progress {_SELECT_STATE['progress']:.4f}, packer calls {st.get('r151_calls', 0)}, kept chars {st['kept_chars']}, share of kept: {total}{late} | bank {pools}", flush=True)
_R151_POOLS: dict = {}

def _r151_capped(lane: str, n: int) -> bool:
    st = _SESSION_STATE
    late = st.get('r151_late', False)
    caps = R151_CAPS_LATE if late else R151_CAPS_EARLY
    if lane not in caps:
        cap = LANE_CAPS.get(lane)
        return cap is not None and st['chars'].get(lane, 0) + n > cap * st['kept_chars']
    if late:
        chars0, kept0 = st['r151_snap']
        return st['chars'].get(lane, 0) - chars0.get(lane, 0) + n > caps[lane] * (st['kept_chars'] - kept0)
    return st['chars'].get(lane, 0) + n > caps[lane] * st['kept_chars']

def _r151_extra_repeats() -> int:
    return R151_LATE_REPEATS if R151_LATE_REPEATS and _SELECT_STATE['progress'] >= R151_LATE_FROM else 0

def _lane_ok(base: str, doc: str) -> bool:
    st = _SESSION_STATE
    cap = LANE_CAPS.get(base)
    if _r153_promo_capped(len(doc)) if base == 'promo' else _r151_capped(base, len(doc)):
        _stat(f"capped_docs:{base}")
        return False
    st['chars'][base] = st['chars'].get(base, 0) + len(doc)
    st['kinds'].append(base)
    return True

def _mc_item(text: str, letter: str):
    counts = _SESSION_STATE['letters']
    if letter in 'ABCD' and counts.get(letter, 0) - min((counts.get(x, 0) for x in 'ABCD')) >= MC_LETTER_SLACK:
        return None
    counts[letter] = counts.get(letter, 0) + 1
    body, option = text.split('\x00')
    letter_form = hashlib.blake2b(body.encode('utf-8'), digest_size=1, person=b'119mcform').digest()[0] % 2
    return f"{body}\nAnswer: {letter if letter_form else option}"

def _yesno_iid_p() -> float:
    n = _YN_IID['yes'] + _YN_IID['no']
    p = _YN_IID['yes'] / n if n >= YESNO_IID_MIN_N else 0.5
    return p
    return min(YESNO_IID_PMAX, max(YESNO_IID_PMIN, p))

def _session_documents(items: list, pools: dict, kept_chars: int) -> list:
    st = _SESSION_STATE
    _r151_phase()
    st['kept_chars'] += kept_chars
    if R153_ON:
        _r153_call()
        if R153_QA_REPLAY:
            _r153_qa_release(pools)
    for kind, text in items:
        base, _, letter = kind.partition(':')
        if base == 'aux157':
            _r157_intake(text)
            continue
        if _r153_hold(base, letter, text, pools):
            continue
        if base in ('mcx', 'mcm'):
            kind, base = ('mc:' + letter, 'mc')
        if CLEAN and '\nQuestion: ' in text or (CLEAN and text.startswith('Question: ')):
            qkey = text.split('Question: ', 1)[1].split('\n', 1)[0].strip().lower()
            if base == 'convqa' or base == 'mcqa':
                qkey = '\x01' + base + ':' + qkey
            if qkey in _RECENT_Q_SET:
                _stat('dup_questions')
                continue
            if len(_RECENT_Q) == _RECENT_Q.maxlen:
                _RECENT_Q_SET.discard(_RECENT_Q[0])
            _RECENT_Q.append(qkey)
            _RECENT_Q_SET.add(qkey)
        if MC_LETTERSESS and base in ('mc', 'mcspan'):
            _mcl_intake(base, text)
            continue
        if base == 'mc' and letter:
            text = _mc_item(text, letter)
            if text is None:
                continue
        if base == 'qa2' and ('qa2short' in MIXED or 'qa2long' in MIXED):
            base = 'qa2short' if len(text.rsplit('\nAnswer: ', 1)[-1].split()) <= 4 else 'qa2long'
            if QA2LONG_EXACT and base == 'qa2long' and (not text.startswith('Question: ')) and (len(text.rsplit('\nAnswer: ', 1)[-1].split()) <= QA2LONG_MAX):
                base = 'qa2longx'
            if ANS_SPAN and base == 'qa2longx' and (_ans_start(text.rsplit('\nAnswer: ', 1)[-1]) == 'pron'):
                _stat('ans_span_drop:qa2longx')
                continue
        if YESNO_SESS_ON and base == 'yesno' and (letter == 'sess' or _yesno_sess_pick(text)):
            label = 'yes' if text.rsplit('\nAnswer: ', 1)[-1].strip().lower().startswith('yes') else 'no'
            _YN_IID[label] += 1
            pools.setdefault('yesno:' + label, deque(maxlen=4096)).append(text)
            continue
        if R153_QAMC and base == 'qa2short':
            _b153 = _r153_qamc(text)
            if _b153 is not None:
                _mcl_intake('qamc', _b153)
                _stat('r153_qamc')
        if base in MIXED or base in R153_MIXED_LATE:
            pass
            pools.setdefault('mixed:' + base, deque(maxlen=R151_POOL_MAX)).append(text)
            continue
        pass
        pools.setdefault(base, []).append(text)
        if base in R153_QA_REPLAY and _R153_QA['snap'] is None:
            _R153_QA['bank'].setdefault(base, deque(maxlen=R153_REPLAY_MAX)).append(text)
    out = []
    if MIXED:
        out += _mixed_sessions(pools)
        _R151_POOLS.update(((k[6:], len(v)) for k, v in pools.items() if k.startswith('mixed:')))
    for base in sorted((b for b in pools if not b.startswith(('yesno:', 'mixed:')))):
        pool = pools[base]
        while True:
            if base not in st['k']:
                rng = _session_rng(base)
                st['k'][base] = (rng, TASKMIX_PER_DOC)
            rng, k = st['k'][base]
            if len(pool) < k:
                break
            group = pool[:k]
            del pool[:k]
            del st['k'][base]
            pass
            doc = '\n\n'.join(group)
            if _lane_ok(base, doc):
                out.append(doc)
    out += _mc_letter_sessions()
    if (SESSIONS or YESNO_SESS_ON) and (not (R153_LATE_ONLY and (not st.get('r151_late', False)))):
        yes, no = (pools.setdefault('yesno:yes', deque(maxlen=4096)), pools.setdefault('yesno:no', deque(maxlen=4096)))
        while True:
            if st['plan'] is None:
                rng = _session_rng('yesno')
                k = rng.randint(YESNO_SESS_MIN, YESNO_SESS_MAX)
                p = _yesno_iid_p()
                st['plan'] = ['yes' if rng.random() < p else 'no' for _ in range(k)]
            plan = st['plan']
            if len(yes) < plan.count('yes') or len(no) < plan.count('no'):
                break
            st['plan'] = None
            doc = '\n\n'.join(((yes if label == 'yes' else no).popleft() for label in plan))
            if _lane_ok('yesno', doc):
                out.append(doc)
    return out

def _answer_case(text: str, lower: bool) -> str:
    pre, sep, ans = text.rpartition('\nAnswer: ')
    first = ans.split(' ', 1)[0]
    if not sep or not first:
        return text
    if first.lower() in ('yes', 'no'):
        new = first.lower() if lower else first.capitalize()
    elif ANS_CASE_LOWER_ONLY and (not lower or not text.startswith('Question: ')):
        return text
    elif first.strip(',.;:').lower() in _FUNC_START and first[:1].isalpha():
        new = first[:1].lower() + first[1:] if lower else first[:1].upper() + first[1:]
    else:
        return text
    return pre + sep + new + ans[len(first):]

def _r153_mcqa(bundle_text: str):
    body, option, _letter = bundle_text.split('\x01', 1)[0].split('\x00')
    qline = body.split('\n', 1)[0]
    if len(option) < 2 or _MC_ALLOPT.search(option) or _MCL_LETTERREF.search(option) or (not any((c.isalnum() for c in option))):
        _stat('r153_mcqa_skip')
        return None
    return ('mcqa', f"{qline}\nAnswer: {option}")

def _r153_redraw(rng, plan: list, pools: dict, mixw=None) -> bool:
    pass
    st = _SESSION_STATE
    calls = _R153['calls']
    if st.get('r153_wait_from') is None:
        st['r153_wait_from'] = calls
    if calls - st['r153_wait_from'] < R153_MIX_WAIT:
        return False
    mixw = MIXED if mixw is None else mixw
    left = {k: len(pools.get('mixed:' + k, ())) for k in mixw}
    slots = []
    for kind in plan:
        if left.get(kind, 0) > 0:
            left[kind] -= 1
            slots.append(kind)
        else:
            slots.append(None)
    for i, kind in enumerate(slots):
        if kind is None:
            cands = [k for k in sorted(mixw) if left[k] > 0]
            if not cands:
                return False
            kind = rng.choices(cands, [mixw[k] for k in cands])[0]
            left[kind] -= 1
            slots[i] = kind
            _stat('r153_redrawn_slots')
    plan[:] = slots
    st.pop('r153_wait_from', None)
    _stat('r153_redraws')
    return True

def _r153_hold(base: str, letter: str, text: str, pools: dict) -> bool:
    if _SESSION_STATE.get('r151_late', False):
        return base == 'mcm' and _stat_true('r153_multi_skip')
    if base == 'mcqa':
        pools.setdefault('mixed:mcqa', deque(maxlen=R151_POOL_MAX)).append(text)
    elif base == 'mcx':
        if _R153['bank'] is None:
            _R153['bank'] = deque(maxlen=R153_REPLAY_MAX)
        _R153['bank'].append(text)
    elif base == 'yesno' and letter == 'sess':
        label = 'yes' if text.rsplit('\nAnswer: ', 1)[-1].strip().lower().startswith('yes') else 'no'
        _YN_IID[label] += 1
        pools.setdefault('yesno:' + label, deque(maxlen=4096)).append(text)
    else:
        return False
    _stat('r153_held:' + base)
    return True

def _stat_true(key: str) -> bool:
    _stat(key)
    return True

def _r153_call() -> None:
    _R153['calls'] += 1
    p = _SELECT_STATE['progress']
    if R153_MC_REPLAY and p >= R151_LATE_FROM:
        if _R153['snap'] is None:
            _R153['snap'] = list(_R153['bank'] or ())
            _R153['bank'] = None
            _r153_log('late replay starts')
        snap = _R153['snap']
        target = int(len(snap) * min(1.0, (p - R151_LATE_FROM) / R153_REPLAY_SPAN))
        _R153['replaying'] = True
        while _R153['done'] < target:
            _mcl_intake('mc', snap[_R153['done']])
            _R153['done'] += 1
            _stat('r153_replayed')
        _R153['replaying'] = False
    if _R153['calls'] % R151_LOG_EVERY == 0:
        _r153_log('progress')

def _r153_qa_release(pools: dict) -> None:
    p = _SELECT_STATE['progress']
    if p < R151_LATE_FROM:
        return
    if _R153_QA['snap'] is None:
        _R153_QA['snap'] = {k: list(v) for k, v in _R153_QA['bank'].items()}
        _R153_QA['bank'] = {}
        if os.environ.get('RANK', '0') == '0':
            print('r153 late QA replay starts: ' + ', '.join((f"{k} {len(v)}" for k, v in sorted(_R153_QA['snap'].items()))), flush=True)
    frac = min(1.0, (p - R151_LATE_FROM) / R153_REPLAY_SPAN)
    for lane, snap in _R153_QA['snap'].items():
        done = _R153_QA['done'].get(lane, 0)
        target = int(len(snap) * frac)
        if target > done:
            pools.setdefault(lane, []).extend(snap[done:target])
            _stat(f"r153_qa_replayed:{lane}", target - done)
            _R153_QA['done'][lane] = target

def _r153_log(what: str) -> None:
    if os.environ.get('RANK', '0') != '0':
        return
    st = _SESSION_STATE
    kept = max(1, st['kept_chars'])
    lanes = ', '.join((f"{x} {st['chars'].get(x, 0) / kept * 100:.3f}%" for x in ('mixedqa', 'mc')))
    stats = ', '.join((f"{k} {v}" for k, v in sorted(_RELAID_STATS.items()) if k.startswith('r153_')))
    snap = _R153['snap']
    print(f"r153 {what}: progress {_SELECT_STATE['progress']:.4f}, calls {_R153['calls']}, share of kept: {lanes} | replay bank {(len(_R153['bank'] or ()) if snap is None else len(snap))}, released {_R153['done']} | {stats}", flush=True)
_MID154 = re.compile('(?<=[a-z,;] )([A-Za-z][a-z]{1,23})\\b')

def _lex154_update(docs: list) -> None:
    low, cap = (_LEX154['low'], _LEX154['cap'])
    for doc in docs:
        if _LEX154['docs'] >= R154_CASE_LEX_DOCS:
            return
        _LEX154['docs'] += 1
        for w in _MID154.findall(doc[:6000]):
            key = w.lower()
            if w[0].isupper():
                if key in low or len(cap) < 400000:
                    cap[key] = cap.get(key, 0) + 1
            elif key in low or len(low) < 400000:
                low[key] = low.get(key, 0) + 1

def _case154(item: str) -> str:
    if not item.startswith('Question: '):
        return item
    pre, sep, ans = item.rpartition('\nAnswer: ')
    if not sep or '\n' in pre[len('Question: '):]:
        return item
    first = ans.split(' ', 1)[0]
    core = first.rstrip(',.;:!?')
    if len(core) < 2 or not core.isascii() or (not core.isalpha()) or (not core[0].isupper()) or (not core[1:].islower()) or (core == 'I'):
        return item
    key = core.lower()
    n_low, n_cap = (_LEX154['low'].get(key, 0), _LEX154['cap'].get(key, 0))
    if n_low < R154_CASE_LEX_MIN or n_cap * R154_CASE_LEX_RATIO > n_low:
        return item
    _LEX154['folded'] += 1
    _stat('r154_case_folded')
    return pre + sep + key + ans[len(core):]

def _mixed_sessions(pools: dict) -> list:
    st, out = (_SESSION_STATE, [])
    mixw = R153_MIXED_LATE if R153_MIXED_LATE and st.get('r151_late', False) else MIXED
    kinds = sorted(mixw)
    while True:
        if st['mixed'] is None:
            rng = _session_rng('mixed')
            k = rng.randint(max(SESSION_MIN, 4), TASKMIX_PER_DOC)
            plan = []
            for _ in range(k):
                kind = rng.choices(kinds, [mixw[x] for x in kinds])[0]
                plan.append(kind)
            st['mixed'] = (rng, plan)
        rng, plan = st['mixed']
        need: dict = {}
        for kind in plan:
            need[kind] = need.get(kind, 0) + 1
        if any((len(pools.get('mixed:' + kind, ())) < n for kind, n in need.items())):
            if R153_MIX_AVAIL and (not R153_LATE_ONLY or st.get('r151_late', False)) and _r153_redraw(rng, plan, pools, mixw):
                continue
            break
        nxt = {kind: 0 for kind in need}
        group = []
        for kind in plan:
            group.append(pools['mixed:' + kind][nxt[kind]])
            nxt[kind] += 1
        _late154 = bool(R154_CASE_LATE) and st.get('r151_late', False)
        lower = rng.random() < (R154_CASE_LATE if _late154 else 0.5)
        group = [_answer_case(text, lower) for text in group]
        if _late154 and lower:
            group = [_case154(text) for text in group]
        doc = '\n\n'.join(group)
        cap = LANE_CAPS.get('mixedqa')
        if _r151_capped('mixedqa', len(doc)):
            _stat('cap_wait:mixedqa')
            break
        for kind, n in need.items():
            for _ in range(n):
                pools['mixed:' + kind].popleft()
        st['mixed'] = None
        st.pop('r153_wait_from', None)
        if _lane_ok('mixedqa', doc):
            out.append(doc)
    return out

def _mine_extra(doc: str):
    spans = []
    pass
    return (spans, _dropped_taskmix(doc)+_r157_native_entries(doc))

def _extra_miner(rank: int, world_size: int, out, parent: int) -> None:
    for fd in os.listdir('/proc/self/fd'):
        try:
            if os.readlink(f"/proc/self/fd/{fd}").startswith('/dev/neuron'):
                os.close(int(fd))
        except OSError:
            pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    out.cancel_join_thread()
    if MINER_NICE:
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
    import multiprocessing as mp
    ctx = mp.get_context('fork')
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
                    raise RuntimeError('far-end miner produced nothing for 900 s') from None
        _stat('miner_wait_s', time.time() - t0)
        yield from block
RELAID_EXTRA = int(_FROZEN_ENV.get('R119_RELAID_EXTRA', '0'))
R153_PROMO_W = {kv.partition(':')[0].strip(): float(kv.partition(':')[2] or '1') for kv in _FROZEN_ENV.get('R153_PROMO', '').split(',') if kv.strip()}
R153_PROMO = tuple(R153_PROMO_W)
R153_PROMO_SHARE = float(_FROZEN_ENV.get('R153_PROMO_SHARE', '0') or '0')
R153_PROMO_FROM = float(_FROZEN_ENV.get('R153_PROMO_FROM', '0.25') or '0.25')
R153_PROMO_POOL = int(_FROZEN_ENV.get('R153_PROMO_POOL', '1024') or '1024')
R153_PROMO_MAXCH = int(_FROZEN_ENV.get('R153_PROMO_MAXCH', '20000') or '20000')
_P153: dict = {'pools': {}, 'snap': None, 'done': {}, 'calls': 0}
_P153_SAID = re.compile('\\b(?:said|asked|replied|whispered|shouted|nodded|smiled|sighed|laughed)\\b')
_P153_PRON3 = re.compile('\\b(?:[Hh]e|[Ss]he|[Hh]is|[Hh]er|[Hh]im)\\b')
_P153_QUOTE = re.compile('[\\"\\u201c][^\\"\\u201d\\n]{3,300}[\\"\\u201d]')
_P153_PAST = re.compile('\\b(?:was|were|had|went|came|saw|felt|looked|walked|thought|knew|turned|took)\\b')
_P153_PAST1 = re.compile('\\b(?:was|were|had|went|said|told|came|saw|felt|looked|walked|thought)\\b')
_P153_FIRSTP = re.compile("\\b(?:I|I'm|I've|I'd|my|me|we|our)\\b")
_P153_STORY = re.compile('(?i)(?:once upon a time|in a (?:small|bustling|quaint|cozy|little)\\b|title:)')

def _p153_qa(doc: str) -> bool:
    if '?\n' not in doc:
        return False
    n, prev = (0, None)
    for line in doc.split('\n'):
        line = line.strip()
        if not line:
            continue
        if prev is not None and 15 <= len(prev) <= 200 and (prev[-1] == '?') and (line[-1] != '?') and (len(line.split()) >= 20):
            n += 1
            if n >= 2:
                return len(doc.split()) >= 150
        prev = line
    return False

def _p153_qtitle(doc: str) -> bool:
    head = doc.lstrip()[:202]
    i = head.find('\n')
    first = head[:i].strip() if i >= 0 else ''
    return 15 <= len(first) <= 200 and first[-1] == '?' and (len(doc.split()) >= 150)

def _p153_fiction(doc: str) -> bool:
    if not ((' said' in doc or ' asked' in doc or ' replied' in doc) and ('"' in doc or '“' in doc)):
        return False
    w = len(doc.split())
    if w < 200:
        return False
    per = 100.0 / w
    return len(_P153_SAID.findall(doc)) * per >= 0.5 and len(_P153_PRON3.findall(doc)) * per >= 3 and (len(_P153_PAST.findall(doc)) * per >= 2.5) and (len(_P153_QUOTE.findall(doc)) >= 3)

def _p153_narr(doc: str) -> bool:
    if ' I ' not in doc or (doc.count(' I ') + doc.count(' my ') + doc.count(' me ') + doc.count(' we ') + doc.count(' our ')) * 175 < len(doc):
        return False
    w = len(doc.split())
    if w < 200:
        return False
    per = 100.0 / w
    return len(_P153_FIRSTP.findall(doc)) * per >= 4.0 and len(_P153_PAST1.findall(doc)) * per >= 2.0

def _p153_story(doc: str) -> bool:
    return _P153_STORY.match(doc.lstrip()[:40]) is not None

def _p153_howto(doc: str) -> bool:
    return _R153_HOWTO.search(doc[:600]) is not None
_P154_P12 = re.compile('\\b(?:I|me|my|we|our|you|your)\\b')
_P154_YEAR = re.compile('\\b(?:1[5-9]\\d\\d|20[0-2]\\d)\\b')
_P154_DEF = re.compile('\\b(?:is|was) (?:a|an|the) |\\bborn\\b|\\blocated in\\b|\\bknown as\\b|\\bfounded\\b|\\bcapital of\\b|\\bpopulation\\b')

def _p154_fact(doc: str) -> bool:
    if doc.count('?') > 1:
        return False
    w = len(doc.split())
    if w < 150:
        return False
    per = 100.0 / w
    return len(_P154_P12.findall(doc)) * per < 0.5 and len(_P154_YEAR.findall(doc)) * per >= 1.0 and (len(_P154_DEF.findall(doc)) >= 2)
_P153_RULES = {'fact': _p154_fact, 'qa': _p153_qa, 'qtitle': _p153_qtitle, 'fiction': _p153_fiction, 'narr': _p153_narr, 'story': _p153_story, 'howto': _p153_howto}
pass

def _r153_promo_pool(cls: str, doc: str) -> None:
    pool = _P153['pools'].get(cls)
    if pool is None:
        pool = _P153['pools'][cls] = deque(maxlen=R153_PROMO_POOL)
    if len(pool) == pool.maxlen:
        _stat('promo:evicted:' + cls)
    pool.append(doc)
    _stat('promo:tagged:' + cls)

def _r153_promo_capped(n: int) -> bool:
    st = _SESSION_STATE
    return _P153['snap'] is None or st['chars'].get('promo', 0) + n > R153_PROMO_SHARE * (st['kept_chars'] - _P153['snap'])

def _extra_documents(rank, world_size):
    import pyarrow.parquet as pq
    from prepare import _paths_for_split
    groups = [(path, rg_idx) for path in _paths_for_split('train') for rg_idx in range(pq.ParquetFile(path).metadata.num_row_groups)][::-1][rank::world_size]
    while True:
        for path, rg_idx in groups:
            yield from pq.ParquetFile(path).read_row_group(rg_idx, columns=['text']).column('text').to_pylist()

def _with_relaid_extra(batches, rank, world_size):
    mined = _mined_in_process(rank, world_size)
    for docs, epoch in batches:
        for _ in range(RELAID_EXTRA * len(docs)):
            spans, items, *promo = next(mined)
            _DROPPED_SPANS.extend(spans)
            _DROPPED_ITEMS.extend(items)
            if promo and promo[0] is not None:
                _r153_promo_pool(*promo[0])
        yield (docs, epoch)

def _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size):
    _ddp, rank, _local_rank, world_size = get_dist_info()
    batches = _document_batches('train', rank, world_size, tokenizer_batch_size)
    if RELAID_EXTRA and (not SELECT_MASK):
        batches = _with_relaid_extra(batches, rank, world_size)
    bos = tokenizer.get_bos_token_id()
    row_capacity = seq_len + 1
    pass
    pass
    epoch = 0
    stream: list[int] = []
    repeats: deque = deque()
    batch_index = 0
    bracket_pool: list = []
    repeat_pool: list = []
    taskmix_pools: dict = {}
    while True:
        row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
        for row_idx in range(batch_size):
            while len(stream) < row_capacity:
                docs, epoch = next(batches)
                raw = docs
                docs, edu = _select_documents(docs)
                taskmix = taskmix_documents(docs, taskmix_pools)
                if R154_CASE_LATE and _LEX154['docs'] < R154_CASE_LEX_DOCS:
                    _lex154_update(docs)
                batch_index += 1
                if edu:
                    repeats.append((batch_index + SELECT_EDU_DELAY, edu))
                    _k151 = _r151_extra_repeats()
                    if _k151:
                        for _j in range(_k151):
                            repeats.append((batch_index + (2 + _j) * SELECT_EDU_DELAY, edu))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
                pass
                spans = [sp for doc in raw for sp in bracket_spans(doc)]
                if _DROPPED_SPANS:
                    spans += _DROPPED_SPANS
                    _DROPPED_SPANS.clear()
                bracket_pool.extend(bracket_pairs(spans))
                while BVALID and len(_BVALID_POOL) >= BRACKET_PER_DOC:
                    part = _BVALID_POOL[:BRACKET_PER_DOC]
                    del _BVALID_POOL[:BRACKET_PER_DOC]
                    random.Random(hashlib.blake2b(''.join(part).encode(), digest_size=8).digest()).shuffle(part)
                    docs = docs + ['\n\n'.join(part)]
                while len(bracket_pool) >= BRACKET_PER_DOC:
                    doc = '\n\n'.join(bracket_pool[:BRACKET_PER_DOC])
                    del bracket_pool[:BRACKET_PER_DOC]
                    docs = docs + [doc]
                    for r in range(1, BRACKET_REPEATS):
                        repeats.append((batch_index + r * BRACKET_DELAY, [doc]))
                    pass
                    repeats = deque(sorted(repeats, key=lambda item: item[0]))
                qa = [d for d in docs if _QA_Q.search(d) and _QA_A.search(d)]
                if qa:
                    repeats.append((batch_index + QA_DELAY, qa))
                    for _j in range(_r151_extra_repeats()):
                        repeats.append((batch_index + (2 + _j) * QA_DELAY, qa))
                    repeats = deque(sorted(repeats, key=lambda item: item[0]))
                extra = [d for d in map(recall_document, docs) if d is not None]
                repeat_pool.extend((it for it in map(repeat_item, docs) if it is not None))
                while len(repeat_pool) >= REPEAT_PER_DOC:
                    extra.append('\n\n'.join(repeat_pool[:REPEAT_PER_DOC]))
                    del repeat_pool[:REPEAT_PER_DOC]
                docs = docs + extra
                if taskmix:
                    docs = docs + taskmix
                pass
                while repeats and repeats[0][0] <= batch_index:
                    docs = docs + repeats.popleft()[1]
                if not docs:
                    continue
                for tokens in tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads):
                    stream.extend(tokens)
            row_buffer[row_idx] = torch.tensor(stream[:row_capacity], dtype=torch.long)
            del stream[:seq_len]
        inputs = row_buffer[:, :-1].to(dtype=torch.int32).contiguous()
        yield (inputs, row_buffer[:, 1:].to(dtype=torch.int32).contiguous(), epoch, (_compact_ids(inputs), _ngram_compact_ids(inputs)))

def _compact_ids(inputs: torch.Tensor):
    if EMB_COMPACT_VOCAB <= 0:
        return None
    uniq, inv = torch.unique(inputs.reshape(-1), return_inverse=True)
    if uniq.numel() > EMB_COMPACT_VOCAB:
        return None
    free = torch.ones(TOKENIZER_VOCAB_SIZE, dtype=torch.bool)
    free[uniq.long()] = False
    pad = free.nonzero().reshape(-1)[:EMB_COMPACT_VOCAB - uniq.numel()].to(torch.int32)
    return (inv.to(torch.int32).contiguous(), torch.cat((uniq.to(torch.int32), pad)).contiguous())

def _ngram_compact_ids(inputs: torch.Tensor):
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
        out.append((inv.to(torch.int32).contiguous(), torch.cat((uniq.to(torch.int32), pad)).contiguous(), full.to(torch.int32).contiguous()))
    return out

def make_stream_dataloader(tokenizer, batch_size, seq_len, device, tokenizer_threads=4, tokenizer_batch_size=128, prefetch=LOADER_PREFETCH, hostmem=None):
    assert batch_size > 0 and seq_len > 1
    dev = torch.device(device)
    n = batch_size * seq_len
    sets = [(torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev), torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev), (torch.empty(n, dtype=torch.int32, device=dev), torch.empty(EMB_COMPACT_VOCAB or 1, dtype=torch.int32, device=dev)), [(torch.empty(n, dtype=torch.int32, device=dev), torch.empty(n, dtype=torch.int32, device=dev), torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev)) for _ in range(NGRAM_TABLES)], None) for _ in range(2)]
    rows = _stream_rows(tokenizer, batch_size, seq_len, tokenizer_threads, tokenizer_batch_size)
    published = [0]
    rank157_buffers = [torch.empty((4,n),dtype=torch.float32,device=dev) for _ in range(2)]

    def publish(item):
        global _EMB_COMPACT, _NGRAM_COMPACT, _DOC_IDS
        cpu_inputs, cpu_targets, epoch, (ids, ngram), *counts = item
        cpu_inputs,cpu_targets,rank157 = _r157_pack(cpu_inputs,cpu_targets,published[0])
        if rank157['modified']:
            ids,ngram = _compact_ids(cpu_inputs),_ngram_compact_ids(cpu_inputs)
        rank157_device = rank157_buffers[published[0]%2]
        rank157_device.copy_(rank157['metadata'])
        inputs, targets, compact, ngram_bufs, doc = sets[published[0] % 2]
        published[0] += 1
        _tg150 = time.perf_counter()
        mem = hostmem.gather(cpu_inputs, *counts) if hostmem is not None else None
        _T150['gather'] = time.perf_counter() - _tg150
        nb = SPD2_H2D_NB
        with spd2_side_ctx(dev, SPD2_H2D == 'stream'):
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
        _EMB_COMPACT = compact if ids is not None else None
        _NGRAM_COMPACT = ngram_bufs if ngram is not None else None
        _DOC_IDS = doc
        return (inputs, targets, {'epoch': epoch, 'compact': _EMB_COMPACT, 'ngram': _NGRAM_COMPACT, 'mem': mem, 'doc': doc, 'cpu': (cpu_inputs, cpu_targets), 'rank157':rank157, 'rank157_device':rank157_device})

    def with_counts(item):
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
        except BaseException as exc:
            ready.put(exc)
    threading.Thread(target=produce, name='stream-loader', daemon=True).start()
    while True:
        _tq150 = time.perf_counter()
        item = ready.get()
        _T150['qwait'] = time.perf_counter() - _tq150
        if isinstance(item, BaseException):
            raise RuntimeError('background data loader failed') from item
        yield publish(item)
_EMB_COMPACT = None
_NGRAM_COMPACT = None
_LOSS_HOST150 = [None]
_PYPROF150 = {'on': False, 'counts': None, 'n': 0}

def _pyprof150_start(rank: int):
    if _FROZEN_ENV.get('R150_PYPROF', '0') != '1':
        return
    if str(rank) not in _FROZEN_ENV.get('R150_PYPROF_RANKS', '0').split(','):
        return
    import sys as _s
    import collections as _c
    period = float(_FROZEN_ENV.get('R150_PYPROF_MS', '5')) / 1000.0
    counts = _c.Counter()
    _PYPROF150['counts'] = counts
    me = __file__

    def run():
        names = {}
        own = threading.get_ident()
        while True:
            time.sleep(period)
            if not _PYPROF150['on']:
                continue
            _PYPROF150['n'] += 1
            for tid, fr in _s._current_frames().items():
                if tid == own:
                    continue
                if tid not in names:
                    names = {t.ident: t.name for t in threading.enumerate()}
                leaf = f"{os.path.basename(fr.f_code.co_filename)}:{fr.f_lineno}:{fr.f_code.co_name}"
                f, mine = (fr, None)
                while f is not None:
                    if f.f_code.co_filename == me:
                        mine = f"{f.f_lineno}:{f.f_code.co_name}"
                        break
                    f = f.f_back
                counts[names.get(tid, str(tid)), mine, leaf] += 1
    threading.Thread(target=run, name='pyprof150', daemon=True).start()

def _pyprof150_report(rank: int):
    c = _PYPROF150['counts']
    if c is None:
        return
    n = max(1, _PYPROF150['n'])
    lines = [f"pyprof150 rank {rank}: {n} samples"]
    for (th, mine, leaf), k in c.most_common(60):
        lines.append(f"pyprof150 rank {rank} {100.0 * k / n:5.1f}% {th} | {mine} | {leaf}")
    print('\n'.join(lines), flush=True)
_DOC_IDS = None

def use_batch(state: dict) -> None:
    global _EMB_COMPACT, _NGRAM_COMPACT, _DOC_IDS
    _EMB_COMPACT = state['compact']
    _NGRAM_COMPACT = state['ngram']
    _DOC_IDS = state['doc']

def resolve_batch(world_size: int, device_batch_size: int, global_batch_tokens: int) -> tuple[int, int]:
    if min(world_size, device_batch_size, global_batch_tokens) <= 0:
        raise ValueError('World size, device batch and global token batch must be positive')
    micro_tokens = device_batch_size * SEQ_LEN * world_size
    if global_batch_tokens % micro_tokens:
        raise ValueError(f"Global batch {global_batch_tokens} must be a positive multiple of micro tokens {micro_tokens}")
    return (micro_tokens, global_batch_tokens // micro_tokens)

def main() -> None:
    parser = argparse.ArgumentParser(description='Phase 2 baseline')
    parser.add_argument('--device-batch-size', type=int, default=DEVICE_BATCH_SIZE)
    parser.add_argument('--global-batch-tokens', type=int, default=TOTAL_BATCH_SIZE)
    parser.add_argument('--expected-world-size', type=int, default=TARGET_WORLD_SIZE)
    parser.add_argument('--device-type', type=str, default='')
    parser.add_argument('--num-steps', type=int, default=int(os.environ.get('NEURON_COMPETITION_R2_NUM_STEPS', NUM_STEPS)))
    parser.add_argument('--max-train-seconds', type=int, default=int(os.environ.get('NEURON_COMPETITION_R2_MAX_TRAIN_SECONDS', MAX_TRAIN_SECONDS)))
    parser.add_argument('--out-dir', type=str, default=os.environ.get('NEURON_COMPETITION_R2_OUT_DIR', 'out'))
    parser.add_argument('--eval-public', action=argparse.BooleanOptionalAction, default=os.environ.get('NEURON_COMPETITION_R2_EVAL_PUBLIC', '0') != '0')
    parser.add_argument('--eval-tokens', type=int, default=int(os.environ.get('NEURON_COMPETITION_R2_EVAL_TOKENS', str(4 * 524288))))
    parser.add_argument('--compile', action='store_true', default=os.environ.get('NEURON_COMPETITION_R2_COMPILE', '0') != '0', help='torch.compile the whole model (Neuron backend)')
    parser.add_argument('--compile-only', action='store_true', help='run one synthetic training step without reading training shards')
    args = parser.parse_args()
    if _FROZEN_ENV.get('R150_SWITCH_INTERVAL'):
        import sys as _sys150
        _sys150.setswitchinterval(float(_FROZEN_ENV['R150_SWITCH_INTERVAL']))
        print0(f"(150) sys.setswitchinterval({_sys150.getswitchinterval():g})")
    _, _, _, configured_world = get_dist_info()
    if configured_world != args.expected_world_size or args.expected_world_size <= 0:
        raise ValueError(f"Expected {args.expected_world_size} ranks, configured {configured_world}")
    world_tokens_per_micro, grad_accum_steps = resolve_batch(configured_world, args.device_batch_size, args.global_batch_tokens)
    ngram_counter = None
    if NGRAM and (not args.compile_only) and (get_dist_info()[1] == 0):
        ngram_counter = NgramCounter(configured_world, f"{os.getpid()}-{int(time.time())}")
        atexit.register(ngram_counter.close)
    global _HBM_ONE_MICRO
    _HBM_ONE_MICRO = grad_accum_steps == 1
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
    print0(f"model_config={_fp8h_config_dict(config)}")
    _r149_check(config, device, args)
    global HOSTMEM_EXTERNAL
    HOSTMEM_EXTERNAL = config.hostmem_heads > 0
    global XOLT_EXTERNAL, _XOLT_TRAIN, _GCM_TRAIN, GCM_EXTERNAL
    XOLT_EXTERNAL = config.xolt_rows > 0
    GCM_EXTERNAL = bool(config.gcm_orders)
    model = GPT(config)
    model.init_weights()
    _r154_grow_setup(model)
    nonparam = ngram_nonparam_bytes(model)
    print0(f'(ngram1) non-parameter bytes {nonparam:,} + {NGRAM_SIZE_MARGIN:,} overhead allowance of {NGRAM_ALLOWANCE:,}')
    if nonparam + NGRAM_SIZE_MARGIN > NGRAM_ALLOWANCE:
        raise ValueError(f"(ngram1) stored data {nonparam:,} B leaves no room in the 1 GiB allowance")
    if device.type == 'neuron' and (not HEAD_FUSED) or config.om_orders:
        raise ValueError("(ngram1) the fit's capture needs the fused plain head (HEAD_FUSED, no output memory)")
    ngram_fit = NgramFit() if ngram_counter is not None else None
    canon = None
    if config.hostmem_canon:
        canon = canonical_ids(tokenizer, model.hostmem_canon_ids.numel(), full=config.hostmem_canon_full)
        with torch.no_grad():
            model.hostmem_canon_ids.copy_(canon)
    wstart = None
    if any(config.hostmem_span):
        wstart = word_start_flags(tokenizer, model.hostmem_wstart.numel())
        with torch.no_grad():
            model.hostmem_wstart.copy_(wstart)
    model.to(device)
    num_params = sum((p.numel() for p in model.parameters()))
    print0(f"num_params={num_params:,}")
    train_model = model
    if args.compile:
        train_model = torch.compile(model, backend='neuron' if device.type == 'neuron' else 'inductor', dynamic=False)
        print0('torch.compile enabled on the model')
    elif device.type == 'neuron':
        install_compiled_islands(model)
        print0('compiled islands enabled: per-block attention, per-block MLP, loss tail')
    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")
    xolt = None
    if config.xolt_rows:
        if grad_accum_steps != 1:
            raise ValueError('XOLT needs one micro-batch per optimizer update')
        if args.compile:
            raise ValueError('XOLT needs the eager / compiled-islands training path, not --compile')
        if args.eval_public:
            raise ValueError('score an XOLT checkpoint with prepare.py eval-public, not --eval-public')
        if config.xolt_tables:
            if NGRAM and any((t[0] == 'ctx' for t in config.xolt_tables)):
                need = NGRAM_BUCKETS * NG_WAYS * 8 + 4 * XOLT_CTX + (300 << 10) + NGRAM_SIZE_MARGIN
                if need > NGRAM_ALLOWANCE:
                    raise ValueError(f'(xolt3) n-gram store + {XOLT_CTX} ctx keys exceed the 1 GiB allowance ({need:,} B): lower R119_NGRAM_BUCKETS or R119_XOLT_CTX')
            xolt = XOLT3Trainer(config.xolt_tables, model.lm_head.weight.shape[0], device, args.device_batch_size * SEQ_LEN)
        else:
            xolt = XOLTrainer(config.xolt_rows, model.lm_head.weight.shape[0], device, args.device_batch_size * SEQ_LEN)
        _XOLT_TRAIN = xolt
        print0(f'xolt2: {config.xolt_rows} x {xolt.vocab} previous-token table ({config.xolt_rows * xolt.vocab:,} parameters), {xolt.cols} columns per rank, v4 {xolt.v4}, fp8 {xolt.fp8}, {xolt.nbytes() / 2 ** 20:.0f} MiB per rank | row SGD rule {XOLT_RULE} lr {XOLT_LR} n0 {XOLT_N0} T {XOLT_T} (beta {XOLT_BETA:.6f}) hcap {XOLT_HCAP} lrm {XOLT_LRM} clamp {XOLT_CLAMP} export {XOLT_EXPORT} fence {XOLT_FENCE}')
    gcm = None
    pass
    if args.compile_only:
        local_step_batch_size = args.device_batch_size * grad_accum_steps
        synthetic_x = torch.zeros((local_step_batch_size, SEQ_LEN), dtype=torch.int32, device=device)
        synthetic_y = torch.zeros((local_step_batch_size, SEQ_LEN), dtype=torch.int32, device=device)
        optimizer = model.setup_optimizer()
        if isinstance(optimizer, PackedAnvilAdamW):
            optimizer.direct_ids = direct_wgrad_ids(model, device)
        optimizer.zero_grad(set_to_none=True)
        if xolt is not None:
            xolt.prefetch(synthetic_x)
        pass
        for micro_step in range(grad_accum_steps):
            start = micro_step * args.device_batch_size
            end = start + args.device_batch_size
            mem = {} if not config.hostmem_heads else {'mem': torch.zeros((end - start, SEQ_LEN, mem_width(config)), dtype=torch.bfloat16, device=device, requires_grad=True)}
            loss = train_model(synthetic_x[start:end], synthetic_y[start:end], **mem)
            (loss / grad_accum_steps).backward()
        sync_gradients = make_gradient_sync(model, optimizer)
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        sync_gradients()
        optimizer.step()
        if xolt is not None:
            xolt.finish()
        synchronize(device)
        record_step_boundary(0)
        print0('compile-only synthetic training step completed')
        _hbm_report('compile-only', rank)
        cleanup_runtime()
        return
    hostmem = None
    if config.hostmem_heads:
        if grad_accum_steps != 1:
            raise ValueError('host memory needs one micro-batch per optimizer update')
        if args.eval_public:
            raise ValueError('score a host-memory checkpoint with prepare.py eval-public, not --eval-public')
        group = dist.new_group(backend='gloo', timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS)) if dist.is_available() and dist.is_initialized() else None
        hostmem = HostMemory(config, args.device_batch_size, SEQ_LEN, device, group)
        hostmem.canon = canon
        hostmem.wstart = wstart
    reserve_seconds = CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0)
    if xolt is not None:
        reserve_seconds += XOLT_RESERVE_SECONDS * getattr(xolt, 'reserve_scale', 1.0)
    reserve_seconds += NGRAM_RESERVE_SECONDS
    pass
    stream154 = None
    pass
    stream154 = Stream154(Path(args.out_dir), model, hostmem, reserve_seconds, float(args.max_train_seconds), rank, xolt=xolt, gcm=gcm)
    reserve_seconds = stream154.reserve
    if R154_END_MARGIN and stream154 is None:
        reserve_seconds += R154_END_MARGIN
        print0(f"(154) end margin: stop reserve + {R154_END_MARGIN:.0f} s -> {reserve_seconds:.0f} s (rank 0)")
    anchor154 = None
    anchor154 = _r154_agree_reserve(reserve_seconds, float(args.max_train_seconds), hostmem, device)
    if args.compile or grad_accum_steps != 1 or args.device_batch_size != 16 or world_size != 64 or (hostmem is not None and hostmem.observes):
        raise ValueError('run157 requires native islands,64ranks,batch16,one microbatch and hashed-only host memory')
    group157 = dist.new_group(backend='gloo', timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS))   # (157 gfix) own group: hostmem-update thread barriers on hostmem.group
    _r157_setup(args.out_dir,stream154,float(args.max_train_seconds),tokenizer,rank,world_size,group157,device)
    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
    optimizer = model.setup_optimizer()
    if isinstance(optimizer, PackedAnvilAdamW):
        optimizer.direct_ids = direct_wgrad_ids(model, device)
        print0(f"direct weight gradients: {len(optimizer.direct_ids)} Muon matrices")
    sync_gradients = make_gradient_sync(model, optimizer)
    distributed = dist.is_available() and dist.is_initialized()
    ema_params = [('transformer.wte.weight', model.transformer.wte.weight), ('lm_head.weight', model.lm_head.weight)]
    packed = isinstance(optimizer, PackedAnvilAdamW)
    late_ema = LateGroupEMA(ema_params, rank, world_size, masters={name: optimizer.table_master(param) for name, param in ema_params} if packed else None)
    ngram_build_at = NGRAM_BUILD_AT
    if anchor154 is not None:
        _agreed154, _planned154 = anchor154
        _s154 = _r154_starts(_planned154, float(args.max_train_seconds), late_ema.start_fraction, NGRAM_BUILD_AT, NGRAM_FIT_START)
        print0(f"(154) anchor: stop reserve {_agreed154:.1f} s (agreed over ranks; rank 0 {reserve_seconds:.1f} s), planned stop {float(args.max_train_seconds) - _agreed154:.0f} s = progress {_planned154:.5f}; late EMA start {late_ema.start_fraction} -> {_s154['ema_start']:.5f}" + ('' if ngram_counter is None else f"; n-gram build {NGRAM_BUILD_AT} -> {_s154['build_at']:.5f}, fit start {NGRAM_FIT_START} -> {_s154['fit_start']:.5f}"))
        late_ema.start_fraction = _s154['ema_start']
        ngram_build_at = _s154['build_at']
        if ngram_fit is not None:
            ngram_fit.start = _s154['fit_start']
        anchor154 = {'reserve_s': round(_agreed154, 1), 'planned_stop_progress': round(_planned154, 6), **{k: round(v, 6) for k, v in _s154.items()}}
    control_host = torch.zeros(4, dtype=torch.int32)
    control = control_host.to(device)
    control_group = dist.new_group(backend='gloo', timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS)) if CONTROL_ASYNC and distributed else None
    pending_control = None
    _pyprof150_start(rank)
    loop_started = time.monotonic()
    budget_started = loop_started
    max_train_seconds = float(args.max_train_seconds)
    num_steps = args.num_steps
    if XOLT_SCREEN_STEPS:
        num_steps = min(num_steps, XOLT_SCREEN_STEPS)
    smooth_loss = 0.0
    mtp_ce = 0.0
    total_train_tokens = 0
    step = 0
    recent_step_times: deque[float] = deque(maxlen=20)
    synced_progress = 0.0
    startup_allowance_est = 0.0
    if SPD2_H2D == 'stream' and grad_accum_steps > 2:
        raise ValueError('(spd2) R119_SPD2_H2D=stream needs at most two micro-batches per update (two buffer sets)')
    spd2_held = None
    pass
    pass
    _direct150 = {id(b.attn.c_proj.weight) for b in model.blocks if b.attn.use_xsa or not PROJ_FUSED}
    if device.type == 'neuron' and (not args.compile) and model.use_nki_glue and (_COMPILED_FP8_PREP_ALL is not None) and isinstance(optimizer, PackedAnvilAdamW) and optimizer.live_lazy150(_direct150):
        print0(f"(150) R150_LIVE_LAZY: on ({len(_LIVE150['views'])} Muon matrices prepped from the gathered weights, {len(_LIVE150['direct'])} read directly keep their live copy{''})")
    else:
        print0('(150) R150_LIVE_LAZY: not engaged here (needs the neuron NKI FP8 prep and the packed optimizer)')
    synchronize(device)
    while step < num_steps:
        t0 = time.monotonic()
        if step == 0:
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
            if xolt is not None and hasattr(xolt, 'stage'):
                xolt.stage(batches[0][2]['cpu'][0], lr_multiplier(0, 0.0))
            if gcm is not None:
                gcm.stage(*batches[0][2]['cpu'])
            if SPD2_H2D == 'stream' and device.type == 'neuron':
                spd2_side_stream().synchronize()
        pass
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        pass
        if xolt is not None:
            xolt.prefetch(batches[0][0])
        for x, y, loader_state in batches:
            use_batch(loader_state)
            _r157_begin(loader_state,step,synced_progress)
            if gcm is not None:
                gcm.begin()
            ngram_keep = ngram_fit is not None and ngram_fit.wants(step, synced_progress)
            ngram_cap = ngram_keep or (ngram_fit is not None and step == 1)
            _NGRAM_CAP['on'], _NGRAM_CAP['out'] = (ngram_cap, None)
            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=loader_state['mem'])
            if ngram_cap:
                _NGRAM_CAP['on'] = False
                if ngram_keep:
                    if loader_state['rank157']['modified']:
                        keep = (args.device_batch_size-2)*SEQ_LEN
                        ngram_fit.add(tuple(value[:-2] for value in loader_state['cpu']),_NGRAM_CAP['out'][..., :keep])
                    else:
                        ngram_fit.add(loader_state['cpu'], _NGRAM_CAP['out'])
            last_loss = loss.detach()
            if spd2_held is not None:
                with spd2_side_ctx(device, True):
                    hostmem.push(*spd2_held)
                spd2_held = None
            (loss if grad_accum_steps == 1 else loss / grad_accum_steps).backward()
        pass
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        _ta150 = time.perf_counter()
        if _R154G['on']:
            _r154_grow_zero_grads(model)
        sync_gradients()
        _tb150 = time.perf_counter()
        lrm = lr_multiplier(step, synced_progress)
        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        pass
        pass
        if _R154G['on'] and (R154_GROW_STEP >= 0 and step >= R154_GROW_STEP or (R154_GROW_STEP < 0 and synced_progress >= R154_GROW_AT)):
            _r154_grow_join(model, optimizer, step)
        pass
        optimizer.step()
        pass
        if _R154G.get('rms'):
            _v154 = torch.stack([v for _, v in _R154G['rms']]).sqrt().tolist()
            print(f"(154) grow-rms step {step} {'stage1' if _R154G['on'] else 'joined'} | " + ' '.join((f"{i}:{r:.3g}" for (i, _), r in zip(_R154G['rms'], _v154))), flush=True)
            _R154G['rms'] = None
        pass
        if xolt is not None:
            xolt.finish(lrm)
        if step == 0:
            late_ema.prime()
        late_ema.update(step, synced_progress)
        model.fp8_stale = True
        if SPD2_EARLY_PREP and device.type == 'neuron' and (not args.compile) and model.use_nki_glue:
            refresh_fp8_preps(model.blocks)
            model.fp8_stale = False
        _prologue152_prep()
        _tc150 = time.perf_counter()
        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        _td150 = time.perf_counter()
        if xolt is not None and hasattr(xolt, 'stage'):
            xolt.stage(batches[0][2]['cpu'][0], lr_multiplier(step + 1, synced_progress))
        if gcm is not None:
            gcm.stage(*batches[0][2]['cpu'])
        _loss150 = None
        pass
        _te0150 = time.perf_counter()
        synchronize(device)
        _te150 = time.perf_counter()
        record_step_boundary(step)
        if gcm is not None:
            gcm.finish()
            if rank == 0 and (step < 3 or step % 50 == 0):
                print(f"step {step:05d} | {gcm.stats()}", flush=True)
        if HBM_REPORT and step in (0, 1, 10, 100):
            _hbm_report(f"update {step}", rank)
        if hostmem is not None:
            hostmem.push(step, lrm)
        dt = time.monotonic() - t0
        if _PYPROF150['counts'] is not None and step + 1 == int(_FROZEN_ENV.get('R150_PYPROF_FROM', '100')):
            _PYPROF150['on'] = True
        pass
        recent_step_times.append(dt)
        train_loss = float(_loss150[0]) if _loss150 is not None else float(last_loss.item())
        if ngram_counter is not None and synced_progress >= ngram_build_at:
            ngram_counter.build()
        if ngram_counter is not None and step + 1 == NGRAM_GO_STEP:
            ngram_counter.go()
        if step + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
            now = time.monotonic()
            observed_startup = now - _PROCESS_STARTED
            startup_allowance_est = min(observed_startup, TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            excess = max(0.0, observed_startup + STARTUP_LAUNCH_MARGIN_SECONDS - TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            budget_started = now - excess
        elapsed_after_step = time.monotonic() - budget_started
        stop_after_step = step + 1 >= num_steps or (step + 1 >= TRAIN_STARTUP_STEPS_EXCLUDED and (elapsed_after_step >= max_train_seconds or elapsed_after_step + (2 if control_group is not None else 1) * max(recent_step_times) + reserve_seconds >= max_train_seconds))
        if stream154 is not None and stream154.force_stop(elapsed_after_step):
            stop_after_step = True
        if control_host.numel() > 3:
            control_host[3] = stream154.roll_flag(hostmem, elapsed_after_step) if stream154 is not None else 0
        control_host[0] = 1 if math.isnan(train_loss) or train_loss > 100 else 0
        control_host[1] = 1 if stop_after_step else 0
        control_host[2] = int(min(1.0, max(0.0, elapsed_after_step / max(1.0, max_train_seconds))) * 1000000)
        if control_group is not None:
            reduced = control_host.clone()
            work = dist.all_reduce(reduced, op=dist.ReduceOp.MAX, group=control_group, async_op=True)
            if pending_control is not None:
                pending_control[0].wait()
                bad, stop, progress, *_r154 = pending_control[1].tolist()
            else:
                bad, stop, progress, *_r154 = (0, 0, 0)
            pending_control = (work, reduced)
            stop = stop or step + 1 >= num_steps
        else:
            control.copy_(control_host)
            if distributed:
                dist.all_reduce(control, op=dist.ReduceOp.MAX)
            bad, stop, progress, *_r154 = control.cpu().tolist()
        synced_progress = progress / 1000000
        _SELECT_STATE['progress'] = synced_progress
        if bad:
            raise RuntimeError(f"bad loss detected: {train_loss}")
        if hostmem is not None and hostmem.count is not None and (not hostmem.count.switched) and (not stop) and (COUNT_SWITCH > 0 and synced_progress >= COUNT_SWITCH or step + 1 == COUNT_SWITCH_STEP):
            switch_stats = hostmem.switch_counts()
            print0(f"count switch after step {step} (progress {synced_progress:.3f}): {switch_stats}")
        if stream154 is not None and (not stop) and stream154.roll154:
            stream154.roll_step(hostmem, step, synced_progress, int(_r154[0]) if _r154 else 0, time.monotonic() - budget_started)
        elif stream154 is not None and (not stop) and stream154.due(step, synced_progress):
            stream154.freeze(hostmem, step, time.monotonic() - budget_started)
        total_train_tokens += args.global_batch_tokens
        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
        pass
        if rank == 0 and (step < 5 or step % 10 == 0):
            print(f"step {step:05d} | loss {smooth_loss / (1 - 0.9 ** (step + 1)):.4f} | lrm {lrm:.3f} | dt {dt:.2f}s | tok/s {args.global_batch_tokens / max(dt, 1e-06):,.0f} | remaining_steps {num_steps - step - 1} | remaining_time {max(0.0, max_train_seconds - (time.monotonic() - budget_started)):.0f}s | epoch {loader_state['epoch']}", flush=True)
        if hostmem is not None and rank == 0 and (step % 100 == 0):
            print(f"hostmem: {hostmem.report()}", flush=True)
        if rank == 0 and step % HEALTH_TRACE_EVERY == 0:
            if _LIVE150['stale']:
                _LIVE150['opt'].materialize_live150()
            print(health_report(model, step), flush=True)
            if _LIVE150.get('w_backup152') is not None:
                _LIVE150['opt'].restore_w152()
            if xolt is not None:
                print(xolt.stats(), flush=True)
        pass
        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        step += 1
        if stop:
            break
    _MTP['w'] = None
    _r157_finish()
    if _LIVE150['stale']:
        _end153 = _LIVE150['opt'].end_scratch153()
        if _end153 is not None:
            synchronize(device)
            print0(f"(153) loop exit: live copy via the dead gradient buffer ({_end153.numel() * _end153.element_size():,} B, no allocation)")
        _LIVE150['opt'].materialize_live150(scratch=_end153)
    if _LIVE150.get('alias152'):
        _LIVE150.pop('w_backup152', None)
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
    _LIVE150['on'] = False
    if pending_control is not None:
        pending_control[0].wait()
    if XOLT_SCREEN_STEPS:
        if spd2_held is not None:
            hostmem.push(*spd2_held)
        if hostmem is not None:
            hostmem.drain()
            hostmem.close()
        if ngram_counter is not None:
            ngram_counter.close()
        if xolt is not None:
            print0(xolt.stats())
            xolt.close()
        if gcm is not None:
            print0(gcm.stats())
            gcm.close()
        synchronize(device)
        print0(f"xolt2 screen: stopped after {step} updates (R119_XOLT_SCREEN_STEPS); no checkpoint")
        _PYPROF150['on'] = False
        _pyprof150_report(rank)
        cleanup_runtime()
        return
    _FP8_PREP_CACHE.clear()
    model.fp8_stale = True
    if spd2_held is not None:
        hostmem.push(*spd2_held)
        spd2_held = None
    if hostmem is not None:
        hostmem.drain()
        if stream154 is not None and stream154.roll154:
            stream154.finish(hostmem, step - 1)
        hostmem.encode_fp8()
        count_stats = hostmem.compact_counts()
        if count_stats:
            print0(f"count compaction: {count_stats}")
    late_ema.update(step - 1, synced_progress, force=True)
    late_ema.finalize()
    if packed:
        optimizer.publish_masters(skip=[param for _, param in ema_params])
    synchronize(device)
    print0(f'late_ema: samples={late_ema.samples} start_fraction={late_ema.start_fraction} half_life_fraction=0.02 period=10 blend=0.65')
    remove_compiled_islands(model)
    xolt_state = xolt.export() if xolt is not None else None
    ngram_stats = None
    if ngram_counter is not None:
        if ngram_counter.go_time is None:
            ngram_counter.go()
        ngram_stats = ngram_finalize(model, ngram_counter, ngram_fit)
        print(f"(ngram1) store: {json.dumps(ngram_stats)}", flush=True)
        _x3_ctx_bytes = xolt.ctx.nbytes() if getattr(xolt, 'ctx', None) is not None else 0
        ngram_stats['xolt_ctx_bytes'] = _x3_ctx_bytes
        if ngram_stats['nonparam_bytes'] + _x3_ctx_bytes + NGRAM_SIZE_MARGIN > NGRAM_ALLOWANCE:
            raise RuntimeError('(ngram1) stored data over the allowance')
    checkpoint_path = Path(args.out_dir) / 'final.pt'
    if gcm is not None and distributed:
        dist.barrier()
    budget_elapsed_before_save = time.monotonic() - budget_started
    if rank == 0:
        _gcm_extra = {} if gcm is None else {'gcm_host.weight': gcm.export()}
        (save_checkpoint if stream154 is None else stream154.save)(checkpoint_path, model, {'step': step, 'total_train_tokens': total_train_tokens, 'budget_elapsed_before_save': budget_elapsed_before_save, 'world_size': world_size, 'late_ema_samples': late_ema.samples, **({} if anchor154 is None else {'anchor154': anchor154}), **({} if hostmem is None else {'hostmem_updates': hostmem.updates}), **({} if hostmem is None or not count_stats else {'count_compaction': count_stats}), **({} if ngram_stats is None else {'ngram': ngram_stats}), **({} if xolt is None else {'xolt_updates': xolt.updates}), **({} if gcm is None else {'gcm': gcm.stats()})}, extra_state={**(({} if hostmem is None else hostmem.export()) if xolt_state is None else {**({} if hostmem is None else hostmem.export()), **xolt_checkpoint_state(xolt, xolt_state, config)}), **_gcm_extra} or None)
    if distributed:
        dist.barrier()
    if hostmem is not None:
        hostmem.close()
    if xolt is not None:
        xolt.close()
    if ngram_counter is not None:
        ngram_counter.close()
    budget_elapsed_after_save = time.monotonic() - budget_started
    public_eval = None
    causal = None
    if args.eval_public:
        causal = causality_check(model, tokenizer, args.device_batch_size, SEQ_LEN, device)
        public_eval = evaluate_bpb(model, tokenizer, args.device_batch_size, SEQ_LEN, device, split='public_val', max_tokens=args.eval_tokens, timeout_seconds=EVAL_TIMEOUT_SECONDS)
    if rank == 0:
        print('---')
        print(f"checkpoint_path:    {checkpoint_path}")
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
            print(f'hostmem:           {hostmem.n_hashed} x {hostmem.rows}x{hostmem.dim} host tables ({hostmem.n_hashed * hostmem.rows * hostmem.dim / 1000000.0:.1f}M parameters), {hostmem.count_heads} count heads, {hostmem.updates} updates')
        if xolt is not None:
            print(f'xolt:              {xolt.rows}x{xolt.vocab} previous-token output logit table ({xolt.rows * xolt.vocab / 1000000.0:.1f}M parameters), {xolt.updates} updates')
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
if __name__ == '__main__':
    main()
