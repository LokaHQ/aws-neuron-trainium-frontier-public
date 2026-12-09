"""CPU checks for 48-narrow-hostmem67m: 40-hostmem's source (33 plus host memory) with 67.1M rows per head, host-resident scoring tables and a 75 s reserve.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/48-narrow-hostmem67m/support/check_candidate.py [--write] [--plan] [--scratch DIR]
        [--skip-full] [--timing] [--only SECTIONS [--merge]]
--write regenerates train.py from 33's source and the CHANGES below; without it the checks only verify.
Writes artifacts/local-checks.json (--only with --merge updates those sections in place). CPU only: no Neuron
device, NKI kernel or compiled island executes. The exchange check runs torchrun on CPU with gloo and tiny
tables in a private /dev/shm directory that it removes. --timing (heavy, idle host only) emulates 64 ranks
with forked processes on full-size tables in anonymous shared memory (not /dev/shm).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
WORLD = 64
SMALL_ROWS, SMALL_PRIME = 4096, 4093
# Exchange check: 4 gloo ranks, production heads and width, tiny tables, a 50-token vocabulary (many repeats).
EX = dict(world=4, batch=2, seq=64, steps=6, vocab=50, chunk=16, lrm=(0.5, 1.0, 1.0, 0.75, 0.5, 0.25))
# Small functional sections (at most 4 single-threaded ranks, tiny tables, under a minute each) may run while
# another session uses the device; the full-model, full-size and timing sections may not.
SMALL_SECTIONS = ("source", "hash", "exchange", "main")
LAUNCH = ("NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --device-type neuron "
          "--expected-world-size 64 --device-batch-size 16 --global-batch-tokens 1048576 --max-train-seconds 1800 "
          "--num-steps 1000000")

CHANGES = [
    (r'''import argparse
import gc
''',
     r'''import argparse
import atexit
import gc
'''),
    (r'''import queue
import threading
''',
     r'''import queue
import signal
import tempfile
import threading
'''),
    (r'''from dataclasses import asdict, dataclass
from pathlib import Path
''',
     r'''from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
'''),
    (r'''NGRAM_HASHES = ((31337, 27191), (30011, 19997))
# FP8 (e4m3, double-row TensorE) MLP forward and dgrad in training; wgrad and scoring stay bf16.
''',
     r'''NGRAM_HASHES = ((31337, 27191), (30011, 19997))
# Host-memory n-gram tables (Engram-style, 40-hostmem): one [HOSTMEM_ROWS, HOSTMEM_DIM] table per head, indexed by
# (sum_j c_j * token[p - j]) mod HOSTMEM_PRIME over the head's multipliers (two: bigram (t-1, t); three: trigram
# (t-2, t-1, t)). Positions without a full window use the reserved rows HOSTMEM_ROWS-1 (no previous token) and
# HOSTMEM_ROWS-2 (trigram position 1). The rows of all heads, concatenated (head k feeds attention head k's value
# slice), are added to the bigram sum on the value embedding of the first VALUE_EMBEDS layers. Zero-initialized.
# Training keeps fp32 master tables and bf16 Adam moments in host shared memory (HostMemory); the checkpoint
# stores the tables as bf16 parameters `hostmem.{k}.weight`. An empty HOSTMEM_HEADS restores 33 exactly.
HOSTMEM_HEADS = ((2923538, 3430550), (3197703, 1133576), (2028824, 2184584), (3787361, 3672185),
                 (3786357, 1865430, 1538435), (2461253, 2162323, 4117369), (2848693, 1120094, 3212482),
                 (4089686, 1544734, 1248762))
HOSTMEM_ROWS = 4_194_304
HOSTMEM_PRIME = 4_194_301
# 64 values per row (smoke40 02: at 128 the owner update outlasted the step even with 3 threads); the K*d memory
# vector fills the first K*d value dims of layers 0-2 (zeros pad the rest).
HOSTMEM_DIM = 64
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
# Extra finalization reserve when host memory is on: drain the last update, copy and write 8.6 GB of bf16 tables.
HOSTMEM_RESERVE_SECONDS = 25.0
# Set by main() before building the training model: the tables then live in HostMemory, not in the GPT.
HOSTMEM_EXTERNAL = False
# Intra-op CPU threads per rank for the host-memory gather and update. 3 threads x 64 ranks oversubscribed the
# 192 vCPUs and slowed the step (smoke40 02: 0.51 s vs 0.44 s at 1 thread), so torchrun's 1 thread stays.
HOSTMEM_CPU_THREADS = 1
# Device of the scoring tables at construction; load_for_eval builds them on "meta" and assigns the checkpoint's.
_HOSTMEM_BUILD_DEVICE = "cpu"
# FP8 (e4m3, double-row TensorE) MLP forward and dgrad in training; wgrad and scoring stay bf16.
'''),
    (r'''    ngram_tables: int = 0

''',
     r'''    ngram_tables: int = 0
    hostmem_heads: int = 0
    hostmem_rows: int = 0
    hostmem_dim: int = 0
    hostmem_prime: int = 0
    hostmem_spec: tuple = ()

'''),
    (r'''
class _NormSmear(torch.autograd.Function):
''',
     r'''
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


def _raise_system_exit(signum, _frame):
    """SIGTERM -> SystemExit, so rank 0's exit handler removes the host-memory files."""
    raise SystemExit(128 + signum)


class HostMemory:
    """Training-time host-memory tables (40-hostmem), shared by all ranks of the run.

    One directory per run attempt under $HOSTMEM_SHM_ROOT (default /dev/shm), created by rank 0:
      state.i32   [K*R, 2d]               per key head*R + row: fp32 master (d words), then bf16 Adam m and v
      shadow.bf16 [K*R, d]                bf16 copy of the masters: read by the gathers, exported as checkpoint
      grads.bf16  [S, W, B*T*K, d]        each rank's mem.grad per exchange slot (its device-to-host copy target)
      index.i64   [S, W, W+1 + 2*B*T*K]   each rank's owner offsets, keys sorted by owner, positions in grads
    S = HOSTMEM_SLOTS, cycled by step. Rank r owns rows [r*R//W, (r+1)*R//W) of every head.

    Deterministic pipeline, HOSTMEM_STALENESS = L steps stale. gather(j), at the publish of batch j, waits for the
    global update j-1-L, hashes the CPU ids and copies the bf16 rows into the persistent device leaf `mem`.
    push(s), after the boundary of step s, copies mem.grad into its slot and queues update s. The update thread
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
        layout = {"state.i32": ((k_ * r_, 2 * d_), torch.int32),
                  "shadow.bf16": ((k_ * r_, d_), torch.bfloat16),
                  "grads.bf16": ((s_, world, e_, d_), torch.bfloat16),
                  "index.i64": ((s_, world, world + 1 + 2 * e_), torch.int64)}
        if rank == 0:
            for fname, (shape, dtype) in layout.items():
                with open(self.dir / fname, "wb") as handle:   # sparse: the tables start at zero
                    handle.truncate(math.prod(shape) * torch.empty((), dtype=dtype).element_size())
        self._barrier()
        maps = {fname: torch.from_file(str(self.dir / fname), shared=True, size=math.prod(shape),
                                       dtype=dtype).view(shape)
                for fname, (shape, dtype) in layout.items()}
        self._state, self._shadow, self._grads = maps["state.i32"], maps["shadow.bf16"], maps["grads.bf16"]
        index = maps["index.i64"]
        self._offsets = index[..., :world + 1]
        self._keys = index[..., world + 1:world + 1 + e_]
        self._pos = index[..., world + 1 + e_:]
        # First touch of the owned rows (local pages), then map every shared page this rank reads.
        lo, hi = rank * r_ // world, (rank + 1) * r_ // world
        for k in range(k_):
            self._state[k * r_ + lo:k * r_ + hi].zero_()
            self._shadow[k * r_ + lo:k * r_ + hi].zero_()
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
        self._g16 = torch.zeros((4 * c, d_), dtype=torch.bfloat16)
        self._g32 = torch.zeros((4 * c, d_))
        self.mem = torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.bfloat16, device=device,
                               requires_grad=True)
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
        print0(f"hostmem: {k_} heads x [{r_}, {d_}] ({k_ * r_ * d_:,} parameters), orders "
               f"{[len(h) for h in self.spec]}, lr {self.lr0:.6f} x lrm, {HOSTMEM_STALENESS} steps stale, "
               f"in {self.dir}")

    @staticmethod
    def _fresh_stats() -> dict:
        return {"jobs": 0, "aggregate": 0.0, "apply": 0.0, "busy_max": 0.0, "gathers": 0, "gather": 0.0,
                "wait": 0.0, "rows": 0}

    def _barrier(self) -> None:
        if self.world > 1:
            dist.barrier(group=self.group)

    # -- main thread ----------------------------------------------------------
    @torch.no_grad()
    def gather(self, cpu_inputs: torch.Tensor) -> None:
        """At the publish of batch j: its rows from the tables after update j-1-L, into the device leaf `mem`."""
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

    @torch.no_grad()
    def push(self, step: int, lrm: float) -> None:
        """After the boundary of `step`: mem.grad into host shared memory, then queue update `step`."""
        if len(self._pending) != 2:
            raise RuntimeError("host-memory push needs the rows of batches step and step+1")
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
        grad = self.mem.grad
        if grad is None:
            target.zero_()
        else:
            target.copy_(grad.reshape(self.entries, self.dim))
        self.mem.grad = None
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

    # -- update thread ----------------------------------------------------------
    def _run(self) -> None:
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
        for u0 in range(0, n_keys, c):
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
'''),
    (r'''             for _ in range(config.ngram_tables)])
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
''',
     r'''             for _ in range(config.ngram_tables)])
        # Host-memory tables (40): bf16 scoring parameters, built without the RNG. In training (HOSTMEM_EXTERNAL)
        # they live in HostMemory and forward receives their gathered rows as `mem`.
        if config.hostmem_heads and config.hostmem_heads * config.hostmem_dim > config.n_embd:
            raise ValueError("host-memory heads must fit in n_embd")
        self.hostmem = nn.ModuleList(
            [nn.Embedding(config.hostmem_rows, config.hostmem_dim, _weight=torch.zeros(
                config.hostmem_rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for _ in range(config.hostmem_heads)] if not HOSTMEM_EXTERNAL else [])
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
'''),
    (r'''            torch.nn.init.zeros_(ng.weight)
        for proj in self.ve_proj:
''',
     r'''            torch.nn.init.zeros_(ng.weight)
        for table in self.hostmem:
            torch.nn.init.zeros_(table.weight)
        for proj in self.ve_proj:
'''),
    (r'''    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
''',
     r'''    def hostmem_lookup(self, idx: torch.Tensor) -> torch.Tensor:
        """[B, T, K*d] bf16 host-memory rows of idx through the scoring tables (rows hashed on the CPU)."""
        if len(self.hostmem) == 0:
            raise RuntimeError("the host-memory tables live in HostMemory during training; pass mem")
        c = self.config
        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows)
        rows = rows.permute(2, 0, 1).to(torch.int32).contiguous().to(idx.device)
        return torch.cat([table(rows[k]) for k, table in enumerate(self.hostmem)], dim=-1)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, mem: torch.Tensor | None = None):
'''),
    (r'''                ng = ng + part

''',
     r'''                ng = ng + part
        if self.config.hostmem_heads:
            # Host-memory rows (40): gathered by HostMemory in training, by the scoring tables otherwise.
            mem = (self.hostmem_lookup(idx) if mem is None else mem).to(COMPUTE_DTYPE)
            if mem.shape[-1] < self.config.n_embd:   # K*d < n_embd: zeros pad the remaining value dims
                mem = F.pad(mem, (0, self.config.n_embd - mem.shape[-1]))
            ng = mem if ng is None else ng + mem
        elif mem is not None:
            raise ValueError("mem was given to a model without host-memory heads")

'''),
    (r'''        ngram_tables=NGRAM_TABLES,
        use_ortho_init=USE_ORTHO_INIT,
''',
     r'''        ngram_tables=NGRAM_TABLES,
        hostmem_heads=len(HOSTMEM_HEADS),
        hostmem_rows=HOSTMEM_ROWS if HOSTMEM_HEADS else 0,
        hostmem_dim=HOSTMEM_DIM if HOSTMEM_HEADS else 0,
        hostmem_prime=HOSTMEM_PRIME if HOSTMEM_HEADS else 0,
        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),
        use_ortho_init=USE_ORTHO_INIT,
'''),
    (r'''def save_checkpoint(path: Path, model: GPT, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
''',
     r'''def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if extra_state:
        # Host-memory tables (40): parameters of the scoring model that training keeps outside the GPT.
        model_state.update(extra_state)
    torch.save({
        "model_state": model_state,
'''),
    (r'''def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**payload["model_config"]))
    model.init_weights()
    model.load_state_dict(payload["model_state"], strict=True)
''',
     r'''def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE
    COMPUTE_DTYPE = compute_dtype_for(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    config = GPTConfig(**payload["model_config"])
    if not config.hostmem_heads:
        model = GPT(config)
        model.init_weights()
        model.load_state_dict(payload["model_state"], strict=True)
    else:
        # 8.6 GB of host-memory tables: build them on "meta" and adopt the memory-mapped checkpoint tensors,
        # so the scoring ranks share the file's page cache instead of each holding private copies.
        _HOSTMEM_BUILD_DEVICE = "meta"
        try:
            model = GPT(config)
        finally:
            _HOSTMEM_BUILD_DEVICE = "cpu"
        model.init_weights()
        own = model.state_dict()
        state = {k: v.to(own[k].dtype) if k in own else v for k, v in payload["model_state"].items()}
        model.load_state_dict(state, strict=True, assign=True)
'''),
    (r'''                           tokenizer_batch_size=128, prefetch=LOADER_PREFETCH):
''',
     r'''                           tokenizer_batch_size=128, prefetch=LOADER_PREFETCH, hostmem=None):
'''),
    (r'''        cpu_inputs, cpu_targets, epoch, ids = item
        inputs.copy_(cpu_inputs)
''',
     r'''        cpu_inputs, cpu_targets, epoch, ids = item
        if hostmem is not None:
            # Host-memory rows of this batch, gathered on the CPU before the copies below drain the device.
            hostmem.gather(cpu_inputs)
        inputs.copy_(cpu_inputs)
'''),
    (r'''    print0(f"model_config={asdict(config)}")
    model = GPT(config)
''',
     r'''    print0(f"model_config={asdict(config)}")
    global HOSTMEM_EXTERNAL
    HOSTMEM_EXTERNAL = config.hostmem_heads > 0   # the training GPT holds no host-memory tables
    model = GPT(config)
'''),
    (r'''            loss = train_model(synthetic_x[start:end], synthetic_y[start:end])
''',
     r'''            mem = {} if not config.hostmem_heads else {"mem": torch.zeros(
                (end - start, SEQ_LEN, config.hostmem_heads * config.hostmem_dim), dtype=torch.bfloat16,
                device=device, requires_grad=True)}
            loss = train_model(synthetic_x[start:end], synthetic_y[start:end], **mem)
'''),
    (r'''    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)
''',
     r'''    hostmem = None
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
'''),
    (r'''            loss = train_model(x, y)
''',
     r'''            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=hostmem.mem)
'''),
    (r'''        record_step_boundary(step)
        dt = time.monotonic() - t0
''',
     r'''        record_step_boundary(step)
        if hostmem is not None:
            hostmem.push(step, lrm)
        dt = time.monotonic() - t0
'''),
    (r'''                    or elapsed_after_step + max(recent_step_times) + CHECKPOINT_RESERVE_SECONDS >= max_train_seconds
''',
     r'''                    or elapsed_after_step + max(recent_step_times) + reserve_seconds >= max_train_seconds
'''),
    (r'''                flush=True,
            )

        if step == 0:
''',
     r'''                flush=True,
            )
        if hostmem is not None and rank == 0 and step % 100 == 0:
            print(f"hostmem: {hostmem.report()}", flush=True)

        if step == 0:
'''),
    (r'''
    # Final sample, blend and gathers all remain inside the charged training clock.
''',
     r'''
    if hostmem is not None:
        # The update of the final step completes on every rank before anything is checkpointed.
        hostmem.drain()
    # Final sample, blend and gathers all remain inside the charged training clock.
'''),
    (r'''            "late_ema_samples": late_ema.samples,
        })
    if distributed:
        dist.barrier()
    budget_elapsed_after_save = time.monotonic() - budget_started
''',
     r'''            "late_ema_samples": late_ema.samples,
            **({} if hostmem is None else {"hostmem_updates": hostmem.updates}),
        }, extra_state=None if hostmem is None else hostmem.export())
    if distributed:
        dist.barrier()
    if hostmem is not None:
        hostmem.close()
    budget_elapsed_after_save = time.monotonic() - budget_started
'''),
    (r'''        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on layers 0-{VALUE_EMBEDS - 1}")
        print(f"compiled:          {args.compile}")
''',
     r'''        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on layers 0-{VALUE_EMBEDS - 1}")
        if hostmem is not None:
            print(f"hostmem:           {hostmem.heads} x {hostmem.rows}x{hostmem.dim} host tables "
                  f"({hostmem.heads * hostmem.rows * hostmem.dim / 1e6:.1f}M parameters), {hostmem.updates} updates")
        print(f"compiled:          {args.compile}")
'''),
    (r'''# stores the tables as bf16 parameters `hostmem.{k}.weight`. An empty HOSTMEM_HEADS restores 33 exactly.
HOSTMEM_HEADS = ((2923538, 3430550), (3197703, 1133576), (2028824, 2184584), (3787361, 3672185),
                 (3786357, 1865430, 1538435), (2461253, 2162323, 4117369), (2848693, 1120094, 3212482),
                 (4089686, 1544734, 1248762))
HOSTMEM_ROWS = 4_194_304
HOSTMEM_PRIME = 4_194_301
''',
     r'''# stores the tables as bf16 parameters `hostmem.{k}.weight`. An empty HOSTMEM_HEADS restores 33 exactly.
# 56-narrow-hostmem67m: 40's pipeline with 16x the rows per head (2**26 = 67,108,864; 8 heads x 64 values = 34.4B parameters;
# about 344 GB of /dev/shm). The touched rows per step, and so the host work, are unchanged. The prime is the largest below
# 2**26 - 1; the multipliers are uniform draws in [prime/8, prime) from random.Random(48), one tuple per head.
HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (56139707, 44277663), (28672264, 61616819),
                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),
                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))
HOSTMEM_ROWS = 67_108_864
HOSTMEM_PRIME = 67_108_859
'''),
    (r'''# Extra finalization reserve when host memory is on: drain the last update, copy and write 8.6 GB of bf16 tables.
HOSTMEM_RESERVE_SECONDS = 25.0
''',
     r'''# Extra finalization reserve when host memory is on: drain the last update, copy and write 68.7 GB of bf16 tables
# (full-size CPU round trip in 48: clone 2.4 s + save 43.6 s; the reserve must stay below 10% of the budget so the EMA
# tail is sampled).
HOSTMEM_RESERVE_SECONDS = 75.0
'''),
    (r'''def _raise_system_exit(signum, _frame):
''',
     r'''class HostEmbedding(nn.Embedding):
    """Scoring table that stays in host memory (the checkpoint's memory-mapped tensor): `.to(device)` leaves it in
    place and `GPT.hostmem_lookup` gathers its rows on the CPU. At 68.7 GB it cannot live on every scoring rank."""

    def _apply(self, fn, recurse=True):
        return self


def _raise_system_exit(signum, _frame):
'''),
    (r'''            [nn.Embedding(config.hostmem_rows, config.hostmem_dim, _weight=torch.zeros(
                config.hostmem_rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
''',
     r'''            [HostEmbedding(config.hostmem_rows, config.hostmem_dim, _weight=torch.zeros(
                config.hostmem_rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
'''),
    (r'''        rows = rows.permute(2, 0, 1).to(torch.int32).contiguous().to(idx.device)
        return torch.cat([table(rows[k]) for k, table in enumerate(self.hostmem)], dim=-1)
''',
     r'''        rows = rows.permute(2, 0, 1).contiguous()
        # The tables are host-resident (HostEmbedding): gather on the CPU, then move the small [B, T, K*d] result.
        return torch.cat([table(rows[k]) for k, table in enumerate(self.hostmem)], dim=-1).to(idx.device)
'''),
    (r'''        # 8.6 GB of host-memory tables: build them on "meta" and adopt the memory-mapped checkpoint tensors,
        # so the scoring ranks share the file's page cache instead of each holding private copies.
''',
     r'''        # 68.7 GB of host-memory tables: build them on "meta" and adopt the memory-mapped checkpoint tensors,
        # so the scoring ranks share the file's page cache instead of each holding private copies. They stay on
        # the host (HostEmbedding ignores model.to(device)).
'''),
]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_source() -> str:
    text = (CONTROL / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old[:80]
        text = text.replace(old, new)
    return text


def check_source(plan: dict | None) -> dict:
    assert (RUN / "train.py").read_text() == expected_source(), "source must be 33 plus CHANGES"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "33-bigram-ve plus 8 hashed n-gram tables in host shared memory (CHANGES in this script)",
           "replacements": len(CHANGES), "inference_identical_to_control": True,
           "control_train_sha256": digest(CONTROL / "train.py"), "train_sha256": digest(RUN / "train.py"),
           "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["control_train_sha256"] == plan["also_compare"]["source_sha256"]   # the memory-off control (33); plan.control is the parent 40
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


class small_tables:
    """Shrink the module's table rows for CPU model checks (heads, width and hashes stay)."""

    def __init__(self, t):
        self.t = t

    def __enter__(self):
        self.saved = (self.t.HOSTMEM_ROWS, self.t.HOSTMEM_PRIME)
        self.t.HOSTMEM_ROWS, self.t.HOSTMEM_PRIME = SMALL_ROWS, SMALL_PRIME
        return self.t

    def __exit__(self, *exc):
        self.t.HOSTMEM_ROWS, self.t.HOSTMEM_PRIME = self.saved


def build(module, seed: int = 42, external: bool = False):
    module.COMPUTE_DTYPE = torch.float32
    if hasattr(module, "HOSTMEM_EXTERNAL"):
        module.HOSTMEM_EXTERNAL = external
    torch.manual_seed(seed)
    model = module.GPT(module.build_config())
    model.init_weights()
    if hasattr(module, "HOSTMEM_EXTERNAL"):
        module.HOSTMEM_EXTERNAL = False
    return model


def host_gather(t, tables_f32: list[torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
    """HostMemory's training gather on CPU: bf16 copies of fp32 tables, rows of idx, heads concatenated."""
    cfg = t.build_config()
    keys = t.hostmem_rows(idx, cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
    flat = torch.cat(tables_f32).to(torch.bfloat16)
    offs = torch.arange(cfg.hostmem_heads) * cfg.hostmem_rows
    return flat[(keys + offs).view(-1)].view(*idx.shape, -1)


# -----------------------------------------------------------------------------
# Hash

def check_hash(t) -> dict:
    spec, prime, rows = t.HOSTMEM_HEADS, t.HOSTMEM_PRIME, t.HOSTMEM_ROWS
    assert all(prime % d for d in range(2, int(prime ** 0.5) + 1)), "HOSTMEM_PRIME must be prime"
    assert all(0 < c < prime for head in spec for c in head), "multipliers must be units mod the prime"
    inv = lambda a: pow(a, prime - 2, prime)
    ratios = [tuple(c * inv(h[0]) % prime for c in h[1:]) for h in spec]
    assert len(set(ratios)) == len(ratios), "two heads with proportional multipliers would collide identically"
    assert 3 * (prime - 1) * 32767 < 2**62
    rng = np.random.default_rng(3)
    idx = torch.from_numpy(rng.integers(0, 32768, size=(4, 1024))).to(torch.int32)
    idx[0, :8] = 32767
    out = t.hostmem_rows(idx, spec, prime, rows)
    assert out.dtype == torch.int64 and out.shape == (4, 1024, len(spec))
    for k, mults in enumerate(spec):
        o = len(mults)
        for b in range(4):   # Python big-integer reference
            ref = [rows - 1 - p if p < o - 1 else sum(c * int(idx[b, p - j]) for j, c in enumerate(mults)) % prime
                   for p in range(1024)]
            assert out[b, :, k].tolist() == ref, (k, b)
        assert int(out[:, o - 1:, k].max()) < prime and int(out.max()) < rows
        assert all(bool((out[:, p, k] == rows - 1 - p).all()) for p in range(o - 1))
    windows = {}
    for p in (0, 1, 500, 1022, 1023):
        changed = idx.clone()
        changed[:, p] = (changed[:, p] + 1) % 32768
        diff = (t.hostmem_rows(changed, spec, prime, rows) != out)
        for k, mults in enumerate(spec):
            got = diff[..., k].any(dim=0).nonzero().flatten().tolist()
            want = [q for q in range(p, min(1024, p + len(mults))) if q >= len(mults) - 1]
            assert got == want, (p, k, got, want)
        windows[p] = {"bigram": diff[..., 0].any(dim=0).nonzero().flatten().tolist(),
                      "trigram": diff[..., len(spec) - 1].any(dim=0).nonzero().flatten().tolist()}
    swapped = t.hostmem_rows(idx[[2, 0, 3, 1]], spec, prime, rows)
    assert torch.equal(swapped, out[[2, 0, 3, 1]]), "rows must not depend on other batch rows"
    short = t.hostmem_rows(idx[:, :2], spec, prime, rows)
    assert torch.equal(short, out[:, :2]), "prefixes hash identically (causal)"
    agree = [float((out[:, 2:, a] == out[:, 2:, b]).float().mean()) for a in range(len(spec)) for b in range(a)]
    return {"passed": True, "prime": prime, "rows": rows, "heads": [list(h) for h in spec],
            "orders": [len(h) for h in spec], "reserved_rows": {"no_previous_token": rows - 1,
                                                               "trigram_position_1": rows - 2},
            "int64_matches_python_reference": True, "max_row": int(out.max()), "causal_windows_changed": windows,
            "batch_independent": True, "max_head_agreement_rate": max(agree)}


# -----------------------------------------------------------------------------
# Model

def logits_and_loss(model, x, y, **kw):
    model.eval()
    with torch.no_grad():
        logits = model(x, **kw)
    model.train()
    loss = model(x, y, **kw)
    return logits, loss


def check_model(t, c) -> dict:
    out = {}
    # (a) HOSTMEM disabled is 33: config, initial weights and logits.
    saved = t.HOSTMEM_HEADS
    t.HOSTMEM_HEADS = ()
    try:
        tc, cc = dict(vars(t.build_config())), dict(vars(c.build_config()))
        extra = {k: tc.pop(k) for k in [k for k in tc if k.startswith("hostmem_")]}
        assert tc == cc and extra == {"hostmem_heads": 0, "hostmem_rows": 0, "hostmem_dim": 0, "hostmem_prime": 0,
                                      "hostmem_spec": ()}, (extra, tc, cc)
        off, control = build(t), build(c)
        so, sc = off.state_dict(), control.state_dict()
        assert list(so) == list(sc) and all(torch.equal(so[k], sc[k]) for k in sc)
        rng = np.random.default_rng(4)
        x = torch.from_numpy(rng.integers(0, 32768, size=(2, 128))).to(torch.int32)
        y = torch.from_numpy(rng.integers(0, 32768, size=(2, 128))).to(torch.int32)
        lo, lso = logits_and_loss(off, x, y)
        lc, lsc = logits_and_loss(control, x, y)
        assert torch.equal(lo, lc) and torch.equal(lso, lsc)
        out["disabled_reproduces_33"] = {"config": True, "state_dict_keys_and_init": True, "logits_and_loss": True}
    finally:
        t.HOSTMEM_HEADS = saved
    # (b) Full-size config; the training GPT holds no tables and its optimizer is 33's.
    cfg = t.build_config()
    assert (cfg.hostmem_heads, cfg.hostmem_rows, cfg.hostmem_dim, cfg.hostmem_prime) == (8, 67108864, 64, 67108859)
    train_model, control = build(t, external=True), build(c)
    st, sc = train_model.state_dict(), control.state_dict()
    assert list(st) == list(sc) and all(torch.equal(st[k], sc[k]) for k in sc)
    assert sum(p.numel() for p in train_model.parameters()) == sum(p.numel() for p in control.parameters())
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed = build(t, external=True).setup_optimizer()
    finally:
        t._dp_world_rank = real
    groups = sorted((g["kind"], g["lr"], len(g["params"])) for g in train_model.setup_optimizer().param_groups)
    cgroups = sorted((g["kind"], g["lr"], len(g["params"])) for g in control.setup_optimizer().param_groups)
    assert groups == cgroups and packed._muon["count"] == 54 and len(packed._tables["params"]) == 7
    out["training_model"] = {"hostmem_parameters_on_device": 0, "state_dict_equal_to_33": True,
                             "optimizer_groups_equal_to_33": True, "packed_chunks": packed._muon["count"],
                             "packed_tables": len(packed._tables["params"])}
    # (c) Small tables: the training path (explicit host-gathered mem) equals the scoring path (module gather).
    with small_tables(t):
        cfg = t.build_config()
        scoring, training = build(t, seed=7), build(t, seed=7, external=True)
        gen = torch.Generator().manual_seed(11)
        tables = [torch.randn(cfg.hostmem_rows, cfg.hostmem_dim, generator=gen) * 0.5 for _ in range(cfg.hostmem_heads)]
        with torch.no_grad():
            for k, table in enumerate(scoring.hostmem):
                table.weight.copy_(tables[k].to(torch.bfloat16))
            for m in (scoring, training):
                for block in m.transformer.h:
                    block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(5))
        rng = np.random.default_rng(6)
        x = torch.from_numpy(rng.integers(0, 64, size=(2, 96))).to(torch.int32)   # repeats -> shared rows
        y = torch.from_numpy(rng.integers(0, 32768, size=(2, 96))).to(torch.int32)
        mem = host_gather(t, tables, x)
        ls, lss = logits_and_loss(scoring, x, y)
        lt, lst = logits_and_loss(training, x, y, mem=mem)
        assert torch.equal(ls, lt) and torch.equal(lss, lst), "training and scoring paths must agree bitwise"
        effect = (ls - logits_and_loss(training, x, y, mem=torch.zeros_like(mem))[0]).abs().max().item()
        assert effect > 1e-3
        # (d) mem.grad equals the gradient autograd gives the gathered rows, and its per-row sums the tables'.
        leaf = mem.clone().requires_grad_(True)
        training.zero_grad(set_to_none=True)
        training(x, y, mem=leaf).backward()
        captured = {}
        hooks = []

        def capture(k):
            def hook(_module, _args, res):
                res.register_hook(lambda g: captured.__setitem__(k, g))   # gradient on the gathered rows
            return hook

        for k, table in enumerate(scoring.hostmem):
            hooks.append(table.register_forward_hook(capture(k)))
        scoring.zero_grad(set_to_none=True)
        scoring(x, y).backward()
        for h in hooks:
            h.remove()
        d = cfg.hostmem_dim
        keys = t.hostmem_rows(x, cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
        per_token, per_row_err, rows_touched = True, 0.0, []
        for k, table in enumerate(scoring.hostmem):
            g = leaf.grad[..., k * d:(k + 1) * d]
            per_token &= torch.equal(g, captured[k])
            ids = keys[..., k].reshape(-1)
            acc32 = torch.zeros(cfg.hostmem_rows, d).index_add_(0, ids, g.reshape(-1, d).float())
            acc64 = torch.zeros(cfg.hostmem_rows, d, dtype=torch.float64).index_add_(0, ids, g.reshape(-1, d).double())
            assert torch.allclose(acc32.double(), acc64, rtol=1e-6, atol=1e-9)
            tg = table.weight.grad.double()
            per_row_err = max(per_row_err, ((tg - acc64).abs().max() / acc64.abs().max().clamp_min(1e-30)).item())
            nz = (table.weight.grad.abs().sum(dim=1) > 0).nonzero().flatten()
            assert set(nz.tolist()) <= set(ids.unique().tolist())
            rows_touched.append(int(nz.numel()))
        assert per_token and per_row_err < 2e-2, (per_token, per_row_err)
        # (e) Zero tables reproduce 33's logits bitwise, in both paths.
        zero_scoring, zero_training, control = build(t, seed=7), build(t, seed=7, external=True), build(c, seed=7)
        lz, lsz = logits_and_loss(zero_scoring, x, y)
        lzt, lszt = logits_and_loss(zero_training, x, y, mem=torch.zeros_like(mem))
        lc, lsc = logits_and_loss(control, x, y)
        assert torch.equal(lz, lc) and torch.equal(lzt, lc) and torch.equal(lsz, lsc) and torch.equal(lszt, lsc)
    out.update({"passed": True, "training_equals_scoring_path_bitwise": True, "table_logit_effect": effect,
                "mem_grad_equals_gathered_row_grads_bitwise": per_token,
                "per_row_sum_vs_bf16_table_grad_rel_err": per_row_err, "rows_with_table_grad": rows_touched,
                "zero_tables_reproduce_33_logits_bitwise": True, "init_loss": lsc.item()})
    return out


# -----------------------------------------------------------------------------
# Multi-process exchange and update

def ex_config(t):
    return t.GPTConfig(sequence_len=EX["seq"], vocab_size=32768, n_layer=1, n_head=8, n_embd=1024,
                       hostmem_heads=len(t.HOSTMEM_HEADS), hostmem_rows=SMALL_ROWS, hostmem_dim=128,
                       hostmem_prime=SMALL_PRIME, hostmem_spec=tuple(t.HOSTMEM_HEADS))


def ex_inputs(rank: int, step: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randint(0, EX["vocab"], (EX["batch"], EX["seq"]), generator=gen, dtype=torch.int32)


def ex_grad(rank: int, step: int, gathered: torch.Tensor) -> torch.Tensor:
    """Synthetic mem.grad that depends on the gathered rows, so any staleness error changes the result."""
    gen = torch.Generator().manual_seed(7_000 + 100 * step + rank)
    noise = torch.randn(gathered.shape, generator=gen) * 0.01
    return (0.25 * gathered.float() - 0.004 + noise).to(torch.bfloat16)


def exchange_worker(out_dir: Path) -> None:
    import torch.distributed as dist
    t = load("candidate40_worker", RUN / "train.py")
    t.HOSTMEM_CHUNK = EX["chunk"]
    t.HOSTMEM_CPU_THREADS = int(os.environ.get("CHECK_HOSTMEM_THREADS", str(getattr(t, "HOSTMEM_CPU_THREADS", 1))))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    group = dist.new_group(backend="gloo")
    hm = t.HostMemory(ex_config(t), EX["batch"], EX["seq"], torch.device("cpu"), group)
    shm_dir = str(hm.dir)
    gathered = []
    hm.gather(ex_inputs(rank, 0))
    gathered.append(hm.mem.detach().clone())
    for s in range(EX["steps"]):
        hm.mem.grad = ex_grad(rank, s, gathered[s])            # backward of step s
        hm.gather(ex_inputs(rank, s + 1))                       # publish of batch s+1
        gathered.append(hm.mem.detach().clone())
        hm.push(s, EX["lrm"][s])                                # after the boundary of step s
    hm.drain()
    result = {"gathered": torch.stack(gathered), "updates": hm.updates, "dir": shm_dir}
    if rank == 0:
        result.update(state=hm._state.clone(), shadow=hm._shadow.clone())
    dist.barrier()
    hm.close()
    torch.save(result, out_dir / f"rank{rank}.pt")
    dist.destroy_process_group()


def unpack_state(state: torch.Tensor, d: int):
    """HostMemory's packed int32 state rows -> (fp32 master, bf16 m, bf16 v)."""
    moments = state[:, d:].contiguous().view(torch.bfloat16)
    return state[:, :d].contiguous().view(torch.float32), moments[:, :d], moments[:, d:]


def ex_reference(t, stale: int):
    """Single-threaded wrapper: index_add_ over duplicate keys is not reproducible across runs with several CPU threads."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _ex_reference(t, stale)
    finally:
        torch.set_num_threads(threads)


def _ex_reference(t, stale: int):
    """Single-process reference of the same math: dense rank-order sums, mean over ranks, Adam on touched rows
    with fp32 masters and bf16 moments; the gather of batch j sees the tables after update j-1-stale.

    stale=t.HOSTMEM_STALENESS is the implemented schedule; other values are negative controls. Two float64
    Adams run alongside: one storing its moments in bf16 like the implementation, one with exact moments."""
    cfg = ex_config(t)
    k_, r_, d_, w_ = cfg.hostmem_heads, cfg.hostmem_rows, cfg.hostmem_dim, EX["world"]
    offs = torch.arange(k_) * r_
    keys = lambda r, s: (t.hostmem_rows(ex_inputs(r, s), cfg.hostmem_spec, cfg.hostmem_prime, r_) + offs).view(-1)
    w = torch.zeros(k_ * r_, d_)
    m16, v16 = (torch.zeros(k_ * r_, d_, dtype=torch.bfloat16) for _ in range(2))
    w64, m64, v64, x64, mx64, vx64 = (torch.zeros(k_ * r_, d_, dtype=torch.float64) for _ in range(6))
    lr0 = t.VALUE_EMBED_LR * (cfg.n_embd / 768) ** -0.5
    (b1, b2), eps = t.HOSTMEM_BETAS, t.HOSTMEM_EPS
    visible = {-1: w.to(torch.bfloat16)}                 # bf16 tables after update u
    gather = lambda r, j: visible[max(j - 1 - stale, -1)][keys(r, j)].view(EX["batch"], EX["seq"], k_ * d_)
    gathered = {r: [gather(r, 0)] for r in range(w_)}
    for s in range(EX["steps"]):
        grads = {r: ex_grad(r, s, gathered[r][s]) for r in range(w_)}
        acc = torch.zeros(k_ * r_, d_)
        acc64 = torch.zeros(k_ * r_, d_, dtype=torch.float64)
        for r in range(w_):
            acc.index_add_(0, keys(r, s), grads[r].view(-1, d_).float())
            acc64.index_add_(0, keys(r, s), grads[r].view(-1, d_).double())
        rows = torch.unique(torch.cat([keys(r, s) for r in range(w_)]))
        g, n = acc[rows] / w_, s + 1
        step_size, bias2_sqrt = lr0 * EX["lrm"][s] / (1.0 - b1 ** n), math.sqrt(1.0 - b2 ** n)
        wr, m, v = w[rows], m16[rows].float(), v16[rows].float()
        m.lerp_(g, 1.0 - b1)
        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
        m16[rows], v16[rows] = m.to(torch.bfloat16), v.to(torch.bfloat16)
        den = torch.sqrt(v)
        den.div_(bias2_sqrt).add_(eps)
        wr.addcdiv_(m, den, value=-step_size)
        w[rows] = wr
        visible[s] = w.to(torch.bfloat16)
        g64 = acc64[rows] / w_                                     # float64 Adams
        for master, mm, vv, rounded in ((w64, m64, v64, True), (x64, mx64, vx64, False)):
            m_new = b1 * mm[rows] + (1 - b1) * g64
            v_new = b2 * vv[rows] + (1 - b2) * g64 * g64
            if rounded:
                m_new, v_new = m_new.to(torch.bfloat16).double(), v_new.to(torch.bfloat16).double()
            mm[rows], vv[rows] = m_new, v_new
            master[rows] = master[rows] - step_size * m_new / (v_new.sqrt() / bias2_sqrt + eps)
        for r in range(w_):
            gathered[r].append(gather(r, s + 1))
    return {"w": w, "m": m16, "v": v16, "w64_bf16_moments": w64, "w64_exact_moments": x64,
            "gathered": {r: torch.stack(gathered[r]) for r in range(w_)}}


def run_exchange(scratch: Path, shm_root: Path, tag: str, threads: int = 1):
    out = scratch / f"exchange-{tag}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="1", CHECK_HOSTMEM_THREADS=str(threads))
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={EX['world']}", str(Path(__file__).resolve()),
           "--exchange-worker", str(out)]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"exchange worker failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return [torch.load(out / f"rank{r}.pt", weights_only=True) for r in range(EX["world"])], time.time() - t0


def check_exchange(t, scratch: Path) -> dict:
    shm_root = Path(tempfile.mkdtemp(prefix="claude-hostmem-check-", dir="/dev/shm"))
    try:
        a, ta = run_exchange(scratch, shm_root, "a")
        b, tb = run_exchange(scratch, shm_root, "b")
        # Production uses HOSTMEM_CPU_THREADS intra-op threads; the same reference must hold bitwise there too.
        a3, _ = run_exchange(scratch, shm_root, "a3", threads=t.HOSTMEM_CPU_THREADS)
        b3, _ = run_exchange(scratch, shm_root, "b3", threads=t.HOSTMEM_CPU_THREADS)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        for p in shm_root.glob("*/*"):
            p.unlink()
        for p in shm_root.glob("*"):
            p.rmdir()
        shm_root.rmdir()
    assert not leftovers, f"rank 0 must remove its shared-memory directory: {leftovers}"
    assert all(Path(r["dir"]).parent == shm_root for r in a + b) and a[0]["dir"] != b[0]["dir"]
    staleness = t.HOSTMEM_STALENESS
    ref = ex_reference(t, stale=staleness)
    controls = {stale: ex_reference(t, stale=stale) for stale in (staleness - 1, staleness + 1)}
    w_, steps, d_ = EX["world"], EX["steps"], 128
    deterministic = torch.equal(a[0]["state"], b[0]["state"]) and torch.equal(a[0]["shadow"], b[0]["shadow"]) and all(
        torch.equal(a[r]["gathered"], b[r]["gathered"]) for r in range(w_))
    assert deterministic, "two identical runs must give bitwise-identical tables"
    w, m, v = unpack_state(a[0]["state"], d_)
    assert torch.equal(w, ref["w"]) and torch.equal(m, ref["m"]) and torch.equal(v, ref["v"]), \
        "fp32 masters and bf16 moments must equal the single-process reference bitwise"
    assert torch.equal(a[0]["shadow"], w.to(torch.bfloat16)), "bf16 copy must be the rounded masters"
    gathered_equal = all(torch.equal(a[r]["gathered"], ref["gathered"][r]) for r in range(w_))
    assert gathered_equal, "each gather of batch j must see exactly the tables after update j-1-staleness"
    det3 = torch.equal(a3[0]["state"], b3[0]["state"]) and all(torch.equal(a3[r]["gathered"], b3[r]["gathered"]) for r in range(w_))
    assert det3, "with HOSTMEM_CPU_THREADS threads, two runs must still be bitwise identical"
    w3, m3, v3 = unpack_state(a3[0]["state"], d_)
    scale = ref["w"].abs().max().item()
    dw3 = (w3 - ref["w"]).abs().max().item() / scale
    assert torch.equal(w3, ref["w"]) and torch.equal(m3, ref["m"]) and torch.equal(v3, ref["v"]), \
        f"multi-threaded tables must equal the single-process reference bitwise (max rel dw {dw3:.2e})"
    first_difference = {}
    for stale, control in controls.items():
        differs = [j for j in range(steps + 1)
                   if not all(torch.equal(control["gathered"][r][j], ref["gathered"][r][j]) for r in range(w_))]
        assert differs and min(differs) == min(stale, staleness) + 1, (stale, differs)
        first_difference[f"staleness_{stale}"] = min(differs)
    scale = ref["w64_exact_moments"].abs().max()
    rel_rounded = ((w.double() - ref["w64_bf16_moments"]).abs().max() / scale).item()
    rel_exact = ((w.double() - ref["w64_exact_moments"]).abs().max() / scale).item()
    # bf16 moment storage rounds m and v to 2**-8 relative each update (and the rounding feeds back), so the fp32
    # masters may differ from a float64 Adam by about two bf16 units of the update scale: 2**-7 of max |w|.
    tolerance = 2.0 ** -7
    assert rel_rounded < tolerance and rel_exact < tolerance, (rel_rounded, rel_exact)
    touched = int((v != 0).any(dim=1).sum())
    assert all(r["updates"] == steps for r in a + b)
    return {"passed": True, "multi_thread": {"threads": t.HOSTMEM_CPU_THREADS, "two_runs_bitwise_identical": det3,
                                         "max_rel_master_diff_vs_1thread_reference": dw3},
            "world": w_, "steps": steps, "rows_per_head": SMALL_ROWS, "heads": len(t.HOSTMEM_HEADS),
            "dim": d_, "tokens_per_rank": EX["batch"] * EX["seq"], "vocabulary": EX["vocab"],
            "owner_chunk": EX["chunk"], "staleness": staleness, "exchange_slots": t.HOSTMEM_SLOTS,
            "touched_rows_total": touched,
            "masters_and_bf16_moments_equal_single_process_reference_bitwise": True,
            "bf16_copy_is_rounded_master": True, "deterministic_across_two_runs_bitwise": True,
            "gather_j_sees_exactly_update_j_minus_1_minus_staleness": gathered_equal,
            "other_staleness_controls_first_differ_at_batch": first_difference,
            "fp32_vs_float64_adam_rel_err_bf16_stored_moments": rel_rounded,
            "fp32_vs_float64_adam_rel_err_exact_moments": rel_exact,
            "float64_tolerance_rel_to_max_w": tolerance, "float64_tolerance_previous_fp32_moments": 1e-5,
            "shm_directory_removed": True, "torchrun_seconds": [round(ta, 1), round(tb, 1)]}


# -----------------------------------------------------------------------------
# End-to-end main() on CPU (2 gloo ranks, tiny model and tables, real data)

MAIN = dict(world=2, depth=6, n_embd=256, dim=32, batch=2, seconds=45)


def main_worker(out_dir: Path) -> None:
    t = load("candidate40_main", RUN / "train.py")
    build_config = t.build_config
    t.build_config = lambda: build_config(depth=MAIN["depth"], n_embd=MAIN["n_embd"])
    t.HOSTMEM_ROWS, t.HOSTMEM_PRIME, t.HOSTMEM_DIM = SMALL_ROWS, SMALL_PRIME, MAIN["dim"]
    t.PACKED_COMM = False                  # the packed Muon plan needs one rank per chunk (64 on device)
    t.CHECKPOINT_RESERVE_SECONDS = t.HOSTMEM_RESERVE_SECONDS = 0.0
    t.TRAIN_STARTUP_STEPS_EXCLUDED = 1     # restart the budget clock after step 0 of this short CPU run
    sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", str(MAIN["world"]),
                "--device-batch-size", str(MAIN["batch"]),
                "--global-batch-tokens", str(MAIN["batch"] * 1024 * MAIN["world"]),
                "--max-train-seconds", str(MAIN["seconds"]), "--num-steps", "100000", "--no-eval-public",
                "--out-dir", str(out_dir)]
    t.main()


def check_main(t, inference, scratch: Path) -> dict:
    import prepare
    out = scratch / "main"
    shm_root = Path(tempfile.mkdtemp(prefix="claude-hostmem-main-", dir="/dev/shm"))
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="2")
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={MAIN['world']}", str(Path(__file__).resolve()),
           "--main-worker", str(out)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        for p in shm_root.glob("*/*"):
            p.unlink()
        for p in shm_root.glob("*"):
            p.rmdir()
        shm_root.rmdir()
    log = proc.stdout + proc.stderr
    if proc.returncode:
        raise RuntimeError(f"main() failed:\n{log[-6000:]}")
    assert not leftovers, leftovers
    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=True)
    meta, state = payload["meta"], payload["model_state"]
    tables = [state[f"hostmem.{k}.weight"] for k in range(len(t.HOSTMEM_HEADS))]
    assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS) and all(x.dtype == torch.bfloat16 for x in tables)
    assert meta["hostmem_updates"] == meta["step"] and meta["late_ema_samples"] >= 1
    touched = [int((x != 0).any(dim=1).sum()) for x in tables]
    assert all(n > 0 for n in touched), touched
    wrapper = inference.load_for_eval(str(out / "final.pt"), torch.device("cpu"))
    ids = torch.from_numpy(np.random.default_rng(10).integers(0, 32768, size=(1, 64)))
    with torch.no_grad():
        logits = wrapper(ids)
    report = prepare.checkpoint_size_report(out / "final.pt", wrapper.model)
    lines = list(dict.fromkeys(line for line in log.splitlines() if line.startswith("hostmem")))
    assert torch.isfinite(logits).all() and report["within_cap"] and lines
    (out / "final.pt").unlink()
    out.rmdir()
    return {"passed": True, "ranks": MAIN["world"], "depth": MAIN["depth"], "n_embd": MAIN["n_embd"],
            "table_rows": SMALL_ROWS, "table_dim": MAIN["dim"], "steps": meta["step"],
            "hostmem_updates": meta["hostmem_updates"], "rows_trained_per_head": touched,
            "late_ema_samples": meta["late_ema_samples"], "non_param_bytes": report["non_param_bytes"],
            "shm_directory_removed": True, "log_lines": lines[:6]}


# -----------------------------------------------------------------------------
# Checkpoint

def check_checkpoint(t, c, inference, scratch: Path) -> dict:
    import prepare
    with small_tables(t):
        cfg = t.build_config()
        model = build(t, seed=7, external=True)
        with torch.no_grad():
            for block in model.transformer.h:
                block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(13))
        gen = torch.Generator().manual_seed(17)
        tables = [torch.randn(cfg.hostmem_rows, cfg.hostmem_dim, generator=gen) * 0.5 for _ in range(cfg.hostmem_heads)]
        extra = {f"hostmem.{k}.weight": table.to(torch.bfloat16) for k, table in enumerate(tables)}
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            path = Path(tmp) / "final.pt"
            t.save_checkpoint(path, model, {"check": "hostmem"}, extra_state=extra)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS)
            assert all(payload["model_state"][k].dtype == torch.bfloat16 for k in extra)
            wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
            report = prepare.checkpoint_size_report(path, wrapper.model)
            names = {n for n, _ in wrapper.model.named_parameters()}
            assert set(extra) <= names
            ids = torch.from_numpy(np.random.default_rng(8).integers(0, 64, size=(1, 96)))
            model.eval()
            with torch.no_grad():
                got = wrapper(ids).float()
                want = model(ids, mem=host_gather(t, tables, ids)).float()
                max_abs = (got - want).abs().max().item()
                zero = (got - model(ids, mem=torch.zeros_like(host_gather(t, tables, ids))).float()).abs().max().item()
            table_bytes = sum(v.numel() * v.element_size() for v in extra.values())
            assert max_abs == 0.0 and zero > 1e-3 and report["within_cap"], (max_abs, zero, report)
            assert report["param_bytes"] >= table_bytes and report["non_param_bytes"] < 1 << 20
            old = Path(tmp) / "old33.pt"
            control = build(c, seed=3)
            t.save_checkpoint(old, control, {"check": "33-layout"})
            t.load_for_eval(str(old), torch.device("cpu"))   # 33 checkpoints stay loadable (config defaults)
            return {"passed": True, "max_abs_logit_diff": max_abs, "hostmem_table_logit_effect": zero,
                    "payload_keys": list(payload), "table_dtype": "torch.bfloat16",
                    "checkpoint_bytes": report["checkpoint_bytes"], "param_bytes": report["param_bytes"],
                    "table_bytes": table_bytes, "non_param_bytes": report["non_param_bytes"],
                    "within_cap": report["within_cap"], "loads_33_checkpoints": True}


# -----------------------------------------------------------------------------
# Contract at full size

def check_contract(t, inference, scratch: Path, full: bool) -> dict:
    import prepare
    t0 = time.time()
    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
    out = {"prepare_check": "check passed", "prepare_check_seconds": round(time.time() - t0, 1),
           "prepare_check_scope": "static AST checks only (forbidden calls/imports, record_step_boundary)"}
    if not full:
        return out
    threads = torch.get_num_threads()
    torch.set_num_threads(min(32, os.cpu_count() or 1))
    try:
        t0 = time.time()
        scoring = build(t, seed=42)
        t_build = time.time() - t0
        cfg = scoring.config
        n_table = sum(p.numel() for n, p in scoring.named_parameters() if n.startswith("hostmem."))
        n_model = sum(p.numel() for n, p in scoring.named_parameters() if not n.startswith("hostmem."))
        assert n_table == 8 * 67108864 * 64 and cfg.hostmem_rows == 67108864
        ids = torch.from_numpy(np.random.default_rng(9).integers(0, 32768, size=(1, 64)))
        keys = t.hostmem_rows(ids, cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
        gen = torch.Generator().manual_seed(21)
        with torch.no_grad():   # non-zero rows where the probe reads, so the round trip is not vacuous
            for k, table in enumerate(scoring.hostmem):
                rows = keys[..., k].reshape(-1)
                table.weight[rows] = (torch.randn(rows.numel(), cfg.hostmem_dim, generator=gen) * 0.5).to(torch.bfloat16)
            for block in scoring.transformer.h:
                block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(23))
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            path = Path(tmp) / "final.pt"
            train_model = build(t, seed=42, external=True)
            train_model.load_state_dict({k: v for k, v in scoring.state_dict().items() if not k.startswith("hostmem.")})
            t0 = time.time()
            extra = {f"hostmem.{k}.weight": table.weight.detach().clone() for k, table in enumerate(scoring.hostmem)}
            t_clone = time.time() - t0
            t0 = time.time()
            t.save_checkpoint(path, train_model, {"check": "full-size"}, extra_state=extra)
            t_save = time.time() - t0
            del extra, train_model
            t0 = time.time()
            wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
            t_load = time.time() - t0
            report = prepare.checkpoint_size_report(path, wrapper.model)
            scoring.eval()
            with torch.no_grad():
                t0 = time.time()
                got = wrapper(ids)
                t_fwd = time.time() - t0
                want = scoring(ids)
                diff = (got.float() - want.float()).abs().max().item()
                for table in scoring.hostmem:
                    table.weight.zero_()
                effect = (got.float() - scoring(ids).float()).abs().max().item()
            assert report["within_cap"] and diff == 0.0 and effect > 1e-3 and got.shape[-1] == 32768, (report, diff)
            out.update({"full_size_build_seconds": round(t_build, 1), "table_copy_seconds_32_threads": round(t_clone, 2),
                        "full_size_save_seconds": round(t_save, 1), "full_size_load_for_eval_seconds": round(t_load, 1),
                        "full_size_forward_1x64_seconds": round(t_fwd, 2),
                        "hostmem_parameters": n_table, "model_parameters": n_model,
                        "total_parameters": n_table + n_model, "checkpoint_bytes": report["checkpoint_bytes"],
                        "param_bytes": report["param_bytes"], "non_param_bytes": report["non_param_bytes"],
                        "within_cap": report["within_cap"], "logits_equal_after_round_trip": True,
                        "hostmem_logit_effect": effect})
    finally:
        torch.set_num_threads(threads)
    return out


# -----------------------------------------------------------------------------
# Timing at the production size (64 emulated ranks)

TIMING = dict(world=64, batch=16, seq=1024, steps=10, warmup=3, period=0.346, dispatch=0.10, fwd_bwd=0.27)
_SHM: dict = {}


def busy_dispatch(seconds: float) -> None:
    """Stand-in for the main thread's forward/backward dispatch: Python work and tiny torch calls that hold and
    release the GIL, competing with the update thread like the real dispatcher does."""
    end = time.perf_counter() + seconds
    x = torch.zeros(64)
    while time.perf_counter() < end:
        for _ in range(20):
            x = x + 1.0
        sum(i * i for i in range(300))


def timing_child(rank: int, port: int, tokens_path: str, out_path: str, mode: str, world: int) -> None:
    import torch.distributed as dist
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    t = load(f"candidate40_timing_{rank}", RUN / "train.py")
    real_from_file = torch.from_file

    def from_shared(filename, shared=None, size=0, dtype=None):   # anonymous shared memory instead of files
        return torch.frombuffer(_SHM[Path(filename).name], dtype=dtype, count=size)

    torch.from_file = from_shared
    dist.init_process_group("gloo", timeout=timedelta(seconds=600))
    group = dist.new_group(backend="gloo")
    t0 = time.perf_counter()
    hm = t.HostMemory(t.build_config(), TIMING["batch"], TIMING["seq"], torch.device("cpu"), group)
    t_init = time.perf_counter() - t0
    torch.from_file = real_from_file
    jobs = []
    update = hm._update

    def timed_update(*args):
        t1 = time.perf_counter()
        update(*args)
        jobs.append(time.perf_counter() - t1)

    hm._update = timed_update
    tokens = torch.load(tokens_path, weights_only=True)[:, rank]      # [steps + 1, B, T]
    grad = (torch.randn(hm.mem.shape, generator=torch.Generator().manual_seed(rank)) * 1e-3).to(torch.bfloat16)
    rec = []
    dist.barrier()
    hm.gather(tokens[0])
    for s in range(TIMING["steps"]):
        start = time.perf_counter()
        hm.mem.grad = grad
        if mode == "busy":                                 # forward/backward dispatch of step s
            busy_dispatch(TIMING["dispatch"])
        else:
            time.sleep(TIMING["dispatch"])
        g0 = time.perf_counter()
        hm.gather(tokens[s + 1])                           # waits for update s-1, then gathers
        g1 = time.perf_counter()
        time.sleep(max(0.0, start + TIMING["period"] - time.perf_counter()))   # device step and boundary
        p0 = time.perf_counter()
        hm.push(s, 1.0)
        rec.append({"gather_done": g1 - start, "gather_call": g1 - g0, "wait": hm_wait(hm),
                    "push": time.perf_counter() - p0, "stall": max(0.0, g1 - start - TIMING["fwd_bwd"])})
    hm.drain()
    result = {"rank": rank, "init": t_init, "rec": rec, "jobs": jobs, "rows": hm._stats["rows"] / max(1, len(jobs))}
    dist.barrier()
    hm.close()
    torch.save(result, out_path)
    dist.destroy_process_group()


def hm_wait(hm) -> float:
    """Main-thread wait of the latest gather, from the HostMemory statistics (resets them)."""
    st = hm._stats
    wait = st["wait"]
    st["wait"] = 0.0
    return wait


def spin(stop) -> None:
    """Background CPU load standing in for the ~2 cores each training rank keeps busy on device runs."""
    while not stop.is_set():
        sum(i * i for i in range(2000))


def timing_run(scratch: Path, tokens: Path, out_json: Path, mode: str, world: int, load: int) -> None:
    """Fresh process (no OpenMP pool yet): anonymous shared memory, `load` spinners, then `world` forked ranks."""
    import multiprocessing as mp
    import socket
    w_, b_, s_ = world, TIMING["batch"], TIMING["seq"]
    k_, r_, d_ = 8, 4194304, 128
    e_ = b_ * s_ * k_
    sizes = {"state.f32": k_ * r_ * 3 * d_ * 4, "shadow.bf16": k_ * r_ * d_ * 2, "grads.bf16": 2 * w_ * e_ * d_ * 2,
             "index.i64": 2 * w_ * (w_ + 1 + 2 * e_) * 8}
    for name, n in sizes.items():
        _SHM[name] = mmap.mmap(-1, n, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = Path(tempfile.mkdtemp(prefix="timing-sparse-", dir=scratch))   # rank 0's sparse placeholders, never mapped
    os.environ["HOSTMEM_SHM_ROOT"] = str(root)
    ctx = mp.get_context("fork")
    stop = ctx.Event()
    spinners = [ctx.Process(target=spin, args=(stop,), daemon=True) for _ in range(load)]
    for p in spinners:
        p.start()
    procs = [ctx.Process(target=timing_child, args=(r, port, str(tokens), str(scratch / f"timing-{r}.pt"), mode, w_))
             for r in range(w_)]
    t0 = time.time()
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    wall = time.time() - t0
    stop.set()
    for p in spinners:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    res = [torch.load(scratch / f"timing-{r}.pt", weights_only=True) for r in range(w_)]
    for r in range(w_):
        (scratch / f"timing-{r}.pt").unlink()
    assert not any(root.iterdir()), "rank 0 must remove its directory"
    root.rmdir()
    warm = TIMING["warmup"]
    jobs = np.array([r["jobs"][warm:] for r in res]) * 1e3          # [rank, step]
    steady = lambda key: np.array([[x[key] for x in r["rec"][warm:]] for r in res]) * 1e3
    gather_call, wait, stall, push = steady("gather_call"), steady("wait"), steady("stall"), steady("push")
    out = {"scope": f"{w_} forked CPU processes run the real HostMemory (update thread, gloo barriers, gathers) on "
                    "full-size tables in anonymous shared memory; each device step is emulated (period "
                    f"{TIMING['period']} s, forward/backward done at {TIMING['fwd_bwd']} s, gather called after "
                    f"{TIMING['dispatch']} s of dispatch, which is " + ("a Python-busy loop" if mode == "busy" else
                    "a sleep") + f"); {load} background spinner processes. No device copies.",
           "dispatch_mode": mode, "background_spinners": load,
           "world": w_, "tokens_per_rank": b_ * s_, "heads": k_, "rows": r_, "dim": d_,
           "steps": TIMING["steps"], "warmup_steps_excluded": warm, "wall_seconds": round(wall, 1),
           "init_seconds_median": round(float(np.median([r["init"] for r in res])), 2),
           "owner_rows_per_update_mean": round(float(np.mean([r["rows"] for r in res]))),
           "update_job_ms": {"mean": round(float(jobs.mean()), 1), "p50": round(float(np.median(jobs)), 1),
                             "p95": round(float(np.percentile(jobs, 95)), 1), "max": round(float(jobs.max()), 1),
                             "per_step_max_over_ranks_mean": round(float(jobs.max(axis=0).mean()), 1)},
           "gather_ms_excluding_wait": {"p50": round(float(np.median(gather_call - wait)), 1),
                                        "p95": round(float(np.percentile(gather_call - wait, 95)), 1)},
           "main_thread_wait_ms": {"mean": round(float(wait.mean()), 1), "max": round(float(wait.max()), 1)},
           "push_host_copy_ms_p50": round(float(np.median(push)), 1),
           "emulated_device_stall_ms": {"mean": round(float(stall.mean()), 1), "max": round(float(stall.max()), 1)}}
    out_json.write_text(json.dumps(out, indent=2) + "\n")


def device_jobs_active() -> list[str]:
    """Training or scoring processes of any session (the run_control launch guard's patterns)."""
    active = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if args and (b"python" in Path(args[0].decode(errors="replace")).name.encode() or b"torchrun" in args[0]):
            if any(a.endswith(b"/train.py") or a == b"core_eval.score" for a in args) or (
                    b"prepare.py" in args and b"eval-public" in args):
                active.append(proc.name)
    return active


def check_timing(t, scratch: Path) -> dict:
    tokens = scratch / "timing-tokens.pt"
    out_json = scratch / "timing.json"
    t0 = time.time()
    torch.save(real_tokens(TIMING["steps"] + 1, TIMING["world"], TIMING["batch"], TIMING["seq"]), tokens)
    out = {"tokenize_seconds": round(time.time() - t0, 1)}
    w_ = TIMING["world"]
    for mode, world, load in (("sleep", w_, 0), ("busy", w_, w_), ("busy", w_, 2 * w_), ("busy", w_, 0), ("sleep", 1, 0)):
        busy = device_jobs_active()
        if busy:   # never load the CPU under another session's device job
            out[f"world{world}_dispatch_{mode}_load{load}"] = {"skipped": f"device jobs active: {busy[:4]}"}
            continue
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--timing-run", str(scratch),
                               str(tokens), str(out_json), mode, str(world), str(load)],
                              capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
        if proc.returncode:
            raise RuntimeError(f"timing run failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}")
        out[f"world{world}_dispatch_{mode}_load{load}"] = json.loads(out_json.read_text())
        out_json.unlink()
    tokens.unlink()
    return out


def real_tokens(steps: int, world: int, batch: int, seq: int) -> torch.Tensor:
    """[steps, world, batch, seq] int32 ids from the training documents (shards are only read)."""
    import prepare
    tok = prepare.ensure_tokenizer(build_if_missing=False)
    need = steps * world * batch * seq
    stream: list[int] = []
    batches = prepare._document_batches("train", 0, 64, 128)
    while len(stream) < need:
        docs, _ = next(batches)
        for ids in tok.encode(docs, prepend=tok.get_bos_token_id(), num_threads=8):
            stream.extend(ids)
    return torch.tensor(stream[:need], dtype=torch.int32).view(steps, world, batch, seq)


def main() -> None:
    if "--exchange-worker" in sys.argv:
        exchange_worker(Path(sys.argv[sys.argv.index("--exchange-worker") + 1]))
        return
    if "--main-worker" in sys.argv:
        main_worker(Path(sys.argv[sys.argv.index("--main-worker") + 1]))
        return
    if "--timing-run" in sys.argv:
        i = sys.argv.index("--timing-run")
        timing_run(*(Path(a) for a in sys.argv[i + 1:i + 4]), sys.argv[i + 4], int(sys.argv[i + 5]),
                   int(sys.argv[i + 6]))
        return
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(expected_source())
        (RUN / "inference.py").write_bytes((CONTROL / "inference.py").read_bytes())
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t = load("candidate40", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    inference = load("inference40", RUN / "inference.py")
    results = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed"}
    sections = [("source", lambda: check_source(plan)), ("hash", lambda: check_hash(t)),
                ("model", lambda: check_model(t, c)), ("exchange", lambda: check_exchange(t, scratch)),
                ("checkpoint", lambda: check_checkpoint(t, c, inference, scratch)),
                ("main", lambda: check_main(t, inference, scratch)),
                ("contract", lambda: check_contract(t, inference, scratch, "--skip-full" not in sys.argv))]
    if "--timing" in sys.argv:   # heavy: 64 forked ranks on full-size tables; only on an idle host
        sections.append(("timing", lambda: check_timing(t, scratch)))
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    for name, fn in sections:
        if only is None or name in only:
            busy = device_jobs_active()
            if busy and name not in SMALL_SECTIONS:   # heavy sections never run under another session's device job
                raise RuntimeError(f"device jobs active {busy[:4]}; rerun {name} when the host is idle")
            t0 = time.time()
            results[name] = fn()
            results[name]["seconds"] = round(time.time() - t0, 1)
            print(name, json.dumps(results[name])[:400], flush=True)
    if only is None:
        (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    elif "--merge" in sys.argv:   # rerun of single sections, recorded into the existing file
        merged = json.loads((RUN / "artifacts/local-checks.json").read_text())
        merged.update({k: v for k, v in results.items() if k in only})
        merged.setdefault("rerun_sections", {}).update({k: results["checked_at_utc"] for k in only})
        (RUN / "artifacts/local-checks.json").write_text(json.dumps(merged, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("48-narrow-hostmem67m CPU checks: PASS")


if __name__ == "__main__":
    main()
