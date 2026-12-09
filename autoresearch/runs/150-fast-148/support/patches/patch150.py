#!/usr/bin/env python3
"""(150) run 150 speed patch: anchored edits on autoresearch/runs/150-fast-148/train.py (sha256 7663ed8a...).

Every switch defaults to off; with all of them off the edited lines run exactly as 7663ed8a's.

  R150_EARLY_D2H=1   (needs R149_PIN=1|nrt) the host-memory gradient of update k (the mem leaf's grad) is copied
                     device->host with non_blocking=True into its pinned staging buffer right after the backward is
                     queued, i.e. in stream order before the gradient sync / optimizer / next-batch copies, instead of a
                     blocking copy after the step's synchronize. The update's closing synchronize waits for it, so
                     push(k) (after that synchronize) only queues the update job: the blocking device->host copy and
                     its stream round trip leave the idle gap between updates. Same bytes into the same buffer before
                     the same reader (the update thread reads the stage after push): bitwise.
  R150_LOSS_NB=1     the logged loss of update k is copied with non_blocking=True into a pinned fp32 scalar just before
                     the closing synchronize, and read from it after the synchronize (no .item() round trip): bitwise.
  R150_OWNER_NICE=N  nice level of the host-memory update thread (BACKGROUND_THREAD_NICE, 10 in 7663ed8a).
  R150_PIN_DONTFORK=1  madvise(MADV_DONTFORK) on the R149_PIN buffers (page-aligned whole pages only), so the far-end
                     miner / n-gram workers forked after HostMemory never share those pages: no copy-on-write can move
                     a pinned page away from the device's view (the R149_PIN=nrt fork risk). Scheduling/memory only.

  R150_TIMING=1      per-update host phase timers (time.perf_counter only): every rank prints one "t150" line for an
                     update slower than R150_TIMING_SLOW seconds (default 1.5, from update 20 on), rank 0 also every 100
                     updates. Phases: fwd+bwd dispatch, gradient sync, optimizer + prep, next batch (of which the
                     loader-queue wait and the hostmem gather), closing synchronize, push. Observation only.

  R150_SWITCH_INTERVAL=S  sys.setswitchinterval(S) at the start of main() (CPython's GIL hand-off interval, 0.005 s by
                     default): the training thread waits less for the GIL held by the loader's pure-Python packing
                     thread before each op dispatch. Scheduling only.

  R150_PYPROF=1      diagnostic only: on the ranks in R150_PYPROF_RANKS (default "0"), a daemon thread samples every
                     thread's Python stack every R150_PYPROF_MS ms (default 5) from update R150_PYPROF_FROM (default 100)
                     on, and prints the most frequent innermost train.py frames per thread (with the innermost frame of
                     any file) at the screen exit. Observation only; never for a scored run.

  R150_D2H_CHUNKS=N  push() copies the host-memory gradient (32 MiB bf16 at 16 heads) device->host as N contiguous
                     row chunks (N blocking copies) instead of one copy. One-core benchmark (bench_d2h2): a single 32 MiB
                     read takes 12.6 ms, two 16 MiB reads 3.0 ms (pinned) / 3.4 ms (pageable): the runtime's read is
                     much slower above 16 MiB. Same bytes into the same buffer: bitwise. N must divide the rows.

  R150_XU_QUEUE=N    sets NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=N before torch is imported: torch-neuronx's limit of
                     device executions in flight per execution unit (8 by default, OperationExecutionEngine.h), so the
                     device has more queued work when a runtime thread is late. Scheduling only.

Usage: python3 patch150.py [BASE [OUT]]   (prints the output sha256)
"""
import hashlib
import sys

BASE_SHA = "7663ed8ae7abc2cdcf1b053507b6d2e036ac1aaae9475e54006294e41cd8a23e"

EDITS = [
    # ---- switches (module level, next to the R149 ones)
    ("""if PIN149 == "nrt":
    os.environ["TORCH_NEURONX_USE_PINNED_MALLOC"] = "1"
""", """if PIN149 == "nrt":
    os.environ["TORCH_NEURONX_USE_PINNED_MALLOC"] = "1"
# (150) speed switches, default off (patch150.py docstring): early non-blocking hostmem D2H, non-blocking loss read,
# owner-thread nice, MADV_DONTFORK on the pinned buffers
EARLY_D2H150 = os.environ.get("R150_EARLY_D2H", "0") == "1"
LOSS_NB150 = os.environ.get("R150_LOSS_NB", "0") == "1"
PIN_DONTFORK150 = os.environ.get("R150_PIN_DONTFORK", "0") == "1"
if EARLY_D2H150 and PIN149 == "0":
    raise ValueError("(150) R150_EARLY_D2H=1 needs R149_PIN=1 or nrt (the pinned staging buffers)")
"""),
    ("""BACKGROUND_THREAD_NICE = 10
""", """BACKGROUND_THREAD_NICE = int(os.environ.get("R150_OWNER_NICE", "10"))   # (150) R150_OWNER_NICE; 10 as before
"""),
    # ---- pinned buffers: optional MADV_DONTFORK
    ("""    print0(f"(149) R149_PIN={PIN149}: {len(rows) + len(stage)} pinned hostmem buffers of {e_ * d_ * 2 / 2 ** 20:.1f} MiB")
    return rows, stage
""", """    print0(f"(149) R149_PIN={PIN149}: {len(rows) + len(stage)} pinned hostmem buffers of {e_ * d_ * 2 / 2 ** 20:.1f} MiB")
    if PIN_DONTFORK150:
        print0(f"(150) R150_PIN_DONTFORK: {_dontfork150(rows + stage)}")
    return rows, stage


def _dontfork150(tensors) -> str:
    \"\"\"(150) madvise(MADV_DONTFORK) over the whole pages inside each tensor's bytes (never a page it shares with other
    data); a status line. Scheduling/memory only: forked children (miner, n-gram workers) never touch these buffers.\"\"\"
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    page, done, bad = 4096, 0, 0
    for t in tensors:
        lo = t.data_ptr()
        hi = lo + t.numel() * t.element_size()
        a, b = -(-lo // page) * page, hi // page * page
        if b <= a:
            bad += 1
            continue
        if libc.madvise(a, b - a, 10) != 0:   # MADV_DONTFORK
            bad += 1
        else:
            done += b - a
    return f"{done / 2 ** 20:.1f} MiB not inherited by forks, {bad} buffers failed"
"""),
    # ---- HostMemory: early non-blocking D2H into the stage, push skips its copy then
    ("""        self.mem = self._mems[0]
        self._cond = threading.Condition()
""", """        self.mem = self._mems[0]
        self._early150 = None   # (150) R150_EARLY_D2H: the step whose gradient is already queued into its stage
        self._cond = threading.Condition()
"""),
    ("""    @torch.no_grad()
    def push(self, step: int, lrm: float) -> None:
        \"\"\"After the boundary of `step`: mem[step % 2].grad into host shared memory, then queue update `step`.\"\"\"
        if len(self._pending) != 2:
            raise RuntimeError("host-memory push needs the rows of batches step and step+1")
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
        leaf = self._mems[step % 2]   # batch `step`'s leaf (one micro-batch per update: batch j is step j)
        grad = leaf.grad
        if self._stage is not None:   # (149) R149_PIN: into pinned staging; the update thread copies it into the slot
""", """    @torch.no_grad()
    def early_d2h150(self, step: int) -> bool:
        \"\"\"(150) R150_EARLY_D2H: queue mem[step % 2].grad -> stage[step % S] (non_blocking, pinned target: no stream
        synchronize), right after the backward; the step's closing synchronize completes it before push(step).\"\"\"
        grad = self._mems[step % 2].grad
        if self._stage is None or grad is None or not grad.is_contiguous():
            self._early150 = None
            return False
        self._stage[step % HOSTMEM_SLOTS].copy_(grad.view(self.entries, self.dim), non_blocking=True)
        self._early150 = step
        return True

    @torch.no_grad()
    def push(self, step: int, lrm: float) -> None:
        \"\"\"After the boundary of `step`: mem[step % 2].grad into host shared memory, then queue update `step`.\"\"\"
        if len(self._pending) != 2:
            raise RuntimeError("host-memory push needs the rows of batches step and step+1")
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
        leaf = self._mems[step % 2]   # batch `step`'s leaf (one micro-batch per update: batch j is step j)
        grad = leaf.grad
        if self._early150 == step:   # (150) R150_EARLY_D2H: the stage already holds it (completed by the synchronize)
            self._early150 = None
        elif self._stage is not None:   # (149) R149_PIN: into pinned staging; the update thread copies it into the slot
"""),
    # ---- main loop: queue the early D2H after the backward
    ("""        # The FP8 weight copies are only read by the forward/backward: free them (~0.9 GB at width
        # 1536) before the gradient-sync buffers are allocated. The next forward rebuilds them.
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        sync_gradients()
""", """        if EARLY_D2H150 and hostmem is not None and not (SPD2_LATE_PUSH and spd2_can_hold(hostmem, step)):
            hostmem.early_d2h150(step)   # (150) queued behind the backward, before the gradient sync
        # The FP8 weight copies are only read by the forward/backward: free them (~0.9 GB at width
        # 1536) before the gradient-sync buffers are allocated. The next forward rebuilds them.
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        sync_gradients()
"""),
    # ---- main loop: non-blocking loss read
    ("""        if gcm is not None:   # (147) the next update's buckets (before this update's writes: one update stale)
            gcm.stage(*batches[0][2]["cpu"])
        synchronize(device)
        record_step_boundary(step)
""", """        if gcm is not None:   # (147) the next update's buckets (before this update's writes: one update stale)
            gcm.stage(*batches[0][2]["cpu"])
        _loss150 = None
        if LOSS_NB150 and device.type == "neuron" and last_loss.dtype == torch.float32 and last_loss.numel() == 1:
            if _LOSS_HOST150[0] is None:
                _LOSS_HOST150[0] = torch.zeros(1, dtype=torch.float32, pin_memory=True)
            _loss150 = _LOSS_HOST150[0]
            _loss150.copy_(last_loss.reshape(1), non_blocking=True)   # (150) completed by the synchronize below
        synchronize(device)
        record_step_boundary(step)
"""),
    ("""        train_loss = float(last_loss.item())
""", """        train_loss = float(_loss150[0]) if _loss150 is not None else float(last_loss.item())   # (150) R150_LOSS_NB
"""),
    ("""_EMB_COMPACT = None
_NGRAM_COMPACT = None
""", """_EMB_COMPACT = None
_NGRAM_COMPACT = None
_LOSS_HOST150 = [None]   # (150) R150_LOSS_NB: the pinned fp32 loss scalar (allocated at the first update)
"""),
]

TIMING_EDITS = [
    ("""PIN_DONTFORK150 = os.environ.get("R150_PIN_DONTFORK", "0") == "1"
""", """PIN_DONTFORK150 = os.environ.get("R150_PIN_DONTFORK", "0") == "1"
TIMING150 = os.environ.get("R150_TIMING", "0") == "1"
TIMING150_SLOW = float(os.environ.get("R150_TIMING_SLOW", "1.5"))
_T150 = {"qwait": 0.0, "gather": 0.0}   # (150) R150_TIMING: loader-queue wait / hostmem gather of the last next()
"""),
    ("""        item = ready.get()
""", """        _tq150 = time.perf_counter()
        item = ready.get()
        _T150["qwait"] = time.perf_counter() - _tq150
"""),
    ("""        mem = hostmem.gather(cpu_inputs, *counts) if hostmem is not None else None
""", """        _tg150 = time.perf_counter()
        mem = hostmem.gather(cpu_inputs, *counts) if hostmem is not None else None
        _T150["gather"] = time.perf_counter() - _tg150
"""),
    ("""        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        sync_gradients()
        lrm = lr_multiplier(step, synced_progress)
""", """        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        _ta150 = time.perf_counter()
        sync_gradients()
        _tb150 = time.perf_counter()
        lrm = lr_multiplier(step, synced_progress)
"""),
    ("""        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        if xolt is not None and hasattr(xolt, "stage"):
            # (xolt3)""", """        _tc150 = time.perf_counter()
        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        _td150 = time.perf_counter()
        if xolt is not None and hasattr(xolt, "stage"):
            # (xolt3)"""),
    ("""        synchronize(device)
        record_step_boundary(step)
""", """        _te0150 = time.perf_counter()
        synchronize(device)
        _te150 = time.perf_counter()
        record_step_boundary(step)
        _tr150 = time.perf_counter()
"""),
    ("""        dt = time.monotonic() - t0
""", """        dt = time.monotonic() - t0
        if TIMING150 and ((dt > TIMING150_SLOW and step >= 20) or (rank == 0 and step % 100 == 0)):
            _tf150 = time.perf_counter()
            _t0150 = _tf150 - dt
            print(f"t150 rank {rank} step {step} dt {dt:.3f} | fwdbwd {_ta150 - _t0150:.3f} sync {_tb150 - _ta150:.3f} "
                  f"opt {_tc150 - _tb150:.3f} next {_td150 - _tc150:.3f} (qwait {_T150['qwait']:.3f} gather "
                  f"{_T150['gather']:.3f}) pre {_te0150 - _td150:.3f} syncdev {_te150 - _te0150:.3f} "
                  f"push {_tf150 - _te150:.3f} (boundary {_tr150 - _te150:.3f})", flush=True)
"""),
]
EDITS = EDITS + TIMING_EDITS

SWITCH_EDITS = [
    ("""    args = parser.parse_args()

    # Reject an accidental partial-allocation launch""", """    args = parser.parse_args()
    if os.environ.get("R150_SWITCH_INTERVAL"):   # (150) GIL hand-off interval (scheduling only)
        import sys as _sys150
        _sys150.setswitchinterval(float(os.environ["R150_SWITCH_INTERVAL"]))
        print0(f"(150) sys.setswitchinterval({_sys150.getswitchinterval():g})")

    # Reject an accidental partial-allocation launch"""),
]
EDITS = EDITS + SWITCH_EDITS

PYPROF_EDITS = [
    ("""_LOSS_HOST150 = [None]   # (150) R150_LOSS_NB: the pinned fp32 loss scalar (allocated at the first update)
""", """_LOSS_HOST150 = [None]   # (150) R150_LOSS_NB: the pinned fp32 loss scalar (allocated at the first update)
_PYPROF150 = {"on": False, "counts": None, "n": 0}


def _pyprof150_start(rank: int):
    \"\"\"(150) R150_PYPROF: start the stack sampler thread on the selected ranks (diagnostic only).\"\"\"
    if os.environ.get("R150_PYPROF", "0") != "1":
        return
    if str(rank) not in os.environ.get("R150_PYPROF_RANKS", "0").split(","):
        return
    import sys as _s
    import collections as _c
    period = float(os.environ.get("R150_PYPROF_MS", "5")) / 1000.0
    counts = _c.Counter()
    _PYPROF150["counts"] = counts
    me = __file__

    def run():
        names = {}
        own = threading.get_ident()
        while True:
            time.sleep(period)
            if not _PYPROF150["on"]:
                continue
            _PYPROF150["n"] += 1
            for tid, fr in _s._current_frames().items():
                if tid == own:
                    continue
                if tid not in names:
                    names = {t.ident: t.name for t in threading.enumerate()}
                leaf = f"{os.path.basename(fr.f_code.co_filename)}:{fr.f_lineno}:{fr.f_code.co_name}"
                f, mine = fr, None
                while f is not None:
                    if f.f_code.co_filename == me:
                        mine = f"{f.f_lineno}:{f.f_code.co_name}"
                        break
                    f = f.f_back
                counts[(names.get(tid, str(tid)), mine, leaf)] += 1

    threading.Thread(target=run, name="pyprof150", daemon=True).start()


def _pyprof150_report(rank: int):
    c = _PYPROF150["counts"]
    if c is None:
        return
    n = max(1, _PYPROF150["n"])
    lines = [f"pyprof150 rank {rank}: {n} samples"]
    for (th, mine, leaf), k in c.most_common(60):
        lines.append(f"pyprof150 rank {rank} {100.0 * k / n:5.1f}% {th} | {mine} | {leaf}")
    print("\\n".join(lines), flush=True)
"""),
    ("""    loop_started = time.monotonic()
""", """    _pyprof150_start(rank)   # (150) R150_PYPROF (diagnostic)
    loop_started = time.monotonic()
"""),
    ("""        dt = time.monotonic() - t0
""", """        dt = time.monotonic() - t0
        if _PYPROF150["counts"] is not None and step + 1 == int(os.environ.get("R150_PYPROF_FROM", "100")):
            _PYPROF150["on"] = True
"""),
    ("""        print0(f"xolt2 screen: stopped after {step} updates (R119_XOLT_SCREEN_STEPS); no checkpoint")
""", """        print0(f"xolt2 screen: stopped after {step} updates (R119_XOLT_SCREEN_STEPS); no checkpoint")
        _PYPROF150["on"] = False
        _pyprof150_report(rank)   # (150) R150_PYPROF (diagnostic)
"""),
]
EDITS = EDITS + PYPROF_EDITS

CHUNK_EDITS = [
    ("""LOSS_NB150 = os.environ.get("R150_LOSS_NB", "0") == "1"
""", """LOSS_NB150 = os.environ.get("R150_LOSS_NB", "0") == "1"
D2H_CHUNKS150 = int(os.environ.get("R150_D2H_CHUNKS", "1") or "1")   # (150) push's device->host copy in N row chunks
if D2H_CHUNKS150 < 1:
    raise ValueError("(150) R150_D2H_CHUNKS must be >= 1")
"""),
    ("""            if grad is None:
                stage.zero_()
            else:
                stage.copy_(grad.reshape(self.entries, self.dim))
        elif grad is None:
            target.zero_()
        else:
            target.copy_(grad.reshape(self.entries, self.dim))
        leaf.grad = None
""", """            if grad is None:
                stage.zero_()
            else:
                _d2h150(stage, grad.reshape(self.entries, self.dim))
        elif grad is None:
            target.zero_()
        else:
            _d2h150(target, grad.reshape(self.entries, self.dim))
        leaf.grad = None
"""),
    ("""def _dontfork150(tensors) -> str:
""", """def _d2h150(dst: torch.Tensor, src: torch.Tensor) -> None:
    \"\"\"(150) dst.copy_(src) (device -> host, blocking) as R150_D2H_CHUNKS contiguous row chunks; one copy when 1.\"\"\"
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


def _dontfork150(tensors) -> str:
"""),
]
EDITS = EDITS + CHUNK_EDITS

XU_EDITS = [
    ("""if PIN149 == "nrt":
    os.environ["TORCH_NEURONX_USE_PINNED_MALLOC"] = "1"
""", """if PIN149 == "nrt":
    os.environ["TORCH_NEURONX_USE_PINNED_MALLOC"] = "1"
if os.environ.get("R150_XU_QUEUE"):   # (150) in-flight executions per XU (torch-neuronx default 8), before torch
    os.environ["NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS"] = str(int(os.environ["R150_XU_QUEUE"]))
"""),
]
EDITS = XU_EDITS + EDITS


def render(text: str) -> str:
    for old, new in EDITS:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"anchor matched {n} times:\n{old[:300]}")
        text = text.replace(old, new)
    return text


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/150-fast-148/train.py"
    out = sys.argv[2] if len(sys.argv) > 2 else "/mnt/frontier-data/frontier-tmp/150-speed/src/train_150s.py"
    text = open(base, encoding="utf-8").read()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if sha != BASE_SHA:
        raise SystemExit(f"base sha {sha} != {BASE_SHA}")
    res = render(text)
    open(out, "w", encoding="utf-8").write(res)
    print(hashlib.sha256(res.encode()).hexdigest(), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
