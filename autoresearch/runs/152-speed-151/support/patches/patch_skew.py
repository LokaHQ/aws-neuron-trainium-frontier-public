#!/usr/bin/env python3
"""(152 speed4-skew) patch_skew.py IN OUT: anchored, default-off scheduling switches for the 64-rank skew.

R152_OWNER_GATE=fwd|bwd  the host-memory update thread starts update s only after the training thread has dispatched
                         the forward ("fwd") or forward+backward ("bwd") of update s+1, so its memory-heavy aggregate /
                         Adam passes (~450 ms per update, 64 ranks at once) and its GIL use no longer overlap the
                         host-bound forward dispatch. Same updates in the same order (barriers and the staleness wait
                         are unchanged); timing only -> bitwise by construction. Deadlock-free: update s is needed by the
                         gather of batch s+3 (in update s+1's next(), after its forward and backward dispatch); drain()
                         sets _final and releases the gate.
R152_D2H_REUSE=1         (needs R150_D2H_TEMP=1) push reads mem.grad with the same NRT direct read that .cpu() uses
                         (copy_neuron_to_cpu), but into persistent pre-faulted CPU chunks per slot instead of fresh
                         tensors (no page faults / zeroing of 32 MiB per update). Same bytes -> bitwise. Slot p is
                         rewritten by push(s+3), after update s has copied it (gather of batch s+5 waits for update s+2).
R152_SKEW_LOG=<dir>      diagnostic: per-rank host timeline per update (loop top, forward/backward dispatched, sync,
                         next, synchronize, push end, main-thread schedstat run/wait and context switches) and the
                         update thread's start/end, appended to <dir>/skew152-rank<r>.txt after updates 0, 1 and every 25th.
R152_EARLY_NEXT=1         the next update's batches (hostmem gather, the hm8 code H2D + decode, input H2Ds) are taken
                         right after the backward dispatch, before sync_gradients, instead of after optimizer.step. On the
                         device the copies then run right after the backward, inside the fast ranks' wait for the slowest
                         rank at the first reduce-scatter, instead of in the post-step window of every rank. Same batches,
                         same buffers by parity (batch s+1 fills set (s+1)%2, last read by batch s-1, complete), same
                         gather/update order (gather(j) still waits for update j-3); the loader globals it sets are only
                         read by the next forward. Timing only -> bitwise by construction.
Unset switches = the input source's behaviour bit for bit.
"""
import sys

IN, OUT = sys.argv[1], sys.argv[2]
src = open(IN).read()


def sub(anchor, new, count=1):
    global src
    n = src.count(anchor)
    assert n == count, f"anchor matched {n} times (want {count}): {anchor[:120]!r}"
    src = src.replace(anchor, new)


# 1. module-level switches and helpers (literal env reads)
A1 = 'D2H_TEMP150 = os.environ.get("R150_D2H_TEMP", "0") == "1"   # (150 speed2) push D2H into fresh CPU tensors\n'
sub(A1, A1 + r'''OWNER_GATE152 = os.environ.get("R152_OWNER_GATE", "")   # (152 speed4-skew) update s after update s+1's fwd/bwd dispatch
D2H_REUSE152 = os.environ.get("R152_D2H_REUSE", "") == "1"   # (152 speed4-skew) push D2H into persistent CPU chunks
EARLY_NEXT152 = os.environ.get("R152_EARLY_NEXT", "") == "1"   # (152 speed4-skew) next batches before the gradient sync
SKEW_LOG152 = os.environ.get("R152_SKEW_LOG", "")   # (152 speed4-skew) diagnostic: per-rank host timeline directory
if OWNER_GATE152 not in ("", "fwd", "bwd"):
    raise ValueError(f"(152) R152_OWNER_GATE={OWNER_GATE152!r} (unset, fwd or bwd)")
if D2H_REUSE152 and not D2H_TEMP150:
    raise ValueError("(152) R152_D2H_REUSE=1 needs R150_D2H_TEMP=1")
_SKEW152 = {"rows": [], "owner": [], "n": 0}


def _skew152_sched():
    """(152) main-thread (run ns, runqueue-wait ns, voluntary, involuntary switches) of the calling thread."""
    try:
        with open("/proc/thread-self/schedstat") as f:
            run, wait = f.read().split()[:2]
        with open("/proc/thread-self/status") as f:
            st = f.read()
        v = int(st.split("\nvoluntary_ctxt_switches:")[1].split()[0])
        nv = int(st.split("nonvoluntary_ctxt_switches:")[1].split()[0])
        return (int(run), int(wait), v, nv)
    except (OSError, IndexError, ValueError):
        return (0, 0, 0, 0)


def _skew152_flush(rank):
    """(152) append the buffered rows to <R152_SKEW_LOG>/skew152-rank<r>.txt."""
    rows, own = _SKEW152["rows"], _SKEW152["owner"]
    _SKEW152["rows"], _SKEW152["owner"] = [], []
    try:
        os.makedirs(SKEW_LOG152, exist_ok=True)
        with open(os.path.join(SKEW_LOG152, f"skew152-rank{rank:02d}.txt"), "a") as f:
            for r in rows:
                f.write("U " + " ".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")
            for o in own:
                f.write("O " + " ".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in o) + "\n")
    except OSError as exc:
        print(f"(152) R152_SKEW_LOG write failed: {exc}", flush=True)


def _gate152_signal(hostmem, step):
    """(152) R152_OWNER_GATE: update `step`'s forward (or backward) is dispatched; the update thread may start update step-1."""
    with hostmem._cond:
        hostmem._gate152 = step
        hostmem._cond.notify_all()


def _d2h_reuse152(hm, p, src):
    """(152) R152_D2H_REUSE: src (device, contiguous rows) as R150_D2H_CHUNKS row chunks read straight into slot p's
    persistent CPU chunks (the NRT read .cpu() performs, into a pre-faulted destination)."""
    k = D2H_CHUNKS150
    n = src.shape[0]
    if n % k:
        raise ValueError(f"(152) R150_D2H_CHUNKS={k} does not divide {n} rows")
    m = n // k
    bufs = getattr(hm, "_reuse152", None)
    if bufs is None:
        bufs = hm._reuse152 = [[torch.zeros((m,) + tuple(src.shape[1:]), dtype=src.dtype) for _ in range(k)]
                               for _ in range(HOSTMEM_SLOTS)]
        print0(f"(152) R152_D2H_REUSE: {HOSTMEM_SLOTS} x {k} persistent CPU chunks of "
               f"{bufs[0][0].numel() * bufs[0][0].element_size() / 2 ** 20:.1f} MiB")
    out = bufs[p]
    direct = None
    if src.device.type == "neuron":
        import torch_neuronx as _tnx152
        direct = _tnx152._C._nrt_copy_neuron_to_cpu_tensor
    for i in range(k):
        chunk = src[i * m:(i + 1) * m]
        if out[i].shape != chunk.shape or out[i].dtype != chunk.dtype or not chunk.is_contiguous():
            raise RuntimeError(f"(152) R152_D2H_REUSE: chunk {tuple(chunk.shape)} {chunk.dtype} vs buffer {tuple(out[i].shape)}")
        if direct is not None:
            direct(chunk, out[i], False)   # blocking: synchronizes the stream, as .cpu() does
        else:
            out[i].copy_(chunk)
    return list(out)
''')

# 2. update thread: gate before each update, plus timeline marks
A2 = "                self._update(*job)\n"
sub(A2, '''                if OWNER_GATE152:   # (152) R152_OWNER_GATE: after update job[0]+1's forward (backward) dispatch
                    with self._cond:
                        while getattr(self, "_gate152", -1) < job[0] + 1 and not self._final and self._error is None:
                            self._cond.wait()
                if SKEW_LOG152:
                    _SKEW152["owner"].append((job[0], "start", time.perf_counter()))
                self._update(*job)
                if SKEW_LOG152:
                    _SKEW152["owner"].append((job[0], "end", time.perf_counter()))
''')

# 3. training loop: loop-top mark
A3 = "    while step < num_steps:\n        t0 = time.monotonic()\n"
sub(A3, A3 + '''        if SKEW_LOG152:   # (152) diagnostic
            _sk152 = [time.perf_counter(), _skew152_sched()]
''')

# 4. forward dispatched
A4 = '            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=loader_state["mem"])\n'
sub(A4, A4 + '''            if OWNER_GATE152 == "fwd" and hostmem is not None:
                _gate152_signal(hostmem, step)   # (152) R152_OWNER_GATE=fwd
            if SKEW_LOG152:
                _sk152 += [time.perf_counter(), _skew152_sched()]
''')

# 5. backward dispatched
A5 = "            (loss if grad_accum_steps == 1 else loss / grad_accum_steps).backward()\n"
sub(A5, A5 + '''            if OWNER_GATE152 == "bwd" and hostmem is not None:
                _gate152_signal(hostmem, step)   # (152) R152_OWNER_GATE=bwd
            if SKEW_LOG152:
                _sk152.append(time.perf_counter())
''')

# 6. push D2H into persistent chunks
A6 = "                self._temp150[step % HOSTMEM_SLOTS] = _d2h_temp150(grad.reshape(self.entries, self.dim))\n"
sub(A6, '''                self._temp150[step % HOSTMEM_SLOTS] = (   # (152) R152_D2H_REUSE: persistent chunks
                    _d2h_reuse152(self, step % HOSTMEM_SLOTS, grad.reshape(self.entries, self.dim)) if D2H_REUSE152
                    else _d2h_temp150(grad.reshape(self.entries, self.dim)))
''')

# 7. row at the end of the update (after push)
A7 = "        dt = time.monotonic() - t0\n"
sub(A7, A7 + '''        if SKEW_LOG152:   # (152) step, t0, sched0, tfwd, sched_f, tbwd, sync start, opt end, next end, syncdev start/end, push end, sched_end
            _sk152 += [_ta150, _tc150, _td150, _te0150, _te150, time.perf_counter(), _skew152_sched()]
            _s0, _sf, _se = _sk152[1], _sk152[3], _sk152[-1]
            _SKEW152["rows"].append((step, _sk152[0], _sk152[2], _sk152[4], *_sk152[5:11],
                                     _sf[0] - _s0[0], _sf[1] - _s0[1], _sf[2] - _s0[2], _sf[3] - _s0[3],
                                     _se[0] - _s0[0], _se[1] - _s0[1], _se[2] - _s0[2], _se[3] - _s0[3]))
            if step % 25 == 24 or step <= 1:
                _skew152_flush(rank)
''')

# 8. early next(): before the gradient sync
A8 = "        _ta150 = time.perf_counter()\n        sync_gradients()\n"
sub(A8, '''        if EARLY_NEXT152:   # (152) R152_EARLY_NEXT: the next update's batches before the gradient sync
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
''' + A8)
A9 = "        _tc150 = time.perf_counter()\n        batches = [next(train_loader) for _ in range(grad_accum_steps)]\n"
sub(A9, '''        _tc150 = time.perf_counter()
        if not EARLY_NEXT152:   # (152) R152_EARLY_NEXT: already taken before the gradient sync
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
''')

open(OUT, "w").write(src)
print(f"patched {IN} -> {OUT}: 9 anchors applied once each")
