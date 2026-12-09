"""Write run 116's train.py: run 111's source (24 hashed memory heads on run 109's one-byte tables) with the memory
gather's addressing and row reads moved off the training thread onto a "hostmem-prefetch" thread between the stream
loader and the training thread; the training thread's publish keeps only the host-to-device copy. Every edit is anchored
and must match once. Usage (repository root): python3 autoresearch/runs/116-prefetch-111/support/port116.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/116-prefetch-111")
PARENT = Path("autoresearch/runs/111-heads24-109/train.py")
PARENT_SHA = "492da191"

SETTINGS_OLD = """# Gradient/index exchange slots, cycled by step (one update in flight needs two; three leave margin).
HOSTMEM_SLOTS = 3
"""
SETTINGS_NEW = """# Gradient/index exchange slots, cycled by step (one update in flight needs two; three leave margin).
HOSTMEM_SLOTS = 3
# (116) Gather prefetch. Run 111's profiles: with 24 heads the first gradient reduce-scatter of every update waits
# 107-141 ms for the other ranks (8 heads: 7-17 ms), which arrive late after ~150 ms of host memory work on their training
# threads (addressing 27, row reads 65, gradient push 59 ms per update). With GATHER_PREFETCH a "hostmem-prefetch" thread
# between the stream loader and the training thread computes each batch's keys and reads its rows into a private
# buffer, in batch order and as soon as update j-1-L is applied. That is the same table state as the training-thread
# gather (the update thread still waits for this read before applying update j-L), so the rows and the training are
# unchanged. The training thread's publish keeps only the host-to-device copy. Hashed heads only (no count heads, no
# output memory). R97_PREFETCH=0 (probes) restores the training-thread gather exactly.
GATHER_PREFETCH = _r97_flag("PREFETCH", True)
HOSTMEM_PREFETCH_DEPTH = 2   # prefetched batches waiting for their publish; DEPTH + 2 row buffers are cycled
"""

STATE_OLD = """        self._published, self._gathered, self._applied = 0, -1, -1
"""
STATE_NEW = """        self._published, self._gathered, self._applied = 0, -1, -1
        # (116) prefetch state: the next batch to read, the private row buffers (a buffer is rewritten only
        # DEPTH + 2 batches later, after its own host-to-device copy) and the stop flag close() sets before unmapping
        self._fetched = 0
        self._pre_rows = ([torch.empty_like(self._host_rows) for _ in range(HOSTMEM_PREFETCH_DEPTH + 2)]
                          if GATHER_PREFETCH else [])
        self._closing = False
        self._read_lock = threading.Lock()
"""

STATS_OLD = """                "u_agg": 0.0, "u_waitB": 0.0, "u_barB": 0.0, "u_apply": 0.0, "u_barC": 0.0}
"""
STATS_NEW = """                "u_agg": 0.0, "u_waitB": 0.0, "u_barB": 0.0, "u_apply": 0.0, "u_barC": 0.0,
                "p_wait": 0.0}   # (116) the prefetch thread's wait for update j-1-L
"""

GATHER_END_OLD = """        st = self._stats
        st["gathers"] += 1
        st["wait"] += t1 - t0
        st["gather"] += t_h2d - t1
        st["g_addr"] += (t_addr - t1) + (t0 - tp)
        st["g_read"] += t_read - t_addr
        st["g_h2d"] += t_h2d - t_read
        return self.mem

"""
GATHER_END_NEW = """        st = self._stats
        st["gathers"] += 1
        st["wait"] += t1 - t0
        st["gather"] += t_h2d - t1
        st["g_addr"] += (t_addr - t1) + (t0 - tp)
        st["g_read"] += t_read - t_addr
        st["g_h2d"] += t_h2d - t_read
        return self.mem

    @torch.no_grad()
    def prefetch(self, cpu_inputs: torch.Tensor):
        \"\"\"(116) On the prefetch thread, in batch order: batch j's keys and its rows from the tables after update j-1-L,
        into a private buffer, then the same read notice to the update thread as gather(). None once closing.\"\"\"
        if self.count_heads or self.n_om:
            raise ValueError("the gather prefetch supports hashed heads only")
        j, lag = self._fetched, HOSTMEM_STALENESS + 1
        tp = time.perf_counter()
        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows, self.canon).add_(self._head_offsets).view(-1)
        t0 = time.perf_counter()
        with self._cond:
            while self._applied < j - lag and self._error is None and not self._closing:
                self._cond.wait()
            if self._closing:
                return None
            if self._error is not None:
                raise RuntimeError("host-memory update thread failed") from self._error
            if self._applied != max(j - lag, -1):
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
        t1 = time.perf_counter()
        rows = self._pre_rows[j % len(self._pre_rows)]
        with self._read_lock:
            if self._closing:
                return None
            if self.int8:
                self.native.gather_dequant(keys, self._wq, self._ws, rows)
            else:
                torch.index_select(self._shadow, 0, keys, out=rows)
        t2 = time.perf_counter()
        with self._cond:
            self._gathered = j
            self._cond.notify_all()
        self._fetched += 1
        st = self._stats
        st["g_addr"] += t0 - tp
        st["p_wait"] += t1 - t0
        st["g_read"] += t2 - t1
        return j, keys, rows

    @torch.no_grad()
    def gather_ready(self, handle) -> torch.Tensor:
        \"\"\"(116) On the training thread at the publish of batch j: its prefetched rows into device leaf mem[j % 2].\"\"\"
        j, keys, rows = handle
        if j != self._published:
            raise RuntimeError(f"host-memory prefetch order broken: batch {j} published as {self._published}")
        t1 = time.perf_counter()
        self.mem = self._mems[j % 2]
        self.mem.copy_(rows.view(self.mem.shape))
        self._pending.append(keys)
        self._published += 1
        t2 = time.perf_counter()
        st = self._stats
        st["gathers"] += 1
        st["gather"] += t2 - t1
        st["g_h2d"] += t2 - t1
        return self.mem

"""

REPORT_OLD = """                 f"waitB {u['u_waitB']:.1f} barB {u['u_barB']:.1f} apply {u['u_apply']:.1f} barC {u['u_barC']:.1f}")
        self._stats = self._fresh_stats()
"""
REPORT_NEW = """                 f"waitB {u['u_waitB']:.1f} barB {u['u_barB']:.1f} apply {u['u_apply']:.1f} barC {u['u_barC']:.1f}")
        if GATHER_PREFETCH:   # (116) addr and read above ran on the prefetch thread; its wait for update j-1-L
            line += f"; prefetch wait {1e3 * st['p_wait'] / gathers:.1f}"
        self._stats = self._fresh_stats()
"""

CLOSE_OLD = """        \"\"\"Drop the shared-memory views; rank 0 removes the run's directory.\"\"\"
        self._state = self._shadow"""
CLOSE_NEW = """        \"\"\"Drop the shared-memory views; rank 0 removes the run's directory.\"\"\"
        with self._cond:   # (116) no prefetch read may start or still run once the views are dropped
            self._closing = True
            self._cond.notify_all()
        with self._read_lock:
            pass
        self._state = self._shadow"""

PUBLISH_OLD = """    def publish(item):
        global _EMB_COMPACT, _NGRAM_COMPACT, _DOC_IDS
        cpu_inputs, cpu_targets, epoch, (ids, ngram), *counts = item
        inputs, targets, compact, ngram_bufs, doc = sets[published[0] % 2]
        published[0] += 1
        # Host-memory rows of this batch (44), gathered on the CPU into its parity's leaf before the copies below
        # drain the device. `counts` is the loader thread's count-memory lookup of this batch (80).
        mem = hostmem.gather(cpu_inputs, *counts) if hostmem is not None else None
"""
PUBLISH_NEW = """    def publish(item, handle=None):
        global _EMB_COMPACT, _NGRAM_COMPACT, _DOC_IDS
        cpu_inputs, cpu_targets, epoch, (ids, ngram), *counts = item
        inputs, targets, compact, ngram_bufs, doc = sets[published[0] % 2]
        published[0] += 1
        # Host-memory rows of this batch (44), gathered on the CPU into its parity's leaf before the copies below
        # drain the device. `counts` is the loader thread's count-memory lookup of this batch (80). (116) With a
        # prefetch handle the rows were read on the prefetch thread and only their copy happens here.
        if hostmem is None:
            mem = None
        elif handle is not None:
            mem = hostmem.gather_ready(handle)
        else:
            mem = hostmem.gather(cpu_inputs, *counts)
"""

LOADER_OLD = """    threading.Thread(target=produce, name="stream-loader", daemon=True).start()
    while True:
        item = ready.get()
        if isinstance(item, BaseException):
            raise RuntimeError("background data loader failed") from item
        yield publish(item)
"""
LOADER_NEW = """    threading.Thread(target=produce, name="stream-loader", daemon=True).start()
    if hostmem is not None and GATHER_PREFETCH:
        # (116) the gather's addressing and row reads, in batch order, between the loader thread and this one
        if hostmem.observes:
            raise ValueError("the gather prefetch supports hashed heads only")
        prepared: queue.Queue = queue.Queue(maxsize=HOSTMEM_PREFETCH_DEPTH)

        def prefetch_rows():
            try:
                while True:
                    item = ready.get()
                    if isinstance(item, BaseException):
                        prepared.put(item)
                        return
                    handle = hostmem.prefetch(item[0])
                    if handle is None:
                        return
                    prepared.put((item, handle))
            except BaseException as exc:  # surfaced to the training thread below
                prepared.put(exc)

        threading.Thread(target=prefetch_rows, name="hostmem-prefetch", daemon=True).start()
        while True:
            got = prepared.get()
            if isinstance(got, BaseException):
                raise RuntimeError("background data loader or gather prefetch failed") from got
            yield publish(*got)
    while True:
        item = ready.get()
        if isinstance(item, BaseException):
            raise RuntimeError("background data loader failed") from item
        yield publish(item)
"""

EDITS: list[tuple[str, str]] = [
    (SETTINGS_OLD, SETTINGS_NEW),
    (STATE_OLD, STATE_NEW),
    (STATS_OLD, STATS_NEW),
    (GATHER_END_OLD, GATHER_END_NEW),
    (REPORT_OLD, REPORT_NEW),
    (CLOSE_OLD, CLOSE_NEW),
    (PUBLISH_OLD, PUBLISH_NEW),
    (LOADER_OLD, LOADER_NEW),
]


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
