"""Write run 120's train.py: run 103's source (the scored four-hour entry sub-2a469d4b: 8 hashed memory heads, float32
shadow tables, no count heads, no output memory) with run 116's gather prefetch: the memory gather's addressing and row
reads move off the training thread onto a "hostmem-prefetch" thread between the stream loader and the training thread,
and the training thread's publish keeps only the host-to-device copy. Five of port116.py's eight edits apply to run 103
unchanged; the three that touch run 109's one-byte tables and its extra timing counters are restated here for run 103's
float32 gather. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/120-prefetch-103/support/port120.py
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

RUN = Path("autoresearch/runs/120-prefetch-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"
PORT116 = Path("autoresearch/runs/116-prefetch-111/support/port116.py")
PORT116_SHA = "a3cc3b5415bb832e"

STATS_OLD = """                "wait": 0.0, "rows": 0, "hits": None, "om_use": None, "om_claim": None}
"""
STATS_NEW = """                "wait": 0.0, "rows": 0, "hits": None, "om_use": None, "om_claim": None,
                "g_addr": 0.0, "g_read": 0.0, "p_wait": 0.0}   # (120) the prefetch thread's addressing, read and wait
"""

METHODS_OLD = """        st = self._stats
        st["gathers"] += 1
        st["wait"] += t1 - t0
        st["gather"] += time.perf_counter() - t1
        return self.mem
"""
METHODS_NEW = METHODS_OLD + """
    @torch.no_grad()
    def prefetch(self, cpu_inputs: torch.Tensor):
        \"\"\"(120, run 116's) On the prefetch thread, in batch order: batch j's keys and its rows from the tables after update
        j-1-L, into a private buffer, then the same read notice to the update thread as gather(). None once closing.\"\"\"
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
        \"\"\"(120, run 116's) On the training thread at the publish of batch j: its prefetched rows into device leaf
        mem[j % 2].\"\"\"
        j, keys, rows = handle
        if j != self._published:
            raise RuntimeError(f"host-memory prefetch order broken: batch {j} published as {self._published}")
        t1 = time.perf_counter()
        self.mem = self._mems[j % 2]
        self.mem.copy_(rows.view(self.mem.shape))
        self._pending.append(keys)
        self._published += 1
        st = self._stats
        st["gathers"] += 1
        st["gather"] += time.perf_counter() - t1
        return self.mem
"""

REPORT_OLD = """        self._stats = self._fresh_stats()
        return line
"""
REPORT_NEW = """        if GATHER_PREFETCH:   # (120) "gather" above is only the copy; addressing and reads ran on the prefetch thread
            line += (f" | prefetch addr {1e3 * st['g_addr'] / gathers:.1f} read {1e3 * st['g_read'] / gathers:.1f} "
                     f"wait {1e3 * st['p_wait'] / gathers:.1f} ms")
        self._stats = self._fresh_stats()
        return line
"""


def edits() -> list[tuple[str, str]]:
    assert hashlib.sha256(PORT116.read_bytes()).hexdigest().startswith(PORT116_SHA), "unexpected port116.py"
    spec = importlib.util.spec_from_file_location("port116", PORT116)
    p116 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p116)
    out = list(p116.EDITS)
    settings_old, settings_new = out[0]
    out[0] = (settings_old, settings_new.replace("# (116) Gather prefetch. Run 111's profiles:",
                                                 "# (116, ported to run 103 by 120) Gather prefetch. Run 111's profiles:"))
    out[2], out[3], out[4] = (STATS_OLD, STATS_NEW), (METHODS_OLD, METHODS_NEW), (REPORT_OLD, REPORT_NEW)
    return out


def render(src: str) -> str:
    out = src
    for i, (old, new) in enumerate(edits()):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"{len(edits())} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
