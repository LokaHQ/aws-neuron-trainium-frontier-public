"""(154) Section 26 (relabelled from 24: run 154's CORE patch owns section 24) on run 153's source (099c1124 = 2de6ff1f
+ patch_qa153.py sections 1-23) or run 154's combined source (0354cd02): streamed host-table save.
Every switch is default off; unset, the output source behaves exactly as the input (the anchors' replacements only add
guarded branches, and two existing conditions gain an `and not <False>` term).
Usage: patch_save154_s26.py IN.py OUT.py

Problem: final.pt is 210.7 GB (16 fp8 hm8 tables of 12.9 GB + ~4.6 GB backbone / buffers / n-gram store). The official disk
writes it at <= 0.56 GB/s (two official runs, 152c and f5, were stopped at the 14,400 s charged budget before the file
existed); section 22 (R153_SAVE_PROBE_GB) answers with a stop reserve of 120 + 1.3 x 210.7 GB / speed, i.e. ~600 s of
lost training at 0.57 GB/s and ~1,030 s at 0.3 GB/s.

Section 26 (R154_STREAM_SAVE=1; needs the hm8 tables, R119_HOSTMEM_INT8=1, and no XOLT / GCM):
- Startup (rank 0, before the first update, inside the startup allowance): write + fsync a probe file (section 22's probe;
  R153_SAVE_PROBE_GB GiB when set, else R154_PROBE_GB) and run a self-test of the whole streamed-save path on two small
  fake tables in out_dir (mmap load bit for bit, meta-load offsets); a failed self-test leaves section 26 off for the run
  (no freeze, section 22's reserve, the parent's save). Plan rate V = min(speed, R154_VCAP GB/s), then
    stop reserve  = (parent reserve - HOSTMEM_RESERVE_SECONDS) + R154_FIXED + R154_SAFETY x tail bytes / V
    freeze time   = budget - stop reserve - R154_SAFETY x table bytes / V - R154_FREEZE_FIXED
  broadcast to every rank (hostmem's gloo group), which replaces every rank's stop reserve (section 22's is not applied).
- Freeze (every rank, at the first update whose agreed charged progress reaches the freeze time, after its push):
  HostMemory.freeze154 drains the update thread (every queued update, <= F, applied on every owner), encodes the int8 rows
  to their fp8 codes in place (encode_fp8, the parent's end-of-run step, moved here) and from then on serves every gather
  from those codes (index_select of the code rows: the bytes gather_e4m3_codes / gather_e4m3 would produce from the frozen
  int8 rows) and drops every later table gradient in push. The one-byte moments are freed (R154_FREE_MOM, nothing reads
  them after the freeze). The backbone trains on, unchanged, until the normal stop.
- Rank 0 opens torch's own writer (torch._C.PyTorchFileWriter on out_dir/final.pt.partial, torch.save's crc32 and
  alignment options) and a background thread writes hostmem.0..15.weight as data/0..15 (Storage overload: the GIL is
  released while it writes). The loop's stop rule on rank 0 gains a fail-safe: when the measured stream rate projects the
  stream end plus the tail past the budget (10 consecutive updates, >= 20 s into the stream), or the writer failed, rank 0
  raises the stop flag (collective MAX) so every rank stops at once.
- End (rank 0): join the stream, then torch.serialization._save of the parent's payload with the 16 tables first in
  model_state, through a proxy writer that skips data/0..15 (checked: same storages, same sizes), writes data/16.. straight
  after them (contiguous, key order) and holds data.pkl / .format_version / .storage_alignment / byteorder until after the
  last data record; write_end_of_file, rename. A run that never froze (stopped before the freeze time, step ceilings) or
  whose writer failed saves exactly as the parent does (save_checkpoint).
Training is bit-identical to the parent through update F + 1 (batch F + 1 was gathered before the freeze); the data stream
and every schedule are untouched.
Knobs: R154_VCAP (0.5 GB/s), R154_SAFETY (1.3), R154_FIXED (60 s), R154_FREEZE_FIXED (45 s), R154_PROBE_GB (8),
R154_MARGIN (30 s, fail-safe), R154_FREE_MOM (1); checks only: R154_FREEZE_AT (freeze at this charged progress) and
R154_FREEZE_STEP (freeze after this update, for CPU runs).
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


# 1. switches, after section 22's
rep('''R153_SAVE_VCAP = float(os.environ.get("R153_SAVE_VCAP", "1.5") or "1.5")
''', '''R153_SAVE_VCAP = float(os.environ.get("R153_SAVE_VCAP", "1.5") or "1.5")
# (154) section 26: streamed host-table save (support/patches/patch_save154_s26.py); default off
R154_STREAM_SAVE = os.environ.get("R154_STREAM_SAVE", "0") == "1"
R154_VCAP = float(os.environ.get("R154_VCAP", "0.5") or "0.5")
R154_SAFETY = float(os.environ.get("R154_SAFETY", "1.3") or "1.3")
R154_FIXED = float(os.environ.get("R154_FIXED", "60") or "60")
R154_FREEZE_FIXED = float(os.environ.get("R154_FREEZE_FIXED", "45") or "45")
R154_PROBE_GB = float(os.environ.get("R154_PROBE_GB", "8") or "8")
R154_MARGIN = float(os.environ.get("R154_MARGIN", "30") or "30")
R154_FREE_MOM = os.environ.get("R154_FREE_MOM", "1") == "1"
R154_FREEZE_AT = float(os.environ.get("R154_FREEZE_AT", "0") or "0")     # (checks) freeze at this charged progress
R154_FREEZE_STEP = int(os.environ.get("R154_FREEZE_STEP", "0") or "0")   # (CPU checks) freeze after this update
R154_VFAIL = 0.25   # (154) GB/s planned when the probe itself fails
''')

# 2. the probe and the tail size, after section 22's reserve function
rep('''    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
# Covers the launch -> module-import gap this process cannot observe when
''', '''    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass


def _r154_probe(out_dir, gib: float):
    """(154) Rank 0, startup: section 22's probe (write + fsync `gib` GiB into out_dir, then delete it); GB/s or None."""
    probe = out_dir / f".r154-save-probe-{os.getpid()}"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        chunk = torch.randint(0, 256, (256 << 20,), dtype=torch.uint8, generator=torch.Generator().manual_seed(154)).numpy()
        n = max(1, int(gib * 4))
        t0 = time.monotonic()
        with open(probe, "wb", buffering=0) as fh:
            for _ in range(n):
                fh.write(memoryview(chunk))
            os.fsync(fh.fileno())
        dt = max(1e-6, time.monotonic() - t0)
        print(f"(154) save probe: {n / 4:.2f} GiB written + fsynced in {dt:.1f} s = {n * (256 << 20) / dt / 1e9:.3f} GB/s "
              f"into {out_dir}", flush=True)
        return n * (256 << 20) / dt / 1e9
    except Exception as exc:   # noqa: BLE001 - the probe must never end the run
        print(f"(154) save probe failed ({type(exc).__name__}: {exc}); planning at {R154_VFAIL} GB/s", flush=True)
        return None
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass


def _r154_tail_bytes(model) -> int:
    """(154) final.pt bytes besides the host tables (non-table parameters and buffers; section 22's first term)."""
    return sum(t.numel() * t.element_size() for name, t in list(model.named_parameters()) + list(model.named_buffers())
               if not name.startswith("hostmem."))
# Covers the launch -> module-import gap this process cannot observe when
''')

# 3. HostMemory: the frozen flag
rep('''        self._published, self._gathered, self._applied = 0, -1, -1
        self._final = False
        self._error = None
''', '''        self._published, self._gathered, self._applied = 0, -1, -1
        self._final = False
        self._error = None
        self._frozen154 = False   # (154) section 26: tables frozen (freeze154), gathers read the in-place fp8 codes
        self._codes154 = None
''')

# 4. gather: no wait / order check once frozen (no update follows)
rep('''        with self._cond:
            while self._applied < j - lag and self._error is None:
                self._cond.wait()
            if self._error is not None:
                raise RuntimeError("host-memory update thread failed") from self._error
            if self._applied != max(j - lag, -1):
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
''', '''        with self._cond:
            while self._applied < j - lag and self._error is None and not self._frozen154:   # (154) frozen: no wait
                self._cond.wait()
            if self._error is not None:
                raise RuntimeError("host-memory update thread failed") from self._error
            if self._applied != max(j - lag, -1) and not self._frozen154:
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
''')

# 5. gather: frozen rows from the codes
rep('''        keys = keys.add_(self._head_offsets).view(-1)
        if self.int8:   # (hm8) C++: bf16(e4m3(clamp(q * s * 2**-E)) * 2**E), the fp8 export's decoded values
''', '''        keys = keys.add_(self._head_offsets).view(-1)
        if self._frozen154:   # (154) section 26: frozen tables, read from their in-place fp8 codes (the same values)
            self._gather_frozen154(keys, j)
        elif self.int8:   # (hm8) C++: bf16(e4m3(clamp(q * s * 2**-E)) * 2**E), the fp8 export's decoded values
''')

# 6. early D2H: nothing to copy once frozen
rep('''        grad = self._mems[step % 2].grad
        if self._stage is None or grad is None or not grad.is_contiguous():
''', '''        if self._frozen154:   # (154) frozen tables: push drops the gradient
            self._early150 = None
            return False
        grad = self._mems[step % 2].grad
        if self._stage is None or grad is None or not grad.is_contiguous():
''')

# 7. push: frozen tables take no update
rep('''        if len(self._pending) != 2:
            raise RuntimeError("host-memory push needs the rows of batches step and step+1")
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
''', '''        if len(self._pending) != 2:
            raise RuntimeError("host-memory push needs the rows of batches step and step+1")
        if self._frozen154:   # (154) section 26: frozen tables, no update: batch `step`'s gradient is dropped
            self._mems[step % 2].grad = None
            self._pending.popleft()
            self._early150 = None
            return
        target = self._grads[step % HOSTMEM_SLOTS, self.rank]
''')

# 8. HostMemory.freeze154 and the frozen gather
rep('''        print0(f"hostmem hm8: rows encoded to fp8 in place in {time.perf_counter() - t0:.1f} s (rank 0: {sat} saturated values)")
        return sat

    def _head_views(self, fname: str) -> dict:
''', '''        print0(f"hostmem hm8: rows encoded to fp8 in place in {time.perf_counter() - t0:.1f} s (rank 0: {sat} saturated values)")
        return sat

    @torch.no_grad()
    def freeze154(self) -> dict:
        """(154) section 26. Collective, between updates (every rank after its push of the same update F): apply every
        queued update (<= F) on every owner (drain), turn the int8 rows into their fp8 codes in place (encode_fp8, the
        parent's end-of-run step) and serve every later gather from those codes; later pushes drop their gradient. The
        tables are final from here on: what final.pt stores is what the remaining updates read."""
        if not self.int8 or self._frozen154 or self.count_heads or self.n_om:
            raise RuntimeError("(154) freeze154 needs the hm8 int8 tables (no count / OM heads), once")
        t0 = time.perf_counter()
        self.drain()
        t1 = time.perf_counter()
        sat = self.encode_fp8()
        if self._codes150 is None:   # the bf16 path: code rows, then the fp8h decode table
            self._codes154 = torch.zeros((self.entries, self.dim), dtype=torch.uint8)
        self._frozen154 = True
        freed = 0
        if R154_FREE_MOM:   # the one-byte moments: nothing reads them after the freeze
            self._m8 = self._ms = self._v8 = self._vs = None
            freed = sum(len(mm) for mm in self._private_maps)
            self._private_maps = []
        return {"drain_s": round(t1 - t0, 2), "encode_s": round(time.perf_counter() - t1, 2), "saturated": int(sat),
                "applied": self._applied, "updates": self.updates, "private_mapped_bytes_released": int(freed)}

    @torch.no_grad()
    def _gather_frozen154(self, keys: torch.Tensor, j: int) -> None:
        """(154) Batch j's rows from the frozen tables' fp8 codes: the code bytes gather_e4m3_codes produced from the int8
        rows (R150_H2D_CODES), or their bf16 values through the fp8h decode table (gather_e4m3's values)."""
        codes = self._wq.view(torch.uint8)
        if self._codes150 is not None:
            torch.index_select(codes, 0, keys, out=self._codes150[j % 2])
        else:
            torch.index_select(codes, 0, keys, out=self._codes154)
            torch.index_select(self._lut, 0, self._codes154.view(-1).to(torch.int32), out=self._host_rows.view(-1))

    def _head_views(self, fname: str) -> dict:
''')

# 9. the stream object and the tail writer, before save_checkpoint
rep('''def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None = None) -> None:
''', '''class _Tail154:
    """(154) section 26: the zip-writer interface torch.serialization._save writes through, on the writer that already
    holds data/0 .. data/{n-1} (the streamed host tables). Those records are skipped after checking that _save gave them
    the same storages (data pointer and size); every other storage record goes straight through in key order, so the
    data/* records stay contiguous from data/0 (what torch.load's computed offsets assume: map_location='meta',
    calculate_storage_offsets); _save's small records (data.pkl, .format_version, .storage_alignment, byteorder) are held
    and written after the last storage."""

    def __init__(self, writer, skip: dict):
        self.w, self.skip, self.seen, self.held, self.next = writer, dict(skip), set(), [], len(skip)

    def write_record(self, name, data, nbytes):
        if name in self.skip:
            ptr, n = self.skip[name]
            if nbytes != n or data.data_ptr() != ptr:
                raise RuntimeError(f"(154) {name}: _save's storage is not the streamed table ({nbytes:,} B)")
            self.seen.add(name)
        elif name.startswith("data/"):
            if len(self.seen) != len(self.skip) or name != f"data/{self.next}":
                raise RuntimeError(f"(154) {name} out of order (tables seen {len(self.seen)} of {len(self.skip)})")
            self.next += 1
            self.w.write_record(name, data, nbytes)
        else:
            self.held.append((name, data, nbytes))

    def write_record_metadata(self, name, nbytes):
        raise RuntimeError("(154) torch.serialization.skip_data is not supported by the streamed save")

    def finish(self) -> None:
        if len(self.seen) != len(self.skip):
            raise RuntimeError(f"(154) _save named {len(self.seen)} of the {len(self.skip)} streamed tables")
        for name, data, nbytes in self.held:
            self.w.write_record(name, data, nbytes)
        self.held = []


def _r154_selftest(out_dir) -> str | None:
    """(154) Rank 0, startup: the streamed-save path end to end on two 256 KiB fake tables and a small tail in out_dir
    (torch's writer, _Tail154, torch.serialization._save): the mmap load equals the written tensors bit for bit and the
    map_location='meta' load's computed offsets point at their bytes. None when it works, else the reason (then section
    26 stays off for the run and section 22's reserve applies)."""
    d = out_dir / f".r154-selftest-{os.getpid()}"
    try:
        d.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(154)
        tables = {f"hostmem.{k}.weight": torch.randint(0, 256, (4096, 64), dtype=torch.uint8, generator=g)
                  .view(torch.float8_e4m3fn) for k in range(2)}
        state = {**tables, "a.weight": torch.randn(64, 48, generator=g), "b.ids": torch.arange(100, dtype=torch.int64),
                 "c.gain": torch.randn(48, generator=g).to(torch.bfloat16)}
        path, partial = d / "final.pt", d / "final.pt.partial"
        w = torch._C.PyTorchFileWriter(str(partial), torch.serialization.get_crc32_options(),
                                       torch.serialization._get_storage_alignment())
        for k, t in enumerate(tables.values()):
            w.write_record(f"data/{k}", t.untyped_storage(), t.untyped_storage().nbytes())
        proxy = _Tail154(w, {f"data/{k}": (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
                             for k, t in enumerate(tables.values())})
        import pickle as _pickle154
        torch.serialization._save({"model_state": state, "model_config": {"t": 1}, "meta": {"t": 2}}, proxy, _pickle154,
                                  torch.serialization.DEFAULT_PROTOCOL, False)
        proxy.finish()
        w.write_end_of_file()
        del w
        os.replace(partial, path)
        got = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model_state"]
        if list(got) != list(state) or not all(torch.equal(got[k].view(torch.uint8), v.view(torch.uint8))
                                               for k, v in state.items()):
            return "the mmap load differs from the written tensors"
        meta = torch.load(path, map_location="meta", weights_only=True)["model_state"]
        with open(path, "rb") as fh:
            for k, v in state.items():
                fh.seek(meta[k].untyped_storage()._checkpoint_offset)
                if fh.read(v.untyped_storage().nbytes()) != bytes(v.view(torch.uint8).contiguous().view(-1).numpy()):
                    return f"the meta load's computed offset of {k} does not point at its bytes"
        return None
    except Exception as exc:   # noqa: BLE001 - a failed self-test leaves the run on the parent's save
        return f"{type(exc).__name__}: {exc}"
    finally:
        for f in (d / "final.pt", d / "final.pt.partial"):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            d.rmdir()
        except OSError:
            pass


class Stream154:
    """(154) section 26, every rank: the freeze plan (rank 0's probe, broadcast), the freeze, rank 0's table writer thread,
    its fail-safe stop and the final assembly of final.pt (see support/patches/patch_save154_s26.py)."""

    def __init__(self, out_dir, model, hostmem, reserve: float, budget: float, rank: int, xolt=None, gcm=None):
        if hostmem is None or not hostmem.int8 or xolt is not None or gcm is not None:
            raise ValueError("(154) R154_STREAM_SAVE needs the hm8 host tables (R119_HOSTMEM_INT8=1) without XOLT / GCM")
        self.rank, self.budget, self.out_dir = rank, float(budget), Path(out_dir)
        self.table_bytes = hostmem.n_hashed * hostmem.rows * hostmem.dim
        self.tail_bytes = _r154_tail_bytes(model)
        self.frozen, self.freeze_step, self.freeze_elapsed, self.freeze_info = False, None, None, None
        self.writer = self.thread = self.error = self.tables = self.partial = None
        self.t0, self.written, self.done_at, self.table_s = None, 0, None, []
        self._late, self._told = 0, False
        plan = [None]
        if rank == 0:
            gib = R153_SAVE_PROBE_GB if R153_SAVE_PROBE_GB > 0 else R154_PROBE_GB
            speed = _r154_probe(self.out_dir, gib)
            v = min(speed if speed else R154_VFAIL, R154_VCAP)
            why = _r154_selftest(self.out_dir)
            if why is not None:   # the path does not work here: no freeze, section 22's reserve (f5r's behaviour)
                res = max(reserve, R153_SAVE_FIXED + R153_SAVE_SAFETY * _r153_ckpt_bytes(model) / 1e9
                          / min(speed if speed else R154_VFAIL, R153_SAVE_VCAP))
                plan = [(math.inf, float(res), float(v), speed, why)]
                print(f"(154) stream save OFF for this run: self-test failed ({why}); section 22 reserve {reserve:.0f} s "
                      f"-> {res:.0f} s, the parent's save", flush=True)
            else:
                res = (reserve - HOSTMEM_RESERVE_SECONDS) + R154_FIXED + R154_SAFETY * self.tail_bytes / 1e9 / v
                stream = R154_SAFETY * self.table_bytes / 1e9 / v
                at = R154_FREEZE_AT * self.budget if R154_FREEZE_AT > 0 else self.budget - res - stream - R154_FREEZE_FIXED
                plan = [(float(at), float(res), float(v), speed, None)]
                print(f"(154) stream save: plan {v:.3f} GB/s (probe {speed if speed is None else round(speed, 3)} GB/s, cap "
                      f"{R154_VCAP}); tables {self.table_bytes / 1e9:.1f} GB -> {stream:.0f} s (x{R154_SAFETY}), tail "
                      f"{self.tail_bytes / 1e9:.2f} GB; stop reserve {reserve:.0f} s -> {res:.0f} s; tables freeze at "
                      f"{at:.0f} s (progress {at / self.budget:.5f}), backbone stops at ~{self.budget - res:.0f} s; "
                      f"self-test passed", flush=True)
        if hostmem.world > 1:
            dist.broadcast_object_list(plan, src=0, group=hostmem.group)
        self.freeze_at, self.reserve, self.v_plan, self.speed, self.disabled = plan[0]

    def due(self, step: int, progress: float) -> bool:
        """Every rank, after the control reduction: freeze after this update? (agreed step and progress only)"""
        if self.frozen or self.disabled is not None:
            return False
        if R154_FREEZE_STEP > 0:
            return step >= R154_FREEZE_STEP
        # from update TRAIN_STARTUP_STEPS_EXCLUDED on, the agreed progress is the restarted budget clock's (CONTROL_ASYNC
        # applies the previous update's reduction, which for update 4 is still the pre-restart clock)
        return step >= TRAIN_STARTUP_STEPS_EXCLUDED and progress * self.budget >= self.freeze_at

    def freeze(self, hostmem, step: int, elapsed: float) -> None:
        """Every rank, collective: tables final (HostMemory.freeze154); rank 0 starts streaming them."""
        self.freeze_info = hostmem.freeze154()
        self.frozen, self.freeze_step, self.freeze_elapsed = True, step, elapsed
        if self.rank == 0:
            try:
                tables = hostmem.export()   # (hm8) the in-place fp8 codes, one file-backed float8_e4m3fn view per head
                if list(tables) != [f"hostmem.{k}.weight" for k in range(hostmem.n_hashed)]:
                    raise RuntimeError(f"(154) unexpected host-table export {list(tables)[:3]}...")
                self.tables = tables
                self.partial = self.out_dir / "final.pt.partial"
                self.writer = torch._C.PyTorchFileWriter(str(self.partial), torch.serialization.get_crc32_options(),
                                                         torch.serialization._get_storage_alignment())
                self.t0 = time.monotonic()
                self.thread = threading.Thread(target=self._run, name="stream154", daemon=True)
                self.thread.start()
            except Exception as exc:   # noqa: BLE001 - surfaced by force_stop (stop now) and save (parent save)
                self.error = exc
                print(f"(154) stream start failed ({type(exc).__name__}: {exc}): stopping now, parent save", flush=True)
        print0(f"(154) tables frozen after update {step} at {elapsed:.1f} s: {json.dumps(self.freeze_info)}; streaming "
               f"{hostmem.n_hashed} tables ({self.table_bytes / 1e9:.1f} GB) into {self.out_dir / 'final.pt.partial'}")

    def _run(self) -> None:
        try:
            for k, t in enumerate(self.tables.values()):
                st = t.untyped_storage()
                t1 = time.monotonic()
                self.writer.write_record(f"data/{k}", st, st.nbytes())   # the Storage overload releases the GIL
                self.written += st.nbytes()
                now = time.monotonic()
                self.table_s.append(round(now - t1, 2))
                print(f"(154) table {k + 1}/{len(self.tables)} written in {now - t1:.1f} s; {self.written / 1e9:.1f} GB "
                      f"in {now - self.t0:.1f} s = {self.written / max(now - self.t0, 1e-6) / 1e9:.3f} GB/s", flush=True)
            self.done_at = time.monotonic()
        except BaseException as exc:   # surfaced by force_stop (stop now) and save (parent save)
            self.error = exc
            print(f"(154) table stream failed ({type(exc).__name__}: {exc})", flush=True)

    def force_stop(self, elapsed: float) -> bool:
        """Rank 0, every update after the freeze: stop now (collective MAX) when the writer failed, or when the measured
        stream rate puts the stream end plus the tail past the budget (10 updates in a row, >= 20 s into the stream)."""
        if self.rank != 0 or not self.frozen or self.done_at is not None:
            return False
        if self.error is not None or self.thread is None:
            if not self._told:
                print(f"(154) fail-safe: the table stream failed, stopping at {elapsed:.1f} s (parent save)", flush=True)
                self._told = True
            return True
        dt = time.monotonic() - self.t0
        if dt < 20.0:
            return False
        try:
            done = os.stat(self.partial).st_size
        except OSError:
            return False
        rate = max(done / dt, 1.0)
        end = elapsed + max(0, self.table_bytes - done) / rate
        tail = R154_SAFETY * self.tail_bytes / min(rate, self.v_plan * 1e9) + R154_MARGIN
        self._late = self._late + 1 if end + tail >= self.budget else 0
        if self._late >= 10:
            if not self._told:
                print(f"(154) fail-safe: stream at {rate / 1e9:.3f} GB/s ends at ~{end:.0f} s, + tail {tail:.0f} s is past "
                      f"the {self.budget:.0f} s budget: stopping at {elapsed:.1f} s", flush=True)
                self._told = True
            return True
        return False

    def _close_failed(self) -> None:
        w, self.writer = self.writer, None
        if w is not None:
            try:
                w.write_end_of_file()   # marks the writer finalized even when it raises (its destructor stays quiet)
            except Exception:   # noqa: BLE001
                pass
        if self.partial is not None:
            self.partial.unlink(missing_ok=True)

    def save(self, path: Path, model, meta: dict, extra_state: dict | None = None) -> None:
        """Rank 0, in place of save_checkpoint: the parent's payload with the 16 tables first in model_state, written as
        one torch.save zip whose data/0..15 are already on disk."""
        if not self.frozen or self.thread is None:
            if self.frozen:
                self._close_failed()
            return save_checkpoint(path, model, meta, extra_state)   # never streamed: the parent's save
        t0 = time.monotonic()
        self.thread.join()
        wait = time.monotonic() - t0
        if self.error is not None:
            self._close_failed()
            print(f"(154) table stream failed ({type(self.error).__name__}): parent save", flush=True)
            return save_checkpoint(path, model, meta, extra_state)
        partial = path.with_name(path.name + ".partial")
        if partial != self.partial:
            raise RuntimeError(f"(154) checkpoint {path} is not the streamed {self.partial}")
        extra = dict(extra_state or {})
        for name, t in self.tables.items():
            e = extra.pop(name, None)
            if e is None or e.dtype != t.dtype or tuple(e.shape) != tuple(t.shape):
                raise RuntimeError(f"(154) {name}: the export at the save is not the streamed table")
        own = model.state_dict()
        if any(name in own for name in self.tables):
            raise RuntimeError("(154) the model's own state holds host tables")
        model_state = dict(self.tables)   # data/0..15: storages in pickling order, first in model_state
        model_state.update({k: v.detach().cpu() for k, v in own.items()})
        model_state.update(extra)
        meta = {**meta, "stream154": {"freeze_step": self.freeze_step, "freeze_elapsed": round(self.freeze_elapsed, 1),
                                      "stream_s": round(self.done_at - self.t0, 1), "table_s": self.table_s,
                                      "plan_gb_s": round(self.v_plan, 3), "wait_s": round(wait, 1)}}
        payload = {"model_state": model_state, "model_config": _fp8h_config_dict(model.config), "meta": meta}
        proxy = _Tail154(self.writer, {f"data/{k}": (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
                                       for k, t in enumerate(self.tables.values())})
        t1 = time.monotonic()
        import pickle as _pickle154
        try:
            torch.serialization._save(payload, proxy, _pickle154, torch.serialization.DEFAULT_PROTOCOL, False)
            proxy.finish()
            w, self.writer = self.writer, None
            w.write_end_of_file()
        except BaseException:
            self._close_failed()
            raise
        os.replace(partial, path)
        print(f"(154) final.pt: waited {wait:.1f} s for the table stream ({self.done_at - self.t0:.1f} s), tail "
              f"{self.tail_bytes / 1e9:.2f} GB + records in {time.monotonic() - t1:.1f} s, {path.stat().st_size:,} B",
              flush=True)


def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None = None) -> None:
''')

# 10. main: the plan (replaces section 22's reserve on every rank)
rep('''    if R153_SAVE_PROBE_GB > 0 and rank == 0:   # (153) section 22: reserve for the measured checkpoint write speed
        reserve_seconds = _r153_save_reserve(Path(args.out_dir), model, reserve_seconds)
''', '''    stream154 = None
    if R153_SAVE_PROBE_GB > 0 and rank == 0 and not R154_STREAM_SAVE:   # (153) section 22: reserve for the measured checkpoint write speed
        reserve_seconds = _r153_save_reserve(Path(args.out_dir), model, reserve_seconds)
    if R154_STREAM_SAVE:   # (154) section 26: the tables stream into final.pt.partial from a late freeze; tail reserve only
        stream154 = Stream154(Path(args.out_dir), model, hostmem, reserve_seconds, float(args.max_train_seconds), rank,
                              xolt=xolt, gcm=gcm)
        reserve_seconds = stream154.reserve
''')

# 11. the stop rule's fail-safe (rank 0; the stop flag is a collective MAX)
rep('''                    or elapsed_after_step + (2 if control_group is not None else 1) * max(recent_step_times)
                    + reserve_seconds >= max_train_seconds
                )
            )
        )
''', '''                    or elapsed_after_step + (2 if control_group is not None else 1) * max(recent_step_times)
                    + reserve_seconds >= max_train_seconds
                )
            )
        )
        if stream154 is not None and stream154.force_stop(elapsed_after_step):   # (154) section 26 fail-safe (rank 0)
            stop_after_step = True
''')

# 12. the freeze, at the agreed update
rep('''            switch_stats = hostmem.switch_counts()
            print0(f"count switch after step {step} (progress {synced_progress:.3f}): {switch_stats}")
''', '''            switch_stats = hostmem.switch_counts()
            print0(f"count switch after step {step} (progress {synced_progress:.3f}): {switch_stats}")
        if stream154 is not None and not stop and stream154.due(step, synced_progress):
            # (154) section 26: every rank after the same agreed update: the tables become final, rank 0 streams them
            stream154.freeze(hostmem, step, time.monotonic() - budget_started)
''')

# 13. the save
rep('''        save_checkpoint(checkpoint_path, model, {
            "step": step,
''', '''        (save_checkpoint if stream154 is None else stream154.save)(checkpoint_path, model, {   # (154) section 26
            "step": step,
''')

open(dst, "w").write(text)
print(f"patched {src} -> {dst}: 13 replacements")
