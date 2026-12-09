"""(154) Section 28 on run 154's source (daaa409c = sections 24-27): rolling table freeze in section 26's streamed save.
Switch R154_ROLL_FREEZE (default 0): unset, the output source behaves exactly as the input (new guarded branches, new
attributes, a 3-entry control tensor as before, `*_r154` unpacking of the same 3 values, the unfiltered row update).
Usage: patch_roll154_s28.py IN.py OUT.py

Section 26 freezes all 16 hm8 tables at T_f = budget - reserve - W - R154_FREEZE_FIXED (W = 1.3 x table bytes / plan
speed) and streams them while the backbone trains on. Section 28 keeps the same plan and the same first freeze, then
freezes table k (k = 0..15, the write order) at T_f + k * w, w = W / 16 (R154_ROLL_SLOT s instead when > 0; CPU checks:
R154_ROLL_STEPS updates per table), and the writer streams table k right after its own freeze. Unfrozen tables keep their
row updates (the owner's C++ row optimizer gets only the live heads' rows); gathers read the frozen heads' entries from
their in-place fp8 codes (the values the int8 gather returned, what final.pt stores). Encode / moment release per table.
- Where: HostMemory gains _freeze_heads154 (encode the owned rows of the given heads, barrier D, release their private
  one-byte moments by madvise(DONTNEED), flip the live mask; the last table flips _frozen154 / _encoded as freeze154
  does), run by the update thread right after update U (after barrier C, before _applied = U is published: no gather
  is in flight then: gather U+2 completed before barrier B of U on every rank, gather U+3 waits for _applied >= U).
  The request for update U is registered by the main thread at its step-U decision, which on every rank precedes its
  own gather U+2 (step U+1's next()) and so the update thread's post-C check of job U (HOSTMEM_STALENESS = 2 required).
- Agreement: the schedule is computed on every rank from agreed values only (step, the control channel's progress,
  the first freeze's agreed clock, the broadcast plan). Rank-local signals go through the control channel: with
  R154_ROLL_FREEZE the control tensor has a 4th int (MAX): 1 = rank 0's writer is behind (degrade), 2 = some rank hit
  a roll bookkeeping error (FALLBACK). Either one makes every rank request all remaining tables after the same update
  (section 26's all-at-once freeze from there); the fail-safe stop stays the last resort.
- Degrade: rank 0 projects the stream end at the measured busy rate (time waiting for freezes excluded) under the roll
  schedule; 3 updates in a row past the planned backbone stop (budget - reserve) -> flag 1.
- Fallbacks (never a crash, never an incomplete checkpoint): schedule arithmetic error -> all remaining now (identical
  on every rank: same inputs); per-head row-skip error -> that rank skips the update (no frozen row is written) and
  flags 2; gather overlay error -> the frozen heads' entries read zeros for that batch and flag 2; release error ->
  logged, memory kept; writer start error -> section 26's handling (stop now, parent save); at the end every rank
  freezes the remaining live tables after the last update (drain) and every writer event is set before the save.
- Logs (rank 0): "(154) roll: table k/16 frozen after update U at T s ...", the per-table write lines (+ busy/idle), a
  summary "(154) roll summary: ..." (first / last / mean freeze time). final.pt meta stream154.roll: updates, clock
  times, slot, idle, degrade / fallback. The file format and inference.py are unchanged.
"""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
if "R154_ROLL_FREEZE" in text:
    raise SystemExit(f"{src} already has section 28")
if "R154_END_MARGIN" not in text:
    raise SystemExit(f"{src} needs section 27")


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


# 1. switches, after section 27's
rep('''R154_ANCHOR_FLOOR = float(os.environ.get("R154_ANCHOR_FLOOR", "0.5") or "0.5")   # no anchored start below this progress
''', '''R154_ANCHOR_FLOOR = float(os.environ.get("R154_ANCHOR_FLOOR", "0.5") or "0.5")   # no anchored start below this progress
# (154) section 28: rolling table freeze in section 26's streamed save (support/patches/patch_roll154_s28.py); default off
R154_ROLL_FREEZE = os.environ.get("R154_ROLL_FREEZE", "0") == "1" and R154_STREAM_SAVE
R154_ROLL_SLOT = float(os.environ.get("R154_ROLL_SLOT", "0") or "0")   # (checks) s per table; 0 = W / 16 from the plan
R154_ROLL_STEPS = int(os.environ.get("R154_ROLL_STEPS", "0") or "0")   # (CPU checks) updates per table; 0 = the clock
R154_ROLL_JUDGE = 10.0   # (154) s of writer busy time before rank 0 judges the stream rate (degrade)
R154_ROLL_LATE = 3       # (154) updates in a row with a projected stream end past the backbone stop -> degrade


def _r154_roll_want(n_req: int, n: int, step: int, step0: int, t: float, t0: float, slot: float, roll_steps: int) -> int:
    """(154) section 28: tables due (frozen or to freeze now) after update `step`; every input is rank-agreed."""
    if roll_steps > 0:
        k = (step - step0) // roll_steps + 1
    elif slot > 0:
        k = int(math.floor((t - t0) / slot + 1e-9)) + 1
    else:
        k = n
    return max(n_req, min(n, int(k)))


def _r154_roll_end(now: float, done: float, sizes, freeze_at, rate: float) -> float:
    """(154) section 28: projected end of the table stream (rank 0's clock) at `rate` B/s: tables in order, table k not
    before its freeze time freeze_at[k] (<= now when frozen); `done` bytes are already written (the first tables)."""
    t, left = float(now), float(done)
    for size, fa in zip(sizes, freeze_at):
        r = max(0.0, float(size) - left)
        left = max(0.0, left - float(size))
        if r > 0:
            t = max(t, float(fa)) + r / max(rate, 1.0)
    return t
''')

# 2. HostMemory: roll state
rep('''        self._codes154 = None
        self._stats = self._fresh_stats()
''', '''        self._codes154 = None
        # (154) section 28 (rolling freeze): {update: heads} requests, the live-head mask, the frozen heads' indices, rank 0's
        # writer events, the per-freeze log and a rank-local bookkeeping error (sent as the control channel's FALLBACK)
        self._roll154 = self._live154 = self._fz154 = self.roll_events154 = self.roll_fail154 = None
        self.roll_log154 = []
        self._stats = self._fresh_stats()
''')

# 3. gather: the frozen heads at this gather (under the lock), their entries from the codes after the int8 gather
rep('''            if self._applied != max(j - lag, -1) and not self._frozen154:
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
''', '''            if self._applied != max(j - lag, -1) and not self._frozen154:
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
            fz154 = self._fz154   # (154) section 28: heads frozen so far (rolling freeze), None = none
''')
rep('''                self.native.gather_e4m3(keys, self._wq, self._ws, self._host_rows, 2.0 ** -self.fp8_exp, 2.0 ** self.fp8_exp)
''', '''                self.native.gather_e4m3(keys, self._wq, self._ws, self._host_rows, 2.0 ** -self.fp8_exp, 2.0 ** self.fp8_exp)
            if fz154 is not None:   # (154) section 28: the frozen heads' entries from their fp8 codes (the same values)
                self._gather_roll154(keys, j, fz154)
''')

# 4. _update: the owner's C++ row optimizer on the live heads' rows only
rep('''        if self.int8 and n_keys:   # (hm8, 109) one C++ pass: decode, global-clock Adam, re-encode (stochastic rounding)
            seed = (TABLE_NOISE_SEED * 1_000_003 + self.rank * 100_003 + self.updates) & 0xFFFFFFFF
            self.native.update_mom8_fast(uniq, self._acc[:n_keys], self._wq, self._ws, self._m8, self._ms, self._v8,
                                         self._vs, torch.full((n_keys,), step_size, dtype=torch.float32), seed, beta1,
                                         beta2, bias2_sqrt, HOSTMEM_EPS, MOM8_V_RES, MOM8_STEP_CAP)
            # rows whose largest value is beyond the fp8 range (clamped by the gathers and the export)
            sat = int((self._ws.index_select(0, uniq) * (127.0 * 2.0 ** -self.fp8_exp) > HOSTMEM_FP8_LIMIT).sum())
''', '''        uq154, acc154 = uniq, self._acc[:n_keys]   # (154) section 28: the live (unfrozen) heads' rows only
        if self._live154 is not None and self.int8 and n_keys:
            try:
                keep154 = self._live154[torch.div(uniq, r_, rounding_mode="floor")]
                uq154, acc154 = uniq[keep154].contiguous(), self._acc[:n_keys][keep154].contiguous()
            except Exception as exc:   # noqa: BLE001 - no frozen row may be written: skip this rank's update, FALLBACK
                uq154, acc154 = uniq[:0], self._acc[:0]
                self.roll_fail154 = self.roll_fail154 or f"row skip at update {step}: {type(exc).__name__}: {exc}"
                print(f"(154) roll FALLBACK (rank {self.rank}): {self.roll_fail154}; this update skipped", flush=True)
        if self.int8 and uq154.numel():   # (hm8, 109) one C++ pass: decode, global-clock Adam, re-encode (stochastic rounding)
            seed = (TABLE_NOISE_SEED * 1_000_003 + self.rank * 100_003 + self.updates) & 0xFFFFFFFF
            self.native.update_mom8_fast(uq154, acc154, self._wq, self._ws, self._m8, self._ms, self._v8,
                                         self._vs, torch.full((uq154.numel(),), step_size, dtype=torch.float32), seed,
                                         beta1, beta2, bias2_sqrt, HOSTMEM_EPS, MOM8_V_RES, MOM8_STEP_CAP)
            # rows whose largest value is beyond the fp8 range (clamped by the gathers and the export)
            sat = int((self._ws.index_select(0, uq154) * (127.0 * 2.0 ** -self.fp8_exp) > HOSTMEM_FP8_LIMIT).sum())
''')

# 5. update thread: the heads requested for this update freeze before it is published
rep('''                self._update(*job)
                with self._cond:
''', '''                self._update(*job)
                if self._roll154 is not None:   # (154) section 28: heads frozen after this update (every rank, same update)
                    self._roll_after154(job[0])
                with self._cond:
''')

# 6. HostMemory roll methods, after _gather_frozen154
rep('''    def _head_views(self, fname: str) -> dict:
        """(hm8) hostmem.{k}.weight as float8_e4m3fn [rows, d] views''', '''    @torch.no_grad()
    def _gather_roll154(self, keys: torch.Tensor, j: int, fz: torch.Tensor) -> None:
        """(154) section 28: batch j's entries of the frozen heads `fz` from their fp8 codes, over the int8 gather's output
        (codes for R150_H2D_CODES, else their bf16 values through the fp8h decode table). On an error those entries read
        zeros for this batch and the run falls back (control channel) to freezing every remaining table."""
        try:
            w_, d_, nf = self.width, self.dim, int(fz.numel())
            fk = keys.view(-1, w_).index_select(1, fz).reshape(-1)
            codes = self._wq.view(torch.uint8).index_select(0, fk)
            if self._codes150 is not None:
                self._codes150[j % 2].view(-1, w_, d_).index_copy_(1, fz, codes.view(-1, nf, d_))
            else:
                vals = torch.index_select(self._lut, 0, codes.view(-1).to(torch.int32))
                self._host_rows.view(-1, w_, d_).index_copy_(1, fz, vals.view(-1, nf, d_))
        except Exception as exc:   # noqa: BLE001
            self.roll_fail154 = self.roll_fail154 or f"gather of batch {j}: {type(exc).__name__}: {exc}"
            print(f"(154) roll FALLBACK (rank {self.rank}): {self.roll_fail154}; frozen entries zeroed", flush=True)
            out = self._codes150[j % 2] if self._codes150 is not None else self._host_rows
            out.view(-1, self.width, self.dim)[:, fz] = 0

    def request154(self, step: int, heads) -> None:
        """(154) section 28, main thread, every rank at the same agreed update: freeze `heads` right after update `step`."""
        if self._roll154 is None:
            self._roll154 = {}
        self._roll154[int(step)] = sorted(set(self._roll154.get(int(step), [])) | set(int(k) for k in heads))

    def _roll_after154(self, step: int) -> None:
        """(154) section 28, update thread after update `step` (barrier C passed on every rank)."""
        stale = sorted(s for s in list(self._roll154) if s < step)
        heads = sorted(set(self._roll154.pop(step, [])).union(*[self._roll154.pop(s) for s in stale]))
        if stale:   # cannot happen (the request precedes this rank's gather step+2); applied now, loudly, FALLBACK
            self.roll_fail154 = self.roll_fail154 or f"requests for updates {stale} seen after update {step}"
            print(f"(154) roll FALLBACK (rank {self.rank}): {self.roll_fail154}", flush=True)
        if heads:
            self._freeze_heads154(heads, step)

    @torch.no_grad()
    def _freeze_heads154(self, heads, step: int) -> dict:
        """(154) section 28, collective (every rank, same update): the owned rows of the still-live `heads` become their fp8
        codes in place, barrier D (every owner's codes are in place), their private one-byte moments are released, then
        the live mask flips (the last table: _frozen154 / _encoded, as freeze154). Rank 0 then wakes the writer."""
        live = torch.ones(self.n_hashed, dtype=torch.bool) if self._live154 is None else self._live154.clone()
        heads = [int(k) for k in heads if bool(live[int(k)])]
        t0 = time.perf_counter()
        lo, hi = self.rank * self.rows // self.world, (self.rank + 1) * self.rows // self.world
        sat = sum(int(self.native.encode_e4m3_rows(self._wq, self._ws, k * self.rows + lo, k * self.rows + hi,
                                                   2.0 ** -self.fp8_exp)) for k in heads)
        self._barrier()   # D: every owner's rows of these heads are codes
        t1 = time.perf_counter()
        freed = 0
        if R154_FREE_MOM and heads:
            try:
                import mmap as _mmap154
                page = _mmap154.PAGESIZE
                for mm in self._private_maps:
                    per = len(mm) // self.n_hashed
                    for k in heads:
                        a, b = -(-(k * per) // page) * page, ((k + 1) * per) // page * page
                        if b > a:
                            mm.madvise(_mmap154.MADV_DONTNEED, a, b - a)
                            freed += b - a
            except Exception as exc:   # noqa: BLE001 - the moments stay mapped (memory only)
                print(f"(154) roll: moment release failed on rank {self.rank} ({type(exc).__name__}: {exc}); kept",
                      flush=True)
        for k in heads:
            live[k] = False
        done = not bool(live.any())
        if done and self._codes150 is None and self._codes154 is None:   # the bf16 path's code rows (as freeze154)
            self._codes154 = torch.zeros((self.entries, self.dim), dtype=torch.uint8)
        with self._cond:
            self._live154, self._fz154 = live, torch.nonzero(~live).view(-1)
            if done:
                self._encoded = self._frozen154 = True
            self._cond.notify_all()
        if done and R154_FREE_MOM:   # nothing reads the one-byte moments after the last table (as freeze154)
            self._m8 = self._ms = self._v8 = self._vs = None
            self._private_maps = []
        info = {"heads": heads, "after_update": int(step), "applied": int(self._applied), "encode_s": round(t1 - t0, 2),
                "saturated": int(sat), "private_bytes_released": int(freed), "all": done}
        self.roll_log154.append(info)
        if self.roll_events154 is not None:
            for k in heads:
                self.roll_events154[k].set()
        if self.rank == 0:
            print(f"(154) roll: tables {[k + 1 for k in heads]}/{self.n_hashed} encoded after update {step} in "
                  f"{t1 - t0:.1f} s (+ barrier), {freed / 1e9:.2f} GB moments released on rank 0", flush=True)
        return info

    def roll_finish154(self, step: int) -> list:
        """(154) section 28, every rank after drain (the update thread has ended): the still-live tables freeze after the
        last update (collective, from the main thread as encode_fp8); every writer event is set. Returns those heads."""
        left = [] if self._roll154 is None else sorted(self._roll154)
        if left:   # cannot happen (drain applied every pushed update); their heads freeze with the rest below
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
        """(hm8) hostmem.{k}.weight as float8_e4m3fn [rows, d] views''')

# 7. Stream154: roll state, begin, per-update schedule, writer wait, busy-rate fail-safe, degrade, finish, meta
rep('''        self._late, self._told = 0, False
        plan = [None]
''', '''        self._late, self._told = 0, False
        # (154) section 28: rolling freeze state (R154_ROLL_FREEZE)
        self.roll154, self.n_tab, self.n_req, self.events = R154_ROLL_FREEZE, hostmem.n_hashed, 0, None
        self.roll_u, self.roll_t, self.roll_e, self.slot, self.step0, self.t0_roll = [], [], [], 0.0, None, None
        self.idle_s, self._wait_t, self._behind, self._deg_flag, self.degraded, self.fallback = 0.0, None, 0, 0, None, None
        self._fail = None
        if self.roll154 and (HOSTMEM_STALENESS < 2 or hostmem.native is None):
            self.roll154 = False
            print0(f"(154) roll FALLBACK: needs HOSTMEM_STALENESS >= 2 and the native hm8 ops: section 26's freeze")
        plan = [None]
''')

rep('''    def _run(self) -> None:
        try:
            for k, t in enumerate(self.tables.values()):
                st = t.untyped_storage()
''', '''    def _run(self) -> None:
        try:
            for k, t in enumerate(self.tables.values()):
                if self.events is not None and not self.events[k].is_set():   # (154) section 28: table k's own freeze
                    self._wait_t = time.monotonic()
                    self.events[k].wait()
                    self.idle_s += time.monotonic() - self._wait_t
                    self._wait_t = None
                st = t.untyped_storage()
''')
rep('''                print(f"(154) table {k + 1}/{len(self.tables)} written in {now - t1:.1f} s; {self.written / 1e9:.1f} GB "
                      f"in {now - self.t0:.1f} s = {self.written / max(now - self.t0, 1e-6) / 1e9:.3f} GB/s", flush=True)
''', '''                print(f"(154) table {k + 1}/{len(self.tables)} written in {now - t1:.1f} s; {self.written / 1e9:.1f} GB "
                      f"in {now - self.t0:.1f} s = {self.written / max(now - self.t0, 1e-6) / 1e9:.3f} GB/s"
                      + ("" if self.events is None else f" (busy {self._busy154():.1f} s = "
                         f"{self.written / max(self._busy154(), 1e-6) / 1e9:.3f} GB/s, idle {self.idle_s:.1f} s)"),
                      flush=True)
''')

rep('''        dt = time.monotonic() - self.t0
        if dt < 20.0:
            return False
''', '''        dt = self._busy154()   # (154) section 28: the writer's busy time (= since the freeze without the rolling freeze)
        if dt < 20.0:
            return False
''')

rep('''    def _close_failed(self) -> None:
        w, self.writer = self.writer, None
''', '''    def _busy154(self) -> float:
        """(154) section 28: seconds the writer has spent writing (waits for table freezes excluded)."""
        now = time.monotonic()
        wait = self._wait_t
        return now - self.t0 - self.idle_s - (now - wait if wait is not None else 0.0)

    def roll_flag(self, hostmem, elapsed: float) -> int:
        """(154) section 28, every rank, before the control reduction: 2 = a rank-local roll bookkeeping error (FALLBACK),
        1 = rank 0's writer is behind the schedule (degrade), else 0. MAX-reduced: every rank acts on the same update."""
        if self._fail is not None or getattr(hostmem, "roll_fail154", None) is not None:
            return 2
        try:
            return self._behind154(elapsed)
        except Exception as exc:   # noqa: BLE001
            self._fail = f"degrade check: {type(exc).__name__}: {exc}"
            print(f"(154) roll FALLBACK (rank {self.rank}): {self._fail}", flush=True)
            return 2

    def _behind154(self, elapsed: float) -> int:
        if (self.rank != 0 or not self.roll154 or not self.frozen or self.thread is None or self._deg_flag
                or self.n_req >= self.n_tab or self.done_at is not None):
            return self._deg_flag
        busy = self._busy154()
        if busy < R154_ROLL_JUDGE:
            return 0
        try:
            done = os.stat(self.partial).st_size
        except OSError:
            return 0
        rate = max(done / busy, 1.0)
        size = self.table_bytes / self.n_tab
        fa = [elapsed if k < self.n_req else
              (elapsed + (k - self.n_req + 1) if R154_ROLL_STEPS > 0 else self.t0_roll + k * self.slot)
              for k in range(self.n_tab)]
        end = _r154_roll_end(elapsed, done, [size] * self.n_tab, fa, rate)
        stop_at = self.budget - self.reserve   # the planned backbone stop: the tail follows it
        self._behind = self._behind + 1 if end >= stop_at else 0
        if self._behind >= R154_ROLL_LATE:
            self._deg_flag = 1
            print(f"(154) roll: writer behind ({rate / 1e9:.3f} GB/s busy rate, {done / 1e9:.1f} GB written, stream end "
                  f"~{end:.0f} s >= backbone stop {stop_at:.0f} s): freezing all remaining tables", flush=True)
        return self._deg_flag

    def roll_step(self, hostmem, step: int, progress: float, flag: int, elapsed: float) -> None:
        """(154) section 28, every rank after the control reduction (agreed step / progress / flag): the first freeze as
        section 26 decides it, then table k after the first update past T0 + k * slot; flag (1 degrade, 2 FALLBACK):
        every remaining table now."""
        if self.disabled is not None or self.n_req >= self.n_tab:
            return
        t = progress * self.budget
        if self.n_req == 0:
            if not self.due(step, progress):
                return
            self._roll_begin(hostmem, step, t, elapsed)
        try:   # agreed inputs only: an error here is every rank's, so is its fallback
            want = self.n_tab if flag else _r154_roll_want(self.n_req, self.n_tab, step, self.step0, t, self.t0_roll,
                                                            self.slot, R154_ROLL_STEPS)
        except Exception as exc:   # noqa: BLE001
            want = self.n_tab
            print0(f"(154) roll FALLBACK: schedule error ({type(exc).__name__}: {exc}): all remaining tables now")
        if want <= self.n_req:
            return
        heads = list(range(self.n_req, want))
        hostmem.request154(step, heads)
        self.n_req = want
        try:
            if flag and self.degraded is None and self.fallback is None:
                if flag >= 2:
                    self.fallback = step
                    print0(f"(154) roll FALLBACK: a roll bookkeeping error on some rank (control channel): tables "
                           f"{heads[0] + 1}..{want}/{self.n_tab} freeze after update {step} (section 26 from here)")
                else:
                    self.degraded = step
                    print0(f"(154) roll: degrade after update {step}: tables {heads[0] + 1}..{want}/{self.n_tab} at once")
            for k in heads:
                self.roll_u.append(int(step))
                self.roll_t.append(round(t, 1))
                self.roll_e.append(round(elapsed, 1))
                print0(f"(154) roll: table {k + 1}/{self.n_tab} frozen after update {step} at {t:.1f} s (agreed clock; "
                       f"rank 0 {elapsed:.1f} s), slot {self.slot:.1f} s, schedule {self.t0_roll + k * self.slot:.1f} s")
        except Exception as exc:   # noqa: BLE001 - logging only
            print(f"(154) roll: log failed ({type(exc).__name__}: {exc})", flush=True)

    def _roll_begin(self, hostmem, step: int, t: float, elapsed: float) -> None:
        """(154) section 28, every rank at the first freeze: the schedule; rank 0 opens final.pt.partial and starts the
        writer, which waits for each table's own freeze (section 26's error handling: stop now, parent save)."""
        self.frozen, self.freeze_step, self.freeze_elapsed = True, step, elapsed
        self.step0, self.t0_roll = step, t
        self.slot = R154_ROLL_SLOT if R154_ROLL_SLOT > 0 else R154_SAFETY * self.table_bytes / 1e9 / self.v_plan / self.n_tab
        self.freeze_info = {"roll": True, "slot_s": round(self.slot, 2), "roll_steps": R154_ROLL_STEPS}
        if self.rank == 0:
            try:
                self.events = [threading.Event() for _ in range(self.n_tab)]
                hostmem.roll_events154 = self.events
                tables = hostmem._head_views("wq.i8")   # the in-place codes once each head is frozen (export's views)
                if list(tables) != [f"hostmem.{k}.weight" for k in range(hostmem.n_hashed)]:
                    raise RuntimeError(f"(154) unexpected host-table views {list(tables)[:3]}...")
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
        print0(f"(154) roll: first table freezes after update {step} at {t:.1f} s (agreed clock); "
               f"{'R154_ROLL_STEPS=' + str(R154_ROLL_STEPS) + ' updates' if R154_ROLL_STEPS > 0 else f'{self.slot:.1f} s'}"
               f" per table, {self.n_tab} tables ({self.table_bytes / 1e9:.1f} GB) into {self.out_dir / 'final.pt.partial'}")

    def finish(self, hostmem, step: int) -> None:
        """(154) section 28, every rank after hostmem.drain(): the still-live tables freeze after the last update, the
        writer gets every table; rank 0 prints the summary."""
        if not self.roll154 or not self.frozen:
            return
        heads = hostmem.roll_finish154(step)
        for k in heads:
            self.roll_u.append(int(step))
            self.roll_t.append(None)
            self.roll_e.append(None)
        if heads:
            print0(f"(154) roll: tables {heads[0] + 1}..{heads[-1] + 1}/{self.n_tab} frozen at the end (after update "
                   f"{step}, the backbone stop)")
        ts = [x for x in self.roll_e if x is not None]
        self.freeze_info = {**(self.freeze_info or {}), "log": hostmem.roll_log154[-4:], "end_frozen": len(heads)}
        if ts:
            print0(f"(154) roll summary: {self.n_tab} tables frozen after updates {self.roll_u}; first {min(ts):.1f} s, last "
                   f"{max(ts):.1f} s, mean {sum(ts) / len(ts):.1f} s (rank 0 clock); {len(heads)} at the end; degrade "
                   f"{self.degraded}, fallback {self.fallback}")

    def _close_failed(self) -> None:
        w, self.writer = self.writer, None
''')

rep('''                                      "plan_gb_s": round(self.v_plan, 3), "wait_s": round(wait, 1)}}
''', '''                                      "plan_gb_s": round(self.v_plan, 3), "wait_s": round(wait, 1),
                                      **({} if not self.roll154 else {"roll": {   # (154) section 28
                                          "updates": self.roll_u, "agreed_s": self.roll_t, "rank0_s": self.roll_e,
                                          "slot_s": round(self.slot, 2), "idle_s": round(self.idle_s, 1),
                                          "degraded_after": self.degraded, "fallback_after": self.fallback}})}}
''')

# 7b. save: a writer still waiting for a table freeze (cannot happen after finish) -> section 26's stream-failure path
rep('''        t0 = time.monotonic()
        self.thread.join()
        wait = time.monotonic() - t0
''', '''        if self.events is not None and not all(ev.is_set() for ev in self.events):   # (154) section 28
            self.error = self.error or RuntimeError("(154) roll: tables never frozen at the save")
            print(f"(154) roll FALLBACK: {sum(not ev.is_set() for ev in self.events)} tables never frozen at the save: "
                  f"parent save", flush=True)
            for ev in self.events:
                ev.set()
        t0 = time.monotonic()
        self.thread.join()
        wait = time.monotonic() - t0
''')

# 8. main(): a 4th control int with the rolling freeze, the per-update schedule, the finish after drain
rep('''    control_host = torch.zeros(3, dtype=torch.int32)
''', '''    control_host = torch.zeros(4 if R154_ROLL_FREEZE else 3, dtype=torch.int32)   # (154) s28: 4th = roll flag (MAX)
''')
rep('''        if stream154 is not None and stream154.force_stop(elapsed_after_step):   # (154) section 26 fail-safe (rank 0)
            stop_after_step = True
''', '''        if stream154 is not None and stream154.force_stop(elapsed_after_step):   # (154) section 26 fail-safe (rank 0)
            stop_after_step = True
        if control_host.numel() > 3:   # (154) section 28: rank 0's degrade (1) / any rank's roll FALLBACK (2)
            control_host[3] = stream154.roll_flag(hostmem, elapsed_after_step) if stream154 is not None else 0
''')
rep('''                bad, stop, progress = pending_control[1].tolist()
            else:
                bad, stop, progress = 0, 0, 0
''', '''                bad, stop, progress, *_r154 = pending_control[1].tolist()   # (154) s28: _r154 = [roll flag] or []
            else:
                bad, stop, progress, *_r154 = 0, 0, 0
''')
rep('''            bad, stop, progress = control.cpu().tolist()
''', '''            bad, stop, progress, *_r154 = control.cpu().tolist()
''')
rep('''        if stream154 is not None and not stop and stream154.due(step, synced_progress):
''', '''        if stream154 is not None and not stop and stream154.roll154:   # (154) section 28: rolling freeze, every rank
            stream154.roll_step(hostmem, step, synced_progress, int(_r154[0]) if _r154 else 0,
                                time.monotonic() - budget_started)
        elif stream154 is not None and not stop and stream154.due(step, synced_progress):
''')
rep('''        hostmem.drain()
        hostmem.encode_fp8()   # (hm8) collective''', '''        hostmem.drain()
        if stream154 is not None and stream154.roll154:   # (154) section 28: the remaining tables freeze (collective)
            stream154.finish(hostmem, step - 1)   # after the last update (step - 1, as late_ema's final sample)
        hostmem.encode_fp8()   # (hm8) collective''')

open(dst, "w").write(text)
print(f"patched {src} -> {dst}: sha256 {hashlib.sha256(text.encode()).hexdigest()}")
