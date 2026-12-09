"""(154) Section 27 on run 154's source (b4b10d08 = sections 24-26 + D/E/F): end margin, late-EMA / n-gram anchoring to the
planned stop, and an EMA fallback. Every switch is default off; unset, the output source behaves exactly as the input (the
replacements add guarded branches, `+ R154_END_MARGIN` terms that add 0.0, and read the same values through new names).
Usage: patch_margin154_s27.py IN.py OUT.py

Problem (official, 2026-11-04): upload f5r crashed with "No tail EMA samples; refuse an unaveraged result". f5r ran
section 22 (R153_SAVE_PROBE_GB=8): rank 0's stop reserve = max(reserve, 120 + 1.3 x 210.7 GB / min(probe, 1.5 GB/s)),
which passes 1,440 s (10 % of the budget) for any probe below ~0.21 GB/s, so the loop stopped before charged progress 0.9,
LateGroupEMA (start_fraction 0.9) never sampled and blended_shards raised at finalize. AWS: "allow 400 seconds at the end
for the job to finish"; the official cutoff clock can differ from ours by up to ~400 s.

Section 27:
- R154_END_MARGIN (seconds, default 0): added to the stop reserve of both save paths.
  * classic path (section 22's probe or none; every rank): reserve_seconds += margin after the probe;
  * section 26 (R154_STREAM_SAVE): Stream154's planned stop reserve gains the margin (self-test passed or failed), so the
    backbone stop and the table-freeze time (budget - reserve - stream - R154_FREEZE_FIXED) both move margin s earlier,
    and the stream fail-safe (force_stop) projects against budget - margin; stream and final.pt then end >= margin s
    before max_train_seconds by our clock.
- R154_EMA_ANCHOR (0/1): before the data loader starts (no background collective in flight), every rank takes the stop
  reserve the stop rule actually uses, agreed by a MAX all-reduce (hostmem's gloo group; else a device int32 milliseconds
  tensor on the default group, as the control channel does): rank 0 holds section 22's probe reserve, section 26's plan is
  already the same on every rank, every reserve already includes the margin. planned = (budget - reserve) / budget, then
    late EMA start   = clamp(min(0.9, planned - R154_EMA_WINDOW (0.08)), R154_ANCHOR_FLOOR (0.5), 0.9)
    n-gram build at  = clamp(min(R119_NGRAM_BUILD_AT, planned - R154_NGRAM_LEAD (600 s) / budget), floor, BUILD_AT)
    n-gram fit start = clamp(min(R119_NGRAM_FIT_START, planned - R154_EMA_WINDOW), floor, FIT_START)
  (the floor keeps the EMA clear of the startup steps, whose agreed progress is the pre-restart clock). Measured
  four-hour store builds (dump + merge + fill) took 383-439 s after the build call (f5, f7b; 2026-11-03), so the 600 s
  lead lets the build finish before the stop; without it a stop before progress 0.95 starts the whole build at finalize
  (charged, ngram_finalize waits up to 1800 s) and a stop before the fit start leaves the store's weights off.
  Rank 0 prints one "(154) anchor:" line; the checkpoint meta gains "anchor154".
- R154_EMA_FALLBACK (0/1): at finalize, an EMA with 0 samples returns the live weights unaveraged (as R97_PROBE_SAVE does)
  with a "(154) EMA FALLBACK" line instead of raising; the checkpoint is written (meta late_ema_samples = 0).
Not anchored (no failure mode, only a shorter late phase when the stop comes early): R151_LATE_FROM / R154_CASE_LATE /
R153 late replays (data mix), the LR cooldown and Anvil momentum tail (progress to 1.0), R97_COUNT_SWITCH (count heads off
in the stack; compact_counts at the end covers an unswitched run).
"""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
if "R154_END_MARGIN" in text:
    raise SystemExit(f"{src} already has section 27")


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


# 1. switches, after section 26's
rep('''R154_VFAIL = 0.25   # (154) GB/s planned when the probe itself fails
''', '''R154_VFAIL = 0.25   # (154) GB/s planned when the probe itself fails
# (154) section 27: end margin, late EMA / n-gram anchored to the planned stop, EMA fallback
# (support/patches/patch_margin154_s27.py); default off
R154_END_MARGIN = float(os.environ.get("R154_END_MARGIN", "0") or "0")   # s added to the stop reserve (both save paths)
R154_EMA_ANCHOR = os.environ.get("R154_EMA_ANCHOR", "0") == "1"   # EMA start / n-gram build + fit from the planned stop
R154_EMA_FALLBACK = os.environ.get("R154_EMA_FALLBACK", "0") == "1"   # no EMA sample at the end: live weights, no raise
R154_EMA_WINDOW = float(os.environ.get("R154_EMA_WINDOW", "0.08") or "0.08")   # anchored EMA / fit window (progress)
R154_NGRAM_LEAD = float(os.environ.get("R154_NGRAM_LEAD", "600") or "600")   # s from the anchored build start to the stop
R154_ANCHOR_FLOOR = float(os.environ.get("R154_ANCHOR_FLOOR", "0.5") or "0.5")   # no anchored start below this progress
''')

# 2. the anchor helpers, after section 26's tail-size helper
rep('''def _r154_tail_bytes(model) -> int:
    """(154) final.pt bytes besides the host tables (non-table parameters and buffers; section 22's first term)."""
    return sum(t.numel() * t.element_size() for name, t in list(model.named_parameters()) + list(model.named_buffers())
               if not name.startswith("hostmem."))
''', '''def _r154_tail_bytes(model) -> int:
    """(154) final.pt bytes besides the host tables (non-table parameters and buffers; section 22's first term)."""
    return sum(t.numel() * t.element_size() for name, t in list(model.named_parameters()) + list(model.named_buffers())
               if not name.startswith("hostmem."))


def _r154_agree_reserve(reserve: float, budget: float, hostmem, device) -> tuple:
    """(154) section 27, every rank, collective, before the data loader starts: the stop reserve agreed by MAX (rank 0
    holds section 22's probe reserve; section 26's plan is already every rank's) and the planned stop progress."""
    agreed = float(reserve)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        if hostmem is not None and hostmem.group is not None:
            t = torch.tensor([agreed], dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=hostmem.group)
            agreed = float(t.item())
        else:   # the control channel's form: int32 on the device, default group (milliseconds, rounded up)
            t = torch.tensor([int(math.ceil(agreed * 1000.0))], dtype=torch.int32).to(device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            agreed = max(agreed, int(t.cpu().item()) / 1000.0)
    return agreed, (budget - agreed) / max(1.0, budget)


def _r154_starts(planned: float, budget: float, ema_base: float, build_at: float, fit_start: float) -> dict:
    """(154) section 27: late-EMA start, n-gram build and fit start for a planned stop progress (never later than the
    configured ones, never below R154_ANCHOR_FLOOR)."""
    def clamp(v, hi):
        return max(min(R154_ANCHOR_FLOOR, hi), min(hi, v))
    return {"ema_start": clamp(planned - R154_EMA_WINDOW, ema_base),
            "build_at": clamp(planned - R154_NGRAM_LEAD / max(1.0, budget), build_at),
            "fit_start": clamp(planned - R154_EMA_WINDOW, fit_start)}
''')

# 3. section 26's plan: the margin in both reserves (the freeze time follows the reserve)
rep('''                res = max(reserve, R153_SAVE_FIXED + R153_SAVE_SAFETY * _r153_ckpt_bytes(model) / 1e9
                          / min(speed if speed else R154_VFAIL, R153_SAVE_VCAP))
''', '''                res = max(reserve, R153_SAVE_FIXED + R153_SAVE_SAFETY * _r153_ckpt_bytes(model) / 1e9
                          / min(speed if speed else R154_VFAIL, R153_SAVE_VCAP)) + R154_END_MARGIN   # (154) s27 margin
''')
rep('''                res = (reserve - HOSTMEM_RESERVE_SECONDS) + R154_FIXED + R154_SAFETY * self.tail_bytes / 1e9 / v
''', '''                res = (reserve - HOSTMEM_RESERVE_SECONDS) + R154_FIXED + R154_SAFETY * self.tail_bytes / 1e9 / v
                res = res + R154_END_MARGIN   # (154) section 27: backbone stop and freeze time both move margin s earlier
''')
rep('''                      f"self-test passed", flush=True)
''', '''                      f"self-test passed", flush=True)
                if R154_END_MARGIN:
                    print(f"(154) stream save: the stop reserve and the freeze time include the {R154_END_MARGIN:.0f} s end "
                          f"margin (R154_END_MARGIN)", flush=True)
''')
# 4. section 26's fail-safe: the stream end plus the tail must fit before budget - margin
rep('''        self._late = self._late + 1 if end + tail >= self.budget else 0
''', '''        self._late = self._late + 1 if end + tail >= self.budget - R154_END_MARGIN else 0   # (154) s27 margin
''')

# 5. the EMA fallback
rep('''            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')
''', '''            if R154_EMA_FALLBACK:   # (154) section 27: the checkpoint must exist; keep the live weights, loudly
                print0(f"(154) EMA FALLBACK: no tail EMA sample (start_fraction {self.start_fraction:.5f}, last sampled "
                       f"progress {self.last_progress}); the checkpoint keeps the LIVE weights of "
                       f"{len(self.parameters)} EMA groups, UNAVERAGED")
                return {name: self.source(name, parameter).to(parameter.dtype).contiguous()
                        for name, parameter in self.parameters}
            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')
''')

# 6. the n-gram fit start as an attribute (same value unless anchored)
rep('''    def __init__(self):
        self.ring = deque(maxlen=NGRAM_FIT_BATCHES)

    def wants(self, step: int, progress: float) -> bool:
        return progress >= NGRAM_FIT_START and step % NGRAM_FIT_EVERY == 0
''', '''    def __init__(self):
        self.ring = deque(maxlen=NGRAM_FIT_BATCHES)
        self.start = NGRAM_FIT_START   # (154) section 27: R154_EMA_ANCHOR may move it earlier

    def wants(self, step: int, progress: float) -> bool:
        return progress >= self.start and step % NGRAM_FIT_EVERY == 0
''')

# 7. main: the classic path's margin and the agreed reserve, before the data loader starts
rep('''        reserve_seconds = stream154.reserve
    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
''', '''        reserve_seconds = stream154.reserve
    if R154_END_MARGIN and stream154 is None:   # (154) section 27: the classic save path's end margin (every rank)
        reserve_seconds += R154_END_MARGIN
        print0(f"(154) end margin: stop reserve + {R154_END_MARGIN:.0f} s -> {reserve_seconds:.0f} s (rank 0)")
    anchor154 = None
    if R154_EMA_ANCHOR:   # (154) section 27: every rank, collective, before the loader's threads exist
        anchor154 = _r154_agree_reserve(reserve_seconds, float(args.max_train_seconds), hostmem, device)
    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)
''')

# 8. main: the anchored starts, after the late EMA exists
rep('''    late_ema = LateGroupEMA(ema_params, rank, world_size, masters=(
        {name: optimizer.table_master(param) for name, param in ema_params} if packed else None))
''', '''    late_ema = LateGroupEMA(ema_params, rank, world_size, masters=(
        {name: optimizer.table_master(param) for name, param in ema_params} if packed else None))
    ngram_build_at = NGRAM_BUILD_AT
    if anchor154 is not None:   # (154) section 27: the late EMA (and rank 0's n-gram build / fit) from the planned stop
        _agreed154, _planned154 = anchor154
        _s154 = _r154_starts(_planned154, float(args.max_train_seconds), late_ema.start_fraction, NGRAM_BUILD_AT,
                             NGRAM_FIT_START)
        print0(f"(154) anchor: stop reserve {_agreed154:.1f} s (agreed over ranks; rank 0 {reserve_seconds:.1f} s), "
               f"planned stop {float(args.max_train_seconds) - _agreed154:.0f} s = progress {_planned154:.5f}; late EMA "
               f"start {late_ema.start_fraction} -> {_s154['ema_start']:.5f}"
               + ("" if ngram_counter is None else f"; n-gram build {NGRAM_BUILD_AT} -> {_s154['build_at']:.5f}, fit "
                  f"start {NGRAM_FIT_START} -> {_s154['fit_start']:.5f}"))
        late_ema.start_fraction = _s154["ema_start"]
        ngram_build_at = _s154["build_at"]
        if ngram_fit is not None:
            ngram_fit.start = _s154["fit_start"]
        anchor154 = {"reserve_s": round(_agreed154, 1), "planned_stop_progress": round(_planned154, 6), **{
            k: round(v, 6) for k, v in _s154.items()}}
''')

# 9. the loop: the n-gram build at the (possibly anchored) progress
rep('''        if ngram_counter is not None and synced_progress >= NGRAM_BUILD_AT:
''', '''        if ngram_counter is not None and synced_progress >= ngram_build_at:   # (154) s27: NGRAM_BUILD_AT unless anchored
''')

# 10. the end: the actual start fraction in the summary line, the anchor in the checkpoint meta
rep('''    print0(f"late_ema: samples={late_ema.samples} start_fraction=0.9 half_life_fraction=0.02 period=10 blend=0.65")
''', '''    print0(f"late_ema: samples={late_ema.samples} start_fraction={late_ema.start_fraction} half_life_fraction=0.02 "
           f"period=10 blend=0.65")
''')
rep('''            "late_ema_samples": late_ema.samples,
''', '''            "late_ema_samples": late_ema.samples,
            **({} if anchor154 is None else {"anchor154": anchor154}),   # (154) section 27
''')

open(dst, "w").write(text)
print(f"patched {src} -> {dst}: sha256 {hashlib.sha256(text.encode()).hexdigest()}")
