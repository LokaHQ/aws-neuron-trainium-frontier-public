"""119 fp8host: fp8 e4m3 host-memory tables and scaled table sizes on train_lanes4.py (14971a54), every change behind a new
R119_HOSTMEM_* switch that defaults off (unset: every changed line takes train_lanes4's branch, the logged and saved
model_config omits the two new GPTConfig fields, and the run is train_lanes4's). Writes train_fp8h.py.

Switches (read after the package freeze anchor, so a frozen package reads them from its table):
  R119_HOSTMEM_FP8=1          the hashed tables become fp8 e4m3 parameters. Training keeps the fp32 master and bf16 Adam
                              moments (state.i32, unchanged); every owner refresh of an updated row writes its fp8 codes
                              q = e4m3(clamp(w * 2**-E, +-240)) into the shared mirror shadow.f8 and their exact bf16 values
                              q * 2**E into shadow.bf16, which the gathers read as before (training thread, device graph and
                              host-to-device bytes unchanged). final.pt stores the codes as float8_e4m3fn parameters
                              `hostmem.{k}.weight`; the scoring lookup decodes the looked-up rows through the same 256-entry
                              table (bf16(code) * 2**E), so scoring reads exactly the values training read. E is a per-model
                              constant (GPTConfig.hostmem_fp8_exp, not data). Refuses count heads and the output memory.
  R119_HOSTMEM_FP8_EXP=0      E (power-of-two scale of every head). Run 103's 4 h rows: row max |w| median 2.4-7.3, sampled
                              max 50: E = 0 keeps 4.8x headroom under 240 and flushes only |w| < 2**-10.
  R119_HOSTMEM_FP8_H2D=1      (needs FP8; DEVICE-UNTESTED) the gathers read the fp8 codes and send them to the device as uint8
                              (half the bytes); a small compiled graph decodes them through the same table into the bf16 leaf.
                              No bf16 shadow then (576 instead of 704 B per row).
  R119_HOSTMEM_ROWS_MULT=2    rows per head = round(mult * 2**26); prime = the largest prime <= rows - 5 (the rule that gives
                              67,108,859 at 2**26 and leaves reserved rows for order 6). The multipliers stay HOSTMEM_HEADS' draws.
  R119_HOSTMEM_EXTRA_ORDERS=5,5  extra hashed heads of these orders (2..6), multipliers uniform in [prime/8, prime) from
                              random.Random(1198), one tuple per head (under R119_MEM_HASH=xor they take the shared xor vector and
                              a prime of their own like every head). Widens the memory vector: DEVICE-UNTESTED shapes.
  R119_HOSTMEM_RESERVE=<s>    finalization reserve override. Default when any switch above is set: 75 s x max(1, saved table
                              bytes / run 103's 68.7 GB), i.e. 75 s for 2x rows in fp8, 150 s for 2x rows in bf16.
Usage: python3 patch_fp8host.py [SRC] [DST]"""
import hashlib
import py_compile
import sys

DIR = "/mnt/frontier-data/autodata-analysis/taskmix"
SRC = sys.argv[1] if len(sys.argv) > 1 else f"{DIR}/train_lanes4.py"
DST = sys.argv[2] if len(sys.argv) > 2 else f"{DIR}/train_fp8h.py"
s = open(SRC).read()
if len(sys.argv) <= 1:
    assert hashlib.sha256(s.encode()).hexdigest().startswith("14971a54"), "base is not train_lanes4.py 14971a54"


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


# ---------------------------------------------------------------------------------------------------------- config
sub('''    hostmem_canon_full: bool = False
''', '''    hostmem_canon_full: bool = False
    # (fp8h) fp8 e4m3 hashed tables (value = code * 2**hostmem_fp8_exp); omitted from the saved config when off
    hostmem_table_fp8: bool = False
    hostmem_fp8_exp: int = 0
''')
sub('''        hostmem_canon_full=E4_CANON_FULL and bool(HOSTMEM_HEADS),
    )
''', '''        hostmem_canon_full=E4_CANON_FULL and bool(HOSTMEM_HEADS),
        hostmem_table_fp8=HOSTMEM_FP8 and bool(HOSTMEM_HEADS),
        hostmem_fp8_exp=HOSTMEM_FP8_EXP if HOSTMEM_FP8 and HOSTMEM_HEADS else 0,
    )
''')

# ---------------------------------------------------------------------------------------------------------- switches
sub('''if not set(E4_SPAN_PREV) <= set(E4_SPAN):
    raise ValueError("(e4) R119_MEM_SPAN_PREV heads must be span heads (R119_MEM_SPAN)")
''', '''if not set(E4_SPAN_PREV) <= set(E4_SPAN):
    raise ValueError("(e4) R119_MEM_SPAN_PREV heads must be span heads (R119_MEM_SPAN)")
# (fp8host) fp8 host tables and table scale, all default off (see patch_fp8host.py; HOSTMEM_FP8_LIMIT before HostMemory)
HOSTMEM_FP8 = os.environ.get("R119_HOSTMEM_FP8", "0") == "1"
HOSTMEM_FP8_EXP = int(os.environ.get("R119_HOSTMEM_FP8_EXP", "0") or 0)
HOSTMEM_FP8_H2D = os.environ.get("R119_HOSTMEM_FP8_H2D", "0") == "1"
HOSTMEM_ROWS_MULT = float(os.environ.get("R119_HOSTMEM_ROWS_MULT", "1") or 1)
HOSTMEM_EXTRA_ORDERS = tuple(int(t) for t in os.environ.get("R119_HOSTMEM_EXTRA_ORDERS", "").replace(" ", "").split(",") if t)
HOSTMEM_EXTRA_SEED = 1198
if HOSTMEM_FP8_H2D and not HOSTMEM_FP8:
    raise ValueError("(fp8h) R119_HOSTMEM_FP8_H2D needs R119_HOSTMEM_FP8=1")
if not -24 <= HOSTMEM_FP8_EXP <= 24:
    raise ValueError(f"(fp8h) R119_HOSTMEM_FP8_EXP={HOSTMEM_FP8_EXP} out of range")
if HOSTMEM_FP8 and (COUNT_ORDERS or OM_ORDERS):
    raise ValueError("(fp8h) the fp8 tables cover the hashed heads only (no count heads, no output memory)")
if HOSTMEM_ROWS_MULT != 1.0:
    if not 0.0625 <= HOSTMEM_ROWS_MULT <= 4.0:
        raise ValueError(f"(fp8h) R119_HOSTMEM_ROWS_MULT={HOSTMEM_ROWS_MULT} out of range")
    HOSTMEM_ROWS = int(round(HOSTMEM_ROWS_MULT * (1 << 26)))
    HOSTMEM_PRIME = e4_primes_below(HOSTMEM_ROWS - 5, 1)[0]   # the largest prime <= rows - 5: reserved rows up to order 6
if HOSTMEM_EXTRA_ORDERS:
    if any(not 2 <= o <= 6 for o in HOSTMEM_EXTRA_ORDERS):
        raise ValueError(f"(fp8h) R119_HOSTMEM_EXTRA_ORDERS {HOSTMEM_EXTRA_ORDERS}: orders 2..6")
    _fp8h_rng = random.Random(HOSTMEM_EXTRA_SEED)
    HOSTMEM_HEADS = tuple(HOSTMEM_HEADS) + tuple(
        tuple(_fp8h_rng.randrange(HOSTMEM_PRIME // 8, HOSTMEM_PRIME) for _ in range(o)) for o in HOSTMEM_EXTRA_ORDERS)
if HOSTMEM_FP8 or HOSTMEM_ROWS_MULT != 1.0 or HOSTMEM_EXTRA_ORDERS:
    _fp8h_table_bytes = len(HOSTMEM_HEADS) * HOSTMEM_ROWS * HOSTMEM_DIM * (1 if HOSTMEM_FP8 else 2)
    HOSTMEM_RESERVE_SECONDS = float(os.environ.get("R119_HOSTMEM_RESERVE", "")
                                    or 75.0 * max(1.0, _fp8h_table_bytes / (8 * (1 << 26) * 64 * 2)))
''')

# ---------------------------------------------------------------------------------------------------------- helpers
sub('''def _lower_thread_priority() -> None:
''', '''# (fp8host) Largest fp8 code magnitude written: 240 is the largest finite value of both e4m3 variants (torch's e4m3fn, max 448,
# and the device's IEEE-style e4m3, max 240), so every written code decodes the same in either.
HOSTMEM_FP8_LIMIT = 240.0


def hostmem_fp8_lut(exp: int) -> torch.Tensor:
    """(fp8h) [256] bf16: the value of every e4m3fn code byte times 2**exp (exact: 4 significant bits). The two NaN codes
    stay NaN, so a non-finite master still reaches the loss as with the bf16 tables."""
    lut = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    return (lut * (2.0 ** exp)).to(torch.bfloat16)


def hostmem_fp8_decode(codes: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """(fp8h) bf16 values of uint8 fp8 codes (any shape) through hostmem_fp8_lut: the one decode of training and scoring."""
    return torch.index_select(lut, 0, codes.reshape(-1).to(torch.int32)).view(codes.shape)


def _lower_thread_priority() -> None:
''')

# ---------------------------------------------------------------------------------------------------------- HostMemory
sub('''        self.lr0 = VALUE_EMBED_LR * (config.n_embd / 768) ** -0.5 * HOSTMEM_LR_MULT   # (93) x HOSTMEM_LR_MULT
''', '''        self.lr0 = VALUE_EMBED_LR * (config.n_embd / 768) ** -0.5 * HOSTMEM_LR_MULT   # (93) x HOSTMEM_LR_MULT
        # (fp8h) fp8 tables: codes in shadow.f8 (exported), their bf16 values in shadow.bf16 (gathered) unless FP8_H2D
        self.fp8 = bool(getattr(config, "hostmem_table_fp8", False))
        self.fp8_exp = int(getattr(config, "hostmem_fp8_exp", 0))
        self.fp8_h2d = self.fp8 and HOSTMEM_FP8_H2D
        if self.fp8 and (self.count_heads or self.n_om):
            raise ValueError("(fp8h) the fp8 tables cover the hashed heads only")
''')
sub('''        if self.n_om:   # (96) one tag per OM row (0 = free); sparse, every rank reads and claims without locks
''', '''        if self.fp8:   # (fp8h) the codes of the hashed rows; with FP8_H2D the gathers read them and there is no bf16 copy
            layout["shadow.f8"] = ((self.n_hashed * r_, d_), torch.uint8)
            if self.fp8_h2d:
                del layout["shadow.bf16"]
        if self.n_om:   # (96) one tag per OM row (0 = free); sparse, every rank reads and claims without locks
''')
sub('''        self._state, self._shadow, self._grads = maps["state.i32"], maps["shadow.bf16"], maps["grads.bf16"]
''', '''        self._state, self._shadow, self._grads = maps["state.i32"], maps.get("shadow.bf16"), maps["grads.bf16"]
        self._mirror = maps.get("shadow.f8")   # (fp8h)
''')
sub('''            self._state[k * r_ + lo:k * r_ + hi].zero_()
            self._shadow[k * r_ + lo:k * r_ + hi].zero_()
            self._visits[k * r_ + lo:k * r_ + hi].zero_()
''', '''            self._state[k * r_ + lo:k * r_ + hi].zero_()
            if self._shadow is not None:
                self._shadow[k * r_ + lo:k * r_ + hi].zero_()
            if self._mirror is not None:   # (fp8h)
                self._mirror[k * r_ + lo:k * r_ + hi].zero_()
            if not self.fp8 or HOSTMEM_ROWOPT != "global":   # (fp8h) the global optimizer never reads the visit counts
                self._visits[k * r_ + lo:k * r_ + hi].zero_()
''')
sub('''        for shared in (self._shadow[:self.n_hashed * r_], self._grads, index):
''', '''        for shared in (((self._shadow[:self.n_hashed * r_],) if self._shadow is not None else ())
                       + ((self._mirror,) if self._mirror is not None else ()) + (self._grads, index)):
''')
sub('''        self._g32 = torch.zeros((4 * c, d_))
''', '''        self._g32 = torch.zeros((4 * c, d_))
        if self.fp8:   # (fp8h) the refresh's scratch and decode table; FP8_H2D: code staging and per-parity device buffers
            self._lut = hostmem_fp8_lut(self.fp8_exp)
            self._f8tmp = torch.zeros((c, d_))
            self._f8codes = torch.zeros((c, d_), dtype=torch.uint8)
            if self.fp8_h2d:
                self._codes = torch.zeros((e_, d_), dtype=torch.uint8)
                self._codes_dev = [torch.zeros((batch_size, seq_len, k_ * d_), dtype=torch.uint8, device=device)
                                   for _ in range(2)]
                self._lut_dev = self._lut.to(device)
''')
sub('''        if self.n_om:
            print0(f"output memory: orders {list(self.om_orders)}, rows {list(self.om_rows)} x {d_} "
''', '''        if self.fp8:
            print0(f"hostmem fp8h: e4m3 tables, value = code x 2**{self.fp8_exp} (|code| <= {HOSTMEM_FP8_LIMIT:g}), gathers read "
                   f"{'the codes (uint8 to the device, decoded there)' if self.fp8_h2d else 'their bf16 values'}, "
                   f"rows {r_:,} prime {self.prime:,}, reserve {HOSTMEM_RESERVE_SECONDS:.0f} s")
        if self.n_om:
            print0(f"output memory: orders {list(self.om_orders)}, rows {list(self.om_rows)} x {d_} "
''')
# gather: the codes instead of the bf16 rows (FP8_H2D)
sub('''        torch.index_select(self._shadow, 0, keys, out=self._host_rows)
''', '''        if self.fp8_h2d:   # (fp8h)
            torch.index_select(self._mirror, 0, keys, out=self._codes)
        else:
            torch.index_select(self._shadow, 0, keys, out=self._host_rows)
''')
sub('''        with spd2_side_ctx(self.mem.device, SPD2_H2D == "stream"):   # (spd2) R119_SPD2_H2D
            self.mem.copy_(self._host_rows.view(self.mem.shape), non_blocking=SPD2_H2D_NB)
''', '''        with spd2_side_ctx(self.mem.device, SPD2_H2D == "stream"):   # (spd2) R119_SPD2_H2D
            if self.fp8_h2d:   # (fp8h) uint8 codes to the device, decoded into the leaf by the same table
                codes_dev = self._codes_dev[j % 2]
                codes_dev.copy_(self._codes.view(codes_dev.shape), non_blocking=SPD2_H2D_NB)
                fn = (_compiled("fp8h_decode", hostmem_fp8_decode) if codes_dev.device.type == "neuron"
                      else hostmem_fp8_decode)
                self.mem.copy_(fn(codes_dev, self._lut_dev))
            else:
                self.mem.copy_(self._host_rows.view(self.mem.shape), non_blocking=SPD2_H2D_NB)
''')
# report: saturated codes
sub('''        if st["hits"] is not None:   # (95) mean count hit rate per order on this rank since the last report
''', '''        if st.get("fp8_sat") is not None:   # (fp8h) master values beyond the fp8 range (clamped in the codes)
            line += f" | fp8 saturated {st['fp8_sat'] / jobs:.1f}/update"
        if st["hits"] is not None:   # (95) mean count hit rate per order on this rank since the last report
''')
# export: the codes as float8_e4m3fn parameters
sub('''        try:
            tables = {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone()
''', '''        try:
            if self.fp8:   # (fp8h) the codes the gathers' values decode from, as float8_e4m3fn [rows, d] parameters
                return {f"hostmem.{k}.weight": self._mirror[k * self.rows:(k + 1) * self.rows].view(torch.float8_e4m3fn).clone()
                        for k in range(self.n_hashed)}
            tables = {f"hostmem.{k}.weight": self._shadow[k * self.rows:(k + 1) * self.rows].clone()
''')
sub('''        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = self.count = None
''', '''        self._state = self._shadow = self._grads = self._offsets = self._keys = self._pos = self.count = None
        self._mirror = None   # (fp8h)
''')
# owner refresh
sub('''    # -- update thread ----------------------------------------------------------
    def _run(self) -> None:
''', '''    @torch.no_grad()
    def _fp8_refresh(self, rows: torch.Tensor, w: torch.Tensor, n: int) -> None:
        """(fp8h) Owner refresh of n updated hashed rows from their fp32 masters w: the fp8 codes of w * 2**-E, clamped to
        +-HOSTMEM_FP8_LIMIT, into the mirror and (unless the gathers read the codes) their bf16 values into the shadow."""
        src, codes = self._f8tmp[:n], self._f8codes[:n]
        if self.fp8_exp:
            torch.mul(w, 2.0 ** -self.fp8_exp, out=src)
        else:
            src.copy_(w)
        sat = int((src.abs() > HOSTMEM_FP8_LIMIT).sum())
        if sat:
            self._stats["fp8_sat"] = self._stats.get("fp8_sat", 0) + sat
        src.clamp_(-HOSTMEM_FP8_LIMIT, HOSTMEM_FP8_LIMIT)
        codes.view(torch.float8_e4m3fn).copy_(src)
        self._mirror.index_copy_(0, rows, codes)
        if self._shadow is not None:
            bf = self._bf[:n]
            torch.index_select(self._lut, 0, codes.view(-1).to(torch.int32), out=bf.view(-1))
            self._shadow.index_copy_(0, rows, bf)

    # -- update thread ----------------------------------------------------------
    def _run(self) -> None:
''')
sub('''            state.index_copy_(0, rows, packed)
            self._bf[:n].copy_(w)
            self._shadow.index_copy_(0, rows, self._bf[:n])
''', '''            state.index_copy_(0, rows, packed)
            if self.fp8:   # (fp8h)
                self._fp8_refresh(rows, w, n)
            else:
                self._bf[:n].copy_(w)
                self._shadow.index_copy_(0, rows, self._bf[:n])
''')

# ---------------------------------------------------------------------------------------------------------- GPT (scoring)
sub('''            [HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(
                rows, config.hostmem_dim, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for rows in [config.hostmem_rows] * (config.hostmem_heads - n_count) + [COUNT_KEYS] * n_count]
            if not HOSTMEM_EXTERNAL else [])
''', '''            [HostEmbedding(rows, config.hostmem_dim, _weight=torch.zeros(
                rows, config.hostmem_dim, dtype=torch.float8_e4m3fn if getattr(config, "hostmem_table_fp8", False)
                else torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))
             for rows in [config.hostmem_rows] * (config.hostmem_heads - n_count) + [COUNT_KEYS] * n_count]
            if not HOSTMEM_EXTERNAL else [])
        # (fp8h) the scoring decode table of fp8 tables (a CPU constant from the config, not a buffer: nothing stored)
        self._fp8_lut = None
        if getattr(config, "hostmem_table_fp8", False):
            if n_count or config.om_orders:
                raise ValueError("(fp8h) the fp8 tables cover the hashed heads only")
            self._fp8_lut = hostmem_fp8_lut(config.hostmem_fp8_exp)
''')
sub('''        parts = [table(rows[k]) for k, table in enumerate(self.hostmem[:rows.shape[0]])]
''', '''        if self._fp8_lut is not None:   # (fp8h) the looked-up codes decoded by the table the training gathers used
            parts = [hostmem_fp8_decode(table.weight.index_select(0, rows[k].reshape(-1)).view(torch.uint8),
                                        self._fp8_lut).view(*rows[k].shape, -1)
                     for k, table in enumerate(self.hostmem[:rows.shape[0]])]
        else:
            parts = [table(rows[k]) for k, table in enumerate(self.hostmem[:rows.shape[0]])]
''')
# ---------------------------------------------------------------------------------------------------------- saved config
sub('''def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None = None) -> None:
''', '''def _fp8h_config_dict(config) -> dict:
    """(fp8h) asdict(config) without the fp8 fields while they are off: the default run logs and saves lanes4's config."""
    out = asdict(config)
    if not out.get("hostmem_table_fp8"):
        out.pop("hostmem_table_fp8", None)
        out.pop("hostmem_fp8_exp", None)
    return out


def save_checkpoint(path: Path, model: GPT, meta: dict, extra_state: dict | None = None) -> None:
''')
sub('''            "model_config": asdict(model.config),
''', '''            "model_config": _fp8h_config_dict(model.config),
''')
sub('''    print0(f"model_config={asdict(config)}")
''', '''    print0(f"model_config={_fp8h_config_dict(config)}")
''')

open(DST, "w").write(s)
py_compile.compile(DST, doraise=True)
print(DST, hashlib.sha256(s.encode()).hexdigest())
