"""119 xolt3: the full output-side table stack on train_xolt2h.py (87eba35f = xolt2 on hm8), behind R119_XOLT_V3=1.
Default off (R119_XOLT_V3 unset): every changed line is skipped and the run is train_xolt2h's (the GPTConfig field
xolt_tables = () is omitted from the saved / logged config). Writes train_xolt3h.py.

Tables (independent switches; all zero-init, gradient-trained, SUMMED into the raw logits before the softcap):
  prev   R119_XOLT_PREV=1      row = token t (the input token: xolt2's table)                       32768 rows
  skip   R119_XOLT_SKIP=2,3,4  row = token t-(d-1) for skip d (t-1, t-2, t-3: the target's t-2..t-4)  32768 rows each
                               (positions t < d-1 have no key)
  ctx    R119_XOLT_CTX=<n>     row = the selected exact order-2 context (token t-1, token t): the n most frequent order-2
                               contexts of the first R119_XOLT_CTX_FREEZE updates' batches (all ranks, counted in-run on
                               permitted shards), frozen then; unselected contexts have no key. The sorted key list is
                               count-derived STORED DATA (int32, 4 n bytes, saved as the buffer xolt_ctx_keys).
All tables live in ONE vocab-parallel stack on every rank (this rank's 512 columns of every table's rows):
  fp32 masters [R_tot + 128, 512] (row R_tot = "no key": zero, step 0; rows above: the scatter's duplicate scratch).
  (A) olt_fetch_sum_rows at the top of the update: fp8(sum over tables of the rows) per position, ONE all_to_all of one
      table's volume into xolt2's 512 MiB rbuf; (B)/(C) xolt2's add / take kernels unchanged; (D) olt_exchange_scatter_apply
      after the optimizer step: one exchange, then each table's duplicate-merged rows added STRAIGHT INTO THE MASTERS
      scaled by the per-row step (gathered in-kernel by row id): no gradient blocks, no apply pass.
  R119_XOLT_FETCH=fp32 (default: gather from the masters, no bf16 copy) | bf16 (a bf16 fetch copy, refreshed per update).
Per-row step (row SGD, xolt2's rule per table, own hit counts): s_r = lr_kind * lrm / (n0 + max(C_r, hits_r)),
  C_r = min(C_r + hits_r, HCAP_kind); the step vector is precomputed on the host.
Host path (the xolt2 +210 ms fix): everything host-side for update u+1 -- key ids of every table from the loader's CPU
  batch, ctx selection, global counts (gloo all-reduce), per-row steps, and the two H2D copies -- runs in stage() right
  after the next batch is fetched, where the training loop already blocks on its own H2D and synchronize. Inside an
  update the XOLT path only queues kernels (no D2H, no H2D, no host wait).
Kernels: taskmix/xolt3_k_fetch.py + xolt3_k_scatter.py (the kernel agents' files) when both exist, else the draft
  taskmix/xolt3_kernel_src.py; ctx selection: taskmix/xolt3_ctx.py when it exists, else the stub below (same interface).
Usage: python3 patch_xolt3.py [SRC] [DST]"""
import hashlib
import os
import py_compile
import sys

DIR = "/mnt/frontier-data/autodata-analysis/taskmix"
SRC = sys.argv[1] if len(sys.argv) > 1 else f"{DIR}/train_xolt2h.py"
DST = sys.argv[2] if len(sys.argv) > 2 else f"{DIR}/train_xolt3h.py"
s = open(SRC).read()
if len(sys.argv) <= 1:
    assert hashlib.sha256(s.encode()).hexdigest().startswith("87eba35f"), "base is not train_xolt2h.py 87eba35f"


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


# ---------------------------------------------------------------------------------------------------- kernel sources
KF, KS = f"{DIR}/xolt3_k_fetch.py", f"{DIR}/xolt3_k_scatter.py"
import re as _re


def _sections(text, kind):
    """the agents' embedding protocols. fetch: the lines between "# <<< xolt3-<name>-<kind>" and "# >>> xolt3-<name>-<kind>"
    (kind nki | torch); scatter: "# >>> xolt3 kernels ... / if True:" .. "# <<< xolt3 kernels" (nki) and
    "# >>> xolt3 host" .. "# <<< xolt3 host" (torch / host)."""
    out = "".join(m.group(2) for m in _re.finditer(r"# <<< (xolt3-[\w-]+)-" + kind + r"\n(.*?)# >>> \1-" + kind,
                                                  text, _re.S))
    tag = "kernels" if kind == "nki" else "host"
    for m in _re.finditer(r"# >>> xolt3 " + tag + r"[^\n]*\n(.*?)# <<< xolt3 " + tag, text, _re.S):
        body = m.group(1)
        if tag == "kernels" and body.startswith("if True:\n"):
            body = body[len("if True:\n"):]
        out += body
    return out


KTORCH = ""
if os.environ.get("XOLT3_KERNELS", "auto") != "draft" and os.path.exists(KF) and os.path.exists(KS):
    KERNELS, KTORCH = "", ""
    for f in (KF, KS):
        t = open(f).read()
        nk = _sections(t, "nki")
        KERNELS += (nk if nk else t) + "\n\n"
        KTORCH += _sections(t, "torch") + "\n\n"
    KSRC = "agents"
else:
    KERNELS = open(f"{DIR}/xolt3_kernel_src.py").read()
    KSRC = "draft"
for name in ("def olt_fetch_sum_rows(", "def olt_exchange_scatter_apply("):
    assert name in KERNELS, f"kernel source lacks {name}"
KERNELS_SHA = hashlib.sha256(KERNELS.encode()).hexdigest()[:16]

CTX_STUB = '''
# (xolt3) order-2 context selection (stub; same interface as taskmix/xolt3_ctx.py)
XOLT_CTX_V = 32768
XOLT_CTX_PAD = 2 ** 31 - 1      # unused key slots (sorted last; never equal to a key < 2**30)


def ctx_keys_of(ids: torch.Tensor) -> torch.Tensor:
    """int64 [B, T] order-2 keys x_{t-1} * 32768 + x_t (-1 at t = 0); causal (position t reads tokens t-1, t)."""
    ids = ids.long()
    out = torch.full_like(ids, -1)
    out[:, 1:] = ids[:, :-1] * XOLT_CTX_V + ids[:, 1:]
    return out


def ctx_rows(ids: torch.Tensor, keys_sorted: torch.Tensor) -> torch.Tensor:
    """int64 [B, T] row of each position's order-2 context in keys_sorted (int32 [n], ascending), -1 if not selected."""
    k = ctx_keys_of(ids)
    ks = keys_sorted.to(device="cpu", dtype=torch.int64)
    if ks.numel() == 0:
        return torch.full_like(k, -1)
    pos = torch.searchsorted(ks, k.clamp(min=0)).clamp(max=ks.numel() - 1)
    return torch.where((k >= 0) & (ks[pos] == k), pos, torch.full_like(pos, -1))


class CtxSelector:
    """In-run selection of the n most frequent order-2 contexts over the batches of the first freeze_update updates.
    Every rank observes its own batches; at maybe_freeze(freeze_update) (collective over the gloo group) each rank's
    top-2n local (key, count) candidates are gathered on rank 0, summed, ranked by (-count, key), the top n broadcast:
    identical sorted int32 keys on every rank (padded with XOLT_CTX_PAD when fewer exist)."""

    def __init__(self, n_rows: int, freeze_update: int, group=None):
        self.n, self.freeze_update, self.group = n_rows, freeze_update, group
        self.acc = []
        self.frozen = False
        self.keys = torch.full((n_rows,), XOLT_CTX_PAD, dtype=torch.int32)
        self.stats = {}

    def observe(self, ids_cpu: torch.Tensor) -> None:
        if not self.frozen:
            k = ctx_keys_of(ids_cpu).reshape(-1)
            self.acc.append(k[k >= 0].clone())

    def maybe_freeze(self, update: int) -> bool:
        if self.frozen or update < self.freeze_update:
            return False
        t0 = time.monotonic()
        allk = torch.cat(self.acc) if self.acc else torch.zeros(0, dtype=torch.int64)
        u, c = torch.unique(allk, return_counts=True)
        m = 2 * self.n
        order = torch.argsort(c, descending=True, stable=True)[:m]
        cand = torch.full((m,), -1, dtype=torch.int64)
        cnt = torch.zeros(m, dtype=torch.int64)
        cand[:order.numel()] = u[order]
        cnt[:order.numel()] = c[order]
        world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if world > 1:
            rank = dist.get_rank()
            gk = [torch.empty_like(cand) for _ in range(world)] if rank == 0 else None
            gc = [torch.empty_like(cnt) for _ in range(world)] if rank == 0 else None
            dist.gather(cand, gk, dst=0, group=self.group)
            dist.gather(cnt, gc, dst=0, group=self.group)
            if rank == 0:
                cand, cnt = torch.cat(gk), torch.cat(gc)
        keys = torch.full((self.n,), XOLT_CTX_PAD, dtype=torch.int32)
        if world == 1 or dist.get_rank() == 0:
            ok = cand >= 0
            uk, inv = torch.unique(cand[ok], return_inverse=True)
            tot = torch.zeros(uk.numel(), dtype=torch.int64).index_add_(0, inv, cnt[ok])
            # rank by (-count, key): sort by key first (unique gives ascending keys), then a stable sort on -count
            top = torch.argsort(-tot, stable=True)[:self.n]
            sel = torch.sort(uk[top]).values
            keys[:sel.numel()] = sel.to(torch.int32)
            self.stats = {"candidates": int(uk.numel()), "selected": int(sel.numel()),
                          "selected_hits": int(tot[top].sum()), "observed_positions_rank0": int(allk.numel())}
        if world > 1:
            dist.broadcast(keys, src=0, group=self.group)
        self.keys = keys
        self.frozen = True
        self.acc = []
        self.stats["freeze_s"] = round(time.monotonic() - t0, 2)
        return True

    def nbytes(self) -> int:
        return self.keys.numel() * self.keys.element_size()
'''
CF = f"{DIR}/xolt3_ctx.py"
CTX = open(CF).read() if os.path.exists(CF) and os.environ.get("XOLT3_CTX", "auto") != "stub" else CTX_STUB
# the train file already starts with `from __future__ import annotations`; a mid-file one is a SyntaxError
CTX = CTX.replace("from __future__ import annotations\n", "")
CSRC = "agents" if CTX is not CTX_STUB else "stub"
for name in ("def ctx_keys_of(", "def ctx_rows(", "class CtxSelector"):
    assert name in CTX, f"ctx source lacks {name}"

# ---------------------------------------------------------------------------------------------------------- switches
sub('''if XOLT and os.environ.get("R119_XOLT_SKIP"):
    raise ValueError("R119_XOLT_SKIP is not built in xolt2 (needs the gather-sum / multi-id scatter kernels, xolt2.md)")
''', '''if XOLT and os.environ.get("R119_XOLT_SKIP") and os.environ.get("R119_XOLT_V3", "0") != "1":
    raise ValueError("R119_XOLT_SKIP needs R119_XOLT_V3=1 (xolt3)")
''')
sub('''XOLT_ROWS = ((TOKENIZER_VOCAB_SIZE + 63) // 64) * 64 if XOLT else 0
''', '''XOLT_ROWS = ((TOKENIZER_VOCAB_SIZE + 63) // 64) * 64 if XOLT else 0
# (xolt3) R119_XOLT_V3=1 (with R119_XOLT=1): the multi-table stack (see patch_xolt3.py). Read only when on.
#   R119_XOLT_PREV=1            the previous-token table (xolt2's)
#   R119_XOLT_SKIP=2,3,4        skip tables: skip d keys position t by token t-(d-1)
#   R119_XOLT_CTX=0             rows of the count-selected exact order-2 context table (0 = none)
#   R119_XOLT_CTX_FREEZE=200    the context keys are selected from the batches of updates 0..FREEZE-1, then frozen
#   R119_XOLT_LR_SKIP=1, R119_XOLT_LR_CTX=1   step multipliers of the skip / ctx tables (prev: R119_XOLT_LR)
#   R119_XOLT_HCAP_SKIP / R119_XOLT_HCAP_CTX  hit caps of the skip / ctx tables (defaults R119_XOLT_HCAP / 128: the ctx
#                               rows see ~1.4-5 hits per update, where the row simulation found HCAP 128 best and safe)
#   R119_XOLT_FETCH=fp32|bf16   fetch source: the fp32 masters (no copy) | a bf16 copy (+2 B / row-column, one eager
#                               refresh per update); default bf16 under the interleaved acc=3 fetch (8 KiB fp32 wide rows
#                               are DMA-bound there: the fetch agent's 4-rank K5 2.02 vs 2.65 ms), else fp32
#   R119_XOLT_CLAMP_EVERY=100   clamp the masters to +-R119_XOLT_CLAMP every this many updates (0 = never)
XOLT3 = XOLT and os.environ.get("R119_XOLT_V3", "0") == "1"
XOLT_PREV = (os.environ.get("R119_XOLT_PREV", "1") == "1") if XOLT3 else True
XOLT_SKIP = tuple(int(v) for v in os.environ.get("R119_XOLT_SKIP", "").split(",") if v) if XOLT3 else ()
if any(d < 2 or d > 16 for d in XOLT_SKIP) or len(set(XOLT_SKIP)) != len(XOLT_SKIP):
    raise ValueError(f"R119_XOLT_SKIP={XOLT_SKIP} (distinct values 2..16)")
XOLT_CTX = int(os.environ.get("R119_XOLT_CTX", "0")) if XOLT3 else 0
XOLT_CTX_FREEZE = int(os.environ.get("R119_XOLT_CTX_FREEZE", "200"))
XOLT_LR_SKIP = float(os.environ.get("R119_XOLT_LR_SKIP", "1.0"))
XOLT_LR_CTX = float(os.environ.get("R119_XOLT_LR_CTX", "1.0"))
XOLT_HCAP_SKIP = float(os.environ.get("R119_XOLT_HCAP_SKIP", str(XOLT_HCAP)))
XOLT_HCAP_CTX = float(os.environ.get("R119_XOLT_HCAP_CTX", "128"))   # ctx rows: ~1-5 hits / update (row sim: 128 best)
XOLT_FETCH = os.environ.get("R119_XOLT_FETCH", "")   # "" = bf16 under the interleaved acc=3 fetch, else fp32
if XOLT_FETCH not in ("", "fp32", "bf16"):
    raise ValueError(f"R119_XOLT_FETCH={XOLT_FETCH!r} (fp32 or bf16)")
XOLT_CLAMP_EVERY = int(os.environ.get("R119_XOLT_CLAMP_EVERY", "100"))
#   R119_XOLT_LAYOUT=stacked|interleaved  row order of the stack: tables one after the other | the Kt token-keyed tables
#                               (prev, skips) interleaved per token (global row = Kt * token + slot), ctx rows after
#   R119_XOLT_SCATTER=legacy|planned  (D) kernel: the binding K-pass olt_exchange_scatter_apply | the scatter agent's
#                               one-pass olt_exchange_scatter_apply_planned with a host plan built in stage()
#   R119_XOLT_PLAN_TCAP=        static super-tile capacity of the planned kernel: "" = xolt3_capacity (always fits) |
#                               "span,plain" | "tight" = the first update's plan with a PROVISIONAL ctx selection (the
#                               top-n order-2 contexts of every rank's update-0 batch: the real key skew) x
#                               R119_XOLT_PLAN_MARGIN (1.2); an overflowing update falls back to the legacy kernel, which
#                               is pre-compiled at update 0 (startup allowance) with a zero step
#   R119_XOLT_FETCH_ACC=        fetch accumulation mode (the fetch agent's acc): "" = 3 (interleaved token tables, shifts
#                               from R119_XOLT_SKIP) under R119_XOLT_LAYOUT=interleaved with the prev table first, else -1
XOLT_LAYOUT = os.environ.get("R119_XOLT_LAYOUT", "stacked") if XOLT3 else ""
if XOLT3 and XOLT_LAYOUT not in ("stacked", "interleaved"):
    raise ValueError(f"R119_XOLT_LAYOUT={XOLT_LAYOUT!r} (stacked or interleaved)")
XOLT_SCATTER = os.environ.get("R119_XOLT_SCATTER", "legacy")
if XOLT_SCATTER not in ("legacy", "planned"):
    raise ValueError(f"R119_XOLT_SCATTER={XOLT_SCATTER!r} (legacy or planned)")
XOLT_PLAN_TCAP = os.environ.get("R119_XOLT_PLAN_TCAP", "")
XOLT_FETCH_ACC = os.environ.get("R119_XOLT_FETCH_ACC", "")
XOLT_PLAN_MARGIN = float(os.environ.get("R119_XOLT_PLAN_MARGIN", "1.2"))   # tight capacity = estimated used x margin
XOLT_TABLES = ()
if XOLT3:
    XOLT_TABLES = ((("prev", 1, XOLT_ROWS),) if XOLT_PREV else ()) + tuple(("skip", d, XOLT_ROWS) for d in XOLT_SKIP) + \\
        ((("ctx", 2, XOLT_CTX),) if XOLT_CTX else ())
    if not XOLT_TABLES:
        raise ValueError("R119_XOLT_V3=1 with no table (PREV=0, no SKIP, CTX=0)")
    XOLT_ROWS = sum(t[2] for t in XOLT_TABLES)
''')

# ---------------------------------------------------------------------------------------------------------- config
sub('''    # (xolt2) rows of the exact previous-token output logit table (0 = none: omitted from the saved config)
    xolt_rows: int = 0
''', '''    # (xolt2) rows of the exact previous-token output logit table (0 = none: omitted from the saved config)
    xolt_rows: int = 0
    # (xolt3) the stacked tables ((kind, arg, rows), ...) in row order (() = xolt2's single table: omitted when empty)
    xolt_tables: tuple = ()
    # (xolt3) row layout of the stack: "stacked" | "interleaved" ("" = xolt2: omitted when empty)
    xolt_layout: str = ""
''')
sub('''        xolt_rows=XOLT_ROWS,
    )
''', '''        xolt_rows=XOLT_ROWS,
        xolt_tables=XOLT_TABLES,
        xolt_layout=XOLT_LAYOUT,
    )
''')
sub('''    if not out.get("xolt_rows"):   # (xolt2) off: fp8n's config exactly
        out.pop("xolt_rows", None)
''', '''    if not out.get("xolt_rows"):   # (xolt2) off: fp8n's config exactly
        out.pop("xolt_rows", None)
    if not out.get("xolt_tables"):   # (xolt3) off: xolt2h's config exactly
        out.pop("xolt_tables", None)
    if not out.get("xolt_layout"):
        out.pop("xolt_layout", None)
''')

# ------------------------------------------------------------------------------------------------ kernels (embedded)
V4_END = '''

def xolt_fp8_round(t: torch.Tensor) -> torch.Tensor:'''
sub(V4_END, '''
    # (xolt3) kernel source: ''' + KSRC + ''' (sha256 ''' + KERNELS_SHA + ''')
''' + KERNELS + V4_END)

# ------------------------------------------------------------------------------------------------ the xolt3 trainer
XOLT3_BLOCK = CTX + "\n\n# (xolt3) the kernel agents' torch / host references\nimport numpy as np  # noqa: E402\n" + KTORCH + '''

def xolt3_offsets(tables) -> list:
    """(xolt3) first row of every table in the stack."""
    offs, o = [], 0
    for _kind, _arg, rows in tables:
        offs.append(o)
        o += rows
    return offs


# (xolt3) the planned scatter kernel's plan tensors, in its argument order between rbuf and seed
XOLT3_PLAN_KEYS = ("spent", "pent", "ptgt", "pstep", "pkeep")


def xolt3_layout(tables, layout: str = "stacked") -> list:
    """(xolt3) per table (base, stride, phase): global row of its row r = base + stride * r + phase. stacked: the tables
    one after the other (stride 1). interleaved: the Kt token-keyed tables (prev, skip; all of the same row count)
    interleaved per token (base 0, stride Kt, phase = slot), then the ctx table (stride 1)."""
    if layout != "interleaved":
        return [(off, 1, 0) for off in xolt3_offsets(tables)]
    tok = [i for i, t in enumerate(tables) if t[0] in ("prev", "skip")]
    if len({tables[i][2] for i in tok}) > 1:
        raise ValueError("(xolt3) interleaved layout: the token tables must have equal row counts")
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
    """(xolt3) [K, ...] table-local rows (-1 = no key) -> global rows of the stack (no key -> `none`)."""
    out = []
    for k, (base, stride, phase) in enumerate(xolt3_layout(tables, layout)):
        r = rows[k]
        out.append(torch.where(r >= 0, base + stride * r + phase, torch.full_like(r, none)))
    return torch.stack(out)


def xolt3_rows(ids: torch.Tensor, tables, ctx_keys) -> torch.Tensor:
    """(xolt3) int64 [K, B, T] table-local row of every position for every table (-1: no key). Causal and stateless:
    position t reads tokens <= t of its own row only. ids [B, T] (any device; computed on the CPU)."""
    x = ids.detach().to("cpu", torch.int64)
    out = []
    for kind, arg, _rows in tables:
        if kind == "prev":
            r = x.clone()
        elif kind == "skip":
            sh = arg - 1
            r = torch.full_like(x, -1)
            if sh < x.shape[1]:
                r[:, sh:] = x[:, :x.shape[1] - sh]
        elif kind == "ctx":
            r = ctx_rows(x, ctx_keys) if ctx_keys is not None else torch.full_like(x, -1)
        else:
            raise ValueError(f"xolt3 table kind {kind!r}")
        out.append(r)
    return torch.stack(out)


class XoltHostTable(nn.Module):
    """(xolt3) The scoring model's table stack, HOST-resident: weight [R_tot + 1, V] bf16 (trained parameters; the last
    row is the zero "no key" row; load_for_eval adopts the memory-mapped checkpoint tensor, so the 64 scoring ranks
    share the page cache) and keys int32 [n] (the ctx index: stored data). `.to(device)` leaves both in place (as
    NgramStore): no copy, no dtype change."""

    def __init__(self, rows: int, vocab: int, ctx_n: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(rows + 1, vocab, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE),
                                   requires_grad=False)
        if ctx_n:
            self.register_buffer("keys", torch.full((ctx_n,), 2 ** 31 - 1, dtype=torch.int32,
                                                    device=_HOSTMEM_BUILD_DEVICE), persistent=True)
        else:
            self.keys = None

    def _apply(self, fn, recurse=True):
        return self


def xolt3_add_rows(logits: torch.Tensor, idx: torch.Tensor, host: "XoltHostTable", tables, layout: str = "stacked"
                   ) -> torch.Tensor:
    """(xolt3) scoring: logits [B, T, V] + sum over tables of weight[off_k + row_k(t)] (no key: the zero last row).
    Per batch row: one host index_select of the K x T bf16 rows (page cache), one H2D, the fp32 sum over tables on
    logits' device (measured on the host: gather ~70 ms for K = 5, T = 1024; the bf16 -> fp32 sum is cheap there)."""
    rows = xolt3_rows(idx, tables, host.keys)                              # [K, B, T] (CPU)
    W = host.weight
    zero = W.shape[0] - 1
    ids = xolt3_global(rows, tables, layout, zero)                         # [K, B, T]
    K, B, T = ids.shape
    if torch.is_grad_enabled():
        add = torch.stack([W[ids[:, b].reshape(-1)].to(logits.device).view(K, T, -1).float().sum(0) for b in range(B)])
        return logits + add.to(logits.dtype)
    for b in range(B):
        g = W.index_select(0, ids[:, b].reshape(-1)).to(logits.device)
        logits[b] += g.view(K, T, -1).float().sum(0).to(logits.dtype)
    return logits


class XOLT3Trainer:
    """(xolt3) Training side of the table stack: this rank's column block [R_tot + 128, V/W] of every table (fp32
    masters, scratch rows above R_tot), the host-side hit counts / steps of every row, xolt2's rbuf exchange.
    stage(cpu_ids, lrm) prepares update u+1 on the host and copies its ids and steps to the device (called where the
    loop fetches the next batch); prefetch() at the top of the update only launches the fetch-sum kernel; _HeadCEXolt
    (xolt2's, unchanged) adds the rows and takes the logit gradients; finish() after the optimizer step only launches
    the exchange + scatter-apply kernel (and the bf16 copy / periodic clamp). Torch path (CPU / one device rank): the
    same numerics with torch collectives (gloo: emulated)."""

    def __init__(self, tables, vocab: int, device: torch.device, positions: int):
        world, rank = _dp_world_rank()
        if vocab % world:
            raise ValueError(f"XOLT: vocabulary {vocab} not divisible by the world size {world}")
        self.tables = tuple(tables)
        self.K = len(self.tables)
        self.layout = XOLT_LAYOUT or "stacked"
        self.lay = xolt3_layout(self.tables, self.layout)
        tok = [t for t in self.tables if t[0] in ("prev", "skip")]
        self.shifts = tuple(0 if t[0] == "prev" else t[1] - 1 for t in tok)
        if XOLT_FETCH_ACC:
            self.fetch_acc = int(XOLT_FETCH_ACC)
        else:
            self.fetch_acc = 3 if (self.layout == "interleaved" and self.tables[0][0] == "prev" and len(tok) >= 2) else -1
        self.rows = sum(t[2] for t in self.tables)            # R_tot; row R_tot = no key
        self.world, self.rank, self.vocab = world, rank, vocab
        self.cols = vocab // world
        self.positions = positions
        self.seq_len = SEQ_LEN
        self.device = device
        self.neuron = device.type == "neuron"
        self.v4 = bool(XOLT_V4 and world > 1 and self.neuron and _NKI_AVAILABLE)
        if self.neuron and world > 1 and not self.v4:
            raise RuntimeError("XOLT on several device ranks needs the v4 NKI exchange")
        if self.v4 and (positions % XOLT_CHUNKS or (positions // XOLT_CHUNKS) % 256 or self.cols % 128):
            raise ValueError(f"XOLT v4: {positions} positions / {XOLT_CHUNKS} chunks / {self.cols} columns do not tile")
        self.fp8 = self.v4 or XOLT_FP8
        self.gscale = XOLT_GSCALE_PER_POS * positions if self.fp8 else 1.0
        p = 128
        self.master = torch.zeros((self.rows + p, self.cols), dtype=torch.float32, device=device)
        self.fetch_src = XOLT_FETCH or ("bf16" if self.fetch_acc == 3 else "fp32")
        self.copy = (torch.zeros((self.rows + p, self.cols), dtype=torch.bfloat16, device=device)
                     if self.fetch_src == "bf16" else None)
        self.src = self.master if self.copy is None else self.copy
        self.step_dev = torch.zeros((self.rows + p, 1), dtype=torch.float32, device=device)
        self.ids_dev = torch.full((self.K, positions), self.rows, dtype=torch.int32, device=device)
        self.hits = torch.zeros((self.rows,), dtype=torch.float64)
        kinds = [t[0] for t in self.tables]
        self.lr_rows = torch.zeros(self.rows, dtype=torch.float64)
        self.cap_rows = torch.zeros(self.rows, dtype=torch.float64)
        caps = [XOLT_HCAP_SKIP if t[0] == "skip" else XOLT_HCAP_CTX if t[0] == "ctx" else XOLT_HCAP for t in self.tables]
        for t, cap, (base, stride, phase) in zip(self.tables, caps, self.lay):
            gi = base + stride * torch.arange(t[2]) + phase
            self.lr_rows[gi] = XOLT_LR * (XOLT_LR_SKIP if t[0] == "skip" else XOLT_LR_CTX if t[0] == "ctx" else 1.0)
            self.cap_rows[gi] = cap if cap > 0 else float("inf")
        self.group = (dist.new_group(backend="gloo", timeout=timedelta(seconds=HOSTMEM_TIMEOUT_SECONDS))
                      if world > 1 else None)
        self.ctx = None
        if "ctx" in kinds:
            n = [t[2] for t in self.tables if t[0] == "ctx"][0]
            self.ctx = CtxSelector(n, XOLT_CTX_FREEZE, self.group)
        self.cur_ids = None          # this update's global ids [K, N] (host), set by stage()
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
        if self.v4:
            self.rbuf = torch.empty((positions * world, self.cols // 2), dtype=torch.bfloat16, device=device)
            self.ids_g = torch.empty((world * self.K, positions), dtype=torch.int32, device=device)
            self.pos_all = torch.arange(positions, dtype=torch.int32).reshape(XOLT_CHUNKS, -1).to(device)
        # (planned scatter) the host plan's static shapes (xolt3_capacity / R119_XOLT_PLAN_TCAP) and device buffers
        self.planned = XOLT_SCATTER == "planned"
        self.plan = None
        self.pdev = {}
        if self.planned:
            if "xolt3_plan" not in globals():
                raise RuntimeError("R119_XOLT_SCATTER=planned needs the scatter agent's xolt3_plan (xolt3_k_scatter.py)")
            self.p_S, self.p_tb = 8, 8
            # static capacity (the scatter agent's xolt3_capacity; a scalar or a (span, plain) pair); the device buffers
            # are allocated from the first plan's arrays (static shapes for a fixed capacity)
            self.p_full = tuple(xolt3_capacity(world, positions, self.K, self.rows, self.p_S, self.p_tb, 1))
            if XOLT_PLAN_TCAP == "tight":
                self.p_tc = None                                   # set from the first update's (proxy) plan
            elif XOLT_PLAN_TCAP:
                self.p_tc = tuple(int(v) for v in XOLT_PLAN_TCAP.split(","))
            else:
                self.p_tc = self.p_full
            self.plan_ok = False
            self.plan_overflows = 0
            self.p_planner = xolt3_plan_native if "xolt3_plan_native" in globals() else xolt3_plan
            self.pdev = {"seed": torch.zeros((2, 1), dtype=torch.int32, device=device)}

    def _tight_capacity(self):
        """(planned, "tight") the super-tile capacity from this update's global ids with the ctx table's ids replaced by a
        PROVISIONAL selection: every rank's tokens (recovered from the prev table's ids), the top-n order-2 contexts of
        this batch, their rows; planned at the always-fitting bound, x R119_XOLT_PLAN_MARGIN, multiples of tb. The top
        contexts (which skew the blocks) are the same as the frozen selection's. Identical on every rank."""
        ids = self.ids_g_host.clone().reshape(self.world, self.K, -1)
        kinds = [t[0] for t in self.tables]
        if "ctx" in kinds and "prev" in kinds:
            kp, kc = kinds.index("prev"), kinds.index("ctx")
            base, stride, phase = self.lay[kp]
            tok = ((ids[:, kp].long() - base - phase) // stride).reshape(-1, self.seq_len)      # [W*B, T]
            keys = ctx_keys_of(tok).reshape(-1)
            u, c = torch.unique(keys[keys >= 0], return_counts=True)
            n = self.tables[kc][2]
            sel = torch.sort(u[torch.argsort(-c, stable=True)[:n]]).values.to(torch.int32)
            rows = ctx_rows(tok, sel).reshape(self.world, -1)
            cb = self.lay[kc][0]
            ids[:, kc] = torch.where(rows >= 0, rows + cb, torch.full_like(rows, self.rows)).to(torch.int32)
        pp = self.p_planner(ids.reshape(self.world * self.K, -1), ntab=self.K, R_tot=self.rows, chunks=XOLT_CHUNKS,
                            S=self.p_S, tb=self.p_tb, split=1, oob=0, tcap=self.p_full)
        used = pp["meta"]["used"]
        tb = self.p_tb
        cap = tuple(min(full, max(tb, -(-int(max(u) * XOLT_PLAN_MARGIN) // tb) * tb)) for u, full in zip(used, self.p_full))
        if self.rank == 0:
            print(f"xolt3: planned scatter capacity tight {cap} (provisional-ctx plan used {used} x {XOLT_PLAN_MARGIN}, "
                  f"full {self.p_full})", flush=True)
        return cap

    @torch.no_grad()
    def refresh_copy(self) -> None:
        """the bf16 fetch copy := the masters (finish() does this every update; also after a direct master write)."""
        if self.copy is not None:
            self.copy[:self.rows].copy_(self.master[:self.rows])

    def nbytes(self) -> int:
        ts = [self.master, self.step_dev, self.ids_dev] + ([self.copy] if self.copy is not None else []) + \\
            ([self.rbuf, self.ids_g] if self.v4 else []) + list(self.pdev.values())
        return sum(t.numel() * t.element_size() for t in ts)

    # -- host side -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def stage(self, ids_cpu, lrm: float = 1.0) -> None:
        """Host work of the NEXT update (ranks aligned: called on every rank after the same next(train_loader)):
        its key ids per table, the ctx selection (collective at update CTX_FREEZE), the global hit counts (gloo
        all-reduce), every row's step, and the H2D copies of the ids [K, N] and the step vector."""
        x = torch.as_tensor(ids_cpu).detach().to("cpu", torch.int64).clone()     # a copy: the loader reuses buffers
        self.seq_len = x.shape[-1]
        if self.ctx is not None and not self.ctx.frozen:
            self.ctx.observe(x)
            self.ctx.maybe_freeze(self.stage_count)
            if self.ctx.frozen and self.rank == 0:
                info = getattr(self.ctx, "info", None) or getattr(self.ctx, "stats", {})
                print(f"xolt3: ctx keys frozen at update {self.stage_count}: {json.dumps(info, default=str)}", flush=True)
        keys = self.ctx.keys if (self.ctx is not None and self.ctx.frozen) else None
        local = xolt3_rows(x, self.tables, keys)                                     # [K, B, T]
        glob = xolt3_global(local, self.tables, self.layout, self.rows).reshape(self.K, -1)  # [K, N] global ids
        if self.planned:
            # every rank's global ids of every table (this rank's [K, N] int32 all-gathered over gloo: 64 KB per table
            # per rank; deriving them from gathered tokens on every rank costs ~0.1-0.2 s of host time instead), the
            # exact global counts and the scatter plan (identical on every rank), overlapping the device tail
            g32 = glob.to(torch.int32).contiguous()
            if self.world > 1:
                parts = [torch.empty_like(g32) for _ in range(self.world)]
                dist.all_gather(parts, g32, group=self.group)
            else:
                parts = [g32]
            self.ids_g_host = torch.cat(parts)                                       # [W*K, N]: row j*K + k
            counts = torch.bincount(self.ids_g_host.reshape(-1).long(), minlength=self.rows + 128).to(torch.float32)
            t_plan = time.monotonic()
            if self.p_tc is None:   # "tight": capacity from the first update's plan with a provisional ctx selection
                self.p_tc = self._tight_capacity()
            try:
                self.plan = self.p_planner(self.ids_g_host, ntab=self.K, R_tot=self.rows, chunks=XOLT_CHUNKS,
                                           S=self.p_S, tb=self.p_tb, split=1, oob=0, tcap=self.p_tc)
                self.plan_ok = True
            except XoltPlanOverflow:
                self.plan_ok = False
                self.plan_overflows += 1
                if self.plan_overflows <= 3 and self.rank == 0:
                    print(f"xolt3: plan overflow at stage {self.stage_count} (capacity {self.p_tc}): legacy scatter",
                          flush=True)
            self.plan_s = time.monotonic() - t_plan
            if self.plan_ok and self.rank == 0 and (self.stage_count % 100 == 0 or
                                                    (self.ctx is not None and self.stage_count == XOLT_CTX_FREEZE)):
                print(f"xolt3: plan at stage {self.stage_count}: used {self.plan['meta'].get('used')} of capacity "
                      f"{self.p_tc}, {self.plan_s * 1e3:.0f} ms, overflows so far {self.plan_overflows}", flush=True)
        else:
            counts = torch.bincount(glob.reshape(-1), minlength=self.rows + 128).to(torch.float32)
            if self.world > 1:
                dist.all_reduce(counts, group=self.group)
        n = counts[:self.rows].double()
        lrm = float(lrm) if XOLT_LRM else 1.0
        c = self.hits
        c.mul_(XOLT_BETA).add_(n)
        c.copy_(torch.minimum(c, self.cap_rows))
        cd = torch.maximum(c, n)
        if XOLT_RULE == "ema":
            s_hit = self.lr_rows * lrm / (cd + XOLT_N0)
        elif XOLT_RULE == "sqrt":
            s_hit = self.lr_rows * lrm / (cd + XOLT_N0).sqrt()
        else:
            s_hit = self.lr_rows * lrm
        step = torch.zeros(self.rows + 128, 1, dtype=torch.float32)
        # the exchanged value per hit is q = dz * gscale / N (dz = (p - onehot(y)) * softcap'): master += -s_hit * dz
        step[:self.rows, 0] = (-s_hit * (self.positions / self.gscale)).to(torch.float32)
        self.ids_dev.copy_(glob.to(torch.int32))
        self.step_dev.copy_(step)
        if self.planned and self.plan_ok:
            for k in XOLT3_PLAN_KEYS:
                if k == "pstep":
                    continue
                v = torch.as_tensor(np.ascontiguousarray(np.asarray(self.plan[k])))
                if k not in self.pdev:
                    self.pdev[k] = torch.empty(v.shape, dtype=v.dtype, device=self.device)
                self.pdev[k].copy_(v)
            if self.v4:
                # pstep = step[ptgt] gathered on the device from the staged step vector (no host pass, no extra H2D);
                # ptgt rows >= R_tot are the zero-step scratch rows of step_dev [R_tot + 128, 1]
                tg = self.pdev["ptgt"]
                self.pdev["pstep"] = self.step_dev.reshape(-1).index_select(0, tg.reshape(-1).long()).reshape(tg.shape)
            else:
                self.pstep_host = xolt3_plan_step(np.asarray(self.plan["ptgt"]), step[:, 0].numpy(), self.rows)
        self.cur_ids = glob.to(torch.int32)
        self.counts = counts
        self.staged = True
        self.stage_count += 1

    def count(self, idx: torch.Tensor) -> None:
        """Fallback (compile-only, CPU tests): stage from the device ids when the loop did not."""
        if not self.staged:
            self.stage(idx.detach().to("cpu"))
        self.counted = idx

    def prefetch(self, idx: torch.Tensor) -> None:
        """Top of the update: v4 fetch-sum of this update's rows into rbuf (no host work: stage() ran already)."""
        self.count(idx)
        self.staged = False
        if not self.v4:
            return
        if "xolt3_fetch_sum" in globals():   # the fetch agent's wrapper (validates shapes, launches inside the dispatch)
            if self.fetch_acc == 3:
                xolt3_fetch_sum(self.rbuf, self.ids_g, self.src, self.ids_dev, XOLT_CHUNKS, XOLT_FENCE, acc=3,
                                shifts=self.shifts)
            else:
                xolt3_fetch_sum(self.rbuf, self.ids_g, self.src, self.ids_dev, XOLT_CHUNKS, XOLT_FENCE, acc=self.fetch_acc)
        else:
            with O4_collectives_dispatch():
                olt_fetch_sum_rows[2](self.rbuf, self.ids_g, self.src, self.ids_dev, XOLT_CHUNKS, self.K, 3, XOLT_FENCE, 1,
                                      4, 1)
        self.fetched = idx

    # -- torch path ------------------------------------------------------------------------------------------------
    def torch_rows(self, idx: torch.Tensor) -> torch.Tensor:
        ids = self.cur_ids.to(torch.long)                                       # [K, N] global
        if self.world == 1:
            self.ids_all = ids[None]
            rows = self.src[ids].float().sum(0)
        else:
            parts = [torch.empty_like(ids) for _ in range(self.world)]
            dist.all_gather(parts, ids)
            self.ids_all = torch.stack(parts)                                   # [W, K, N]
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
            recv = _xolt_all_to_all(q.reshape(-1, self.world, self.cols).permute(1, 0, 2))   # [W, N, D]
            self.recv = recv.reshape(-1, self.cols)
        self.pending = True

    # ---------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def finish(self, lrm: float = 1.0) -> None:
        """After the optimizer step: the v4 exchange + scatter straight into the masters (this update's steps were
        staged with its ids), then the bf16 fetch copy (R119_XOLT_FETCH=bf16) and the periodic clamp."""
        if not self.pending:
            return
        if self.v4 and self.planned and self.plan_ok:
            d = self.pdev
            with O4_collectives_dispatch():
                olt_exchange_scatter_apply_planned[2](self.master, self.rbuf, *[d[k] for k in XOLT3_PLAN_KEYS], d["seed"],
                                                      self.world, XOLT_CHUNKS, 1, self.p_tb, 0, 1, 0, 3, XOLT_FENCE, 1, 1,
                                                      0)
            if self.updates == 0:
                # pre-compile the legacy fallback inside the startup allowance: a zero step leaves the masters unchanged
                # (rbuf holds the received rows now; with step 0 the result is discarded either way)
                zero = torch.zeros_like(self.step_dev)
                with O4_collectives_dispatch():
                    olt_exchange_scatter_apply[2](self.master, self.rbuf, self.ids_g, zero, XOLT_CHUNKS, self.K, 3,
                                                  XOLT_FENCE, 1, 8)
                if self.rank == 0:
                    print("xolt3: legacy scatter fallback pre-compiled at update 0 (zero step)", flush=True)
        elif self.v4:
            with O4_collectives_dispatch():
                olt_exchange_scatter_apply[2](self.master, self.rbuf, self.ids_g, self.step_dev, XOLT_CHUNKS, self.K, 3,
                                              XOLT_FENCE, 1, 8)
        elif self.planned and self.plan_ok:
            # CPU emulation of the planned kernel's phase 2 on the received rows in rbuf's chunk layout
            src = torch.from_numpy(xolt3_src_rows(self.world, self.positions, XOLT_CHUNKS)).reshape(-1)
            recv_c = torch.empty_like(self.recv)
            recv_c[src] = self.recv                                            # row j*N + p -> its rbuf row
            m = self.master.numpy()
            xolt3_apply_plan_cpu(m, recv_c.numpy(), {k: (np.asarray(v) if hasattr(v, "shape") else v)
                                                      for k, v in self.plan.items()}, self.pstep_host)
            self.recv = None
        else:
            ids = self.ids_all.permute(1, 0, 2).reshape(self.K, -1).long()     # [K, W*N] in the recv row order
            for k in range(self.K):
                self.master.index_add_(0, ids[k], self.recv * self.step_dev[ids[k]])
            self.recv = None
        self.updates += 1
        if XOLT_CLAMP_EVERY and XOLT_CLAMP > 0 and self.updates % XOLT_CLAMP_EVERY == 0:
            self.master[:self.rows].clamp_(-XOLT_CLAMP, XOLT_CLAMP)
        if self.copy is not None:
            self.copy[:self.rows].copy_(self.master[:self.rows])
        self.pending = False

    def stats(self) -> str:
        """(xolt3) one log line: each table's range on rank 0's block, the ctx selection."""
        parts = []
        for (kind, arg, rows), (base, stride, phase) in zip(self.tables, self.lay):
            gi = base + stride * torch.arange(rows) + phase
            w = self.master.index_select(0, gi.to(self.master.device)).detach().float()
            h = self.hits[gi]
            parts.append(f"{kind}{arg if kind == 'skip' else ''} absmax {float(w.abs().max()):.3f} "
                         f"rms {float(w.square().mean().sqrt()):.4f} hit {int((h > 0).sum())}")
        ctx = "" if self.ctx is None else f" | ctx frozen {self.ctx.frozen}"
        return f"xolt3: updates {self.updates} | " + " | ".join(parts) + ctx

    @torch.no_grad()
    def export(self):
        """Collective: the scoring stack [R_tot, V] bf16 of the masters (every rank writes its column block into one
        shared file; rank 0 returns it memory-mapped, the others None) and the ctx keys (xolt_ctx_keys)."""
        import numpy as np
        if self.pending:
            raise RuntimeError("XOLT export with a gradient not yet applied")
        if self.ctx is not None:
            self.ctx_keys_export = self.ctx.keys.clone()
        block = self.master[:self.rows].cpu().to(torch.bfloat16)
        if self.world == 1:
            return torch.cat([block, torch.zeros(1, block.shape[1], dtype=block.dtype)])   # + the zero "no key" row
        root = Path(os.environ.get("HOSTMEM_SHM_ROOT", "/dev/shm"))
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"xolt3-{os.environ.get('MASTER_PORT', 'local')}.bf16"
        if self.rank == 0:
            with open(self.path, "wb") as f:
                f.truncate((self.rows + 1) * self.vocab * 2)          # the last row stays zero (no key)
        dist.barrier()
        table = np.memmap(self.path, dtype=np.int16, mode="r+", shape=(self.rows + 1, self.vocab))
        table[:, self.rank * self.cols:(self.rank + 1) * self.cols] = block.view(torch.int16).numpy()
        table.flush()
        del table
        dist.barrier()
        if self.rank != 0:
            return None
        return torch.from_file(str(self.path), shared=False, size=(self.rows + 1) * self.vocab,
                               dtype=torch.bfloat16).view(self.rows + 1, self.vocab)

    def close(self) -> None:
        if self.rank == 0 and self.path is not None:
            self.path.unlink(missing_ok=True)


'''
sub('''class GPT(nn.Module):
    compiled_tail = None
''', XOLT3_BLOCK + '''class GPT(nn.Module):
    compiled_tail = None
''')

# ------------------------------------------------------------------------------------------------------------- GPT
sub('''                            if config.xolt_rows and not XOLT_EXTERNAL else None)
''', '''                            if config.xolt_rows and not XOLT_EXTERNAL and not config.xolt_tables else None)
        # (xolt3) the stack: a host-resident module (weight + the ctx keys), never moved by .to(device)
        self.xolt_host = None
        if config.xolt_tables and not XOLT_EXTERNAL:
            self.xolt_weight = None
            ctx_n = [t[2] for t in config.xolt_tables if t[0] == "ctx"]
            self.xolt_host = XoltHostTable(config.xolt_rows, padded_vocab_size, ctx_n[0] if ctx_n else 0)
''')
sub('''            logits = xolt_add_rows(logits, idx, self.xolt_weight)
''', '''            if self.xolt_host is not None:   # (xolt3) the stack: rows summed on the host
                logits = xolt3_add_rows(logits, idx, self.xolt_host, self.config.xolt_tables,
                                        self.config.xolt_layout or "stacked")
            else:
                logits = xolt_add_rows(logits, idx, self.xolt_weight)
''')

sub('''        if self.xolt_weight is not None:
            # (xolt2) scoring model with the table''', '''        if self.xolt_weight is not None or self.xolt_host is not None:
            # (xolt2) scoring model with the table''')

# ------------------------------------------------------------------------------------------------------------ main
sub('''        xolt = XOLTrainer(config.xolt_rows, model.lm_head.weight.shape[0], device, args.device_batch_size * SEQ_LEN)
''', '''        if config.xolt_tables:   # (xolt3) the multi-table stack
            if NGRAM and any(t[0] == "ctx" for t in config.xolt_tables):
                # stored-data budget: the n-gram store table + the ctx keys + other buffers + prepare's margin
                need = NGRAM_BUCKETS * NG_WAYS * 8 + 4 * XOLT_CTX + (300 << 10) + NGRAM_SIZE_MARGIN
                if need > NGRAM_ALLOWANCE:
                    raise ValueError(f"(xolt3) n-gram store + {XOLT_CTX} ctx keys exceed the 1 GiB allowance "
                                     f"({need:,} B): lower R119_NGRAM_BUCKETS or R119_XOLT_CTX")
            xolt = XOLT3Trainer(config.xolt_tables, model.lm_head.weight.shape[0], device,
                                args.device_batch_size * SEQ_LEN)
        else:
            xolt = XOLTrainer(config.xolt_rows, model.lm_head.weight.shape[0], device, args.device_batch_size * SEQ_LEN)
''')
sub('''        reserve_seconds += XOLT_RESERVE_SECONDS   # (xolt2) the table export
''', '''        reserve_seconds += XOLT_RESERVE_SECONDS * getattr(xolt, "reserve_scale", 1.0)   # (xolt2) the table export
''')
sub('''        if step == 0:
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
''', '''        if step == 0:
            batches = [next(train_loader) for _ in range(grad_accum_steps)]
            if xolt is not None and hasattr(xolt, "stage"):   # (xolt3) host work of update 0
                xolt.stage(batches[0][2]["cpu"][0], lr_multiplier(0, 0.0))
''')
sub('''        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        synchronize(device)
        record_step_boundary(step)
''', '''        batches = [next(train_loader) for _ in range(grad_accum_steps)]
        if xolt is not None and hasattr(xolt, "stage"):
            # (xolt3) the next update's host work and H2D copies, here where the loop blocks on its own copies anyway
            xolt.stage(batches[0][2]["cpu"][0], lr_multiplier(step + 1, synced_progress))
        synchronize(device)
        record_step_boundary(step)
''')
sub('''            {**({} if hostmem is None else hostmem.export()), "xolt_weight": xolt_state})
''', '''            {**({} if hostmem is None else hostmem.export()),
             **({"xolt_weight": xolt_state} if not config.xolt_tables else {"xolt_host.weight": xolt_state}),
             **({} if getattr(xolt, "ctx_keys_export", None) is None else {"xolt_host.keys": xolt.ctx_keys_export})})
''')

s = s.replace('"""119 ', '"""119 ', 1)
# (xolt3) the n-gram finalize check also counts the ctx keys (the training GPT holds no xolt_host buffer)
sub('''        if ngram_stats["nonparam_bytes"] + NGRAM_SIZE_MARGIN > NGRAM_ALLOWANCE:''',
    '''        _x3_ctx_bytes = xolt.ctx.nbytes() if getattr(xolt, "ctx", None) is not None else 0   # (xolt3) stored keys
        ngram_stats["xolt_ctx_bytes"] = _x3_ctx_bytes
        if ngram_stats["nonparam_bytes"] + _x3_ctx_bytes + NGRAM_SIZE_MARGIN > NGRAM_ALLOWANCE:''')

open(DST, "w").write(s)
py_compile.compile(DST, doraise=True)
# the kernel module the device test imports: imports + the v4 block + the xolt3 kernels, byte for byte as embedded
v33 = open(f"{DIR}/train_v33.py").read()
a = v33.index("    # (v29) OLT v4 kernels: collectives only at the start and the end of the update\n")
b = v33.rindex("    # ----", a, v33.index("    # v4s: (C) with a per-position scale"))
V4 = v33[a:b]
assert V4 in s and KERNELS in s
mod = ('"""xolt3 device-test kernel module (generated by patch_xolt3.py): the v4 block + the xolt3 kernels, byte for byte as\n'
       'embedded in train_xolt3h.py. Never import train*.py from a device test."""\nimport contextlib\nimport os\n\n'
       'import nki\nimport nki.collectives as ncc\nimport nki.isa as nisa\nimport nki.language as nl\n'
       'from nki.collectives import ReplicaGroup\n\nif True:\n' + V4 + "\n" + KERNELS)
open(f"{DIR}/xolt3_kernels.py", "w").write(mod)
py_compile.compile(f"{DIR}/xolt3_kernels.py", doraise=True)
print(DST, hashlib.sha256(s.encode()).hexdigest(), "kernels", KSRC, KERNELS_SHA, "ctx", CSRC,
      "| xolt3_kernels.py", hashlib.sha256(mod.encode()).hexdigest()[:16])
