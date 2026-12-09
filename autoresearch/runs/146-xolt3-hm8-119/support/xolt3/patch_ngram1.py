"""119 ngram1 (2026-10-31): an output-side n-gram store under the 1 GiB stored-data allowance, built inside the timed run
from permitted shards (00000-06499) and mixed into the scoring logits with weights fitted inside the run. Applied to
train_lanes12.py (b5f4f60b); writes train_ngram1.py. R119_NGRAM unset (default): no worker, no store, no buffer, no
capture, so training and scoring are lanes12's (the checkpoint's model_config gains three default-valued ngram fields).
The new code (NGRAM_CODE) goes before class GPT; the switches after the package freeze anchor (with R119_DEPTH's block).
Usage: python3 patch_ngram1.py [SRC] [DST]"""
import hashlib
import py_compile
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "/mnt/frontier-data/autodata-analysis/taskmix/train_lanes12.py"
DST = sys.argv[2] if len(sys.argv) > 2 else "/mnt/frontier-data/autodata-analysis/taskmix/train_ngram1.py"
s = open(SRC).read()
if len(sys.argv) <= 1:
    assert hashlib.sha256(s.encode()).hexdigest().startswith("b5f4f60b"), "base is not train_lanes12.py b5f4f60b"


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


# ---------------------------------------------------------------------------------------------------- new code
NGRAM_CODE = '''\
# ---- (ngram1) output-side n-gram store: hashing, store build, lookup, mixture, fit (numpy + torch, CPU) ----
# Context of order L at position t = tokens t-L+1 .. t (the L tokens ending at t, inside one row / one document stream);
# it predicts token t+1. Positions t < L-1 of a row have no order-L context. The store is a bucketed hash table of
# NGRAM_BUCKETS x 8 uint64 entries (int64 buffer): bucket = high bits of the context hash, entry =
#   [63:32] tag (low 32 hash bits | 1, never 0) | [31:28] order index | [27:13] candidate token | [12:5] pcode | [4:0] nb
# pcode = round(16 * -log2(c / N)) (0..255): the candidate's share of the context's count; nb = min(31, floor(2 log2 N)):
# the context-count bucket. A context's candidates (top counts, at most NGRAM_TOPM) share one bucket. Empty entry = 0.
import numpy as _np  # noqa: E402  (numpy: the store's host-side hashing and lookups)

_NG_MIX = _np.uint64(0x9E3779B97F4A7C15)
_NG_C = _np.uint64(0xD6E8FEB86659FD93)
_NG_SEED = _np.uint64(0x1234567)
NG_WAYS = 8


def ngram_hashes(x, orders):
    """x: int array [R, T] (token ids). Returns {L: uint64 [R, T]} context hashes (position t = context ending at t)
    and {L: bool [R, T]} validity (t >= L-1). Incremental over L: one pass per context length up to max(orders)."""
    x = _np.asarray(x)
    if x.ndim == 1:
        x = x[None]
    r, t = x.shape
    xs = x.astype(_np.uint64) + _np.uint64(1)
    h = _np.full((r, t), _NG_SEED, dtype=_np.uint64)
    out, valid = {}, {}
    want = set(orders)
    sh = _np.zeros((r, t), dtype=_np.uint64)
    with _np.errstate(over="ignore"):
        for L in range(1, max(orders) + 1):
            sh[:, :L - 1] = 0
            sh[:, L - 1:] = xs[:, :t - L + 1]
            h ^= sh * _NG_C
            h *= _NG_MIX
            h ^= h >> _np.uint64(29)
            if L in want:
                out[L] = h.copy()
                v = _np.zeros((r, t), dtype=bool)
                v[:, L - 1:] = True
                valid[L] = v
    return out, valid


def ngram_bucket_tag(h, n_buckets: int):
    """bucket index (multiply-shift of the high 32 bits) and the nonzero 32-bit tag of context hashes h (uint64)."""
    with _np.errstate(over="ignore"):
        b = ((h >> _np.uint64(32)) * _np.uint64(n_buckets)) >> _np.uint64(32)
    tag = ((h >> _np.uint64(15)) & _np.uint64(0xFFFFFFFF)) | _np.uint64(1)
    return b.astype(_np.int64), tag


def ngram_pcode(c, n):
    return _np.clip(_np.round(-16.0 * _np.log2(_np.maximum(c, 1) / _np.maximum(n, 1))), 0, 255).astype(_np.uint64)


def ngram_nb(n):
    return _np.clip(_np.floor(2.0 * _np.log2(_np.maximum(n, 1))), 0, 31).astype(_np.uint64)


def ngram_build_table(n_buckets: int, orders, ctx_hash, oidx, token, count, ctx_total, priority):
    """Fill the bucketed table from candidate entries (numpy, one row per (context, candidate)).
    ctx_hash uint64 context hash, oidx order index, token candidate, count its count, ctx_total the context's N,
    priority (float, higher first; equal for a context's candidates so they stay together; ties by count).
    Each bucket keeps its NG_WAYS highest-priority entries. Returns (table int64 [n_buckets, NG_WAYS], stats)."""
    b, tag = ngram_bucket_tag(_np.asarray(ctx_hash, dtype=_np.uint64), n_buckets)
    entry = ((tag << _np.uint64(32)) | (_np.asarray(oidx, dtype=_np.uint64) << _np.uint64(28))
             | (_np.asarray(token, dtype=_np.uint64) << _np.uint64(13))
             | (ngram_pcode(count, ctx_total) << _np.uint64(5)) | ngram_nb(ctx_total))
    # order: bucket asc, priority desc, context hash (keeps a context's entries adjacent), count desc
    o = _np.lexsort((-_np.asarray(count, dtype=_np.float64), _np.asarray(ctx_hash, dtype=_np.uint64),
                     -_np.asarray(priority, dtype=_np.float64), b))
    b, entry = b[o], entry[o]
    first = _np.ones(b.shape[0], bool)
    first[1:] = b[1:] != b[:-1]
    starts = _np.flatnonzero(first)
    pos = _np.arange(b.shape[0]) - _np.repeat(starts, _np.diff(_np.append(starts, b.shape[0])))
    keep = pos < NG_WAYS
    table = _np.zeros((n_buckets, NG_WAYS), dtype=_np.uint64)
    table[b[keep], pos[keep]] = entry[keep]
    stats = {"entries_offered": int(b.shape[0]), "entries_kept": int(keep.sum()),
             "load": float(keep.sum() / (n_buckets * NG_WAYS))}
    return table.view(_np.int64), stats


def ngram_lookup(table, idx, orders, topm: int = NG_WAYS):
    """Causal per-position lookup of every order: idx int [B, T] -> dict of numpy arrays, each [B, T, nL, topm]
    (the matched entries first; a stored context has at most topm candidates):
    'match' bool, 'tok' int64, 'p' float64 (decoded c/N), and 'nb' int64 [B, T, nL] (bucket of the matched context).
    Position t reads only idx[:, t-L+1 .. t]."""
    tab = _np.asarray(table).view(_np.uint64)
    n_buckets = tab.shape[0]
    hs, valid = ngram_hashes(idx, orders)
    B, T = hs[orders[0]].shape
    nL = len(orders)
    match = _np.zeros((B, T, nL, NG_WAYS), bool)
    ent = _np.zeros((B, T, nL, NG_WAYS), _np.uint64)
    for li, L in enumerate(orders):
        b, tag = ngram_bucket_tag(hs[L], n_buckets)
        e = tab[b]                                            # [B, T, 8]
        m = ((e >> _np.uint64(32)) == tag[..., None]) & (((e >> _np.uint64(28)) & _np.uint64(15)) == _np.uint64(li))
        m &= valid[L][..., None]
        match[:, :, li] = m
        ent[:, :, li] = e
    if topm < NG_WAYS:   # matched entries first (stable), then keep topm of the 8 ways
        o = _np.argsort(~match, axis=-1, kind="stable")[..., :topm]
        match = _np.take_along_axis(match, o, -1)
        ent = _np.take_along_axis(ent, o, -1)
    tok = ((ent >> _np.uint64(13)) & _np.uint64(0x7FFF)).astype(_np.int64)
    p = _np.exp2(-((ent >> _np.uint64(5)) & _np.uint64(255)).astype(_np.float64) / 16.0) * match
    nbs = (ent & _np.uint64(31)).astype(_np.int64)
    nb = (nbs * match).max(-1)                                # a context's entries share nb (0 on a miss)
    return {"match": match, "tok": _np.where(match, tok, 0), "p": p, "nb": nb}


def ngram_chain(look, W):
    """Mixture coefficients from a lookup and the per-(order, nb) logits W [nL, 32] (torch, differentiable in W).
    Orders are applied from the shortest to the longest: q <- (1 - w m) q + w * p_hat, w = sigmoid(W[l, nb]) on a hit,
    m = the stored mass of the matched candidates. Returns A [B, T] (factor of p_model) and val [B, T, nL*8] (sparse
    probability added at tok), so q = A * p_model + scatter_add(val at tok)."""
    import torch as _t
    p = _t.as_tensor(look["p"], dtype=W.dtype)
    match = _t.as_tensor(look["match"])
    nb = _t.as_tensor(look["nb"])
    B, T, nL, K = p.shape
    hit = match.any(-1).to(W.dtype)
    ms = p.sum(-1)
    w = _t.sigmoid(W[_t.arange(nL).expand(B, T, nL), nb]) * hit          # [B, T, nL]
    f = 1 - w * ms                                                         # level factors
    # suffix products: candidates of order l are scaled by the factors of every longer order
    rev = _t.flip(_t.cumprod(_t.flip(f, [-1]), -1), [-1])                 # prod_{j>=l} f_j
    after = _t.cat([rev[..., 1:], _t.ones_like(rev[..., :1])], -1)         # prod_{j>l} f_j
    val = (w * after)[..., None] * p                                       # [B, T, nL, K]
    return rev[..., 0], val.reshape(B, T, nL * K)


def ngram_target_q(look, W, p_model_y, y):
    """q(y) = A p_model(y) + sum of val where tok == y (torch, differentiable in W)."""
    import torch as _t
    A, val = ngram_chain(look, W)
    tok = _t.as_tensor(look["tok"]).reshape(val.shape)
    s = (val * (tok == _t.as_tensor(y)[..., None])).sum(-1)
    return A * p_model_y + s


def ngram_fit_weights(look, p_model_y, y, nbytes, n_orders: int, iters: int = 60, ridge: float = 1e-3):
    """Fit W [nL, 32] by maximum likelihood of q(y) (byte-weighted, i.e. BPB) on held-out positions; arrays [B, T] / the
    lookup's [B, T, nL, M]. W = a_l + b_{l,nb} with a ridge on b, so a bucket the slice never hits keeps its order's a_l.
    Only positions with a hit depend on W; the others enter the reported BPB as constants. Returns (W float32, stats)."""
    import torch as _t
    hit = _np.asarray(look["match"]).any(-1).any(-1).reshape(-1)
    sel = _np.flatnonzero(hit)
    sub = {k: _np.asarray(v).reshape((-1,) + _np.asarray(v).shape[2:])[sel][None] for k, v in look.items()}
    pm_all = _t.as_tensor(_np.asarray(p_model_y, dtype=_np.float64)).reshape(-1)
    nb_all = _t.as_tensor(_np.asarray(nbytes, dtype=_np.float64)).reshape(-1)
    y_sub = _np.asarray(y).reshape(-1)[sel][None]
    pm = pm_all[sel][None]
    valid = (nb_all > 0).to(_t.float64)
    denom = float(nb_all.sum()) * math.log(2)
    base_all = -(_t.log(pm_all.clamp_min(1e-30)) * valid).sum() / denom
    base_sub = -(_t.log(pm.clamp_min(1e-30)) * valid[sel][None]).sum() / denom
    vs = valid[sel][None]
    a = _t.full((n_orders, 1), -2.0, dtype=_t.float64, requires_grad=True)
    bb = _t.zeros((n_orders, 32), dtype=_t.float64, requires_grad=True)
    opt = _t.optim.LBFGS([a, bb], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        q = ngram_target_q(sub, a + bb, pm, y_sub)
        loss = -(_t.log(q.clamp_min(1e-30)) * vs).sum() / denom + ridge * bb.square().sum()
        loss.backward()
        return loss
    if sel.size:
        opt.step(closure)
    W = (a + bb).detach()
    with _t.no_grad():
        mixed_sub = -(_t.log(ngram_target_q(sub, W, pm, y_sub).clamp_min(1e-30)) * vs).sum() / denom if sel.size else 0.0
    mixed = float(base_all - base_sub + mixed_sub)
    return W.to(_t.float32), {"fit_bpb_model": float(base_all), "fit_bpb_mixed": mixed, "fit_positions": int(pm_all.numel()),
                              "fit_hit_positions": int(sel.size)}


def ngram_unique_mass(tok, val):
    """Per position, candidates with equal tokens summed: (tok, val) [B, T, K] -> the same shapes where every slot of a
    token holds that token's total and empty slots (val 0) repeat the position's first candidate, so a plain scatter of
    the slots writes each token once in value (no scatter_add on the device). A position with no candidate keeps token 0
    with mass 0 (its scattered value then equals the unmixed one)."""
    tok = _np.asarray(tok)
    val = _np.asarray(val, dtype=_np.float64)
    o = _np.argsort(tok * 2 + (val <= 0), axis=-1, kind="stable")    # by token, massless slots last
    t = _np.take_along_axis(tok, o, -1)
    v = _np.take_along_axis(val, o, -1)
    K = t.shape[-1]
    same = _np.zeros(t.shape, bool)
    same[..., 1:] = t[..., 1:] == t[..., :-1]
    gid = _np.cumsum(~same, axis=-1) - 1                         # group index of each sorted slot
    flat = (gid + _np.arange(int(_np.prod(t.shape[:-1]))).reshape(t.shape[:-1] + (1,)) * K).reshape(-1)
    acc = _np.bincount(flat, weights=v.reshape(-1), minlength=flat.shape[0] if flat.size else 0)
    tot = acc[flat].reshape(t.shape)                             # each slot: its token's total mass
    real = tot > 0
    first = _np.argmax(real, axis=-1)[..., None]                 # first slot with mass (0 when none)
    ft = _np.take_along_axis(t, first, -1)
    fv = _np.take_along_axis(tot, first, -1)
    has = real.any(-1, keepdims=True)
    t = _np.where(real, t, _np.where(has, ft, 0))
    tot = _np.where(real, tot, _np.where(has, fv, 0.0))
    return t, tot


def ngram_mix_logits(logits, idx, table, W, orders, topm: int = NG_WAYS):
    """Full-vocab logits of q = A * softmax(logits) + sparse store mass (one forward; stateless, per position causal).
    Lookups and the per-position candidate merge on the CPU from idx; on logits' device only log_softmax, one gather and
    one scatter of [B, T, K] values: out = log_softmax + log A, and at a candidate c: log(A p_c + mass_c)."""
    import torch as _t
    look = ngram_lookup(table, idx.detach().to("cpu").numpy(), orders, topm)
    with _t.no_grad():
        A, val = ngram_chain(look, W.detach().to("cpu", _t.float64))
    tok, mass = ngram_unique_mass(look["tok"].reshape(val.shape), val.numpy())
    dev = logits.device
    tok = _t.as_tensor(tok).to(dev)
    mass = _t.as_tensor(mass, dtype=_t.float32).to(dev)
    logA = _t.log(A.to(_t.float32)).to(dev)[..., None]
    lp = _t.log_softmax(logits.float(), dim=-1)
    at = lp.gather(-1, tok)
    out = lp + logA
    return out.scatter(-1, tok, _t.log(_t.exp(at + logA) + mass))


# ---- (ngram1) in-run counting: forked host workers read permitted shards, count, and build the store at the end ----
# Rank 0 forks NGRAM_WORKERS processes before the device is initialised. Worker w reads prepare's training row groups
# (shards 00000-06499 only: prepare._paths_for_split("train")) in their order, every NGRAM_WORKERS-th starting at w, and skips
# the row groups of training rank 0 (index % world == 0): those documents are never counted, so rank 0's training batches
# are held out from the store and give the fit its p_model. Each document is tokenized as the stream does (BOS first) and
# every (order-L context, next token) pair goes through two shared one-hash doorkeeper bitsets per order: the first
# occurrence sets bit 1, the second bit 2, and the third and later reach the worker's own exact count map (sorted keys,
# merged in geometric runs). Counted occurrences = map count + 2 (bitset collisions make it at most a few too high).
# Pair key (uint64) = (context hash >> 15) << 15 | next token; the store's bucket and tag come from the same hash bits.
# At the end (charged reserve): stop -> each worker writes its map split by bucket range -> worker j merges range j of
# every worker, ranks the candidates of each context, writes a histogram of their priorities -> the parent picks the
# priority threshold that fills NGRAM_FILL of the table -> worker j writes its bucket range of the shared table file.
_NG_MIX2 = _np.uint64(0xBF58476D1CE4E5B9)
_NG_MIX3 = _np.uint64(0x94D049BB133111EB)
_NG_CTL_WORDS = 64


def _ng_bits_index(key, mult, bits: int):
    with _np.errstate(over="ignore"):
        z = key * mult
        z ^= z >> _np.uint64(31)
        z *= _NG_MIX
    return z >> _np.uint64(64 - bits)


def _ng_set_bits(arr, words, masks) -> None:
    """arr[words] |= masks with repeated words OR-combined first (a plain fancy |= keeps only the last of them)."""
    o = _np.argsort(words, kind="stable")
    w, m = words[o], masks[o]
    first = _np.ones(w.shape[0], bool)
    first[1:] = w[1:] != w[:-1]
    starts = _np.flatnonzero(first)
    arr[w[starts]] |= _np.bitwise_or.reduceat(m, starts)


class _NgNoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def ngram_doorkeep(b1, b2, keys, bits1: int, bits2: int, lock=None):
    """keys uint64 (one chunk) -> (unique keys, occurrences that reach the count map). Sets the two doorkeeper bits.
    Within the chunk a key's m occurrences pass in order: the first sets bit 1 (unless set), the next sets bit 2.
    `lock` (one per order, shared by the workers) makes the read-test-set of both bitsets atomic across workers: a
    word written back from a stale read would erase another worker's bits."""
    u, m = _np.unique(keys, return_counts=True)
    i1 = _ng_bits_index(u, _NG_MIX2, bits1)
    w1, s1 = (i1 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i1 & _np.uint64(63))
    i2 = _ng_bits_index(u, _NG_MIX3, bits2)
    w2, s2 = (i2 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i2 & _np.uint64(63))
    with lock if lock is not None else _NgNoLock():
        seen1 = (b1[w1] & s1) != 0
        seen2 = seen1 & ((b2[w2] & s2) != 0)
        state = seen1.astype(_np.int64) + seen2
        new1 = ~seen1
        if new1.any():
            _ng_set_bits(b1, w1[new1], s1[new1])
        set2 = ~seen2 & (state + m >= 2)
        if set2.any():
            _ng_set_bits(b2, w2[set2], s2[set2])
    passed = _np.maximum(0, m - (2 - state))
    keep = passed > 0
    return u[keep], passed[keep].astype(_np.uint32)


def ngram_merge_counts(a, b):
    """Two (sorted unique keys, counts) runs -> their merged run with summed counts."""
    if a is None or a[0].shape[0] == 0:
        return b
    if b is None or b[0].shape[0] == 0:
        return a
    k = _np.concatenate([a[0], b[0]])
    c = _np.concatenate([a[1], b[1]])
    o = _np.argsort(k, kind="stable")
    k, c = k[o], c[o]
    first = _np.ones(k.shape[0], bool)
    first[1:] = k[1:] != k[:-1]
    idx = _np.flatnonzero(first)
    return k[idx], _np.add.reduceat(c, idx).astype(_np.uint32)


class NgramCountMap:
    """A worker's exact counts of one order: sorted runs merged geometrically (each run at most half the next)."""

    def __init__(self):
        self.runs = []

    def add(self, keys, counts):
        if keys.shape[0] == 0:
            return
        run = (keys, counts)
        while self.runs and self.runs[-1][0].shape[0] <= 2 * run[0].shape[0]:
            run = ngram_merge_counts(self.runs.pop(), run)
        self.runs.append(run)

    def result(self):
        out = None
        for run in self.runs:
            out = ngram_merge_counts(out, run)
        self.runs = [] if out is None else [out]
        return out if out is not None else (_np.zeros(0, _np.uint64), _np.zeros(0, _np.uint32))

    def entries(self) -> int:
        return sum(r[0].shape[0] for r in self.runs)


def ngram_pair_keys(x, orders):
    """1-D token array of one row group -> {L: uint64 pair keys of every position with an order-L context and a next token}."""
    hs, _valid = ngram_hashes(x[None], orders)
    nxt = x[1:].astype(_np.uint64)
    out = {}
    for L in orders:
        h = hs[L][0, L - 1:x.shape[0] - 1]
        out[L] = ((h >> _np.uint64(15)) << _np.uint64(15)) | nxt[L - 1:]
    return out


def ngram_bucket_part(keys, n_buckets: int, parts: int):
    """Bucket range (0..parts-1) of pair keys: bucket * parts // n_buckets (each bucket in exactly one range)."""
    b, _tag = ngram_bucket_tag(keys, n_buckets)
    return (b * parts) // n_buckets


def ngram_select(keys, counts, orders, oi: int, topm: int, cmin: int):
    """One order's merged (pair key, map count) -> candidate rows (ctx hash with low 15 bits 0, token, occurrences,
    context total over its counted candidates, rank) of the top-`topm` candidates with at least `cmin` occurrences."""
    occ = counts.astype(_np.int64) + 2
    ctx = keys >> _np.uint64(15)
    first = _np.ones(keys.shape[0], bool)
    first[1:] = ctx[1:] != ctx[:-1]
    gid = _np.cumsum(first) - 1
    starts = _np.flatnonzero(first)
    total = _np.add.reduceat(occ, starts) if keys.shape[0] else _np.zeros(0, _np.int64)
    o = _np.lexsort((keys & _np.uint64(0x7FFF), -occ, gid))
    rank = _np.empty(keys.shape[0], _np.int64)
    rank[o] = _np.arange(keys.shape[0]) - starts[gid[o]]
    sel = (rank < topm) & (occ >= cmin)
    top1 = _np.zeros(starts.shape[0], _np.int64)
    r0 = rank == 0
    top1[gid[r0]] = occ[r0]
    return {"ctx": ctx[sel] << _np.uint64(15), "tok": (keys[sel] & _np.uint64(0x7FFF)).astype(_np.int64),
            "occ": occ[sel], "total": total[gid[sel]], "top1": top1[gid[sel]], "oi": _np.full(int(sel.sum()), oi)}


def ngram_priority(rows, order_weight):
    """Priority of a candidate row: log2 of its context's top count plus the order's weight (equal within a context)."""
    return _np.log2(_np.maximum(rows["top1"], 1)) + _np.asarray(order_weight, _np.float64)[rows["oi"]]


class _NgShared:
    """The run's shared files under one directory: control words, two doorkeeper bitsets per order, the table."""

    def __init__(self, directory, n_orders: int, bits1: int, bits2: int, n_buckets: int, create: bool):
        import os as _os
        self.dir = directory
        if create:
            _os.makedirs(directory, exist_ok=True)
        self.files = []

        def arr(name, shape, dtype):
            path = f"{directory}/{name}"
            nbytes = int(_np.prod(shape)) * _np.dtype(dtype).itemsize
            if create:
                with open(path, "wb") as fh:
                    fh.truncate(nbytes)     # sparse zero pages in tmpfs: memory is taken only where bits are set
            self.files.append(path)
            return _np.memmap(path, dtype=dtype, mode="r+", shape=shape)
        self.ctl = arr("ctl.i64", (_NG_CTL_WORDS,), _np.int64)
        self.b1 = [arr(f"b1_{i}.u64", (1 << (bits1 - 6),), _np.uint64) for i in range(n_orders)]
        self.b2 = [arr(f"b2_{i}.u64", (1 << (bits2 - 6),), _np.uint64) for i in range(n_orders)]
        self.table = arr("table.u64", (n_buckets, NG_WAYS), _np.uint64)

    def remove(self):
        import os as _os
        for name in (_os.listdir(self.dir) if _os.path.isdir(self.dir) else []):
            try:
                _os.unlink(f"{self.dir}/{name}")
            except OSError:
                pass
        try:
            _os.rmdir(self.dir)
        except OSError:
            pass


# control words: 0 stop (0 count, 1 build: stop counting and build, 9 exit), 2 go (counting starts when the charged budget
# clock starts), 8+w worker phase done (1 dumped, 2 merged, 3 filled, -1 failed), 32+w tokens counted by worker w.
# The build runs in the workers on their own once they stop (stop word, token cap or end of the row groups): each dumps,
# waits for every dump, merges its bucket range, writes its histogram, waits for every histogram, derives the same
# threshold from their sum and fills its range of the table. Rank 0 starts it at progress NGRAM_BUILD_AT, so it runs
# while the last updates train, and at the end only waits for it.
def _ng_wait(sh, parent: int, cond):
    import os as _os
    import time as _time
    while not cond():
        if _os.getppid() != parent or sh.ctl[0] == 9:
            _os._exit(0)
        _time.sleep(0.05)


def ngram_threshold(hist, cfg) -> float:
    """Lowest histogram edge whose rows (priority >= edge) fit NGRAM_FILL of the table; every row when all fit."""
    edges = _np.linspace(*cfg["hist_range"], cfg["hist_bins"] + 1)
    cap = cfg["fill"] * cfg["buckets"] * NG_WAYS
    above = _np.cumsum(hist[::-1])[::-1]               # rows with priority >= edges[i]
    if above[0] <= cap:
        return float(edges[0])
    return float(edges[int(_np.argmax(above <= cap))]) if (above <= cap).any() else float(edges[-1])


def _ng_worker_main(wid: int, cfg: dict, parent: int, locks):
    import os as _os
    import pickle as _pickle
    for fd in _os.listdir("/proc/self/fd"):   # never hold the parent's Neuron device handles
        try:
            if _os.readlink(f"/proc/self/fd/{fd}").startswith("/dev/neuron"):
                _os.close(int(fd))
        except OSError:
            pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if cfg["nice"]:
        _os.nice(cfg["nice"])
    orders, nL, nw = cfg["orders"], len(cfg["orders"]), cfg["workers"]
    sh = _NgShared(cfg["dir"], nL, cfg["bits1"], cfg["bits2"], cfg["buckets"], create=False)
    import pyarrow as _pa
    import pyarrow.parquet as _pq
    _pa.set_cpu_count(1)
    _pa.set_io_thread_count(1)
    with open(cfg["tokenizer"], "rb") as fh:
        enc = _pickle.load(fh)
    bos = enc.encode_single_token("<|bos|>")
    maps = [NgramCountMap() for _ in orders]
    counted, read = 0, 0
    groups = [g for i, g in enumerate(cfg["groups"]) if i % cfg["world"] != cfg["holdout_rank"]][wid::nw]
    try:
        _ng_wait(sh, parent, lambda: sh.ctl[2] == 1 or sh.ctl[0] != 0)
        for path, rg in groups:
            if sh.ctl[0] != 0 or _os.getppid() != parent or (cfg["max_tokens"] and counted >= cfg["max_tokens"]):
                break
            docs = _pq.ParquetFile(path).read_row_group(rg, columns=["text"]).column("text").to_pylist()
            x = _np.concatenate([_np.asarray([bos] + ids, dtype=_np.int64)
                                 for ids in enc.encode_ordinary_batch(docs, num_threads=1)])
            for i, (L, keys) in enumerate(ngram_pair_keys(x, orders).items()):
                k, c = ngram_doorkeep(sh.b1[i], sh.b2[i], keys, cfg["bits1"], cfg["bits2"], locks[i])
                maps[i].add(k, c)
            counted += x.shape[0]
            read += 1
            sh.ctl[32 + wid] = counted
        t_dump = time.monotonic()
        # dump: this worker's counts split by bucket range
        parts = nw
        for i in range(nL):
            k, c = maps[i].result()
            part = ngram_bucket_part(k, cfg["buckets"], parts)
            o = _np.argsort(part, kind="stable")
            k, c, part = k[o], c[o], part[o]
            bounds = _np.searchsorted(part, _np.arange(parts + 1))
            for j in range(parts):
                _np.save(f"{cfg['dir']}/run_{i}_{wid}_{j}.npy",
                         _np.stack([k[bounds[j]:bounds[j + 1]], c[bounds[j]:bounds[j + 1]].astype(_np.uint64)]))
            maps[i] = None
        sh.ctl[8 + wid] = 1
        _ng_wait(sh, parent, lambda: (sh.ctl[8:8 + nw] >= 1).all())
        t_merge = time.monotonic()
        # merge range wid of every worker, select candidates, histogram of priorities
        rows = []
        for i in range(nL):
            run = None
            for w in range(nw):
                path = f"{cfg['dir']}/run_{i}_{w}_{wid}.npy"
                a = _np.load(path)
                _os.unlink(path)
                order_ = _np.argsort(a[0], kind="stable")
                run = ngram_merge_counts(run, (a[0][order_], a[1][order_].astype(_np.uint32)))
            rows.append(ngram_select(run[0], run[1], orders, i, cfg["topm"], cfg["cmin"]))
        rows = {key: _np.concatenate([r[key] for r in rows]) for key in rows[0]}
        prio = ngram_priority(rows, cfg["order_weight"])
        hist, _edges = _np.histogram(prio, bins=cfg["hist_bins"], range=cfg["hist_range"])
        _np.save(f"{cfg['dir']}/hist_{wid}.npy", hist)
        sh.ctl[8 + wid] = 2
        _ng_wait(sh, parent, lambda: (sh.ctl[8:8 + nw] >= 2).all())
        t_fill = time.monotonic()
        total = sum(_np.load(f"{cfg['dir']}/hist_{w}.npy") for w in range(nw))
        thr = ngram_threshold(total, cfg)
        keep = prio >= thr
        lo = (wid * cfg["buckets"] + parts - 1) // parts
        hi = ((wid + 1) * cfg["buckets"] + parts - 1) // parts
        sub, _st = ngram_build_table(cfg["buckets"], orders, rows["ctx"][keep], rows["oi"][keep], rows["tok"][keep],
                                     rows["occ"][keep], rows["total"][keep], prio[keep])
        sh.table[lo:hi] = sub.view(_np.uint64)[lo:hi]
        t_end = time.monotonic()
        _np.save(f"{cfg['dir']}/stat_{wid}.npy", _np.array([int(keep.sum()), int((sub[lo:hi] != 0).sum()), counted, read,
                                                            int(rows["ctx"].shape[0]), t_merge - t_dump, t_fill - t_merge,
                                                            t_end - t_fill, thr, t_end]))
        sh.ctl[8 + wid] = 3
    except BaseException:
        import traceback
        traceback.print_exc()
        sh.ctl[8 + wid] = -1
    finally:
        _os._exit(0)


class NgramCounter:
    """Rank 0's handle on the counting workers (forked at startup, before the device exists)."""

    def __init__(self, world: int, run_id: str):
        import os as _os
        import multiprocessing as _mp
        import pyarrow.parquet as _pq
        from prepare import TOKENIZER_DIR, _paths_for_split
        groups = [(str(p), rg) for p in _paths_for_split("train") for rg in range(_pq.ParquetFile(p).metadata.num_row_groups)]
        bad = [p for p, _ in groups if not 0 <= int(Path(p).stem.split("_")[-1]) < 6500]
        if bad:
            raise ValueError(f"(ngram1) only shards 00000-06499 may be counted, got {bad[:3]}")
        self.cfg = {"orders": NGRAM_ORDERS, "workers": NGRAM_WORKERS, "bits1": NGRAM_BITS1, "bits2": NGRAM_BITS2,
                    "buckets": NGRAM_BUCKETS, "topm": NGRAM_TOPM, "cmin": NGRAM_CMIN, "nice": NGRAM_NICE,
                    "order_weight": NGRAM_ORDER_WEIGHT, "fill": NGRAM_FILL, "hist_bins": 4096, "hist_range": (-16.0, 48.0),
                    "max_tokens": NGRAM_MAX_TOKENS // max(NGRAM_WORKERS, 1), "world": max(world, 2), "holdout_rank": 0,
                    "groups": groups, "tokenizer": str(Path(TOKENIZER_DIR) / "tokenizer.pkl"),
                    "dir": f"{NGRAM_SHM_ROOT}/ngram1-{run_id}"}
        self.shared = _NgShared(self.cfg["dir"], len(NGRAM_ORDERS), NGRAM_BITS1, NGRAM_BITS2, NGRAM_BUCKETS, create=True)
        ctx = _mp.get_context("fork")
        self.locks = [ctx.Lock() for _ in NGRAM_ORDERS]
        self.procs = [ctx.Process(target=_ng_worker_main, args=(w, self.cfg, _os.getpid(), self.locks), daemon=True)
                      for w in range(NGRAM_WORKERS)]
        for p in self.procs:
            p.start()
        self.started = time.monotonic()
        self.go_time = self.build_time = None

    def go(self) -> None:
        """Counting starts (called when the charged budget clock starts)."""
        self.shared.ctl[2] = 1
        self.go_time = time.monotonic()

    def tokens(self) -> int:
        return int(self.shared.ctl[32:32 + NGRAM_WORKERS].sum())

    def _wait(self, phase: int, timeout: float):
        t0 = time.monotonic()
        while True:
            ack = self.shared.ctl[8:8 + NGRAM_WORKERS]
            if (ack < 0).any():
                raise RuntimeError(f"(ngram1) counting worker failed: {ack.tolist()}")
            if (ack >= phase).all():
                return
            if any(not p.is_alive() and a < phase for p, a in zip(self.procs, ack)):
                raise RuntimeError(f"(ngram1) counting worker died: {ack.tolist()}")
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f"(ngram1) finalize phase {phase} timed out")
            time.sleep(0.02)

    def build(self) -> None:
        """Stop counting; the workers build the table on their own (called at progress NGRAM_BUILD_AT and at the end)."""
        if self.build_time is None:
            self.build_time = time.monotonic()
            self.tokens_at_build = self.tokens()
            self.shared.ctl[0] = 1

    def finalize(self, timeout: float = 1800.0) -> tuple:
        """Wait for the workers' table (charged). Returns (table int64 [NGRAM_BUCKETS, 8], stats)."""
        t0 = time.monotonic()
        self.build()
        self._wait(3, timeout)
        st = _np.stack([_np.load(f"{self.cfg['dir']}/stat_{w}.npy") for w in range(NGRAM_WORKERS)])
        self.groups_read = [int(v) for v in st[:, 3]]
        table = torch.from_numpy(_np.array(self.shared.table).view(_np.int64).copy())
        done = float(st[:, 9].max())
        out = {"tokens_counted": int(st[:, 2].sum()), "row_groups_read": int(st[:, 3].sum()),
               "candidates": int(st[:, 4].sum()), "threshold": float(st[0, 8]), "offered": int(st[:, 0].sum()),
               "stored": int(st[:, 1].sum()), "load": float(st[:, 1].sum() / (NGRAM_BUCKETS * NG_WAYS)),
               "count_s": round(self.build_time - (self.go_time or self.build_time), 1),
               "build_s_after_stop": round(max(0.0, done - self.build_time), 1), "dump_merge_fill_s": [round(float(v), 1) for v in st[:, 5:8].max(0)],
               "finalize_wait_s": round(time.monotonic() - t0, 1)}
        return table, out

    def close(self):
        try:
            self.shared.ctl[0] = 9
        except Exception:
            pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
        self.shared.remove()


# ---- (ngram1) the scoring store, the fit's held-out capture and the end-of-run finalize ----
NGRAM_W_OFF = -30.0          # weight logits of a store that was never fitted: w = sigmoid(-30) ~ 1e-13 (mixture off)


class NgramStore(nn.Module):
    """(ngram1) Scoring store: the bucketed table (int64 [buckets, 8]) and the fitted mixture weight logits
    (fp32 [orders, 32]), both persistent BUFFERS (stored data, counted against the 1 GiB allowance), host-resident like
    the count tables (`.to(device)` leaves them in place; load_for_eval adopts the checkpoint's tensors)."""

    def __init__(self, buckets: int, n_orders: int):
        super().__init__()
        self.register_buffer("table", torch.zeros((buckets, NG_WAYS), dtype=torch.int64, device=_HOSTMEM_BUILD_DEVICE))
        self.register_buffer("weights", torch.full((max(n_orders, 1), 32), NGRAM_W_OFF, dtype=torch.float32,
                                                   device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self

    def ready(self) -> bool:
        return self.weights.device.type != "meta" and bool((self.weights > NGRAM_W_OFF + 10).any())

    def mix(self, logits, idx, orders, topm: int):
        return ngram_mix_logits(logits, idx, self.table.numpy(), self.weights, orders, topm)


def ngram_nonparam_bytes(model) -> int:
    """Bytes of every persistent non-parameter tensor of the model's state_dict (the stored data final.pt carries)."""
    params = {name for name, _ in model.named_parameters()}
    return sum(v.numel() * v.element_size() for k, v in model.state_dict().items()
               if k not in params and isinstance(v, torch.Tensor))


_NGRAM_CAP = {"on": False, "out": None}   # (ngram1) per-token target NLL of the next training forward (rank 0 fit batches)


def _head_tok_nll(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(ngram1) per-token softcapped CE (lse - cap*tanh(z_target/cap)), the terms _head_loss averages."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    return (lse.reshape(-1, 1) - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).reshape(-1)


def _ngram_capture(fn_out) -> None:
    if _NGRAM_CAP["on"]:
        _NGRAM_CAP["out"] = fn_out().detach()


class NgramFit:
    """(ngram1) Rank 0's held-out slice for the mixture fit: the last NGRAM_FIT_BATCHES training batches it captured
    (one every NGRAM_FIT_EVERY updates from progress NGRAM_FIT_START on), each with the model's per-token target NLL from
    that batch's own training forward (scored before it is trained on). Rank 0's documents are never counted, so these
    positions are held out from the store."""

    def __init__(self):
        self.ring = deque(maxlen=NGRAM_FIT_BATCHES)

    def wants(self, step: int, progress: float) -> bool:
        return progress >= NGRAM_FIT_START and step % NGRAM_FIT_EVERY == 0

    def add(self, cpu_batch, nll) -> None:
        if nll is not None:
            self.ring.append((cpu_batch[0], cpu_batch[1], nll))


def ngram_finalize(model, counter: "NgramCounter", fit: NgramFit) -> dict:
    """(ngram1, rank 0, charged) Build the store from the counts, fit the mixture weights on the held-out slice, write
    both into model.ngram. Returns the stats recorded in the checkpoint's meta."""
    from prepare import get_token_bytes
    t0 = time.monotonic()
    table, stats = counter.finalize()
    t1 = time.monotonic()
    orders, topm = model.config.ngram_orders, model.config.ngram_topm
    with torch.no_grad():
        model.ngram.table.copy_(table)
    if fit.ring:
        x = torch.cat([b[0] for b in fit.ring]).to(torch.int64)
        y = torch.cat([b[1] for b in fit.ring]).to(torch.int64)
        nll = torch.cat([b[2].float().cpu().reshape(b[0].shape) for b in fit.ring]).double()
        look = ngram_lookup(table.numpy(), x.numpy(), orders, topm)
        tb = get_token_bytes("cpu").to(torch.float64)
        W, fs = ngram_fit_weights(look, torch.exp(-nll), y.numpy(), tb[y], len(orders), iters=NGRAM_FIT_ITERS)
        fs["fit_hits"] = [round(float(look["match"][:, :, i].any(-1).mean()), 5) for i in range(len(orders))]
        with torch.no_grad():
            model.ngram.weights.copy_(W)
    else:
        fs = {"fit_positions": 0}   # nothing captured: the weights stay off and scoring is the plain model
    stats.update(fs)
    stats.update({"wait_s": round(t1 - t0, 1), "fit_s": round(time.monotonic() - t1, 1),
                  "nonparam_bytes": ngram_nonparam_bytes(model)})
    return stats
'''

# ---------------------------------------------------------------------------------------------------------------- switches
sub('''MUON_MIXED = os.environ.get("R119_MUON_MIXED", "1") == "1"
''', '''MUON_MIXED = os.environ.get("R119_MUON_MIXED", "1") == "1"
# (ngram1) R119_NGRAM=1: an output-side n-gram store, built inside the timed run from permitted shards and mixed into the
# scoring logits. Unset (default): no worker, no store, no buffer, no capture; training and scoring are lanes12's.
#   Counting: rank 0 forks R119_NGRAM_WORKERS host processes before the device exists; they start when the charged budget
#     clock starts (5th update boundary) and read prepare's training row groups (shards 00000-06499) in order, skipping
#     training rank 0's row groups (held out for the fit), tokenize them like the stream (BOS first) and count every
#     (context of R119_NGRAM_ORDERS tokens, next token) pair: two shared doorkeeper bitsets per order (2^BITS1, 2^BITS2 bits)
#     then exact per-worker count maps. Host scratch only (AWS 2026-10-20: discarded count scratch is fine).
#   Store (stored data, in final.pt): R119_NGRAM_BUCKETS x 8 uint64 entries (default fills 1 GiB - 1 MiB with the other
#     buffers), the top R119_NGRAM_TOPM candidates (>= R119_NGRAM_CMIN occurrences) of the highest-priority contexts
#     (log2 top count + per-order weight R119_NGRAM_ORDER_WEIGHT) up to R119_NGRAM_FILL of the entries.
#   Fit: rank 0 keeps the per-token target NLL of its last R119_NGRAM_FIT_BATCHES training batches (one every
#     R119_NGRAM_FIT_EVERY updates after progress R119_NGRAM_FIT_START, each scored by its own forward before training);
#     after the last update the [orders, 32] mixture weights are fitted on them by maximum likelihood (charged) and frozen.
#   Scoring: logits = log(A * softmax(model logits) + sparse store mass) from causal per-position lookups (no state).
#   Build: at progress R119_NGRAM_BUILD_AT the workers stop counting and build the table in the background (the last
#     updates keep training); R119_NGRAM_RESERVE_SECONDS is added to the finalization reserve for the rest of the build
#     (if any) and the fit.
NGRAM = os.environ.get("R119_NGRAM", "0") == "1"
NGRAM_ORDERS = tuple(int(v) for v in os.environ.get("R119_NGRAM_ORDERS", "6,8,12,16,24").split(","))
NGRAM_TOPM = int(os.environ.get("R119_NGRAM_TOPM", "2"))
NGRAM_CMIN = int(os.environ.get("R119_NGRAM_CMIN", "3"))
NGRAM_BUCKETS = int(os.environ.get("R119_NGRAM_BUCKETS", str(((1 << 30) - (1 << 20)) // (8 * 8))))
NGRAM_FILL = float(os.environ.get("R119_NGRAM_FILL", "0.92"))
# priority bonus per order (log2 units of count): the default orders' default favours long contexts (CPU simulation at 10.8B
# build tokens: best of the designs tried); with R119_NGRAM_ORDERS set and no weights, all orders weigh 0
NGRAM_ORDER_WEIGHT = tuple(float(v) for v in os.environ.get(
    "R119_NGRAM_ORDER_WEIGHT", "" if "R119_NGRAM_ORDERS" in os.environ else "0,1,2,3,4").split(",") if v) or (
    0.0,) * len(NGRAM_ORDERS)
NGRAM_WORKERS = int(os.environ.get("R119_NGRAM_WORKERS", "8"))
NGRAM_BITS1 = int(os.environ.get("R119_NGRAM_BITS1", "37"))
NGRAM_BITS2 = int(os.environ.get("R119_NGRAM_BITS2", "35"))
NGRAM_MAX_TOKENS = int(float(os.environ.get("R119_NGRAM_MAX_TOKENS", "20e9")))
NGRAM_NICE = int(os.environ.get("R119_NGRAM_NICE", "10"))
NGRAM_SHM_ROOT = os.environ.get("R119_NGRAM_SHM_ROOT", os.environ.get("HOSTMEM_SHM_ROOT", "/dev/shm"))
NGRAM_GO_STEP = int(os.environ.get("R119_NGRAM_GO_STEP", "5"))   # = TRAIN_STARTUP_STEPS_EXCLUDED: the charged clock start
NGRAM_FIT_BATCHES = int(os.environ.get("R119_NGRAM_FIT_BATCHES", "64"))
NGRAM_FIT_EVERY = int(os.environ.get("R119_NGRAM_FIT_EVERY", "2"))
NGRAM_FIT_START = float(os.environ.get("R119_NGRAM_FIT_START", "0.97"))
NGRAM_FIT_ITERS = int(os.environ.get("R119_NGRAM_FIT_ITERS", "60"))
NGRAM_BUILD_AT = float(os.environ.get("R119_NGRAM_BUILD_AT", "0.95"))   # progress at which counting stops and the build starts
NGRAM_RESERVE_SECONDS = float(os.environ.get("R119_NGRAM_RESERVE_SECONDS", "45"))
NGRAM_ALLOWANCE = 1 << 30      # prepare.CHECKPOINT_NON_PARAM_ALLOWANCE_BYTES: non-parameter bytes final.pt may carry
NGRAM_SIZE_MARGIN = 256 << 10   # pickle / zip overhead of final.pt allowed for beside the non-parameter tensors
if NGRAM:
    if len(NGRAM_ORDER_WEIGHT) != len(NGRAM_ORDERS) or not 1 <= len(NGRAM_ORDERS) <= 16:
        raise ValueError("(ngram1) R119_NGRAM_ORDERS (1-16 orders) and R119_NGRAM_ORDER_WEIGHT must have equal lengths")
    if sorted(set(NGRAM_ORDERS)) != list(NGRAM_ORDERS) or NGRAM_ORDERS[0] < 1:
        raise ValueError("(ngram1) R119_NGRAM_ORDERS must be increasing positive context lengths")
    if not 1 <= NGRAM_TOPM <= 8 or NGRAM_CMIN < 3:
        raise ValueError("(ngram1) R119_NGRAM_TOPM in 1..8 and R119_NGRAM_CMIN >= 3 (the count maps start at 3)")
''')

# ---------------------------------------------------------------------------------------------------------------- config
sub('''    hostmem_canon_full: bool = False
''', '''    hostmem_canon_full: bool = False
    # (ngram1) output-side n-gram store: context lengths, table buckets and candidates per context (() = no store)
    ngram_orders: tuple = ()
    ngram_buckets: int = 0
    ngram_topm: int = 0
''')
sub('''        hostmem_canon_full=E4_CANON_FULL and bool(HOSTMEM_HEADS),
    )
''', '''        hostmem_canon_full=E4_CANON_FULL and bool(HOSTMEM_HEADS),
        ngram_orders=tuple(NGRAM_ORDERS) if NGRAM else (),
        ngram_buckets=NGRAM_BUCKETS if NGRAM else 0,
        ngram_topm=NGRAM_TOPM if NGRAM else 0,
    )
''')

# ---------------------------------------------------------------------------------------------------------------- code
sub('''class GPT(nn.Module):
    compiled_tail = None''', NGRAM_CODE + '''

class GPT(nn.Module):
    compiled_tail = None''')
sub('''        self.countmem = nn.ModuleList([CountTable(slots) for slots in config.count_keep] if not HOSTMEM_EXTERNAL else [])
''', '''        self.countmem = nn.ModuleList([CountTable(slots) for slots in config.count_keep] if not HOSTMEM_EXTERNAL else [])
        # (ngram1) the n-gram store: table and fitted weights (persistent host buffers = stored data); None without a store
        self.ngram = NgramStore(config.ngram_buckets, len(config.ngram_orders)) if config.ngram_orders else None
''')
sub('''        if targets is None:
            return logits
        return _loss_tail_eager(logits, targets)
''', '''        if targets is None:
            if self.ngram is not None and self.ngram.ready():
                # (ngram1) log of the mixture with the store's causal per-position lookups (scoring only)
                return self.ngram.mix(logits, idx, self.config.ngram_orders, self.config.ngram_topm)
            return logits
        if _NGRAM_CAP["on"]:   # (ngram1) the fit's per-token target NLL (CPU / eager path)
            _ngram_capture(lambda: F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                                   targets.reshape(-1).long(), reduction="none"))
        return _loss_tail_eager(logits, targets)
''')
# fused device head (both the plain and the OM variant): capture the per-token NLL from the forward's own logits and lse
sub('''        ctx.save_for_backward(logits, t32, lse, x, weight)
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
''', '''        ctx.save_for_backward(logits, t32, lse, x, weight)
        if _NGRAM_CAP["on"]:   # (ngram1) rank 0 fit batches only
            _ngram_capture(lambda: _compiled("head_tok_nll", _head_tok_nll)(logits, lse, t32))
        return _compiled("head_loss", _head_loss)(logits, lse, t32)
''')

# ---------------------------------------------------------------------------------------------------------------- loader
sub('''        return inputs, targets, {"epoch": epoch, "compact": _EMB_COMPACT, "ngram": _NGRAM_COMPACT, "mem": mem, "doc": doc}
''', '''        return inputs, targets, {"epoch": epoch, "compact": _EMB_COMPACT, "ngram": _NGRAM_COMPACT, "mem": mem, "doc": doc,
                                 "cpu": (cpu_inputs, cpu_targets)}   # (ngram1) the fit's CPU copy (a reference)
''')

# ---------------------------------------------------------------------------------------------------------------- main
sub('''    world_tokens_per_micro, grad_accum_steps = resolve_batch(
        configured_world, args.device_batch_size, args.global_batch_tokens)
''', '''    world_tokens_per_micro, grad_accum_steps = resolve_batch(
        configured_world, args.device_batch_size, args.global_batch_tokens)
    # (ngram1) rank 0 forks the counting workers here, before the device exists; they count from the charged clock start
    ngram_counter = None
    if NGRAM and not args.compile_only and get_dist_info()[1] == 0:
        ngram_counter = NgramCounter(configured_world, f"{os.getpid()}-{int(time.time())}")
        atexit.register(ngram_counter.close)
''')
sub('''    model = GPT(config)
    model.init_weights()
    canon = None
''', '''    model = GPT(config)
    model.init_weights()
    if NGRAM:   # (ngram1) every non-parameter byte final.pt will carry, against the 1 GiB allowance
        nonparam = ngram_nonparam_bytes(model)
        print0(f"(ngram1) non-parameter bytes {nonparam:,} + {NGRAM_SIZE_MARGIN:,} overhead allowance "
               f"of {NGRAM_ALLOWANCE:,}")
        if nonparam + NGRAM_SIZE_MARGIN > NGRAM_ALLOWANCE:
            raise ValueError(f"(ngram1) stored data {nonparam:,} B leaves no room in the 1 GiB allowance")
        if (device.type == "neuron" and not HEAD_FUSED) or config.om_orders:
            raise ValueError("(ngram1) the fit's capture needs the fused plain head (HEAD_FUSED, no output memory)")
    ngram_fit = NgramFit() if ngram_counter is not None else None
    canon = None
''')
sub('''    reserve_seconds = CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0)
''', '''    reserve_seconds = CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0)
    if NGRAM:   # (ngram1) every rank reserves the store build and fit (rank 0's), so the stop rule stays collective
        reserve_seconds += NGRAM_RESERVE_SECONDS
''')
sub('''            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=loader_state["mem"])
''', '''            # (ngram1) rank 0: capture at update 1 too (inside the excluded startup), so the small per-token NLL graph is
            # compiled there and not at progress NGRAM_FIT_START; that first capture is discarded
            ngram_keep = ngram_fit is not None and ngram_fit.wants(step, synced_progress)
            ngram_cap = ngram_keep or (ngram_fit is not None and step == 1)
            _NGRAM_CAP["on"], _NGRAM_CAP["out"] = ngram_cap, None
            loss = train_model(x, y) if hostmem is None else train_model(x, y, mem=loader_state["mem"])
            if ngram_cap:   # (ngram1) this batch's per-token target NLL, from its own training forward
                _NGRAM_CAP["on"] = False
                if ngram_keep:
                    ngram_fit.add(loader_state["cpu"], _NGRAM_CAP["out"])
''')
sub('''        if step + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
''', '''        if ngram_counter is not None and synced_progress >= NGRAM_BUILD_AT:
            ngram_counter.build()   # (ngram1) idempotent: stop counting, the workers build while training goes on
        if ngram_counter is not None and step + 1 == NGRAM_GO_STEP:
            ngram_counter.go()   # (ngram1) counting starts with the charged budget clock (5th boundary by default)
        if step + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
''')
sub('''    checkpoint_path = Path(args.out_dir) / "final.pt"
    budget_elapsed_before_save = time.monotonic() - budget_started
''', '''    ngram_stats = None
    if ngram_counter is not None:
        # (ngram1, rank 0, charged) build the store from the counts and fit its weights; the other ranks wait at the
        # barrier after the save, as they do for the save itself
        if ngram_counter.go_time is None:
            ngram_counter.go()
        ngram_stats = ngram_finalize(model, ngram_counter, ngram_fit)
        print(f"(ngram1) store: {json.dumps(ngram_stats)}", flush=True)
        if ngram_stats["nonparam_bytes"] + NGRAM_SIZE_MARGIN > NGRAM_ALLOWANCE:
            raise RuntimeError("(ngram1) stored data over the allowance")
    checkpoint_path = Path(args.out_dir) / "final.pt"
    budget_elapsed_before_save = time.monotonic() - budget_started
''')
sub('''            **({} if hostmem is None or not count_stats else {"count_compaction": count_stats}),
''', '''            **({} if hostmem is None or not count_stats else {"count_compaction": count_stats}),
            **({} if ngram_stats is None else {"ngram": ngram_stats}),
''')
sub('''    if hostmem is not None:
        hostmem.close()
    budget_elapsed_after_save = time.monotonic() - budget_started
''', '''    if hostmem is not None:
        hostmem.close()
    if ngram_counter is not None:
        ngram_counter.close()
    budget_elapsed_after_save = time.monotonic() - budget_started
''')

open(DST, "w").write(s)
py_compile.compile(DST, doraise=True)
print(DST, hashlib.sha256(s.encode()).hexdigest())
