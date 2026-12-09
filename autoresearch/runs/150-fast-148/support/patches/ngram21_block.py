# ---- (ngram21) store v2.1 (run 149): two-choice bucket placement and a row-history trust gate ----
# On top of store v2 (R119_NGRAM=1 R119_NGRAM_V2=1); both switches default off, and with both off every code path is
# store v2's (the mixture calls ngram2_mix_logits, the build ngram2_build_table, the lookup ngram2_lookup).
#   R149_NGRAM_2C=1  two-choice placement. Context hash h has two candidate buckets: b1 (store v2's bucket) and b2, a
#     bucket inside b1's superblock of NG21_SB buckets picked by a data-free remix of h's bits 15-63 (the bits a pair key
#     keeps). The build sorts each superblock's rows by priority (then count, then context hash), keeps at most NG21_OVER
#     x its slots, and places them in chunks of NG21_CHUNK rows per superblock: a row goes to the less-loaded of its two
#     buckets (loads at the chunk start; ties b1) and, when that one is full, to the other; rows finding both full are
#     dropped. The admission threshold offers at least R119_NGRAM_FILL (default 1.0 under 2C) x the slots: the priority
#     bin that crosses it is offered whole and the placement drops its excess. Store v2 at 31 B tokens left 21% of the
#     slots empty and dropped 3.7% of its offered entries to full buckets; two-choice fills the table to ~99%.
#     Workers own whole superblocks (ngram21_part / ngram21_range), so the table does not depend on the worker count.
#     Lookup: the first matching way of b1, else of b2. Same 4-byte entries, same table bytes.
#   R119_NGRAM_GATE=prev  w = sigmoid(G[cc, prev]) with prev = 0 when no earlier position s < t of the row hit, 1 when the
#     latest such hit's candidate equals idx[s + 1] (the realised next token, itself an input at s + 1 <= t), 2 when it
#     does not: G = a_cc + d_cc,prev (ridge on d), 12 values in columns 0-2 of the same [4, 16] buffer. Position t reads
#     only idx[.. t]: causal, stateless, batch-independent.
#   R149_NGRAM_OVERFILL=1  single-choice overfill: the same threshold as 2C (the crossing priority bin offered whole,
#     at least R119_NGRAM_FILL, default 1.0, x the slots) with store v2's build, which keeps each bucket's 16
#     highest-priority rows: the table fills to ~100% with one probe per lookup; format and scoring stay store v2's.
#     (Placement simulation at build40's volumes: v2 212.7 M entries, 79.3% load, 8.1 M count >= 4 rows dropped;
#     OVERFILL 268.1 M, 99.98%, the same 8.1 M dropped; 2C 267.3 M, 99.67%, 0.06 M dropped, but two probes double
#     the false hits of a 15-bit fingerprint.)
# The saved model_config's ngram_format names the variant ("v2", "v2+2c", "v2+prev", "v2+2c+prev"); scoring reads it.
NG21_SB = 4096         # buckets per superblock (b2 lies in b1's superblock)
NG21_OVER = 1.25       # rows kept per superblock, as a multiple of its slots (later rows could never be placed)
NG21_CHUNK = 4096      # rows per superblock per placement chunk (1/16 of a superblock's slots)
_NG21_M1 = _np.uint64(0xBF58476D1CE4E5B9)
_NG21_M2 = _np.uint64(0x94D049BB133111EB)


def ngram21_flags(fmt: str):
    """ngram_format -> (two_choice, gate_prev)."""
    parts = str(fmt).split("+")
    return "2c" in parts[1:], "prev" in parts[1:]


def ngram21_format(two_choice: bool, gate_prev: bool) -> str:
    return "v2" + ("+2c" if two_choice else "") + ("+prev" if gate_prev else "")


def ngram21_buckets(h, n_buckets: int):
    """(b1, b2, fp) of context hashes h (uint64): b1 and fp as ngram2_bucket_fp, b2 in b1's superblock from a remix of
    h >> 15 (independent of the low 15 bits, which pair keys replace by the token)."""
    b1, fp = ngram2_bucket_fp(h, n_buckets)
    g = _np.asarray(h, dtype=_np.uint64) >> _np.uint64(15)
    with _np.errstate(over="ignore"):
        g = (g ^ (g >> _np.uint64(30))) * _NG21_M1
        g = (g ^ (g >> _np.uint64(27))) * _NG21_M2
        g = g ^ (g >> _np.uint64(31))
    base = (b1 // NG21_SB) * NG21_SB
    span = _np.minimum(NG21_SB, n_buckets - base).astype(_np.uint64)
    b2 = base + (((g >> _np.uint64(32)) * span) >> _np.uint64(32)).astype(_np.int64)
    return b1, b2, fp


def ngram21_nsb(n_buckets: int) -> int:
    return -(-int(n_buckets) // NG21_SB)


def ngram21_part(keys, n_buckets: int, parts: int):
    """Worker range (0..parts-1) of pair keys by their b1 superblock (whole superblocks per range)."""
    b, _tag = ngram_bucket_tag(keys, n_buckets)
    return (b // NG21_SB) * parts // ngram21_nsb(n_buckets)


def ngram21_range(wid: int, n_buckets: int, parts: int):
    """Bucket range [lo, hi) of worker range wid: the superblocks s with s * parts // nsb == wid."""
    nsb = ngram21_nsb(n_buckets)
    lo_sb, hi_sb = -(-wid * nsb // parts), -(-(wid + 1) * nsb // parts)
    return min(lo_sb * NG21_SB, n_buckets), min(hi_sb * NG21_SB, n_buckets)


def ngram21_threshold(hist, cfg) -> float:
    """Highest histogram edge whose rows (priority >= edge) reach cfg fill x slots: the crossing bin is offered whole
    (the two-choice placement drops what does not fit); the lowest edge when all rows together fall short."""
    edges = _np.linspace(*cfg["hist_range"], cfg["hist_bins"] + 1)
    cap = cfg["fill"] * cfg["buckets"] * cfg.get("ways", NG2_WAYS)
    above = _np.cumsum(hist[::-1])[::-1]
    ok = _np.flatnonzero(above >= cap)
    return float(edges[int(ok.max())]) if ok.size else float(edges[0])


def _ng21_place(table, load, tgt, ent):
    """Append rows (in priority order) to their target buckets (local indices) while ways are free; returns the mask of
    rows that found their bucket full."""
    o = _np.argsort(tgt, kind="stable")
    t = tgt[o]
    first = _np.ones(t.shape[0], bool)
    first[1:] = t[1:] != t[:-1]
    starts = _np.flatnonzero(first)
    rank = _np.arange(t.shape[0]) - _np.repeat(starts, _np.diff(_np.append(starts, t.shape[0])))
    pos = load[t] + rank
    ok = pos < NG2_WAYS
    table[t[ok], pos[ok]] = ent[o][ok]
    u, c = t[starts], _np.diff(_np.append(starts, t.shape[0]))
    load[u] = _np.minimum(NG2_WAYS, load[u] + c)
    failed = _np.empty(t.shape[0], bool)
    failed[o] = ~ok
    return failed


def ngram21_build_table(n_buckets: int, ctx_hash, token, occ, priority, lo: int = 0, hi=None):
    """Two-choice fill of buckets [lo, hi) (whole superblocks) from one row per context whose b1 lies there (see the
    block comment). Returns (table int32 [hi - lo, NG2_WAYS], stats)."""
    hi = n_buckets if hi is None else hi
    ctx = _np.asarray(ctx_hash, dtype=_np.uint64)
    b1, b2, fp = ngram21_buckets(ctx, n_buckets)
    n = int(b1.shape[0])
    if n and (int(b1.min()) < lo or int(b1.max()) >= hi or int(b2.min()) < lo or int(b2.max()) >= hi):
        raise ValueError("(ngram21) rows outside the worker's superblocks")
    entry = ((fp << _np.uint64(17)) | (_np.asarray(token, dtype=_np.uint64) << _np.uint64(2))
             | ngram2_cc(occ).astype(_np.uint64)).astype(_np.uint32)
    sb = b1 // NG21_SB
    o = _np.lexsort((ctx, -_np.asarray(occ, dtype=_np.float64), -_np.asarray(priority, dtype=_np.float64), sb))
    b1, b2, entry, sb = b1[o], b2[o], entry[o], sb[o]
    first = _np.ones(n, bool)
    first[1:] = sb[1:] != sb[:-1]
    starts = _np.flatnonzero(first)
    r = _np.arange(n) - _np.repeat(starts, _np.diff(_np.append(starts, n)))
    cap = (NG21_OVER * NG2_WAYS * _np.minimum(NG21_SB, n_buckets - sb * NG21_SB)).astype(_np.int64)
    keep = r < cap
    b1, b2, entry, r = b1[keep] - lo, b2[keep] - lo, entry[keep], r[keep]
    table = _np.zeros((hi - lo, NG2_WAYS), dtype=_np.uint32)
    load = _np.zeros(hi - lo, dtype=_np.int64)
    chunk = r // NG21_CHUNK
    oc = _np.argsort(chunk, kind="stable")    # chunk by chunk; inside a chunk each superblock's rows keep their order
    bounds = _np.searchsorted(chunk[oc], _np.arange(int(chunk.max()) + 2 if chunk.size else 1))
    for k in range(bounds.shape[0] - 1):
        ix = oc[bounds[k]:bounds[k + 1]]
        if ix.size == 0:
            continue
        c1, c2, ent = b1[ix], b2[ix], entry[ix]
        tgt = _np.where(load[c2] < load[c1], c2, c1)
        failed = _ng21_place(table, load, tgt, ent)
        if failed.any():
            alt = _np.where(tgt == c1, c2, c1)[failed]
            _ng21_place(table, load, alt, ent[failed])
    kept = int((table != 0).sum())
    return table.view(_np.int32), {"entries_offered": n, "entries_considered": int(keep.sum()), "entries_kept": kept,
                                   "entries_dropped": int(keep.sum()) - kept, "load": float(kept / max(table.size, 1))}


def ngram21_lookup(table, idx, order: int, two_choice: bool = True):
    """Causal per-position lookup with two candidate buckets: idx int [B, T] -> (hit, tok, cc), each [B, T]. The first
    matching way of b1 wins, else the first of b2. two_choice False: store v2's ngram2_lookup."""
    if not two_choice:
        return ngram2_lookup(table, idx, order)
    tab = _np.asarray(table).view(_np.uint32)
    hs, valid = ngram_hashes(idx, (order,))
    b1, b2, fp = ngram21_buckets(hs[order], tab.shape[0])
    v = valid[order][..., None]
    e1 = tab[b1]
    m1 = ((e1 >> _np.uint32(17)).astype(_np.uint64) == fp[..., None]) & v
    h1 = m1.any(-1)
    e2 = tab[b2]
    m2 = ((e2 >> _np.uint32(17)).astype(_np.uint64) == fp[..., None]) & v
    hit = h1 | m2.any(-1)
    ent = _np.where(h1, _np.take_along_axis(e1, _np.argmax(m1, -1)[..., None], -1)[..., 0],
                    _np.take_along_axis(e2, _np.argmax(m2, -1)[..., None], -1)[..., 0])
    tok = _np.where(hit, (ent >> _np.uint32(2)) & _np.uint32(0x7FFF), 0).astype(_np.int64)
    cc = _np.where(hit, ent & _np.uint32(3), 0).astype(_np.int64)
    return hit, tok, cc


def ngram21_prev(hit, tok, idx):
    """Row history of the store's hints, [B, T] int64: 0 when no position s < t of the row hit; else the latest such s
    gives 1 when tok[s] == idx[s + 1] (right) and 2 when not. Reads idx[.. t] only."""
    hit = _np.atleast_2d(_np.asarray(hit, dtype=bool))
    tok = _np.atleast_2d(_np.asarray(tok))
    x = _np.atleast_2d(_np.asarray(idx))
    B, T = hit.shape
    last = _np.maximum.accumulate(_np.where(hit, _np.arange(T)[None, :], -1), axis=1)   # latest hit s <= t
    before = _np.concatenate([_np.full((B, 1), -1, last.dtype), last[:, :-1]], axis=1)  # latest hit s <= t - 1
    nxt = _np.concatenate([x[:, 1:], _np.full((B, 1), -1, x.dtype)], axis=1)           # idx[s + 1]
    right = hit & (tok == nxt)
    rs = _np.take_along_axis(right, _np.maximum(before, 0), axis=1)
    return _np.where(before < 0, 0, _np.where(rs, 1, 2)).astype(_np.int64)


def ngram21_fit_prev(hit, tok, cc, prev, y, p_y, nbytes, iters: int = 60, ridge: float = 1e-6):
    """Fit G[cc, prev] = a_cc + d_cc,prev (ridge on d) by maximum likelihood of q(y) = (1 - w) p(y) + w [y == tok] at
    the hit positions, byte-weighted (BPB). Returns (G float32 [4, 16]: columns 0-2 the fit, the rest a_cc; stats)."""
    import torch as _t
    hit = _np.asarray(hit).reshape(-1)
    nb_all = _np.asarray(nbytes, dtype=_np.float64).reshape(-1)
    pm_all = _np.asarray(p_y, dtype=_np.float64).reshape(-1)
    valid = nb_all > 0
    denom = float(nb_all.sum()) * math.log(2)
    base_all = float(-(_np.log(_np.maximum(pm_all, 1e-30)) * valid).sum() / denom)
    sel = _np.flatnonzero(hit & valid)
    ccs = _t.as_tensor(_np.asarray(cc).reshape(-1)[sel])
    gi = _t.as_tensor(_np.asarray(cc).reshape(-1)[sel] * 3 + _np.asarray(prev).reshape(-1)[sel])
    eq = _t.as_tensor((_np.asarray(y).reshape(-1)[sel] == _np.asarray(tok).reshape(-1)[sel]).astype(_np.float64))
    pm = _t.as_tensor(pm_all[sel])
    base_sub = float(-_np.log(_np.maximum(pm_all[sel], 1e-30)).sum() / denom)
    a = _t.full((NG2_NCC,), -2.0, dtype=_t.float64, requires_grad=True)
    d = _t.zeros((NG2_NCC * 3,), dtype=_t.float64, requires_grad=True)

    def nll(g):
        w = _t.sigmoid(g)
        return -_t.log(((1 - w) * pm + w * eq).clamp_min(1e-30)).sum() / denom

    opt = _t.optim.LBFGS([a, d], lr=1, max_iter=iters, line_search_fn="strong_wolfe")
    scale = denom / max(int(sel.size), 1)   # per-hit nats: LBFGS's tolerances would stop a BPB-scaled loss of few hits

    def closure():
        opt.zero_grad()
        loss = (nll(a[ccs] + d[gi]) + ridge * d.square().sum()) * scale
        loss.backward()
        return loss
    if sel.size:
        opt.step(closure)
    with _t.no_grad():
        G = a[:, None].expand(NG2_NCC, 2 * NG2_NBIN).clone()
        G[:, :3] += d.view(NG2_NCC, 3)
        mixed_sub = float(nll(a[ccs] + d[gi])) if sel.size else 0.0
    prev_s = _np.asarray(prev).reshape(-1)[sel]
    return G.to(_t.float32).contiguous(), {
        "fit_bpb_model": base_all, "fit_bpb_mixed": base_all - base_sub + mixed_sub, "fit_positions": int(hit.size),
        "fit_hit_positions": int(sel.size), "fit_hit_right": float(eq.mean()) if sel.size else 0.0,
        "fit_prev_hits": [int((prev_s == k).sum()) for k in range(3)]}


def ngram21_gate_g(G, cc, prev):
    """Gate logits of the prev gate: G [4, 16] at (cc, prev)."""
    return _np.asarray(G, dtype=_np.float64).reshape(-1)[_np.asarray(cc, _np.int64) * (2 * NG2_NBIN)
                                                          + _np.asarray(prev, _np.int64)]


def ngram21_mix_logits(logits, idx, table, G, order: int, two_choice: bool, gate_prev: bool):
    """Store v2.1's full-vocab log q (one forward; stateless, per position causal). Both switches off: store v2's
    ngram2_mix_logits itself. Otherwise the same mixture with the two-choice lookup and/or the prev gate."""
    if not (two_choice or gate_prev):
        return ngram2_mix_logits(logits, idx, table, G, order)
    import torch as _t
    xi = idx.detach().to("cpu").numpy()
    hit, tok, cc = ngram21_lookup(table, xi, order, two_choice)
    lp = _t.log_softmax(logits.float(), dim=-1)
    if gate_prev:
        g = ngram21_gate_g(G.detach().to("cpu", _t.float64).numpy(), cc, ngram21_prev(hit, tok, xi))
    else:
        mx, am = lp.max(dim=-1)
        pmax = _t.exp(mx.detach().to("cpu", _t.float64)).numpy()
        agree = am.detach().to("cpu").numpy() == tok
        g = G.detach().to("cpu", _t.float64).reshape(-1).numpy()[ngram2_gate_index(cc, agree, pmax)]
    w = (1.0 / (1.0 + _np.exp(-g))) * hit
    dev = logits.device
    l1w = _t.as_tensor(_np.log1p(-w), dtype=_t.float32).to(dev)[..., None]
    wd = _t.as_tensor(w, dtype=_t.float32).to(dev)[..., None]
    hd = _t.as_tensor(hit).to(dev)[..., None]
    td = _t.as_tensor(tok).to(dev)[..., None]
    at = lp.gather(-1, td)
    val = _t.where(hd, _t.log(_t.exp(at + l1w) + wd), at)
    return (lp + l1w).scatter(-1, td, val)


