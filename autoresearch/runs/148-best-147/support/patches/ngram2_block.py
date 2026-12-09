# ---- (ngram2) store v2: one long order from unseen permitted shards, 4-byte entries, a model-aware gate ----
# R119_NGRAM=1 R119_NGRAM_V2=1. The ngram1 machinery (forked counting workers, doorkeeper bitsets, exact count maps,
# bucket-range merge, priority histogram, rank 0's held-out fit) with four changes:
#   source: the workers read the row groups of shards R119_NGRAM_SRC_TOP (default 06499) downward, text the timed run's
#     training stream (shards in order from 00000) never reaches, so the store holds continuations the model has not
#     memorised; the stream is not counted;
#   order: one context length L (R119_NGRAM_ORDERS, default 12);
#   entries: NGRAM_BUCKETS x 16 uint32 (64 B buckets; 1,072,693,248 B at the default bucket count, as ngram1), entry =
#       [31:17] fingerprint (hash bits 15-29, never 0) | [16:2] candidate token | [1:0] count code
#     one candidate per context: its top continuation, kept when it has >= R119_NGRAM_CMIN occurrences and more than
#     R119_NGRAM_DOM of the context's counted mass; count code = top count 3 / 4-7 / 8-15 / 16+; priority log2(top count)
#     fills R119_NGRAM_FILL of the slots;
#   mixture (scoring): q = (1 - w) p_model + w onehot(cand) at a hit, w = sigmoid(G[cc, agree * 8 + pbin]),
#     agree = (cand == argmax p_model), pbin = bin of max p_model at the edges NG2_PEDGES; G [4, 16] is fitted in-run by
#     maximum likelihood (byte-weighted) on rank 0's held-out fit batches, whose training forwards also capture the max
#     log-probability and the argmax of every position (_head_tok_nll2). Causal and stateless: position t reads only
#     idx[t-L+1 .. t] and its own logits.
NG2_WAYS = 16
NG2_PEDGES = (0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 0.95)
NG2_NBIN = len(NG2_PEDGES) + 1
NG2_NCC = 4


NG2_STRIPES = 64   # doorkeeper lock stripes (one lock per order serialised every worker on one order)


def ngram2_doorkeep(b1, b2, keys, bits1: int, bits2: int, locks):
    """ngram_doorkeep with striped locks: stripe = top log2(len(locks)) bits of the bit-1 index, which also replace the
    top bits of the bit-2 index, so every bit a key touches lies in its stripe's word ranges and one lock per stripe
    keeps the read-test-set atomic across workers."""
    u, m = _np.unique(keys, return_counts=True)
    sb = int(len(locks)).bit_length() - 1
    i1 = _ng_bits_index(u, _NG_MIX2, bits1)
    i2 = _ng_bits_index(u, _NG_MIX3, bits2)
    st = (i1 >> _np.uint64(bits1 - sb)).astype(_np.int64)
    i2 = (st.astype(_np.uint64) << _np.uint64(bits2 - sb)) | (i2 & _np.uint64((1 << (bits2 - sb)) - 1))
    w1, s1 = (i1 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i1 & _np.uint64(63))
    w2, s2 = (i2 >> _np.uint64(6)).astype(_np.int64), _np.uint64(1) << (i2 & _np.uint64(63))
    state = _np.zeros(u.shape[0], _np.int64)
    o = _np.argsort(st, kind="stable")
    bounds = _np.searchsorted(st[o], _np.arange(len(locks) + 1))
    for j in range(len(locks)):
        ix = o[bounds[j]:bounds[j + 1]]
        if ix.size == 0:
            continue
        with locks[j]:
            seen1 = (b1[w1[ix]] & s1[ix]) != 0
            seen2 = seen1 & ((b2[w2[ix]] & s2[ix]) != 0)
            stt = seen1.astype(_np.int64) + seen2
            new1 = ~seen1
            if new1.any():
                _ng_set_bits(b1, w1[ix][new1], s1[ix][new1])
            set2 = ~seen2 & (stt + m[ix] >= 2)
            if set2.any():
                _ng_set_bits(b2, w2[ix][set2], s2[ix][set2])
        state[ix] = stt
    passed = _np.maximum(0, m - (2 - state))
    keep = passed > 0
    return u[keep], passed[keep].astype(_np.uint32)


def ngram2_bucket_fp(h, n_buckets: int):
    """bucket (multiply-shift of the high 32 hash bits, as ngram_bucket_tag) and the nonzero 15-bit fingerprint (bits
    15-29, which pair keys keep) of context hashes h (uint64)."""
    h = _np.asarray(h, dtype=_np.uint64)
    with _np.errstate(over="ignore"):
        b = ((h >> _np.uint64(32)) * _np.uint64(n_buckets)) >> _np.uint64(32)
    fp = (h >> _np.uint64(15)) & _np.uint64(0x7FFF)
    fp = _np.where(fp == 0, _np.uint64(1), fp)
    return b.astype(_np.int64), fp


def ngram2_cc(top):
    """count code of a stored candidate's occurrences: 3 -> 0, 4-7 -> 1, 8-15 -> 2, 16+ -> 3."""
    return _np.clip(_np.floor(_np.log2(_np.maximum(_np.asarray(top), 1))) - 1, 0, NG2_NCC - 1).astype(_np.int64)


def ngram2_select(keys, counts, cmin: int, dom: float):
    """One order's merged (sorted pair keys, map counts) -> one row per kept context: its top continuation (ties: lower
    token) with >= cmin occurrences and > dom of the context's counted occurrences."""
    occ = counts.astype(_np.int64) + 2
    if keys.shape[0] == 0:
        z = _np.zeros(0, _np.int64)
        return {"ctx": _np.zeros(0, _np.uint64), "tok": z, "occ": z, "total": z}
    ctx = keys >> _np.uint64(15)
    first = _np.ones(keys.shape[0], bool)
    first[1:] = ctx[1:] != ctx[:-1]
    gid = _np.cumsum(first) - 1
    starts = _np.flatnonzero(first)
    total = _np.add.reduceat(occ, starts)
    o = _np.lexsort((keys & _np.uint64(0x7FFF), -occ, gid))   # groups stay at their positions; the top comes first
    top = o[starts]
    keep = (occ[top] >= cmin) & (occ[top] > dom * total)
    top = top[keep]
    return {"ctx": ctx[top] << _np.uint64(15), "tok": (keys[top] & _np.uint64(0x7FFF)).astype(_np.int64),
            "occ": occ[top], "total": total[keep]}


def ngram2_priority(rows, tie: float = 0.0):
    """log2(top count) + tie * 2 (share - 0.5), share = top count / the context's counted mass in (0.5, 1]: with
    tie < log2(4/3) a more dominant context goes first only among equal counts (the threshold bin can split there)."""
    share = rows["occ"] / _np.maximum(rows["total"], 1)
    return (_np.log2(_np.maximum(rows["occ"], 1)) + tie * 2.0 * (share - 0.5)).astype(_np.float64)


def ngram2_build_table(n_buckets: int, ctx_hash, token, occ, priority):
    """Fill the v2 table from one row per context: each bucket keeps its NG2_WAYS highest-priority entries (ties: larger
    count, then context hash). Returns (table int32 [n_buckets, NG2_WAYS], stats)."""
    b, fp = ngram2_bucket_fp(ctx_hash, n_buckets)
    entry = ((fp << _np.uint64(17)) | (_np.asarray(token, dtype=_np.uint64) << _np.uint64(2))
             | ngram2_cc(occ).astype(_np.uint64)).astype(_np.uint32)
    o = _np.lexsort((_np.asarray(ctx_hash, dtype=_np.uint64), -_np.asarray(occ, dtype=_np.float64),
                     -_np.asarray(priority, dtype=_np.float64), b))
    b, entry = b[o], entry[o]
    first = _np.ones(b.shape[0], bool)
    first[1:] = b[1:] != b[:-1]
    starts = _np.flatnonzero(first)
    pos = _np.arange(b.shape[0]) - _np.repeat(starts, _np.diff(_np.append(starts, b.shape[0])))
    keep = pos < NG2_WAYS
    table = _np.zeros((n_buckets, NG2_WAYS), dtype=_np.uint32)
    table[b[keep], pos[keep]] = entry[keep]
    return table.view(_np.int32), {"entries_offered": int(b.shape[0]), "entries_kept": int(keep.sum()),
                                   "load": float(keep.sum() / (n_buckets * NG2_WAYS))}


def ngram2_lookup(table, idx, order: int):
    """Causal per-position lookup: idx int [B, T] -> (hit bool, tok int64, cc int64), each [B, T]. Position t reads
    only idx[:, t-L+1 .. t]; positions t < L-1 never hit. The first matching way wins (the build puts the highest
    priority first)."""
    tab = _np.asarray(table).view(_np.uint32)
    hs, valid = ngram_hashes(idx, (order,))
    b, fp = ngram2_bucket_fp(hs[order], tab.shape[0])
    e = tab[b]                                                         # [B, T, 16]
    m = ((e >> _np.uint32(17)).astype(_np.uint64) == fp[..., None]) & valid[order][..., None]
    hit = m.any(-1)
    ent = _np.take_along_axis(e, _np.argmax(m, -1)[..., None], -1)[..., 0]
    tok = _np.where(hit, (ent >> _np.uint32(2)) & _np.uint32(0x7FFF), 0).astype(_np.int64)
    cc = _np.where(hit, ent & _np.uint32(3), 0).astype(_np.int64)
    return hit, tok, cc


def ngram2_gate_index(cc, agree, pmax):
    """Flat index into G [4, 16]: cc * 16 + agree * 8 + bin of the model's max probability."""
    pbin = _np.searchsorted(_np.asarray(NG2_PEDGES), _np.asarray(pmax, dtype=_np.float64), side="right")
    return _np.asarray(cc, _np.int64) * (2 * NG2_NBIN) + _np.asarray(agree, _np.int64) * NG2_NBIN + pbin


def ngram2_fit(hit, tok, cc, y, p_y, p_max, amax, nbytes, iters: int = 60, ridge: float = 1e-3, gate: str = "full"):
    """Fit G [4, 16] = a_cc + b_cc,j (ridge on b) by maximum likelihood of q(y) = (1 - w) p(y) + w [y == tok] at the
    hit positions, byte-weighted (BPB); every array is per position (any shape). gate="cc" fits a_cc only (store-only
    gate). Returns (G float32 [4, 16], stats)."""
    import torch as _t
    hit = _np.asarray(hit).reshape(-1)
    nb_all = _np.asarray(nbytes, dtype=_np.float64).reshape(-1)
    pm_all = _np.asarray(p_y, dtype=_np.float64).reshape(-1)
    valid = nb_all > 0
    denom = float(nb_all.sum()) * math.log(2)
    base_all = float(-(_np.log(_np.maximum(pm_all, 1e-30)) * valid).sum() / denom)
    sel = _np.flatnonzero(hit & valid)
    gi = _t.as_tensor(ngram2_gate_index(_np.asarray(cc).reshape(-1)[sel],
                                        (_np.asarray(amax).reshape(-1)[sel] == _np.asarray(tok).reshape(-1)[sel]),
                                        _np.asarray(p_max).reshape(-1)[sel]))
    ccs = _t.as_tensor(_np.asarray(cc).reshape(-1)[sel])
    eq = _t.as_tensor((_np.asarray(y).reshape(-1)[sel] == _np.asarray(tok).reshape(-1)[sel]).astype(_np.float64))
    pm = _t.as_tensor(pm_all[sel])
    base_sub = float(-_np.log(_np.maximum(pm_all[sel], 1e-30)).sum() / denom)
    a = _t.full((NG2_NCC,), -2.0, dtype=_t.float64, requires_grad=True)
    bb = _t.zeros((NG2_NCC * 2 * NG2_NBIN,), dtype=_t.float64, requires_grad=True)
    params = [a] if gate == "cc" else [a, bb]

    def gl():
        return a[ccs] + (0 if gate == "cc" else bb[gi])

    def nll(g):
        w = _t.sigmoid(g)
        return -_t.log(((1 - w) * pm + w * eq).clamp_min(1e-30)).sum() / denom

    opt = _t.optim.LBFGS(params, lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll(gl()) + ridge * bb.square().sum()
        loss.backward()
        return loss
    if sel.size:
        opt.step(closure)
    with _t.no_grad():
        G = (a[:, None] + (0 if gate == "cc" else bb.view(NG2_NCC, 2 * NG2_NBIN))).expand(NG2_NCC, 2 * NG2_NBIN)
        mixed_sub = float(nll(G.reshape(-1)[gi])) if sel.size else 0.0
    return G.to(_t.float32).contiguous(), {
        "fit_bpb_model": base_all, "fit_bpb_mixed": base_all - base_sub + mixed_sub, "fit_positions": int(hit.size),
        "fit_hit_positions": int(sel.size), "fit_hit_right": float(eq.mean()) if sel.size else 0.0}


def ngram2_mix_logits(logits, idx, table, G, order: int):
    """Full-vocab log q (one forward; stateless, per position causal): lookups and the gate on the CPU from idx and the
    model's max log-probability / argmax; on logits' device log_softmax, max, one gather, one scatter:
    out = log_softmax + log(1 - w), and at the candidate c: log((1 - w) p_c + w)."""
    import torch as _t
    hit, tok, cc = ngram2_lookup(table, idx.detach().to("cpu").numpy(), order)
    lp = _t.log_softmax(logits.float(), dim=-1)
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


class NgramStore2(nn.Module):
    """(ngram2) Scoring store v2: table int32 [buckets, 16] and gate logits fp32 [4, 16], persistent BUFFERS (stored data,
    counted against the 1 GiB allowance), host-resident like NgramStore."""

    def __init__(self, buckets: int, order: int):
        super().__init__()
        self.order = int(order)
        self.register_buffer("table", torch.zeros((buckets, NG2_WAYS), dtype=torch.int32, device=_HOSTMEM_BUILD_DEVICE))
        self.register_buffer("weights", torch.full((NG2_NCC, 2 * NG2_NBIN), NGRAM_W_OFF, dtype=torch.float32,
                                                   device=_HOSTMEM_BUILD_DEVICE))

    def _apply(self, fn, recurse=True):
        return self

    def ready(self) -> bool:
        return self.weights.device.type != "meta" and bool((self.weights > NGRAM_W_OFF + 10).any())

    def mix(self, logits, idx, orders, topm: int):
        return ngram2_mix_logits(logits, idx, self.table.numpy(), self.weights, self.order)


def _head_tok_nll2(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(ngram2) [3, N]: per-token softcapped CE, the max softcapped log-probability and its argmax (as float)."""
    z = logits.gather(1, targets.reshape(-1, 1).long()).float()
    nll = (lse.reshape(-1, 1) - LOGIT_SOFTCAP * torch.tanh(z / LOGIT_SOFTCAP)).reshape(-1)
    zm, am = logits.max(dim=1)
    lmax = LOGIT_SOFTCAP * torch.tanh(zm.float() / LOGIT_SOFTCAP) - lse.reshape(-1)
    return torch.stack((nll, lmax, am.float()))


def _ngram_cap_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """(ngram1/2) CPU / eager capture from softcapped logits: the per-token NLL (v1) or _head_tok_nll2's [3, N] (v2)."""
    lf = logits.reshape(-1, logits.size(-1)).float()
    nll = F.cross_entropy(lf, targets.reshape(-1).long(), reduction="none")
    if not (NGRAM_V2 and NGRAM_GATE == "full"):
        return nll
    lse = torch.logsumexp(lf, dim=-1)
    zm, am = lf.max(dim=1)
    return torch.stack((nll, zm - lse, am.float()))


