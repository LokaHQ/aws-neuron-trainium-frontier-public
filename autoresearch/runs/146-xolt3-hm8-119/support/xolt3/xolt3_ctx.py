"""(xolt3 ctx) Count-selected exact context rows for the XOLT v3 output logit tables.

Self-contained (stdlib + numpy + torch only) so its text can be embedded into the trainer. CPU / host only: nothing here
touches a device.

What it does
  * A context of order k at position t of a row is the token tuple (x[t-k+1], ..., x[t]); its key is the base-32768
    number x[t-k+1]*V^(k-1) + ... + x[t] (order 2: x[t-1]*32768 + x[t] < 2^30, fits int32). The table row for that
    position predicts target y[t] = x[t+1], so the key depends only on tokens <= t of the same row (causal, stateless,
    batch-independent). Positions t < k-1 of a row have no context (key -1). With `bos` set, a context that would span a
    document start (bos at any of x[t-k+2..t]) is also -1; a context *starting* with bos (document's first words) is kept.
  * CtxSelector counts this rank's training contexts for the first updates of the timed run (observe), then at
    `freeze_update` (collective, maybe_freeze) merges the counts of all ranks exactly and keeps the n most frequent
    contexts (ties: smaller key first). The result is the sorted key array `keys` (int32 [n] for order 2, int64 for
    order >= 3), identical on every rank, padded with a sentinel that matches no context when fewer than n distinct
    contexts were seen. Row r of the context table belongs to keys[r]. The counts are host scratch and are discarded.
  * ctx_rows maps a batch to per-position row ids (binary search; -1 = not selected), on numpy or CPU torch input.

Compliance: the keys are count-derived, i.e. STORED DATA (they go into final.pt as the persistent buffer
`xolt_ctx_keys`, 4 B per row for order 2, counted against the 1 GiB non-parameter allowance). The table rows they index
are zero-initialised and gradient-trained (trained parameters). The counts come only from the trainer's own batches
(prepare's training row groups, shards 00000-06499) inside the timed run.
"""
import time

import numpy as np
import torch
import torch.distributed as dist

CTX_VOCAB = 32768                     # tokenizer vocabulary (keys are base-CTX_VOCAB numbers)
CTX_SENTINEL32 = (1 << 31) - 1        # pads `keys` beyond the selected contexts; never equals a key (< 2^30)
CTX_SENTINEL64 = (1 << 63) - 1
_CTX_MIX = np.uint64(0x9E3779B97F4A7C15)


def ctx_key_dtype(order: int):
    """int32 when every key of this order fits (order <= 2), else int64."""
    if not 2 <= order <= 4:
        raise ValueError(f"(xolt3 ctx) order {order}: 2..4 supported (keys are base-{CTX_VOCAB} in 63 bits)")
    return torch.int32 if order == 2 else torch.int64


def ctx_sentinel(order: int) -> int:
    return CTX_SENTINEL32 if order == 2 else CTX_SENTINEL64


def _ctx_as_np(ids) -> np.ndarray:
    if isinstance(ids, torch.Tensor):
        ids = ids.detach()
        if ids.device.type != "cpu":
            raise ValueError("(xolt3 ctx) host-side only: pass the CPU copy of the batch")
        return ids.numpy()
    return np.asarray(ids)


def ctx_keys_np(ids, order: int = 2, bos: int | None = None) -> np.ndarray:
    """numpy int64 [B, T] context keys of every position (-1: no context / not countable). ids: int [B, T] (or [T])."""
    x = _ctx_as_np(ids)
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2:
        raise ValueError(f"(xolt3 ctx) ids must be [B, T], got {x.shape}")
    x = x.astype(np.int64, copy=False)
    B, T = x.shape
    out = np.full((B, T), -1, dtype=np.int64)
    k = order
    if T < k:
        return out
    key = x[:, :T - k + 1].copy()
    for j in range(1, k):
        key *= CTX_VOCAB
        key += x[:, j:T - k + 1 + j]
    if bos is not None:
        bad = np.zeros_like(key, dtype=bool)
        for j in range(1, k):                                   # bos inside the context (not as its first token)
            bad |= x[:, j:T - k + 1 + j] == bos
        key[bad] = -1
    out[:, k - 1:] = key
    return out


def ctx_keys_of(ids, order: int = 2, bos: int | None = None) -> torch.Tensor:
    """torch int64 [B, T] keys (order 2: x[t-1]*32768 + x[t]); -1 at t < order-1 (and spanning bos when given)."""
    return torch.from_numpy(ctx_keys_np(ids, order, bos))


def ctx_rows_np(ids, keys_sorted, order: int = 2, bos: int | None = None, miss: int = -1) -> np.ndarray:
    """numpy int64 [B, T]: row index in [0, n) of every position's context, or `miss` (-1) if it is not selected.
    keys_sorted: the selector's sorted keys (torch or numpy, int32/int64; sentinel padding allowed)."""
    ks = _ctx_as_np(keys_sorted).astype(np.int64, copy=False).reshape(-1)
    k = ctx_keys_np(ids, order, bos)
    n = ks.shape[0]
    if n == 0:
        return np.full(k.shape, miss, dtype=np.int64)
    pos = np.searchsorted(ks, k)
    np.minimum(pos, n - 1, out=pos)
    hit = (ks[pos] == k) & (k >= 0)
    return np.where(hit, pos, miss)


def ctx_rows(ids, keys_sorted, order: int = 2, bos: int | None = None, miss: int = -1) -> torch.Tensor:
    """torch int64 [B, T] row ids (-1 = context not selected). Host-side (numpy / CPU torch input). Stateless and
    batch-independent: each position's id is a function of its own row's tokens x[t-order+1..t] and the frozen keys."""
    return torch.from_numpy(ctx_rows_np(ids, keys_sorted, order, bos, miss))


def ctx_rows_torch(idx: torch.Tensor, keys_sorted: torch.Tensor, order: int = 2, bos: int | None = None) -> torch.Tensor:
    """Pure-torch variant (any device where searchsorted works; used for scoring if the ids stay on the CPU in torch)."""
    x = idx.long()
    if x.dim() == 1:
        x = x[None]
    B, T = x.shape
    out = torch.full((B, T), -1, dtype=torch.long, device=x.device)
    if T < order or keys_sorted.numel() == 0:
        return out
    key = x[:, :T - order + 1].clone()
    for j in range(1, order):
        key = key * CTX_VOCAB + x[:, j:T - order + 1 + j]
    if bos is not None:
        bad = torch.zeros_like(key, dtype=torch.bool)
        for j in range(1, order):
            bad |= x[:, j:T - order + 1 + j] == bos
        key = key.masked_fill(bad, -1)
    ks = keys_sorted.to(device=x.device, dtype=torch.long).reshape(-1)
    pos = torch.searchsorted(ks, key).clamp_(max=ks.numel() - 1)
    hit = (ks[pos] == key) & (key >= 0)
    out[:, order - 1:] = torch.where(hit, pos, torch.full_like(pos, -1))
    return out


def ctx_add_rows(logits: torch.Tensor, idx: torch.Tensor, keys_sorted: torch.Tensor, table: torch.Tensor,
                 order: int = 2, bos: int | None = None) -> torch.Tensor:
    """Reference scoring add: logits [B, T, V] += table[row(b, t)] for every selected position (others unchanged).
    One batch row at a time; in place unless autograd is recording. table: [n(+extra), V] on any device."""
    rows = ctx_rows(idx.detach().reshape(logits.shape[0], -1).cpu(), keys_sorted.cpu(), order, bos)
    if torch.is_grad_enabled():
        r = rows.reshape(-1)
        sel = torch.nonzero(r >= 0).reshape(-1)
        add = torch.zeros(r.numel(), logits.shape[-1], dtype=logits.dtype, device=logits.device)
        add = add.index_copy(0, sel.to(logits.device),
                             table.index_select(0, r[sel].to(table.device)).to(device=logits.device, dtype=logits.dtype))
        return logits + add.reshape(logits.shape)
    for b in range(logits.shape[0]):
        r = rows[b]
        sel = torch.nonzero(r >= 0).reshape(-1)
        if sel.numel():
            logits[b].index_add_(0, sel.to(logits.device),
                                 table.index_select(0, r[sel].to(table.device)).to(device=logits.device,
                                                                                   dtype=logits.dtype))
    return logits


def ctx_store_bytes(n_rows: int, order: int = 2) -> int:
    """Stored-data bytes of the keys buffer in final.pt (tensor payload; pickle/zip overhead is in the 256 KiB margin)."""
    return n_rows * (4 if order == 2 else 8)


def ngram_buckets_with_ctx(n_rows: int, order: int = 2, nonparam_now: int = 1_072_956_032,
                           buckets_now: int = ((1 << 30) - (1 << 20)) // 64, allowance: int = 1 << 30,
                           margin: int = 256 << 10, bucket_bytes: int = 64) -> int:
    """Largest R119_NGRAM_BUCKETS that keeps (store + other buffers + ctx keys + margin) <= allowance, given the measured
    non-parameter bytes `nonparam_now` at `buckets_now` (run 119's ngram1 log: 1,072,956,032 at 16,760,832 buckets).
    Returns buckets_now when the keys fit in the headroom (no shrink needed)."""
    other = nonparam_now - buckets_now * bucket_bytes
    room = allowance - margin - other - ctx_store_bytes(n_rows, order)
    return min(buckets_now, room // bucket_bytes)


def _ctx_owner(keys: np.ndarray, world: int) -> np.ndarray:
    """Partition of a key (deterministic multiplicative hash; spreads frequent tokens over ranks)."""
    with np.errstate(over="ignore"):
        h = keys.astype(np.uint64) * _CTX_MIX
    return ((h >> np.uint64(32)) % np.uint64(world)).astype(np.int64)


def _ctx_checksum(keys: np.ndarray) -> int:
    with np.errstate(over="ignore"):
        h = (keys.astype(np.uint64) + np.uint64(1)) * _CTX_MIX
        h ^= h >> np.uint64(29)
        s = np.bitwise_xor.reduce(h * (np.arange(h.shape[0], dtype=np.uint64) + np.uint64(1)))
    return int(np.int64(np.uint64(s) >> np.uint64(1)))


class CtxSelector:
    """In-run selection of the n context rows of the training stream.

    rank_by="count" (default): the n most frequent order-`order` contexts (ties: smaller key first).
    rank_by="kl" (order 2 only): among the pool_mult*n most frequent contexts, the n with the largest
        c(a,b) * KL(p(.|a,b) || p(.|b)) - (distinct continuations - 1)/2  (Miller-Madow-corrected in-sample
        information of the exact order-2 context over the previous token alone, in nats; from (a, b, y) counts of
        the observed batches, y = the next input token in the same row).

    observe(ids_cpu)       once per update (every rank, its own CPU batch [B, T]) while not frozen; host only.
    maybe_freeze(update)   every update on every rank (collective when update >= freeze_update and not yet frozen):
                           local np.unique, exact all-to-all merge of the partial counts over `group` (gloo), exact
                           distributed top-n, identical sorted keys on every rank (checked). Returns True on the
                           update it froze.
    frozen, keys           torch int32 [n] (order 2) sorted ascending, sentinel-padded; before the freeze all sentinel.
    nbytes()               stored-data bytes of `keys`.
    info                   dict of selection statistics (observed positions, distinct contexts, threshold count, ...).
    """

    def __init__(self, n_rows: int, freeze_update: int, group=None, order: int = 2, bos: int | None = None,
                 start_update: int = 0, rank_by: str = "count", pool_mult: float = 4.0, max_count_bits: int = 31,
                 topn_slack: float = 4.0):
        if n_rows <= 0:
            raise ValueError("(xolt3 ctx) n_rows must be positive")
        if rank_by not in ("count", "kl") or (rank_by == "kl" and order != 2):
            raise ValueError(f"(xolt3 ctx) rank_by={rank_by!r} (count, or kl with order 2)")
        self.n, self.freeze_update, self.order, self.bos = int(n_rows), int(freeze_update), int(order), bos
        self.start_update = int(start_update)
        self.rank_by, self.pool_mult = rank_by, float(pool_mult)
        self.group = group
        self.topn_slack = float(topn_slack)   # first exchange: slack * n / world candidates per rank (exact either way)
        self.dtype = ctx_key_dtype(self.order)
        self.sentinel = ctx_sentinel(self.order)
        self.keys = torch.full((self.n,), self.sentinel, dtype=self.dtype)
        self.frozen = False
        self._buf: list[np.ndarray] = []
        self._calls = 0
        self._maxc = (1 << max_count_bits) - 1
        self.info: dict = {}
        if dist.is_available() and dist.is_initialized():
            self.world = dist.get_world_size(group)
            self.rank = dist.get_rank(group)
        else:
            self.world, self.rank = 1, 0

    def nbytes(self) -> int:
        return self.keys.numel() * self.keys.element_size()

    def observe(self, ids_cpu, update: int | None = None) -> None:
        """Count this rank's batch (int [B, T] CPU tensor or numpy). `update` (optional) skips updates before
        start_update. Calls after the freeze are ignored."""
        if self.frozen or (update is not None and update < self.start_update):
            return
        if self.rank_by == "kl":   # (a, b, y) triples: order-3 windows of the row with no bos after a
            k = ctx_keys_np(ids_cpu, 3, self.bos).reshape(-1)
            self._buf.append(k[k >= 0])
        else:
            k = ctx_keys_np(ids_cpu, self.order, self.bos).reshape(-1)
            k = k[k >= 0]
            self._buf.append(k.astype(np.int32) if self.order == 2 else k)
        self._calls += 1

    # -- collectives (gloo, CPU tensors) -----------------------------------------------------------------------------
    def _all_to_all(self, send: np.ndarray, split: np.ndarray) -> np.ndarray:
        sz = torch.from_numpy(split.astype(np.int64))
        osz = torch.empty_like(sz)
        dist.all_to_all_single(osz, sz, group=self.group)
        out = torch.empty(int(osz.sum()), dtype=torch.int64)
        dist.all_to_all_single(out, torch.from_numpy(np.ascontiguousarray(send)), output_split_sizes=osz.tolist(),
                               input_split_sizes=sz.tolist(), group=self.group)
        return out.numpy()

    def _all_gather_fixed(self, arr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        parts = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(parts, t, group=self.group)
        return torch.stack(parts).numpy()

    def _all_reduce_i64(self, vals, op) -> np.ndarray:
        t = torch.tensor(vals, dtype=torch.int64)
        if self.world > 1:
            dist.all_reduce(t, op=op, group=self.group)
        return t.numpy()

    def _merge(self, uk: np.ndarray, uc: np.ndarray, owner: np.ndarray):
        """Exact global counts of the keys this rank owns: all-to-all of (key, partial count), sort, reduce."""
        if self.world == 1:
            return uk, uc
        W = self.world
        order = np.argsort(owner, kind="stable")
        split = np.bincount(owner, minlength=W)
        # two int64 lanes per entry: key, count (kept separate: keys of order >= 3 need up to 63 bits)
        send = np.stack([uk[order], uc[order]], axis=1).reshape(-1)
        del order
        recv = self._all_to_all(send, split * 2).reshape(-1, 2)
        del send
        if not recv.shape[0]:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        srt = np.argsort(recv[:, 0], kind="stable")
        rk, rc = recv[srt, 0], recv[srt, 1]
        first = np.flatnonzero(np.r_[True, rk[1:] != rk[:-1]])
        return rk[first], np.minimum(np.add.reduceat(rc, first), self._maxc)

    def _dist_topn(self, pk: np.ndarray, ps: np.ndarray, n: int):
        """Exact global top-n of (score desc, key asc) over every rank's disjoint (key, score >= 0) entries; identical
        result on every rank. Returns (keys, scores) in rank order, and the number of exchange rounds."""
        o = np.lexsort((pk, -ps))
        pk, ps = pk[o], ps[o]
        if self.world == 1:
            return pk[:n], ps[:n], 0
        W = self.world
        m = min(max(int(self.topn_slack * n / W) + 64, 256), n)
        lens = self._all_gather_fixed(np.array([pk.shape[0]], dtype=np.int64)).reshape(-1)
        rounds = 0
        while True:
            rounds += 1
            mm = min(m, pk.shape[0])
            ck = np.full(m, -1, dtype=np.int64)
            cs = np.full(m, -1, dtype=np.int64)
            ck[:mm], cs[:mm] = pk[:mm], ps[:mm]
            g = self._all_gather_fixed(np.stack([ck, cs]))          # [W, 2, m]
            gk, gs = g[:, 0].reshape(-1), g[:, 1].reshape(-1)
            ok = gs >= 0
            gk, gs = gk[ok], gs[ok]
            sel = np.lexsort((gk, -gs))[:n]
            selk, sels = gk[sel], gs[sel]
            # exact iff every rank that held entries back sent an m-th entry ranked at or below the union's n-th
            if selk.shape[0] < n:
                thr_s, thr_k = -1, -1
            else:
                thr_s, thr_k = int(sels[-1]), int(selk[-1])
            held = lens > m
            last_s, last_k = g[:, 1, m - 1], g[:, 0, m - 1]
            worse_or_eq = (last_s < thr_s) | ((last_s == thr_s) & (last_k >= thr_k))
            if not np.any(held & ~worse_or_eq) or m >= n:
                return selk, sels, rounds
            m = min(2 * m, n)

    # ----------------------------------------------------------------------------------------------------------------
    def maybe_freeze(self, update: int) -> bool:
        if self.frozen or update < self.freeze_update:
            return False
        self._freeze()
        return True

    def _kl_scores(self, tk: np.ndarray, tc: np.ndarray):
        """Partition's (a, b, y) triples (sorted by key; all triples of every b this rank owns) -> per-context keys,
        counts c(a,b) and Miller-Madow-corrected count x KL scores (nats)."""
        V = CTX_VOCAB
        ctx = tk // V
        first = np.flatnonzero(np.r_[True, ctx[1:] != ctx[:-1]]) if tk.shape[0] else np.zeros(0, dtype=np.int64)
        ck = ctx[first]
        cab = np.add.reduceat(tc, first) if tk.shape[0] else np.zeros(0, dtype=np.int64)
        by = tk % (V * V)
        ub, inv = np.unique(by, return_inverse=True)
        cby = np.bincount(inv, weights=tc.astype(np.float64))
        bb = ub // V
        cb_full = np.bincount(bb, weights=cby, minlength=V)
        b_of = (tk // V) % V
        cabt = np.repeat(cab, np.diff(np.r_[first, tk.shape[0]]))
        terms = tc * (np.log(tc) + np.log(cb_full[b_of]) - np.log(cabt.astype(np.float64)) - np.log(cby[inv]))
        kl = np.add.reduceat(terms, first) if tk.shape[0] else np.zeros(0)
        ndist = np.diff(np.r_[first, tk.shape[0]])
        return ck, cab, kl - (ndist - 1) / 2.0

    def _freeze(self) -> None:
        t0 = time.monotonic()
        local = np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.int64)
        self._buf = []
        n_local = int(local.shape[0])
        uk, uc = np.unique(local, return_counts=True)
        del local
        uk = uk.astype(np.int64)
        uc = np.minimum(uc.astype(np.int64), self._maxc)
        t1 = time.monotonic()
        n = self.n
        pool_thr = None
        if self.rank_by == "count":
            pk, pc = self._merge(uk, uc, _ctx_owner(uk, self.world))
            del uk, uc
            t2 = time.monotonic()
            selk, sels, rounds = self._dist_topn(pk, pc, n)
            selc = sels
            distinct = pk.shape[0]
        else:
            # partition by b = x[t] so that each rank holds every triple of its b's (c(b, y) and c(a, b) local)
            tk, tc = self._merge(uk, uc, _ctx_owner((uk // CTX_VOCAB) % CTX_VOCAB, self.world))
            del uk, uc
            ck, cab, score = self._kl_scores(tk, tc)
            del tk, tc
            t2 = time.monotonic()
            pool = max(int(self.pool_mult * n), n)
            pk_, pc_, r1 = self._dist_topn(ck, cab, pool)
            pool_thr = int(pc_[-1]) if pc_.shape[0] else 0
            elig = cab >= pool_thr
            q = np.maximum(np.floor(score[elig] * 1024.0), 0).astype(np.int64)    # nats * 1024, integer: exact ties
            selk, sels, r2 = self._dist_topn(ck[elig], q, n)
            rounds = r1 + r2
            in_sel = np.isin(ck, selk)
            selc = cab[in_sel]
            distinct = ck.shape[0]
        t3 = time.monotonic()
        keys = np.sort(selk)
        out = np.full(n, self.sentinel, dtype=np.int64)
        out[:keys.shape[0]] = keys
        if self.world > 1:
            cs = _ctx_checksum(out)
            mx = self._all_reduce_i64([cs], dist.ReduceOp.MAX)[0]
            mn = self._all_reduce_i64([cs], dist.ReduceOp.MIN)[0]
            if mx != mn:
                raise RuntimeError("(xolt3 ctx) ranks selected different context keys")
        sel_mass = int(selc.sum()) if selc.shape[0] else 0
        cmin = int(selc.min()) if selc.shape[0] else (1 << 62)
        cmax = int(selc.max()) if selc.shape[0] else 0
        tot = self._all_reduce_i64([n_local, distinct, sel_mass if self.rank_by == "kl" else 0], dist.ReduceOp.SUM)
        if self.rank_by == "kl":
            sel_mass = int(tot[2])
            cmin = int(self._all_reduce_i64([cmin], dist.ReduceOp.MIN)[0])
            cmax = int(self._all_reduce_i64([cmax], dist.ReduceOp.MAX)[0])
        self.keys = torch.from_numpy(out.astype(np.int32 if self.order == 2 else np.int64))
        self.frozen = True
        self.info = {
            "order": self.order, "rank_by": self.rank_by, "rows": n, "selected": int(keys.shape[0]),
            "updates_observed": self._calls, "positions_local": n_local, "positions_global": int(tot[0]),
            "distinct_global": int(tot[1]), "threshold_count": cmin if keys.shape[0] else 0, "top_count": cmax,
            "pool_threshold_count": pool_thr, "observed_coverage": sel_mass / max(int(tot[0]), 1), "topn_rounds": rounds,
            "seconds": {"unique": round(t1 - t0, 4), "merge": round(t2 - t1, 4), "topn": round(t3 - t2, 4),
                        "total": round(time.monotonic() - t0, 4)},
        }

    def summary(self) -> str:
        i = self.info
        if not i:
            return f"xolt3 ctx: not frozen ({self._calls} updates observed)"
        return (f"xolt3 ctx: froze {i['selected']:,}/{i['rows']:,} order-{i['order']} contexts by {i['rank_by']} after "
                f"{i['updates_observed']} updates ({i['positions_global']:,} positions, {i['distinct_global']:,} distinct);"
                f" count {i['threshold_count']:,}..{i['top_count']:,}; observed coverage {i['observed_coverage']:.4f}; "
                f"{self.nbytes():,} B stored; {i['seconds']['total']:.2f} s")
