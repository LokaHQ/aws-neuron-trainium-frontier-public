"""Faster drop-in versions of the v25 OLT exchange kernels (train_v25.py: olt_gather_cast, olt_add_rows,
olt_take_rows, olt_scatter_rmw) for Trainium2 / NKI 0.5.

Same positional signatures and in-place semantics as the originals; every kernel returns the same (1, 1) fp32
`done` token. Extra keyword arguments are compile-time variant knobs (ints/floats only) with defaults that keep the
original numerics. Every kernel runs either without a grid (one program, as today) or as kernel[2](...) on the two
physical cores of an LNC2 logical core; the work split is race free:

  gather_cast / take_rows / add_rows : tiles are split between programs (outputs are disjoint; add_rows relies on
                                        pos being duplicate-free over the whole chunk, which holds: pos[i] is an
                                        arange of the chunk's rows).
  scatter_rmw                        : lnc_mode=LNC_COLS (default under a grid): program p owns table columns
                                        [p*D/2, (p+1)*D/2) and processes every tile -> disjoint bytes, no race.
                                        lnc_mode=LNC_IDS: program 0 owns ids < ceil(R/2), program 1 the rest; rows a
                                        program does not own go to the sentinel row (scratch, or skipped when
                                        skip_oob=1).

What changed versus v25 (common to all four):
  * all index vectors are loaded once (or once per group) with static HWDGE DMAs instead of one tiny DMA per tile;
  * only the vector-indexed DMAs use SWDGE (GpSimd builds their descriptors); no compute is ever placed on GpSimd
    (casts/evacuations are pinned to Vector or Scalar, stream_shuffle_broadcast is gone), so GpSimd only generates
    descriptors;
  * explicit rotating SBUF buffer pools (nbuf) so loads of tile k+1.. overlap the compute/stores of tile k;
  * gather_cast / scatter_rmw use a "group-interleaved" tile layout: within a group of G tiles (G*128 positions)
    partition p holds positions base + p*G + j, j < G.  Every per-partition HBM access of a group is then one
    contiguous G*D run (one static DMA loads all G tiles' rows / ids, one store writes all G tiles' fp8 rows).
    Any partition of positions into 128-row tiles is valid for the scatter's in-tile dedupe, so semantics hold;
  * scatter_rmw: fp8 rows feed the TensorE matmul directly (bf16 stationary x fp8 moving; no cast pass), equal-id
    matrix built from a stride-0 broadcast DMA of the ids (no GpSimd shuffle), per-tile [128,1] bookkeeping
    vectorised to one [128,G] pass per group, PSUM evacuated on ScalarE with the coefficient folded into the scale.
"""
import nki
import nki.isa as nisa
import nki.language as nl

_P = 128

# scatter lnc modes
LNC_AUTO = -1   # LNC_COLS under a grid, LNC_NONE otherwise
LNC_NONE = 0
LNC_COLS = 1
LNC_IDS = 2

# add_rows cast modes (fp8 input only)
CAST_VECTOR = 0   # every fp8->bf16 cast on VectorE
CAST_ALT = 1      # alternate VectorE / ScalarE per block
CAST_NONE = 2     # no cast: dma_compute reads the fp8 SBUF rows directly (fp32 inside the DMA engine)

_HW = nisa.dge_mode.hwdge
_SW = nisa.dge_mode.swdge
_LOAD_ENG = (nisa.engine.sync, nisa.engine.scalar)


def _prog():
    if nl.program_ndim() != 0:
        return nl.program_id(axis=0), nl.num_programs(axes=0)
    return 0, 1


def _pick_group(tiles, want):
    g = 1
    for c in (32, 16, 8, 4, 2):
        if g == 1 and c <= want and tiles % c == 0:
            g = c
    return g


def _finish():
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done


def _load(dst, src, k):
    nisa.dma_copy(dst=dst, src=src, dge_mode=_HW, engine=_LOAD_ENG[k % 2])


def _store(dst, src):
    nisa.dma_copy(dst=dst, src=src, dge_mode=_HW, engine=nisa.engine.sync)


def _cast(dst, src, k, alt, scale=None):
    """dst = src (* scale) with a dtype change, on VectorE (k even or alt == 0) or ScalarE (k odd, alt == 1)."""
    if alt and k % 2 == 1:
        sc = 1.0
        if scale is not None:
            sc = scale
        nisa.activation(dst=dst, op=nl.copy, data=src, scale=sc)
    elif scale is None:
        nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)
    else:
        nisa.tensor_scalar(dst=dst, data=src, op0=nl.multiply, operand0=scale, engine=nisa.engine.vector)


# ---------------------------------------------------------------------------------------------------------------
# olt_gather_cast: out[i] = fp8(table[ids[i]])
# ---------------------------------------------------------------------------------------------------------------
@nki.jit
def olt_gather_cast_fast(out, table, ids, group=8, nbuf=3, cast_alt=1):
    """out: bf16-typed [M, D/2] buffer holding fp8 bytes (viewed as fp8 [M, D]); table bf16 [R + 128, D];
    ids int32 [M]. Per program: one HWDGE load of all its ids; per tile one SWDGE row gather (128 x D) into a
    group buffer; per group of G tiles one engine cast (alternating Vector/Scalar) and one contiguous store."""
    o8 = out.view(nl.float8_e4m3)
    M, D = o8.shape
    pid, npr = _prog()
    T = M // _P
    assert T * _P == M and T % npr == 0, "M must be a multiple of 128 * programs"
    Tp = T // npr
    G = _pick_group(Tp, group)
    NG = Tp // G
    t0 = pid * Tp
    # idx[p, g*G + j] = ids[(t0 + g*G)*128 + p*G + j]
    idx = nl.ndarray((_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx.ap(pattern=[[Tp, _P], [G, NG], [1, G]], offset=0),
                  src=ids.ap(pattern=[[G, _P], [G * _P, NG], [1, G]], offset=t0 * _P), dge_mode=_HW)
    gb = []
    ob = []
    for s in range(nbuf):
        gb.append(nl.ndarray((_P, G * D), dtype=table.dtype, buffer=nl.sbuf))
        ob.append(nl.ndarray((_P, G * D), dtype=nl.float8_e4m3, buffer=nl.sbuf))
    for g in range(NG):
        s = g % nbuf
        for j in range(G):
            c = g * G + j
            nisa.dma_copy(dst=gb[s][0:_P, j * D:(j + 1) * D],
                          src=table.ap(pattern=[[D, _P], [1, D]], offset=0, vector_offset=idx[0:_P, c:c + 1],
                                       indirect_dim=0),
                          dge_mode=_SW)
        _cast(ob[s], gb[s], g, cast_alt)
        base = (t0 + g * G) * _P
        _store(o8.ap(pattern=[[G * D, _P], [1, G * D]], offset=base * D), ob[s])
    return _finish()


# ---------------------------------------------------------------------------------------------------------------
# olt_add_rows: logits[pos[i], j*D + c] += got[j*n + i, c]
# ---------------------------------------------------------------------------------------------------------------
@nki.jit
def olt_add_rows_fast(logits, got, pos, fp8=False, cb=8192, nbuf=3, cast=CAST_ALT):
    """Per (tile of 128 positions, block of cb vocabulary columns): one strided HWDGE load of the W*cb/V rank
    blocks, an optional engine cast fp8 -> bf16 (alternating engines), one vector-indexed DMA read-modify-write.
    Blocks keep SBUF small enough for nbuf-deep pipelining (v25 held a whole 32768-wide row: no overlap)."""
    N, V = logits.shape
    g8 = got
    if fp8:
        g8 = got.view(nl.float8_e4m3)
    M, D = g8.shape
    W = V // D
    n = M // W
    pid, npr = _prog()
    T = n // _P
    assert T * _P == n and T % npr == 0, "positions per chunk must be a multiple of 128 * programs"
    Tp = T // npr
    t0 = pid * Tp
    CB = V
    if cb < V:
        CB = cb
    assert V % CB == 0 and CB % D == 0
    NB = V // CB
    JB = CB // D
    idx = nl.ndarray((_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, _P], [_P, Tp]], offset=t0 * _P), dge_mode=_HW)
    need_cast = False
    if fp8 and cast != CAST_NONE:
        need_cast = True
    alt = 0
    if cast == CAST_ALT:
        alt = 1
    rb = []
    cbuf = []
    for s in range(nbuf):
        rb.append(nl.ndarray((_P, CB), dtype=g8.dtype, buffer=nl.sbuf))
        if need_cast:
            cbuf.append(nl.ndarray((_P, CB), dtype=logits.dtype, buffer=nl.sbuf))
    k = 0
    for t in range(Tp):
        for b in range(NB):
            s = k % nbuf
            _load(rb[s], g8.ap(pattern=[[D, _P], [n * D, JB], [1, D]], offset=(b * JB * n + (t0 + t) * _P) * D), k)
            src = rb[s]
            if need_cast:
                _cast(cbuf[s], rb[s], k, alt)
                src = cbuf[s]
            view = logits.ap(pattern=[[V, _P], [1, CB]], offset=b * CB, vector_offset=idx[0:_P, t:t + 1],
                             indirect_dim=0)
            nisa.dma_compute(dst=view, srcs=[view, src], reduce_op=nl.add)
            k += 1
    return _finish()


# ---------------------------------------------------------------------------------------------------------------
# olt_take_rows: out[j*n + i, c] = grad[pos[i], j*D + c]  (* gscale, fp8 when gscale != 1)
# ---------------------------------------------------------------------------------------------------------------
@nki.jit
def olt_take_rows_fast(out, grad, pos, gscale=1.0, cb=8192, nbuf=3, cast_alt=1):
    """Per (tile, block of cb columns): one SWDGE gather of 128 x cb, an engine scale+cast to fp8 when gscale != 1
    (alternating Vector/Scalar), one strided HWDGE store into the rank-major send layout."""
    N, V = grad.shape
    fp8 = gscale != 1.0
    o = out
    if fp8:
        o = out.view(nl.float8_e4m3)
    M, D = o.shape
    n = pos.shape[0]
    pid, npr = _prog()
    T = n // _P
    assert T * _P == n and T % npr == 0, "positions per chunk must be a multiple of 128 * programs"
    Tp = T // npr
    t0 = pid * Tp
    CB = V
    if cb < V:
        CB = cb
    assert V % CB == 0 and CB % D == 0
    NB = V // CB
    JB = CB // D
    idx = nl.ndarray((_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, _P], [_P, Tp]], offset=t0 * _P), dge_mode=_HW)
    gb = []
    ob = []
    for s in range(nbuf):
        gb.append(nl.ndarray((_P, CB), dtype=grad.dtype, buffer=nl.sbuf))
        if fp8:
            ob.append(nl.ndarray((_P, CB), dtype=o.dtype, buffer=nl.sbuf))
    k = 0
    for t in range(Tp):
        for b in range(NB):
            s = k % nbuf
            nisa.dma_copy(dst=gb[s],
                          src=grad.ap(pattern=[[V, _P], [1, CB]], offset=b * CB, vector_offset=idx[0:_P, t:t + 1],
                                      indirect_dim=0),
                          dge_mode=_SW)
            src = gb[s]
            if fp8:   # |grad * 2**20| <= 64 < 240 for the mean loss: no clamp (as v25)
                _cast(ob[s], gb[s], k, cast_alt, scale=gscale)
                src = ob[s]
            _store(o.ap(pattern=[[D, _P], [n * D, JB], [1, D]], offset=(b * JB * n + (t0 + t) * _P) * D), src)
            k += 1
    return _finish()


# ---------------------------------------------------------------------------------------------------------------
# olt_scatter_rmw: table[ids[i]] += rows[i] (* coef), duplicate ids summed
# ---------------------------------------------------------------------------------------------------------------
@nki.jit
def olt_scatter_rmw_fast(table, ids, rows, coef=None, group=8, nbuf=2, lnc_mode=LNC_AUTO, skip_oob=0,
                         agg_bf16=0, cast_rows=0):
    """table [R + 128, D] bf16 (rows R..R+127 scratch), ids int32 [N], rows [N, D] (bf16, or bf16-typed fp8 bytes
    [N, D/2] when coef is given), coef fp32 [1].

    Per group of G tiles: 3 static HWDGE loads (column ids [128,G], broadcast ids [128,G*128] with partition stride
    0, rows [128, G*D] contiguous per partition), one int->fp32 conversion. Per tile: E = (id_f == id_p) (bf16),
    E*lower, row-sum -> duplicates-before count; per group: first/own/index/scale as [128,G] ops. Per tile: one
    TensorE matmul (E stationary bf16, rows moving fp8/bf16), one ScalarE PSUM evacuation (x first*own*coef), one
    SWDGE dma_compute RMW. skip_oob=1 sends duplicate / not-owned rows to an out-of-bounds index with
    oob_mode=skip (no scratch traffic) instead of to the scratch row R + p. agg_bf16=1 hands the DMA bf16 sums
    (half the SBUF bytes per RMW; one extra bf16 rounding of the update). cast_rows=1 restores the explicit fp8 ->
    bf16 cast of the rows before the matmul (fallback if mixed-dtype matmul is rejected)."""
    fp8 = coef is not None
    r8 = rows
    if fp8:
        r8 = rows.view(nl.float8_e4m3)
    N, D = r8.shape
    R = table.shape[0] - _P
    T = N // _P
    assert T * _P == N
    pid, npr = _prog()
    mode = lnc_mode
    if mode == LNC_AUTO:
        mode = LNC_NONE
        if npr > 1:
            mode = LNC_COLS
    if npr == 1:
        mode = LNC_NONE
    assert npr <= 2 or mode != LNC_IDS
    if mode == LNC_COLS:
        assert D % npr == 0
        Dp = D // npr
        c0 = pid * Dp
    else:
        Dp = D
        c0 = 0
    G = _pick_group(T, group)
    NG = T // G
    H = (R + 1) // 2

    # constants
    tri = nl.ndarray((_P, _P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=tri, pattern=[[1, _P]], offset=0, channel_multiplier=-1)                 # f - p
    lower = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lower, data=tri, op0=nl.less, operand0=0.0, engine=nisa.engine.vector)   # f < p
    sent = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)                           # sentinel row per p
    soff = R
    if skip_oob:
        soff = R + _P
    nisa.iota(dst=sent, pattern=[[0, 1]], offset=soff, channel_multiplier=1)
    if fp8:
        cf = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cf, src=coef.ap(pattern=[[0, _P], [1, 1]], offset=0), dge_mode=_HW)   # broadcast
    oob = nisa.oob_mode.error
    if skip_oob:
        oob = nisa.oob_mode.skip
    agg_dt = nl.float32
    if agg_bf16:
        agg_dt = nl.bfloat16

    idr_i = []
    idr = []
    rws = []
    for s in range(nbuf):
        idr_i.append(nl.ndarray((_P, G * _P), dtype=nl.int32, buffer=nl.sbuf))
        idr.append(nl.ndarray((_P, G * _P), dtype=nl.float32, buffer=nl.sbuf))
        rws.append(nl.ndarray((_P, G * Dp), dtype=r8.dtype, buffer=nl.sbuf))
    psb = []
    for s in range(4):
        psb.append(nl.ndarray((_P, Dp), dtype=nl.float32, buffer=nl.psum))
    k = 0
    for g in range(NG):
        s = g % nbuf
        base = g * G * _P
        # ---- loads (static HWDGE) ----
        idc_i = nl.ndarray((_P, G), dtype=nl.int32, buffer=nl.sbuf)
        _load(idc_i, ids.ap(pattern=[[G, _P], [1, G]], offset=base), 0)                # [p, j] = id(base+p*G+j)
        _load(idr_i[s], ids.ap(pattern=[[0, _P], [1, G * _P]], offset=base), 1)        # every p: the group's ids
        if Dp == D:
            _load(rws[s], r8.ap(pattern=[[G * D, _P], [1, G * D]], offset=base * D), 0)
        else:
            _load(rws[s].ap(pattern=[[G * Dp, _P], [Dp, G], [1, Dp]], offset=0),
                  r8.ap(pattern=[[G * D, _P], [D, G], [1, Dp]], offset=base * D + c0), 0)
        idc = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idc, src=idc_i, engine=nisa.engine.vector)
        nisa.tensor_copy(dst=idr[s], src=idr_i[s], engine=nisa.engine.vector)
        if fp8 and cast_rows:
            rwb = nl.ndarray((_P, G * Dp), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=rwb, op=nl.copy, data=rws[s])
            mov_src = rwb
        else:
            mov_src = rws[s]
        # ---- equal-id matrices and duplicates-before counts ----
        dup = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
        eqs = []
        for j in range(G):
            eq = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
            # tile j's ids along the free axis: idr[s][p, f*G + j] = id(base + f*G + j)
            nisa.tensor_scalar(dst=eq, data=idr[s].ap(pattern=[[G * _P, _P], [G, _P]], offset=j), op0=nl.equal,
                               operand0=idc[0:_P, j:j + 1], engine=nisa.engine.vector)
            el = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=el, data1=eq, data2=lower, op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_reduce(dst=dup[0:_P, j:j + 1], op=nl.add, data=el, axis=1, keepdims=True)
            eqs.append(eq)
        # ---- per-group bookkeeping on [128, G] ----
        valid = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=dup, op0=nl.equal, operand0=0.0, engine=nisa.engine.vector)  # first
        if mode == LNC_IDS:
            own = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
            if pid == 0:
                nisa.tensor_scalar(dst=own, data=idc, op0=nl.less, operand0=float(H), engine=nisa.engine.vector)
            else:
                nisa.tensor_scalar(dst=own, data=idc, op0=nl.greater_equal, operand0=float(H),
                                   engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=valid, data1=valid, data2=own, op=nl.multiply, engine=nisa.engine.vector)
        tmp = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tmp, data=idc, op0=nl.subtract, operand0=sent, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=tmp, data1=tmp, data2=valid, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.add, operand0=sent, engine=nisa.engine.vector)  # id or sentinel
        idx = nl.ndarray((_P, G), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx, src=tmp, engine=nisa.engine.vector)
        if fp8:
            vc = nl.ndarray((_P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=vc, data=valid, op0=nl.multiply, operand0=cf, engine=nisa.engine.vector)
        else:
            vc = valid
        # ---- aggregate, scale, read-modify-write ----
        for j in range(G):
            ps = psb[k % 4]
            # agg[p] = sum_f E[f, p] x_f; accumulate=False: the PSUM tile is reused, never accumulate across tiles
            nisa.nc_matmul(dst=ps, stationary=eqs[j], moving=mov_src[0:_P, j * Dp:(j + 1) * Dp], accumulate=False)
            agg = nl.ndarray((_P, Dp), dtype=agg_dt, buffer=nl.sbuf)
            nisa.activation(dst=agg, op=nl.copy, data=ps, scale=vc[0:_P, j:j + 1])
            view = table.ap(pattern=[[D, _P], [1, Dp]], offset=c0, vector_offset=idx[0:_P, j:j + 1], indirect_dim=0)
            nisa.dma_compute(dst=view, srcs=[view, agg], reduce_op=nl.add, oob_mode=oob)
            k += 1
    return _finish()
