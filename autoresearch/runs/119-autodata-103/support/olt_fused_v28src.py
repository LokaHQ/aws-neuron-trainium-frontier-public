"""Fused OLT exchange kernels: a whole update's OLT all-to-all exchange in ONE NKI launch per rank.

Semantics (same as train_v25.py _OLTAddRows with OLT_FP8, per chunk i, n positions per rank, W ranks, D = V / W):
  forward : send[j*n+k] = fp8(table[ids_all[i, j*n+k]]); all_to_all; logits[pos[i, k], j*D + c] += recv[j*n+k, c]
  backward: send[j*n+k, c] = fp8(dlogits[pos[i, k], j*D + c] * gscale); all_to_all;
            table[ids_all[i, r]] += recv[r] * coef (duplicates summed; rows R..R+127 of table are scratch)

Kernel arguments: ids_all int32 [C, W*n] (chunk-major; row i = all ranks' row ids of chunk i, rank-major, i.e. the
16 tensors of _olt_chunk_rows stacked), pos int32 [C, n]. C, n, W, D are read from the shapes (W = V // D).

Pipelining: the collectives work on internal shared-HBM buffers (collectives cannot read/write kernel IO tensors),
`nbuf` send/recv pairs used round-robin. Emission order per virtual chunk v:  gather(v) -> S[v%nbuf];
all_to_all(S[v%nbuf] -> R[v%nbuf]); add(v-1) from R[(v-1)%nbuf]. NKI collectives are asynchronous instructions
whose inputs/outputs carry tile dependencies (nkilib ring_attention_fwd.py:946-1022 relies on this to overlap
collective_permute with attention), so CC(v) can run while gather(v+1) and add(v-1) execute.

`sub` splits every chunk into `sub` virtual chunks of n/sub positions (smaller buffers, finer pipeline): buffer
size = W * n/sub rows x D bytes (fp8). Defaults: sub=1, nbuf=2 -> 4 x 32 MB internal HBM at n=1024, W=64, D=512.
All loops are Python loops (the tracer unrolls nl.sequential_range anyway, mlir_tracer/__init__.py:213).
"""
import contextlib
import os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

P = 128
# Internal CC buffers: bf16-typed (viewed as fp8 for the DMAs, like the kernel arguments today) by default; set
# OLT_FUSED_INTERNAL_FP8=1 to allocate them as fp8 directly (no view; the collective then moves fp8 tensors).
INTERNAL_FP8 = os.environ.get("OLT_FUSED_INTERNAL_FP8", "0") == "1"
# Rows gathered per fp8 cast + store in the forward gather (fewer, larger stores).
GATHER_GROUP = int(os.environ.get("OLT_FUSED_GATHER_GROUP", "4"))


# ----------------------------------------------------------------------------------------------------------------
# torch-neuronx dispatch helper


@contextlib.contextmanager
def collectives_dispatch():
    """Load the kernel's NEFF with nrt_load_collectives.

    The eager NKI path passes has_collectives=False (torch_neuronx/nki_hop.py:515-522), the lowering ignores the
    argument (python_ops/neuron_nki_call_lowering.py:27-34) and the LoweringResult copies the shared NkiKernel's
    has_collectives attribute (python_ops/torch_mlir/kernel.py:1286, default False). Only has_collectives=True loads
    with nrt_load_collectives(rank, world) (csrc/core/runtime/NRTHandler.cpp:123-131). Flip the flag around the
    call; it matters only on a dispatch-cache miss (first call per shape/constants). OLT_FUSED_NO_CC_PATCH=1 disables.
    """
    if os.environ.get("OLT_FUSED_NO_CC_PATCH", "0") == "1":
        yield
        return
    from torch_neuronx.python_ops.torch_mlir.nki_op_impl import _global_nki_op

    k = _global_nki_op.kernel
    old = k.has_collectives
    k.has_collectives = True
    try:
        yield
    finally:
        k.has_collectives = old


# ----------------------------------------------------------------------------------------------------------------
# helpers (traced inline)


def _cc_buffers(rows, D, nbuf, tag):
    sends, recvs = [], []
    for b in range(nbuf):
        # name= is required on collective src/dst (nkilib collectives.py:31: NCC_IBIR440 DRAM allocation failure)
        if INTERNAL_FP8:
            sends.append(nl.ndarray((rows, D), dtype=nl.float8_e4m3, buffer=nl.shared_hbm, name=f"{tag}_send{b}"))
            recvs.append(nl.ndarray((rows, D), dtype=nl.float8_e4m3, buffer=nl.shared_hbm, name=f"{tag}_recv{b}"))
        else:
            sends.append(nl.ndarray((rows, D // 2), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=f"{tag}_send{b}"))
            recvs.append(nl.ndarray((rows, D // 2), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=f"{tag}_recv{b}"))
    return sends, recvs


def _replica_group(W):
    ranks = []
    for r in range(W):
        ranks.append(r)
    return ReplicaGroup([ranks])


def _f8(t):
    if INTERNAL_FP8:
        return t
    return t.view(nl.float8_e4m3)


def _done():
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done




# ----------------------------------------------------------------------------------------------------------------
# LNC2 (launch as kernel[2](...)): both programs run the kernel body. Work is split by L = nl.num_programs(0) and
# lid = nl.program_id(0) (pattern of nkilib fg_allgather.py:92-93):
#   gather / take : disjoint send-buffer rows (gather: contiguous halves of the 128-row tile groups; take: halves of
#                   the position tiles, each tile writing its rows of every rank block)
#   add           : disjoint logits rows (halves of the position tiles; positions within a chunk are distinct)
#   scatter (RMW) : every program walks every tile (the duplicate aggregation is per-program compute) but owns one
#                   column half of the table (D/L columns): disjoint bytes, so concurrent RMWs on the same row id
#                   from the two programs never touch the same elements; RMW traffic and matmul width are halved.
#   all_to_all    : issued by both programs, exactly as the probe that passed (a2a_probe[2]).
# Cross-program ordering: nisa.core_barrier (nki/isa/_lnc.py:23, semaphore barrier between cores 0 and 1 on the
# given engine; its `data` operand makes it wait for this core's prior accesses to that tensor):
#   before CC(v)        : barrier(send[b]) - both halves of the send buffer are written (neuronx-cc's
#                         sync_before_global_cc pass also inserts a CoreBarrier before every global collective,
#                         nki/compiler/_baremetal_driver.py:384-390; the explicit one does not rely on it), and
#                         barrier(recv[b]) - the other program finished reading recv[b] (add/scatter of v - nbuf)
#                         before CC(v) overwrites it (OLT_FUSED_PRE_CC_BARRIER=0 drops both)
#   after CC(v), before add/scatter(v): barrier(recv[b]) - both programs' collective work into recv[b] is complete
# OLT_FUSED_BARRIER_ENGINE=sync puts the barriers on the Sync engine instead of GpSimd (GpSimd also generates the
# software-DGE descriptors of the indexed gathers, which a waiting barrier would stall).
PRE_CC_BARRIER = os.environ.get("OLT_FUSED_PRE_CC_BARRIER", "1") == "1"
BARRIER_SYNC_ENGINE = os.environ.get("OLT_FUSED_BARRIER_ENGINE", "gpsimd") == "sync"


def _lnc():
    L = nl.num_programs(axes=0)
    lid = 0
    if L > 1:
        lid = nl.program_id(0)
    return L, lid


def _barrier(t, L):
    if L > 1:
        if BARRIER_SYNC_ENGINE:
            nisa.core_barrier(t, (0, 1), engine=nisa.engine.sync)
        else:
            nisa.core_barrier(t, (0, 1))


def _span(count, L, lid):
    """[lo, hi) of this program's contiguous share of range(count)."""
    lo = (count * lid) // L
    hi = (count * (lid + 1)) // L
    return lo, hi


def _fwd_gather(s8, table, ids_all, i, s, n, ns, W, D, K, L, lid):
    """s8[j*ns + k] = fp8(table[ids_all[i, j*n + s*ns + k]]) for the virtual chunk (i, s). Send row g*P + p belongs to
    tile g = j*T + t (T = ns / P tiles per rank block). Groups of K tiles are split between the programs."""
    T = ns // P
    G = W * T
    NG = (G + K - 1) // K
    base = i * W * n + s * ns
    glo, ghi = _span(NG, L, lid)
    for gi in range(glo, ghi):
        g0 = gi * K
        kk = K
        if G - g0 < K:
            kk = G - g0
        rows8 = nl.ndarray((P, kk * D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        for q in range(kk):
            j = (g0 + q) // T
            t = (g0 + q) % T
            idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=ids_all.ap(pattern=[[1, P], [1, 1]], offset=base + j * n + t * P))
            rows = nl.ndarray((P, D), dtype=table.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rows, src=table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=idx, indirect_dim=0),
                          dge_mode=nisa.dge_mode.swdge)
            nisa.tensor_copy(dst=rows8[:, q * D:(q + 1) * D], src=rows)   # engine cast (no casts in indexed DMAs)
        nisa.dma_copy(dst=s8.ap(pattern=[[D, P], [P * D, kk], [1, D]], offset=g0 * P * D), src=rows8)


def _fwd_add(logits, r8, pos, i, s, n, ns, W, D, vsplit, L, lid):
    """logits[pos[i, s*ns + k], j*D + c] += r8[j*ns + k, c] (olt_add_rows with an optional column split); position
    tiles split between the programs."""
    V = W * D
    Wp = W // vsplit
    Vp = Wp * D
    tlo, thi = _span(ns // P, L, lid)
    for t in range(tlo, thi):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, P], [1, 1]], offset=i * n + s * ns + t * P))
        for c in range(vsplit):
            rows = nl.ndarray((P, Vp), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.dma_copy(dst=rows, src=r8.ap(pattern=[[D, P], [ns * D, Wp], [1, D]], offset=t * P * D + c * Wp * ns * D))
            rows_b = nl.ndarray((P, Vp), dtype=logits.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rows_b, src=rows)
            view = logits.ap(pattern=[[V, P], [1, Vp]], offset=c * Vp, vector_offset=idx, indirect_dim=0)
            nisa.dma_compute(dst=view, srcs=[view, rows_b], reduce_op=nl.add)


def _bwd_take(s8, grad, pos, i, s, n, ns, W, D, gscale, vsplit, L, lid):
    """s8[j*ns + k, c] = fp8(grad[pos[i, s*ns + k], j*D + c] * gscale) (olt_take_rows with an optional column split);
    position tiles split between the programs (tile t writes rows j*ns + t*P.. of every block j: disjoint)."""
    V = W * D
    Wp = W // vsplit
    Vp = Wp * D
    tlo, thi = _span(ns // P, L, lid)
    for t in range(tlo, thi):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, P], [1, 1]], offset=i * n + s * ns + t * P))
        for c in range(vsplit):
            rows = nl.ndarray((P, Vp), dtype=grad.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rows, src=grad.ap(pattern=[[V, P], [1, Vp]], offset=c * Vp, vector_offset=idx, indirect_dim=0),
                          dge_mode=nisa.dge_mode.swdge)
            # |dlogits| <= 2**-14 for the mean loss, so |grad * 2**20| <= 64 < 448: no clamp (as olt_take_rows)
            rows_o = nl.ndarray((P, Vp), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rows_o, data=rows, op0=nl.multiply, operand0=float(gscale))
            nisa.dma_copy(dst=s8.ap(pattern=[[D, P], [ns * D, Wp], [1, D]], offset=t * P * D + c * Wp * ns * D), src=rows_o)


def _scatter_consts(R, coef):
    """(lower, scratch, cf) of olt_scatter_rmw, built once per kernel (per program)."""
    tri = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=tri, pattern=[[1, P]], offset=0, channel_multiplier=-1)                   # f - p
    lower = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lower, data=tri, op0=nl.less, operand0=0.0)                     # 1 where f < p
    scratch = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=scratch, pattern=[[0, 1]], offset=R, channel_multiplier=1)               # R + p
    cf1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cf1, src=coef.ap(pattern=[[1, 1], [1, 1]], offset=0))
    cf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    stream_shuffle_broadcast(src=cf1, dst=cf)
    return lower, scratch, cf


def _bwd_scatter(table, r8, ids_all, i, s, n, ns, W, D, lower, scratch, cf, L, lid):
    """table[ids_all[i, j*n + s*ns + k'], cols] += r8[j*ns + k', cols] * coef for this program's column half
    cols = [lid*D/L, (lid+1)*D/L); duplicates within a 128-row tile aggregated on TensorE first (olt_scatter_rmw's
    body with the chunk's id offsets)."""
    T = ns // P
    Dh = D // L
    c0 = lid * Dh
    for g in range(W * T):
        j = g // T
        t = g % T
        base = i * W * n + j * n + s * ns + t * P
        idc = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idc, src=ids_all.ap(pattern=[[1, P], [1, 1]], offset=base))
        id1 = nl.ndarray((1, P), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=id1, src=ids_all.ap(pattern=[[P, 1], [1, P]], offset=base))
        id1_f = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=id1_f, src=id1)
        idr_f = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        stream_shuffle_broadcast(src=id1_f, dst=idr_f)
        idc_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idc_f, src=idc)
        eq = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eq, data=idr_f, op0=nl.equal, operand0=idc_f)                    # E[p, f]
        el = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=el, data1=eq, data2=lower, op=nl.multiply)
        dup = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dup, op=nl.add, data=el, axis=1, keepdims=True)
        first = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=first, data=dup, op0=nl.equal, operand0=0.0)
        diff = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=diff, data1=idc_f, data2=scratch, op=nl.subtract)
        nisa.tensor_tensor(dst=diff, data1=diff, data2=first, op=nl.multiply)
        idx_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=idx_f, data1=diff, data2=scratch, op=nl.add)                     # id if first else R + p
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx, src=idx_f)
        eq_b = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eq_b, src=eq)
        rows_in = nl.ndarray((P, Dh), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows_in, src=r8.ap(pattern=[[D, P], [1, Dh]], offset=g * P * D + c0))
        rows_sb = nl.ndarray((P, Dh), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rows_sb, src=rows_in)
        ps = nl.ndarray((P, Dh), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=eq_b, moving=rows_sb)
        agg = nl.ndarray((P, Dh), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=agg, data=ps, op0=nl.multiply, operand0=first, op1=nl.multiply, operand1=cf)
        view = table.ap(pattern=[[D, P], [1, Dh]], offset=c0, vector_offset=idx, indirect_dim=0)
        nisa.dma_compute(dst=view, srcs=[view, agg], reduce_op=nl.add)


def _exchange(send, recv, rg, L):
    if PRE_CC_BARRIER:
        _barrier(send, L)
        _barrier(recv, L)
    ncc.all_to_all(srcs=[send], dsts=[recv], replica_group=rg, collective_dim=0)


# ----------------------------------------------------------------------------------------------------------------
# kernels (launch as kernel[2](...) under LNC2; kernel(...) still works with one program)


@nki.jit
def olt_exchange_fwd(logits, table, ids_all, pos, sub=1, nbuf=2, vsplit=1):
    """All chunks of the OLT forward exchange in one launch; logits [N, V] bf16 updated in place.
    table [R + 128, D] bf16 (this rank's column block), ids_all int32 [C, W*n], pos int32 [C, n]."""
    N, V = logits.shape
    D = table.shape[1]
    W = V // D
    C, n = pos.shape
    ns = n // sub
    L, lid = _lnc()
    rg = _replica_group(W)
    sends, recvs = _cc_buffers(W * ns, D, nbuf, "oltf")
    NV = C * sub
    for v in range(NV + 1):
        if v < NV:
            b = v % nbuf
            i = v // sub
            s = v % sub
            _fwd_gather(_f8(sends[b]), table, ids_all, i, s, n, ns, W, D, GATHER_GROUP, L, lid)
            _exchange(sends[b], recvs[b], rg, L)
        if v >= 1:
            u = v - 1
            i = u // sub
            s = u % sub
            _barrier(recvs[u % nbuf], L)
            _fwd_add(logits, _f8(recvs[u % nbuf]), pos, i, s, n, ns, W, D, vsplit, L, lid)
    return _done()


@nki.jit
def olt_exchange_bwd(table, grad, ids_all, pos, coef, gscale=1048576.0, sub=1, nbuf=2, vsplit=1):
    """All chunks of the OLT backward exchange in one launch; table [R + 128, D] bf16 updated in place
    (rows R..R+127 scratch). grad [N, V] bf16 (dlogits), coef fp32 [1] (= -step / gscale)."""
    N, V = grad.shape
    D = table.shape[1]
    W = V // D
    C, n = pos.shape
    ns = n // sub
    R = table.shape[0] - P
    L, lid = _lnc()
    rg = _replica_group(W)
    sends, recvs = _cc_buffers(W * ns, D, nbuf, "oltb")
    lower, scratch, cf = _scatter_consts(R, coef)
    NV = C * sub
    for v in range(NV + 1):
        if v < NV:
            b = v % nbuf
            i = v // sub
            s = v % sub
            _bwd_take(_f8(sends[b]), grad, pos, i, s, n, ns, W, D, gscale, vsplit, L, lid)
            _exchange(sends[b], recvs[b], rg, L)
        if v >= 1:
            u = v - 1
            i = u // sub
            s = u % sub
            _barrier(recvs[u % nbuf], L)
            _bwd_scatter(table, _f8(recvs[u % nbuf]), ids_all, i, s, n, ns, W, D, lower, scratch, cf, L, lid)
    return _done()


@nki.jit
def a2a_probe(x, world, reps=1):
    """reps back-to-back all_to_alls of x [M, C] (bf16) across `world` ranks inside one kernel (ping-pong between two
    internal buffers). Odd reps -> out = all_to_all(x); even reps -> out = x (all_to_all is an involution on the
    rank x block grid). Timing reps=R vs reps=1 isolates the in-kernel cost per collective."""
    M, Cc = x.shape
    rg = _replica_group(world)
    a = nl.ndarray((M, Cc), dtype=x.dtype, buffer=nl.shared_hbm, name="a2a_a")
    b = nl.ndarray((M, Cc), dtype=x.dtype, buffer=nl.shared_hbm, name="a2a_b")
    out = nl.ndarray((M, Cc), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=a, src=x)   # collectives cannot read/write kernel IO tensors (nkilib collectives.py:34)
    src, dst = a, b
    for _ in range(reps):
        ncc.all_to_all(srcs=[src], dsts=[dst], replica_group=rg, collective_dim=0)
        src, dst = dst, src
    nisa.dma_copy(dst=out, src=src)
    return out


@nki.jit
def copy_probe(x):
    """Same in/out copies as a2a_probe without the collective (subtract from a2a_probe timings)."""
    M, Cc = x.shape
    a = nl.ndarray((M, Cc), dtype=x.dtype, buffer=nl.shared_hbm, name="cp_a")
    out = nl.ndarray((M, Cc), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=a, src=x)
    nisa.dma_copy(dst=out, src=a)
    return out
