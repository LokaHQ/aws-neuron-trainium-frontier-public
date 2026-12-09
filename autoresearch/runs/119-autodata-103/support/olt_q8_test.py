"""119 OLT int8 exchange kernels: device correctness and speed test (64 ranks; each kernel runs on its own core).

Row blocks travel as int8 q with one fp32 scale s per D-column row block (s = max|x| / 127, q = x / s cast to int8):
  olt_gather_q8(q_out, s_out, table, ids)          forward, owner: gather table rows by ids and quantize
  olt_add_rows_q8(logits, q, s, pos)               forward, receiver: dequantize and add the full rows into logits[pos]
  olt_take_rows_q8(q_out, s_out, grad, pos)        backward, sender: take grad rows at pos into the send layout, quantized
  olt_scatter_q8(table, ids, q, s)                 backward, owner: dequantize and add into table[ids] (duplicates summed)
Checks: int8 all-to-all (exactness, time vs bf16), and each kernel against its bf16 torch reference. Usage: torchrun ..."""
import time

import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.distributed as dist
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

P = 128


def _quant_rows(rows_f, q_dst, s_dst, ncols):
    """rows_f fp32 [P, ncols] -> q_dst int8 [P, ncols], s_dst fp32 [P, 1] (per-partition scale)."""
    ab = nl.ndarray((P, ncols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ab, op=nl.abs, data=rows_f)
    amax = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=amax, op=nl.maximum, data=ab, axis=1, keepdims=True)
    nisa.tensor_scalar(dst=s_dst, data=amax, op0=nl.maximum, operand0=1e-30, op1=nl.multiply, operand1=1.0 / 127.0)
    inv = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=s_dst)                                              # 127 / max|x|
    qf = nl.ndarray((P, ncols), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qf, data=rows_f, op0=nl.multiply, operand0=inv)
    nisa.tensor_copy(dst=q_dst, src=qf)


@nki.jit
def olt_gather_q8(q_out, s_out, table, ids):
    M, D = q_out.shape
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    for t in nl.sequential_range(M // P):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, P], [1, 1]], offset=t * P))
        rows = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=idx, indirect_dim=0),
                      dge_mode=nisa.dge_mode.swdge)
        q = nl.ndarray((P, D), dtype=nl.int8, buffer=nl.sbuf)
        s = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        _quant_rows(rows, q, s, D)
        nisa.dma_copy(dst=q_out[t * P:(t + 1) * P, 0:D], src=q)
        nisa.dma_copy(dst=s_out[t * P:(t + 1) * P, 0:1], src=s)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done


@nki.jit
def olt_add_rows_q8(logits, q, s, pos):
    N, V = logits.shape
    M, D = q.shape
    W = V // D
    n = M // W
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    for t in nl.sequential_range(n // P):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, P], [1, 1]], offset=t * P))
        qt = nl.ndarray((P, V), dtype=nl.int8, buffer=nl.sbuf)
        nisa.dma_copy(dst=qt, src=q.ap(pattern=[[D, P], [n * D, W], [1, D]], offset=t * P * D))
        st = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=s.ap(pattern=[[1, P], [n, W]], offset=t * P))
        rows = nl.ndarray((P, V), dtype=logits.dtype, buffer=nl.sbuf)
        for j in range(W):
            nisa.tensor_scalar(dst=rows[0:P, j * D:(j + 1) * D], data=qt[0:P, j * D:(j + 1) * D], op0=nl.multiply,
                               operand0=st.ap(pattern=[[W, P], [1, 1]], offset=j))
        view = logits.ap(pattern=[[V, P], [1, V]], offset=0, vector_offset=idx, indirect_dim=0)
        nisa.dma_compute(dst=view, srcs=[view, rows], reduce_op=nl.add)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done


@nki.jit
def olt_take_rows_q8(q_out, s_out, grad, pos):
    N, V = grad.shape
    M, D = q_out.shape
    W = V // D
    n = pos.shape[0]
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    for t in nl.sequential_range(n // P):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, P], [1, 1]], offset=t * P))
        rows = nl.ndarray((P, V), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=grad.ap(pattern=[[V, P], [1, V]], offset=0, vector_offset=idx, indirect_dim=0),
                      dge_mode=nisa.dge_mode.swdge)
        qt = nl.ndarray((P, V), dtype=nl.int8, buffer=nl.sbuf)
        st = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(W):
            sj = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            _quant_rows(rows[0:P, j * D:(j + 1) * D], qt[0:P, j * D:(j + 1) * D], sj, D)
            nisa.tensor_copy(dst=st[0:P, j:j + 1], src=sj)
        nisa.dma_copy(dst=q_out.ap(pattern=[[D, P], [n * D, W], [1, D]], offset=t * P * D), src=qt)
        nisa.dma_copy(dst=s_out.ap(pattern=[[1, P], [n, W]], offset=t * P), src=st)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done


@nki.jit
def olt_scatter_q8(table, ids, q, s):
    """table [R + 128, D] (scratch rows R..R+127); rows = q * s; same aggregation as olt_scatter_rmw."""
    N, D = q.shape
    R = table.shape[0] - P
    T = N // P
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    tri = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=tri, pattern=[[1, P]], offset=0, channel_multiplier=-1)
    lower = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lower, data=tri, op0=nl.less, operand0=0.0)
    scratch = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=scratch, pattern=[[0, 1]], offset=R, channel_multiplier=1)
    for t in nl.sequential_range(T):
        base = t * P
        idc = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idc, src=ids.ap(pattern=[[1, P], [1, 1]], offset=base))
        id1 = nl.ndarray((1, P), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=id1, src=ids.ap(pattern=[[P, 1], [1, P]], offset=base))
        id1_f = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=id1_f, src=id1)
        idr_f = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        stream_shuffle_broadcast(src=id1_f, dst=idr_f)
        idc_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idc_f, src=idc)
        eq = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eq, data=idr_f, op0=nl.equal, operand0=idc_f)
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
        nisa.tensor_tensor(dst=idx_f, data1=diff, data2=scratch, op=nl.add)
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx, src=idx_f)
        eq_b = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eq_b, src=eq)
        qt = nl.ndarray((P, D), dtype=nl.int8, buffer=nl.sbuf)
        nisa.dma_copy(dst=qt, src=q[base:base + P, 0:D])
        st = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=s[base:base + P, 0:1])
        rows_sb = nl.ndarray((P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rows_sb, data=qt, op0=nl.multiply, operand0=st)
        ps = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=eq_b, moving=rows_sb)
        agg = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=agg, data=ps, op0=nl.multiply, operand0=first)
        view = table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=idx, indirect_dim=0)
        nisa.dma_compute(dst=view, srcs=[view, agg], reduce_op=nl.add)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done


def main():
    dist.init_process_group("neuron")
    dev = torch.device("neuron")
    W, rank = dist.get_world_size(), dist.get_rank()
    R, D, V, N = 221807, 512, 32768, 16384
    n = N // 16
    M = W * n
    sync = torch.neuron.synchronize
    g = torch.Generator().manual_seed(rank)

    def timed(fn, reps=6):
        fn(); sync(); fn(); sync()
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        return (time.perf_counter() - t) / reps * 1000
    out = {}
    # 1. int8 all-to-all
    q8 = torch.randint(-127, 128, (M, D), generator=g, dtype=torch.int8).to(dev)
    r8 = torch.empty_like(q8)
    b16 = torch.randn(M, D, generator=g).to(torch.bfloat16).to(dev)
    rb = torch.empty_like(b16)
    try:
        dist.all_to_all_single(r8, q8)
        sync()
        ref = torch.empty_like(q8)
        out["int8 all_to_all ms"] = timed(lambda: dist.all_to_all_single(r8, q8))
        mine = q8.cpu().view(W, n, D)
        out["int8 a2a block-from-self exact"] = float(torch.equal(r8.cpu().view(W, n, D)[rank], mine[rank]))
    except Exception as e:  # noqa: BLE001
        out["int8 all_to_all ms"] = float("nan")
        if rank == 0:
            print("int8 all_to_all failed:", repr(e)[:200], flush=True)
    out["bf16 all_to_all ms"] = timed(lambda: dist.all_to_all_single(rb, b16))
    # 2. forward: gather_q8 + add_rows_q8 vs bf16 reference (local data)
    table_c = (torch.randn(R + P, D, generator=g) * 2).to(torch.bfloat16)
    ids_c = torch.randint(0, R, (M,), generator=g, dtype=torch.int32)
    table, ids = table_c.to(dev), ids_c.to(dev)
    q_s = torch.empty((M, D), dtype=torch.int8, device=dev)
    s_s = torch.empty((M, 1), dtype=torch.float32, device=dev)
    olt_gather_q8(q_s, s_s, table, ids)
    sync()
    deq = q_s.cpu().float() * s_s.cpu()
    refrows = table_c[ids_c.long()].float()
    out["gather_q8 rel err"] = float((deq - refrows).abs().max() / refrows.abs().max())
    out["gather_q8 ms"] = timed(lambda: olt_gather_q8(q_s, s_s, table, ids))
    out["torch index_select ms"] = timed(lambda: table.index_select(0, ids))
    logits_c = (torch.randn(N, V, generator=g) * 2).to(torch.bfloat16)
    logits = logits_c.to(dev)
    pos = torch.arange(3 * n, 4 * n, dtype=torch.int32).to(dev)
    olt_add_rows_q8(logits, q_s, s_s, pos)
    sync()
    want = logits_c.float()
    want[3 * n:4 * n] += deq.view(W, n, D).permute(1, 0, 2).reshape(n, V)
    out["add_rows_q8 max abs err"] = float((logits.cpu().float() - want).abs().max())
    out["add_rows_q8 ms"] = timed(lambda: olt_add_rows_q8(logits, q_s, s_s, pos))
    # 3. backward: take_rows_q8 + scatter_q8
    grad_c = (torch.randn(N, V, generator=g) * 1e-5).to(torch.bfloat16)
    grad = grad_c.to(dev)
    olt_take_rows_q8(q_s, s_s, grad, pos)
    sync()
    tref = grad_c[3 * n:4 * n].float().reshape(n, W, D).permute(1, 0, 2).reshape(M, D)
    tdeq = q_s.cpu().float() * s_s.cpu()
    out["take_rows_q8 rel err"] = float((tdeq - tref).abs().max() / tref.abs().max())
    out["take_rows_q8 ms"] = timed(lambda: olt_take_rows_q8(q_s, s_s, grad, pos))
    tab = torch.zeros((R + P, D), dtype=torch.bfloat16, device=dev)
    olt_scatter_q8(tab, ids, q_s, s_s)
    sync()
    sref = torch.zeros(R + P, D)
    sref.index_add_(0, ids_c.long(), tdeq)
    out["scatter_q8 rel err"] = float((tab.cpu().float()[:R] - sref[:R]).abs().max() / sref.abs().max())
    out["scatter_q8 ms"] = timed(lambda: olt_scatter_q8(tab, ids, q_s, s_s))
    if rank == 0:
        for k, v in out.items():
            print(f"{k}: {v:.4g}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
