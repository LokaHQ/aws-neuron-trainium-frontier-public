"""119 OLT NKI scatter-add kernel: device correctness and speed test (one NeuronCore, no collectives).

olt_scatter_rmw(table, ids, rows) adds rows[i] into table[ids[i]] in place for [N] int32 ids with duplicates:
per 128-position tile, E[p, f] = (id_p == id_f) aggregates the tile's equal ids on TensorE (agg = E @ rows, fp32 PSUM),
only each id's first position in the tile writes (later ones get an out-of-bounds index and are skipped), and the
write is a DMA read-modify-write add (fp32 in the DMA engine). Tiles run in sequence (nl.sequential_range), so ids
repeated across tiles are applied one after the other.
Checks the result against an fp32 CPU index_add_ and times it against torch's index_add_ on the device.
Usage: olt_kernel_test.py [N]"""
import sys
import time

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

P = 128


@nki.jit
def olt_scatter_rmw(table, ids, rows):
    """table [R + 128, D]: rows R..R+127 are scratch (a duplicate at partition p writes zeros to row R + p), so every
    read-modify-write gets 128 unique in-bounds rows."""
    N, D = rows.shape
    R = table.shape[0] - P
    T = N // P
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    tri = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=tri, pattern=[[1, P]], offset=0, channel_multiplier=-1)          # f - p
    lower = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=lower, data=tri, op0=nl.less, operand0=0.0)            # 1 where f < p
    scratch = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=scratch, pattern=[[0, 1]], offset=R, channel_multiplier=1)      # R + p
    for t in nl.sequential_range(T):
        base = t * P
        idc = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idc, src=ids.ap(pattern=[[1, P], [1, 1]], offset=base))
        id1 = nl.ndarray((1, P), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=id1, src=ids.ap(pattern=[[P, 1], [1, P]], offset=base))
        id1_f = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=id1_f, src=id1)
        idr_f = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        stream_shuffle_broadcast(src=id1_f, dst=idr_f)                              # every partition: the tile's ids
        idc_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idc_f, src=idc)
        eq = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=eq, data=idr_f, op0=nl.equal, operand0=idc_f)        # E[p, f]
        el = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=el, data1=eq, data2=lower, op=nl.multiply)
        dup = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dup, op=nl.add, data=el, axis=1, keepdims=True)       # equal ids before p
        first = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=first, data=dup, op0=nl.equal, operand0=0.0)          # 1 at an id's first position
        diff = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=diff, data1=idc_f, data2=scratch, op=nl.subtract)
        nisa.tensor_tensor(dst=diff, data1=diff, data2=first, op=nl.multiply)
        idx_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=idx_f, data1=diff, data2=scratch, op=nl.add)         # id if first else R + p
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx, src=idx_f)
        eq_b = nl.ndarray((P, P), dtype=rows.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eq_b, src=eq)
        rows_sb = nl.ndarray((P, D), dtype=rows.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows_sb, src=rows[base:base + P, 0:D])
        ps = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=eq_b, moving=rows_sb)                      # agg[p] = sum_f E[f, p] rows[f]
        agg = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=agg, data=ps, op0=nl.multiply, operand0=first)         # zero at duplicates
        view = table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=idx, indirect_dim=0)
        nisa.dma_compute(dst=view, srcs=[view, agg], reduce_op=nl.add)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 65536
    R, D = 221807, 512
    dev = torch.device("neuron")
    g = torch.Generator().manual_seed(0)
    ids_c = (torch.randint(0, 4000, (N,), generator=g) ** 1.6 % R).to(torch.int32)
    rows_c = (torch.randn(N, D, generator=g) * 1e-3).to(torch.bfloat16)
    print("duplicates: unique ids", int(ids_c.unique().numel()), "of", N, flush=True)
    ref = torch.zeros(R + P, D)
    ref.index_add_(0, ids_c.long(), rows_c.float())
    table = torch.zeros((R + P, D), dtype=torch.bfloat16, device=dev)
    ids, rows = ids_c.to(dev), rows_c.to(dev)
    out = olt_scatter_rmw(table, ids, rows)
    torch.neuron.synchronize()
    got = table.cpu().float()
    print('scratch rows stay zero:', bool((got[R:] == 0).all()), flush=True)
    err = (got[:R] - ref[:R]).abs().max().item()
    scale = ref.abs().max().item()
    print(f"kernel vs fp32 reference: max abs err {err:.3e} (max |ref| {scale:.3e}); ok {err <= 1e-2 * scale}", flush=True)
    ref_b = torch.zeros((R + P, D), dtype=torch.bfloat16, device=dev)
    ref_b.index_add_(0, ids, rows)
    torch.neuron.synchronize()
    print(f"torch index_add_ (bf16) vs fp32 reference: max abs err {(ref_b.cpu().float() - ref).abs().max().item():.3e}",
          flush=True)

    def timed(fn, reps=10):
        fn(); torch.neuron.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.neuron.synchronize()
        return (time.perf_counter() - t) / reps * 1000
    print(f"N={N}: NKI scatter-add {timed(lambda: olt_scatter_rmw(table, ids, rows)):.2f} ms | "
          f"torch index_add_ {timed(lambda: ref_b.index_add_(0, ids, rows)):.2f} ms", flush=True)


if __name__ == "__main__":
    main()
