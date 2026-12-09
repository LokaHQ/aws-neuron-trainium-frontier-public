"""119 OLT NKI "add received rows into the logits" kernel: device correctness and speed test (one NeuronCore).

olt_add_rows(logits, got, pos) adds, in place, logits[pos[i], j*D + c] += got[j*n + i, c] for the all-to-all output
got [W*n, D] (rank-major: block j holds rank j's D columns of this rank's n positions) and pos [n] int32. Per tile of
128 positions: one strided DMA brings all W blocks into SBUF already in vocabulary order [128, W*D], then one DMA
read-modify-write adds the full rows into logits at pos (vector-indexed rows, unique). Replaces the permute copy and
index_add_. Checked against torch (permute + index_add_) and timed. Usage: olt_add_test.py [n]"""
import sys
import time

import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


@nki.jit
def olt_add_rows(logits, got, pos):
    N, V = logits.shape
    M, D = got.shape
    W = V // D
    n = M // W
    done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    for t in nl.sequential_range(n // P):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, P], [1, 1]], offset=t * P))
        rows = nl.ndarray((P, V), dtype=got.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=got.ap(pattern=[[D, P], [n * D, W], [1, D]], offset=t * P * D))
        view = logits.ap(pattern=[[V, P], [1, V]], offset=0, vector_offset=idx, indirect_dim=0)
        nisa.dma_compute(dst=view, srcs=[view, rows], reduce_op=nl.add)
    zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    nisa.dma_copy(dst=done, src=zero)
    return done


@nki.jit
def olt_take_rows(grad, pos, D):
    """out[j*n + i, c] = grad[pos[i], j*D + c]: the all-to-all send layout of this rank's rows at pos (the mirror of
    olt_add_rows). Per tile: one vector-indexed DMA gather of the full rows, one strided DMA store."""
    N, V = grad.shape
    n = pos.shape[0]
    W = V // D
    out = nl.ndarray((W * n, D), dtype=grad.dtype, buffer=nl.shared_hbm)
    for t in nl.sequential_range(n // P):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, P], [1, 1]], offset=t * P))
        rows = nl.ndarray((P, V), dtype=grad.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=grad.ap(pattern=[[V, P], [1, V]], offset=0, vector_offset=idx, indirect_dim=0),
                      dge_mode=nisa.dge_mode.swdge)
        nisa.dma_copy(dst=out.ap(pattern=[[D, P], [n * D, W], [1, D]], offset=t * P * D), src=rows)
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    N, V, W, D = 16384, 32768, 64, 512
    dev = torch.device("neuron")
    g = torch.Generator().manual_seed(0)
    base_c = (torch.randn(N, V, generator=g) * 2).to(torch.bfloat16)
    got_c = torch.randn(W * n, D, generator=g).to(torch.bfloat16)
    pos0 = 3 * n
    pos_c = torch.arange(pos0, pos0 + n, dtype=torch.int32)
    ref = base_c.clone().float()
    ref[pos0:pos0 + n] += got_c.float().view(W, n, D).permute(1, 0, 2).reshape(n, V)
    logits = base_c.to(dev)
    got, pos = got_c.to(dev), pos_c.to(dev)
    olt_add_rows(logits, got, pos)
    torch.neuron.synchronize()
    out = logits.cpu().float()
    err = (out - ref).abs().max().item()
    untouched = torch.equal(out[:pos0], base_c[:pos0].float()) and torch.equal(out[pos0 + n:], base_c[pos0 + n:].float())
    print(f"kernel vs reference: max abs err {err:.3e} (bf16 rounding of sums ~1e-1 at |x|~16); other rows untouched "
          f"{untouched}", flush=True)
    l2 = base_c.to(dev)

    def torch_way():
        part = got.view(W, n, D).permute(1, 0, 2).reshape(n, V)
        l2.index_add_(0, pos, part)

    def timed(fn, reps=10):
        fn(); torch.neuron.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.neuron.synchronize()
        return (time.perf_counter() - t) / reps * 1000
    taken = olt_take_rows(logits, pos, D)
    torch.neuron.synchronize()
    tref = out[pos0:pos0 + n].reshape(n, W, D).permute(1, 0, 2).reshape(W * n, D)
    print(f"take_rows vs reference: exact {torch.equal(taken.cpu().float(), tref)}", flush=True)

    def torch_take():
        return logits.index_select(0, pos).reshape(n, W, D).permute(1, 0, 2).contiguous().view(W * n, D)
    print(f"n={n}: NKI take_rows {timed(lambda: olt_take_rows(logits, pos, D)):.2f} ms | torch index_select+permute "
          f"{timed(torch_take):.2f} ms", flush=True)
    print(f"n={n}: NKI add_rows {timed(lambda: olt_add_rows(logits, got, pos)):.2f} ms | torch permute+index_add_ "
          f"{timed(torch_way):.2f} ms", flush=True)


if __name__ == "__main__":
    main()
