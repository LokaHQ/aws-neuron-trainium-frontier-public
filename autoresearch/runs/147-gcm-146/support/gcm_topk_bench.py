#!/usr/bin/env python3
"""(147) one-process device micro-benchmark of top-16 candidate kernel variants on bf16 [16384, 32768] logits."""
import sys
import time
import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


def shard(num):
    if nl.program_ndim() != 0:
        n, i = nl.num_programs(axes=0), nl.program_id(axis=0)
    else:
        n, i = 1, 0
    per = (num + n - 1) // n
    return i * per, max(0, min(per, num - i * per))


@nki.jit
def kern(logits, variant=0):
    N, V = logits.shape
    H = V // 2
    out = nl.ndarray((N, 16), dtype=nl.int32, buffer=nl.shared_hbm)
    ft, nloc = shard(N // P)
    for t in range(nloc):
        r0 = (ft + t) * P
        for h in range(2):
            z = nl.ndarray((P, H), dtype=logits.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=z, src=logits[r0:r0 + P, h * H:(h + 1) * H])
            v8 = nl.ndarray((P, 8), dtype=logits.dtype, buffer=nl.sbuf)
            if variant != 3:
                nisa.max8(dst=v8, src=z)
            i8 = nl.ndarray((P, 8), dtype=nl.uint32, buffer=nl.sbuf)
            if variant == 0:
                nisa.nc_find_index8(dst=i8, data=z, vals=v8)
            elif variant == 1:
                junk = nl.ndarray((P, H), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.nc_match_replace8(dst=junk, data=z, vals=v8, imm=-1e30, dst_idx=i8)
            else:
                nisa.memset(dst=i8, value=0)
            i32 = nl.ndarray((P, 8), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=i32, src=i8)
            nisa.dma_copy(dst=out[r0:r0 + P, h * 8:(h + 1) * 8], src=i32)
    return out


def main():
    dev = torch.device("neuron")
    torch.manual_seed(0)
    n, v = 16384, 32768
    lc = (torch.randn(n, v) * 4).to(torch.bfloat16)
    lg = lc.to(dev)
    zf = lc.float()
    for variant in sys.argv[1:]:
        try:
            vid = {"find": 0, "match": 1, "max8only": 2, "dmaonly": 3}[variant]
            out = kern[2](lg, variant=vid)
            out.cpu()
            t0 = time.monotonic()
            for _ in range(5):
                out = kern[2](lg, variant=vid)
            got = out.cpu()
            dt = (time.monotonic() - t0) / 5
            ok = "n/a"
            if variant not in ("max8only", "dmaonly"):
                bad = 0
                for h in range(2):
                    part = zf[:, h * 16384:(h + 1) * 16384]
                    want = part.topk(8, dim=1).values
                    idx = got[:, h * 8:(h + 1) * 8].long().clamp(0, 16383)
                    vals = part.gather(1, idx)
                    bad += int((~((vals >= want[:, 7:8]).all(1))).sum())
                ok = f"bad rows {bad}"
            print(f"[bench] {variant}: {1000 * dt:.2f} ms per call, {ok}", flush=True)
        except Exception as e:
            print(f"[bench] {variant}: ERROR {type(e).__name__}: {str(e)[:400]}", flush=True)


if __name__ == "__main__":
    main()
