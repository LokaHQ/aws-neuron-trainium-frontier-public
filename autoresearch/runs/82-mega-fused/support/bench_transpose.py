"""Transpose microbenchmark for 82: TensorE nc_transpose vs HWDGE dma_transpose of [128, F] bf16 token tiles.

Usage (repository root, native venv, device idle):
    python3 autoresearch/runs/82-mega-fused/support/bench_transpose.py OUT
Both kernels read x [M, F] bf16 (M = 16,384 rows, F = 4,608: the MLP hidden tile of mlp8_fwd_y), build
xT [128, F/128, 128] per 128-row tile in SBUF and store it, so DMA traffic matches. Correctness is checked
on the CPU simulator against numpy; engine times come from kernel_profile82's NEFF capture path.
Unscored diagnostic: no training, checkpoint or scorer.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import nki
import nki.isa as nisa
import nki.language as nl

P = 128


@nki.jit
def tp_pe(x):
    M, F = x.shape
    FB = F // P
    out = nl.ndarray((M // P, P, FB, P), dtype=x.dtype, buffer=nl.shared_hbm)
    if nl.program_ndim() != 0:
        pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
    else:
        pid, npr = 0, 1
    per = M // npr
    for mt in nl.affine_range(per // P):
        m0 = pid * per + mt * P
        xs = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + P, 0:F])
        xt = nl.ndarray((P, FB, P), dtype=x.dtype, buffer=nl.sbuf)
        for g0 in range(0, FB, 8):
            m = min(8, FB - g0)
            tp = nl.ndarray((P, 8, P), dtype=x.dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(dst=tp[0:P, i, 0:P], data=xs[0:P, (g0 + i) * P:(g0 + i + 1) * P],
                                  engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=xt[0:P, g0:g0 + m, 0:P], src=tp[0:P, 0:m, 0:P])
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=out[m0 // P], src=xt)
    return out


@nki.jit
def tp_dma(x):
    M, F = x.shape
    FB = F // P
    out = nl.ndarray((M // P, P, FB, P), dtype=x.dtype, buffer=nl.shared_hbm)
    if nl.program_ndim() != 0:
        pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
    else:
        pid, npr = 0, 1
    per = M // npr
    for mt in nl.affine_range(per // P):
        m0 = pid * per + mt * P
        xs = nl.ndarray((P, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0:m0 + P, 0:F])
        xt = nl.ndarray((P, FB, P), dtype=x.dtype, buffer=nl.sbuf)
        for r in range(P // 16):
            # src [16 rows, FB, 128 cols] -> dst [128 cols, FB, 16 rows] (permutation (2, 1, 0))
            nisa.dma_transpose(dst=xt[0:P, 0:FB, r * 16:(r + 1) * 16],
                               src=xs.ap(pattern=[[F, 16], [P, FB], [1, P]], offset=r * 16 * F),
                               axes=(2, 1, 0), dge_mode=nisa.dge_mode.hwdge)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=out[m0 // P], src=xt)
    return out


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    M, F = int(os.environ.get("ROWS", "512")), 4608
    import ml_dtypes
    xb = np.random.default_rng(0).standard_normal((M, F)).astype(np.float32).astype(ml_dtypes.bfloat16)
    ref = xb.reshape(M // P, P, F // P, P).transpose(0, 3, 2, 1)
    res = {}
    for name, k in (("tp_pe", tp_pe), ("tp_dma", tp_dma)):
        try:
            got = nki.simulate(k)(xb)
            res[name] = {"sim_equal": bool(np.array_equal(np.asarray(got).astype(np.float32), ref.astype(np.float32)))}
        except Exception as exc:
            res[name] = {"sim_error": repr(exc)[-500:]}
        print(json.dumps({name: res[name]}), flush=True)
    (out / "sim.json").write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
