"""CPU checks for 41-width1536: 33-bigram-ve's source at 19 blocks and width 1536 (12 heads of 128), against control 33.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/41-width1536/support/check_candidate.py [--write] [--plan] [--scratch DIR]
--write regenerates train.py from 33's source and the CHANGES below; without it the checks only verify.
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
WORLD = 64

CHANGES = [
    ('                    cur, used = [], 0\n                cur.append((group, param, split))\n                used += param.numel()\n            if cur:\n                chunks.append((unit, cur, (chunk - used) // per))\n',
     '            if len(chunks) <= world:\n                break\n'),
    ('        chunks = []       # (unit, [(group, param, split)], trailing pad units)\n        for unit in sorted(by_unit, key=lambda u: (-u[0] * u[1], u)):\n            per = unit[0] * unit[1]\n            if chunk % per:\n                raise ValueError(f"unit {unit} does not tile chunk {chunk}")\n            cur, used = [], 0\n            # Largest first, so whole-chunk matrices never strand a partial chunk.\n            for group, param, split in sorted(by_unit[unit], key=lambda e: -e[1].numel()):\n                if used + param.numel() > chunk:\n',
     '        # Smallest whole multiple of the largest matrix whose owner chunks fit on the ranks\n        # (27-depth24-fast\'s plan; 19 blocks x 1536 is the deepest width-1536 model that fits one per rank).\n        for multiple in range(1, MUON_CHUNK_MAX_MULTIPLE + 1):\n            chunk = largest * multiple\n            chunks = []       # (unit, [(group, param, split)], trailing pad units)\n            for unit in sorted(by_unit, key=lambda u: (-u[0] * u[1], u)):\n                per = unit[0] * unit[1]\n                if chunk % per:\n                    raise ValueError(f"unit {unit} does not tile chunk {chunk}")\n                cur, used = [], 0\n                # Largest first, so whole-chunk matrices never strand a partial chunk.\n                for group, param, split in sorted(by_unit[unit], key=lambda e: -e[1].numel()):\n                    if used + param.numel() > chunk:\n                        chunks.append((unit, cur, (chunk - used) // per))\n                        cur, used = [], 0\n                    cur.append((group, param, split))\n                    used += param.numel()\n                if cur:\n'),
    ('        chunk = max(p.numel() for _, p, _, _ in units)\n',
     '        largest = max(p.numel() for _, p, _, _ in units)\n'),
    ('        for ni in range(n_tiles):\n            o = nl.ndarray((_PJ_P, C), dtype=nl.bfloat16, buffer=nl.sbuf)\n            for kc in range(C // 512):\n                nisa.activation(dst=o[0:_PJ_P, kc * 512:(kc + 1) * 512], op=nl.copy, data=acc[ni][kc])\n            o32 = nl.ndarray((_PJ_P, C), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.tensor_copy(dst=o32, src=o, engine=nisa.vector_engine)\n            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dw[n0 + ni * _PJ_P:n0 + (ni + 1) * _PJ_P, 0:C], src=o32)\n',
     '            for ni in range(n_tiles):\n                o = nl.ndarray((_PJ_P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)\n                nisa.activation(dst=o, op=nl.copy, data=acc[ni])\n                o32 = nl.ndarray((_PJ_P, 512), dtype=nl.float32, buffer=nl.sbuf)\n                nisa.tensor_copy(dst=o32, src=o, engine=nisa.vector_engine)\n                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,\n                              dst=dw[n0 + ni * _PJ_P:n0 + (ni + 1) * _PJ_P, kc * 512:(kc + 1) * 512], src=o32)\n'),
    ('                row.append(ps)\n            acc.append(row)\n        for bb in range(B):\n            for j in range(NT):\n                row0 = bb * T + j * _PJ_P\n                dys = nl.ndarray((_PJ_P, n_per), dtype=dy.dtype, buffer=nl.sbuf)\n                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, n0:n0 + n_per])\n                xm = nl.ndarray((_PJ_P, H, D), dtype=y.dtype, buffer=nl.sbuf)\n                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,\n                              src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, H], [1, D]], offset=bb * H * T * D + j * D),\n                              engine=nisa.engine.scalar)\n                for ni in range(n_tiles):\n                    for kc in range(C // 512):\n                        nisa.nc_matmul(dst=acc[ni][kc], stationary=dys[0:_PJ_P, ni * _PJ_P:(ni + 1) * _PJ_P],\n                                       moving=xm.ap(pattern=[[H * D, _PJ_P], [1, 512]], offset=kc * 512),\n',
     '                acc.append(ps)\n            for bb in range(B):\n                for j in range(NT):\n                    row0 = bb * T + j * _PJ_P\n                    dys = nl.ndarray((_PJ_P, n_per), dtype=dy.dtype, buffer=nl.sbuf)\n                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dys, src=dy[row0:row0 + _PJ_P, n0:n0 + n_per])\n                    xm = nl.ndarray((_PJ_P, HK, D), dtype=y.dtype, buffer=nl.sbuf)\n                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xm,\n                                  src=y.ap(pattern=[[NT * D, _PJ_P], [T * D, HK], [1, D]],\n                                           offset=bb * H * T * D + kc * HK * T * D + j * D),\n                                  engine=nisa.engine.scalar)\n                    for ni in range(n_tiles):\n                        nisa.nc_matmul(dst=acc[ni], stationary=dys[0:_PJ_P, ni * _PJ_P:(ni + 1) * _PJ_P],\n                                       moving=xm.ap(pattern=[[HK * D, _PJ_P], [1, 512]], offset=0),\n'),
    ('        acc = []\n        for ni in range(n_tiles):\n            row = []\n            for kc in range(C // 512):\n',
     '        HK = 512 // D\n        for kc in range(C // 512):\n            acc = []\n            for ni in range(n_tiles):\n'),
    ('        # ---- weight gradient: dW[n, k] = sum_t dy[t, n] merge(y)[t, k]; program owns n-half ----\n',
     '        # ---- weight gradient: dW[n, k] = sum_t dy[t, n] merge(y)[t, k]; program owns n-half ----\n        # One pass per 512-column block of merge(y): n_tiles fp32 PSUM banks live per pass (4 at width\n        # 1024, 6 at 1536; holding all C // 512 blocks at once needs 18 of the 8 banks at 1536). Every\n        # dW element accumulates the same (bb, j) sequence as before, so results are unchanged.\n'),
    ('                nisa.tensor_copy(dst=dyt, src=tp, engine=nisa.vector_engine)\n',
     '                for g0 in range(0, KB, 8):\n                    m = min(8, KB - g0)\n                    tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=dy.dtype, buffer=nl.psum)\n                    for i in range(m):\n                        nb = g0 + i\n                        nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P], data=dys[0:_PJ_P, nb * _PJ_P:(nb + 1) * _PJ_P],\n                                          engine=nisa.engine.tensor)\n                    nisa.tensor_copy(dst=dyt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tp[0:_PJ_P, 0:m, 0:_PJ_P],\n                                     engine=nisa.vector_engine)\n'),
    ('                tp = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=dy.dtype, buffer=nl.psum)\n                for nb in range(KB):\n                    nisa.nc_transpose(dst=tp[0:_PJ_P, nb, 0:_PJ_P], data=dys[0:_PJ_P, nb * _PJ_P:(nb + 1) * _PJ_P],\n                                      engine=nisa.engine.tensor)\n',
     ''),
    ('                nisa.tensor_copy(dst=xt, src=tx, engine=nisa.vector_engine)\n',
     '                for g0 in range(0, KB, 8):\n                    m = min(8, KB - g0)\n                    tx = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=y.dtype, buffer=nl.psum)\n                    for i in range(m):\n                        nisa.nc_transpose(dst=tx[0:_PJ_P, i, 0:_PJ_P], data=xm[0:_PJ_P, g0 + i, 0:D],\n                                          engine=nisa.engine.tensor)\n                    nisa.tensor_copy(dst=xt[0:_PJ_P, g0:g0 + m, 0:_PJ_P], src=tx[0:_PJ_P, 0:m, 0:_PJ_P],\n                                     engine=nisa.vector_engine)\n'),
    ('                tx = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=y.dtype, buffer=nl.psum)\n                for kb in range(KB):\n                    nisa.nc_transpose(dst=tx[0:_PJ_P, kb, 0:_PJ_P], data=xm[0:_PJ_P, kb, 0:D], engine=nisa.engine.tensor)\n',
     ''),
    ('            tp = nl.ndarray((_PJ_P, KB, _PJ_P), dtype=w.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(dst=tp[0:_PJ_P, kb, 0:_PJ_P], data=wn[0:_PJ_P, kb * _PJ_P:(kb + 1) * _PJ_P],\n                                  engine=nisa.engine.tensor)\n            nisa.tensor_copy(dst=wt[0:_PJ_P, 0:KB, nt * _PJ_P:(nt + 1) * _PJ_P], src=tp, engine=nisa.vector_engine)\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tp = nl.ndarray((_PJ_P, 8, _PJ_P), dtype=w.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(dst=tp[0:_PJ_P, i, 0:_PJ_P],\n                                      data=wn[0:_PJ_P, (g0 + i) * _PJ_P:(g0 + i + 1) * _PJ_P],\n                                      engine=nisa.engine.tensor)\n                nisa.tensor_copy(dst=wt[0:_PJ_P, g0:g0 + m, nt * _PJ_P:(nt + 1) * _PJ_P],\n                                 src=tp[0:_PJ_P, 0:m, 0:_PJ_P], engine=nisa.vector_engine)\n'),
    ('            tp = nl.ndarray((_PM_P, KB, _PM_P), dtype=w.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(dst=tp[0:_PM_P, kb, 0:_PM_P], data=wn[0:_PM_P, kb * _PM_P:(kb + 1) * _PM_P],\n                                  engine=nisa.engine.tensor)\n            nisa.activation(dst=wt[0:_PM_P, 0:KB, nt * _PM_P:(nt + 1) * _PM_P], op=nl.copy, data=tp,\n                            scale=sc[0:_PM_P, 0:1])\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tp = nl.ndarray((_PM_P, 8, _PM_P), dtype=w.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(dst=tp[0:_PM_P, i, 0:_PM_P],\n                                      data=wn[0:_PM_P, (g0 + i) * _PM_P:(g0 + i + 1) * _PM_P],\n                                      engine=nisa.engine.tensor)\n                nisa.activation(dst=wt[0:_PM_P, g0:g0 + m, nt * _PM_P:(nt + 1) * _PM_P], op=nl.copy,\n                                data=tp[0:_PM_P, 0:m, 0:_PM_P], scale=sc[0:_PM_P, 0:1])\n'),
    ('            nisa.tensor_copy(dst=gt[0:_PM_P, g8 * 8:(g8 + 1) * 8, 0:_PM_P], src=tpg)\n',
     '            nisa.tensor_copy(dst=gt[0:_PM_P, g0:g0 + m, 0:_PM_P], src=tpg[0:_PM_P, 0:m, 0:_PM_P])\n'),
    ('            for i in range(8):\n                j = g8 * 8 + i\n',
     '            for i in range(m):\n                j = g0 + i\n'),
    ('        for g8 in range(n_blocks // 8):\n',
     '        for g0 in range(0, n_blocks, 8):\n            m = min(8, n_blocks - g0)\n'),
    ('                           op1=nl.multiply, operand1=7.0 / 240.0)\n',
     '                           op1=nl.multiply, operand1=6.0 / 240.0)\n'),
    ('        cx [128, 1] = amax_p * sc[:, 1] * 7/240, the per-token output descale)."""\n',
     '        cx [128, 1] = amax_p * sc[:, 1] * 6/240, the per-token output descale)."""\n'),
    ('                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)\n                    nisa.activation(dst=xt, op=nl.copy, data=tpx, scale=_L8_X_SCALE)\n                    for nb in range(N3 // 512):\n                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)\n                        for s in range(KB // 2):\n                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],\n                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],\n                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)\n                        c0 = j * N3 + nb * 512\n                        if has_ve and nb * 512 >= V0:\n                            j0 = nb * 512 - V0\n                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)\n                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],\n                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],\n                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],\n                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])\n                        else:\n                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,\n                                            scale=sc[0:_L8_P, 1:2])\n                # v: (p, h, j, d) -> PM, 512 contiguous bytes per (partition, head)\n',
     '                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)\n                    for g0 in range(0, KB, 8):\n                        m = min(8, KB - g0)\n                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)\n                        for i in range(m):\n                            kb = g0 + i\n                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],\n                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],\n                                              engine=nisa.engine.tensor)\n                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,\n                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)\n                    for nb in range(N3 // 512):\n                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)\n                        for s in range(KB // 2):\n                            nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],\n                                           moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],\n                                           perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)\n                        c0 = j * N3 + nb * 512\n                        if has_ve and nb * 512 >= V0:\n                            j0 = nb * 512 - V0\n                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)\n                            nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],\n                                                      data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],\n                                                      op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],\n                                                      op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])\n                        else:\n                            nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,\n                                            scale=sc[0:_L8_P, 1:2])\n                # v: (p, h, j, d) -> PM, 512 contiguous bytes per (partition, head)\n'),
    ('                                  src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))\n                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)\n                for j in range(G):\n                    tpx = nl.ndarray((_L8_P, KB, _L8_P), dtype=x.dtype, buffer=nl.psum)\n                    for kb in range(KB):\n                        nisa.nc_transpose(dst=tpx[0:_L8_P, kb, 0:_L8_P],\n                                          data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],\n                                          engine=nisa.engine.tensor)\n',
     '                                  src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))\n                ys = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n)\n                for j in range(G):\n'),
    ('        for nt in range(NTW):\n            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)\n            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])\n            tp = nl.ndarray((_L8_P, KB, _L8_P), dtype=w.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(dst=tp[0:_L8_P, kb, 0:_L8_P], data=wn[0:_L8_P, kb * _L8_P:(kb + 1) * _L8_P],\n                                  engine=nisa.engine.tensor)\n            nisa.activation(dst=wt[0:_L8_P, 0:KB, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp,\n                            scale=sc[0:_L8_P, 0:1])\n',
     '        for nt in range(NTW):\n            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)\n            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])\n            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],\n                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],\n                                      engine=nisa.engine.tensor)\n                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,\n                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])\n'),
    ('                    nisa.activation(dst=xt, op=nl.copy, data=tpx, scale=_L8_X_SCALE)\n',
     '                    for g0 in range(0, KB, 8):\n                        m = min(8, KB - g0)\n                        tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)\n                        for i in range(m):\n                            kb = g0 + i\n                            nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],\n                                              data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],\n                                              engine=nisa.engine.tensor)\n                        nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,\n                                        data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)\n'),
    ('                    tpx = nl.ndarray((_L8_P, KB, _L8_P), dtype=x.dtype, buffer=nl.psum)\n                    for kb in range(KB):\n                        nisa.nc_transpose(dst=tpx[0:_L8_P, kb, 0:_L8_P],\n                                          data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],\n                                          engine=nisa.engine.tensor)\n',
     ''),
    ('            tp = nl.ndarray((_L8_P, KB, _L8_P), dtype=w.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(dst=tp[0:_L8_P, kb, 0:_L8_P], data=wn[0:_L8_P, kb * _L8_P:(kb + 1) * _L8_P],\n                                  engine=nisa.engine.tensor)\n            nisa.activation(dst=wt[0:_L8_P, 0:KB, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy, data=tp,\n                            scale=sc[0:_L8_P, 0:1])\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],\n                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],\n                                      engine=nisa.engine.tensor)\n                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,\n                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])\n'),
    ('                    nisa.nc_transpose(\n                        dst=tpg[0:_L8_P, i, 0:_L8_P],\n                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.tensor_copy(dst=gt[0:_L8_P, g8 * 8 : (g8 + 1) * 8, 0:_L8_P], src=tpg)\n            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)\n            for kb in range(K // 512):\n                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)\n                for s in range(NT // 2):\n                    nisa.nc_matmul(\n                        dst=ps,\n                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],\n                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],\n                        perf_mode=nisa.matmul_perf_mode.double_row,\n                        accumulate=s > 0,\n                    )\n                nisa.activation(\n                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx\n                )\n            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)\n        return dx\n\n\ndef _ve_qkv_wgrad(dy, x, ve, lam, wb):\n',
     '                    nisa.nc_transpose(\n                        dst=tpg[0:_L8_P, i, 0:_L8_P],\n                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])\n            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)\n            for kb in range(K // 512):\n                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)\n                for s in range(NT // 2):\n                    nisa.nc_matmul(\n                        dst=ps,\n                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],\n                        moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],\n                        perf_mode=nisa.matmul_perf_mode.double_row,\n                        accumulate=s > 0,\n                    )\n                nisa.activation(\n                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx\n                )\n            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)\n        return dx\n\n\ndef _ve_qkv_wgrad(dy, x, ve, lam, wb):\n'),
    ('            )\n            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)\n            nisa.activation(dst=ga, op=nl.abs, data=g)\n            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)\n            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)\n            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.reciprocal(dst=gs, data=gmax)\n            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)\n            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.tensor_scalar(\n                dst=cx,\n                data=gmax,\n                op0=nl.multiply,\n                operand0=sc[0:_L8_P, 1:2],\n                op1=nl.multiply,\n                operand1=7.0 / 240.0,\n            )\n            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)\n            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)\n            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)\n            for g8 in range(NT // 8):\n                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)\n                for i in range(8):\n                    nt = g8 * 8 + i\n',
     '            )\n            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)\n            nisa.activation(dst=ga, op=nl.abs, data=g)\n            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)\n            nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)\n            gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.reciprocal(dst=gs, data=gmax)\n            nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)\n            cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.tensor_scalar(\n                dst=cx,\n                data=gmax,\n                op0=nl.multiply,\n                operand0=sc[0:_L8_P, 1:2],\n                op1=nl.multiply,\n                operand1=6.0 / 240.0,\n            )\n            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)\n            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)\n            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)\n            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).\n            for g0 in range(0, NT, 8):\n                m = min(8, NT - g0)\n                tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=dy.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nt = g0 + i\n'),
    ('            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)\n            nisa.activation(dst=xt, op=nl.copy, data=tpx, scale=_L8_X_SCALE)\n            vs = nl.ndarray((_L8_P, N - V0), dtype=x.dtype, buffer=nl.sbuf)\n',
     '            xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)\n            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(\n                        dst=tpx[0:_L8_P, i, 0:_L8_P],\n                        data=xs[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.activation(dst=xt[0:_L8_P, g0 : g0 + m, 0:_L8_P], op=nl.copy,\n                                data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)\n            vs = nl.ndarray((_L8_P, N - V0), dtype=x.dtype, buffer=nl.sbuf)\n'),
    ('        V0 = 2 * (N // 3)\n        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]\n        for nt in range(NT):\n            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)\n            nisa.dma_copy(\n                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]\n            )\n            tp = nl.ndarray((_L8_P, KB, _L8_P), dtype=w.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(\n                    dst=tp[0:_L8_P, kb, 0:_L8_P],\n                    data=wn[0:_L8_P, kb * _L8_P : (kb + 1) * _L8_P],\n                    engine=nisa.engine.tensor,\n                )\n            nisa.activation(\n                dst=wt[0:_L8_P, 0:KB, nt * _L8_P : (nt + 1) * _L8_P],\n                op=nl.copy,\n                data=tp,\n                scale=sc[0:_L8_P, 0:1],\n            )\n        for mt in nl.affine_range(per // _L8_P):\n            m0 = pid * per + mt * _L8_P\n            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)\n            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _L8_P, 0:K])\n            tpx = nl.ndarray((_L8_P, KB, _L8_P), dtype=x.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(\n                    dst=tpx[0:_L8_P, kb, 0:_L8_P],\n                    data=xs[0:_L8_P, kb * _L8_P : (kb + 1) * _L8_P],\n                    engine=nisa.engine.tensor,\n                )\n',
     '        V0 = 2 * (N // 3)\n        wt = nl.ndarray((_L8_P, KB, N), dtype=_L8_F8, buffer=nl.sbuf)  # [k, kb, n] = W[n, kb*128+k]\n        for nt in range(NT):\n            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)\n            nisa.dma_copy(\n                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]\n            )\n            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(\n                        dst=tp[0:_L8_P, i, 0:_L8_P],\n                        data=wn[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.activation(\n                    dst=wt[0:_L8_P, g0 : g0 + m, nt * _L8_P : (nt + 1) * _L8_P],\n                    op=nl.copy,\n                    data=tp[0:_L8_P, 0:m, 0:_L8_P],\n                    scale=sc[0:_L8_P, 0:1],\n                )\n        for mt in nl.affine_range(per // _L8_P):\n            m0 = pid * per + mt * _L8_P\n            xs = nl.ndarray((_L8_P, K), dtype=x.dtype, buffer=nl.sbuf)\n            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _L8_P, 0:K])\n'),
    ('    return wb, torch.stack([s, 1.0 / (7.0 * s)]).float()\n',
     '    return wb, torch.stack([s, 1.0 / (6.0 * s)]).float()\n'),
    ('                nisa.tensor_copy(dst=gt[0:_L8_P, g8 * 8 : (g8 + 1) * 8, 0:_L8_P], src=tpg)\n',
     '                nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])\n'),
    ('                for i in range(8):\n                    nt = g8 * 8 + i\n',
     '                for i in range(m):\n                    nt = g0 + i\n'),
    ('            for g8 in range(NT // 8):\n',
     '            # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).\n            for g0 in range(0, NT, 8):\n                m = min(8, NT - g0)\n'),
    ('                operand0=sc[0:_L8_P, 1:2],\n                op1=nl.multiply,\n                operand1=7.0 / 240.0,\n',
     '                operand0=sc[0:_L8_P, 1:2],\n                op1=nl.multiply,\n                operand1=6.0 / 240.0,\n'),
    ('            nisa.activation(dst=xt, op=nl.copy, data=tpx, scale=_L8_X_SCALE)\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(\n                        dst=tpx[0:_L8_P, i, 0:_L8_P],\n                        data=xs[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.activation(dst=xt[0:_L8_P, g0 : g0 + m, 0:_L8_P], op=nl.copy,\n                                data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)\n'),
    ('            tpx = nl.ndarray((_L8_P, KB, _L8_P), dtype=x.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(\n                    dst=tpx[0:_L8_P, kb, 0:_L8_P],\n                    data=xs[0:_L8_P, kb * _L8_P : (kb + 1) * _L8_P],\n                    engine=nisa.engine.tensor,\n                )\n',
     ''),
    ('            nisa.activation(\n                dst=wt[0:_L8_P, 0:KB, nt * _L8_P : (nt + 1) * _L8_P],\n                op=nl.copy,\n                data=tp,\n                scale=sc[0:_L8_P, 0:1],\n            )\n',
     ''),
    ('            tp = nl.ndarray((_L8_P, KB, _L8_P), dtype=w.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(\n                    dst=tp[0:_L8_P, kb, 0:_L8_P],\n                    data=wn[0:_L8_P, kb * _L8_P : (kb + 1) * _L8_P],\n                    engine=nisa.engine.tensor,\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(\n                        dst=tp[0:_L8_P, i, 0:_L8_P],\n                        data=wn[0:_L8_P, (g0 + i) * _L8_P : (g0 + i + 1) * _L8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.activation(\n                    dst=wt[0:_L8_P, g0 : g0 + m, nt * _L8_P : (nt + 1) * _L8_P],\n                    op=nl.copy,\n                    data=tp[0:_L8_P, 0:m, 0:_L8_P],\n                    scale=sc[0:_L8_P, 0:1],\n'),
    ('    _L8_X_SCALE = 7.0\n',
     '    _L8_X_SCALE = 6.0\n'),
    ('# same static x7 scale applies; output stays in natural layout for the QKV-RoPE-norm kernel,\n',
     '# same static x6 scale applies; output stays in natural layout for the QKV-RoPE-norm kernel,\n'),
    ('    return a, b, torch.stack([s1, 1.0 / (7.0 * s1), s2, 1.0 / (240.0 * s2)]).float()\n',
     '    return a, b, torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float()\n'),
    ('                nisa.tensor_copy(dst=ht[0:_M8_P, g8 * 8 : (g8 + 1) * 8, 0:_M8_P], src=tph)\n',
     '                nisa.tensor_copy(dst=ht[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])\n'),
    ('                for i in range(8):\n                    nb = g8 * 8 + i\n',
     '                for i in range(m):\n                    nb = g0 + i\n'),
    ('            for g8 in range(HB // 8):\n',
     '            for g0 in range(0, HB, 8):\n                m = min(8, HB - g0)\n'),
    ('                operand1=7.0 / 240.0,\n',
     '                operand1=6.0 / 240.0,\n'),
    ('            # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 7 * sc[1] / 240)\n',
     '            # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 6 * sc[1] / 240)\n'),
    ('            nisa.tensor_copy(dst=gt, src=tpg)\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(\n                        dst=tpg[0:_M8_P, i, 0:_M8_P],\n                        data=gsc[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.tensor_copy(dst=gt[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])\n'),
    ('            tpg = nl.ndarray((_M8_P, KB, _M8_P), dtype=dy.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(\n                    dst=tpg[0:_M8_P, kb, 0:_M8_P],\n                    data=gsc[0:_M8_P, kb * _M8_P : (kb + 1) * _M8_P],\n                    engine=nisa.engine.tensor,\n                )\n',
     ''),
    ('                nisa.tensor_copy(dst=at[0:_M8_P, g * 8 : (g + 1) * 8, 0:_M8_P], src=tpa)\n',
     '                nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])\n'),
    ('                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)\n                for i in range(8):\n                    nb = g * 8 + i\n',
     '                tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nb = g0 + i\n'),
    ('            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]\n            for g in range(HB // 8):\n',
     '            at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]\n            for g0 in range(0, HB, 8):\n                m = min(8, HB - g0)\n'),
    ('            nisa.activation(dst=xt, op=nl.copy, data=tpx, scale=_M8_X_SCALE)\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(\n                        dst=tpx[0:_M8_P, i, 0:_M8_P],\n                        data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,\n                                data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)\n'),
    ('            tpx = nl.ndarray((_M8_P, KB, _M8_P), dtype=x.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(\n                    dst=tpx[0:_M8_P, kb, 0:_M8_P],\n                    data=xs[0:_M8_P, kb * _M8_P : (kb + 1) * _M8_P],\n                    engine=nisa.engine.tensor,\n                )\n',
     ''),
    ('                    data=tp,\n',
     '                    data=tp[0:_M8_P, 0:m, 0:_M8_P],\n'),
    ('                    dst=w2t[0:_M8_P, g * 8 : (g + 1) * 8, jt * _M8_P : (jt + 1) * _M8_P],\n',
     '                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],\n'),
    ('                for i in range(8):\n                    nb = g * 8 + i\n',
     '                for i in range(m):\n                    nb = g0 + i\n'),
    ('            for g in range(HB // 8):\n',
     '            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).\n            for g0 in range(0, HB, 8):\n                m = min(8, HB - g0)\n'),
    ('            nisa.activation(\n                dst=w1t[0:_M8_P, 0:KB, nt * _M8_P : (nt + 1) * _M8_P],\n                op=nl.copy,\n                data=tp,\n                scale=sc[0:_M8_P, 0:1],\n            )\n',
     ''),
    ('            tp = nl.ndarray((_M8_P, KB, _M8_P), dtype=w1.dtype, buffer=nl.psum)\n            for kb in range(KB):\n                nisa.nc_transpose(\n                    dst=tp[0:_M8_P, kb, 0:_M8_P],\n                    data=wn[0:_M8_P, kb * _M8_P : (kb + 1) * _M8_P],\n                    engine=nisa.engine.tensor,\n',
     '            for g0 in range(0, KB, 8):\n                m = min(8, KB - g0)\n                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)\n                for i in range(m):\n                    nisa.nc_transpose(\n                        dst=tp[0:_M8_P, i, 0:_M8_P],\n                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],\n                        engine=nisa.engine.tensor,\n                    )\n                nisa.activation(\n                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],\n                    op=nl.copy,\n                    data=tp[0:_M8_P, 0:m, 0:_M8_P],\n                    scale=sc[0:_M8_P, 0:1],\n'),
    ('    _M8_X_SCALE = 7.0\n',
     '    _M8_X_SCALE = 6.0\n'),
    ("# Scaling: the MLP input is RMS-normed, so |x| <= sqrt(1024) and a static x7 scale bounds it by\n# 224 < 240 (e4m3 max); W1/W2 use per-tensor scales; a = relu(h)^2 uses an exact per-token\n# scale (row max), which factors out of the second GEMM's contraction. The backward stays bf16.\n",
     "# Scaling: the MLP input is RMS-normed, so |x| <= sqrt(C) and a static x6 scale bounds it by\n# 6 * sqrt(1536) = 235 < 240 (e4m3 max; x7 sufficed at width 1024, 224); W1/W2 use per-tensor\n# scales; a = relu(h)^2 uses an exact per-token scale (row max), which factors out of the second\n# GEMM's contraction. The backward stays bf16.\n"),
    ('                tp = nl.ndarray((_HD_P, KB, _HD_P), dtype=xn.dtype, buffer=nl.psum)\n                for kb in range(KB):\n                    nisa.nc_transpose(dst=tp[0:_HD_P, kb, 0:_HD_P],\n                                      data=xs[0:_HD_P, kb * _HD_P:(kb + 1) * _HD_P],\n                                      engine=nisa.engine.tensor)\n                nisa.tensor_copy(dst=xT[0:_HD_P, 0:KB, ti * _HD_P:(ti + 1) * _HD_P], src=tp,\n                                 engine=nisa.vector_engine)\n',
     '                for g0 in range(0, KB, 8):\n                    m = min(8, KB - g0)\n                    tp = nl.ndarray((_HD_P, 8, _HD_P), dtype=xn.dtype, buffer=nl.psum)\n                    for i in range(m):\n                        nisa.nc_transpose(dst=tp[0:_HD_P, i, 0:_HD_P],\n                                          data=xs[0:_HD_P, (g0 + i) * _HD_P:(g0 + i + 1) * _HD_P],\n                                          engine=nisa.engine.tensor)\n                    nisa.tensor_copy(dst=xT[0:_HD_P, g0:g0 + m, ti * _HD_P:(ti + 1) * _HD_P],\n                                     src=tp[0:_HD_P, 0:m, 0:_HD_P], engine=nisa.vector_engine)\n'),
    ('PACKED_COMM = True\n',
     'PACKED_COMM = True\n# Owner chunks may hold up to this many of the largest Muon matrices when one per rank does not fit.\nMUON_CHUNK_MAX_MULTIPLE = 4\n'),
    ('DEPTH = 16\nN_EMBD = 1024\n',
     'DEPTH = 19\nN_EMBD = 1536\n'),
]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_source() -> str:
    text = (CONTROL / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def check_source(plan: dict | None) -> dict:
    assert (RUN / "train.py").read_text() == expected_source(), "source must be 33 plus CHANGES"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "33-bigram-ve at DEPTH 19 and N_EMBD 1536 with width-1536 kernel fixes and 27-depth24-fast's Muon chunk search (CHANGES in this script)",
           "replacements": len(CHANGES), "inference_identical_to_control": True,
           "control_train_sha256": digest(CONTROL / "train.py"), "train_sha256": digest(RUN / "train.py"),
           "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["control_train_sha256"] == plan["control"]["source_sha256"]
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


def build(module, seed: int = 42):
    module.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(seed)
    model = module.GPT(module.build_config())
    model.init_weights()
    return model


def count(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    tables = sum(p.numel() for n, p in model.named_parameters()
                 if n.endswith("wte.weight") or n.startswith("lm_head") or "value_embeds" in n or "ngram_embeds" in n)
    return {"total": total, "tables": tables, "non_table": total - tables}


def check_model(t, c) -> dict:
    tc, cc = dict(vars(t.build_config())), dict(vars(c.build_config()))
    assert (tc.pop("n_layer"), tc.pop("n_head"), tc.pop("n_embd")) == (19, 12, 1536), tc
    assert (cc.pop("n_layer"), cc.pop("n_head"), cc.pop("n_embd")) == (16, 8, 1024), cc
    assert tc == cc, (tc, cc)
    model, control = build(t), build(c)
    assert set(model.state_dict()) - set(control.state_dict()) == {
        k for k in model.state_dict() if any(k.startswith(f"transformer.h.{i}.") for i in range(16, 19))}
    ours, theirs = count(model), count(control)
    rng = np.random.default_rng(4)
    V = model.config.vocab_size
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    model.float()
    model.train()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(5))
    loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss)
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    groups = model.setup_optimizer().param_groups
    cgroups = control.setup_optimizer().param_groups
    lr = {g["kind"] + str(i): g["lr"] for i, g in enumerate(groups)}
    clr = {g["kind"] + str(i): g["lr"] for i, g in enumerate(cgroups)}
    adam_ratio = [lr[k] / clr[k] for k in lr if k.startswith("adamw") and k in clr]
    units = sorted(tuple(g["unit_shape"]) for g in groups if g["kind"] == "anvil")
    assert units == [(1536, 1536), (1536, 4608), (4608, 1536)], units
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed = build(t).setup_optimizer()
    finally:
        t._dp_world_rank = real
    mu = packed._muon
    tables = packed._tables if hasattr(packed, "_tables") else None
    n_tables = len(tables["params"]) if isinstance(tables, dict) and "params" in tables else None
    matrices = 19 * (3 + 1 + 1 + 1)
    assert mu["count"] == 64 and mu["chunk"] == 4608 * 1536, (mu["count"], mu["chunk"])
    assert mu["grad"].dtype == torch.float32 and n_tables == 7, (mu["count"], n_tables)
    return {"passed": True, "config_differs_only_in_depth_heads_width": True,
            "parameters": ours, "control_parameters": theirs, "init_loss": loss.item(),
            "params_without_grad_at_init": missing, "adamw_lr_ratio_vs_control": adam_ratio,
            "matrix_units": [list(u) for u in units], "orthogonalized_matrices": matrices,
            "packed_chunks": mu["count"], "packed_chunk_elements": int(mu["grad"].numel()) if hasattr(mu["grad"], "numel") else None,
            "grad_shard_dtype": str(mu["grad"].dtype), "packed_tables": n_tables}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    with torch.no_grad():
        for i, ng in enumerate(model.ngram_embeds):
            ng.weight.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(11 + i))
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(13))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "width1536"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        import prepare
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            max_abs = (wrapper(ids).float() - model(ids).float()).abs().max().item()
        assert wrapper.model.config.n_embd == 1536 and wrapper.model.config.n_layer == 19
        assert max_abs <= 1e-5 and report["within_cap"], (max_abs, report)
        return {"passed": True, "max_abs_logit_diff": max_abs, "checkpoint_bytes": path.stat().st_size,
                "param_count": report["param_count"], "non_param_bytes": report["non_param_bytes"]}


def main() -> None:
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(expected_source())
        (RUN / "inference.py").write_bytes((CONTROL / "inference.py").read_bytes())
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t = load("candidate41", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    inference = load("inference41", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "model": check_model(t, c),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("41-width1536 CPU checks: PASS")


if __name__ == "__main__":
    main()
