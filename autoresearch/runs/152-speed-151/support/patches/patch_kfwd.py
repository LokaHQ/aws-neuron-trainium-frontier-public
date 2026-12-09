#!/usr/bin/env python3
"""(152 speed4-fwd) PM QKV forward kernels software-pipelined, bit for bit; switches default off (unset = input bit for bit).

Usage: python3 patch_kfwd.py IN.py OUT.py      (prints the output's sha256)

Anchored edits (each anchor must match exactly once; compute-kernel code only, so the patch applies on
train_150s_x4k4.py (eb0e606e) and on autoresearch/runs/151-stack-150/train.py):
  1. kernels lin8rope_gate_fwd_pm_k152 / lin8rope_fwd_pm_k152 (+ _k152_* helpers) inserted before mix_lin8rope_fwd_pm
     (inside the PM `if _NKI_AVAILABLE:` block, after lin8rope_gate_fwd_pm_v2);
  2. switch parsing before class _Fp8QkvRopeGatePM;
  3. _Fp8QkvRopeGatePM.forward's lin8rope_gate_fwd_pm_v2 call and _Fp8QkvRopePM.forward's lin8rope_fwd_pm call dispatch
     to the k152 kernels when on;
  4. r-only mix-norm kernels mix_r_fwd_k152 / mix_r_fwd_w_k152 inserted before mix_norm_fwd_w; the backward recompute
     of r in _MixNorm.backward / _MixNormW.backward (R119_HBM_MIX_RECOMPUTE) dispatches to them when on.

Switches (cfg bit masks, see the kernel block comment; unset or empty = off):
  R152_KFWD_GATE  cfg of lin8rope_gate_fwd_pm_k152 (needs R150_MEMGATE_FWD_V2=1, the kernel it reproduces), within 1|8|32|64|128|512.
                  Recommended 681 (= 1 + 8 + 32 + 128 + 512).
  R152_KFWD_LIN   cfg of lin8rope_fwd_pm_k152, within 1|32|64|128. Recommended 193 (= 1 + 64 + 128).
  R152_KFWD_MIXR  rows per partition per iteration (1..8) of the r-only recompute kernels; unset = the full forward
                  kernel's r (same instructions for r, so bitwise either way).
Every variant keeps each arithmetic instruction of the original kernel (same operands, dtypes, PSUM accumulation
order); only program order / instruction grouping change (bit 8: one wide fp32 multiply + fp32 add per V block in place
of per-head scalar_tensor_tensor, the same two fp32 roundings).
"""
import hashlib
import sys
from pathlib import Path

KBLOCK = r'''
    # ---- (152 KFWD) R152_KFWD_GATE / R152_KFWD_LIN: the PM QKV forward kernels software-pipelined, bit for bit ----
    # lin8rope_gate_fwd_pm_v2 keeps ScalarE and VectorE ~65% busy each (one-core profile: 1.94 ms, ACT 1.24, DVE 1.26,
    # PE 0.99 ms merged active): every 256-token unit runs its GEMM phase (TensorE + PSUM evacuation on ScalarE) and
    # then its RoPE/RMS-norm phase (ScalarE/VectorE only), so the engines wait on each other. These variants keep every
    # arithmetic instruction of lin8rope_gate_fwd_pm_v2 / lin8rope_fwd_pm (same operands, dtypes, PSUM accumulation
    # order, same per-element arithmetic) and change only the program order and instruction grouping. cfg bit mask
    # (compile-time int):
    #   1  pipeline: the GEMM phase of unit u is interleaved (program order) with the RoPE/norm phase of unit u-1
    #      (two ys buffers); the two tiles' gate statistics run step by step together (fewer ACT table loads)
    #   8  gated memory add: one VectorE (m * coef) multiply with coef broadcast over the head's 64 columns (fp32) +
    #      one VectorE add per 512-column V block, instead of one scalar_tensor_tensor per 64-column memory head
    #      (the same fp32 product and fp32 add, then bf16)
    #   32 flatten: all of this program's sequences in one Python-unrolled pipeline (only if B % programs == 0;
    #      otherwise the per-sequence loop, and bit 512 is off)
    #   64 the final rstd scale of all q|k heads on VectorE (no ScalarE heads)
    #   128 q|k GEMM blocks in pairs: two PSUM banks, one ScalarE evacuation instruction for both
    #   512 (with 1 + 32) gate statistics batched per sequence: the next sequence's per-tile sums run one unit per unit,
    #      then one rsqrt / sigmoid / coefficient instruction each for all its tiles (3 ACT table loads per sequence)
    # GpSimd moves were tried and dropped: tensor_tensor on GpSimd fails the walrus verifier (canRunOnEngine), and
    # GpSimd tensor_scalar is bitwise but far too slow (4 heads: +0.24 ms per call).

    def _k152_gate2(gqa, gqb, msa, msb, K, Dh, eps_t, cdb, gb, gca, gcb):
        """_mg_stats_v2 + the gate coefficient of lin8rope_gate_fwd_pm_v2 for two token tiles a, b (same instructions
        per tile), step by step: the two tiles' rsqrt and sigmoid activations are adjacent."""
        KD = K * Dh
        sqxa = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqxa, op=nl.square, data=gqa)
        sqma = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqma, op=nl.square, data=msa)
        proda = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=proda, data1=gqa, data2=msa, op=nl.multiply)
        sqxb = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqxb, op=nl.square, data=gqb)
        sqmb = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqmb, op=nl.square, data=msb)
        prodb = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prodb, data1=gqb, data2=msb, op=nl.multiply)
        ssxa = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        ssma = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        dota = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssxa, op=nl.add, data=sqxa.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssma, op=nl.add, data=sqma.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dota, op=nl.add, data=proda.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        ssxb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        ssmb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        dotb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssxb, op=nl.add, data=sqxb.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssmb, op=nl.add, data=sqmb.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dotb, op=nl.add, data=prodb.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        xra = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        mra = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        xrb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        mrb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xra, op=nl.rsqrt, data=ssxa, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mra, op=nl.rsqrt, data=ssma, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=xrb, op=nl.rsqrt, data=ssxb, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mrb, op=nl.rsqrt, data=ssmb, scale=1.0 / Dh, bias=eps_t)
        sca = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sca, data1=dota, data2=xra, op=nl.multiply)
        nisa.tensor_tensor(dst=sca, data1=sca, data2=mra, op=nl.multiply)
        nisa.tensor_scalar(dst=sca, data=sca, op0=nl.multiply, operand0=1.0 / Dh)
        za = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=za, data1=sca, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
        nisa.tensor_tensor(dst=za, data1=za, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
        scb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=scb, data1=dotb, data2=xrb, op=nl.multiply)
        nisa.tensor_tensor(dst=scb, data1=scb, data2=mrb, op=nl.multiply)
        nisa.tensor_scalar(dst=scb, data=scb, op0=nl.multiply, operand0=1.0 / Dh)
        zb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=zb, data1=scb, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
        nisa.tensor_tensor(dst=zb, data1=zb, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
        siga = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        sigb = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=siga, op=nl.sigmoid, data=za)
        nisa.activation(dst=sigb, op=nl.sigmoid, data=zb)
        nisa.tensor_tensor(dst=gca, data1=siga, data2=gb, op=nl.multiply)
        nisa.tensor_scalar(dst=gca, data=gca, op0=nl.multiply, operand0=2.0)
        nisa.tensor_tensor(dst=gcb, data1=sigb, data2=gb, op=nl.multiply)
        nisa.tensor_scalar(dst=gcb, data=gcb, op0=nl.multiply, operand0=2.0)

    def _k152_gstats(gq, ms, ssx_all, ssm_all, dot_all, t, K, Dh):
        """(512) the per-tile part of _mg_stats_v2 (same instructions): x^2, m^2 (ScalarE), x*m and the three per-head
        sums (VectorE), written to columns [t*K, (t+1)*K) of the batch tiles."""
        KD = K * Dh
        sqx = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqx, op=nl.square, data=gq)
        sqm = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqm, op=nl.square, data=ms)
        prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=gq, data2=ms, op=nl.multiply)
        nisa.tensor_reduce(dst=ssx_all[0:P_TILE, t * K:(t + 1) * K], op=nl.add,
                           data=sqx.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssm_all[0:P_TILE, t * K:(t + 1) * K], op=nl.add,
                           data=sqm.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dot_all[0:P_TILE, t * K:(t + 1) * K], op=nl.add,
                           data=prod.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)

    def _k152_gfinal(ssx_all, ssm_all, dot_all, gc_out, NTL, K, Dh, eps_t, cdb, gb):
        """(512) the rest of _mg_stats_v2 + the gate coefficient for NTL tiles at once (each instruction elementwise,
        the same per-element arithmetic as the per-tile instructions; cdb / gb broadcast over the tiles)."""
        W = NTL * K
        xr = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        mr = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xr, op=nl.rsqrt, data=ssx_all, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mr, op=nl.rsqrt, data=ssm_all, scale=1.0 / Dh, bias=eps_t)
        sc3 = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sc3, data1=dot_all, data2=xr, op=nl.multiply)
        nisa.tensor_tensor(dst=sc3, data1=sc3, data2=mr, op=nl.multiply)
        nisa.tensor_scalar(dst=sc3, data=sc3, op0=nl.multiply, operand0=1.0 / Dh)
        z = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data1=sc3.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data2=cdb.ap(pattern=[[2 * K, P_TILE], [0, NTL], [1, K]], offset=0),
                           op=nl.multiply)
        nisa.tensor_tensor(dst=z.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data1=z.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data2=cdb.ap(pattern=[[2 * K, P_TILE], [0, NTL], [1, K]], offset=K),
                           op=nl.add)
        sig = nl.ndarray((P_TILE, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sig, op=nl.sigmoid, data=z)
        nisa.tensor_tensor(dst=gc_out.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data1=sig.ap(pattern=[[W, P_TILE], [K, NTL], [1, K]], offset=0), data2=gb.ap(pattern=[[K, P_TILE], [0, NTL], [1, K]], offset=0),
                           op=nl.multiply)
        nisa.tensor_scalar(dst=gc_out, data=gc_out, op0=nl.multiply, operand0=2.0)

    def _k152_gseq_part(x, qsrc, mem, b, blk0, blk1, ssx_all, ssm_all, dot_all, T, K, KD, KH, Dh, G):
        """(512) gate statistics of units blk0..blk1-1 of sequence b (its own loads of the query and memory rows)."""
        for blk in range(blk0, blk1):
            row0 = b * T + blk * _L8_P * G
            gq2 = nl.ndarray((_L8_P, G * KD), dtype=x.dtype, buffer=nl.sbuf)
            if qsrc != None:  # noqa: E711
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=gq2,
                              src=qsrc.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
            else:
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=gq2,
                              src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
            mg2 = nl.ndarray((_L8_P, G * KD), dtype=mem.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=mg2,
                          src=mem.ap(pattern=[[KD, _L8_P], [_L8_P * KD, G], [1, KD]], offset=row0 * KD))
            for j in range(G):
                _k152_gstats(gq2[0:_L8_P, j * KD:(j + 1) * KD], mg2[0:_L8_P, j * KD:(j + 1) * KD], ssx_all, ssm_all,
                             dot_all, blk * G + j, KH, Dh)

    def _k152_xt(xs4, j, K, KB, x_dtype):
        """x^T (fp8, scaled) of token tile j of the unit, as in lin8rope_gate_fwd_pm_v2."""
        xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
        for g0 in range(0, KB, 8):
            m = min(8, KB - g0)
            tpx = nl.ndarray((_L8_P, 8, _L8_P), dtype=x_dtype, buffer=nl.psum)
            for i in range(m):
                kb = g0 + i
                nisa.nc_transpose(dst=tpx[0:_L8_P, i, 0:_L8_P],
                                  data=xs4[0:_L8_P, j * K + kb * _L8_P:j * K + (kb + 1) * _L8_P],
                                  engine=nisa.engine.tensor)
            nisa.activation(dst=xt[0:_L8_P, g0:g0 + m, 0:_L8_P], op=nl.copy,
                            data=tpx[0:_L8_P, 0:m, 0:_L8_P], scale=_L8_X_SCALE)
        return xt

    def _k152_gemm(ys, xt, wt, sc, cv, lm, vs4, ms4, gsrc, gps, goff, j, nb0, nb1, has_ve, C, N3, V0, KB, KD, KH, Dh, G,
                   cfg):
        """GEMM blocks nb0..nb1-1 of tile j + PSUM evacuation (+ value mix) + gated memory, as in lin8rope_gate_fwd_pm_v2."""
        for nb in range(nb0, nb1):
            # (128) q|k blocks in pairs: two PSUM banks, one ScalarE evacuation over both (same per-element op)
            pair1 = (cfg & 128) != 0 and (nb - nb0) % 2 == 0 and nb + 1 < nb1 and (nb + 2) * 512 <= V0
            pair2 = (cfg & 128) != 0 and (nb - nb0) % 2 == 1 and (nb + 1) * 512 <= V0
            c0 = j * N3 + nb * 512
            if pair1:
                ps2 = nl.ndarray((_L8_P, 2, 512), dtype=nl.float32, buffer=nl.psum)
                for i2 in range(2):
                    for s in range(KB // 2):
                        nisa.nc_matmul(dst=ps2[0:_L8_P, i2, 0:512], stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                       moving=wt[0:_L8_P, 2 * s:2 * s + 2, (nb + i2) * 512:(nb + i2 + 1) * 512],
                                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
                nisa.activation(dst=ys.ap(pattern=[[G * N3, _L8_P], [512, 2], [1, 512]], offset=c0), op=nl.copy,
                                data=ps2, scale=sc[0:_L8_P, 1:2])
            if not pair1 and not pair2:
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(KB // 2):
                    nisa.nc_matmul(dst=ps, stationary=xt[0:_L8_P, 2 * s:2 * s + 2, 0:_L8_P],
                                   moving=wt[0:_L8_P, 2 * s:2 * s + 2, nb * 512:(nb + 1) * 512],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=s > 0)
            if pair1 or pair2:
                pass
            elif has_ve and nb * 512 >= V0:
                j0 = nb * 512 - V0
                nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps, scale=cv)
                nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, c0:c0 + 512],
                                          data=vs4[0:_L8_P, j * C + j0:j * C + j0 + 512],
                                          op0=nl.multiply, operand0=lm[0:_L8_P, 1:2],
                                          op1=nl.add, operand1=ys[0:_L8_P, c0:c0 + 512])
            else:
                nisa.activation(dst=ys[0:_L8_P, c0:c0 + 512], op=nl.copy, data=ps,
                                scale=sc[0:_L8_P, 1:2])
            vb = nb * 512 - V0
            if 0 <= vb < KD:
                h0 = vb // Dh
                h1 = min(KH, (vb + 512) // Dh)
                if cfg & 8:
                    nh = h1 - h0
                    cs = c0 + h0 * Dh - vb
                    tmp = nl.ndarray((_L8_P, nh * Dh), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=tmp.ap(pattern=[[nh * Dh, _L8_P], [Dh, nh], [1, Dh]], offset=0),
                                       data1=ms4.ap(pattern=[[G * KD, _L8_P], [Dh, nh], [1, Dh]],
                                                    offset=j * KD + h0 * Dh),
                                       data2=gsrc.ap(pattern=[[gps, _L8_P], [1, nh], [0, Dh]], offset=goff + h0),
                                       op=nl.multiply)
                    nisa.tensor_tensor(dst=ys[0:_L8_P, cs:cs + nh * Dh], data1=tmp,
                                       data2=ys[0:_L8_P, cs:cs + nh * Dh], op=nl.add)
                else:
                    for hh in range(h0, h1):
                        cs = c0 + hh * Dh - vb
                        nisa.scalar_tensor_tensor(dst=ys[0:_L8_P, cs:cs + Dh],
                                                  data=ms4[0:_L8_P, j * KD + hh * Dh:j * KD + (hh + 1) * Dh],
                                                  op0=nl.multiply, operand0=gsrc[0:_L8_P, goff + hh:goff + hh + 1],
                                                  op1=nl.add, operand1=ys[0:_L8_P, cs:cs + Dh])

    def _k152_rope(ys, j, cos_sb, sin_sb, tf, blk, x_dtype, NH, F, D, G, N3):
        """RoPE of tile j of the unit (the v2 call of _qr_rope_bf16)."""
        y = nl.ndarray((_L8_P, F), dtype=x_dtype, buffer=nl.sbuf)
        _qr_rope_bf16(ys, G * N3, D, j * N3, y, NH, cos_sb, sin_sb, tf, (blk * G + j) * D,
                      inverse=False, sum_dtype=x_dtype, sin_engine=_QR_SIN_ENGINE_FWD)
        return y

    def _k152_sumsq(y, NH, F, D, cfg):
        sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=y)
        sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sumsq, op=nl.add,
                           data=sq.ap(pattern=[[F, _L8_P], [D, NH], [1, D]], offset=0), axis=2)
        return sumsq

    def _k152_norm(y, sumsq, out_sb, rstd_sb, eps_sb, j, NH, F, D, G, GD, cfg):
        """rstd of tile j and the normed q|k heads into out_sb, as in lin8rope_gate_fwd_pm_v2."""
        nisa.activation(dst=rstd_sb[0:_L8_P, j * NH:(j + 1) * NH], op=nl.rsqrt,
                        data=sumsq, scale=1.0 / D, bias=eps_sb)
        HV = NH if cfg & 64 else NH - _QR_FWD_SCALARE_HEADS
        nisa.tensor_tensor(dst=_qkv4__v(out_sb, NH * GD, D, 1, GD, HV, j * D, D),
                           data1=_qkv4__v(y, F, F, 1, D, HV, 0, D),
                           data2=_qkv4__col_bcast(rstd_sb, G * NH, NH, 1, HV, j * NH),
                           op=nl.multiply)
        for hh in range(HV, NH):
            o0 = hh * GD + j * D
            cidx = j * NH + hh
            nisa.activation(dst=out_sb[0:_L8_P, o0:o0 + D], op=nl.copy,
                            data=y[0:_L8_P, hh * D:(hh + 1) * D],
                            scale=rstd_sb[0:_L8_P, cidx:cidx + 1])

    def _k152_store_v(ys, v_hbm, pm_off, H, D, G, N3, NT, T, V0):
        nisa.dma_copy(dst=v_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]], offset=pm_off),
                      src=ys.ap(pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0))

    def _k152_store_qk(out_sb, rstd_sb, q_hbm, k_hbm, rstd_hbm, pm_off, row0, H, NH, D, G, GD, NT, T):
        nisa.dma_copy(dst=q_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                      src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD))
        nisa.dma_copy(dst=k_hbm.ap(pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off),
                      src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD))
        nisa.dma_copy(dst=rstd_hbm.ap(pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]], offset=row0 * NH),
                      src=rstd_sb)

    def _k152_qkv_body(q_hbm, k_hbm, v_hbm, rstd_hbm, x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc, cfg):
        """(152 KFWD) body of lin8rope_gate_fwd_pm_k152 (mem given) and lin8rope_fwd_pm_k152 (mem None)."""
        M, K = x.shape
        N3 = w.shape[0]
        C = N3 // 3
        D = _qkv4_HEAD_DIM
        H = C // D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        T = cos.shape[0]
        NT = T // _PM_P
        B = M // T
        n_blk = T // (_L8_P * G)
        KB = K // _L8_P
        NTW = N3 // _L8_P
        NNB = N3 // 512
        has_ve = ve != None  # noqa: E711
        has_gate = mem != None  # noqa: E711
        KD = 0
        KH = 1
        Dh = 1
        if has_gate:
            KD = mem.shape[1]
            KH = g.shape[0]
            Dh = KD // KH
            _qkv4_kernel_assert(KD <= C and 512 % Dh == 0 and (2 * C) % 512 == 0,
                                "the gated memory must fit the V columns in whole heads per 512-column block")
            gb, cdb, eps_g = _mg_setup(g, cd, KH)
        _qkv4_kernel_assert(G == 2, "(152 KFWD) two token tiles per unit")
        _qkv4_kernel_assert(T % (_L8_P * G) == 0, f"T={T} must be a multiple of {_L8_P * G}")

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = 2 * C
        lm = sc
        cv = sc
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cv, data=sc[0:_L8_P, 1:2], op0=nl.multiply, operand0=lm[0:_L8_P, 0:1])
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NTW):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P:(nt + 1) * _L8_P, 0:K])
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_L8_P, 8, _L8_P), dtype=w.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(dst=tp[0:_L8_P, i, 0:_L8_P],
                                      data=wn[0:_L8_P, (g0 + i) * _L8_P:(g0 + i + 1) * _L8_P],
                                      engine=nisa.engine.tensor)
                nisa.activation(dst=wt[0:_L8_P, g0:g0 + m, nt * _L8_P:(nt + 1) * _L8_P], op=nl.copy,
                                data=tp[0:_L8_P, 0:m, 0:_L8_P], scale=sc[0:_L8_P, 0:1])

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, num_progs = _qkv4__program_shard(B)
        pipe = (cfg & 1) != 0
        QA = 4 if cfg & 128 else 3   # interleave split of the q|k GEMM blocks (pairs with bit 128)
        flat = (cfg & 32) != 0 and B % num_progs == 0   # otherwise (e.g. odd eval batches) the per-sequence loop
        n_seq_loop = 1 if flat else seq_count
        n_units = (B // num_progs) * n_blk if flat else n_blk
        bgate = (cfg & 512) != 0 and has_gate and flat and pipe
        NTL = G * n_blk
        if bgate:
            gc_a = nl.ndarray((_L8_P, NTL * KH), dtype=nl.float32, buffer=nl.sbuf)   # sequences 0, 2, ...
            gc_b = nl.ndarray((_L8_P, NTL * KH), dtype=nl.float32, buffer=nl.sbuf)
            gs_a = nl.ndarray((_L8_P, 3 * NTL * KH), dtype=nl.float32, buffer=nl.sbuf)   # ssx | ssm | dot
            gs_b = nl.ndarray((_L8_P, 3 * NTL * KH), dtype=nl.float32, buffer=nl.sbuf)
            W3 = NTL * KH
            _k152_gseq_part(x, qsrc, mem, first_seq, 0, n_blk, gs_a[0:_L8_P, 0:W3], gs_a[0:_L8_P, W3:2 * W3],
                            gs_a[0:_L8_P, 2 * W3:3 * W3], T, K, KD, KH, Dh, G)
            _k152_gfinal(gs_a[0:_L8_P, 0:W3], gs_a[0:_L8_P, W3:2 * W3], gs_a[0:_L8_P, 2 * W3:3 * W3], gc_a, NTL, KH,
                         Dh, eps_g, cdb, gb)

        for seq_idx in nl.affine_range(n_seq_loop):
            ys_a = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # (j, n), units 0, 2, 4, ...
            ys_b = nl.ndarray((_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf)      # units 1, 3, 5, ...
            for uu in range(n_units + (1 if pipe else 0)):
                # stage 1 of unit uu (uu < n_units); stage 2 of unit uu - 1 (pipelined) or of unit uu (v2 order)
                do1 = uu < n_units
                u2 = uu - 1 if pipe else uu
                do2 = u2 >= 0 and u2 < n_units
                if do1:
                    b = first_seq + seq_idx + uu // n_blk
                    blk = uu % n_blk
                    row0 = b * T + blk * _L8_P * G
                    ys = ys_a if uu % 2 == 0 else ys_b
                    xs4 = nl.ndarray((_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf)       # (j, k)
                    nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs4,
                                  src=x.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K))
                    gqs = xs4
                    gst = K
                    if has_gate and qsrc != None:  # noqa: E711
                        qs4 = nl.ndarray((_L8_P, G * KD), dtype=qsrc.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=qs4,
                                      src=qsrc.ap(pattern=[[K, _L8_P], [_L8_P * K, G], [1, KD]], offset=row0 * K))
                        gqs = qs4
                        gst = KD
                    ms4 = xs4
                    if has_gate:
                        ms4 = nl.ndarray((_L8_P, G * KD), dtype=mem.dtype, buffer=nl.sbuf)       # (j, memory value)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=ms4,
                                      src=mem.ap(pattern=[[KD, _L8_P], [_L8_P * KD, G], [1, KD]], offset=row0 * KD))
                    vs4 = xs4
                    if has_ve:
                        vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=vs4,
                                      src=ve.ap(pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]], offset=row0 * C))
                    if bgate:
                        sq_ = uu // n_blk
                        gsa = gc_a if sq_ % 2 == 0 else gc_b
                        gsb = gsa
                        gps = NTL * KH
                        goa = (blk * G) * KH
                        gob = (blk * G + 1) * KH
                        if sq_ + 1 < n_units // n_blk:   # next sequence's gate statistics, one unit per unit
                            gsn = gs_b if sq_ % 2 == 0 else gs_a
                            _k152_gseq_part(x, qsrc, mem, b + 1, blk, blk + 1, gsn[0:_L8_P, 0:W3],
                                            gsn[0:_L8_P, W3:2 * W3], gsn[0:_L8_P, 2 * W3:3 * W3], T, K, KD, KH, Dh, G)
                            if blk == n_blk - 1:
                                _k152_gfinal(gsn[0:_L8_P, 0:W3], gsn[0:_L8_P, W3:2 * W3], gsn[0:_L8_P, 2 * W3:3 * W3],
                                             gc_b if sq_ % 2 == 0 else gc_a, NTL, KH, Dh, eps_g, cdb, gb)
                    elif has_gate:
                        gca = nl.ndarray((_L8_P, KH), dtype=nl.float32, buffer=nl.sbuf)
                        gcb = nl.ndarray((_L8_P, KH), dtype=nl.float32, buffer=nl.sbuf)
                        _k152_gate2(gqs[0:_L8_P, 0:KD], gqs[0:_L8_P, gst:gst + KD],
                                    ms4[0:_L8_P, 0:KD], ms4[0:_L8_P, KD:2 * KD], KH, Dh, eps_g, cdb, gb, gca, gcb)
                        gsa = gca
                        gsb = gcb
                        gps = KH
                        goa = 0
                        gob = 0
                    else:
                        gsa = sc
                        gsb = sc
                        gps = 2
                        goa = 0
                        gob = 0
                if do2:
                    b2 = first_seq + seq_idx + u2 // n_blk
                    blk2 = u2 % n_blk
                    row2 = b2 * T + blk2 * _L8_P * G
                    pm2 = b2 * H * T * D + blk2 * GD
                    ys2 = ys_a if u2 % 2 == 0 else ys_b
                    out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)   # (h, j, d)
                    rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                if do1 and do2 and pipe:
                    # tile a of unit uu (GEMM) interleaved with tile a, then b of unit uu-1 (RoPE/norm)
                    ya = _k152_rope(ys2, 0, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                    xta = _k152_xt(xs4, 0, K, KB, x.dtype)
                    _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, 0, QA, has_ve, C, N3, V0, KB, KD, KH, Dh,
                               G, cfg)
                    ssa = _k152_sumsq(ya, NH, F, D, cfg)
                    _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, QA, 6, has_ve, C, N3, V0, KB, KD, KH, Dh,
                               G, cfg)
                    _k152_norm(ya, ssa, out_sb, rstd_sb, eps_sb, 0, NH, F, D, G, GD, cfg)
                    _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, 6, NNB, has_ve, C, N3, V0, KB, KD, KH,
                               Dh, G, cfg)
                    _k152_store_v(ys2, v_hbm, pm2, H, D, G, N3, NT, T, V0)
                    yb = _k152_rope(ys2, 1, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                    xtb = _k152_xt(xs4, 1, K, KB, x.dtype)
                    _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, 0, QA, has_ve, C, N3, V0, KB, KD, KH, Dh,
                               G, cfg)
                    ssb = _k152_sumsq(yb, NH, F, D, cfg)
                    _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, QA, 6, has_ve, C, N3, V0, KB, KD, KH, Dh,
                               G, cfg)
                    _k152_norm(yb, ssb, out_sb, rstd_sb, eps_sb, 1, NH, F, D, G, GD, cfg)
                    _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, 6, NNB, has_ve, C, N3, V0, KB, KD, KH,
                               Dh, G, cfg)
                    _k152_store_qk(out_sb, rstd_sb, q_hbm, k_hbm, rstd_hbm, pm2, row2, H, NH, D, G, GD, NT, T)
                else:
                    if do1:
                        xta = _k152_xt(xs4, 0, K, KB, x.dtype)
                        _k152_gemm(ys, xta, wt, sc, cv, lm, vs4, ms4, gsa, gps, goa, 0, 0, NNB, has_ve, C, N3, V0, KB, KD, KH,
                                   Dh, G, cfg)
                        xtb = _k152_xt(xs4, 1, K, KB, x.dtype)
                        _k152_gemm(ys, xtb, wt, sc, cv, lm, vs4, ms4, gsb, gps, gob, 1, 0, NNB, has_ve, C, N3, V0, KB, KD, KH,
                                   Dh, G, cfg)
                    if do2:
                        _k152_store_v(ys2, v_hbm, pm2, H, D, G, N3, NT, T, V0)
                        ya = _k152_rope(ys2, 0, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                        ssa = _k152_sumsq(ya, NH, F, D, cfg)
                        _k152_norm(ya, ssa, out_sb, rstd_sb, eps_sb, 0, NH, F, D, G, GD, cfg)
                        yb = _k152_rope(ys2, 1, cos_sb, sin_sb, tf, blk2, x.dtype, NH, F, D, G, N3)
                        ssb = _k152_sumsq(yb, NH, F, D, cfg)
                        _k152_norm(yb, ssb, out_sb, rstd_sb, eps_sb, 1, NH, F, D, G, GD, cfg)
                        _k152_store_qk(out_sb, rstd_sb, q_hbm, k_hbm, rstd_hbm, pm2, row2, H, NH, D, G, GD, NT, T)

    @nki.jit
    def lin8rope_gate_fwd_pm_k152(x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc=None, cfg=1):
        """(152 KFWD) lin8rope_gate_fwd_pm_v2 (same arguments and results, bit for bit) with the cfg schedule above."""
        M, K = x.shape
        D = _qkv4_HEAD_DIM
        H = w.shape[0] // 3 // D
        T = cos.shape[0]
        B = M // T
        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, 2 * H), dtype=nl.float32, buffer=nl.shared_hbm)
        _k152_qkv_body(q_hbm, k_hbm, v_hbm, rstd_hbm, x, w, scales, cos, sin, ve, lam, mem, g, cd, qsrc, cfg)
        return q_hbm, k_hbm, v_hbm, rstd_hbm

    @nki.jit
    def lin8rope_fwd_pm_k152(x, w, scales, cos, sin, ve, lam, cfg=1):
        """(152 KFWD) lin8rope_fwd_pm (same arguments and results, bit for bit) with the cfg schedule above (the gate
        bits 8/512 do nothing here)."""
        M, K = x.shape
        D = _qkv4_HEAD_DIM
        H = w.shape[0] // 3 // D
        T = cos.shape[0]
        B = M // T
        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, 2 * H), dtype=nl.float32, buffer=nl.shared_hbm)
        _k152_qkv_body(q_hbm, k_hbm, v_hbm, rstd_hbm, x, w, scales, cos, sin, ve, lam, None, None, None, None, cfg)
        return q_hbm, k_hbm, v_hbm, rstd_hbm
'''

KBLOCK_MIXR = r'''
    # ---- (152 KFWD) R152_KFWD_MIXR: r-only mix-norm kernels for the backward recompute (R119_HBM_MIX_RECOMPUTE) ----
    # _MixNorm / _MixNormW.backward recompute r with the full forward kernel and drop h and rstd. These kernels run
    # only the r part of _mix_fwd_chunk / _mix_fwd_chunk_w (the same instructions on the same inputs: bit for bit)
    # and skip the h = rms_norm(r) half (one ScalarE pass, one VectorE pass and the h store per row). kk = rows per
    # partition per iteration (elementwise ops: the chunking does not change any value).

    def _k152_mixr_chunk(x, x0, skip, has_skip, wskip, r_out, s_sb, base_row, T, slot0, kk, D):
        F = kk * D
        x_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        _load(x_sb, _rows(x, base_row, T, slot0, kk, D), 0)
        x0_sb = nl.ndarray((P_TILE, F), dtype=x0.dtype, buffer=nl.sbuf)
        _load(x0_sb, _rows(x0, base_row, T, slot0, kk, D), 1)
        if has_skip:
            skip_sb = nl.ndarray((P_TILE, F), dtype=skip.dtype, buffer=nl.sbuf)
            _load(skip_sb, _rows(skip, base_row, T, slot0, kk, D), 0)
            t_sb = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
            if wskip:   # _mix_fwd_chunk_w: x + w*skip
                nisa.scalar_tensor_tensor(dst=t_sb, data=skip_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 2:3],
                                          op1=nl.add, operand1=x_sb)
            else:       # _mix_fwd_chunk: x + skip
                nisa.tensor_tensor(dst=t_sb, data1=x_sb, data2=skip_sb, op=nl.add)
        else:
            t_sb = x_sb
        x0s = nl.ndarray((P_TILE, F), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=x0s, op=nl.copy, data=x0_sb, scale=s_sb[0:P_TILE, 1:2])
        r_sb = nl.ndarray((P_TILE, F), dtype=x.dtype, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=r_sb, data=t_sb, op0=nl.multiply, operand0=s_sb[0:P_TILE, 0:1],
                                  op1=nl.add, operand1=x0s)
        _store(_rows(r_out, base_row, T, slot0, kk, D), r_sb)

    def _k152_mixr_body(x, x0, skip, s, kk, wskip):
        N, D = x.shape
        kernel_assert(N % P_TILE == 0, f"N={N} must be a multiple of {P_TILE}")
        _check_2d("x0", x0, N, D)
        has_skip = skip != None  # noqa: E711
        if has_skip:
            _check_2d("skip", skip, N, D)
        r_out = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        base_row, T, _, _ = _block_layout(N)
        kernel_assert(T > 0, "each SPMD program needs at least one 128-row tile")
        s_sb = _load_scalars3(s) if wskip else _load_scalars(s)
        n_full, K, tail = _chunks(T, kk)
        for chunk_idx in nl.affine_range(n_full):
            _k152_mixr_chunk(x, x0, skip, has_skip, wskip, r_out, s_sb, base_row, T, chunk_idx * K, K, D)
        if tail > 0:
            _k152_mixr_chunk(x, x0, skip, has_skip, wskip, r_out, s_sb, base_row, T, n_full * K, tail, D)
        return r_out

    @nki.jit
    def mix_r_fwd_k152(x, x0, skip, s, kk=2):
        """(152 KFWD) mix_norm_fwd(x, x0, skip, s)[0] (r only, bit for bit)."""
        return _k152_mixr_body(x, x0, skip, s, kk, False)

    @nki.jit
    def mix_r_fwd_w_k152(x, x0, skip, s, kk=2):
        """(152 KFWD) mix_norm_fwd_w(x, x0, skip, s)[0] (r only, bit for bit)."""
        return _k152_mixr_body(x, x0, skip, s, kk, True)
'''


def sub_once(text: str, old: str, new: str, what: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"anchor {what!r} matched {n} times (need exactly 1)")
    return text.replace(old, new)


PARSE = '''# (152 KFWD) R152_KFWD_GATE / R152_KFWD_LIN: cfg masks of lin8rope_gate_fwd_pm_k152 / lin8rope_fwd_pm_k152 (see
# patch_kfwd.py); unset or empty = lin8rope_gate_fwd_pm_v2 / lin8rope_fwd_pm.
def _k152_cfg(name: str, raw: str, allowed: int) -> int:
    """raw = the literal os.environ read at the call site (so the submission freezer can redirect it)."""
    if raw == "":
        return -1
    cfg = int(raw)
    if cfg < 0 or cfg & ~allowed:
        raise ValueError(f"(152 KFWD) {name}={raw!r}: a bit mask within {allowed}")
    if cfg & 512 and (cfg & 33) != 33:
        raise ValueError(f"(152 KFWD) {name}={raw!r}: bit 512 needs bits 1 and 32")
    return cfg


KFWD_GATE152 = _k152_cfg("R152_KFWD_GATE", os.environ.get("R152_KFWD_GATE", ""), 1 | 8 | 32 | 64 | 128 | 512)
KFWD_LIN152 = _k152_cfg("R152_KFWD_LIN", os.environ.get("R152_KFWD_LIN", ""), 1 | 32 | 64 | 128)
KFWD_MIXR152 = _k152_cfg("R152_KFWD_MIXR", os.environ.get("R152_KFWD_MIXR", ""), 15)
if KFWD_MIXR152 == 0 or KFWD_MIXR152 > 8:
    raise ValueError("(152 KFWD) R152_KFWD_MIXR: 1..8 rows per partition per iteration")
if KFWD_GATE152 >= 0 and not MEMGATE_FWD_V2_150:
    raise ValueError("(152 KFWD) R152_KFWD_GATE reproduces lin8rope_gate_fwd_pm_v2: set R150_MEMGATE_FWD_V2=1")


'''


def main() -> int:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text()
    if "lin8rope_gate_fwd_pm_k152" in text:
        raise SystemExit("input already carries the 152 KFWD kernels")
    anchor1 = "    @nki.jit\n    def mix_lin8rope_fwd_pm(x, x0, skip, s, w, scales, cos, sin, ve, lam):\n"
    text = sub_once(text, anchor1, KBLOCK.strip("\n") + "\n\n\n" + anchor1, "def mix_lin8rope_fwd_pm")
    anchor2 = "class _Fp8QkvRopeGatePM(torch.autograd.Function):\n"
    text = sub_once(text, anchor2, PARSE + anchor2, "class _Fp8QkvRopeGatePM")
    old_g = ("        q, k, v, rstd = (lin8rope_gate_fwd_pm_v2 if MEMGATE_FWD_V2_150 else lin8rope_gate_fwd_pm)[2](\n"
             "            x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc)\n")
    new_g = ("        if KFWD_GATE152 >= 0:   # (152 KFWD) R152_KFWD_GATE\n"
             "            q, k, v, rstd = lin8rope_gate_fwd_pm_k152[2](x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc,\n"
             "                                                         KFWD_GATE152)\n"
             "        else:\n"
             "            q, k, v, rstd = (lin8rope_gate_fwd_pm_v2 if MEMGATE_FWD_V2_150 else lin8rope_gate_fwd_pm)[2](\n"
             "                x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc)\n")
    text = sub_once(text, old_g, new_g, "lin8rope_gate_fwd_pm_v2 call")
    old_l = "        q, k, v, rstd = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)\n"
    new_l = ("        if KFWD_LIN152 >= 0:   # (152 KFWD) R152_KFWD_LIN\n"
             "            q, k, v, rstd = lin8rope_fwd_pm_k152[2](x, wb, sc, cos2d, sin2d, ve, lam32, KFWD_LIN152)\n"
             "        else:\n"
             "            q, k, v, rstd = lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)\n")
    text = sub_once(text, old_l, new_l, "lin8rope_fwd_pm call")
    anchor4 = "    @nki.jit\n    def mix_norm_fwd_w(x, x0, skip, s):\n"
    text = sub_once(text, anchor4, KBLOCK_MIXR.strip("\n") + "\n\n\n" + anchor4, "def mix_norm_fwd_w")
    old_m = "            r = mix_norm_fwd[2](x, x0, skip if ctx.has_skip else None, s)[0]\n"
    new_m = ("            if KFWD_MIXR152 > 0:   # (152 KFWD) R152_KFWD_MIXR: r only, same instructions\n"
             "                r = mix_r_fwd_k152[2](x, x0, skip if ctx.has_skip else None, s, KFWD_MIXR152)\n"
             "            else:\n"
             "                r = mix_norm_fwd[2](x, x0, skip if ctx.has_skip else None, s)[0]\n")
    text = sub_once(text, old_m, new_m, "mix_norm_fwd recompute")
    old_w = "            r = mix_norm_fwd_w[2](x, x0, skip, s3)[0]\n"
    new_w = ("            if KFWD_MIXR152 > 0:   # (152 KFWD) R152_KFWD_MIXR\n"
             "                r = mix_r_fwd_w_k152[2](x, x0, skip, s3, KFWD_MIXR152)\n"
             "            else:\n"
             "                r = mix_norm_fwd_w[2](x, x0, skip, s3)[0]\n")
    text = sub_once(text, old_w, new_w, "mix_norm_fwd_w recompute")
    dst.write_text(text)
    print(hashlib.sha256(dst.read_bytes()).hexdigest(), dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
