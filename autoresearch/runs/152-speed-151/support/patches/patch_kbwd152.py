#!/usr/bin/env python3
"""(152 speed4-bwd) backward-kernel speed switches on top of train_150s_x4k4.py (eb0e606e) / run 151's train.py; default
off (unset = the input source bit for bit).

Usage: python3 patch_kbwd152.py IN.py OUT.py      (prints the output's sha256)

Anchored edits (each anchor must match exactly once; kernel/compute code only):
  1. ropenorm_bwd2_pm_k152 (+ cfg/schedule helpers) inserted after ropenorm_bwd2_pm (before the spd2 engine globals);
  2. memgate_bwd_acc2_k152 inserted before the mix_norm_bwd section header;
  3. xsa_merge_bwd_pm_k152 inserted before _PM_MERGE_COPY_ENGINES (after xsa_merge_bwd_pm);
  4. switch parsing + rebinding of the module globals ropenorm_bwd2_pm / memgate_bwd_acc2 / xsa_merge_bwd_pm (looked
     up at call time by their call sites) after the spd2 RNB rebinding.

Switches (integers, unset or empty = off; literal os.environ.get reads at module level):
  R152_KBWD_RN = cfg of ropenorm_bwd2_pm_k152: +1 a = o*negm + do as two chunk-wide VectorE tensor_tensor ops (the
                 per-head scalar_tensor_tensor's two ALU stages, same fp32 roundings) instead of 24 per-head STTs;
                 +2 the rstd scale of heads [0, NH - nact) as one VectorE tensor_tensor with a broadcast rstd column
                 (nact0 = (cfg >> 8) & 255 for the block's tile 0, nact1 = (cfg >> 16) & 255 for tile 1; the other
                 heads keep their ScalarE activation); +4 the block's two token tiles interleaved
                 (P1(0) P2(0) P1(1) P3(0) P2(1) P3(1); P1 dot/negm/a, P2 dz, P3 RoPE^T).
  R152_KBWD_MG = cfg of memgate_bwd_acc2_k152: U = 1 << (cfg & 3) token tiles per loop iteration processed by the
                 same instructions over [128, U, K(, Dh)] tiles (elementwise, so every element sees the identical fp32
                 operation; the accp sums stay one add per tile in tile order), the per-head scalar_tensor_tensor pairs
                 as chunk-wide VectorE tensor_tensor ops with broadcast head columns; +4 also the ScalarE per-head x*a
                 on VectorE (alone it leaves -0 where ScalarE writes +0); +8 (with +4) the following add as
                 (dmt + 0.0) + t2, which reproduces ScalarE's signed zeros.
  R152_KBWD_XSA = cfg of xsa_merge_bwd_pm_k152: +1 two token tiles interleaved phase by phase (VectorE products of
                 both, ScalarE per-head reductions of both, then per tile the VectorE scalars, the dy STTs and the
                 ScalarE t1 -> t2 -> dv chain); every instruction unchanged.
"""
import hashlib
import sys
from pathlib import Path

KBLOCK_RN = r'''
    # ---- (152 KRN) R152_KBWD_RN: ropenorm_bwd2_pm with the per-head VectorE scalar_tensor_tensor replaced by two
    # chunk-wide VectorE tensor_tensor ops (a = fp32(o * negm) then fp32(a + do), the STT's two ALU stages), the
    # rstd scale of the first NH - nact heads as one VectorE tensor_tensor with a broadcast column (the rest per head
    # on ScalarE, as before) and the two token tiles of a block interleaved (P1 = dot/negm/a, P2 = dz, P3 = RoPE^T):
    # P1(0) P2(0) P1(1) P3(0) P2(1) P3(1), so ScalarE's dz of one tile runs while VectorE works on the other.
    def _k152_rn_cfg(cfg, NH):
        """cfg bits: 1 wide a; 2 dz heads [0, NH - nact) on VectorE; 4 interleave the two tiles of a block;
        nact0 = (cfg >> 8) & 255 (tile 0), nact1 = (cfg >> 16) & 255 (tile 1); 0 means all VectorE."""
        wide = (cfg & 1) != 0
        dzv = (cfg & 2) != 0
        inter = (cfg & 4) != 0
        n0 = ((cfg >> 8) & 255) if dzv else NH
        n1 = ((cfg >> 16) & 255) if dzv else NH
        return wide, inter, min(n0, NH), min(n1, NH)

    def _k152_rn_sched(inter, G):
        """step = 8 * phase + tile, in order: phases 1 dot/negm/a, 2 dz, 3 RoPE^T; interleaved P1(0) P2(0) P1(1) P3(0) P2(1) P3(1)."""
        if inter and G == 2:
            return [8, 16, 9, 24, 17, 25]
        out = []
        for jj in range(G):
            out.append(8 + jj)
            out.append(16 + jj)
            out.append(24 + jj)
        return out

    @nki.jit
    def ropenorm_bwd2_pm_k152(dq, dk, dv, q, k, cos, sin, rstd, cfg):
        """(152 KRN) ropenorm_bwd2_pm (dq, dk, dv, q, k PM; dqkv [N, 3C] token-major) with configurable engine split
        and tile interleave; cfg 0 = the original instruction sequence."""
        B, H, T, D = q.shape
        C = H * D
        NH = 2 * H
        F = 2 * C
        G = _QR_G
        GD = G * D
        N = B * T
        NT = T // _PM_P
        n_blk = T // (_PM_P * G)
        wide, inter, nact0, nact1 = _k152_rn_cfg(cfg, NH)
        dqkv_hbm = nl.ndarray((N, 3 * C), dtype=q.dtype, buffer=nl.shared_hbm)
        cos_sb, tf = _pm_load_table(cos, T)
        sin_sb, _ = _pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _PM_P * G
                pm_off = b * H * T * D + blk * GD
                hp = [[NT * D, _PM_P], [T * D, H], [1, GD]]
                do_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)    # (h, j, d)
                o_sb = nl.ndarray((_PM_P, NH * GD), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, 0, GD), src=dq.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(do_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=dk.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, 0, GD), src=q.ap(pattern=hp, offset=pm_off))
                nisa.dma_copy(dst=_qkv4__v(o_sb, NH * GD, 0, 1, GD, H, H * GD, GD), src=k.ap(pattern=hp, offset=pm_off))
                rstd_sb = nl.ndarray((_PM_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)  # (j, h)
                nisa.dma_copy(dst=rstd_sb, src=rstd.ap(pattern=[[NH, _PM_P], [_PM_P * NH, G], [1, NH]], offset=row0 * NH))
                out_sb = nl.ndarray((_PM_P, G * 3 * C), dtype=q.dtype, buffer=nl.sbuf)  # (j, n)
                # dv: PM (p, h, j, d) -> v columns of the token rows (p, j, h, d)
                nisa.dma_copy(dst=out_sb.ap(pattern=[[G * 3 * C, _PM_P], [3 * C, G], [D, H], [1, D]], offset=F),
                              src=dv.ap(pattern=[[NT * D, _PM_P], [D, G], [T * D, H], [1, D]], offset=pm_off))
                a_t = []
                dz_t = []
                for j in range(G):
                    a_t.append(nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf))
                    dz_t.append(nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf))

                negm_t = [None] * G
                sched = _k152_rn_sched(inter, G)
                for step in sched:
                    ph = step // 8
                    j = step % 8
                    a = a_t[j]
                    dz = dz_t[j]
                    if ph == 1:
                        prod = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=_qkv4__v(prod, F, 0, 1, D, NH, 0, D),
                                           data1=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D),
                                           data2=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.multiply)
                        dot = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_reduce(dst=dot, op=nl.add,
                                           data=prod.ap(pattern=[[F, _PM_P], [D, NH], [1, D]], offset=0), axis=2)
                        negm = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / D)
                        negm_t[j] = negm
                        if wide:
                            nisa.tensor_tensor(dst=_qkv4__v(a, F, 0, 1, D, NH, 0, D),
                                               data1=_qkv4__v(o_sb, NH * GD, 0, 1, GD, NH, j * D, D),
                                               data2=_qkv4__col_bcast(negm, NH, 0, 1, NH, 0), op=nl.multiply)
                            nisa.tensor_tensor(dst=_qkv4__v(a, F, 0, 1, D, NH, 0, D),
                                               data1=_qkv4__v(a, F, 0, 1, D, NH, 0, D),
                                               data2=_qkv4__v(do_sb, NH * GD, 0, 1, GD, NH, j * D, D), op=nl.add)
                    elif ph == 2:
                        negm = negm_t[j]
                        nact = nact0 if j == 0 else nact1
                        hv = NH - nact
                        if wide and hv > 0:
                            nisa.tensor_tensor(dst=_qkv4__v(dz, F, 0, 1, D, hv, 0, D),
                                               data1=_qkv4__v(a, F, 0, 1, D, hv, 0, D),
                                               data2=_qkv4__col_bcast(rstd_sb, G * NH, 0, 1, hv, j * NH),
                                               op=nl.multiply)
                        for hh in range(NH):
                            o0 = hh * GD + j * D
                            cidx = j * NH + hh
                            if not wide:
                                nisa.scalar_tensor_tensor(dst=a[0:_PM_P, hh * D:(hh + 1) * D],
                                                          data=o_sb[0:_PM_P, o0:o0 + D],
                                                          op0=nl.multiply, operand0=negm[0:_PM_P, hh:hh + 1],
                                                          op1=nl.add, operand1=do_sb[0:_PM_P, o0:o0 + D])
                            if hh >= hv or not wide:
                                nisa.activation(dst=dz[0:_PM_P, hh * D:(hh + 1) * D], op=nl.copy,
                                                data=a[0:_PM_P, hh * D:(hh + 1) * D],
                                                scale=rstd_sb[0:_PM_P, cidx:cidx + 1])
                    else:
                        tab_off = (blk * G + j) * D
                        _qr_rope_bf16(dz, F, D, 0,
                                      out_sb.ap(pattern=[[G * 3 * C, _PM_P], [1, F]], offset=j * 3 * C),
                                      NH, cos_sb, sin_sb, tf, tab_off, inverse=True, sum_dtype=q.dtype,
                                      sin_engine=_QR_SIN_ENGINE_BWD)
                nisa.dma_copy(dst=dqkv_hbm.ap(pattern=[[3 * C, _PM_P], [_PM_P * 3 * C, G], [1, 3 * C]], offset=row0 * 3 * C),
                              src=out_sb)
        return dqkv_hbm
'''

KBLOCK_MG = r'''
    # ---- (152 KMG) R152_KBWD_MG: memgate_bwd_acc2 with U token tiles per loop iteration processed by the SAME
    # instructions: every per-tile [128, K] vector op, reduce, square and product of memgate_bwd_acc2 runs once over a
    # [128, U, K(, Dh)] tile (elementwise, so each element sees the identical fp32 operation), the accp sums stay one
    # add per tile in tile order, and the per-head scalar_tensor_tensor pairs become chunk-wide VectorE tensor_tensor
    # ops with broadcast head columns (fp32 (m*bm) + dmt, then bf16((dk*coef) + dmt): the STTs' two ALU stages).
    # VectorE pays a large fixed cost per instruction (~0.2 us for a [128, 16] op), which dominated this kernel.
    def _k152_mg_v(t, U, K):
        """[128, U, K] view of a [128, U*K] tile."""
        return t.ap(pattern=[[U * K, P_TILE], [K, U], [1, K]], offset=0)

    def _k152_mg_b(t, ps, off, U, K):
        """[128, U, K] view of K per-head constants at column off of a [128, ps] tile, repeated over U (stride 0)."""
        return t.ap(pattern=[[ps, P_TILE], [0, U], [1, K]], offset=off)

    def _k152_mg_hb(t, UK, Dh):
        """[128, U*K, Dh] view of a [128, U*K] per-(tile, head) column tile, repeated along Dh (stride 0)."""
        return t.ap(pattern=[[UK, P_TILE], [1, UK], [0, Dh]], offset=0)

    def _k152_mg_d4(t, U, K, Dh):
        """[128, U, K, Dh] view of a [128, U*K, Dh] tile (DMA side of the per-tile row loads/stores)."""
        return t.ap(pattern=[[U * K * Dh, P_TILE], [K * Dh, U], [Dh, K], [1, Dh]], offset=0)

    @nki.jit
    def memgate_bwd_acc2_k152(x, mem, dout, g, cd, acc, cfg):
        """(152 KMG) memgate_bwd_acc2 (acc may be None); cfg: U = 1 << (cfg & 3) token tiles per iteration;
        +4 the per-head x*a on VectorE (one broadcast tensor_tensor) instead of U*K ScalarE activations (alone: -0 where
        ScalarE gives +0); +8 (with +4) the next add as (dmt + 0.0) + t2, which reproduces ScalarE's signed zeros."""
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        base_row, T, prog_id, num_progs = _block_layout(N)
        C3 = dout.shape[1]
        V0 = 2 * C if C3 == 3 * C else 0
        U = 1
        for _i in range(cfg & 3):
            U = U * 2
        widex = (cfg & 4) != 0
        canon = widex and (cfg & 8) != 0
        kernel_assert(T % U == 0, "(152 KMG) U must divide the tiles per program")
        UK = U * K
        dmem = nl.ndarray((N, KD), dtype=mem.dtype, buffer=nl.shared_hbm)
        part = nl.ndarray((num_progs * P_TILE, 3 * K), dtype=nl.float32, buffer=nl.shared_hbm)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        accp = nl.ndarray((P_TILE, 3 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=accp, value=0.0)
        for jj in nl.sequential_range(T // U):
            r0 = base_row + jj * U
            xs = nl.ndarray((P_TILE, UK, Dh), dtype=x.dtype, buffer=nl.sbuf)
            _load(_k152_mg_d4(xs, U, K, Dh), x.ap(pattern=[[T * C, P_TILE], [C, U], [Dh, K], [1, Dh]], offset=r0 * C), 0)
            ms = nl.ndarray((P_TILE, UK, Dh), dtype=mem.dtype, buffer=nl.sbuf)
            _load(_k152_mg_d4(ms, U, K, Dh), mem.ap(pattern=[[T * KD, P_TILE], [KD, U], [Dh, K], [1, Dh]], offset=r0 * KD), 1)
            dk = nl.ndarray((P_TILE, UK, Dh), dtype=dout.dtype, buffer=nl.sbuf)
            _load(_k152_mg_d4(dk, U, K, Dh), dout.ap(pattern=[[T * C3, P_TILE], [C3, U], [Dh, K], [1, Dh]], offset=r0 * C3 + V0), 0)
            if acc is not None:
                ab = nl.ndarray((P_TILE, UK, Dh), dtype=acc.dtype, buffer=nl.sbuf)
                _load(_k152_mg_d4(ab, U, K, Dh), acc.ap(pattern=[[T * KD, P_TILE], [KD, U], [Dh, K], [1, Dh]], offset=r0 * KD), 1)
            sqx = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sqx, op=nl.square, data=xs)
            sqm = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sqm, op=nl.square, data=ms)
            prod = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=xs, data2=ms, op=nl.multiply)
            prod2 = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod2, data1=dk, data2=ms, op=nl.multiply)
            ssx = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ssx, op=nl.add, data=sqx, axis=2)
            ssm = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=ssm, op=nl.add, data=sqm, axis=2)
            dot = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dot, op=nl.add, data=prod, axis=2)
            pm = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=pm, op=nl.add, data=prod2, axis=2)
            xr = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            mr = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=xr, op=nl.rsqrt, data=ssx, scale=1.0 / Dh, bias=eps_t)
            nisa.activation(dst=mr, op=nl.rsqrt, data=ssm, scale=1.0 / Dh, bias=eps_t)
            sc = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sc, data1=dot, data2=xr, op=nl.multiply)
            nisa.tensor_tensor(dst=sc, data1=sc, data2=mr, op=nl.multiply)
            nisa.tensor_scalar(dst=sc, data=sc, op0=nl.multiply, operand0=1.0 / Dh)
            z = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(z, U, K), data1=_k152_mg_v(sc, U, K),
                               data2=_k152_mg_b(cdb, 2 * K, 0, U, K), op=nl.multiply)
            nisa.tensor_tensor(dst=_k152_mg_v(z, U, K), data1=_k152_mg_v(z, U, K),
                               data2=_k152_mg_b(cdb, 2 * K, K, U, K), op=nl.add)
            sig = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sig, op=nl.sigmoid, data=z)
            gate = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=gate, data=sig, op0=nl.multiply, operand0=2.0)
            coef = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(coef, U, K), data1=_k152_mg_v(gate, U, K),
                               data2=_k152_mg_b(gb, K, 0, U, K), op=nl.multiply)
            tmp = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp, data1=gate, data2=pm, op=nl.multiply)
            for u in range(U):
                nisa.tensor_tensor(dst=accp[0:P_TILE, 0:K], data1=accp[0:P_TILE, 0:K],
                                   data2=tmp[0:P_TILE, u * K:(u + 1) * K], op=nl.add)
            om = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=om, data=sig, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            dz = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(dz, U, K), data1=_k152_mg_v(pm, U, K),
                               data2=_k152_mg_b(gb, K, 0, U, K), op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=gate, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=om, op=nl.multiply)
            tmp2 = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp2, data1=dz, data2=sc, op=nl.multiply)
            for u in range(U):
                nisa.tensor_tensor(dst=accp[0:P_TILE, K:2 * K], data1=accp[0:P_TILE, K:2 * K],
                                   data2=tmp2[0:P_TILE, u * K:(u + 1) * K], op=nl.add)
            for u in range(U):
                nisa.tensor_tensor(dst=accp[0:P_TILE, 2 * K:3 * K], data1=accp[0:P_TILE, 2 * K:3 * K],
                                   data2=dz[0:P_TILE, u * K:(u + 1) * K], op=nl.add)
            ds = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=_k152_mg_v(ds, U, K), data1=_k152_mg_v(dz, U, K),
                               data2=_k152_mg_b(cdb, 2 * K, 0, U, K), op=nl.multiply)
            nisa.tensor_scalar(dst=ds, data=ds, op0=nl.multiply, operand0=1.0 / Dh)
            a = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=ds, data2=mr, op=nl.multiply)
            bm = nl.ndarray((P_TILE, UK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bm, data1=a, data2=mr, op=nl.multiply)
            nisa.tensor_tensor(dst=bm, data1=bm, data2=sc, op=nl.multiply)
            nisa.tensor_scalar(dst=bm, data=bm, op0=nl.multiply, operand0=-1.0)
            nisa.tensor_tensor(dst=a, data1=a, data2=xr, op=nl.multiply)
            # per-head terms: dmt = x*a (ScalarE per (tile, head) as before, or one VectorE op), then
            # dmt = fp32(m*bm) + dmt and dmo = bf16(fp32(dk*coef) + dmt)
            dmt = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            if widex:
                nisa.tensor_tensor(dst=dmt, data1=xs, data2=_k152_mg_hb(a, UK, Dh), op=nl.multiply)
            else:
                for h in range(UK):
                    nisa.activation(dst=dmt[0:P_TILE, h, 0:Dh], op=nl.copy, data=xs[0:P_TILE, h, 0:Dh],
                                    scale=a[0:P_TILE, h:h + 1])
            t2 = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t2, data1=ms, data2=_k152_mg_hb(bm, UK, Dh), op=nl.multiply)
            if canon:
                # (dmt + 0.0) + t2: the +0.0 maps a -0 product to +0 exactly as ScalarE's activation does
                nisa.scalar_tensor_tensor(dst=dmt, data=dmt, op0=nl.add, operand0=0.0, op1=nl.add, operand1=t2)
            else:
                nisa.tensor_tensor(dst=dmt, data1=t2, data2=dmt, op=nl.add)
            t3 = nl.ndarray((P_TILE, UK, Dh), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t3, data1=dk, data2=_k152_mg_hb(coef, UK, Dh), op=nl.multiply)
            dmo = nl.ndarray((P_TILE, UK, Dh), dtype=mem.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dmo, data1=t3, data2=dmt, op=nl.add)
            if acc is not None:
                dsum = nl.ndarray((P_TILE, UK, Dh), dtype=mem.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dsum, data1=dmo, data2=ab, op=nl.add)
                dmo = dsum
            _store(dmem.ap(pattern=[[T * KD, P_TILE], [KD, U], [Dh, K], [1, Dh]], offset=r0 * KD), _k152_mg_d4(dmo, U, K, Dh))
        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), accp)
        return dmem, part
'''

KBLOCK_XSA = r'''
    # ---- (152 KXSA) R152_KBWD_XSA: xsa_merge_bwd_pm with two token tiles interleaved per step (bit for bit) ----
    # The kernel is a ScalarE/VectorE ping-pong chain per tile (VectorE products -> 24 ScalarE per-head reductions ->
    # VectorE scalars -> per-head VectorE STTs fed by ScalarE copies). Here the two tiles' phases alternate so that
    # ScalarE's reductions of one tile run while VectorE works on the other; every instruction is the original one
    # (same operands), only the order across tiles (and, within a tile, the dy STTs before the t2/dv pairs) changes.
    @nki.jit
    def xsa_merge_bwd_pm_k152(dout, y, v, cfg):
        """(152 KXSA) xsa_merge_bwd_pm; cfg bit 1: tiles t, t+1 interleaved (NT even). cfg 0 = the original order."""
        B, H, T, D = y.shape
        C = H * D
        NT = T // _PM_P
        U = 2 if (cfg & 1) != 0 and NT % 2 == 0 else 1
        dy_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        dv_out = nl.ndarray((B, H, T, D), dtype=y.dtype, buffer=nl.shared_hbm)
        first_b, b_count = _xsa_program_shard(B)
        hv = [[H * NT * D, _PM_P], [NT * D, H], [1, D]]
        for b_idx in nl.affine_range(b_count):
            b = first_b + b_idx
            do_sb = nl.ndarray((_PM_P, NT * C), dtype=dout.dtype, buffer=nl.sbuf)      # (t, h, d)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=do_sb, src=_tok_rows(dout, b, T, C))
            y_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)      # (h, t, d)
            v_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            _pm_seq_load(y_sb, y, b, H, T, D)
            _pm_seq_load(v_sb, v, b, H, T, D)
            dy_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            dv_sb = nl.ndarray((_PM_P, H * NT * D), dtype=y.dtype, buffer=nl.sbuf)
            for t0 in range(0, NT, U):
                yv_l, prod_dv_l, dov_l, vv_l = [], [], [], []
                # P1 (VectorE): y.v sums and dout*v products
                for u in range(U):
                    t = t0 + u
                    yt = y_sb.ap(pattern=hv, offset=t * D)
                    vt = v_sb.ap(pattern=hv, offset=t * D)
                    dot = do_sb.ap(pattern=[[NT * C, _PM_P], [D, H], [1, D]], offset=t * C)
                    prod_yv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_yv, data1=yt, data2=vt, op=nl.multiply)
                    yv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(dst=yv, op=nl.add, data=prod_yv, axis=2)
                    prod_dv = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=prod_dv, data1=dot, data2=vt, op=nl.multiply)
                    yv_l.append(yv)
                    prod_dv_l.append(prod_dv)
                # P2 (ScalarE): per-head reductions dov = sum(dout*v), vv = sum(v^2)
                for u in range(U):
                    t = t0 + u
                    dov = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    junk = nl.ndarray((_PM_P, D), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.copy, data=prod_dv_l[u][0:_PM_P, h, 0:D],
                                               reduce_op=nl.add, reduce_res=dov[0:_PM_P, h:h + 1])
                    vv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    for h in range(H):
                        nisa.activation_reduce(dst=junk, op=nl.square,
                                               data=v_sb[0:_PM_P, h * NT * D + t * D:h * NT * D + (t + 1) * D],
                                               reduce_op=nl.add, reduce_res=vv[0:_PM_P, h:h + 1])
                    dov_l.append(dov)
                    vv_l.append(vv)
                for u in range(U):
                    t = t0 + u
                    vv = vv_l[u]
                    # P3 (VectorE): per-(token, head) scalars
                    nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)
                    rvv = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.reciprocal(dst=rvv, data=vv)
                    a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=a, data1=yv_l[u], data2=rvv, op=nl.multiply)
                    neg_a = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_a, data=a, op0=nl.multiply, operand0=-1.0)
                    bb = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=bb, data1=dov_l[u], data2=rvv, op=nl.multiply)
                    neg_b = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=neg_b, data=bb, op0=nl.multiply, operand0=-1.0)
                    ab2 = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=ab2, data=a, op0=nl.multiply, operand0=2.0,
                                              op1=nl.multiply, operand1=bb)
                    t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    t2 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)
                    # P4: dy (VectorE, independent of ScalarE) first, then t1 (ScalarE) -> t2 -> dv (VectorE)
                    if U == 2:
                        for h in range(H):
                            c0 = h * NT * D + t * D
                            nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_sb[0:_PM_P, c0:c0 + D],
                                                      op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                                      op1=nl.add, operand1=do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D])
                    for h in range(H):
                        c0 = h * NT * D + t * D
                        do_h = do_sb[0:_PM_P, t * C + h * D:t * C + (h + 1) * D]
                        y_h = y_sb[0:_PM_P, c0:c0 + D]
                        v_h = v_sb[0:_PM_P, c0:c0 + D]
                        if U == 1:
                            nisa.scalar_tensor_tensor(dst=dy_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                                      op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                                      op1=nl.add, operand1=do_h)
                        nisa.activation(dst=t1[0:_PM_P, h, 0:D], op=nl.copy, data=do_h,
                                        scale=neg_a[0:_PM_P, h:h + 1])
                        nisa.scalar_tensor_tensor(dst=t2[0:_PM_P, h, 0:D], data=y_h,
                                                  op0=nl.multiply, operand0=neg_b[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=t1[0:_PM_P, h, 0:D])
                        nisa.scalar_tensor_tensor(dst=dv_sb[0:_PM_P, c0:c0 + D], data=v_h,
                                                  op0=nl.multiply, operand0=ab2[0:_PM_P, h:h + 1],
                                                  op1=nl.add, operand1=t2[0:_PM_P, h, 0:D])
            _pm_seq_store(dy_out, dy_sb, b, H, T, D)
            _pm_seq_store(dv_out, dv_sb, b, H, T, D)
        return dy_out, dv_out
'''

SWITCHES = r'''if _NKI_AVAILABLE:
    # (152 speed4-bwd) R152_KBWD_RN / R152_KBWD_MG / R152_KBWD_XSA: cfg ints of the _k152 kernels
    # (see patch_kbwd152.py); unset or empty = the kernels above, untouched.
    def _k152_cfg(name: str, raw: str, allowed: int) -> int:
        """raw = the literal os.environ read below (so the submission freezer can redirect it)."""
        if raw == "":
            return -1
        cfg = int(raw, 0)
        if cfg < 0 or cfg & ~allowed:
            raise ValueError(f"(152 speed4-bwd) {name}={raw!r}: not within mask {allowed:#x}")
        return cfg

    class _K152Bind:
        """kernel[grid](*args) -> kernel_k152[grid](*args, cfg): the call sites stay unchanged."""
        def __init__(self, kern, cfg):
            self.kern, self.cfg = kern, cfg

        def __getitem__(self, grid):
            k = self.kern[grid]
            return lambda *a: k(*a, self.cfg)

    KBWD_RN152 = _k152_cfg("R152_KBWD_RN", os.environ.get("R152_KBWD_RN", ""), 0xFFFF07)
    KBWD_MG152 = _k152_cfg("R152_KBWD_MG", os.environ.get("R152_KBWD_MG", ""), 15)
    KBWD_XSA152 = _k152_cfg("R152_KBWD_XSA", os.environ.get("R152_KBWD_XSA", ""), 1)
    if KBWD_RN152 >= 0:
        ropenorm_bwd2_pm = _K152Bind(ropenorm_bwd2_pm_k152, KBWD_RN152)
    if KBWD_MG152 >= 0:
        memgate_bwd_acc2 = _K152Bind(memgate_bwd_acc2_k152, KBWD_MG152)
    if KBWD_XSA152 >= 0:
        xsa_merge_bwd_pm = _K152Bind(xsa_merge_bwd_pm_k152, KBWD_XSA152)
'''


def sub_once(text: str, old: str, new: str, what: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"anchor {what!r} matched {n} times (need exactly 1)")
    return text.replace(old, new)


def main() -> int:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text()
    if "ropenorm_bwd2_pm_k152" in text:
        raise SystemExit("input already carries the 152 bwd kernels")
    a1 = "    _SPD2_RNB_NEGM_ENGINE = nisa.unknown_engine   # (spd2) set from R119_SPD2_RNB in the switch block\n"
    text = sub_once(text, a1, KBLOCK_RN.strip("\n") + "\n\n\n" + a1, "spd2 RNB engine globals")
    a2 = "    # ----------------------------------------------------------------------------\n    # 2. mix_norm_bwd\n"
    text = sub_once(text, a2, KBLOCK_MG.strip("\n") + "\n\n\n" + a2, "mix_norm_bwd section header")
    a4 = "    _PM_MERGE_COPY_ENGINES = (nisa.vector_engine, nisa.gpsimd_engine)\n"
    text = sub_once(text, a4, KBLOCK_XSA.strip("\n") + "\n\n" + a4, "_PM_MERGE_COPY_ENGINES")
    a3 = ("    if SPD2_RNB:\n"
          "        ropenorm_bwd2_pm = ropenorm_bwd2_pm_spd2   # read by the three backward call sites at call time\n")
    text = sub_once(text, a3, a3 + SWITCHES, "spd2 RNB rebinding")
    dst.write_text(text)
    print(hashlib.sha256(dst.read_bytes()).hexdigest(), dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
