#!/usr/bin/env python3
"""(150 speed3) compute-kernel speed switches for run 150's FM3 build, default off (unset = FM3 bit for bit).

Screened: R150_KATTN_BWD=3 alone = screen-14400-k1a-01 (median 0.8435 s, 34/34 logged losses == fm3-01/c3-01);
KATTN_BWD=3 + KMLP_BWD=1 + KMLP_FWD=1 on speed2's fm4 = screen-14400-x4k-01 (0.7971 s vs 0.8303, 29/29 bitwise).
Hardware one-core checks (bitwise, ms/call): fa_attn_bwd 3.047 -> 2.574 (cfg 3), mlp8_bwd_lean 3.087 -> 2.525,
mlp8_fwd 2.771 -> 2.105, softcap_ce_bwd3_ip 9.146 -> 6.50.

Usage: python3 patch_kern.py IN.py OUT.py      (prints the output's sha256)

Anchored edits (each anchor must match exactly once; anchors are compute-kernel code only, so the patch also applies
on top of the collective/optimizer/memory builds):
  1. the K1 attention kernels (fa_attn_fwd_k150, fa_attn_bwd_k150 and helpers) inserted before fa_attn_fwd_pm_doc;
  2. the switch parsing before class _FastAttentionPM;
  3. _FastAttentionPM's no-Q^T forward / backward calls (R119_HBM_ATTN_T path) dispatch to the K1 kernels when on;
  4. the K3 MLP backward kernel (mlp8_bwd_lean_k150 and its two stage helpers) inserted before the spdB SREUSE copies;
  5. the two mlp8_bwd_lean calls (_Fp8Mlp.backward, _ProjAddNormMlp.backward) dispatch to it when on;
  6. the K3 MLP forward kernel (mlp8_fwd_k150 and its stage helpers) inserted before mlp8_fwd_y;
  7. the two mlp8_fwd calls (_Fp8Mlp.forward, _ProjAddNormMlp.forward with R119_SPD1_KEEP_R) dispatch to it when on;
  8. the K5 QKV dgrad kernel lin8_bwd_v_k150 (+ stage helpers) inserted before lin8ve_bwd_v; the lin8_bwd_v calls of
     _Fp8QkvRopeGatePM.backward and _Fp8QkvRopePM.backward dispatch to it when on;
  9. the K4 CE backward softcap_ce_bwd3_ip_k150 (shift=None: softcap_ce_bwd3_ip; shift given: softcap_ce_bwd3_ip_sh,
     R149_SOFTCAP_OFFSET) inserted before softcap_ce_bwd3_ip_sh; _hbm_head_dz's two in-place calls dispatch to it.

Switches (integers; unset or empty = off):
  R150_KATTN_FWD = cfg of fa_attn_fwd_k150: 0 = fa_attn_fwd_pm_not without its dead V^T transposes; +4 / +8 = Q^T / K^T
                   by dma_transpose straight from HBM.
  R150_KATTN_BWD = cfg of fa_attn_bwd_k150: +1 causal cut of the diagonal 512-key blocks, +2 dQ over the live query
                   tiles only, +4/+8/+16/+32 Q^T/K^T/V^T/dY^T by dma_transpose, +64 dQ/dK/dV store transposes by
                   dma_transpose (+128 experimental accumulate-on-memset mode, refused here).
  R150_KMLP_BWD  = 1: mlp8_bwd_lean_k150 = mlp8_bwd_lean with two token tiles interleaved per loop iteration (first
                   halves of tiles a and b, then their second halves): each tile's instructions and results unchanged,
                   TensorE runs one tile's matmuls while the other's per-token scale chain runs on ScalarE/VectorE.
  R150_KMLP_FWD  = 1: mlp8_fwd_k150 = mlp8_fwd (the KEEP_R forward) with two token tiles interleaved the same way.
  R150_KLIN_BWD  = 1: lin8_bwd_v_k150 = lin8_bwd_v (FP8 QKV dgrad) with two token tiles interleaved the same way.
  R150_KCE_BWD   = 1: softcap_ce_bwd3_ip_k150 = the in-place softcap CE backward with each 128-row tile's 16 chunks in
                   groups of 8 (ScalarE tanh, exp of a group, then VectorE of that group): same per-element instructions.
Every variant keeps each arithmetic instruction of the FM3 kernel and the PSUM accumulation order of every non-zero
term; only zero products are skipped and transposes moved to DMA (bit-exact moves). See kblock comments.
"""
import hashlib
import sys
from pathlib import Path

KBLOCK = r'''
    # ---- (150 K1) R150_KATTN_FWD / R150_KATTN_BWD: PM attention kernels with less TensorE work, bit for bit ----
    # fa_attn_bwd_pm2_t keeps TensorE ~93% busy (82's engine profile); about a quarter of its TensorE columns are
    # layout transposes (Q/K/V/dY in, dQ/dK/dV out) and a sixth are masked halves of the diagonal 512-key blocks.
    # These variants keep every arithmetic instruction of the originals (same operands, same order of PSUM
    # accumulation for every non-zero term) and only (a) move transposes to the DMA engines (dma_transpose is a
    # bit-exact data move), (b) skip work whose products are exact zeros (causal cut), (c) drop dead work (the forward's
    # unused V^T). cfg bit mask (a Python int, a compile-time constant):
    #   1 causal cut of the diagonal key blocks (S, exp, select, dP, dS, dV, dK on the live columns only); never an
    #     overwrite/accumulate split inside a PSUM bank (that split is what made 119's fa_attn_bwd_pm2c differ)
    #   2 dQ matmul over the live query tiles only (no zero tiles, no memset)
    #   4 / 8 / 16 / 32: Q^T / K^T / V^T / dY^T built by dma_transpose instead of TensorE (V^T straight from HBM)
    #   64: dQ/dK/dV output transposes on dma_transpose
    #   128 (experimental): with 1/2, zero the dK/dV/dQ banks by memset and accumulate every write (accumulate=True on a
    #     memset bank; the simulator accepts it, the API calls it undefined); without it the first write of each bank
    #     is full width (accumulate=False) and the cut writes accumulate into sub-ranges of that group
    # Forward cfg: 4 / 8 Q^T / K^T by dma_transpose straight from HBM (no natural Q/K load); V^T is never built.

    def _k150_tp_dma(dst_T, src, off, NT, D):
        """dst_T [D, NT*128] (SBUF) = PM token-tile transpose of src rows (src: SBUF nat tile [128, NT*D] with off=0, or
        a PM HBM head at element offset off): dst_T[d, t*128 + p] = src[p, t*D + d]. 8 hwdge transposes of 16 rows."""
        S = NT * _FA_P
        for r in range(_FA_P // 16):
            nisa.dma_transpose(dst=dst_T.ap(pattern=[[S, D], [_FA_P, NT], [1, 16]], offset=r * 16),
                               src=src.ap(pattern=[[NT * D, 16], [D, NT], [1, D]], offset=off + r * 16 * NT * D),
                               axes=(2, 1, 0), dge_mode=nisa.dge_mode.hwdge)

    def _k150_store_T(dst_hbm, acc, offset, n_tiles, NT, D, mult, dtype, dma):
        """_pm_store_T (same scaled bf16 rounding), the transposes on TensorE (dma False) or dma_transpose (dma True)."""
        if not dma:
            _pm_store_T(dst_hbm, acc, offset, n_tiles, NT, D, mult, dtype)
            return
        W = n_tiles * _FA_P
        acc_bf = nl.ndarray((D, W), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc_bf, data=acc, op0=nl.multiply, operand0=mult)
        out = nl.ndarray((_FA_P, n_tiles * D), dtype=dtype, buffer=nl.sbuf)
        for r in range(D // 16):
            # src [16 d-rows, n_tiles, 128 tokens] -> dst [128 tokens, n_tiles, 16 d]
            nisa.dma_transpose(dst=out.ap(pattern=[[n_tiles * D, _FA_P], [D, n_tiles], [1, 16]], offset=r * 16),
                               src=acc_bf.ap(pattern=[[W, 16], [_FA_P, n_tiles], [1, _FA_P]], offset=r * 16 * W),
                               axes=(2, 1, 0), dge_mode=nisa.dge_mode.hwdge)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dst_hbm.ap(pattern=[[NT * D, _FA_P], [1, n_tiles * D]], offset=offset), src=out)

    @nki.jit
    def fa_attn_fwd_k150(q, k, v, scale, cfg):
        """(150 K1) fa_attn_fwd_pm_not bit for bit: no V^T (unused), Q^T/K^T optionally by dma_transpose (cfg 4/8)."""
        BH, S, D = q.shape
        NT = S // _FA_P
        tq = (cfg & 4) != 0
        tk = (cfg & 8) != 0
        o_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        lse_hbm = nl.ndarray((BH, S), dtype=nl.float32, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NT * D, _FA_P], [1, NT * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            v_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            if tq:
                _k150_tp_dma(qT, q, base, NT, D)
            else:
                q_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            if tk:
                _k150_tp_dma(kT, k, base, NT, D)
            else:
                k_nat = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            if not tq:
                _pm_te_transpose(qT, q_nat, NT, D, q.dtype)
            if not tk:
                _pm_te_transpose(kT, k_nat, NT, D, q.dtype)
            v_aug = nl.ndarray((_FA_P, NT, D + 1), dtype=q.dtype, buffer=nl.sbuf)
            nisa.memset(dst=v_aug[0:_FA_P, 0:NT, D:D + 1], value=1.0)
            nisa.tensor_copy(dst=v_aug[0:_FA_P, 0:NT, 0:D], src=v_nat.ap(pattern=[[NT * D, _FA_P], [D, NT], [1, D]], offset=0),
                             engine=nisa.gpsimd_engine)
            SLOT = D + 1
            n_banks = (NT + 2) // 3
            acc = []
            for bk in range(n_banks):
                a_t = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.psum)
                nisa.memset(dst=a_t, value=0.0)
                acc.append(a_t)
            for kt in range(NT):
                q0 = kt * _FA_P
                width = S - q0
                pT = nl.ndarray((_FA_P, width), dtype=q.dtype, buffer=nl.sbuf)
                n_chunks = (width + 511) // 512
                for ci in range(n_chunks):
                    c0 = ci * 512
                    w = min(512, width - c0)
                    st = nl.ndarray((_FA_P, w), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=st, stationary=kT[0:D, q0:q0 + _FA_P], moving=qT[0:D, q0 + c0:q0 + c0 + w])
                    nisa.activation(dst=pT[0:_FA_P, c0:c0 + w], op=nl.exp, data=st, scale=scale)
                nisa.affine_select(dst=pT[0:_FA_P, 0:_FA_P], pattern=[[1, _FA_P]], channel_multiplier=-1,
                                   on_true_tile=pT[0:_FA_P, 0:_FA_P], on_false_value=0.0,
                                   cmp_op=nl.greater_equal, offset=0)
                for qt in range(kt, NT):
                    f0 = (qt - kt) * _FA_P
                    bk = qt // 3
                    j = qt % 3
                    nisa.nc_matmul(dst=acc[bk][0:_FA_P, j * SLOT:(j + 1) * SLOT], stationary=pT[0:_FA_P, f0:f0 + _FA_P],
                                   moving=v_aug[0:_FA_P, kt, 0:D + 1])
            o_bf = nl.ndarray((_FA_P, NT * D), dtype=q.dtype, buffer=nl.sbuf)
            lse_sb = nl.ndarray((_FA_P, NT), dtype=nl.float32, buffer=nl.sbuf)
            for bk in range(n_banks):
                n = min(3, NT - bk * 3)
                acc_sb = nl.ndarray((_FA_P, 3 * SLOT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=acc_sb[0:_FA_P, 0:n * SLOT], src=acc[bk][0:_FA_P, 0:n * SLOT])
                sums = acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n]], offset=D)
                rs = nl.ndarray((_FA_P, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=sums)
                nisa.activation(dst=lse_sb[0:_FA_P, bk * 3:bk * 3 + n], op=nl.log, data=sums)
                nisa.tensor_tensor(dst=o_bf.ap(pattern=[[NT * D, _FA_P], [D, n], [1, D]], offset=bk * 3 * D),
                                   data1=acc_sb.ap(pattern=[[3 * SLOT, _FA_P], [SLOT, n], [1, D]], offset=0),
                                   data2=rs.ap(pattern=[[n, _FA_P], [1, n], [0, D]], offset=0),
                                   op=nl.multiply)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_hbm.ap(pattern=pm, offset=base), src=o_bf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=lse_hbm.ap(pattern=[[NT, _FA_P], [1, NT]], offset=h * S), src=lse_sb)
        return o_hbm, lse_hbm

    @nki.jit
    def fa_attn_bwd_k150(q, k, v, o, dy, lse, scale, cfg):
        """(150 K1) fa_attn_bwd_pm2_t bit for bit with less TensorE work (cfg bits: see the block comment above)."""
        BH, S, D = q.shape
        NQ = S // _FA_P
        KT = 512
        NK = S // KT
        QG = 4
        NB = KT // _FA_P
        cut = (cfg & 1) != 0
        dq_live = (cfg & 2) != 0
        tq = (cfg & 4) != 0
        tk = (cfg & 8) != 0
        tv = (cfg & 16) != 0
        tdy = (cfg & 32) != 0
        tout = (cfg & 64) != 0
        accB = (cfg & 128) != 0
        dq_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dk_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        dv_hbm = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid = nl.program_id(axis=0)
            npr = nl.num_programs(axes=0)
        else:
            pid = 0
            npr = 1
        per = BH // npr
        pm = [[NQ * D, _FA_P], [1, NQ * D]]
        for hi in nl.affine_range(per):
            h = pid * per + hi
            base = h * S * D
            qT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            kT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            vT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            dyT = nl.ndarray((D, S), dtype=q.dtype, buffer=nl.sbuf)
            k_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            q_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            dy_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            o_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=k_nat, src=k.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=q_nat, src=q.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dy_nat, src=dy.ap(pattern=pm, offset=base))
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=o_nat, src=o.ap(pattern=pm, offset=base))
            if tdy:
                _k150_tp_dma(dyT, dy_nat, 0, NQ, D)
            else:
                _pm_te_transpose(dyT, dy_nat, NQ, D, q.dtype)
            if tv:
                _k150_tp_dma(vT, v, base, NQ, D)
            else:
                v_nat = nl.ndarray((_FA_P, NQ * D), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=v_nat, src=v.ap(pattern=pm, offset=base))
            if tq:
                _k150_tp_dma(qT, q_nat, 0, NQ, D)
            else:
                _pm_te_transpose(qT, q_nat, NQ, D, q.dtype)
            if tk:
                _k150_tp_dma(kT, k_nat, 0, NQ, D)
            else:
                _pm_te_transpose(kT, k_nat, NQ, D, q.dtype)
            if not tv:
                _pm_te_transpose(vT, v_nat, NQ, D, q.dtype)
            neg_lse = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=neg_lse, src=lse.ap(pattern=[[NQ, _FA_P], [1, NQ]], offset=h * S))
            nisa.tensor_scalar(dst=neg_lse, data=neg_lse, op0=nl.multiply, operand0=-1.0)
            prod = nl.ndarray((_FA_P, NQ * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dy_nat, data2=o_nat, op=nl.multiply)
            delta = nl.ndarray((_FA_P, NQ), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=delta, op=nl.add, data=prod.ap(pattern=[[NQ * D, _FA_P], [D, NQ], [1, D]], offset=0), axis=2)
            dv_pss = []
            dk_pss = []
            started = []
            for kt in range(NK):
                dv_t = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                dk_t = nl.ndarray((D, KT), dtype=nl.float32, buffer=nl.psum)
                if cut and accB:
                    nisa.memset(dst=dv_t, value=0.0)
                    nisa.memset(dst=dk_t, value=0.0)
                dv_pss.append(dv_t)
                dk_pss.append(dk_t)
                started.append(False)
            for g in range(NQ // QG):
                dq_ps = nl.ndarray((D, QG * _FA_P), dtype=nl.float32, buffer=nl.psum)
                if accB or not dq_live:
                    nisa.memset(dst=dq_ps, value=0.0)
                dq_started = False
                for kt in range(NK):
                    req = []
                    for i in range(QG):
                        req.append((g * QG + i + 1) * _FA_P - 1 >= kt * KT)
                    n_req = 0
                    for i in range(QG):
                        if req[i]:
                            n_req += 1
                    if n_req == 0:
                        continue
                    Ps = []
                    dSs = []
                    Ws = []
                    for i in range(QG):
                        if not req[i]:
                            Ps.append(None)
                            dSs.append(None)
                            Ws.append(0)
                            continue
                        qt = g * QG + i
                        w = min(KT, (qt + 1) * _FA_P - kt * KT) if cut else KT
                        s_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=s_ps[0:_FA_P, 0:w], stationary=qT[0:D, qt * _FA_P:(qt + 1) * _FA_P],
                                       moving=kT[0:D, kt * KT:kt * KT + w])
                        p_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb[0:_FA_P, 0:w], op=nl.exp, data=s_ps[0:_FA_P, 0:w],
                                        bias=neg_lse[0:_FA_P, qt:qt + 1], scale=scale)
                        if qt * _FA_P < kt * KT + w - 1:
                            nisa.affine_select(dst=p_sb[0:_FA_P, 0:w], pattern=[[-1, w]], channel_multiplier=1,
                                               on_true_tile=p_sb[0:_FA_P, 0:w], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=qt * _FA_P - kt * KT)
                        dp_ps = nl.ndarray((_FA_P, KT), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=dp_ps[0:_FA_P, 0:w], stationary=dyT[0:D, qt * _FA_P:(qt + 1) * _FA_P],
                                       moving=vT[0:D, kt * KT:kt * KT + w])
                        ds_sb = nl.ndarray((_FA_P, KT), dtype=q.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=ds_sb[0:_FA_P, 0:w], data=dp_ps[0:_FA_P, 0:w], op0=nl.subtract,
                                                  operand0=delta[0:_FA_P, qt:qt + 1], op1=nl.multiply,
                                                  operand1=p_sb[0:_FA_P, 0:w])
                        Ps.append(p_sb)
                        dSs.append(ds_sb)
                        Ws.append(w)
                    for i in range(QG):
                        if not req[i]:
                            continue
                        qt = g * QG + i
                        w = Ws[i]
                        if cut and (accB or started[kt]):
                            # accB: banks zeroed, every write accumulates; else the bank's first (full-width) write
                            # opened the accumulation group and these accumulate into a sub-range of it
                            nisa.nc_matmul(dst=dv_pss[kt][0:D, 0:w], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=Ps[i][0:_FA_P, 0:w], accumulate=True)
                            nisa.nc_matmul(dst=dk_pss[kt][0:D, 0:w], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D],
                                           moving=dSs[i][0:_FA_P, 0:w], accumulate=True)
                        elif cut:
                            # first write of the bank: full width, the cut columns as exact zeros (as the masked
                            # original's), so the accumulation group covers the whole bank
                            if w < KT:
                                nisa.memset(dst=Ps[i][0:_FA_P, w:KT], value=0.0)
                                nisa.memset(dst=dSs[i][0:_FA_P, w:KT], value=0.0)
                            nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i],
                                           accumulate=False)
                            nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i],
                                           accumulate=False)
                        else:
                            nisa.nc_matmul(dst=dv_pss[kt], stationary=dy_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=Ps[i],
                                           accumulate=started[kt])
                            nisa.nc_matmul(dst=dk_pss[kt], stationary=q_nat[0:_FA_P, qt * D:(qt + 1) * D], moving=dSs[i],
                                           accumulate=started[kt])
                        started[kt] = True
                    for kb in range(NB):
                        kg = kt * NB + kb
                        live = []
                        for i in range(QG):
                            live.append(req[i] and kb * _FA_P < Ws[i])
                        n_live = 0
                        for i in range(QG):
                            if live[i]:
                                n_live += 1
                        kernel_assert(n_live > 0, "(150 K1) every 128-key block has a live query tile")
                        n_lead = QG - n_live
                        for i in range(QG):
                            kernel_assert(live[i] == (i >= n_lead), "(150 K1) live query tiles are trailing")
                        dsT_ps = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.psum)
                        for i in range(n_lead, QG):
                            nisa.nc_transpose(dst=dsT_ps[0:_FA_P, i * _FA_P:(i + 1) * _FA_P], data=dSs[i][0:_FA_P, kb * _FA_P:(kb + 1) * _FA_P])
                        dsT = nl.ndarray((_FA_P, QG * _FA_P), dtype=q.dtype, buffer=nl.sbuf)
                        if dq_live:
                            # dQ over the live query tiles; the group's first write (kt 0, kb 0: all tiles live) opens
                            # the accumulation group at full width (accB: zeroed bank, every write accumulates)
                            kernel_assert(dq_started or accB or n_lead == 0, "(150 K1) first dQ write is full width")
                            nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                            nisa.nc_matmul(dst=dq_ps[0:D, n_lead * _FA_P:QG * _FA_P], stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D],
                                           moving=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], accumulate=dq_started or accB)
                            dq_started = True
                        else:
                            if n_lead > 0:
                                nisa.memset(dst=dsT[0:_FA_P, 0:n_lead * _FA_P], value=0.0)
                                nisa.tensor_copy(dst=dsT[0:_FA_P, n_lead * _FA_P:QG * _FA_P], src=dsT_ps[0:_FA_P, n_lead * _FA_P:QG * _FA_P])
                            else:
                                nisa.tensor_copy(dst=dsT, src=dsT_ps)
                            nisa.nc_matmul(dst=dq_ps, stationary=k_nat[0:_FA_P, kg * D:(kg + 1) * D], moving=dsT)
                _k150_store_T(dq_hbm, dq_ps, base + g * QG * D, QG, NQ, D, scale, q.dtype, tout)
            for kt in range(NK):
                _k150_store_T(dk_hbm, dk_pss[kt], base + kt * NB * D, NB, NQ, D, scale, q.dtype, tout)
                _k150_store_T(dv_hbm, dv_pss[kt], base + kt * NB * D, NB, NQ, D, 1.0, q.dtype, tout)
        return dq_hbm, dk_hbm, dv_hbm
'''

KBLOCK_MLP = r'''
    # ---- (150 K3) R150_KMLP_BWD: mlp8_bwd_lean with two token tiles interleaved (bit for bit, fewer TensorE stalls) ----
    def _k150_mlpb_stage1(dy, r, dh_out, w2n, sc, m0, C, H, KB):
        """(150 K3) mlp8_bwd_lean loop body, first half (dy scale, dy^T, da = dy W2, dh) for the token tile at m0."""
        g = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _M8_P, 0:C])
        rt = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=rt, src=r[m0 : m0 + _M8_P, 0:H])
        # per-token scale of dy (|dy| staged in the dx output tile, which is written last)
        xs = nl.ndarray((_M8_P, C), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.activation(dst=xs, op=nl.abs, data=g)
        gmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=xs, axis=1)
        nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
        gs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=gs, data=gmax)
        nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
        # dh = 2 r * ps * gmax/240 / sw2 = ps * (2 * gmax * sc[3]) * r
        ca = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=ca,
            data=gmax,
            op0=nl.multiply,
            operand0=sc[0:_M8_P, 3:4],
            op1=nl.multiply,
            operand1=2.0,
        )
        gsc = g
        nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
        gt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
        for g0 in range(0, KB, 8):
            m = min(8, KB - g0)
            tpg = nl.ndarray((_M8_P, 8, _M8_P), dtype=dy.dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(
                    dst=tpg[0:_M8_P, i, 0:_M8_P],
                    data=gsc[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=gt[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpg[0:_M8_P, 0:m, 0:_M8_P])
        dh = nl.ndarray((_M8_P, H), dtype=dy.dtype, buffer=nl.sbuf)
        for nb in range(H // 512):
            ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(KB // 2):
                nisa.nc_matmul(
                    dst=ps,
                    stationary=gt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                    moving=w2n[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                    perf_mode=nisa.matmul_perf_mode.double_row,
                    accumulate=s > 0,
                )
            nisa.scalar_tensor_tensor(
                dst=dh[0:_M8_P, nb * 512 : (nb + 1) * 512],
                data=ps,
                op0=nl.multiply,
                operand0=ca,
                op1=nl.multiply,
                operand1=rt[0:_M8_P, nb * 512 : (nb + 1) * 512],
            )
        nisa.dma_copy(
            dge_mode=nisa.dge_mode.hwdge, dst=dh_out[m0 : m0 + _M8_P, 0:H], src=dh
        )
        return dh, xs

    def _k150_mlpb_stage2(dx, w1n, sc, dh, xs, m0, C, H, HB):
        """(150 K3) mlp8_bwd_lean loop body, second half (dh scale, dh^T, dx = dh W1) for the token tile at m0."""
        # per-token scale of dh (|dh| staged in the scaled-dh tile, overwritten below)
        hsc = nl.ndarray((_M8_P, H), dtype=dh.dtype, buffer=nl.sbuf)
        nisa.activation(dst=hsc, op=nl.abs, data=dh)
        hmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=hmax, op=nl.maximum, data=hsc, axis=1)
        nisa.tensor_scalar(dst=hmax, data=hmax, op0=nl.maximum, operand0=1e-30)
        hs = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=hs, data=hmax)
        nisa.tensor_scalar(dst=hs, data=hs, op0=nl.multiply, operand0=240.0)
        # dx = ps2 * hmax/240 / sw1 = ps2 * (hmax * 6 * sc[1] / 240)
        cx = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=cx,
            data=hmax,
            op0=nl.multiply,
            operand0=sc[0:_M8_P, 1:2],
            op1=nl.multiply,
            operand1=6.0 / 240.0,
        )
        nisa.activation(dst=hsc, op=nl.copy, data=dh, scale=hs)
        ht = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
        for g0 in range(0, HB, 8):
            m = min(8, HB - g0)
            tph = nl.ndarray((_M8_P, 8, _M8_P), dtype=dh.dtype, buffer=nl.psum)
            for i in range(m):
                nb = g0 + i
                nisa.nc_transpose(
                    dst=tph[0:_M8_P, i, 0:_M8_P],
                    data=hsc[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=ht[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tph[0:_M8_P, 0:m, 0:_M8_P])
        for kb in range(C // 512):
            ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(HB // 2):
                nisa.nc_matmul(
                    dst=ps2,
                    stationary=ht[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                    moving=w1n[0:_M8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                    perf_mode=nisa.matmul_perf_mode.double_row,
                    accumulate=s > 0,
                )
            nisa.activation(
                dst=xs[0:_M8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps2, scale=cx
            )
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _M8_P, 0:C], src=xs)

    @nki.jit
    def mlp8_bwd_lean_k150(dy, r, w1, w2, scales):
        """(150 K3) mlp8_bwd_lean with two token tiles interleaved per loop iteration (each tile's instructions and results
        unchanged): first halves of tiles a and b, then their second halves, so TensorE runs one tile's matmuls while the
        other tile's per-token scale chain (ScalarE/VectorE) runs. mlp8_bwd_lean's notes follow.

        mlp8_bwd with fewer live SBUF tiles per row block (same instructions, same results).

        |dy| is staged in the dx output tile, dy is scaled in place, and |dh| is staged in the
        scaled-dh tile, removing three [128, C|H] tiles (15 KB per partition at width 1536) so two
        row blocks can be resident next to the ~110 KB of FP8 weights.
        FP8 dgrad of y = resid + relu(x W1^T)^2 W2^T: returns dx [M,C] and dh [M,H] (bf16).

        da = dy W2 and dx = dh W1 use W1/W2 in natural layout (no weight transposes); dy and
        dh = 2 r da get exact per-token scales before their TensorE transposes. Weight
        gradients are left to the caller (they contract over tokens).
        """
        M, C = dy.shape
        H = w1.shape[0]
        KB = C // _M8_P
        HB = H // _M8_P
        dx = nl.ndarray((M, C), dtype=dy.dtype, buffer=nl.shared_hbm)
        dh_out = nl.ndarray((M, H), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))
        # W2 [C, H] rows are the da contraction: [j, jb, n] = W2[jb*128+j, n]
        w2n = nl.ndarray((_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf)
        for jb in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jb * _M8_P : (jb + 1) * _M8_P, 0:H]
            )
            nisa.activation(dst=w2n[0:_M8_P, jb, 0:H], op=nl.copy, data=wn, scale=sc[0:_M8_P, 2:3])
        # W1 [H, C] rows are the dx contraction: [n, nb, k] = W1[nb*128+n, k]
        w1n = nl.ndarray((_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf)
        for nb in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nb * _M8_P : (nb + 1) * _M8_P, 0:C]
            )
            nisa.activation(dst=w1n[0:_M8_P, nb, 0:C], op=nl.copy, data=wn, scale=sc[0:_M8_P, 0:1])
        kernel_assert((per // _M8_P) % 2 == 0, "(150 K3) an even number of token tiles per program")
        for mp in nl.affine_range(per // (2 * _M8_P)):
            m0a = pid * per + (2 * mp) * _M8_P
            m0b = m0a + _M8_P
            dha, xsa = _k150_mlpb_stage1(dy, r, dh_out, w2n, sc, m0a, C, H, KB)
            dhb, xsb = _k150_mlpb_stage1(dy, r, dh_out, w2n, sc, m0b, C, H, KB)
            _k150_mlpb_stage2(dx, w1n, sc, dha, xsa, m0a, C, H, HB)
            _k150_mlpb_stage2(dx, w1n, sc, dhb, xsb, m0b, C, H, HB)
        return dx, dh_out
'''

KBLOCK_MLPF = r'''
    # ---- (150 K3) R150_KMLP_FWD: mlp8_fwd with two token tiles interleaved (bit for bit) ----
    def _k150_mlpf_stage1(x, resid, r_out, w1t, sc, m0, C, H, KB):
        """(150 K3) mlp8_fwd loop body, first half (x^T, GEMM1 + relu: r, its store) for the token tile at m0."""
        xs = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=xs, src=x[m0 : m0 + _M8_P, 0:C])
        rs_in = nl.ndarray((_M8_P, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dge_mode=nisa.dge_mode.hwdge, dst=rs_in, src=resid[m0 : m0 + _M8_P, 0:C]
        )
        # x^T in fp8
        xt = nl.ndarray((_M8_P, KB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)
        for g0 in range(0, KB, 8):
            m = min(8, KB - g0)
            tpx = nl.ndarray((_M8_P, 8, _M8_P), dtype=x.dtype, buffer=nl.psum)
            for i in range(m):
                nisa.nc_transpose(
                    dst=tpx[0:_M8_P, i, 0:_M8_P],
                    data=xs[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                    engine=nisa.engine.tensor,
                )
            nisa.activation(dst=xt[0:_M8_P, g0 : g0 + m, 0:_M8_P], op=nl.copy,
                            data=tpx[0:_M8_P, 0:m, 0:_M8_P], scale=_M8_X_SCALE)
        # GEMM1 + relu epilogue: r [m, n]
        r = nl.ndarray((_M8_P, H), dtype=x.dtype, buffer=nl.sbuf)
        for nb in range(H // 512):
            ps = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(KB // 2):
                nisa.nc_matmul(
                    dst=ps,
                    stationary=xt[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                    moving=w1t[0:_M8_P, 2 * s : 2 * s + 2, nb * 512 : (nb + 1) * 512],
                    perf_mode=nisa.matmul_perf_mode.double_row,
                    accumulate=s > 0,
                )
            nisa.activation(
                dst=r[0:_M8_P, nb * 512 : (nb + 1) * 512],
                op=nl.relu,
                data=ps,
                scale=sc[0:_M8_P, 1:2],
            )
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=r_out[m0 : m0 + _M8_P, 0:H], src=r)
        return r, rs_in

    def _k150_mlpf_stage2(y, w2t, sc, r, rs_in, m0, C, H, HB):
        """(150 K3) mlp8_fwd loop body, second half (per-token scale, a^T, GEMM2 + dequant + residual) for the tile at m0."""
        # per-token scale: a_s = (r * sqrt(240)/rmax)^2 <= 240
        rmax = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=rmax, op=nl.maximum, data=r, axis=1)
        nisa.tensor_scalar(dst=rmax, data=rmax, op0=nl.maximum, operand0=1e-12)
        rinv = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rinv, data=rmax)
        sq = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=sq, data=rinv, op0=nl.multiply, operand0=15.491933384829668
        )
        dq2 = nl.ndarray((_M8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=dq2,
            data=rmax,
            op0=nl.multiply,
            operand0=sc[0:_M8_P, 3:4],
            op1=nl.multiply,
            operand1=rmax,
        )
        a = nl.ndarray((_M8_P, H), dtype=r.dtype, buffer=nl.sbuf)
        nisa.activation(dst=a, op=nl.square, data=r, scale=sq)
        at = nl.ndarray((_M8_P, HB, _M8_P), dtype=_M8_F8, buffer=nl.sbuf)  # [n, nb, m]
        for g0 in range(0, HB, 8):
            m = min(8, HB - g0)
            tpa = nl.ndarray((_M8_P, 8, _M8_P), dtype=r.dtype, buffer=nl.psum)
            for i in range(m):
                nb = g0 + i
                nisa.nc_transpose(
                    dst=tpa[0:_M8_P, i, 0:_M8_P],
                    data=a[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=at[0:_M8_P, g0 : g0 + m, 0:_M8_P], src=tpa[0:_M8_P, 0:m, 0:_M8_P])
        # GEMM2 + dequant + residual
        ys = nl.ndarray((_M8_P, C), dtype=r.dtype, buffer=nl.sbuf)
        for jb in range(C // 512):
            ps2 = nl.ndarray((_M8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(HB // 2):
                nisa.nc_matmul(
                    dst=ps2,
                    stationary=at[0:_M8_P, 2 * s : 2 * s + 2, 0:_M8_P],
                    moving=w2t[0:_M8_P, 2 * s : 2 * s + 2, jb * 512 : (jb + 1) * 512],
                    perf_mode=nisa.matmul_perf_mode.double_row,
                    accumulate=s > 0,
                )
            nisa.scalar_tensor_tensor(
                dst=ys[0:_M8_P, jb * 512 : (jb + 1) * 512],
                data=ps2,
                op0=nl.multiply,
                operand0=dq2,
                op1=nl.add,
                operand1=rs_in[0:_M8_P, jb * 512 : (jb + 1) * 512],
            )
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _M8_P, 0:C], src=ys)

    @nki.jit
    def mlp8_fwd_k150(x, resid, w1, w2, scales):
        """(150 K3) mlp8_fwd with two token tiles interleaved per loop iteration (each tile's instructions and results
        unchanged): GEMM1 halves of tiles a and b, then their GEMM2 halves."""
        M, C = x.shape  # C = 1024
        H = w1.shape[0]  # 3072
        KB = C // _M8_P  # 8 contraction blocks for GEMM1
        HB = H // _M8_P  # 24 contraction blocks for GEMM2
        y = nl.ndarray((M, C), dtype=x.dtype, buffer=nl.shared_hbm)
        r_out = nl.ndarray((M, H), dtype=x.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr

        sc = nl.ndarray((_M8_P, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _M8_P], [1, 4]], offset=0))

        # Weights -> transposed fp8 in SBUF via TensorE transposes (bf16-exact), scaled on eviction.
        w1t = nl.ndarray(
            (_M8_P, KB, H), dtype=_M8_F8, buffer=nl.sbuf
        )  # [k, kb, n] = W1[n, kb*128+k]
        for nt in range(HB):
            wn = nl.ndarray((_M8_P, C), dtype=w1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w1[nt * _M8_P : (nt + 1) * _M8_P, 0:C]
            )
            for g0 in range(0, KB, 8):
                m = min(8, KB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w1.dtype, buffer=nl.psum)
                for i in range(m):
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, (g0 + i) * _M8_P : (g0 + i + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w1t[0:_M8_P, g0 : g0 + m, nt * _M8_P : (nt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 0:1],
                )
        w2t = nl.ndarray(
            (_M8_P, HB, C), dtype=_M8_F8, buffer=nl.sbuf
        )  # [n, nb, j] = W2[j, nb*128+n]
        for jt in range(KB):
            wn = nl.ndarray((_M8_P, H), dtype=w2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w2[jt * _M8_P : (jt + 1) * _M8_P, 0:H]
            )
            # Groups of at most 8 blocks; the tail group covers HB % 8 (36 = 4 x 8 + 4 at width 1536).
            for g0 in range(0, HB, 8):
                m = min(8, HB - g0)
                tp = nl.ndarray((_M8_P, 8, _M8_P), dtype=w2.dtype, buffer=nl.psum)
                for i in range(m):
                    nb = g0 + i
                    nisa.nc_transpose(
                        dst=tp[0:_M8_P, i, 0:_M8_P],
                        data=wn[0:_M8_P, nb * _M8_P : (nb + 1) * _M8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=w2t[0:_M8_P, g0 : g0 + m, jt * _M8_P : (jt + 1) * _M8_P],
                    op=nl.copy,
                    data=tp[0:_M8_P, 0:m, 0:_M8_P],
                    scale=sc[0:_M8_P, 2:3],
                )
        kernel_assert((per // _M8_P) % 2 == 0, "(150 K3) an even number of token tiles per program")
        for mp in nl.affine_range(per // (2 * _M8_P)):
            m0a = pid * per + (2 * mp) * _M8_P
            m0b = m0a + _M8_P
            ra, rsa = _k150_mlpf_stage1(x, resid, r_out, w1t, sc, m0a, C, H, KB)
            rb, rsb = _k150_mlpf_stage1(x, resid, r_out, w1t, sc, m0b, C, H, KB)
            _k150_mlpf_stage2(y, w2t, sc, ra, rsa, m0a, C, H, HB)
            _k150_mlpf_stage2(y, w2t, sc, rb, rsb, m0b, C, H, HB)
        return y, r_out
'''

KBLOCK_LIN = r'''
    # ---- (150 K5) R150_KLIN_BWD: lin8_bwd_v with two token tiles interleaved (bit for bit) ----
    def _k150_l8b_stage1(dy, sc, m0, N):
        """(150 K5) lin8_bwd_v loop body, first half (dy load, per-token scale, scaled dy) for the tile at m0."""
        g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N])
        gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=g, axis=1)
        gmax_neg = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=gmax_neg, op=nl.minimum, data=g, axis=1, negate=True)
        nisa.tensor_tensor(dst=gmax, data1=gmax, data2=gmax_neg, op=nl.maximum)
        nisa.tensor_scalar(dst=gmax, data=gmax, op0=nl.maximum, operand0=1e-30)
        gs = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=gs, data=gmax)
        nisa.tensor_scalar(dst=gs, data=gs, op0=nl.multiply, operand0=240.0)
        cx = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=cx,
            data=gmax,
            op0=nl.multiply,
            operand0=sc[0:_L8_P, 1:2],
            op1=nl.multiply,
            operand1=6.0 / 240.0,
        )
        gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
        return gsc, cx

    def _k150_l8b_stage2(dx, wn8, gsc, cx, m0, N, K, NT):
        """(150 K5) lin8_bwd_v loop body, second half (dy^T, dx GEMM, store) for the tile at m0."""
        gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
        # Groups of at most 8 blocks; the tail group covers NT % 8 (36 = 4 x 8 + 4 at width 1536).
        for g0 in range(0, NT, 8):
            m = min(8, NT - g0)
            tpg = nl.ndarray((_L8_P, 8, _L8_P), dtype=gsc.dtype, buffer=nl.psum)
            for i in range(m):
                nt = g0 + i
                nisa.nc_transpose(
                    dst=tpg[0:_L8_P, i, 0:_L8_P],
                    data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                    engine=nisa.engine.tensor,
                )
            nisa.tensor_copy(dst=gt[0:_L8_P, g0 : g0 + m, 0:_L8_P], src=tpg[0:_L8_P, 0:m, 0:_L8_P])
        xs = nl.ndarray((_L8_P, K), dtype=gsc.dtype, buffer=nl.sbuf)
        for kb in range(K // 512):
            ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
            for s in range(NT // 2):
                nisa.nc_matmul(
                    dst=ps,
                    stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                    moving=wn8[0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512],
                    perf_mode=nisa.matmul_perf_mode.double_row,
                    accumulate=s > 0,
                )
            nisa.activation(
                dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512], op=nl.copy, data=ps, scale=cx
            )
        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs)

    @nki.jit
    def lin8_bwd_v_k150(dy, w, scales):
        """(150 K5) lin8_bwd_v with two token tiles interleaved per loop iteration (each tile's instructions unchanged). [max|x| as max(rowmax(x), -rowmin(x)) on VectorE instead of a ScalarE abs pass: same value, bitwise.] FP8 dgrad dx = dy W for dy [M,N] bf16, W [N,K]: per-token dy scale, W in natural layout."""
        M, N = dy.shape
        K = w.shape[1]
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=wn, src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K]
            )
            nisa.activation(dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1])
        kernel_assert((per // _L8_P) % 2 == 0, "(150 K5) an even number of token tiles per program")
        for mp in nl.affine_range(per // (2 * _L8_P)):
            m0a = pid * per + (2 * mp) * _L8_P
            m0b = m0a + _L8_P
            gsa, cxa = _k150_l8b_stage1(dy, sc, m0a, N)
            gsb, cxb = _k150_l8b_stage1(dy, sc, m0b, N)
            _k150_l8b_stage2(dx, wn8, gsa, cxa, m0a, N, K, NT)
            _k150_l8b_stage2(dx, wn8, gsb, cxb, m0b, N, K, NT)
        return dx
'''

KBLOCK_CE = r'''
    # ---- (150 K4) R150_KCE_BWD: softcap_ce_bwd3_ip with ScalarE/VectorE overlapped per chunk group (bit for bit) ----
    @nki.jit
    def softcap_ce_bwd3_ip_k150(logits, targets, lse, gscale, cap=_ce2_DEFAULT_CAP, chunk=_ce2_DEFAULT_CHUNK,
                                fixup="scatter", group=8, shift=None):
        """(150 K4) softcap_ce_bwd3_ip with each tile's chunks in groups of `group` (ScalarE: tanh of the group, exp
        of the group; then VectorE for the group), so VectorE works on one group while ScalarE runs the next and the
        live fp32 SBUF tiles halve; every element sees the same instructions (2 table switches per group). shift not None:
        softcap_ce_bwd3_ip_sh's (149) tanh bias shift / cap, as that kernel.
        dlogits = bf16((softmax(c) - onehot(target)) * (1 - t^2) * gscale).

        Args:
            logits: bf16 [N, V] row-major contiguous.
            targets: int32 [N], values in [0, V).
            lse: fp32 [N, 1] from softcap_ce_fwd.
            gscale: fp32 [1], upstream gradient of the mean loss divided by N.
            cap: softcap constant (trace-time float), must match the forward.
            chunk: V columns per instruction (trace-time int, divides V).
            fixup: "scatter" (dense g*p*(1-t^2) + per-tile indirect HBM overwrite of
                the target entry) or "dense" (v1 full-width one-hot compare).

        Returns:
            dlogits: bf16 [N, V] (dtype of logits).
        """
        N, V = _ce2__check_inputs(logits, targets, chunk)
        _ce2_kernel_assert(tuple(lse.shape) == (N, 1), f"lse must be [{N}, 1], got {tuple(lse.shape)}")
        _ce2_kernel_assert(tuple(gscale.shape) == (1,), f"gscale must be [1], got {tuple(gscale.shape)}")
        _ce2_kernel_assert(fixup == "scatter", "(150 K4) scatter fixup only")
        n_chunks = V // chunk
        cap = float(cap)
        _sh_b = None
        if shift is not None:   # (149) R149_SOFTCAP_OFFSET: softcap_ce_bwd3_ip_sh's tanh bias
            _sh_b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=_sh_b, value=float(shift) / cap)

        dz_out = logits   # (hbm1) in place: targets gathered first, each tile read whole before its stores

        first_tile, n_loc = _ce2__program_shard(N // _ce2_P_TILE)
        if n_loc > 0:
            row_base = first_tile * _ce2_P_TILE
            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))

            tgt, flat = _ce2__target_offsets(targets, row_base, n_loc, V)
            lse_all = _ce2__load_tile_major(lse, row_base, n_loc, nl.float32)
            neg_lse = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg_lse, data=lse_all, op0=nl.multiply, operand0=-1.0)

            if fixup == "scatter":
                # target entries, all tiles at once: fix = bf16((g - g t^2) * (p - 1))
                z_tgt = _ce2__gather_targets(logits, flat, row_base, n_loc, V)
                t_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=t_t, op=nl.tanh, data=z_tgt, bias=_sh_b, scale=1.0 / cap)
                x_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_t, data=t_t, op0=nl.multiply, operand0=cap,
                                          op1=nl.add, operand1=neg_lse)
                pm1 = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=pm1, op=nl.exp, data=x_t)
                nisa.tensor_scalar(dst=pm1, data=pm1, op0=nl.subtract, operand0=1.0)
                w_t = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=w_t, data=t_t, op0=nl.multiply, operand0=g_col,
                                          op1=nl.multiply, operand1=t_t)
                fix = nl.ndarray((_ce2_P_TILE, n_loc), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=fix, data=w_t, op0=nl.subtract, operand0=g_col,
                                          reverse0=True, op1=nl.multiply, operand1=pm1)
            else:
                iota_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.iota(dst=iota_sb, pattern=[[1, chunk]], offset=0, channel_multiplier=0)
                tgt_f = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=tgt_f, src=tgt)
                tgt_sh = []
                for k in range(n_chunks):
                    sh = nl.ndarray((_ce2_P_TILE, n_loc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sh, data=tgt_f, op0=nl.subtract, operand0=float(k * chunk))
                    tgt_sh.append(sh)

            for tile_idx in range(n_loc):
                row0 = row_base + tile_idx * _ce2_P_TILE
                bias = _ce2__col_view(neg_lse, n_loc, tile_idx)

                # (150 K4) per group of chunks: ScalarE tanh then exp, then VectorE (same per-element instructions)
                _ce2_kernel_assert(n_chunks % group == 0, "(150 K4) group must divide the chunk count")
                for g0 in range(0, n_chunks, group):
                    t_tiles = []
                    for k in range(g0, g0 + group):
                        col0 = k * chunk
                        z_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=z_sb, src=logits[row0:row0 + _ce2_P_TILE, col0:col0 + chunk])
                        t_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=t_sb, op=nl.tanh, data=z_sb, bias=_sh_b, scale=1.0 / cap)
                        t_tiles.append(t_sb)
                    p_tiles = []
                    for k in range(g0, g0 + group):
                        p_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=p_sb, op=nl.exp, data=t_tiles[k - g0], bias=bias, scale=cap)
                        p_tiles.append(p_sb)
                    for k in range(g0, g0 + group):
                        col0 = k * chunk
                        t_sb = t_tiles[k - g0]
                        p_sb = p_tiles[k - g0]
                        nisa.scalar_tensor_tensor(dst=t_sb, data=t_sb, op0=nl.multiply, operand0=g_col,
                                                  op1=nl.multiply, operand1=t_sb)
                        dz_sb = nl.ndarray((_ce2_P_TILE, chunk), dtype=logits.dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=dz_sb, data=t_sb, op0=nl.subtract, operand0=g_col,
                                                  reverse0=True, op1=nl.multiply, operand1=p_sb)
                        nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=dz_out[row0:row0 + _ce2_P_TILE, col0:col0 + chunk], src=dz_sb)

                if fixup == "scatter":
                    # overwrite dz[row, target] (must follow this tile's dense store: HBM WAW)
                    nisa.dma_copy(dst=_ce2__flat_target_view(dz_out, flat, row_base, n_loc, tile_idx, V),
                                  src=fix[0:_ce2_P_TILE, tile_idx:tile_idx + 1])

        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done
'''


def sub_once(text: str, old: str, new: str, what: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"anchor {what!r} matched {n} times (need exactly 1)")
    return text.replace(old, new)


def main() -> int:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text()
    if "fa_attn_bwd_k150" in text:
        raise SystemExit("input already carries the K1 kernels")
    kblock = KBLOCK.strip("\n") + "\n"
    # 1. kernels (inside the PM attention `if _NKI_AVAILABLE:` block, after fa_attn_bwd_pm2c_t)
    anchor1 = "    @nki.jit\n    def fa_attn_fwd_pm_doc(q, k, v, scale, doc):\n"
    text = sub_once(text, anchor1, kblock + "\n\n" + anchor1, "def fa_attn_fwd_pm_doc")
    # 2. switch parsing (module level, before the autograd function that reads it)
    anchor2 = "class _FastAttentionPM(torch.autograd.Function):\n"
    parse = '''# (150 K1) R150_KATTN_FWD / R150_KATTN_BWD: cfg masks of fa_attn_fwd_k150 / fa_attn_bwd_k150 (see patch_kern.py);
# unset or empty = FM3's fa_attn_fwd_pm_not / fa_attn_bwd_pm2_t (and R119_SPDC_ATTN_CAUSAL's swap, if set).
def _k150_cfg(name: str, raw: str, allowed: int) -> int:
    """raw = the literal os.environ read at the call site (so the submission freezer can redirect it)."""
    if raw == "":
        return -1
    cfg = int(raw)
    if cfg < 0 or cfg & ~allowed:
        raise ValueError(f"(150 K1) {name}={raw!r}: a bit mask within {allowed}")
    return cfg


KATTN_FWD150 = _k150_cfg("R150_KATTN_FWD", os.environ.get("R150_KATTN_FWD", ""), 4 | 8)
KATTN_BWD150 = _k150_cfg("R150_KATTN_BWD", os.environ.get("R150_KATTN_BWD", ""), 127)
KMLP_BWD150 = _k150_cfg("R150_KMLP_BWD", os.environ.get("R150_KMLP_BWD", ""), 1) == 1
KMLP_FWD150 = _k150_cfg("R150_KMLP_FWD", os.environ.get("R150_KMLP_FWD", ""), 1) == 1
KLIN_BWD150 = _k150_cfg("R150_KLIN_BWD", os.environ.get("R150_KLIN_BWD", ""), 1) == 1
KCE_BWD150 = _k150_cfg("R150_KCE_BWD", os.environ.get("R150_KCE_BWD", ""), 1) == 1


'''
    text = sub_once(text, anchor2, parse + anchor2, "class _FastAttentionPM")
    # 3. dispatch
    old_f = "            o, lse = fa_attn_fwd_pm_not[2](q3, k3, v3, scale)\n"
    new_f = ("            if KATTN_FWD150 >= 0:   # (150 K1) R150_KATTN_FWD\n"
             "                o, lse = fa_attn_fwd_k150[2](q3, k3, v3, scale, KATTN_FWD150)\n"
             "            else:\n"
             "                o, lse = fa_attn_fwd_pm_not[2](q3, k3, v3, scale)\n")
    text = sub_once(text, old_f, new_f, "fa_attn_fwd_pm_not call")
    old_b = "            dq, dk, dv = fa_attn_bwd_pm2_t[2](q3, k3, v3, o, dy, lse, ctx.scale)\n"
    new_b = ("            if KATTN_BWD150 >= 0:   # (150 K1) R150_KATTN_BWD\n"
             "                dq, dk, dv = fa_attn_bwd_k150[2](q3, k3, v3, o, dy, lse, ctx.scale, KATTN_BWD150)\n"
             "            else:\n"
             "                dq, dk, dv = fa_attn_bwd_pm2_t[2](q3, k3, v3, o, dy, lse, ctx.scale)\n")
    text = sub_once(text, old_b, new_b, "fa_attn_bwd_pm2_t call")
    # 4. K3 MLP backward kernel (inside the FP8 MLP `if _NKI_AVAILABLE:` block, after mlp8_bwd_lean)
    anchor4 = "    # (spdB) R119_SPDB_SREUSE copies of the four FP8 MLP kernels (see patch_spdB.py)\n"
    text = sub_once(text, anchor4, KBLOCK_MLP.strip("\n") + "\n\n\n" + anchor4, "spdB SREUSE copies comment")
    # 5. dispatch at the two call sites
    for rvar in ("r", "rr"):
        old = f"        dx, dh = mlp8_bwd_lean[2](g, {rvar}, w1b, w2b, sc)\n"
        new = f"        dx, dh = (mlp8_bwd_lean_k150 if KMLP_BWD150 else mlp8_bwd_lean)[2](g, {rvar}, w1b, w2b, sc)   # (150 K3)\n"
        text = sub_once(text, old, new, f"mlp8_bwd_lean call ({rvar})")
    # 6. K3 MLP forward kernel (before mlp8_fwd_y, inside the same FP8 MLP block)
    anchor6 = "    @nki.jit\n    def mlp8_fwd_y(x, resid, w1, w2, scales):\n"
    text = sub_once(text, anchor6, KBLOCK_MLPF.strip("\n") + "\n\n\n" + anchor6, "def mlp8_fwd_y")
    # 7. dispatch at the two call sites
    for old_args in ("y, r = mlp8_fwd[2](x, resid, w1b, w2b, sc)", "out, rr = mlp8_fwd[2](h2, r2, w1b, w2b, sc)"):
        lhs, rhs = old_args.split(" = mlp8_fwd")
        new_args = f"{lhs} = (mlp8_fwd_k150 if KMLP_FWD150 else mlp8_fwd){rhs}   # (150 K3)"
        text = sub_once(text, f"            {old_args}\n", f"            {new_args}\n", f"mlp8_fwd call ({lhs})")
    # 8. K5 QKV dgrad kernel + dispatch
    anchor8 = "    @nki.jit\n    def lin8ve_bwd_v(dy, w, scales, lam):\n"
    text = sub_once(text, anchor8, KBLOCK_LIN.strip("\n") + "\n\n\n" + anchor8, "def lin8ve_bwd_v")
    text = sub_once(text, "        dx = lin8ve_bwd_v[2](g, wb, sc, lam32) if ctx.has_ve else lin8_bwd_v[2](g, wb, sc)\n",
                    "        dx = lin8ve_bwd_v[2](g, wb, sc, lam32) if ctx.has_ve else (lin8_bwd_v_k150 if KLIN_BWD150 else lin8_bwd_v)[2](g, wb, sc)   # (150 K5)\n",
                    "lin8_bwd_v call (_Fp8QkvRopeGatePM)")
    text = sub_once(text, "        return lin8_bwd_v[2](g, wb, sc), spdc_lin8_wgrad(ctx.w, g, x), None, None, None, None\n",
                    "        return (lin8_bwd_v_k150 if KLIN_BWD150 else lin8_bwd_v)[2](g, wb, sc), spdc_lin8_wgrad(ctx.w, g, x), None, None, None, None   # (150 K5)\n",
                    "lin8_bwd_v call (_Fp8QkvRopePM)")
    # 9. K4 CE backward + dispatch
    anchor9 = "    # (149) R149_SOFTCAP_OFFSET: softcap_ce_bwd3_ip with the cap C tanh((z + shift) / C): every tanh activation gets the\n"
    text = sub_once(text, anchor9, KBLOCK_CE.strip("\n") + "\n\n" + anchor9, "R149 softcap_ce_bwd3_ip_sh comment")
    text = sub_once(text, "            softcap_ce_bwd3_ip_sh[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT, chunk=2048)\n",
                    "            (softcap_ce_bwd3_ip_k150 if KCE_BWD150 else softcap_ce_bwd3_ip_sh)[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, shift=SOFTCAP_SHIFT, chunk=2048)   # (150 K4)\n",
                    "softcap_ce_bwd3_ip_sh call")
    text = sub_once(text, "        softcap_ce_bwd3_ip[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)\n",
                    "        (softcap_ce_bwd3_ip_k150 if KCE_BWD150 else softcap_ce_bwd3_ip)[2](logits, t32, lse, gscale, LOGIT_SOFTCAP, chunk=2048)   # (150 K4)\n",
                    "softcap_ce_bwd3_ip call")
    dst.write_text(text)
    print(hashlib.sha256(dst.read_bytes()).hexdigest(), dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
