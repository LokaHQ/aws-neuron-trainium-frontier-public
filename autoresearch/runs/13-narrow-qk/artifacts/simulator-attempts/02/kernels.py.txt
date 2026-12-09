"""Draft QK96/V128 PM kernels. Preserves 128-lane attention with explicit zero padding."""
# ruff: noqa: F821

if _NKI_AVAILABLE:

    def _nq_pm_load_table(tab, T):
        """[128, (T/128)*D] bf16 table tile: partition p, tile t holds position t*128 + p."""
        D = 96
        NT = T // _PM_P
        t_sb = nl.ndarray((_PM_P, NT * D), dtype=tab.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=t_sb,
            src=tab.ap(pattern=[[D, _PM_P], [_PM_P * D, NT], [1, D]], offset=0),
        )
        return t_sb, NT * D

    def _nq_rope_bf16(
        src,
        src_ps,
        src_hs,
        src_off,
        dst,
        NH,
        cos_sb,
        sin_sb,
        tf,
        tab_off,
        inverse,
        sum_dtype,
        sin_engine,
    ):
        """_qkv4__rope_bf16 for one slot (S=1), with the two sin half-products on `sin_engine`."""
        D = 96
        F = NH * D
        prod = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=_qkv4__v(prod, F, F, 1, D, NH, 0, D),
            data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, D),
            data2=_qkv4__v(cos_sb, tf, D, 1, 0, NH, tab_off, D),
            op=nl.multiply,
        )
        sin_lo, sin_hi = (tab_off + 48, tab_off) if inverse else (tab_off, tab_off + 48)
        tmp = nl.ndarray((_qkv4_P_TILE, F), dtype=src.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=_qkv4__v(tmp, F, F, 1, D, NH, 0, 48),
            data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off + 48, 48),
            data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_lo, 48),
            op=nl.multiply,
            engine=sin_engine,
        )
        nisa.tensor_tensor(
            dst=_qkv4__v(tmp, F, F, 1, D, NH, 48, 48),
            data1=_qkv4__v(src, src_ps, 0, 1, src_hs, NH, src_off, 48),
            data2=_qkv4__v(sin_sb, tf, D, 1, 0, NH, sin_hi, 48),
            op=nl.multiply,
            engine=sin_engine,
        )
        nisa.tensor_tensor(dst=dst, data1=prod, data2=tmp, op=nl.add)

    @nki.jit
    def nq_lin8rope_fwd_pm(x, w, scales, cos, sin, ve, lam):
        """lin8rope_fwd writing q, k, v in PM layout. Slot j of a 512-token unit is the natural
        128-token tile 4*blk + j (partition p = token p of the tile)."""
        M, K = x.shape
        N3 = w.shape[0]
        C, D, DQ = K, 128, 96
        H, G = C // D, _QR_G
        Q, NH = H * DQ, 2 * H
        F, GD = 2 * Q, G * D
        T = cos.shape[0]
        NT, B = T // _PM_P, M // T
        n_blk, KB, NTW = T // (_L8_P * G), K // _L8_P, N3 // _L8_P
        has_ve = ve != None  # noqa: E711
        assert C == 1024 and H == 8 and N3 == 2560
        assert T % 512 == 0 and M % T == 0 and tuple(cos.shape) == (T, DQ)
        assert tuple(sin.shape) == (T, DQ) and tuple(w.shape) == (N3, K)
        q_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        k_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v_hbm = nl.ndarray((B, H, T, D), dtype=x.dtype, buffer=nl.shared_hbm)
        rstd_hbm = nl.ndarray((M, NH), dtype=nl.float32, buffer=nl.shared_hbm)

        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = F
        if has_ve:
            lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
            cv = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=cv,
                data=sc[0:_L8_P, 1:2],
                op0=nl.multiply,
                operand0=lm[0:_L8_P, 0:1],
            )
        wt = nl.ndarray((_L8_P, KB, N3), dtype=_L8_F8, buffer=nl.sbuf)
        for nt in range(NTW):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge,
                dst=wn,
                src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K],
            )
            tp = nl.ndarray((_L8_P, KB, _L8_P), dtype=w.dtype, buffer=nl.psum)
            for kb in range(KB):
                nisa.nc_transpose(
                    dst=tp[0:_L8_P, kb, 0:_L8_P],
                    data=wn[0:_L8_P, kb * _L8_P : (kb + 1) * _L8_P],
                    engine=nisa.engine.tensor,
                )
            nisa.activation(
                dst=wt[0:_L8_P, 0:KB, nt * _L8_P : (nt + 1) * _L8_P],
                op=nl.copy,
                data=tp,
                scale=sc[0:_L8_P, 0:1],
            )

        eps_sb = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=eps_sb, value=_qkv4_RMS_EPS)
        cos_sb, tf = _nq_pm_load_table(cos, T)
        sin_sb, _ = _nq_pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)

        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _L8_P * G
                pm_off = (
                    b * H * T * D + blk * GD
                )  # (b*H + h)*T*D + p*NT*D + (4*blk + j)*D
                xs4 = nl.ndarray(
                    (_L8_P, G * K), dtype=x.dtype, buffer=nl.sbuf
                )  # (j, k)
                nisa.dma_copy(
                    dge_mode=nisa.dge_mode.hwdge,
                    dst=xs4,
                    src=x.ap(
                        pattern=[[K, _L8_P], [_L8_P * K, G], [1, K]], offset=row0 * K
                    ),
                )
                if has_ve:
                    vs4 = nl.ndarray((_L8_P, G * C), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dge_mode=nisa.dge_mode.hwdge,
                        dst=vs4,
                        src=ve.ap(
                            pattern=[[C, _L8_P], [_L8_P * C, G], [1, C]],
                            offset=row0 * C,
                        ),
                    )
                ys = nl.ndarray(
                    (_L8_P, G * N3), dtype=x.dtype, buffer=nl.sbuf
                )  # (j, n)
                for j in range(G):
                    tpx = nl.ndarray((_L8_P, KB, _L8_P), dtype=x.dtype, buffer=nl.psum)
                    for kb in range(KB):
                        nisa.nc_transpose(
                            dst=tpx[0:_L8_P, kb, 0:_L8_P],
                            data=xs4[
                                0:_L8_P, j * K + kb * _L8_P : j * K + (kb + 1) * _L8_P
                            ],
                            engine=nisa.engine.tensor,
                        )
                    xt = nl.ndarray((_L8_P, KB, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
                    nisa.activation(dst=xt, op=nl.copy, data=tpx, scale=_L8_X_SCALE)
                    for nb in range(N3 // 512):
                        ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                        for s in range(KB // 2):
                            nisa.nc_matmul(
                                dst=ps,
                                stationary=xt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                                moving=wt[
                                    0:_L8_P,
                                    2 * s : 2 * s + 2,
                                    nb * 512 : (nb + 1) * 512,
                                ],
                                perf_mode=nisa.matmul_perf_mode.double_row,
                                accumulate=s > 0,
                            )
                        c0 = j * N3 + nb * 512
                        if has_ve and nb * 512 >= V0:
                            j0 = nb * 512 - V0
                            nisa.activation(
                                dst=ys[0:_L8_P, c0 : c0 + 512],
                                op=nl.copy,
                                data=ps,
                                scale=cv,
                            )
                            nisa.scalar_tensor_tensor(
                                dst=ys[0:_L8_P, c0 : c0 + 512],
                                data=vs4[0:_L8_P, j * C + j0 : j * C + j0 + 512],
                                op0=nl.multiply,
                                operand0=lm[0:_L8_P, 1:2],
                                op1=nl.add,
                                operand1=ys[0:_L8_P, c0 : c0 + 512],
                            )
                        else:
                            nisa.activation(
                                dst=ys[0:_L8_P, c0 : c0 + 512],
                                op=nl.copy,
                                data=ps,
                                scale=sc[0:_L8_P, 1:2],
                            )
                # v: (p, h, j, d) -> PM, 512 contiguous bytes per (partition, head)
                nisa.dma_copy(
                    dst=v_hbm.ap(
                        pattern=[[NT * D, _L8_P], [T * D, H], [D, G], [1, D]],
                        offset=pm_off,
                    ),
                    src=ys.ap(
                        pattern=[[G * N3, _L8_P], [D, H], [N3, G], [1, D]], offset=V0
                    ),
                )
                out_sb = nl.ndarray((_L8_P, NH * GD), dtype=x.dtype, buffer=nl.sbuf)
                nisa.memset(dst=out_sb, value=0)
                rstd_sb = nl.ndarray((_L8_P, G * NH), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(G):
                    tab_off = (blk * G + j) * DQ
                    y = nl.ndarray((_L8_P, F), dtype=x.dtype, buffer=nl.sbuf)
                    _nq_rope_bf16(
                        ys,
                        G * N3,
                        DQ,
                        j * N3,
                        y,
                        NH,
                        cos_sb,
                        sin_sb,
                        tf,
                        tab_off,
                        inverse=False,
                        sum_dtype=x.dtype,
                        sin_engine=_QR_SIN_ENGINE_FWD,
                    )
                    sq = nl.ndarray((_L8_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=sq, op=nl.square, data=y)
                    sumsq = nl.ndarray((_L8_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(
                        dst=sumsq,
                        op=nl.add,
                        data=sq.ap(pattern=[[F, _L8_P], [DQ, NH], [1, DQ]], offset=0),
                        axis=2,
                    )
                    nisa.activation(
                        dst=rstd_sb[0:_L8_P, j * NH : (j + 1) * NH],
                        op=nl.rsqrt,
                        data=sumsq,
                        scale=1.0 / DQ,
                        bias=eps_sb,
                    )
                    for hh in range(NH):
                        o0, cidx = hh * GD + j * D, j * NH + hh
                        nisa.activation(
                            dst=out_sb[0:_L8_P, o0 : o0 + DQ],
                            op=nl.copy,
                            data=y[0:_L8_P, hh * DQ : (hh + 1) * DQ],
                            scale=rstd_sb[0:_L8_P, cidx : cidx + 1],
                        )
                nisa.dma_copy(
                    dst=q_hbm.ap(
                        pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off
                    ),
                    src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, 0, GD),
                )
                nisa.dma_copy(
                    dst=k_hbm.ap(
                        pattern=[[NT * D, _L8_P], [T * D, H], [1, GD]], offset=pm_off
                    ),
                    src=_qkv4__v(out_sb, NH * GD, 0, 1, GD, H, H * GD, GD),
                )
                nisa.dma_copy(
                    dst=rstd_hbm.ap(
                        pattern=[[NH, _L8_P], [_L8_P * NH, G], [1, NH]],
                        offset=row0 * NH,
                    ),
                    src=rstd_sb,
                )
        return q_hbm, k_hbm, v_hbm, rstd_hbm

    @nki.jit
    def nq_ropenorm_bwd_pm(dq, dk, dv, q, k, cos, sin, rstd):
        """ropenorm_bwd2 with dq, dk, dv, q, k in PM layout; dqkv [N, 3C] token-major."""
        B, H, T, D = q.shape
        DQ, G, NH = 96, _QR_G, 2 * H
        F, N = 2 * H * DQ, B * T
        GD, GDQ, N3 = G * D, G * DQ, 2 * H * DQ + H * D
        NT, n_blk = T // _PM_P, T // (_PM_P * G)
        assert D == 128 and H == 8 and N3 == 2560 and T % 512 == 0
        dqkv_hbm = nl.ndarray((N, N3), dtype=q.dtype, buffer=nl.shared_hbm)
        cos_sb, tf = _nq_pm_load_table(cos, T)
        sin_sb, _ = _nq_pm_load_table(sin, T)
        first_seq, seq_count, _, _ = _qkv4__program_shard(B)
        for seq_idx in nl.affine_range(seq_count):
            for blk in range(n_blk):
                b = first_seq + seq_idx
                row0 = b * T + blk * _PM_P * G
                pm_off = b * H * T * D + blk * GD
                hp = [[NT * D, _PM_P], [T * D, H], [D, G], [1, DQ]]
                do_sb = nl.ndarray(
                    (_PM_P, NH * GDQ), dtype=q.dtype, buffer=nl.sbuf
                )  # (h, j, d)
                o_sb = nl.ndarray((_PM_P, NH * GDQ), dtype=q.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=do_sb.ap(
                        pattern=[[NH * GDQ, _PM_P], [GDQ, H], [DQ, G], [1, DQ]],
                        offset=0,
                    ),
                    src=dq.ap(pattern=hp, offset=pm_off),
                )
                nisa.dma_copy(
                    dst=do_sb.ap(
                        pattern=[[NH * GDQ, _PM_P], [GDQ, H], [DQ, G], [1, DQ]],
                        offset=H * GDQ,
                    ),
                    src=dk.ap(pattern=hp, offset=pm_off),
                )
                nisa.dma_copy(
                    dst=o_sb.ap(
                        pattern=[[NH * GDQ, _PM_P], [GDQ, H], [DQ, G], [1, DQ]],
                        offset=0,
                    ),
                    src=q.ap(pattern=hp, offset=pm_off),
                )
                nisa.dma_copy(
                    dst=o_sb.ap(
                        pattern=[[NH * GDQ, _PM_P], [GDQ, H], [DQ, G], [1, DQ]],
                        offset=H * GDQ,
                    ),
                    src=k.ap(pattern=hp, offset=pm_off),
                )
                rstd_sb = nl.ndarray(
                    (_PM_P, G * NH), dtype=nl.float32, buffer=nl.sbuf
                )  # (j, h)
                nisa.dma_copy(
                    dst=rstd_sb,
                    src=rstd.ap(
                        pattern=[[NH, _PM_P], [_PM_P * NH, G], [1, NH]],
                        offset=row0 * NH,
                    ),
                )
                out_sb = nl.ndarray(
                    (_PM_P, G * N3), dtype=q.dtype, buffer=nl.sbuf
                )  # (j, n)
                # dv: PM (p, h, j, d) -> v columns of the token rows (p, j, h, d)
                nisa.dma_copy(
                    dst=out_sb.ap(
                        pattern=[[G * N3, _PM_P], [N3, G], [D, H], [1, D]], offset=F
                    ),
                    src=dv.ap(
                        pattern=[[NT * D, _PM_P], [D, G], [T * D, H], [1, D]],
                        offset=pm_off,
                    ),
                )
                for j in range(G):
                    tab_off = (blk * G + j) * DQ
                    prod = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(
                        dst=_qkv4__v(prod, F, 0, 1, DQ, NH, 0, DQ),
                        data1=_qkv4__v(do_sb, NH * GDQ, 0, 1, GDQ, NH, j * DQ, DQ),
                        data2=_qkv4__v(o_sb, NH * GDQ, 0, 1, GDQ, NH, j * DQ, DQ),
                        op=nl.multiply,
                    )
                    dot = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_reduce(
                        dst=dot,
                        op=nl.add,
                        data=prod.ap(pattern=[[F, _PM_P], [DQ, NH], [1, DQ]], offset=0),
                        axis=2,
                    )
                    negm = nl.ndarray((_PM_P, NH), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=negm, data=dot, op0=nl.multiply, operand0=-1.0 / DQ
                    )
                    a = nl.ndarray((_PM_P, F), dtype=nl.float32, buffer=nl.sbuf)
                    dz = nl.ndarray((_PM_P, F), dtype=q.dtype, buffer=nl.sbuf)
                    for hh in range(NH):
                        o0 = hh * GDQ + j * DQ
                        cidx = j * NH + hh
                        nisa.scalar_tensor_tensor(
                            dst=a[0:_PM_P, hh * DQ : (hh + 1) * DQ],
                            data=o_sb[0:_PM_P, o0 : o0 + DQ],
                            op0=nl.multiply,
                            operand0=negm[0:_PM_P, hh : hh + 1],
                            op1=nl.add,
                            operand1=do_sb[0:_PM_P, o0 : o0 + DQ],
                        )
                        nisa.activation(
                            dst=dz[0:_PM_P, hh * DQ : (hh + 1) * DQ],
                            op=nl.copy,
                            data=a[0:_PM_P, hh * DQ : (hh + 1) * DQ],
                            scale=rstd_sb[0:_PM_P, cidx : cidx + 1],
                        )
                    _nq_rope_bf16(
                        dz,
                        F,
                        DQ,
                        0,
                        out_sb.ap(pattern=[[G * N3, _PM_P], [1, F]], offset=j * N3),
                        NH,
                        cos_sb,
                        sin_sb,
                        tf,
                        tab_off,
                        inverse=True,
                        sum_dtype=q.dtype,
                        sin_engine=_QR_SIN_ENGINE_BWD,
                    )
                nisa.dma_copy(
                    dst=dqkv_hbm.ap(
                        pattern=[[N3, _PM_P], [_PM_P * N3, G], [1, N3]],
                        offset=row0 * N3,
                    ),
                    src=out_sb,
                )
        return dqkv_hbm

    @nki.jit
    def nq_lin8_bwd(dy, w, scales):
        """FP8 dgrad dx = dy W for dy [M,N] bf16, W [N,K]: per-token dy scale, W in natural layout."""
        M, N = dy.shape
        K = w.shape[1]
        assert N == 2560 and K == 1024 and M % 256 == 0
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
                dge_mode=nisa.dge_mode.hwdge,
                dst=wn,
                src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K],
            )
            nisa.activation(
                dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1]
            )
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N]
            )
            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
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
                operand1=7.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g8 in nl.static_range((NT + 7) // 8):
                count = min(8, NT - g8 * 8)
                tpg = nl.ndarray((_L8_P, count, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in nl.static_range(count):
                    nt = g8 * 8 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(
                    dst=gt[0:_L8_P, g8 * 8 : g8 * 8 + count, 0:_L8_P], src=tpg
                )
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[
                            0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512
                        ],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512],
                    op=nl.copy,
                    data=ps,
                    scale=cx,
                )
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs
            )
        return dx

    @nki.jit
    def nq_lin8ve_bwd(dy, w, scales, lam):
        """lin8_bwd for the fused value-embedding QKV: the v columns of dy are scaled by lam0 first."""
        M, N = dy.shape
        K = w.shape[1]
        assert N == 2560 and K == 1024 and M % 256 == 0
        NT = N // _L8_P
        dx = nl.ndarray((M, K), dtype=dy.dtype, buffer=nl.shared_hbm)
        if nl.program_ndim() != 0:
            pid, npr = nl.program_id(axis=0), nl.num_programs(axes=0)
        else:
            pid, npr = 0, 1
        per = M // npr
        sc = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=scales.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        lm = nl.ndarray((_L8_P, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lm, src=lam.ap(pattern=[[0, _L8_P], [1, 2]], offset=0))
        V0 = N - K
        wn8 = nl.ndarray(
            (_L8_P, NT, K), dtype=_L8_F8, buffer=nl.sbuf
        )  # [n, nt, k] = W[nt*128+n, k]
        for nt in range(NT):
            wn = nl.ndarray((_L8_P, K), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge,
                dst=wn,
                src=w[nt * _L8_P : (nt + 1) * _L8_P, 0:K],
            )
            nisa.activation(
                dst=wn8[0:_L8_P, nt, 0:K], op=nl.copy, data=wn, scale=sc[0:_L8_P, 0:1]
            )
        for mt in nl.affine_range(per // _L8_P):
            m0 = pid * per + mt * _L8_P
            g = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=g, src=dy[m0 : m0 + _L8_P, 0:N]
            )
            nisa.activation(
                dst=g[0:_L8_P, V0:N],
                op=nl.copy,
                data=g[0:_L8_P, V0:N],
                scale=lm[0:_L8_P, 0:1],
            )
            ga = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=ga, op=nl.abs, data=g)
            gmax = nl.ndarray((_L8_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gmax, op=nl.maximum, data=ga, axis=1)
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
                operand1=7.0 / 240.0,
            )
            gsc = nl.ndarray((_L8_P, N), dtype=dy.dtype, buffer=nl.sbuf)
            nisa.activation(dst=gsc, op=nl.copy, data=g, scale=gs)
            gt = nl.ndarray((_L8_P, NT, _L8_P), dtype=_L8_F8, buffer=nl.sbuf)
            for g8 in nl.static_range((NT + 7) // 8):
                count = min(8, NT - g8 * 8)
                tpg = nl.ndarray((_L8_P, count, _L8_P), dtype=dy.dtype, buffer=nl.psum)
                for i in nl.static_range(count):
                    nt = g8 * 8 + i
                    nisa.nc_transpose(
                        dst=tpg[0:_L8_P, i, 0:_L8_P],
                        data=gsc[0:_L8_P, nt * _L8_P : (nt + 1) * _L8_P],
                        engine=nisa.engine.tensor,
                    )
                nisa.tensor_copy(
                    dst=gt[0:_L8_P, g8 * 8 : g8 * 8 + count, 0:_L8_P], src=tpg
                )
            xs = nl.ndarray((_L8_P, K), dtype=dy.dtype, buffer=nl.sbuf)
            for kb in range(K // 512):
                ps = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.psum)
                for s in range(NT // 2):
                    nisa.nc_matmul(
                        dst=ps,
                        stationary=gt[0:_L8_P, 2 * s : 2 * s + 2, 0:_L8_P],
                        moving=wn8[
                            0:_L8_P, 2 * s : 2 * s + 2, kb * 512 : (kb + 1) * 512
                        ],
                        perf_mode=nisa.matmul_perf_mode.double_row,
                        accumulate=s > 0,
                    )
                nisa.activation(
                    dst=xs[0:_L8_P, kb * 512 : (kb + 1) * 512],
                    op=nl.copy,
                    data=ps,
                    scale=cx,
                )
            nisa.dma_copy(
                dge_mode=nisa.dge_mode.hwdge, dst=dx[m0 : m0 + _L8_P, 0:K], src=xs
            )
        return dx


def _nq_pack_weights(qk, v):
    """Pack independent ANVIL projection parameters; gradients split through cat."""
    return torch.cat((qk, v), dim=0)


def _nq_ve_qkv_wgrad(dy, x, ve, lam, wb):
    """Keep BF16 matrix gradients and original value-mixture derivative policy."""
    v0 = dy.shape[1] - x.shape[1]
    dw = (dy.t() @ x).float()
    dwv = dw[v0:]
    dlam = torch.stack(
        [(dwv * wb[v0:].float()).sum(), (dy[:, v0:].float() * ve.float()).sum()]
    )
    return (
        torch.cat((dw[:v0], dwv * lam[0]), dim=0),
        dy[:, v0:] * lam[1].to(dy.dtype),
        dlam,
    )


_COMPILED_NQ_PACK = None
_COMPILED_NQ_VE_WGRAD = None


class _NarrowQkvRopePM(torch.autograd.Function):
    """Selected PM QK96/V128 path with explicit compact projection gradients."""

    @staticmethod
    def forward(ctx, x, w, ve, lam, cos2d, sin2d):
        wb, sc = _COMPILED_LIN8_PREP(w)
        lam32 = lam.detach().float().contiguous() if lam is not None else None
        q, k, v, rstd = nq_lin8rope_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32)
        ctx.has_ve = ve is not None
        ctx.save_for_backward(
            x,
            wb,
            sc,
            *((ve, lam32) if ve is not None else ()),
            q,
            k,
            rstd,
            cos2d,
            sin2d,
        )
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        if ctx.has_ve:
            x, wb, sc, ve, lam32, q, k, rstd, cos2d, sin2d = ctx.saved_tensors
        else:
            x, wb, sc, q, k, rstd, cos2d, sin2d = ctx.saved_tensors
        g = nq_ropenorm_bwd_pm[2](
            dq.contiguous(), dk.contiguous(), dv.contiguous(), q, k, cos2d, sin2d, rstd
        )
        if ctx.has_ve:
            dx = nq_lin8ve_bwd[2](g, wb, sc, lam32)
            dw, dve, dlam = _COMPILED_NQ_VE_WGRAD(g, x, ve, lam32, wb)
            return dx, dw, dve, dlam, None, None
        return (
            nq_lin8_bwd[2](g, wb, sc),
            _COMPILED_LIN8_BWD(g, x),
            None,
            None,
            None,
            None,
        )
