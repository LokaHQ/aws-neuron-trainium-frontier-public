"""(xolt3) Multi-table gather-SUM fetch: olt_fetch_rows (OLT v4 kernel A) for K stacked exact-key tables.

NOT importable on its own: the NKI block below assumes the v4 kernel block of train_v33 / train_xolt2h (sha 7ba8411e /
xolt2h 87eba35f, the "(v29) OLT v4 kernels" section) is already in scope: O4_P, _o4_SW, _o4_load, _o4_store, _o4_cast,
_o4_cc_buffers, _o4_tok_buffers, _o4_fence, _o4_exchange, _o4_copy_rows, _o4_barrier, _o4_lnc, _o4_pick_group,
_o4_replica_group, _o4_done, O4_collectives_dispatch, nl, nisa, nki, ncc. Embedding into a train.py:
  * the lines between "# <<< xolt3-fetch-nki" and "# >>> xolt3-fetch-nki" (4-space indented, like the v4 block) go
    inside `if _NKI_AVAILABLE:` right after the v4 block;
  * the lines between "# <<< xolt3-fetch-torch" and "# >>> xolt3-fetch-torch" go at module level (torch only).
xolt3_k_fetch_devtest.py builds a standalone module = imports + the v4 block (extracted from train_xolt2h.py, sha-checked)
+ this file, for the NKI CPU simulator (--sim) and the device test.

Layout (the integrator's binding interface):
  table     [R_tot + 128, D] bf16 | fp32 | fp8e4m3, D = V / W = 512 per rank (this rank's column block of every row of
            every table). Tables stacked row-wise: table k = rows off_k .. off_k + R_k - 1. Row R_tot = "no key": MUST be
            zero (it is added like any other row). Rows R_tot + 1 .. R_tot + 127: scratch (never read by this kernel
            unless an id points there).
  ids_local int32 [K, N]   this rank's GLOBAL row ids (offset included), row k = table k; "no key" = R_tot.
  ids_g     int32 [W*K, N] written by the kernel: row j*K + k = rank j's ids for table k (for the K-table scatter).
  rbuf      bf16-typed [C*W*n, D/2] (fp8 e4m3 bytes), N = C*n positions per rank; written exactly as olt_fetch_rows:
            rows [i*W*n, (i+1)*W*n) = chunk i, block j = rank j's columns of this rank's chunk-i positions, so
            olt_add_from_buf (B) consumes it unchanged.
  send row r = j*n + q of chunk i = fp8_e4m3( sum_k fp32(table[ids_g[j*K + k, i*n + q]]) ), the fp32 sum in table order
  k = 0, 1, .., K-1 (((t0 + t1) + t2) + ..), one rounding to fp8 at the end (no scale: v4's rows are unscaled; |sum| must
  stay <= 240, e.g. K = 5 masters clamped at +-32 give <= 160). One all_to_all per chunk: exchange volume = one table's.

Accumulation modes (acc, static): the gathers are identical (K SWDGE indirect DMAs of 128 rows per 128-row tile, as v4);
only where the K rows are summed differs.
  acc=0  VectorE: tensor_tensor adds in fp32 into an SBUF accumulator; the last add writes fp8 directly (no cast pass).
  acc=1  TensorE: identity matmuls accumulate the K tiles in PSUM (fp32; TensorE is otherwise idle in this kernel);
         ScalarE / VectorE cast PSUM -> fp8 (alternating). Exact for bf16 / fp8 tables (x * 1.0, fp32 accumulate).
         fp32 tables run the fp32 TensorE path (bitwise on the device too).
  acc=2  DMA: the first gather lands in an fp32 SBUF accumulator (DMA dtype conversion), the others are DMA
         gather-RMW (nisa.dma_compute dst(SB) = dst(SB) + src(HBM)[ids], fp32 in the DMA engine); then the v4 cast.
  acc=3  INTERLEAVED (the fastest design; needs the interleaved stack and `shifts`): 2 gathers per position instead of
         K: one wide gather of the Kt token tables' shared row + the ctx gather, summed by shifted-identity TensorE
         matmuls with "no key" masks in the stationaries (see the acc=3 section below and xolt3_fetch.md for the exact
         row layout and id contract). Bitwise equal to the other modes on the same ids.
  acc=-1 (default) auto = 1. Device, 4 ranks, full per-rank shapes, K=5, ms/call: bf16 acc0 2.69 / acc1 2.51 / acc2 3.29;
         fp32 2.92 / 2.71 / 3.28 (every mode bitwise vs the torch reference, deterministic).
  K == 1 always takes v4's path (gather, one cast): bitwise olt_fetch_rows for a bf16 table.
loop=1 (static, CPU simulation only): no collectives; ids_g is an INPUT (already [W*K, N]) and each chunk's send buffer
is copied to its receive buffer, so rbuf chunk i = this rank's send rows (indexing / arithmetic check without ranks).
"""

# <<< xolt3-fetch-nki
if True:
    # ----------------------------------------------------------------------------------------------------------------
    # (xolt3) K-table gather-sum fetch (xolt3_k_fetch.py): olt_fetch_rows with every send row = fp8(sum_k table[id_k]).

    def _o4f_exchange(send, recv, rg, L, sync, loop, lid):
        """_o4_exchange, or (loop=1, CPU simulation) a local send -> recv copy of this program's half."""
        if loop:
            _o4_barrier(send, L, sync)
            _o4_barrier(recv, L, sync)
            rows = send.shape[0]
            lo = (rows * lid) // L
            hi = (rows * (lid + 1)) // L
            nisa.dma_copy(dst=recv[lo:hi, :], src=send[lo:hi, :], dge_mode=_o4_HW)
        else:
            _o4_exchange(send, recv, rg, L, sync)


    def _o4f_sum_consts(acc, tdt):
        """identity [128, 128] (acc=1: the stationary of the PSUM accumulation; fp32 if the table is fp32, else bf16)
        and 8 one-bank PSUM tiles [128, 512] fp32 (rotated over the groups' G column blocks)."""
        ident = None
        psb = []
        if acc == 1:
            idt = nl.bfloat16
            if tdt == nl.float32:
                idt = nl.float32
            tri = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.iota(dst=tri, pattern=[[1, O4_P]], offset=0, channel_multiplier=-1)                           # f - p
            ident = nl.ndarray((O4_P, O4_P), dtype=idt, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ident, data=tri, op0=nl.equal, operand0=0.0, engine=nisa.engine.vector)  # f == p
            for q in range(8):
                psb.append(nl.ndarray((O4_P, 512), dtype=nl.float32, buffer=nl.psum))
        return ident, psb


    def _o4f_gather_sum_chunk(s8, table, idsrc, i, n, N, D, G, Tp, t0, jlo, JW, k, alt, K, acc, ident, psb):
        """s8[r] = fp8(sum_kt table[id_kt(i, r)]) for this program's tiles t0..t0+Tp (rank blocks jlo..jlo+JW) of chunk
        i, id_kt(i, j*n + q) = idsrc[j*K + kt, i*n + q]. _o4_gather_chunk with K id tiles: gidx_kt[p, c] = table-kt id of
        row (t0 + (c//G)*G)*O4_P + p*G + c%G (one static HWDGE load per rank block and table)."""
        Tn = n // O4_P
        NGj = Tn // G
        gidx = []
        for kt in range(K):
            gk = nl.ndarray((O4_P, Tp), dtype=nl.int32, buffer=nl.sbuf)
            for jj in range(JW):
                _o4_load(gk.ap(pattern=[[Tp, O4_P], [G, NGj], [1, G]], offset=jj * Tn),
                         idsrc.ap(pattern=[[G, O4_P], [G * O4_P, NGj], [1, G]], offset=((jlo + jj) * K + kt) * N + i * n),
                         jj + kt)
            gidx.append(gk)
        for g in range(Tp // G):
            obs = nl.ndarray((O4_P, G * D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            if K == 1 or acc != 2:
                gbs = []
                for kt in range(K):
                    gb = nl.ndarray((O4_P, G * D), dtype=table.dtype, buffer=nl.sbuf)
                    for j in range(G):
                        c = g * G + j
                        nisa.dma_copy(dst=gb[0:O4_P, j * D:(j + 1) * D],
                                      src=table.ap(pattern=[[D, O4_P], [1, D]], offset=0,
                                                   vector_offset=gidx[kt][0:O4_P, c:c + 1], indirect_dim=0),
                                      dge_mode=_o4_SW)
                    gbs.append(gb)
                if K == 1:
                    _o4_cast(obs, gbs[0], k, alt, 1.0)
                elif acc == 0:
                    if K == 2:
                        nisa.tensor_tensor(dst=obs, data1=gbs[0], data2=gbs[1], op=nl.add, engine=nisa.engine.vector)
                    else:
                        ab = nl.ndarray((O4_P, G * D), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=ab, data1=gbs[0], data2=gbs[1], op=nl.add, engine=nisa.engine.vector)
                        for kt in range(2, K - 1):
                            nisa.tensor_tensor(dst=ab, data1=ab, data2=gbs[kt], op=nl.add, engine=nisa.engine.vector)
                        nisa.tensor_tensor(dst=obs, data1=ab, data2=gbs[K - 1], op=nl.add, engine=nisa.engine.vector)
                else:
                    for j in range(G):
                        ps = psb[(g * G + j) % 8][0:O4_P, 0:D]
                        for kt in range(K):
                            nisa.nc_matmul(dst=ps, stationary=ident, moving=gbs[kt][0:O4_P, j * D:(j + 1) * D],
                                           accumulate=(kt > 0))
                        _o4_cast(obs[0:O4_P, j * D:(j + 1) * D], ps, j, alt, 1.0)
            else:
                ab = nl.ndarray((O4_P, G * D), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(G):
                    c = g * G + j
                    a_j = ab[0:O4_P, j * D:(j + 1) * D]
                    nisa.dma_copy(dst=a_j,
                                  src=table.ap(pattern=[[D, O4_P], [1, D]], offset=0,
                                               vector_offset=gidx[0][0:O4_P, c:c + 1], indirect_dim=0),
                                  dge_mode=_o4_SW)
                    for kt in range(1, K):
                        view = table.ap(pattern=[[D, O4_P], [1, D]], offset=0, vector_offset=gidx[kt][0:O4_P, c:c + 1],
                                        indirect_dim=0)
                        nisa.dma_compute(dst=a_j, srcs=[a_j, view], reduce_op=nl.add)
                _o4_cast(obs, ab, k, alt, 1.0)
            base = (t0 + g * G) * O4_P
            _o4_store(s8.ap(pattern=[[G * D, O4_P], [1, G * D]], offset=base * D), obs)
            k += 1
        return k


    # ---- (xolt3) acc=3: interleaved token tables (one wide gather per position) + shifted-identity sums on TensorE
    # Stack layout (the integrator's R119_XOLT_LAYOUT=interleaved): the Kt token-keyed tables (prev, skip...) share a
    # row per token, table k at global row Kt*tok + k, ctx rows after. One SWDGE gather of the wide row Kt*tok_u (Kt*D
    # contiguous elements) at source position u brings prev for u AND skip slot k for target u + shift_k. Tiles overlap
    # by H = max shift: source partition p = position T0 - H + p, outputs H..127 = targets T0 .. T0 + 127 - H (so every
    # shifted source is inside the same tile; TS = 128 - H targets per tile, NT = ceil(n / TS) tiles per rank block).
    # out[m] = sum_k sum_p' Zk[p', m] * W[p', k-block] (+ ctx), Zk[p', m] = [m - p' == shift_k] * valid_k(target m),
    # valid_k = (ids[k][target] != R_tot): accumulated in PSUM in table order (bitwise the plain modes' sum).

    def _o4f_ilv_consts(shifts, tdt):
        sdt = nl.bfloat16
        if tdt == nl.float32:
            sdt = nl.float32
        tri = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=tri, pattern=[[1, O4_P]], offset=0, channel_multiplier=-1)                               # m - p'
        zs = []
        for s in shifts:
            z = nl.ndarray((O4_P, O4_P), dtype=sdt, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=z, data=tri, op0=nl.equal, operand0=float(s), engine=nisa.engine.vector)
            zs.append(z)
        psb = []
        for q in range(8):
            psb.append(nl.ndarray((O4_P, 512), dtype=nl.float32, buffer=nl.psum))
        return zs, psb, sdt


    def _o4f_ilv_pad(idsP, idsrc, K, N, NP, PF, PB, jlo, JW, R):
        """idsP [W*K, NP] = idsrc rows with PF front / PB back pad columns, for this program's rank blocks: pads of the
        prev row (k = 0) = 0 (token 0's rows: finite, only ever multiplied by a zero mask), of the other rows = R (the
        zero row / invalid). Position q of row r lives at column PF + q."""
        nisa.dma_copy(dst=idsP.ap(pattern=[[NP, JW * K], [1, N]], offset=jlo * K * NP + PF),
                      src=idsrc.ap(pattern=[[N, JW * K], [1, N]], offset=jlo * K * N), dge_mode=_o4_HW)
        pz = nl.ndarray((JW, PB), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=pz, pattern=[[0, PB]], offset=0, channel_multiplier=0)
        pr = nl.ndarray((JW, PB), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=pr, pattern=[[0, PB]], offset=R, channel_multiplier=0)
        for kk in range(K):
            src = pr
            if kk == 0:
                src = pz
            _o4_load(idsP.ap(pattern=[[K * NP, JW], [1, PF]], offset=(jlo * K + kk) * NP), src[0:JW, 0:PF], kk)
            _o4_load(idsP.ap(pattern=[[K * NP, JW], [1, PB]], offset=(jlo * K + kk) * NP + PF + N), src[0:JW, 0:PB], kk + 1)


    def _o4f_ilv_chunk(s8, table, idsP, i, n, NP, PF, D, K, Kt, shifts, H, jlo, JW, R, zs, psb, sdt, k, alt):
        """s8 rows j*n + q (rank blocks jlo..jlo+JW of chunk i) = fp8(sum_k table[id_k(rank j, i*n + q)]) via the
        interleaved wide rows (see above)."""
        TS = O4_P - H
        NT = (n + TS - 1) // TS
        has_ctx = K > Kt
        for jj in range(JW):
            j = jlo + jj
            rowb = j * K * NP + PF + i * n - H          # padded column of tile 0's source partition 0, row k = 0
            gw = nl.ndarray((O4_P, NT), dtype=nl.int32, buffer=nl.sbuf)
            _o4_load(gw, idsP.ap(pattern=[[1, O4_P], [TS, NT]], offset=rowb), jj)
            gx = None
            if has_ctx:
                gx = nl.ndarray((O4_P, NT), dtype=nl.int32, buffer=nl.sbuf)
                _o4_load(gx, idsP.ap(pattern=[[1, O4_P], [TS, NT]], offset=rowb + Kt * NP), jj + 1)
            vm = None
            if Kt > 1:
                vid = nl.ndarray((O4_P, (Kt - 1) * NT), dtype=nl.int32, buffer=nl.sbuf)
                for kk in range(1, Kt):         # [p', c] = id_k of the target fed by source p' (position + shift_k)
                    _o4_load(vid[0:O4_P, (kk - 1) * NT:kk * NT],
                             idsP.ap(pattern=[[1, O4_P], [TS, NT]], offset=rowb + kk * NP + shifts[kk]), jj + kk)
                vf = nl.ndarray((O4_P, (Kt - 1) * NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=vf, src=vid, engine=nisa.engine.vector)
                vm = nl.ndarray((O4_P, (Kt - 1) * NT), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=vm, data=vf, op0=nl.not_equal, operand0=float(R), engine=nisa.engine.vector)
            for c in range(NT):
                cnt = n - c * TS
                if cnt > TS:
                    cnt = TS
                q = H + cnt                      # source partitions this tile needs (< 128 only in the last tile)
                wt = nl.ndarray((O4_P, Kt * D), dtype=table.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt[0:q, 0:Kt * D], src=table.ap(pattern=[[Kt * D, q], [1, Kt * D]], offset=0,
                                                                  vector_offset=gw[0:q, c:c + 1], indirect_dim=0),
                              dge_mode=_o4_SW)
                xt = None
                if has_ctx:
                    xt = nl.ndarray((O4_P, D), dtype=table.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=xt[0:q, 0:D], src=table.ap(pattern=[[D, q], [1, D]], offset=0,
                                                                 vector_offset=gx[0:q, c:c + 1], indirect_dim=0),
                                  dge_mode=_o4_SW)
                sts = [zs[0]]
                for kk in range(1, Kt):
                    st = nl.ndarray((O4_P, O4_P), dtype=sdt, buffer=nl.sbuf)
                    col = (kk - 1) * NT + c
                    nisa.tensor_scalar(dst=st, data=zs[kk], op0=nl.multiply, operand0=vm[0:O4_P, col:col + 1],
                                       engine=nisa.engine.vector)
                    sts.append(st)
                ps = psb[k % 8][0:O4_P, 0:D]
                for kk in range(Kt):
                    nisa.nc_matmul(dst=ps, stationary=sts[kk][0:q, 0:O4_P], moving=wt[0:q, kk * D:(kk + 1) * D],
                                   accumulate=(kk > 0))
                if has_ctx:
                    nisa.nc_matmul(dst=ps, stationary=zs[0][0:q, 0:O4_P], moving=xt[0:q, 0:D], accumulate=True)
                obs = nl.ndarray((O4_P, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                _o4_cast(obs, ps, k, alt, 1.0)
                _o4_store(s8.ap(pattern=[[D, cnt], [1, D]], offset=(j * n + c * TS) * D), obs[H:H + cnt, 0:D])
                k += 1
        return k


    @nki.jit
    def olt_fetch_sum_rows(rbuf, ids_g, table, ids_local, chunks=16, ntab=1, nbuf=3, fence=1, bar_sync=1, group=4,
                           cast_alt=1, acc=-1, loop=0, shifts=(), t8=0):
        """(A, xolt3) Start of the update. ids_local int32 [K, N] (this rank's GLOBAL row ids, row k = table k, "no key"
        = the zero row R_tot) is all-gathered into ids_g int32 [W*K, N] (row j*K + k = rank j's table-k ids); for every
        chunk i: send[r] = fp8(sum_k table[id_k(i, r)]) (fp32 sum in table order, one fp8 rounding); all_to_all; rbuf
        rows [i*W*n, (i+1)*W*n) = the received rows (exactly olt_fetch_rows' layout: olt_add_from_buf reads it as is).
        table [R_tot + 128, D] bf16 | fp32 | fp8; rbuf bf16-typed [C*W*n, D/2]; K = ntab; acc: see xolt3_k_fetch.py
        (-1 auto; 3 = interleaved token tables, needs shifts = (0, s_1, .., s_Kt-1): table k < Kt has global row Kt*tok + k
        and id_k[t] = ids[0][t - s_k] + k or R_tot); loop=1: CPU simulation (ids_g is an input, no collectives).
        t8=1: table is bf16-typed [R_tot + 128, D/2] holding fp8 e4m3 bytes (an fp8 fetch copy: half the gather bytes;
        each table is fp8-rounded before the sum). Launch [2] in O4_collectives_dispatch()."""
        R = table.shape[0] - O4_P
        if t8:
            table = table.view(nl.float8_e4m3)
        D = table.shape[1]
        K = ntab
        WK, N = ids_g.shape
        W = WK // K
        C = chunks
        n = N // C
        M = W * n
        L, lid = _o4_lnc()
        assert WK == W * K and N == C * n and n % O4_P == 0 and W % L == 0 and D % 2 == 0
        assert ids_local.shape[0] == K and ids_local.shape[1] == N and D <= 512
        mode = acc
        if mode < 0:
            mode = 1          # TensorE: fastest for bf16 and fp32 at K=5 on the device (bitwise), 4 ranks full shapes
        rg = _o4_replica_group(W)
        sends, recvs = _o4_cc_buffers(M, D, nbuf, "oltF")
        toks, tokd = _o4_tok_buffers(nbuf, W, "oltF")
        idsrc = ids_g
        if loop == 0:
            isrc = nl.ndarray((K, N), dtype=nl.int32, buffer=nl.shared_hbm, name="oltF_ids_src")
            idst = nl.ndarray((WK, N), dtype=nl.int32, buffer=nl.shared_hbm, name="oltF_ids_dst")
            nisa.dma_copy(dst=isrc, src=ids_local)          # collectives cannot read kernel IO tensors
            _o4_barrier(isrc, L, bar_sync)
            ncc.all_gather(srcs=[isrc], dsts=[idst], replica_group=rg, collective_dim=0)
            _o4_barrier(idst, L, bar_sync)
            wlo = (WK * lid) // L
            whi = (WK * (lid + 1)) // L
            nisa.dma_copy(dst=ids_g[wlo:whi, :], src=idst[wlo:whi, :])
            idsrc = idst
        if mode == 3:
            Kt = len(shifts)
            H = 0
            for sv in shifts:
                if sv > H:
                    H = sv
            assert Kt >= 1 and shifts[0] == 0 and (K == Kt or K == Kt + 1) and 1 <= H < O4_P
            PF = H
            PB = O4_P
            NP = PF + N + PB
            idsP = nl.ndarray((WK, NP), dtype=nl.int32, buffer=nl.shared_hbm, name="oltF_ids_pad")
            JW0 = W // L
            _o4f_ilv_pad(idsP, idsrc, K, N, NP, PF, PB, lid * JW0, JW0, R)
            zs, psb, sdt = _o4f_ilv_consts(shifts, table.dtype)
            ident = None
        else:
            ident, psb = _o4f_sum_consts(mode, table.dtype)
        Tg = M // O4_P
        Tgp = Tg // L
        tg0 = lid * Tgp
        JW = W // L
        jlo = lid * JW
        G = _o4_pick_group(n // O4_P, group)
        kg = 0
        for v in range(C + 1):
            if v < C:
                b = v % nbuf
                if fence and v >= nbuf and loop == 0:
                    _o4_fence(recvs[b], toks[b], tokd[b], rg, L)
                if mode == 3:
                    kg = _o4f_ilv_chunk(sends[b].view(nl.float8_e4m3), table, idsP, v, n, NP, PF, D, K, Kt, shifts, H, jlo,
                                        JW, R, zs, psb, sdt, kg, cast_alt)
                else:
                    kg = _o4f_gather_sum_chunk(sends[b].view(nl.float8_e4m3), table, idsrc, v, n, N, D, G, Tgp, tg0, jlo,
                                               JW, kg, cast_alt, K, mode, ident, psb)
                _o4f_exchange(sends[b], recvs[b], rg, L, bar_sync, loop, lid)
            if v >= 1:
                u = v - 1
                _o4_barrier(recvs[u % nbuf], L, bar_sync)
                _o4_copy_rows(rbuf, u * M, recvs[u % nbuf], 0, M, L, lid, 4)
        return _o4_done()


    def xolt3_fetch_sum(rbuf, ids_g, table, ids_local, chunks=16, fence=1, acc=-1, group=4, nbuf=3, shifts=(), t8=0):
        """(xolt3) Launch olt_fetch_sum_rows[2] as XOLTrainer.prefetch launches olt_fetch_rows (inside
        O4_collectives_dispatch()). ids_local int32 [K, N] contiguous (K from its shape); ids_g int32 [W*K, N]; table
        [R_tot + 128, D] (row R_tot zero); rbuf bf16 [C*W*n, D/2]. acc=3 (interleaved layout) needs shifts, e.g. (0, 1, 2, 3)
        for prev + skips 2, 3, 4. Returns nothing (rbuf, ids_g written in place)."""
        K = int(ids_local.shape[0])
        if ids_g.shape[0] % K or ids_g.shape[1] != ids_local.shape[1] or ids_local.dtype != ids_g.dtype:
            raise ValueError(f"xolt3 fetch: ids_g {tuple(ids_g.shape)} / ids_local {tuple(ids_local.shape)} do not match")
        with O4_collectives_dispatch():
            olt_fetch_sum_rows[2](rbuf, ids_g, table, ids_local, chunks, K, nbuf, fence, 1, group, 1, acc, 0, tuple(shifts),
                                  t8)
# >>> xolt3-fetch-nki


# <<< xolt3-fetch-torch
def xolt3_fp8(x):
    """fp8 e4m3 rounding as the device delivers it (|x| <= 240: nl.float8_e4m3 == torch.float8_e4m3fn), as fp8."""
    return x.float().clamp(-240.0, 240.0).to(torch.float8_e4m3fn)


def xolt3_sum_rows(table, ids):
    """(xolt3) The kernel's arithmetic for one rank's block, any device: ids [K, P] (global row ids) ->
    fp32 [P, D] = ((table[ids[0]] + table[ids[1]]) + ..) in fp32, table order (fp8-round it with xolt3_fp8)."""
    ids = ids.to(device=table.device, dtype=torch.long)
    acc = table.index_select(0, ids[0]).float()
    for k in range(1, ids.shape[0]):
        acc = acc + table.index_select(0, ids[k]).float()
    return acc


def xolt3_check_interleaved(ids, shifts, none):
    """(xolt3) acc=3 contract on one rank's ids [K, N] (global rows; K = len(shifts) [+ 1 ctx]): for table k < Kt,
    ids[k][t] == none or (t >= s_k and ids[k][t] == ids[0][t - s_k] + k); ids[0] never none. Returns the number of
    violating entries (0 = OK)."""
    ids = ids.long()
    bad = int((ids[0] == none).sum())
    for k in range(1, len(shifts)):
        s = shifts[k]
        r = ids[k]
        exp = torch.full_like(r, -2)
        if s < r.shape[0]:
            exp[s:] = ids[0][:r.shape[0] - s] + k
        bad += int(((r != none) & (r != exp)).sum())
    return bad


def xolt3_send_chunk_ref(table, ids_all, K, i, n):
    """(xolt3) CPU reference of this rank's chunk-i send buffer as fp8 [W*n, D]: row j*n + q = fp8(sum_k
    table[ids_all[j*K + k, i*n + q]]), ids_all = the all-gathered ids [W*K, N] (ids_g)."""
    WK = ids_all.shape[0]
    blk = ids_all[:, i * n:(i + 1) * n].reshape(WK // K, K, n).permute(1, 0, 2).reshape(K, -1)   # [K, W*n]
    return xolt3_fp8(xolt3_sum_rows(table, blk))
# >>> xolt3-fetch-torch
