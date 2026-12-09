"""(xolt3) Backward K-table exchange + scatter + fused row-SGD for the XOLT v3 output logit tables (NKI, trn2, LNC2).

Layout (integrator's binding interface): every table is stacked row-wise in ONE tensor `master` [R_tot + 128, D]
(D = 512 columns per rank; table k = rows off_k .. off_k + R_k - 1; row R_tot = "no key", always zero; rows
R_tot + 1 .. R_tot + 127 scratch). Row ids are GLOBAL (offset included); "no key" = R_tot. ids_g int32 [W*K, N]: row j*K + k
= rank j's ids for table k (N = 16,384 positions per rank). rbuf: bf16-typed [C*W*n, D/2] holding fp8 e4m3 bytes, the send
layout olt_take_to_buf writes (chunk i, block j = this rank's dlogits*128*N for rank j's columns). step: fp32 per row,
step[r] = -lr*lrm / ((n0 + max(C_r, hits_r)) * 128), 0 on no-key / scratch rows. Update: for every table k and position:
master[id_k] += step[id_k] * (sum of every received row with that id) (duplicates summed exactly in fp32).

Two kernels (text embedded into train_xolt3h.py; the v4 block's names O4_P, _o4_* , nl, nisa, nki, ncc must be in scope):

1. olt_exchange_scatter_apply(master, rbuf, ids_g, step, chunks=16, ntab=K, nbuf=3, fence=1, bar_sync=1, group=8)
   The binding signature. v4 structure (one all_to_all per chunk; each received 128-row tile is loaded ONCE and scattered
   K times); per table: in-tile duplicate merge (v4's equality matmul), per-row step gathered by id, dma_compute RMW
   straight into the fp32 master. Cost ~ K x (one v4 scatter + one step gather per position): the slow, safe fallback.

2. olt_exchange_scatter_apply_planned(master, rbuf, spent, pent, ptgt, pstep, pkeep, seed, world=64, chunks=16,
       split=1, tb=8, merged=0, sr=1, oob=0, nbuf=3, fence=1, bar_sync=1, exchange=1, copy_all=0)
   The FAST kernel. Phase 1: the same chunked all_to_all; received chunks are copied back IN PLACE into rbuf (rbuf then
   holds every received row; it is scratch, the next fetch overwrites it). Phase 2 (local): a HOST PLAN (xolt3_plan_native,
   C++ ~35 ms at K=5 / 64 ranks; xolt3_plan = numpy twin) from the global ids, one update ahead, identical on every rank.
   Entries (position, table) live in VIRTUAL rows (vperm: global row -> virtual row; xolt3_vperm_interleave for the
   stacked token tables, None when they are interleaved 4*tok + k); a block = 128 consecutive virtual rows, written
   back through ptgt (global rows). Two lists per core:
     SPAN list: a table-0 entry at (rank j, position s) anchors a span that also takes table k's entry at position s+k
       (k = 1..3; the t-k skip tables share position s's token) -> ONE 2 KB gather of the 4 consecutive received rows
       src(s)..src(s)+3 serves up to 4 entries (~4.2M of the 4.8M entries at K=5 -> 1.05M gathers).
     PLAIN list: everything else (ctx table, sequence edges), one 512 B gather per entry.
   Each list is cut per block into super-tiles of 128*S entries (S = 8). Per super-tile: S indirect gathers, one-hot
   [entry x row-in-block] matmuls accumulated in PSUM (duplicates merged exactly, fp32), then ONE 128-row update:
     merged=0 (fp32 master): upd = psum * step(row) (ScalarE), dma_compute RMW master[ptgt] += upd (a block with several
       super-tiles gets several RMWs in program order on one core: v4's verified ordering of repeated ids).
     merged=1 (bf16 or fp32 master): an SBUF accumulator carries a block's partial sums across its super-tiles; only its
       last super-tile reads the rows, adds acc*step, rounds (bf16: stochastic rounding, sr=1) and writes them back.
   split=1: the two LNC cores own disjoint blocks (host LPT balance), 512 columns; split=0: both cores, 256-column halves.
   oob=1: pad entries / pad super-tiles use out-of-bounds indices and are skipped by the DMA (oob_mode.skip).
   Plan tensors (Lc = 2 for split=1 else 1; NBs, NBp = capacity / tb batches per core; capacities static = one compile):
     spent int32 [Lc*NBs*128, tb*S]  span entries: rbuf row (bits 0-20) | slot0 (21-27) | 4-bit member mask (28-31)
     pent  int32 [Lc*NBp*128, tb*S]  plain entries: rbuf row (bits 0-20) | slot (21-28; 255 = pad)
             entry (s*128 + p) of super-tile bt*tb + tt of core c sits at [(c*NB + bt)*128 + p, tt*S + s]
     ptgt  int32 [Lc*(NBs+NBp)*128, tb]  global master row of partition p of each super-tile (span rows first)
     pstep fp32  same shape               step[ptgt] (0 for scratch / OOB / non-last merged): xolt3_plan_step
     pkeep fp32  same shape               merged=1 only (any tensor otherwise): 0 on a block's first super-tile
     seed  int32 [2, 1]                   merged=1 + sr=1 + bf16 master: PRNG seed per core (else any tensor)

Host / CPU (no NKI): xolt3_plan_native (C++, load_inline), xolt3_plan (numpy), xolt3_plan_step, xolt3_vperm_interleave,
xolt3_capacity, xolt3_src_rows, xolt3_reference (fp64 reference of the update), xolt3_apply_plan_cpu (numpy emulation
of phase 2: validates a plan at full size on the CPU).
Notes, cost model and device commands: research-20261031/xolt3_scatter.md. Device test: taskmix/xolt3_k_scatter_devtest.py.
"""

# >>> xolt3 kernels (embed inside the `if _NKI_AVAILABLE:` block after the v4 kernels; drop this `if True:` line)
if True:
    # ----------------------------------------------------------------------------------------------------------------
    # (xolt3) K-table exchange + scatter + row-SGD (see xolt3_k_scatter.py's docstring)

    def _x3_exchange_inplace(rbuf, W, C, n, D, nbuf, fence, bar_sync, L, lid, rg, tag, copy_all):
        """For every chunk v: send = rbuf_v (CC buffer copy); all_to_all; rbuf_v = the received rows (in place; chunk v's
        send copy precedes its collective, which precedes the copy-back). Each core copies back its half (copy_all=0, then
        a core barrier on rbuf makes both halves visible) or every row (copy_all=1, no cross-core dependency)."""
        M = W * n
        sends, recvs = _o4_cc_buffers(M, D, nbuf, tag)
        toks, tokd = _o4_tok_buffers(nbuf, W, tag)
        for v in range(C + 1):
            if v < C:
                b = v % nbuf
                if fence and v >= nbuf:
                    _o4_fence(recvs[b], toks[b], tokd[b], rg, L)
                _o4_copy_rows(sends[b], 0, rbuf, v * M, M, L, lid, 4)
                _o4_exchange(sends[b], recvs[b], rg, L, bar_sync)
            if v >= 1:
                u = v - 1
                _o4_barrier(recvs[u % nbuf], L, bar_sync)
                if copy_all:
                    _o4_copy_rows(rbuf, u * M, recvs[u % nbuf], 0, M, 1, 0, 8)
                else:
                    _o4_copy_rows(rbuf, u * M, recvs[u % nbuf], 0, M, L, lid, 4)
        if not copy_all:
            _o4_barrier(rbuf, L, bar_sync)

    def _x3_sr_bf16(w32, Dc):
        """Stochastic rounding of fp32 w32 [128, Dc] to bf16: trunc(w + sign(w) * u * 2^(e-7)), u = rng/2^16 in [0, 1),
        e = exponent of w (bits & 0xFF800000 = sign * 2^e), truncation = bits & 0xFFFF0000 (exact, sign-magnitude)."""
        se = nl.ndarray((O4_P, Dc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=se, data=w32.view(nl.int32), op0=nl.bitwise_and, operand0=-8388608,
                           engine=nisa.engine.vector)
        ru = nl.ndarray((O4_P, Dc), dtype=nl.uint16, buffer=nl.sbuf)
        nisa.rng(dst=ru, engine=nisa.engine.vector)
        nz = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nz, data=ru, op0=nl.multiply, operand0=1.0 / 8388608.0, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=nz, data1=nz, data2=se.view(nl.float32), op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=nz, data1=nz, data2=w32, op=nl.add, engine=nisa.engine.vector)
        tb_ = nl.ndarray((O4_P, Dc), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=tb_, data=nz.view(nl.int32), op0=nl.bitwise_and, operand0=-65536,
                           engine=nisa.engine.vector)
        wo = nl.ndarray((O4_P, Dc), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=wo, src=tb_.view(nl.float32), engine=nisa.engine.vector)
        return wo

    def _x3_unpack(v, TS, span):
        """Decode a packed entry tile v int32 [128, TS]: idx = v & 0x1FFFFF (rbuf row; span: first of 4 rows) and the
        slot tiles (fp32; >= 255 matches no row). plain: slot = bits 21..28. span: slot0 = bits 21..27, mask bit k = bit
        28 + k; slot_k = slot0 + k when bit k is set, else >= 1000."""
        idx = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=idx, data=v, op0=nl.bitwise_and, operand0=0x1FFFFF, engine=nisa.engine.vector)
        hi = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=hi, data=v, op0=nl.bitwise_and, operand0=(0x0FE00000 if span else 0x1FE00000),
                           engine=nisa.engine.vector)
        s0 = nl.ndarray((O4_P, TS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=s0, src=hi, engine=nisa.engine.vector)
        nisa.tensor_scalar(dst=s0, data=s0, op0=nl.multiply, operand0=1.0 / 2097152.0, engine=nisa.engine.vector)
        if not span:
            return idx, [s0]
        slots = []
        for k in range(4):
            bitv = 1 << (28 + k)
            if k == 3:
                bitv = -2147483648
            bk = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=bk, data=v, op0=nl.bitwise_and, operand0=bitv, engine=nisa.engine.vector)
            bf = nl.ndarray((O4_P, TS), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=bf, src=bk, engine=nisa.engine.vector)
            sk = nl.ndarray((O4_P, TS), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sk, data=bf, op0=nl.multiply, operand0=-1000.0 / float(bitv), op1=nl.add,
                               operand1=1000.0 + k, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=sk, data1=sk, data2=s0, op=nl.add, engine=nisa.engine.vector)
            slots.append(sk)
        return idx, slots

    def _x3_list(master, r8, ent, ptgt, pstep, pkeep, mrow0, ci, c0, Dc, S, Tb, NB, span, merged, sr, oob, iota_f, acc,
                 psb, k):
        """One plan list of this core (span: every entry gathers 4 consecutive received rows; plain: 1 row): per
        super-tile S gathers + one-hot matmuls into PSUM, then the 128-row update (RMW, or merged accumulate / write)."""
        D = master.shape[1]
        TS = Tb * S
        nk = 4 if span else 1
        F = nk * Dc
        xs = []
        npool = 3 * S
        if oob:   # skipped (pad) gathers keep a tile's previous contents: a zeroed rotating pool keeps them finite
            for q in range(npool):
                xq = nl.ndarray((O4_P, F), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                nisa.memset(dst=xq, value=0.0)
                xs.append(xq)
        kx = 0
        for bt in range(NB):
            r0 = (ci * NB + bt) * O4_P
            m0 = mrow0 + r0
            v = nl.ndarray((O4_P, TS), dtype=nl.int32, buffer=nl.sbuf)
            _o4_load(v, ent[r0:r0 + O4_P, :], 0)
            idx, slots = _x3_unpack(v, TS, span)
            tg = nl.ndarray((O4_P, Tb), dtype=nl.int32, buffer=nl.sbuf)
            _o4_load(tg, ptgt[m0:m0 + O4_P, :], 1)
            st = nl.ndarray((O4_P, Tb), dtype=nl.float32, buffer=nl.sbuf)
            _o4_load(st, pstep[m0:m0 + O4_P, :], 0)
            kp = None
            if merged:
                kp = nl.ndarray((O4_P, Tb), dtype=nl.float32, buffer=nl.sbuf)
                _o4_load(kp, pkeep[m0:m0 + O4_P, :], 1)
            for tt in range(Tb):
                ps = psb[k % 4]
                for s in range(S):
                    e = tt * S + s
                    if span and Dc != D:
                        src = r8.ap(pattern=[[D, O4_P], [D, 4], [1, Dc]], offset=c0, vector_offset=idx[0:O4_P, e:e + 1],
                                    indirect_dim=0)
                    else:
                        src = r8.ap(pattern=[[D, O4_P], [1, F]], offset=c0, vector_offset=idx[0:O4_P, e:e + 1],
                                    indirect_dim=0)
                    if oob:
                        x = xs[kx % npool]
                        nisa.dma_copy(dst=x, src=src, dge_mode=_o4_SW, oob_mode=nisa.oob_mode.skip)
                    else:
                        x = nl.ndarray((O4_P, F), dtype=nl.float8_e4m3, buffer=nl.sbuf)
                        nisa.dma_copy(dst=x, src=src, dge_mode=_o4_SW)
                    kx += 1
                    for q in range(nk):
                        oh = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=oh, data=iota_f, op0=nl.equal, operand0=slots[q][0:O4_P, e:e + 1],
                                           engine=nisa.engine.vector)                  # [entry, row slot]
                        nisa.nc_matmul(dst=ps, stationary=oh, moving=x[0:O4_P, q * Dc:(q + 1) * Dc],
                                       accumulate=(s > 0 or q > 0))
                view = master.ap(pattern=[[D, O4_P], [1, Dc]], offset=c0, vector_offset=tg[0:O4_P, tt:tt + 1],
                                 indirect_dim=0)
                if not merged:
                    upd = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=upd, op=nl.copy, data=ps, scale=st[0:O4_P, tt:tt + 1])
                    if oob:
                        nisa.dma_compute(dst=view, srcs=[view, upd], reduce_op=nl.add, oob_mode=nisa.oob_mode.skip)
                    else:
                        nisa.dma_compute(dst=view, srcs=[view, upd], reduce_op=nl.add)
                else:
                    nisa.scalar_tensor_tensor(dst=acc, data=acc, op0=nl.multiply, operand0=kp[0:O4_P, tt:tt + 1],
                                              op1=nl.add, operand1=ps)
                    w = nl.ndarray((O4_P, Dc), dtype=master.dtype, buffer=nl.sbuf)
                    if oob:
                        nisa.dma_copy(dst=w, src=view, dge_mode=_o4_SW, oob_mode=nisa.oob_mode.skip)
                    else:
                        nisa.dma_copy(dst=w, src=view, dge_mode=_o4_SW)
                    w32 = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=w32, data=acc, op0=nl.multiply, operand0=st[0:O4_P, tt:tt + 1],
                                              op1=nl.add, operand1=w)
                    wo = w32
                    if master.dtype != nl.float32:
                        if sr:
                            wo = _x3_sr_bf16(w32, Dc)
                        else:
                            wo = nl.ndarray((O4_P, Dc), dtype=master.dtype, buffer=nl.sbuf)
                            nisa.tensor_copy(dst=wo, src=w32, engine=nisa.engine.vector)
                    if oob:
                        nisa.dma_copy(dst=view, src=wo, dge_mode=_o4_SW, oob_mode=nisa.oob_mode.skip)
                    else:
                        nisa.dma_copy(dst=view, src=wo, dge_mode=_o4_SW)
                k += 1
        return k

    @nki.jit
    def olt_exchange_scatter_apply_planned(master, rbuf, spent, pent, ptgt, pstep, pkeep, seed, world=64, chunks=16,
                                           split=1, tb=8, merged=0, sr=1, oob=0, nbuf=3, fence=1, bar_sync=1,
                                           exchange=1, copy_all=0):
        """(D, xolt3, fast) exchange=1: chunked all_to_all of rbuf (send layout), received rows copied back into rbuf;
        then this core's two plan lists (span, plain) of the K-table scatter + row-SGD into master (module docstring).
        master fp32 (merged 0/1) or bf16 (merged=1) [R_tot + 128, D] in place. exchange=0: rbuf already holds the
        received rows (CPU / local tests)."""
        D = master.shape[1]
        r8 = rbuf.view(nl.float8_e4m3)
        L, lid = _o4_lnc()
        if exchange:
            W = world
            C = chunks
            n = (r8.shape[0] // C) // W
            rg = _o4_replica_group(W)
            _x3_exchange_inplace(rbuf, W, C, n, D, nbuf, fence, bar_sync, L, lid, rg, "oltX3", copy_all)
        Lc = 1
        ci = 0
        Dc = D // L
        c0 = lid * Dc
        if split and L > 1:
            Lc = L
            ci = lid
            Dc = D
            c0 = 0
        NBs = spent.shape[0] // (Lc * O4_P)
        Ss = spent.shape[1] // tb
        NBp = pent.shape[0] // (Lc * O4_P)
        Sp = pent.shape[1] // tb
        iota_f = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=iota_f, pattern=[[1, O4_P]], offset=0, channel_multiplier=0)          # [p, j] = j
        if merged and sr and master.dtype != nl.float32:
            sd = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sd, src=seed[lid:lid + 1, 0:1])
            nisa.set_rng_seed(src_seeds=sd)
        psb = []
        for q in range(4):
            psb.append(nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.psum))
        acc = None
        if merged:
            acc = nl.ndarray((O4_P, Dc), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=acc, value=0.0)
        k = _x3_list(master, r8, spent, ptgt, pstep, pkeep, 0, ci, c0, Dc, Ss, tb, NBs, 1, merged, sr, oob, iota_f, acc,
                     psb, 0)
        k = _x3_list(master, r8, pent, ptgt, pstep, pkeep, Lc * NBs * O4_P, ci, c0, Dc, Sp, tb, NBp, 0, merged, sr, oob,
                     iota_f, acc, psb, k)
        return _o4_done()

    # ---- the binding-signature fallback (v4 structure, K scatters per received tile) ----------------------------------

    def _x3_legacy_consts(R):
        tri = nl.ndarray((O4_P, O4_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=tri, pattern=[[1, O4_P]], offset=0, channel_multiplier=-1)                              # f - p
        lower = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lower, data=tri, op0=nl.less, operand0=0.0, engine=nisa.engine.vector)      # f < p
        sent = nl.ndarray((O4_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=sent, pattern=[[0, 1]], offset=R, channel_multiplier=1)                              # R + p
        return lower, sent

    def _x3_legacy_chunk(table, r8, roff, ids_g, step, i, n, N, D, Dp, c0, G, NG, lower, sent, k, K):
        """For each 128*G-row group of received chunk i (rows roff + ..., loaded once): for every table kt,
        table[id, c0:c0+Dp] += step[id] * (sum of the tile rows with that id), id(i, j*n + q) = ids_g[j*K + kt, i*n + q]
        (_o4_scatter_chunk's in-tile duplicate merge; repeated ids across tiles: sequential RMWs; duplicates -> scratch
        rows R + p with a zero coefficient)."""
        psb = []
        for q in range(4):
            psb.append(nl.ndarray((O4_P, Dp), dtype=nl.float32, buffer=nl.psum))
        for g in range(NG):
            rbase = g * G * O4_P
            rwss = nl.ndarray((O4_P, G * Dp), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            if Dp == D:
                _o4_load(rwss, r8.ap(pattern=[[G * D, O4_P], [1, G * D]], offset=(roff + rbase) * D), 0)
            else:
                _o4_load(rwss.ap(pattern=[[G * Dp, O4_P], [Dp, G], [1, Dp]], offset=0),
                         r8.ap(pattern=[[G * D, O4_P], [D, G], [1, Dp]], offset=(roff + rbase) * D + c0), 0)
            for kt in range(K):
                base = ((rbase // n) * K + kt) * N + i * n + rbase % n
                idc_i = nl.ndarray((O4_P, G), dtype=nl.int32, buffer=nl.sbuf)
                _o4_load(idc_i, ids_g.ap(pattern=[[G, O4_P], [1, G]], offset=base), 0)          # [p, j] = id(p*G + j)
                idr_is = nl.ndarray((O4_P, G * O4_P), dtype=nl.int32, buffer=nl.sbuf)
                _o4_load(idr_is, ids_g.ap(pattern=[[0, O4_P], [1, G * O4_P]], offset=base), 1)   # every p: group ids
                idc = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=idc, src=idc_i, engine=nisa.engine.vector)
                idrs = nl.ndarray((O4_P, G * O4_P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=idrs, src=idr_is, engine=nisa.engine.vector)
                dup = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
                eqs = []
                for j in range(G):
                    eq = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=eq, data=idrs.ap(pattern=[[G * O4_P, O4_P], [G, O4_P]], offset=j),
                                       op0=nl.equal, operand0=idc[0:O4_P, j:j + 1], engine=nisa.engine.vector)
                    el = nl.ndarray((O4_P, O4_P), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=el, data1=eq, data2=lower, op=nl.multiply, engine=nisa.engine.vector)
                    nisa.tensor_reduce(dst=dup[0:O4_P, j:j + 1], op=nl.add, data=el, axis=1, keepdims=True)
                    eqs.append(eq)
                valid = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=valid, data=dup, op0=nl.equal, operand0=0.0, engine=nisa.engine.vector)
                tmp = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tmp, data=idc, op0=nl.subtract, operand0=sent, engine=nisa.engine.vector)
                nisa.tensor_tensor(dst=tmp, data1=tmp, data2=valid, op=nl.multiply, engine=nisa.engine.vector)
                nisa.tensor_scalar(dst=tmp, data=tmp, op0=nl.add, operand0=sent, engine=nisa.engine.vector)  # id or R+p
                idx = nl.ndarray((O4_P, G), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=idx, src=tmp, engine=nisa.engine.vector)
                stv = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
                for j in range(G):   # the row's step, gathered by id (scratch rows hold 0; multiplied by valid anyway)
                    nisa.dma_copy(dst=stv[0:O4_P, j:j + 1],
                                  src=step.ap(pattern=[[1, O4_P], [1, 1]], offset=0, vector_offset=idx[0:O4_P, j:j + 1],
                                              indirect_dim=0),
                                  dge_mode=_o4_SW)
                vc = nl.ndarray((O4_P, G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=vc, data1=valid, data2=stv, op=nl.multiply, engine=nisa.engine.vector)
                for j in range(G):
                    ps = psb[k % 4]
                    nisa.nc_matmul(dst=ps, stationary=eqs[j], moving=rwss[0:O4_P, j * Dp:(j + 1) * Dp],
                                   accumulate=False)
                    agg = nl.ndarray((O4_P, Dp), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=agg, op=nl.copy, data=ps, scale=vc[0:O4_P, j:j + 1])
                    view = table.ap(pattern=[[D, O4_P], [1, Dp]], offset=c0, vector_offset=idx[0:O4_P, j:j + 1],
                                    indirect_dim=0)
                    nisa.dma_compute(dst=view, srcs=[view, agg], reduce_op=nl.add)
                    k += 1
        return k

    @nki.jit
    def olt_exchange_scatter_apply(master, rbuf, ids_g, step, chunks=16, ntab=1, nbuf=3, fence=1, bar_sync=1, group=8,
                                   exchange=1):
        """(D, xolt3, binding signature; slow fallback) For every chunk i: send = rbuf_i; all_to_all; then for every table
        k: master[id_k(i, r)] += step[id_k] * recv[r] (duplicates merged per 128-row tile, repeated ids by sequential RMW;
        ids >= R_tot go to the scratch rows with step 0). master fp32 [R_tot + 128, D]; step fp32 [R_tot + 128, 1];
        rbuf bf16-typed [C*W*n, D/2]; ids_g int32 [W*K, N]. exchange=0: rbuf already holds the received rows."""
        D = master.shape[1]
        K = ntab
        WK, N = ids_g.shape
        W = WK // K
        C = chunks
        n = N // C
        M = W * n
        R = master.shape[0] - O4_P
        L, lid = _o4_lnc()
        Dp = D // L
        c0 = lid * Dp
        G = _o4_pick_group(n // O4_P, group)
        NG = (M // O4_P) // G
        lower, sent = _x3_legacy_consts(R)
        r8b = rbuf.view(nl.float8_e4m3)
        ks = 0
        if exchange:
            rg = _o4_replica_group(W)
            sends, recvs = _o4_cc_buffers(M, D, nbuf, "oltS3")
            toks, tokd = _o4_tok_buffers(nbuf, W, "oltS3")
            for v in range(C + 1):
                if v < C:
                    b = v % nbuf
                    if fence and v >= nbuf:
                        _o4_fence(recvs[b], toks[b], tokd[b], rg, L)
                    _o4_copy_rows(sends[b], 0, rbuf, v * M, M, L, lid, 4)
                    _o4_exchange(sends[b], recvs[b], rg, L, bar_sync)
                if v >= 1:
                    u = v - 1
                    _o4_barrier(recvs[u % nbuf], L, bar_sync)
                    ks = _x3_legacy_chunk(master, recvs[u % nbuf].view(nl.float8_e4m3), 0, ids_g, step, u, n, N, D, Dp,
                                          c0, G, NG, lower, sent, ks, K)
        else:
            for u in range(C):
                ks = _x3_legacy_chunk(master, r8b, u * M, ids_g, step, u, n, N, D, Dp, c0, G, NG, lower, sent, ks, K)
        return _o4_done()
# <<< xolt3 kernels


# >>> xolt3 host
class XoltPlanOverflow(RuntimeError):
    """(xolt3) a plan needs more super-tiles per core than the kernel's static capacity Tc."""


def xolt3_src_rows(W: int, N: int, chunks: int):
    """(xolt3) int64 [W, N]: the rbuf row (after the exchange) holding rank j's position p: chunk p // n, block j."""
    import numpy as np
    n = N // chunks
    p = np.arange(N, dtype=np.int64)
    j = np.arange(W, dtype=np.int64)[:, None]
    return (p // n)[None, :] * (W * n) + j * n + (p % n)[None, :]


def xolt3_vperm_interleave(offs, R_tok: int, R_tot: int):
    """(xolt3) virtual-row permutation [R_tot] int32 for 4 STACKED token tables (table k = rows offs[k] + v, v < R_tok):
    row offs[k] + v -> virtual 4*v + k (the span layout); every other row keeps its order after them. Not needed when the
    tables are already interleaved (global row = 4*tok + k: identity, vperm=None)."""
    import numpy as np
    vp = np.empty(R_tot, dtype=np.int64)
    tok = set()
    for k in range(4):
        r = np.arange(R_tok, dtype=np.int64)
        vp[offs[k] + r] = 4 * r + k
        tok.update(range(int(offs[k]), int(offs[k]) + R_tok))
    rest = np.array(sorted(set(range(R_tot)) - tok), dtype=np.int64)
    vp[rest] = 4 * R_tok + np.arange(rest.size)
    return vp.astype(np.int32)


def xolt3_capacity(W: int, N: int, ntab: int, R_tot: int, S: int = 8, tb: int = 8, split: int = 1, slack: int = 64,
                   merged: int = 0):
    """(xolt3) hard static bounds (span list, plain list) on the super-tiles per core list: entries / E + blocks per list
    (E = 128*S; span entries <= W*N (merged=1: W*N*ntab), plain entries <= W*N*ntab), halved + slack for split=1, multiples of tb. Every plan
    fits; pads cost a full super-tile unless oob=1 skips them (or use a tight tcap, see xolt3_scatter.md)."""
    E = 128 * S
    nb = (R_tot + 127) // 128

    def cap(ent):
        tot = -(-ent // E) + nb
        tc = tot if not split else -(-tot // 2) + slack
        return -(-tc // tb) * tb
    return cap(W * N * ntab if merged else (W * N if ntab >= 2 else 0)), cap(W * N * ntab)


def xolt3_plan(ids_g, ntab: int, R_tot: int, chunks: int = 16, S: int = 8, tb: int = 8, split: int = 1,
               merged: int = 0, oob: int = 0, tcap=None, slack: int = 64, vperm=None, span: int = 1):
    """(xolt3, host, numpy reference; xolt3_plan_native is the fast C++ twin with identical output) The plan of
    olt_exchange_scatter_apply_planned from the GLOBAL ids ids_g [W*ntab, N] (row j*ntab + k = rank j's ids of table k;
    ids >= R_tot are skipped). Identical on every rank.
    Entries live in VIRTUAL rows vrow = vperm[row] (None: identity); a block is 128 consecutive virtual rows and the
    kernel writes each block's rows back through ptgt (global rows), so any layout works. span=1: a table-0 entry at
    (rank j, position s) with vrow0 % 4 == 0 anchors a SPAN that also takes table k's entry at position s + k
    (k = 1..3, same chunk) when its vrow == vrow0 + k: one 4-row gather (rbuf rows src(s) .. src(s)+3) serves them all
    (the t-k skip tables under the interleaved layout 4*tok + k). Other entries are PLAIN (one row each); merged=1 turns
    lone entries into 1-bit spans so that every block lives in one list. Returns dict(spent, pent, ptgt, pkeep, meta).
    tcap: (span, plain) super-tiles per core list (default xolt3_capacity); raises XoltPlanOverflow if exceeded."""
    import numpy as np
    ids = ids_g.detach().cpu().numpy() if hasattr(ids_g, "detach") else np.asarray(ids_g)
    WK, N = ids.shape
    K = ntab
    W = WK // K
    C = chunks
    n = N // C
    CM = C * W * n
    E = 128 * S
    P = 128
    nb = (R_tot + 127) // 128
    Lc = 2 if split else 1
    caps = tuple(int(x) for x in (tcap if tcap is not None else xolt3_capacity(W, N, K, R_tot, S, tb, split, slack, merged)))
    if caps[0] % tb or caps[1] % tb or min(caps) < tb:
        raise ValueError(f"tcap {caps}: multiples of tb {tb}, at least tb")
    src = xolt3_src_rows(W, N, C)                                     # [W, N]
    rows = ids.reshape(W, K, N).astype(np.int64)
    valid = (rows >= 0) & (rows < R_tot)
    vp = None if vperm is None else np.asarray(vperm, dtype=np.int64)
    vrow = np.where(valid, rows if vp is None else vp[np.clip(rows, 0, R_tot - 1)], -1)
    claimed = np.zeros((W, K, N), dtype=bool)
    sp_base = sp_v0 = sp_mask = np.zeros(0, dtype=np.int64)
    if span and K >= 2:
        v0 = vrow[:, 0]
        anchor = (v0 >= 0) & (v0 % 4 == 0) & (src + 3 < CM)
        mask = anchor.astype(np.int64)
        pos = np.arange(N)
        mks = []
        for k in range(1, min(4, K)):
            vk = np.full((W, N), -2, dtype=np.int64)
            vk[:, :N - k] = vrow[:, k, k:]
            mk = anchor & ((pos % n) + k < n)[None, :] & (vk == v0 + k)
            mask |= mk.astype(np.int64) << k
            mks.append((k, mk))
        multi = anchor & (mask != 1)
        for k, mk in mks:
            claimed[:, k, k:] |= (mk & multi)[:, :N - k]
        claimed[:, 0] |= multi
        sp_base, sp_v0, sp_mask = src[multi], v0[multi], mask[multi]
    pl = valid & ~claimed
    pl_src = np.broadcast_to(src[:, None, :], (W, K, N))[pl]
    pl_v = vrow[pl]
    if merged:   # one list per block: lone entries -> 1-bit spans, except blocks with an entry in the last 3 rbuf rows
        forced = np.zeros(nb, dtype=bool)
        forced[pl_v[pl_src + 3 >= CM] >> 7] = True
        f_sp = forced[sp_v0 >> 7]
        if f_sp.any():   # expand spans of forced blocks back into plain entries
            eb, ev, em = sp_base[f_sp], sp_v0[f_sp], sp_mask[f_sp]
            ex_s, ex_v = [], []
            for k in range(4):
                h = (em >> k) & 1 == 1
                ex_s.append(eb[h] + k)
                ex_v.append(ev[h] + k)
            pl_src = np.concatenate([pl_src] + ex_s)
            pl_v = np.concatenate([pl_v] + ex_v)
            sp_base, sp_v0, sp_mask = sp_base[~f_sp], sp_v0[~f_sp], sp_mask[~f_sp]
        lone = ~forced[pl_v >> 7]
        sp_base = np.concatenate([sp_base, pl_src[lone]])
        sp_v0 = np.concatenate([sp_v0, pl_v[lone]])
        sp_mask = np.concatenate([sp_mask, np.ones(int(lone.sum()), dtype=np.int64)])
        pl_src, pl_v = pl_src[~lone], pl_v[~lone]
    lists = [(sp_v0 >> 7, sp_base | ((sp_v0 & 127) << 21) | (sp_mask << 28)),
             (pl_v >> 7, pl_src | ((pl_v & 127) << 21))]
    nst = [np.bincount(lb, minlength=nb) for lb, _ in lists]
    nst = [(c + E - 1) // E for c in nst]
    core = np.zeros(nb, dtype=np.int64)
    tbase = [np.zeros(nb, dtype=np.int64), np.zeros(nb, dtype=np.int64)]
    loads = [[0] * Lc, [0] * Lc]
    if Lc == 1:
        for li in range(2):
            tbase[li] = np.cumsum(nst[li]) - nst[li]
            loads[li][0] = int(nst[li].sum())
    else:
        hs = np.nonzero(nst[0])[0]
        for b in hs[np.argsort(-nst[0][hs], kind="stable")]:     # LPT on the span list (with their plain tiles)
            c = 0 if (loads[0][0], loads[1][0]) <= (loads[0][1], loads[1][1]) else 1
            core[b] = c
            tbase[0][b] = loads[0][c]
            tbase[1][b] = loads[1][c]
            loads[0][c] += int(nst[0][b])
            loads[1][c] += int(nst[1][b])
        hp = np.nonzero((nst[1] > 0) & (nst[0] == 0))[0]
        for b in hp[np.argsort(-nst[1][hp], kind="stable")]:     # then LPT of the plain-only blocks
            c = 0 if loads[1][0] <= loads[1][1] else 1
            core[b] = c
            tbase[1][b] = loads[1][c]
            loads[1][c] += int(nst[1][b])
    for li in range(2):
        if max(loads[li]) > caps[li]:
            raise XoltPlanOverflow(f"xolt3 plan list {li} needs {loads[li]} super-tiles per core > capacity {caps[li]}")
    NBl = [caps[0] // tb, caps[1] // tb]
    TS = tb * S
    pad_ent = [(CM if oob else 0), (CM if oob else 0) | (255 << 21)]
    ents = []
    for li, (lb, pk) in enumerate(lists):
        out = np.full((Lc * NBl[li] * P, TS), pad_ent[li], dtype=np.int64)
        order = np.argsort(lb.astype(np.int32), kind="stable")
        bs = lb[order]
        cnt = np.bincount(bs, minlength=nb)
        rank = np.arange(bs.size, dtype=np.int64) - (np.cumsum(cnt) - cnt)[bs]
        t = tbase[li][bs] + rank // E
        e = rank % E
        flat = ((core[bs] * NBl[li] + t // tb) * P + e % P) * TS + (t % tb) * S + e // P
        out.reshape(-1)[flat] = pk[order]
        ents.append(out.astype(np.uint32).view(np.int32) if out.size else out.astype(np.int32))
    # per super-tile targets (global rows through the inverse permutation), keep flags
    if vp is None:
        inv = np.arange(nb * 128, dtype=np.int64)
    else:
        inv = np.arange(nb * 128, dtype=np.int64)
        inv[vp] = np.arange(R_tot, dtype=np.int64)
    pidx = np.arange(P, dtype=np.int64)
    scratch = np.full(P, R_tot + 128, dtype=np.int64) if oob else R_tot + 1 + pidx % 127
    nmeta = Lc * (NBl[0] + NBl[1])
    ptgt = np.empty((nmeta, P, tb), dtype=np.int64)
    ptgt[...] = scratch[None, :, None]
    pkeep = np.zeros((nmeta, P, tb), dtype=np.float32)
    for li in range(2):
        hit = np.nonzero(nst[li])[0]
        if not hit.size:
            continue
        mh = nst[li][hit]
        tb_ = np.repeat(hit, mh)
        ti_ = np.arange(tb_.size, dtype=np.int64) - np.repeat(np.cumsum(mh) - mh, mh)
        tt_ = tbase[li][tb_] + ti_
        mrow = (Lc * NBl[0] if li else 0) + core[tb_] * NBl[li] + tt_ // tb
        write = (ti_ == nst[li][tb_] - 1) if merged else np.ones(tb_.size, dtype=bool)
        ptgt[mrow[write], :, (tt_ % tb)[write]] = inv[tb_[write][:, None] * 128 + pidx[None, :]]
        pkeep[mrow, :, tt_ % tb] = (ti_ > 0).astype(np.float32)[:, None]
    n_sp = int(sp_mask.size)
    n_sp_ent = int(sum(((sp_mask >> k) & 1).sum() for k in range(4))) if n_sp else 0
    meta = dict(W=W, N=N, K=K, R_tot=R_tot, chunks=C, S=S, tb=tb, split=split, merged=merged, oob=oob, span=span,
                caps=caps, NB=NBl, Lc=Lc, span_entries=n_sp, span_members=n_sp_ent, plain_entries=int(pl_v.size),
                used=[list(loads[0]), list(loads[1])], blocks_hit=int(((nst[0] + nst[1]) > 0).sum()),
                gathers_per_core=int(max(Lc * NBl[0] * P * TS, 1) // Lc + Lc * NBl[1] * P * TS // Lc))
    return dict(spent=ents[0], pent=ents[1], ptgt=ptgt.reshape(nmeta * P, tb).astype(np.int32),
                pkeep=pkeep.reshape(nmeta * P, tb), meta=meta)


_X3_NATIVE_SRC = r"""
#include <torch/extension.h>
#include <vector>
#include <algorithm>
#include <cstdint>
// (xolt3) C++ twin of xolt3_plan (merged=0): identical output, single-threaded, O(W*K*N).
std::vector<torch::Tensor> x3_plan(torch::Tensor ids_t, torch::Tensor vperm_t, int64_t K, int64_t R_tot, int64_t C,
                                   int64_t S, int64_t tb, int64_t split, int64_t oob, int64_t span, int64_t cap_s,
                                   int64_t cap_p) {
  TORCH_CHECK(ids_t.dtype() == torch::kInt32 && ids_t.is_contiguous() && ids_t.dim() == 2, "ids int32 [W*K, N]");
  const int32_t* ids = ids_t.data_ptr<int32_t>();
  const int64_t WK = ids_t.size(0), N = ids_t.size(1), W = WK / K, n = N / C, CM = C * W * n, E = 128 * S, P = 128;
  const int64_t nb = (R_tot + 127) / 128, Lc = split ? 2 : 1, TS = tb * S;
  const bool hv = vperm_t.numel() > 0;
  const int32_t* vp = hv ? vperm_t.data_ptr<int32_t>() : nullptr;
  auto vrow = [&](int64_t j, int64_t k, int64_t t) -> int64_t {
    int64_t r = ids[(j * K + k) * N + t];
    if (r < 0 || r >= R_tot) return -1;
    return hv ? (int64_t)vp[r] : r;
  };
  auto src = [&](int64_t j, int64_t t) -> int64_t { return (t / n) * (W * n) + j * n + (t % n); };
  std::vector<uint8_t> claimed(WK * N, 0);
  std::vector<int32_t> sp_b, pl_b;            // block of each list entry (list order)
  std::vector<uint32_t> sp_v, pl_v;           // packed entry
  sp_b.reserve(W * N); sp_v.reserve(W * N);
  int64_t n_mem = 0;
  if (span && K >= 2) {
    const int64_t kk = std::min<int64_t>(4, K);
    for (int64_t j = 0; j < W; ++j) {
      for (int64_t s = 0; s < N; ++s) {
        int64_t v0 = vrow(j, 0, s);
        int64_t b0 = src(j, s);
        if (v0 < 0 || (v0 & 3) || b0 + 3 >= CM) continue;
        uint32_t mask = 1;
        for (int64_t k = 1; k < kk; ++k) {
          int64_t t = s + k;
          if (t < N && (s % n) + k < n && vrow(j, k, t) == v0 + k) mask |= 1u << k;
        }
        if (mask == 1) continue;
        claimed[(j * K) * N + s] = 1;
        for (int64_t k = 1; k < kk; ++k) if (mask >> k & 1) { claimed[(j * K + k) * N + s + k] = 1; ++n_mem; }
        ++n_mem;
        sp_b.push_back((int32_t)(v0 >> 7));
        sp_v.push_back((uint32_t)b0 | ((uint32_t)(v0 & 127) << 21) | (mask << 28));
      }
    }
  }
  pl_b.reserve(WK * N - sp_b.size()); pl_v.reserve(WK * N - sp_b.size());
  for (int64_t j = 0; j < W; ++j)
    for (int64_t k = 0; k < K; ++k)
      for (int64_t t = 0; t < N; ++t) {
        if (claimed[(j * K + k) * N + t]) continue;
        int64_t v = vrow(j, k, t);
        if (v < 0) continue;
        pl_b.push_back((int32_t)(v >> 7));
        pl_v.push_back((uint32_t)src(j, t) | ((uint32_t)(v & 127) << 21));
      }
  std::vector<int64_t> nst[2], tbase[2], cnt[2];
  for (int l = 0; l < 2; ++l) { nst[l].assign(nb, 0); tbase[l].assign(nb, 0); cnt[l].assign(nb, 0); }
  for (auto b : sp_b) cnt[0][b]++;
  for (auto b : pl_b) cnt[1][b]++;
  for (int l = 0; l < 2; ++l) for (int64_t b = 0; b < nb; ++b) nst[l][b] = (cnt[l][b] + E - 1) / E;
  std::vector<int64_t> core(nb, 0);
  int64_t load[2][2] = {{0, 0}, {0, 0}};
  if (Lc == 1) {
    for (int l = 0; l < 2; ++l) { int64_t a = 0; for (int64_t b = 0; b < nb; ++b) { tbase[l][b] = a; a += nst[l][b]; } load[l][0] = a; }
  } else {
    std::vector<int64_t> hs;
    for (int64_t b = 0; b < nb; ++b) if (nst[0][b]) hs.push_back(b);
    std::stable_sort(hs.begin(), hs.end(), [&](int64_t a, int64_t b) { return nst[0][a] > nst[0][b]; });
    for (auto b : hs) {
      int c = (load[0][0] < load[0][1] || (load[0][0] == load[0][1] && load[1][0] <= load[1][1])) ? 0 : 1;
      core[b] = c; tbase[0][b] = load[0][c]; tbase[1][b] = load[1][c]; load[0][c] += nst[0][b]; load[1][c] += nst[1][b];
    }
    std::vector<int64_t> hp;
    for (int64_t b = 0; b < nb; ++b) if (nst[1][b] && !nst[0][b]) hp.push_back(b);
    std::stable_sort(hp.begin(), hp.end(), [&](int64_t a, int64_t b) { return nst[1][a] > nst[1][b]; });
    for (auto b : hp) { int c = load[1][0] <= load[1][1] ? 0 : 1; core[b] = c; tbase[1][b] = load[1][c]; load[1][c] += nst[1][b]; }
  }
  const int64_t caps[2] = {cap_s, cap_p};
  for (int l = 0; l < 2; ++l)
    TORCH_CHECK(std::max(load[l][0], load[l][1]) <= caps[l], "XoltPlanOverflow: list ", l, " needs ", load[l][0], "/",
                load[l][1], " super-tiles per core > capacity ", caps[l]);
  const int64_t NBl[2] = {cap_s / tb, cap_p / tb};
  std::vector<torch::Tensor> ents;
  for (int l = 0; l < 2; ++l) {
    auto out = torch::empty({Lc * NBl[l] * P, TS}, torch::kInt32);
    uint32_t* o = reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>());
    const uint32_t pad = (uint32_t)(oob ? CM : 0) | (l ? (255u << 21) : 0u);
    std::fill(o, o + out.numel(), pad);
    const auto& lb = l ? pl_b : sp_b;
    const auto& lv = l ? pl_v : sp_v;
    std::vector<int64_t> rk(nb, 0);
    for (size_t i = 0; i < lb.size(); ++i) {
      int64_t b = lb[i], r = rk[b]++, t = tbase[l][b] + r / E, e = r % E;
      int64_t flat = ((core[b] * NBl[l] + t / tb) * P + e % P) * TS + (t % tb) * S + e / P;
      o[flat] = lv[i];
    }
    ents.push_back(out);
  }
  std::vector<int64_t> inv(nb * 128);
  for (int64_t i = 0; i < nb * 128; ++i) inv[i] = i;
  if (hv) for (int64_t r = 0; r < R_tot; ++r) inv[vp[r]] = r;
  const int64_t nmeta = Lc * (NBl[0] + NBl[1]);
  auto ptgt = torch::empty({nmeta * P, tb}, torch::kInt32);
  auto pkeep = torch::zeros({nmeta * P, tb}, torch::kFloat32);
  int32_t* pt = ptgt.data_ptr<int32_t>();
  float* pk = pkeep.data_ptr<float>();
  for (int64_t m = 0; m < nmeta; ++m)
    for (int64_t p = 0; p < P; ++p)
      for (int64_t q = 0; q < tb; ++q) pt[(m * P + p) * tb + q] = (int32_t)(oob ? R_tot + 128 : R_tot + 1 + p % 127);
  for (int l = 0; l < 2; ++l)
    for (int64_t b = 0; b < nb; ++b)
      for (int64_t i = 0; i < nst[l][b]; ++i) {
        int64_t t = tbase[l][b] + i, mrow = (l ? Lc * NBl[0] : 0) + core[b] * NBl[l] + t / tb, q = t % tb;
        for (int64_t p = 0; p < P; ++p) {
          pt[(mrow * P + p) * tb + q] = (int32_t)inv[b * 128 + p];
          pk[(mrow * P + p) * tb + q] = i > 0 ? 1.f : 0.f;
        }
      }
  auto info = torch::tensor({(int64_t)sp_v.size(), n_mem, (int64_t)pl_v.size(), load[0][0], load[0][1], load[1][0],
                             load[1][1]}, torch::kInt64);
  return {ents[0], ents[1], ptgt, pkeep, info};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("x3_plan", &x3_plan, py::call_guard<py::gil_scoped_release>()); }
"""
_X3_NATIVE = None


def _x3_native():
    """(xolt3) build (once per source hash, under XOLT3_NATIVE_BUILD_ROOT or TMPDIR, file-locked by torch) and load the C++
    planner (torch.utils.cpp_extension.load_inline, as hm8's host kernels)."""
    global _X3_NATIVE
    if _X3_NATIVE is None:
        import hashlib
        import os
        import sys
        import tempfile
        from pathlib import Path
        from torch.utils.cpp_extension import load_inline
        _bin = os.path.dirname(sys.executable)   # the venv's ninja
        if _bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")
        tag = hashlib.sha256(_X3_NATIVE_SRC.encode()).hexdigest()[:12]
        root = Path(os.environ.get("XOLT3_NATIVE_BUILD_ROOT") or os.path.join(tempfile.gettempdir(), "xolt3-native"))
        build = root / f"xolt3plan-{tag}"
        build.mkdir(parents=True, exist_ok=True)
        _X3_NATIVE = load_inline(name=f"xolt3plan_{tag}", cpp_sources=[_X3_NATIVE_SRC],
                                 extra_cflags=["-O3", "-march=native"], build_directory=str(build), verbose=False)
    return _X3_NATIVE


def xolt3_plan_native(ids_g, ntab: int, R_tot: int, chunks: int = 16, S: int = 8, tb: int = 8, split: int = 1,
                      oob: int = 0, tcap=None, slack: int = 64, vperm=None, span: int = 1):
    """(xolt3, host) C++ twin of xolt3_plan for merged=0 (byte-identical output; merged=1 / bf16 masters: xolt3_plan).
    ids_g int32 [W*ntab, N] (torch CPU or numpy). Returns the same dict (torch CPU tensors + meta). Raises
    XoltPlanOverflow when a list needs more super-tiles than its capacity."""
    import numpy as np
    import torch
    ids = torch.as_tensor(ids_g).to(torch.int32).contiguous()
    WK, N = ids.shape
    W = WK // ntab
    caps = tuple(int(x) for x in (tcap if tcap is not None else xolt3_capacity(W, N, ntab, R_tot, S, tb, split, slack)))
    if caps[0] % tb or caps[1] % tb or min(caps) < tb:
        raise ValueError(f"tcap {caps}: multiples of tb {tb}, at least tb")
    vp = torch.zeros(0, dtype=torch.int32) if vperm is None else torch.as_tensor(np.asarray(vperm)).to(torch.int32).contiguous()
    try:
        spent, pent, ptgt, pkeep, info = _x3_native().x3_plan(ids, vp, ntab, R_tot, chunks, S, tb, split, oob, span,
                                                               caps[0], caps[1])
    except RuntimeError as e:
        if "XoltPlanOverflow" in str(e):
            raise XoltPlanOverflow(str(e)) from None
        raise
    i = info.tolist()
    Lc = 2 if split else 1
    meta = dict(W=W, N=N, K=ntab, R_tot=R_tot, chunks=chunks, S=S, tb=tb, split=split, merged=0, oob=oob, span=span,
                caps=caps, NB=[caps[0] // tb, caps[1] // tb], Lc=Lc, span_entries=i[0], span_members=i[1],
                plain_entries=i[2], used=[i[3:5][:Lc], i[5:7][:Lc]])
    return dict(spent=spent, pent=pent, ptgt=ptgt, pkeep=pkeep, meta=meta)


def xolt3_plan_step(ptgt, step, R_tot: int):
    """(xolt3) pstep [rows, tb] fp32 = step[ptgt] for real rows (< R_tot), 0 for scratch / out-of-bounds targets.
    numpy or torch (step [R_tot + 128] or [R_tot + 128, 1] on any device; ptgt moved to step's device)."""
    if hasattr(step, "detach"):
        import torch
        s = step.detach().reshape(-1)[:R_tot].float()
        s = torch.cat([s, torch.zeros(1, dtype=s.dtype, device=s.device)])
        idx = torch.as_tensor(ptgt).to(s.device).long().clamp(max=R_tot)
        return s[idx].contiguous()
    import numpy as np
    s = np.concatenate([np.asarray(step, dtype=np.float32).reshape(-1)[:R_tot], np.zeros(1, np.float32)])
    return s[np.minimum(np.asarray(ptgt).astype(np.int64), R_tot)].astype(np.float32)


def xolt3_reference(master, recv, ids_g, ntab: int, step, R_tot: int, chunks: int = 16, cols=None):
    """(xolt3, CPU fp64) master[:R_tot] + step[r] * sum over (table, rank, position) with id r of recv[src row]
    (recv: the received rows [C*W*n, D] after the exchange, any float dtype; ids >= R_tot skipped). cols: optional column
    index list (cheap partial check). Returns float64 [R_tot, len(cols) or D]."""
    import numpy as np
    import torch
    ids = torch.as_tensor(ids_g).cpu().long()
    WK, N = ids.shape
    W = WK // ntab
    srcs = torch.from_numpy(xolt3_src_rows(W, N, chunks))
    rv = torch.as_tensor(recv).cpu()
    mst = torch.as_tensor(master).cpu()
    if cols is not None:
        cols = torch.as_tensor(np.asarray(cols), dtype=torch.long)
        rv = rv[:, cols]
        mst = mst[:, cols]
    rv = rv.double()
    g = torch.zeros(R_tot + 1, rv.shape[1], dtype=torch.float64)
    for j in range(W):
        for k in range(ntab):
            r = ids[j * ntab + k].clamp(max=R_tot)
            g.index_add_(0, r, rv[srcs[j]])
    st = torch.as_tensor(step).cpu().reshape(-1)[:R_tot].double()
    return mst[:R_tot].double() + st[:, None] * g[:R_tot]


def xolt3_apply_plan_cpu(master, recv, plan, pstep):
    """(xolt3, CPU numpy emulation of phase 2, both lists, either mode): validates a plan at full size off the device.
    master [R_tot + 128, D] float32 numpy (modified in place; scratch rows may change); recv [rows, D] float."""
    import numpy as np
    m = plan["meta"]
    P, S, tb, Lc = 128, m["S"], m["tb"], m["Lc"]
    nrow = recv.shape[0]
    nrows = master.shape[0]
    stp_all = np.asarray(pstep)
    for li, key in enumerate(("spent", "pent")):
        NB = m["NB"][li]
        ent = plan[key].view(np.uint32).astype(np.int64).reshape(Lc, NB, P, tb, S).transpose(0, 1, 3, 4, 2)
        ent = ent.reshape(Lc, NB * tb, S * P)
        moff = Lc * m["NB"][0] if li else 0
        sel = lambda a: a.reshape(-1, P, tb)[moff:moff + Lc * NB].reshape(Lc, NB, P, tb).transpose(0, 1, 3, 2).reshape(
            Lc, NB * tb, P)
        tgt, stp, kp = sel(plan["ptgt"]), sel(stp_all), sel(plan["pkeep"])
        for c in range(Lc):
            acc = np.zeros((P, master.shape[1]), np.float64)
            for t in range(NB * tb):
                v = ent[c, t]
                idx = v & 0x1FFFFF
                ps = np.zeros((P, master.shape[1]), np.float64)
                if li == 0:
                    s0 = (v >> 21) & 127
                    for k in range(4):
                        h = ((v >> (28 + k)) & 1 == 1) & (idx + k < nrow)
                        np.add.at(ps, s0[h] + k, recv[idx[h] + k].astype(np.float64))
                else:
                    sl = (v >> 21) & 255
                    h = (sl < P) & (idx < nrow)
                    np.add.at(ps, sl[h], recv[idx[h]].astype(np.float64))
                tg = tgt[c, t]
                inb = tg < nrows
                if m["merged"]:
                    acc = acc * kp[c, t][:, None] + ps
                    w = master[tg[inb]].astype(np.float64) + acc[inb] * stp[c, t][inb][:, None]
                    master[tg[inb]] = w.astype(master.dtype)
                else:
                    master[tg[inb]] += (ps[inb] * stp[c, t][inb][:, None]).astype(master.dtype)
    return master
# <<< xolt3 host
