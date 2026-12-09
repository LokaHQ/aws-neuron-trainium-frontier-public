"""119 v25 = v24 + fp8 exchange (R119_OLT_FP8). v24 = v23 with the chunks in sequence (no async) and two more NKI kernels (olt_add_rows, olt_take_rows). v23 = v22 + all chunks in one function with pipelined (async) exchanges, optional int8 packing (R119_OLT_Q8), 16 chunks. v22 = v21 + the NKI OLT table update (olt_scatter_rmw) and 8 chunks (speed). v21 = v20 + one all-gather of the row ids per update. v20 (the collaborator 2026-10-30 ~00:05Z: implement the leaderboard's output-side jump -- Them Bones added exactly
32768 x 221,807 parameters (221,807 is prime) at 2 bytes each -- and probe it). Applied to train_v19.py; default-off.
Usage: python3 patch_v20.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


sub('OM_TAGS = 255\n',
    'OM_TAGS = 255\n'
    '# (v20) R119_OLT=1: output logit table (OLT). OLT_ROWS rows (a prime) of one learned logit per vocabulary token,\n'
    '#   zero-initialized and changed only by the gradient of the model\'s next-token loss (eligible trained parameters,\n'
    '#   no stored data). Position p reads row (sum_j m_j * idx[p - j]) mod OLT_ROWS over its last OLT_ORDER tokens (fixed\n'
    '#   multipliers; tokens before the row start read 0) and adds it to the raw logits before the softcap. Training keeps\n'
    '#   the table vocab-parallel: rank r holds the bf16 columns [r*V/W, (r+1)*V/W) of every row (OLTrainer, 227 MB at the\n'
    '#   default size); an all-to-all gives each rank the full rows of its own positions, and the reverse all-to-all returns\n'
    '#   the column gradients to their owner, which applies them in the backward itself: plain SGD on the exact cross-entropy\n'
    '#   gradient, each occurrence moving its row by -OLT_LR * lrm * (p - onehot(y)) (no optimizer state, no all-reduce:\n'
    '#   the owner\'s gradient already sums every rank\'s positions; full-size steps are allowed by the rules). final.pt holds\n'
    '#   the full [OLT_ROWS, V] bf16 table as `olt.weight`; scoring keeps it on the host (HostEmbedding) and gathers rows on\n'
    '#   the CPU. Default 221,807 rows: the prime factor of the 7,268,171,776 parameters (= 32768 x 221,807, +14.44 GB, 2 B\n'
    '#   each) a leaderboard entry added in its 0.728 -> 0.6715 BPB step. Device memory per rank at the end of run 119\'s\n'
    '#   maxcore-05 four-hour run: 23.64 of 25.77 GB in steady state (25.61 GB peak), so no Adam state on the device.\n'
    'OLT = os.environ.get("R119_OLT", "0") == "1"\n'
    'OLT_ROWS = int(os.environ.get("R119_OLT_ROWS", "221807")) if OLT else 0\n'
    'OLT_ORDER = int(os.environ.get("R119_OLT_ORDER", "2"))\n'
    'OLT_MULTS = (40503, 52517, 29129, 61403)[:OLT_ORDER] if OLT else ()\n'
    'OLT_LR = float(os.environ.get("R119_OLT_LR", "0.05"))   # logit step per occurrence and unit of (p - onehot(y))\n'
    'OLT_CHUNKS = int(os.environ.get("R119_OLT_CHUNKS", "16"))\n'
    '# (v23) R119_OLT_Q8=1: the exchanged rows travel as int8 with one fp32 scale per row block (max |x| / 127), half\n'
    '#   the bytes of bf16; forward rows and backward gradients alike.\n'
    'OLT_Q8 = os.environ.get("R119_OLT_Q8", "0") == "1"\n'
    '# (v25) R119_OLT_FP8=1: the exchanged rows travel as fp8 e4m3 (bit-viewed as bf16 for the all-to-all; 1-byte\n'
    '#   collectives ran 60x slower): forward table rows cast in the gather DMA, backward logit gradients scaled by\n'
    '#   OLT_FP8_GSCALE before the cast and unscaled in the table update. Half the bytes and buffer memory of bf16.\n'
    'OLT_FP8 = os.environ.get("R119_OLT_FP8", "0") == "1"\n'
    'OLT_FP8_GSCALE = 2.0 ** 20\n'
    'OLT_RESERVE_SECONDS = float(os.environ.get("R119_OLT_RESERVE", "120"))\n'
    'OLT_EXTERNAL = False   # training: the GPT holds no OLT (OLTrainer does)\n'
    '_OLT_TRAIN = None\n')

sub('    om_code_seed: int = 0\n',
    '    om_code_seed: int = 0\n'
    '    # (v20) output logit table rows (0 = none) and its context hash multipliers\n'
    '    olt_rows: int = 0\n'
    '    olt_mults: tuple = ()\n')

sub('        om_code_seed=OM_CODE_SEED if OM_ORDERS and HOSTMEM_HEADS else 0,\n',
    '        om_code_seed=OM_CODE_SEED if OM_ORDERS and HOSTMEM_HEADS else 0,\n'
    '        olt_rows=OLT_ROWS,\n'
    '        olt_mults=tuple(OLT_MULTS),\n')

sub('        self.om_gain = nn.Parameter(torch.full((n_om,), OM_GAIN_INIT)) if n_om else None\n',
    '        self.om_gain = nn.Parameter(torch.full((n_om,), OM_GAIN_INIT)) if n_om else None\n'
    '        # (v20) output logit table: a host-resident scoring parameter (training keeps it in OLTrainer)\n'
    '        self.olt = (HostEmbedding(config.olt_rows, padded_vocab_size, _weight=torch.zeros(\n'
    '            config.olt_rows, padded_vocab_size, dtype=torch.bfloat16, device=_HOSTMEM_BUILD_DEVICE))\n'
    '            if config.olt_rows and not OLT_EXTERNAL else None)\n')

sub('class HostEmbedding(nn.Embedding):\n',
    '''def olt_rows(idx: torch.Tensor, mults: tuple, rows: int) -> torch.Tensor:
    """(v20) int32 [B, T] OLT row of every position: (sum_j m_j * idx[p - j]) mod rows over the position's last
    len(mults) tokens of its row (positions before the row start read token 0). Causal, per row and stateless; each
    product stays below 2**31 (multipliers below 2**16, token ids below 2**15)."""
    x = idx.to(torch.int32)
    out = torch.zeros_like(x)
    for j, m in enumerate(mults):
        xj = x if j == 0 else torch.cat((torch.zeros_like(x[:, :j]), x[:, :x.shape[1] - j]), dim=1)
        out = (out + (xj * m) % rows) % rows
    return out


if _NKI_AVAILABLE:
    from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast

    _OLT_P = 128

    # (v22) OLT table update: rows[i] added into table[ids[i]] in place, duplicate ids summed first. Per 128-position
    # tile, E[p, f] = (id_p == id_f) aggregates equal ids on TensorE (fp32 PSUM); each id's first position in the tile
    # writes the sum with one DMA read-modify-write add (fp32 in the DMA engine), the later ones write zeros to the
    # scratch row R + p, so every RMW has 128 unique in-bounds rows. Tiles run in sequence. Device test
    # (support/olt_kernel_test.py): 65,536 rows x 512 with 3,970 distinct ids, 2.90 ms vs 27.46 ms for index_add_, max
    # error 3.2e-4 vs 3.6e-4 for index_add_ against an fp32 reference.
    # (v24) OLT forward: logits[pos[i], j*D + c] += got[j*n + i, c] in place for the all-to-all output got (rank-major
    # blocks of D columns). Per 128 positions: one strided DMA brings all W blocks into SBUF in vocabulary order, one
    # vector-indexed DMA read-modify-write adds the full rows. Device test (support/olt_add_test.py, n = 1024): 0.56 ms
    # vs 6.48 ms for permute + index_add_; no [n, V] permute copy.
    @nki.jit
    def olt_gather_cast(out, table, ids):
        """(v25) out[i] = fp8(table[ids[i]]) written in place into the send buffer out (bf16-typed [M, D/2]: fp8
        kernel arguments do not compile, so the buffer's bytes are viewed as fp8 [M, D] here)."""
        o8 = out.view(nl.float8_e4m3)
        M, D = o8.shape
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        for t in nl.sequential_range(M // _OLT_P):
            idx = nl.ndarray((_OLT_P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=ids.ap(pattern=[[1, _OLT_P], [1, 1]], offset=t * _OLT_P))
            rows = nl.ndarray((_OLT_P, D), dtype=table.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rows, src=table.ap(pattern=[[D, _OLT_P], [1, D]], offset=0, vector_offset=idx, indirect_dim=0),
                          dge_mode=nisa.dge_mode.swdge)
            rows8 = nl.ndarray((_OLT_P, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rows8, src=rows)   # engine cast (fp8 casts in an indexed DMA failed to compile)
            nisa.dma_copy(dst=o8[t * _OLT_P:(t + 1) * _OLT_P, 0:D], src=rows8)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done


    @nki.jit
    def olt_add_rows(logits, got, pos, fp8=False):
        N, V = logits.shape
        got = got.view(nl.float8_e4m3) if fp8 else got   # (v25) bf16-typed fp8 bytes
        M, D = got.shape
        W = V // D
        n = M // W
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        for t in nl.sequential_range(n // _OLT_P):
            idx = nl.ndarray((_OLT_P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, _OLT_P], [1, 1]], offset=t * _OLT_P))
            rows = nl.ndarray((_OLT_P, V), dtype=got.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rows, src=got.ap(pattern=[[D, _OLT_P], [n * D, W], [1, D]], offset=t * _OLT_P * D))
            if got.dtype != logits.dtype:   # (v25) fp8 rows: cast on the engine
                rows_b = nl.ndarray((_OLT_P, V), dtype=logits.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=rows_b, src=rows)
                rows = rows_b
            view = logits.ap(pattern=[[V, _OLT_P], [1, V]], offset=0, vector_offset=idx, indirect_dim=0)
            nisa.dma_compute(dst=view, srcs=[view, rows], reduce_op=nl.add)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done


    # (v24) OLT backward send layout: out[j*n + i, c] = grad[pos[i], j*D + c] (one indexed DMA gather + one strided
    # store per 128 positions), replacing index_select + permute + contiguous.
    @nki.jit
    def olt_take_rows(out, grad, pos, gscale=1.0):
        """out[j*n + i, c] = grad[pos[i], j*D + c] written in place into out [W*n, D] (a reused buffer): the all-to-all
        send layout of this rank's rows at pos (the mirror of olt_add_rows). Per tile: one vector-indexed DMA gather of
        the full rows (cast to out's dtype in the DMA), one strided DMA store."""
        N, V = grad.shape
        out = out.view(nl.float8_e4m3) if gscale != 1.0 else out   # (v25) bf16-typed fp8 bytes
        M, D = out.shape
        n = pos.shape[0]
        W = V // D
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        for t in nl.sequential_range(n // _OLT_P):
            idx = nl.ndarray((_OLT_P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=pos.ap(pattern=[[1, _OLT_P], [1, 1]], offset=t * _OLT_P))
            rows = nl.ndarray((_OLT_P, V), dtype=(out.dtype if gscale == 1.0 else grad.dtype), buffer=nl.sbuf)
            nisa.dma_copy(dst=rows, src=grad.ap(pattern=[[V, _OLT_P], [1, V]], offset=0, vector_offset=idx, indirect_dim=0),
                          dge_mode=nisa.dge_mode.swdge)
            if gscale != 1.0:   # (v25) scale the gradients into fp8's range, cast on the engine (no cast in the DMA);
                # |dlogits| <= 1 / (B*T) = 2**-14 for the mean loss, so |grad * 2**20| <= 64 < 448: no clamp needed
                rows_o = nl.ndarray((_OLT_P, V), dtype=out.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rows_o, data=rows, op0=nl.multiply, operand0=float(gscale))
                rows = rows_o
            nisa.dma_copy(dst=out.ap(pattern=[[D, _OLT_P], [n * D, W], [1, D]], offset=t * _OLT_P * D), src=rows)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done


    @nki.jit
    def olt_scatter_rmw(table, ids, rows, coef=None):
        """table [R + 128, D]: rows R..R+127 are scratch (a duplicate at partition p writes zeros to row R + p), so every
        read-modify-write gets 128 unique in-bounds rows."""
        rows = rows.view(nl.float8_e4m3) if coef is not None else rows   # (v25) bf16-typed fp8 bytes
        N, D = rows.shape
        R = table.shape[0] - _OLT_P
        T = N // _OLT_P
        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        tri = nl.ndarray((_OLT_P, _OLT_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=tri, pattern=[[1, _OLT_P]], offset=0, channel_multiplier=-1)          # f - p
        lower = nl.ndarray((_OLT_P, _OLT_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=lower, data=tri, op0=nl.less, operand0=0.0)            # 1 where f < p
        scratch = nl.ndarray((_OLT_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=scratch, pattern=[[0, 1]], offset=R, channel_multiplier=1)      # R + p
        if coef is not None:
            cf1 = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cf1, src=coef.ap(pattern=[[1, 1], [1, 1]], offset=0))
            cf = nl.ndarray((_OLT_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            stream_shuffle_broadcast(src=cf1, dst=cf)
        for t in nl.sequential_range(T):
            base = t * _OLT_P
            idc = nl.ndarray((_OLT_P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idc, src=ids.ap(pattern=[[1, _OLT_P], [1, 1]], offset=base))
            id1 = nl.ndarray((1, _OLT_P), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=id1, src=ids.ap(pattern=[[_OLT_P, 1], [1, _OLT_P]], offset=base))
            id1_f = nl.ndarray((1, _OLT_P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=id1_f, src=id1)
            idr_f = nl.ndarray((_OLT_P, _OLT_P), dtype=nl.float32, buffer=nl.sbuf)
            stream_shuffle_broadcast(src=id1_f, dst=idr_f)                              # every partition: the tile's ids
            idc_f = nl.ndarray((_OLT_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=idc_f, src=idc)
            eq = nl.ndarray((_OLT_P, _OLT_P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=idr_f, op0=nl.equal, operand0=idc_f)        # E[p, f]
            el = nl.ndarray((_OLT_P, _OLT_P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=el, data1=eq, data2=lower, op=nl.multiply)
            dup = nl.ndarray((_OLT_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dup, op=nl.add, data=el, axis=1, keepdims=True)       # equal ids before p
            first = nl.ndarray((_OLT_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=first, data=dup, op0=nl.equal, operand0=0.0)          # 1 at an id's first position
            diff = nl.ndarray((_OLT_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=diff, data1=idc_f, data2=scratch, op=nl.subtract)
            nisa.tensor_tensor(dst=diff, data1=diff, data2=first, op=nl.multiply)
            idx_f = nl.ndarray((_OLT_P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=idx_f, data1=diff, data2=scratch, op=nl.add)         # id if first else R + p
            idx = nl.ndarray((_OLT_P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=idx, src=idx_f)
            eq_b = nl.ndarray((_OLT_P, _OLT_P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=eq_b, src=eq)
            rows_in = nl.ndarray((_OLT_P, D), dtype=rows.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rows_in, src=rows[base:base + _OLT_P, 0:D])
            rows_sb = nl.ndarray((_OLT_P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rows_sb, src=rows_in)   # (v25) engine cast of fp8 rows
            ps = nl.ndarray((_OLT_P, D), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=eq_b, moving=rows_sb)                      # agg[p] = sum_f E[f, p] rows[f]
            agg = nl.ndarray((_OLT_P, D), dtype=nl.float32, buffer=nl.sbuf)
            if coef is None:
                nisa.tensor_scalar(dst=agg, data=ps, op0=nl.multiply, operand0=first)     # zero at duplicates
            else:   # (v25) times the per-update coefficient (-step / OLT_FP8_GSCALE)
                nisa.tensor_scalar(dst=agg, data=ps, op0=nl.multiply, operand0=first, op1=nl.multiply, operand1=cf)
            view = table.ap(pattern=[[D, _OLT_P], [1, D]], offset=0, vector_offset=idx, indirect_dim=0)
            nisa.dma_compute(dst=view, srcs=[view, agg], reduce_op=nl.add)
        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=done, src=zero)
        return done


def _olt_local_rows(idx: torch.Tensor, mults: tuple, rows: int):
    """(v20) olt_rows of idx flattened (one device graph)."""
    return olt_rows(idx, mults, rows).reshape(-1)


def _olt_chunk_rows(rows: torch.Tensor, world: int, chunks: int):
    """(v21) The all-gathered row ids [W * P] (rank major) split into `chunks` position chunks of [W * P/chunks] each,
    rank major within a chunk, each its own buffer (one device graph)."""
    r = rows.reshape(world, chunks, -1).permute(1, 0, 2)
    return tuple(c.reshape(-1).clone() for c in r.unbind(0))


class _OLTExchange(torch.autograd.Function):
    """(v20) Full-vocabulary OLT rows of this rank's positions from the vocab-parallel table.

    weight is this rank's bf16 column block [R, V/W]; rows_all holds every rank's row ids of this chunk ([W * n], rank
    major, all-gathered once per update). Forward: gather this block's columns of all of them, all-to-all, so block j of the result is rank j's columns of this rank's rows; returns [n, V].
    Backward: the reverse all-to-all brings back every rank's logit gradient for this block's columns and the block is
    updated in place, w[row] -= step * (gradient summed over the row's occurrences), step = OLT_LR * lrm * positions per
    rank, so one occurrence moves by OLT_LR * lrm * (p - onehot(y)). `anchor` (a scalar that requires grad) only makes
    autograd call this backward; no gradient is returned."""

    @staticmethod
    def forward(ctx, rows_all, weight, anchor, step, world):
        n = rows_all.numel() // world
        cols = weight.shape[1]
        sent = weight.index_select(0, rows_all)
        got = torch.empty_like(sent)
        dist.all_to_all_single(got, sent)
        ctx.save_for_backward(rows_all, step)
        ctx.weight = weight
        ctx.dims = (world, n, cols)
        return got.view(world, n, cols).permute(1, 0, 2).reshape(n, world * cols)

    @staticmethod
    def backward(ctx, grad):
        rows_all, step = ctx.saved_tensors
        world, n, cols = ctx.dims
        sent = grad.to(ctx.weight.dtype).reshape(n, world, cols).permute(1, 0, 2).contiguous().view(world * n, cols)
        got = torch.empty_like(sent)
        dist.all_to_all_single(got, sent)
        got.mul_(-step.to(got.dtype))
        if got.device.type == "neuron" and _NKI_AVAILABLE:
            olt_scatter_rmw(ctx.weight, rows_all, got)     # (v22) NKI: duplicates summed, one RMW per row
        else:
            ctx.weight.index_add_(0, rows_all, got)
        return None, None, None, None, None


def _olt_pack(x):
    """(v23) bf16 [M, C] -> bf16-typed [M, (C + 4) / 2] carrying int8 values and the row's fp32 scale (bit-packed)."""
    m, c = x.shape
    xf = x.float()
    scale = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / 127.0
    q = torch.round(xf / scale).to(torch.int8)
    buf = torch.cat((q, scale.view(torch.int8).reshape(m, 4)), dim=1)
    return buf.view(torch.bfloat16)


def _olt_unpack(buf, c):
    """(v23) inverse of _olt_pack: bf16 [M, C]."""
    b = buf.view(torch.int8)
    scale = b[:, c:c + 4].contiguous().view(torch.float32)
    return (b[:, :c].float() * scale).to(torch.bfloat16)


_OLT_BUFS = {}


def _olt_buffers(m: int, cols: int, like: torch.Tensor, dtype=None):
    """(v24) The send and receive buffers of one chunk's all-to-all, allocated once and reused by every chunk, forward
    and backward (fresh 64 MB buffers per chunk fragmented device memory: probes olt-04-12/13 failed 1 GiB requests)."""
    dtype = dtype or like.dtype
    key = (m, cols, dtype, like.device)
    if key not in _OLT_BUFS:
        _OLT_BUFS[key] = (torch.empty((m, cols), dtype=dtype, device=like.device),
                          torch.empty((m, cols), dtype=dtype, device=like.device))
    return _OLT_BUFS[key]


class _OLTAddRows(torch.autograd.Function):
    """(v24) All OLT chunks in one function, in sequence: per chunk, gather this rank's block rows for every rank's
    positions, all-to-all, and add the received rows into logits in place (NKI olt_add_rows on the device); the backward
    takes each chunk's logit gradients into the send layout (NKI olt_take_rows), all-to-all, and applies them to this
    rank's block (NKI olt_scatter_rmw). One chunk's buffers at a time (v23's async double-buffering ran out of device
    memory, probe olt-04-12)."""

    @staticmethod
    def forward(ctx, logits, weight, anchor, step, chunks, pos, world, coef8=None):
        cols = weight.shape[1]
        n = pos[0].numel()
        nki_ok = logits.device.type == "neuron" and _NKI_AVAILABLE
        if OLT_FP8:
            sbuf, rbuf = _olt_buffers(world * n, cols // 2, weight)   # fp8 bytes in bf16-typed buffers
            for i in range(len(chunks)):
                if nki_ok:
                    olt_gather_cast(sbuf, weight, chunks[i])
                else:
                    sbuf.view(torch.float8_e4m3fn).copy_(weight.index_select(0, chunks[i]).to(torch.float8_e4m3fn))
                dist.all_to_all_single(rbuf, sbuf)
                if nki_ok:
                    olt_add_rows(logits, rbuf, pos[i], True)
                else:
                    logits.index_add_(0, pos[i], rbuf.view(torch.float8_e4m3fn).to(logits.dtype).view(world, n, cols)
                                      .permute(1, 0, 2).reshape(n, world * cols))
        else:
          sbuf, rbuf = _olt_buffers(world * n, cols, weight)
          for i in range(len(chunks)):
            s = torch.index_select(weight, 0, chunks[i], out=sbuf)
            r = rbuf
            dist.all_to_all_single(r, s)
            if nki_ok:
                olt_add_rows(logits, r, pos[i])
            else:
                logits.index_add_(0, pos[i], r.view(world, n, cols).permute(1, 0, 2).reshape(n, world * cols)
                                  .to(logits.dtype))
        ctx.mark_dirty(logits)
        ctx.weight, ctx.chunks, ctx.pos, ctx.world, ctx.coef8 = weight, chunks, pos, world, coef8
        ctx.save_for_backward(step)
        return logits

    @staticmethod
    def backward(ctx, grad):
        (step,) = ctx.saved_tensors
        weight, chunks, pos, world = ctx.weight, ctx.chunks, ctx.pos, ctx.world
        cols = weight.shape[1]
        n = pos[0].numel()
        nki_ok = grad.device.type == "neuron" and _NKI_AVAILABLE
        if OLT_FP8:
            sbuf, rbuf = _olt_buffers(world * n, cols // 2, weight)   # fp8 bytes in bf16-typed buffers
            # (v25) a persistent [1] fp32 tensor kept by OLTrainer.set_lrm (a coefficient computed here on the fly read
            # as zero in the NKI kernel: the full-path test's fp8 update was missing)
            coef = ctx.coef8
            for i in range(len(chunks)):
                if nki_ok:
                    olt_take_rows(sbuf, grad, pos[i], OLT_FP8_GSCALE)
                else:
                    sbuf.view(torch.float8_e4m3fn).copy_((grad.index_select(0, pos[i]).float() * OLT_FP8_GSCALE)
                                                         .clamp(-448, 448).reshape(n, world, cols).permute(1, 0, 2)
                                                         .reshape(world * n, cols).to(torch.float8_e4m3fn))
                dist.all_to_all_single(rbuf, sbuf)
                if nki_ok:
                    olt_scatter_rmw(weight, chunks[i], rbuf, coef)
                else:
                    weight.index_add_(0, chunks[i], (rbuf.view(torch.float8_e4m3fn).float() * coef).to(weight.dtype))
            return grad, None, None, None, None, None, None, None
        sbuf, rbuf = _olt_buffers(world * n, cols, weight)
        for i in range(len(chunks)):
            if nki_ok:
                olt_take_rows(sbuf, grad, pos[i])
                s = sbuf
            else:
                s = (grad.index_select(0, pos[i]).to(weight.dtype).reshape(n, world, cols).permute(1, 0, 2).contiguous()
                     .view(world * n, cols))
            r = rbuf
            dist.all_to_all_single(r, s)
            r.mul_(-step.to(r.dtype))
            if nki_ok:
                olt_scatter_rmw(weight, chunks[i], r)
            else:
                weight.index_add_(0, chunks[i], r)
        return grad, None, None, None, None, None, None, None


class _OLTExchangeLocal(torch.autograd.Function):
    """(v20) _OLTExchange for a single rank: the whole table, the same in-place update in the backward."""

    @staticmethod
    def forward(ctx, rows, weight, anchor, step):
        ctx.save_for_backward(rows, step)
        ctx.weight = weight
        return weight.index_select(0, rows)

    @staticmethod
    def backward(ctx, grad):
        rows, step = ctx.saved_tensors
        ctx.weight.index_add_(0, rows, grad.to(ctx.weight.dtype).mul_(-step.to(ctx.weight.dtype)))
        return None, None, None, None


class OLTrainer:
    """(v20) Training side of the output logit table: this rank's bf16 column block [OLT_ROWS, V/W], updated in the
    backward of the exchange (no optimizer state on the device)."""

    def __init__(self, config, vocab: int, device: torch.device, positions: int):
        world, rank = _dp_world_rank()
        if vocab % world:
            raise ValueError(f"OLT: vocabulary {vocab} not divisible by the world size {world}")
        self.world, self.rank, self.vocab = world, rank, vocab
        self.rows, self.mults = config.olt_rows, tuple(config.olt_mults)
        self.cols = vocab // world
        self.positions = positions
        # (v22) 128 scratch rows after the table for the NKI update's duplicate positions (never read, not exported)
        self.weight = torch.zeros((self.rows + 128, self.cols), dtype=torch.bfloat16, device=device)
        self.anchor = torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
        # The mean loss over this rank's positions scales each occurrence's gradient by 1/positions; lrm lags one update.
        self.step_host = torch.full((), OLT_LR * positions, dtype=torch.float32)
        self.step = self.step_host.to(device)
        # (v25) the fp8 table update's coefficient -step / OLT_FP8_GSCALE, a persistent [1] fp32 device tensor
        self.coef8_host = torch.full((1,), -OLT_LR * positions / OLT_FP8_GSCALE, dtype=torch.float32)
        self.coef8 = self.coef8_host.to(device)
        self.lrm_last = 1.0
        self.pos = None
        self.path = None

    def add_bias(self, logits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Add the OLT rows of this rank's positions to logits [B*T, V] in place, one chunk of positions at a time.
        Every chunk runs the same device programs: the chunks' rows come out of one compiled hash graph and the rows are
        added through index_add_ with a per-chunk position tensor (no per-offset slice programs: probes olt-04-01..03
        failed to load further programs, NRT_RESOURCE)."""
        n = logits.shape[0] // OLT_CHUNKS
        neuron = logits.device.type == "neuron"
        local = (_compiled("olt_local_rows", _olt_local_rows) if neuron else _olt_local_rows)(idx, self.mults, self.rows)
        if self.world > 1:
            # (v21) one all-gather of every rank's row ids per update, not one per chunk
            gathered = torch.empty(self.world * local.numel(), dtype=local.dtype, device=local.device)
            dist.all_gather_into_tensor(gathered, local)
            chunks = (_compiled("olt_chunk_rows", _olt_chunk_rows) if neuron else _olt_chunk_rows)(
                gathered, self.world, OLT_CHUNKS)
        else:
            chunks = local.reshape(OLT_CHUNKS, -1).unbind(0)
        if self.pos is None or self.pos[0].numel() != n:
            self.pos = [torch.arange(i * n, (i + 1) * n, dtype=torch.int32).to(logits.device) for i in range(OLT_CHUNKS)]
        if self.world > 1:
            # (v23) one function for all chunks, exchanges pipelined
            return _OLTAddRows.apply(logits, self.weight, self.anchor, self.step, tuple(chunks), tuple(self.pos), self.world,
                                     self.coef8)
        for chunk, pos in zip(chunks, self.pos):
            part = _OLTExchangeLocal.apply(chunk, self.weight, self.anchor, self.step)
            logits.index_add_(0, pos, part.to(logits.dtype))
        return logits

    def set_lrm(self, lrm: float) -> None:
        if lrm != self.lrm_last:
            self.step_host.fill_(OLT_LR * lrm * self.positions)
            self.step.copy_(self.step_host)
            self.coef8_host.fill_(-OLT_LR * lrm * self.positions / OLT_FP8_GSCALE)
            self.coef8.copy_(self.coef8_host)
            self.lrm_last = lrm

    @torch.no_grad()
    def export(self):
        """Collective: every rank writes its column block into one shared [R, V] bf16 file; rank 0 returns the table
        (memory-mapped from that file) for final.pt, the others None."""
        import numpy as np
        root = Path(os.environ.get("HOSTMEM_SHM_ROOT", "/dev/shm"))
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"olt-{os.environ.get('MASTER_PORT', 'local')}.bf16"
        if self.rank == 0:
            with open(self.path, "wb") as f:
                f.truncate(self.rows * self.vocab * 2)
        if self.world > 1:
            dist.barrier()
        block = self.weight[:self.rows].cpu().view(torch.int16).numpy()
        table = np.memmap(self.path, dtype=np.int16, mode="r+", shape=(self.rows, self.vocab))
        table[:, self.rank * self.cols:(self.rank + 1) * self.cols] = block
        table.flush()
        del table
        if self.world > 1:
            dist.barrier()
        if self.rank != 0:
            return None
        return torch.from_file(str(self.path), shared=False, size=self.rows * self.vocab,
                               dtype=torch.bfloat16).view(self.rows, self.vocab)

    def close(self) -> None:
        if self.rank == 0 and self.path is not None:
            self.path.unlink(missing_ok=True)


class HostEmbedding(nn.Embedding):
''')

sub('        if targets is not None and self.use_nki_glue and x.device.type == "neuron" and HEAD_FUSED:\n',
    '''        if self.olt is not None:
            # (v20) scoring with the output logit table: rows gathered on the host, added to the raw logits
            logits = self.lm_head(norm(x))
            rows = olt_rows(idx.detach().to("cpu"), self.config.olt_mults, self.config.olt_rows)
            logits = logits + self.olt(rows.to(torch.int64)).to(device=logits.device, dtype=logits.dtype)
            if self.needs_vocab_slice:
                logits = logits[..., :self.config.vocab_size]
            logits = logits.float()
            logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
            return logits if targets is None else _loss_tail_eager(logits, targets)
        if targets is not None and _OLT_TRAIN is not None:
            # (v20) training with the output logit table: raw head logits, then the full rows of this rank's positions
            # added in place chunk by chunk (no second [B*T, V] tensor), then the softcapped cross-entropy
            if self.use_nki_glue and x.device.type == "neuron":
                # the fused head's NKI GEMM and backward (probe olt-04-04: the compiled XLA head GEMM failed to
                # allocate 1 GiB at the first update)
                logits = _HeadLogits.apply(x, self.lm_head.weight)
            else:
                logits = _head_gemm(x, self.lm_head.weight).reshape(-1, self.lm_head.weight.shape[0])
            logits = _OLT_TRAIN.add_bias(logits, idx)
            if self.use_nki_glue and x.device.type == "neuron":
                return _SoftcapCE.apply(logits, targets.reshape(-1).to(torch.int32))
            if self.needs_vocab_slice:
                logits = logits[..., :self.config.vocab_size]
            return _loss_tail_eager(LOGIT_SOFTCAP * torch.tanh(logits.float() / LOGIT_SOFTCAP), targets)
        if targets is not None and self.use_nki_glue and x.device.type == "neuron" and HEAD_FUSED:
''')

sub('class _SoftcapCE(torch.autograd.Function):\n',
    '''class _HeadLogits(torch.autograd.Function):
    """(v20) Raw bf16 logits [N, V] of lm_head(norm(x)) from the fused head's NKI GEMM (its lse is not used), with the
    fused head's backward: for the output logit table, which adds its rows before the softcapped cross-entropy."""

    @staticmethod
    def forward(ctx, x, weight):
        xn, wT = _compiled("head_prep", _head_prep)(x, weight)
        logits, _lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
        ctx.save_for_backward(x, weight)
        return logits

    @staticmethod
    def backward(ctx, dz):
        x, weight = ctx.saved_tensors
        dx, dw = _compiled("head_bwd", _head_bwd)(dz.contiguous(), x, weight)
        return dx, dw


class _SoftcapCE(torch.autograd.Function):
''')

sub('    global HOSTMEM_EXTERNAL\n    HOSTMEM_EXTERNAL = config.hostmem_heads > 0',
    '    global HOSTMEM_EXTERNAL, OLT_EXTERNAL, _OLT_TRAIN\n'
    '    OLT_EXTERNAL = config.olt_rows > 0   # (v20) the training GPT holds no output logit table\n'
    '    HOSTMEM_EXTERNAL = config.hostmem_heads > 0')

sub('    num_params = sum(p.numel() for p in model.parameters())\n    print0(f"num_params={num_params:,}")\n',
    '    num_params = sum(p.numel() for p in model.parameters())\n    print0(f"num_params={num_params:,}")\n'
    '    if config.olt_rows:\n'
    '        print0(f"olt: {config.olt_rows:,} rows x {model.lm_head.weight.shape[0]:,} = "\n'
    '               f"{config.olt_rows * model.lm_head.weight.shape[0]:,} parameters, order {len(config.olt_mults)}, "\n'
    '               f"step per occurrence {OLT_LR}, chunks {OLT_CHUNKS}")\n')

sub('    sync_gradients = make_gradient_sync(model, optimizer)\n    distributed = dist.is_available() and dist.is_initialized()\n',
    '    sync_gradients = make_gradient_sync(model, optimizer)\n    distributed = dist.is_available() and dist.is_initialized()\n'
    '    olt = (OLTrainer(config, model.lm_head.weight.shape[0], device, args.device_batch_size * SEQ_LEN)\n'
    '           if config.olt_rows else None)\n'
    '    _OLT_TRAIN = olt\n'
    '    if olt is not None:\n'
    '        reserve_seconds += OLT_RESERVE_SECONDS\n')

sub('        optimizer.step()\n        if step == 0:\n            late_ema.prime()\n',
    '        optimizer.step()\n'
    '        if olt is not None:\n'
    '            olt.set_lrm(lrm)   # (v20) the next update\'s OLT step\n'
    '        if step == 0:\n            late_ema.prime()\n')

sub('    checkpoint_path = Path(args.out_dir) / "final.pt"\n',
    '    olt_state = olt.export() if olt is not None else None   # (v20) collective, charged\n'
    '    checkpoint_path = Path(args.out_dir) / "final.pt"\n')

sub('        }, extra_state=None if hostmem is None else hostmem.export())\n',
    '        }, extra_state={**({} if hostmem is None else hostmem.export()),\n'
    '                        **({} if olt_state is None else {"olt.weight": olt_state})} or None)\n')

sub('    if hostmem is not None:\n        hostmem.close()\n',
    '    if hostmem is not None:\n        hostmem.close()\n'
    '    if olt is not None:\n        olt.close()\n')

open(p, "w").write(s)
print("patched")
