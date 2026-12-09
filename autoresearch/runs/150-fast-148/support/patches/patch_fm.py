#!/usr/bin/env python3
"""(150 fuse-mem) R150_MEMACC: the 19 Engram-gate memory gradients (memgate_bwd x3 in blocks 19-21, memgate_bwd_g3 x16
in blocks 18..3) are summed inside the gate backward kernels instead of by 18 separate autograd bf16 adds.

memgate_bwd_acc(x, mem, dout, g, cd, acc) = memgate_bwd[_g3] with out = bf16(bf16(dm) + acc): the same two roundings
as autograd's InputBuffer (dm rounded to bf16 by the kernel, then old + new rounded to bf16), so the sum is bitwise the
autograd one when the device add rounds the same way (unit-tested). The backward of every gated block but the last to
run hands its running sum on through _MEMACC150 and returns None for the memory rows; the last (block 3) returns it.
Default off: the source is then bitwise 65e6de73 in behaviour.
Usage: patch_fm.py BASE OUT
"""
import hashlib, sys
from pathlib import Path

base, out = Path(sys.argv[1]), Path(sys.argv[2])
s = base.read_text()
assert hashlib.sha256(s.encode()).hexdigest().startswith("65e6de73"), "base must be 65e6de73"


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:80]!r}")
    s = s.replace(old, new)


# 1. switch
sub('TIMING150 = os.environ.get("R150_TIMING", "0") == "1"\n',
    'TIMING150 = os.environ.get("R150_TIMING", "0") == "1"\n'
    'MEMACC150 = os.environ.get("R150_MEMACC", "0") == "1"   # (150 fuse-mem) gate memory gradients summed in-kernel\n')

# 2. kernel, after memgate_bwd_g3
KERNEL = '''

    @nki.jit
    def memgate_bwd_acc(x, mem, dout, g, cd, acc):
        """(150 fuse-mem) memgate_bwd (dout [N, C]) or memgate_bwd_g3 (dout = the QKV gradient [N, 3C], V rows at
        column 2C) whose dmem output is bf16(bf16(dm) + acc), acc bf16 [N, K*Dh] the running sum of the later blocks'
        memory gradients (the autograd InputBuffer add, done in the kernel)."""
        N, C = x.shape
        KD = mem.shape[1]
        K = g.shape[0]
        Dh = KD // K
        base_row, T, prog_id, num_progs = _block_layout(N)
        C3 = dout.shape[1]
        V0 = 2 * C if C3 == 3 * C else 0
        dmem = nl.ndarray((N, KD), dtype=mem.dtype, buffer=nl.shared_hbm)
        part = nl.ndarray((num_progs * P_TILE, 3 * K), dtype=nl.float32, buffer=nl.shared_hbm)
        gb, cdb, eps_t = _mg_setup(g, cd, K)
        accp = nl.ndarray((P_TILE, 3 * K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=accp, value=0.0)
        for j in nl.sequential_range(T):
            xs = nl.ndarray((P_TILE, KD), dtype=x.dtype, buffer=nl.sbuf)
            _load(xs, x.ap(pattern=[[T * C, P_TILE], [1, KD]], offset=(base_row + j) * C), 0)
            ms = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            _load(ms, mem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), 1)
            dk = nl.ndarray((P_TILE, KD), dtype=dout.dtype, buffer=nl.sbuf)
            _load(dk, dout.ap(pattern=[[T * C3, P_TILE], [1, KD]], offset=(base_row + j) * C3 + V0), 0)
            ab = nl.ndarray((P_TILE, KD), dtype=acc.dtype, buffer=nl.sbuf)
            _load(ab, acc.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), 1)
            xr, mr, sc, sig = _mg_stats(xs, ms, K, Dh, eps_t, cdb)
            prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=dk, data2=ms, op=nl.multiply)
            pm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            for h in range(K):
                cs = slice(h * Dh, (h + 1) * Dh)
                nisa.activation_reduce(dst=prod[0:P_TILE, cs], op=nl.copy, data=prod[0:P_TILE, cs],
                                       reduce_op=nl.add, reduce_res=pm[0:P_TILE, h:h + 1])
            gate = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=gate, data=sig, op0=nl.multiply, operand0=2.0)
            coef = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=coef, data1=gate, data2=gb, op=nl.multiply)
            tmp = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tmp, data1=gate, data2=pm, op=nl.multiply)
            nisa.tensor_tensor(dst=accp[0:P_TILE, 0:K], data1=accp[0:P_TILE, 0:K], data2=tmp, op=nl.add)
            om = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=om, data=sig, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            dz = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dz, data1=pm, data2=gb, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=gate, op=nl.multiply)
            nisa.tensor_tensor(dst=dz, data1=dz, data2=om, op=nl.multiply)
            nisa.tensor_tensor(dst=tmp, data1=dz, data2=sc, op=nl.multiply)
            nisa.tensor_tensor(dst=accp[0:P_TILE, K:2 * K], data1=accp[0:P_TILE, K:2 * K], data2=tmp, op=nl.add)
            nisa.tensor_tensor(dst=accp[0:P_TILE, 2 * K:3 * K], data1=accp[0:P_TILE, 2 * K:3 * K], data2=dz,
                               op=nl.add)
            ds = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ds, data1=dz, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
            nisa.tensor_scalar(dst=ds, data=ds, op0=nl.multiply, operand0=1.0 / Dh)
            a = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=a, data1=ds, data2=mr, op=nl.multiply)
            bm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bm, data1=a, data2=mr, op=nl.multiply)
            nisa.tensor_tensor(dst=bm, data1=bm, data2=sc, op=nl.multiply)
            nisa.tensor_scalar(dst=bm, data=bm, op0=nl.multiply, operand0=-1.0)
            nisa.tensor_tensor(dst=a, data1=a, data2=xr, op=nl.multiply)
            dmt = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
            dmo = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            for h in range(K):
                cs = slice(h * Dh, (h + 1) * Dh)
                nisa.tensor_scalar(dst=dmt[0:P_TILE, cs], data=xs[0:P_TILE, cs], op0=nl.multiply,
                                   operand0=a[0:P_TILE, h:h + 1])
                nisa.scalar_tensor_tensor(dst=dmt[0:P_TILE, cs], data=ms[0:P_TILE, cs], op0=nl.multiply,
                                          operand0=bm[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, cs])
                nisa.scalar_tensor_tensor(dst=dmo[0:P_TILE, cs], data=dk[0:P_TILE, cs], op0=nl.multiply,
                                          operand0=coef[0:P_TILE, h:h + 1], op1=nl.add, operand1=dmt[0:P_TILE, cs])
            # (150 fuse-mem) the InputBuffer add: bf16(bf16(dm) + acc)
            dsum = nl.ndarray((P_TILE, KD), dtype=mem.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dsum, data1=dmo, data2=ab, op=nl.add)
            _store(dmem.ap(pattern=[[T * KD, P_TILE], [1, KD]], offset=(base_row + j) * KD), dsum)
        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), accp)
        return dmem, part
'''
sub('''        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), acc)
        return dmem, part


    # ----------------------------------------------------------------------------
    # 2. mix_norm_bwd
''', '''        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), acc)
        return dmem, part
''' + KERNEL + '''

    # ----------------------------------------------------------------------------
    # 2. mix_norm_bwd
''')

# 3. state + helpers before _EngramGate
sub('''class _EngramGate(torch.autograd.Function):
''', '''# (150 fuse-mem) R150_MEMACC state: gated blocks whose forward needs the memory-row gradient, and the running sum.
_MEMACC150: dict = {"left": 0, "acc": None, "key": None}


def _memacc150_fwd(ctx, mem, needs):
    """Count one gated block for the in-kernel memory-gradient sum (forward); False when R150_MEMACC is off."""
    if not (MEMACC150 and needs):
        ctx.memacc = False
        return
    key = (mem.untyped_storage().data_ptr(), tuple(mem.shape[-1:]))
    if _MEMACC150["key"] != key or _MEMACC150["acc"] is not None:
        if _MEMACC150["acc"] is not None:
            raise RuntimeError("(150) R150_MEMACC: a forward started before the previous backward finished its sum")
        _MEMACC150.update(left=0, key=key)
    _MEMACC150["left"] += 1
    ctx.memacc = True


def _memacc150_bwd(dm):
    """Running sum dm (already acc + this block's gradient): None while gated blocks remain, else the total."""
    _MEMACC150["left"] -= 1
    if _MEMACC150["left"] > 0:
        _MEMACC150["acc"] = dm
        return None
    if _MEMACC150["left"] < 0:
        raise RuntimeError("(150) R150_MEMACC: more gate backwards than forwards")
    _MEMACC150.update(acc=None, key=None)
    return dm


class _EngramGate(torch.autograd.Function):
''')

# 4. _EngramGate forward/backward
sub('''        ctx.save_for_backward(x, mem_k, gf, cdf)
        ctx.has_ve, ctx.gdtype, ctx.cddtype = ve is not None, g.dtype, cd.dtype
        return out.view(b, t, c)
''', '''        ctx.save_for_backward(x, mem_k, gf, cdf)
        ctx.has_ve, ctx.gdtype, ctx.cddtype = ve is not None, g.dtype, cd.dtype
        _memacc150_fwd(ctx, mem_k, ctx.needs_input_grad[1])
        return out.view(b, t, c)
''')
sub('''        dm, part = memgate_bwd[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd), dout.contiguous().reshape(b * t, c),
                                  gf, cdf)
        sums = part.sum(0)
        return (None, dm.view(b, t, kd), sums[:k].to(ctx.gdtype), sums[k:].view(2, k).to(ctx.cddtype),
                dout if ctx.has_ve else None)
''', '''        acc = _MEMACC150["acc"] if ctx.memacc else None
        if acc is None:
            dm, part = memgate_bwd[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd),
                                      dout.contiguous().reshape(b * t, c), gf, cdf)
        else:
            dm, part = memgate_bwd_acc[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd),
                                          dout.contiguous().reshape(b * t, c), gf, cdf, acc.reshape(b * t, kd))
        dmv = dm.view(b, t, kd)
        if ctx.memacc:
            dmv = _memacc150_bwd(dmv)
        sums = part.sum(0)
        return (None, dmv, sums[:k].to(ctx.gdtype), sums[k:].view(2, k).to(ctx.cddtype),
                dout if ctx.has_ve else None)
''')

# 5. _Fp8QkvRopeGatePM forward/backward
sub('''        ctx.has_q = qsrc is not None
        ctx.save_for_backward(x, wb, sc,''', '''        ctx.has_q = qsrc is not None
        _memacc150_fwd(ctx, mem, ctx.needs_input_grad[6])
        ctx.save_for_backward(x, wb, sc,''')
sub('''        dm, part = memgate_bwd_g3[2](qsrc, mem, g, gf, cdf)
        sums = part.sum(0)
''', '''        acc = _MEMACC150["acc"] if ctx.memacc else None
        if acc is None:
            dm, part = memgate_bwd_g3[2](qsrc, mem, g, gf, cdf)
        else:
            dm, part = memgate_bwd_acc[2](qsrc, mem, g, gf, cdf, acc.reshape(mem.shape))
        if ctx.memacc:
            dm = _memacc150_bwd(dm)
        sums = part.sum(0)
''')

# 6. reset per model forward (where mem_k is made); (fuse-mem) no full-width slice node (its backward is a zeros +
# copy of the 32 MiB gradient) and no unused padded mem_all copy when every gained block is Engram-gated
sub('''            mem_k = mem[..., :n_gated * self.config.hostmem_dim].contiguous()
''', '''            mem_k = (mem if MEMACC150 and n_gated * self.config.hostmem_dim == mem.shape[-1]
                     else mem[..., :n_gated * self.config.hostmem_dim].contiguous())
            if MEMACC150 and torch.is_grad_enabled():   # (150 fuse-mem) a new forward: no sum may be in flight
                if _MEMACC150["acc"] is not None:
                    raise RuntimeError("(150) R150_MEMACC: a forward started before the previous backward finished")
                _MEMACC150.update(left=0, key=None)
''')

sub('''            mem_all = F.pad(mem[..., :n_hashed], (0, mem.shape[-1] - n_hashed)) if HOSTMEM_ALL_LAYERS else None
''', '''            if (MEMACC150 and HOSTMEM_ALL_LAYERS and self.config.engram_on_h
                    and all(b.attn.mem_gain is None or b.attn.mem_ctx is not None for b in self.blocks)):
                mem_all = mem_k   # (150 fuse-mem) only tested for None: every gained block takes the gate branch
            else:
                mem_all = F.pad(mem[..., :n_hashed], (0, mem.shape[-1] - n_hashed)) if HOSTMEM_ALL_LAYERS else None
''')

if len(sys.argv) > 3 and sys.argv[3] == "v2":   # (150 fuse-mem) + R150_MEMGATE_V2
    K2 = (Path(__file__).parent / "kernel_v2.txt").read_text()
    sub('''        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), accp)
        return dmem, part
''', '''        _store(part.ap(pattern=[[3 * K, P_TILE], [1, 3 * K]], offset=prog_id * P_TILE * 3 * K), accp)
        return dmem, part


''' + K2 + "\n")
    sub('MEMACC150 = os.environ.get("R150_MEMACC", "0") == "1"', 'MEMACC150 = os.environ.get("R150_MEMACC", "0") == "1"\n'
        'MEMGATE_V2_150 = os.environ.get("R150_MEMGATE_V2", "0") == "1"   # (150 fuse-mem) faster, non-bitwise gate bwd\n'
        'if MEMGATE_V2_150 and not MEMACC150:\n    raise ValueError("(150) R150_MEMGATE_V2 needs R150_MEMACC")\n#')
    sub('''        acc = _MEMACC150["acc"] if ctx.memacc else None
        if acc is None:
            dm, part = memgate_bwd[2](''', '''        acc = _MEMACC150["acc"] if ctx.memacc else None
        if MEMGATE_V2_150:
            dm, part = memgate_bwd_acc2[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd),
                                           dout.contiguous().reshape(b * t, c), gf, cdf,
                                           None if acc is None else acc.reshape(b * t, kd))
        elif acc is None:
            dm, part = memgate_bwd[2](''')
    sub('''        acc = _MEMACC150["acc"] if ctx.memacc else None
        if acc is None:
            dm, part = memgate_bwd_g3[2](''', '''        acc = _MEMACC150["acc"] if ctx.memacc else None
        if MEMGATE_V2_150:
            dm, part = memgate_bwd_acc2[2](qsrc, mem, g, gf, cdf, None if acc is None else acc.reshape(mem.shape))
        elif acc is None:
            dm, part = memgate_bwd_g3[2](''')

out.write_text(s)
print(out, hashlib.sha256(s.encode()).hexdigest())
