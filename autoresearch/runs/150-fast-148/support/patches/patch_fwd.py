#!/usr/bin/env python3
"""(150 fuse-mem) R150_MEMGATE_FWD_V2 on top of fm2 (55a62248): the forward Engram-gate statistics (sum x^2, sum m^2,
<x, m> per 64-column head) as three wide fp32 tiles (ScalarE squares, VectorE product) and three VectorE tensor_reduce
over a [128, K, Dh] view, instead of 3 x K per-head ScalarE activation_reduce per 128-row tile. New kernels
memgate_fwd_v2 / lin8rope_gate_fwd_pm_v2 are text copies of the originals with _mg_stats -> _mg_stats_v2.
Usage: patch_fwd.py BASE(55a62248) OUT
"""
import hashlib, sys
from pathlib import Path

base, out = Path(sys.argv[1]), Path(sys.argv[2])
s = base.read_text()
assert hashlib.sha256(s.encode()).hexdigest().startswith("55a62248"), "base must be 55a62248 (fm2)"


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:80]!r}")
    s = s.replace(old, new)


def block(start, end):
    i = s.index(start)
    j = s.index(end, i)
    return s[i:j]


sub('if MEMGATE_V2_150 and not MEMACC150:\n    raise ValueError("(150) R150_MEMGATE_V2 needs R150_MEMACC")\n',
    'if MEMGATE_V2_150 and not MEMACC150:\n    raise ValueError("(150) R150_MEMGATE_V2 needs R150_MEMACC")\n'
    'MEMGATE_FWD_V2_150 = os.environ.get("R150_MEMGATE_FWD_V2", "0") == "1"   # (150 fuse-mem) wide forward gate stats\n'
    'if MEMGATE_FWD_V2_150 and not MEMGATE_V2_150:\n'
    '    raise ValueError("(150) R150_MEMGATE_FWD_V2 needs R150_MEMACC and R150_MEMGATE_V2")\n')

STATS_V2 = '''    def _mg_stats_v2(xs, ms, K, Dh, eps_t, cdb):
        """(150 fuse-mem) _mg_stats with the per-head sums as VectorE tensor_reduce over [128, K, Dh] views of three wide
        fp32 tiles (x^2 and m^2 on ScalarE, x*m on VectorE)."""
        KD = K * Dh
        sqx = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqx, op=nl.square, data=xs)
        sqm = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sqm, op=nl.square, data=ms)
        prod = nl.ndarray((P_TILE, KD), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=xs, data2=ms, op=nl.multiply)
        ssx = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        ssm = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        dot = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssx, op=nl.add, data=sqx.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=ssm, op=nl.add, data=sqm.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        nisa.tensor_reduce(dst=dot, op=nl.add, data=prod.ap(pattern=[[KD, P_TILE], [Dh, K], [1, Dh]], offset=0), axis=2)
        xr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        mr = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xr, op=nl.rsqrt, data=ssx, scale=1.0 / Dh, bias=eps_t)
        nisa.activation(dst=mr, op=nl.rsqrt, data=ssm, scale=1.0 / Dh, bias=eps_t)
        sc = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sc, data1=dot, data2=xr, op=nl.multiply)
        nisa.tensor_tensor(dst=sc, data1=sc, data2=mr, op=nl.multiply)
        nisa.tensor_scalar(dst=sc, data=sc, op0=nl.multiply, operand0=1.0 / Dh)
        z = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=z, data1=sc, data2=cdb[0:P_TILE, 0:K], op=nl.multiply)
        nisa.tensor_tensor(dst=z, data1=z, data2=cdb[0:P_TILE, K:2 * K], op=nl.add)
        sig = nl.ndarray((P_TILE, K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sig, op=nl.sigmoid, data=z)
        return xr, mr, sc, sig

'''
sub('    def _mg_setup(g, cd, K):\n', STATS_V2 + '    def _mg_setup(g, cd, K):\n')

fwd = block('    @nki.jit\n    def memgate_fwd(x, mem, ve, g, cd):\n', '    @nki.jit\n    def memgate_bwd(x, mem, dout, g, cd):\n')
assert fwd.count('_mg_stats(') == 1
fwd2 = fwd.replace('def memgate_fwd(', 'def memgate_fwd_v2(').replace('_mg_stats(', '_mg_stats_v2(')
sub(fwd, fwd + fwd2)

lin = block('    @nki.jit\n    def lin8rope_gate_fwd_pm(', '    @nki.jit\n    def mix_lin8rope_fwd_pm(')
assert lin.count('_mg_stats(') == 1
lin2 = lin.replace('def lin8rope_gate_fwd_pm(', 'def lin8rope_gate_fwd_pm_v2(').replace('_mg_stats(', '_mg_stats_v2(')
sub(lin, lin + lin2)

sub('        out = memgate_fwd[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd),',
    '        out = (memgate_fwd_v2 if MEMGATE_FWD_V2_150 else memgate_fwd)[2](x.reshape(b * t, c), mem_k.reshape(b * t, kd),')
sub('        q, k, v, rstd = lin8rope_gate_fwd_pm[2](x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc)',
    '        q, k, v, rstd = (lin8rope_gate_fwd_pm_v2 if MEMGATE_FWD_V2_150 else lin8rope_gate_fwd_pm)[2](\n'
    '            x, wb, sc, cos2d, sin2d, ve, lam32, mem, gf, cdf, qsrc)')

out.write_text(s)
print(out, hashlib.sha256(s.encode()).hexdigest())
