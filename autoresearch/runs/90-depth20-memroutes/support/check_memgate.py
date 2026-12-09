"""Single-core device check of 90's memgate_fwd / memgate_bwd NKI kernels (idea A, context-gated memory).

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/90-depth20-memroutes/support/check_memgate.py OUT.json
Training shapes (16 x 1024 rows, width 1536, 8 memory heads x 64). Outputs against the fp32 CPU reference
(_ctx_gate_fwd / _ctx_gate_bwd on the same bf16 inputs), with and without a value embedding; relative L2 errors must be
below 1e-2 (bf16 outputs). Timing: 17 blocks of forward + backward through _CtxGate, against the same loop through the
XLA gated path (_gated_mem_add) that 89/90 use today. Unscored diagnostic.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
B, T, C, K, D = 16, 1024, 1536, 8, 64
N = B * T


def load():
    spec = importlib.util.spec_from_file_location("t90m", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t90m"] = m
    spec.loader.exec_module(m)
    return m


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def timed(fn, sync, n=3, warm=2):
    for _ in range(warm):
        fn()
    sync()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync()
        out.append(time.perf_counter() - t0)
    return statistics.median(out) * 1e3


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    bf = torch.bfloat16
    g0 = torch.Generator().manual_seed(0)
    x = torch.randn(B, T, C, generator=g0).to(bf)
    mem = (torch.randn(B, T, K * D, generator=g0) * 0.3).to(bf)
    ve = torch.randn(B, T, C, generator=g0).to(bf)
    g = torch.randn(K, generator=g0) * 2.0
    cd = torch.randn(2, K, generator=g0)
    dout = (torch.randn(B, T, C, generator=g0) * 0.01).to(bf)
    res = {"shape": [N, C, K, D]}
    ok = True
    for with_ve in (False, True):
        v = ve if with_ve else None
        ref = t._ctx_gate_fwd(x.float(), mem.float(), g, cd, None if v is None else v.float(), C)
        _, rdm, rdg, rdcd = t._ctx_gate_bwd(x.float(), mem.float(), g, cd, dout.float())
        out = t.memgate_fwd[2](x.to(dev).reshape(N, C), mem.to(dev).reshape(N, K * D),
                               None if v is None else v.to(dev).reshape(N, C), g.to(dev), cd.to(dev))
        dm, part = t.memgate_bwd[2](x.to(dev).reshape(N, C), mem.to(dev).reshape(N, K * D),
                                    dout.to(dev).reshape(N, C), g.to(dev), cd.to(dev))
        sums = part.cpu().sum(0)
        r = {"fwd": rel(out, ref.reshape(N, C)), "dmem": rel(dm, rdm.reshape(N, K * D)),
             "dg": rel(sums[:K], rdg), "dcd": rel(sums[K:].view(2, K), rdcd)}
        res[f"rel_err_{'ve' if with_ve else 'no_ve'}"] = r
        ok &= all(val < 1e-2 for val in r.values())
        print(json.dumps(res), flush=True)

    xd = x.to(dev).requires_grad_(True)
    md = mem.to(dev).requires_grad_(True)
    ved = ve.to(dev)
    raw = (torch.randn(17, K, generator=g0) * 0.5).to(dev).requires_grad_(True)
    cds = [(torch.randn(2, K, generator=g0) * 0.3).to(dev).requires_grad_(True) for _ in range(17)]
    dd = dout.to(dev)

    def run(kind):
        def step():
            gains = t.bounded_gain(raw).to(bf).unbind(0)
            outs = []
            for i in range(17):
                if kind == "memgate":
                    outs.append(t._CtxGate.apply(xd, md, gains[i], cds[i], None if i < 14 else ved))
                else:
                    outs.append(t._compiled("gated_mem_add", t._gated_mem_add)(ved, md, gains[i]))
            torch.autograd.backward(outs, [dd] * 17)
            md.grad = raw.grad = None
            for c in cds:
                c.grad = None
        return step

    for kind in ("xla_gated_baseline", "memgate"):
        res[f"{kind}_17blocks_ms"] = timed(run(kind), sync)
        print(json.dumps(res), flush=True)
    res["pass"] = bool(ok)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
