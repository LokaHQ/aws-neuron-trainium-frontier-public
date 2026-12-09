"""Single-core device timing and accuracy of LM-head backward variants for run 98 (after softcap_ce_bwd3).

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/98-relaid2-97/support/check_headbwd98.py OUT.json
Inputs at the training shape: dz bf16 [16384, 32768], x bf16 [16384, 1536] (pre-norm), W fp32 [32768, 1536], codebook
[32768, 256]. Variants (outputs dx, dW, dom of _head_bwd_om):
  current   the run's compiled _head_bwd_om graph
  rows8k    dW contracted in 8,192-row blocks with fp32 partial sums (the MLP wgrad trick)
  wcat      dx and dom from one GEMM dz @ [W | codebook]
  wcat_r8k  both
  split     dxn/dom/norm-backward graph and a separate dW graph
Each: pipelined ms per call and relative L2 of dx, dW, dom against an fp32 CPU reference. Unscored diagnostic.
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
N, V, C, M = 16384, 32768, 1536, 256


def load():
    spec = importlib.util.spec_from_file_location("t98b", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t98b"] = m
    spec.loader.exec_module(m)
    return m


def norm_bwd(x, dxn):
    x32 = x.float()
    eps = torch.finfo(x.dtype).eps
    r = torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    y = x32 * r
    return (r * (dxn - y * (dxn * y).mean(-1, keepdim=True))).to(x.dtype)


def rows8k(a, b):
    out = None
    for i in range(0, a.shape[0], 8192):
        p = (a[i:i + 8192].t() @ b[i:i + 8192]).float()
        out = p if out is None else out + p
    return out


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    g0 = torch.Generator().manual_seed(0)
    bf = torch.bfloat16
    dz_c = (torch.randn(N, V, generator=g0) * 1e-6).to(bf)
    dz_c[torch.arange(N), torch.randint(0, V, (N,), generator=g0)] = -5e-5      # target entries
    x_c = (torch.randn(N, C, generator=g0) * 3.0).to(bf)
    w_c = torch.randn(V, C, generator=g0) * 0.02
    code_c = t.om_codebook(V, M, t.OM_CODE_SEED)
    xn_c = t.norm(x_c).float()
    dzf = dz_c.float()
    ref_dxn = dzf @ w_c.to(bf).float()
    ref = {"dx": norm_bwd(x_c, ref_dxn).float(), "dW": dzf.t() @ xn_c.to(bf).float(), "dom": dzf @ code_c.float()}
    dz, x, w, code = (v.to(dev) for v in (dz_c, x_c, w_c, code_c))

    def current(dz, x, w, code):
        return t._head_bwd_om(dz, x, w, code)

    def v_rows8k(dz, x, w, code):
        xn = t.norm(x.reshape(-1, C))
        dxn = (dz @ w.to(dz.dtype)).float()
        dom = dz @ code.to(dz.dtype)
        return norm_bwd(x, dxn), rows8k(dz, xn), dom

    def v_wcat(dz, x, w, code, r8=False):
        xn = t.norm(x.reshape(-1, C))
        wc = torch.cat((w.to(dz.dtype), code.to(dz.dtype)), dim=1)
        both = dz @ wc
        dxn, dom = both[:, :C].float(), both[:, C:]
        dw = rows8k(dz, xn) if r8 else (dz.t() @ xn).float()
        return norm_bwd(x, dxn), dw, dom

    def v_split_a(dz, x, w, code):
        dxn = (dz @ w.to(dz.dtype)).float()
        return norm_bwd(x, dxn), dz @ code.to(dz.dtype)

    def v_split_b(dz, x):
        return (dz.t() @ t.norm(x.reshape(-1, C))).float()

    comp = {k: torch.compile(f, backend="neuron", dynamic=False) for k, f in
            (("current", current), ("rows8k", v_rows8k), ("wcat", v_wcat),
             ("wcat_r8k", lambda *a: v_wcat(*a, r8=True)), ("split_a", v_split_a), ("split_b", v_split_b))}

    def run(name):
        if name == "split":
            dx, dom = comp["split_a"](dz, x, w, code)
            return dx, comp["split_b"](dz, x), dom
        return comp[name](dz, x, w, code)

    def rel(a, b):
        a, b = a.float().cpu(), b.float()
        return float((a - b).norm() / b.norm().clamp_min(1e-30))

    res = {}
    for name in ("current", "rows8k", "wcat", "wcat_r8k", "split"):
        try:
            dx, dw, dom = run(name)
            errs = {"dx": rel(dx, ref["dx"]), "dW": rel(dw, ref["dW"]), "dom": rel(dom, ref["dom"])}
            for _ in range(2):
                run(name)
            sync()
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(5):
                    run(name)
                sync()
                ts.append((time.perf_counter() - t0) / 5)
            res[name] = {"ms": statistics.median(ts) * 1e3, "rel_l2": errs}
        except Exception as exc:  # a variant that fails to compile is reported, the others still run
            res[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        print(json.dumps({name: res[name]}), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
