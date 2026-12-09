"""Single-core device timing of 90's idea A (context-gated memory) and idea B (weighted U-net skip) code paths.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/90-depth20-memroutes/support/bench_ideas.py OUT.json
Training shapes (16 x 1024 tokens, width 1536, 8 memory heads x 64). A: 17 blocks' forward + backward, each block
with its own gate scalars and a view of one stacked gain tensor, as in GPT.forward; B: 9 decoder mix-norms with and
without the skip weight. Recompiles are logged. Unscored diagnostic: no training, checkpoint or scorer.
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
    spec = importlib.util.spec_from_file_location("t90b", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t90b"] = m
    spec.loader.exec_module(m)
    return m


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
    torch._logging.set_logs(recompiles=True, graph_breaks=True)
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    bf = torch.bfloat16
    g0 = torch.Generator().manual_seed(0)
    x = torch.randn(B, T, C, generator=g0).to(bf).to(dev).requires_grad_(True)
    mem = (torch.randn(B, T, K * D, generator=g0) * 0.1).to(bf).to(dev).requires_grad_(True)
    ve = torch.randn(B, T, C, generator=g0).to(bf).to(dev)
    raw = (torch.randn(17, K, generator=g0) * 0.5).to(dev).requires_grad_(True)
    cds = [(torch.randn(2, K, generator=g0) * 0.3).to(dev).requires_grad_(True) for _ in range(17)]
    dout = torch.randn(B, T, C, generator=g0).to(bf).to(dev)
    res = {}

    def run_a(kind):
        def step():
            gains = t.bounded_gain(raw).to(bf).unbind(0)
            outs = []
            for i in range(17):
                if kind == "ctxgate":
                    o = t._CtxGate.apply(x, mem, gains[i], cds[i], ve, C, True)
                elif kind == "compiled_autograd":
                    o = t._compiled("ctx_gated_mem", t._ctx_gated_mem)(x, mem, gains[i], cds[i], C, ve)
                else:
                    o = t._compiled("gated_mem_add", t._gated_mem_add)(ve, mem, gains[i])
                outs.append(o)
            torch.autograd.backward(outs, [dout] * 17)
            x.grad = mem.grad = raw.grad = None
            for c in cds:
                c.grad = None
        return step

    for kind in ("gated_add_baseline", "ctxgate", "compiled_autograd"):
        try:
            res[f"A_{kind}_17blocks_ms"] = timed(run_a(kind), sync)
        except Exception as exc:  # report and continue with the other variants
            res[f"A_{kind}_error"] = repr(exc)[:400]
        print(json.dumps(res), flush=True)

    xs = [torch.randn(N, C, generator=g0).to(bf).to(dev).requires_grad_(True) for _ in range(3)]
    s = torch.tensor([0.9, 0.4]).to(dev).requires_grad_(True)
    a = torch.zeros(9).to(dev).requires_grad_(True)
    dr = torch.randn(N, C, generator=g0).to(bf).to(dev) * 1e-3
    dh = torch.randn(N, C, generator=g0).to(bf).to(dev) * 1e-3
    t.GRAD_ACC_FUSED = False   # plain returned gradients for the micro-benchmark

    def run_b(weighted):
        def step():
            outs = []
            for i in range(9):
                if weighted:
                    w = 2.0 * torch.sigmoid(2.0 * a[i])
                    r, h, _ = t._MixNormW.apply(xs[0], xs[1], xs[2], s, w)
                else:
                    r, h, _ = t._MixNorm.apply(xs[0], xs[1], xs[2], s)
                outs += [r, h]
            torch.autograd.backward(outs, [dr, dh] * 9)
            for v in (*xs, s, a):
                v.grad = None
        return step

    for weighted in (False, True):
        try:
            res[f"B_{'weighted' if weighted else 'plain'}_9blocks_ms"] = timed(run_b(weighted), sync)
        except Exception as exc:
            res[f"B_{weighted}_error"] = repr(exc)[:400]
        print(json.dumps(res), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
