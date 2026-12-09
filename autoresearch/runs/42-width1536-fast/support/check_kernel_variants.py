"""Single-core device check that 42's lean NKI kernel variants match the originals bit for bit, with timing.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/42-width1536-fast/support/check_kernel_variants.py OUT.json
Pairs (original, variant) and mlp8_hidden vs mlp8_fwd's stored r run on identical inputs at the training shape (ROWS rows per call, default 16,384 at device batch 16; width 1536, MLP
4608): every output must be torch.equal. Wall time per call is the median of 20 synchronized calls after 3
warm-ups. Unscored diagnostic: no training, checkpoint or scorer.
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
M, C, H = int(os.environ.get("ROWS", "16384")), 1536, 4608   # rows per call: 16 x 1024 at device batch 16
PAIRS = [("mlp8_fwd", "mlp8_fwd_lean"), ("mlp8_bwd", "mlp8_bwd_lean")]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timed(fn, sync, n=20, warm=3):
    for _ in range(warm):
        out = fn()
    sync()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        sync()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times) * 1e3


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load("candidate42", RUN / "train.py")
    sync = lambda: t.synchronize(dev)  # noqa: E731
    g = torch.Generator().manual_seed(0)
    x = torch.randn(M, C, generator=g)
    x = (x / x.pow(2).mean(-1, keepdim=True).sqrt()).bfloat16().to(dev)
    resid = (torch.randn(M, C, generator=g)).bfloat16().to(dev)
    w1 = (torch.randn(H, C, generator=g) * 0.02).to(dev)
    w2 = (torch.randn(C, H, generator=g) * 0.02).to(dev)
    w1b, w2b, sc = t._fp8_mlp_prep(w1, w2)
    dy = (torch.randn(M, C, generator=g) * 1e-3).bfloat16().to(dev)
    result = {"shape": {"rows": M, "width": C, "hidden": H}, "pairs": {}}
    fwd_out = None
    for orig, lean in PAIRS:
        if orig == "mlp8_fwd":
            call = lambda k: getattr(t, k)[2](x, resid, w1b, w2b, sc)  # noqa: E731
        else:
            r = fwd_out[1]
            call = lambda k: getattr(t, k)[2](dy, r, w1b, w2b, sc)  # noqa: E731
        a, ta = timed(lambda: call(orig), sync)
        b, tb = timed(lambda: call(lean), sync)
        if orig == "mlp8_fwd":
            fwd_out = a
        equal = [bool(torch.equal(u.cpu(), v.cpu())) for u, v in zip(a, b)]
        result["pairs"][f"{orig}/{lean}"] = {"outputs_bitwise_equal": equal, "orig_ms": ta, "lean_ms": tb,
                                             "speedup": ta / tb}
        print(json.dumps({f"{orig}/{lean}": result["pairs"][f"{orig}/{lean}"]}), flush=True)
    y_only, ty = timed(lambda: t.mlp8_fwd_y[2](x, resid, w1b, w2b, sc), sync)
    result["pairs"]["mlp8_fwd.y/mlp8_fwd_y"] = {"outputs_bitwise_equal": [bool(torch.equal(fwd_out[0].cpu(), y_only.cpu()))],
                                              "fwd_y_ms": ty}
    print(json.dumps({"mlp8_fwd.y/mlp8_fwd_y": result["pairs"]["mlp8_fwd.y/mlp8_fwd_y"]}), flush=True)
    # mlp8_hidden must reproduce the r that mlp8_fwd stores (the MLP backward recomputes it).
    r_hidden, th = timed(lambda: t.mlp8_hidden[2](x, w1b, sc), sync)
    result["pairs"]["mlp8_fwd.r/mlp8_hidden"] = {"outputs_bitwise_equal": [bool(torch.equal(fwd_out[1].cpu(), r_hidden.cpu()))],
                                               "hidden_ms": th}
    print(json.dumps({"mlp8_fwd.r/mlp8_hidden": result["pairs"]["mlp8_fwd.r/mlp8_hidden"]}), flush=True)
    # VectorE abs-max dgrad variants against the kernels they replace.
    r = fwd_out[1]
    wq = (torch.randn(3 * C, C, generator=g) * 0.02).to(dev)
    wqb, scq = t._fp8_lin_prep(wq)
    dq = (torch.randn(M, 3 * C, generator=g) * 1e-3).bfloat16().to(dev)
    lam = torch.tensor([0.5, 0.7]).to(dev)
    gp_pairs = [("mlp8_bwd_lean", "mlp8_bwd_v", lambda k: getattr(t, k)[2](dy, r, w1b, w2b, sc)),
                ("lin8_bwd", "lin8_bwd_v", lambda k: getattr(t, k)[2](dq, wqb, scq)),
                ("lin8ve_bwd", "lin8ve_bwd_v", lambda k: getattr(t, k)[2](dq, wqb, scq, lam))]
    for orig, var, call in gp_pairs:
        a, ta = timed(lambda: call(orig), sync)
        b, tb = timed(lambda: call(var), sync)
        a, b = (a if isinstance(a, tuple) else (a,)), (b if isinstance(b, tuple) else (b,))
        key = f"{orig}/{var}"
        result["pairs"][key] = {"outputs_bitwise_equal": [bool(torch.equal(u.cpu(), v.cpu())) for u, v in zip(a, b)],
                                "orig_ms": ta, "variant_ms": tb, "speedup": ta / tb}
        print(json.dumps({key: result["pairs"][key]}), flush=True)
    # Hashed n-gram table gradient: full 32,768-row one-hot GEMM vs the compact path (B*T rows + scatter).
    tokens = torch.randint(0, 32768, (M // 1024, 1024), generator=g, dtype=torch.int32)
    grad = (torch.randn(M, C, generator=g) * 1e-3).bfloat16().to(dev)
    scale = t._emb8_scale(grad)
    for table, (inv, uid, _) in enumerate(t._ngram_compact_ids(tokens)):
        hashed = t.ngram_ids(tokens, table, 32768).reshape(-1).to(torch.int32).to(dev)
        full, tf = timed(lambda: t.embedding_bwd8[2](hashed, grad, scale, 32768), sync)
        inv_d, uid_d = inv.to(dev), uid.to(dev)
        compact, tc = timed(lambda: t._expand_rows(t.embedding_bwd8[2](inv_d, grad, scale, M), uid_d, 32768), sync)
        key = f"embedding_bwd8.full/compact.table{table}"
        result["pairs"][key] = {"outputs_bitwise_equal": [bool(torch.equal(full.cpu(), compact.cpu()))],
                                "full_ms": tf, "compact_ms": tc, "speedup": tf / tc}
        print(json.dumps({key: result["pairs"][key]}), flush=True)
    result["passed"] = all(all(p["outputs_bitwise_equal"]) for p in result["pairs"].values())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
    print("KERNEL-VARIANTS " + ("PASS" if result["passed"] else "FAIL"), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
