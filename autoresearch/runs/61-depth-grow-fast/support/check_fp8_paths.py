"""Native single-core parity and timing of 61's FP8 SwiGLU down-projection / fused backward and FP8 out-projection.

Usage (repository root, native venv, LNC2 env, one visible core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/61-depth-grow-fast/support/check_fp8_paths.py SOURCE OUT.json
Each candidate is compared with run 60's path (flags off) on identical inputs at one rank's shape (16384 rows).
Relative RMS errors are recorded as measurements; the collaborator accepted lower-precision paths that lower the step time.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401

source, out_path = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("cand", source)
t = importlib.util.module_from_spec(spec)
sys.modules["cand"] = t
spec.loader.exec_module(t)
dev = torch.device("neuron")
t.COMPUTE_DTYPE = torch.bfloat16
t.HOSTMEM_EXTERNAL = True
B, T, C = t.DEVICE_BATCH_SIZE, t.SEQ_LEN, t.N_EMBD
torch.manual_seed(0)
model = t.GPT(t.build_config())
model.init_weights()
with torch.no_grad():
    for p in model.parameters():
        if p.dim() == 2 and p.abs().max() == 0 and p.numel() < 1e8:
            p.normal_(0, 0.02)
model.to(dev)
t.install_compiled_islands(model)
block = model.blocks[4]
xsa_block = model.blocks[18]
cos, sin = model.cos[:, :T], model.sin[:, :T]
g = torch.Generator().manual_seed(5)
h = t.norm(torch.randn(B * T, C, generator=g)).bfloat16().to(dev)
dy = (torch.randn(B * T, C, generator=g) * 0.01).bfloat16().to(dev)


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30))


def timed(fn, warm=3, iters=10):
    ts = []
    for i in range(warm + iters):
        s = time.perf_counter()
        fn()
        t.synchronize(dev)
        if i >= warm:
            ts.append(time.perf_counter() - s)
    ts.sort()
    return round(1000 * ts[len(ts) // 2], 3)


def mlp_run():
    xi = h.detach().clone().requires_grad_()
    w1, w2 = block.mlp.c_fc.weight, block.mlp.c_proj.weight
    w1.grad = w2.grad = None
    y = t._SwiGLUMlp.apply(xi, w1, w2)
    y.backward(dy)
    return y, xi.grad, w1.grad, w2.grad


def attn_run(blk):
    xi = h.detach().clone().view(B, T, C).requires_grad_()
    w = blk.attn.c_proj.weight
    w.grad = None
    y = blk.attn(xi, cos, sin, None)
    y.backward(dy.view(B, T, C))
    return y, xi.grad, w.grad


results = {}
configs = {"mlp_ref": (False, False), "mlp_out8": (True, False), "mlp_bwd_fused": (False, True), "mlp_both": (True, True)}
ref = None
for name, (out8, fused) in configs.items():
    t.SWIGLU_OUT_FP8, t.SWIGLU_BWD_FUSED = out8, fused
    got = mlp_run()
    t.synchronize(dev)
    if ref is None:
        ref = [v.detach().clone() for v in got]
    results[name] = {"ms": timed(mlp_run),
                     "errors": {k: rel(a, b) for k, a, b in zip(("y", "dx", "dw1", "dw2"), got, ref)},
                     "finite": all(bool(torch.isfinite(v.float()).all()) for v in got)}
    print(name, results[name], flush=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
for blk, tag in ((block, "attn"), (xsa_block, "attn_xsa")):
    aref = None
    for flag in (False, True):
        t.PROJ8_PM = flag
        got = attn_run(blk)
        t.synchronize(dev)
        if aref is None:
            aref = [v.detach().clone() for v in got]
        name = f"{tag}_proj8" if flag else f"{tag}_ref"
        results[name] = {"ms": timed(lambda: attn_run(blk)),
                         "errors": {k: rel(a, b) for k, a, b in zip(("y", "dx", "dw"), got, aref)},
                         "finite": all(bool(torch.isfinite(v.float()).all()) for v in got)}
        print(name, results[name], flush=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
