"""Single-core device timing of one transformer block's training forward+backward and its parts.

Usage (repository root, native venv, LNC2 env, one visible core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/61-depth-grow-fast/support/bench_block.py SOURCE OUT.json PARTS...
Parts: block (glue block with the source's replay), block_noreplay, attn (attention fwd+bwd on a normalized input),
attn_replay, mlp (MLP fwd+bwd), mixnorm (fp32 mix + RMS), addnorm (fp32 residual add + RMS), resadd (fp32 add),
block46 (46-style bf16 glue block: the source must be 46's). Unscored timing; nothing here changes training.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401

source, out_path, parts = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
spec = importlib.util.spec_from_file_location("cand", source)
t = importlib.util.module_from_spec(spec)
sys.modules["cand"] = t
spec.loader.exec_module(t)
dev = torch.device("neuron")
t.COMPUTE_DTYPE = torch.bfloat16
t.HOSTMEM_EXTERNAL = True
B, T, C = t.DEVICE_BATCH_SIZE, t.SEQ_LEN, t.N_EMBD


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


torch.manual_seed(0)
config = t.build_config()
model = t.GPT(config)
model.init_weights()
with torch.no_grad():
    for p in model.parameters():
        if p.dim() == 2 and p.abs().max() == 0 and p.numel() < 1e8:
            p.normal_(0, 0.01)
model.to(dev)
t.install_compiled_islands(model)
block = model.blocks[4]          # a middle block: no value embedding, no XSA
cos, sin = model.cos[:, :T], model.sin[:, :T]
scale = model.block_scales[4]
g = torch.Generator().manual_seed(1)
x32 = torch.randn(B, T, C, generator=g).to(dev)
xb = x32.bfloat16()
x0 = t.norm(torch.randn(B, T, C, generator=g)).bfloat16().to(dev)
dy32 = torch.randn(B, T, C, generator=g).to(dev)
h = t.norm(torch.randn(B * T, C, generator=g)).bfloat16().to(dev)
results = {"source": str(source)}


def fresh(v):
    return v.detach().clone().requires_grad_()


def run(part):
    if part in ("block", "block_noreplay"):
        if part == "block_noreplay":
            t.recompute_mixed_attention = t._mixed_attention
        xin = x32 if hasattr(t, "_mixed_attention") else xb

        def f():
            xi, x0i = fresh(xin), fresh(x0)
            out = block.forward_glue(xi, x0i, None, scale, cos, sin, None)
            out.backward(dy32.to(out.dtype))
        return f
    if part == "block46":
        def f():
            xi, x0i = fresh(xb), fresh(x0)
            out = block.forward_glue(xi, x0i, None, scale, cos, sin, None)
            out.backward(dy32.to(out.dtype))
        return f
    if part in ("attn", "attn_replay"):
        def f():
            hi = fresh(h).view(B, T, C)
            out = (t.recompute_attention(block.attn, hi, cos, sin, None) if part == "attn_replay"
                   else block.attn(hi, cos, sin, None))
            out.backward(dy32.to(out.dtype).view(out.shape))
        return f
    if part == "mlp":
        if hasattr(t, "_SwiGLUMlp"):
            def f():
                hi = fresh(h)
                out = block.mlp(hi.view(B, T, C))
                out.backward(dy32.to(out.dtype).view(out.shape))
        else:
            zero = torch.zeros(B * T, C, dtype=torch.bfloat16, device=dev)

            def f():
                hi = fresh(h)
                out = t._Fp8Mlp.apply(hi, zero, block.mlp.c_fc.weight, block.mlp.c_proj.weight)
                out.backward(dy32.to(out.dtype).view(out.shape))
        return f
    if part == "mixnorm":
        def f():
            xi, x0i = fresh(x32), fresh(x0)
            r, hh = t._mix_norm32(xi, x0i, scale)
            (r * dy32).sum().backward(retain_graph=False) if False else torch.autograd.backward(
                [r, hh], [dy32, dy32.bfloat16()])
        return f
    if part == "addnorm":
        a = torch.randn(B, T, C, generator=g).bfloat16().to(dev)

        def f():
            ri, ai = fresh(x32), fresh(a)
            r, hh = t._compiled('add_norm32', t._add_norm32)(ri, ai, 0.75)
            torch.autograd.backward([r, hh], [dy32, dy32.bfloat16()])
        return f
    if part == "resadd":
        a = torch.randn(B, T, C, generator=g).bfloat16().to(dev)

        def f():
            ri, ai = fresh(x32), fresh(a)
            r = t._compiled('residual_add32', t._residual_add32)(ri, ai, 0.75)
            r.backward(dy32)
        return f
    raise ValueError(part)


for part in parts:
    fn = run(part)
    s = time.perf_counter()
    fn()
    t.synchronize(dev)
    first = time.perf_counter() - s
    results[part] = {"first_s": round(first, 1), "median_ms": timed(fn)}
    print(part, results[part], flush=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
