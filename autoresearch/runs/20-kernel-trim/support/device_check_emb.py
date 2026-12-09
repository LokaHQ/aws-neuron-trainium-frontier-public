"""Device: compact embedding gradient (vocab 8192 kernel + compiled row scatter) vs the full-vocab kernel."""
import importlib.util
import json
import os
import sys
import time
import torch
import torch_neuronx  # noqa: F401
spec = importlib.util.spec_from_file_location("t20", sys.argv[1])
tm = importlib.util.module_from_spec(spec); sys.modules["t20"] = tm; spec.loader.exec_module(tm)
dev = torch.device("neuron")
g = torch.Generator().manual_seed(0)
vocab_used = torch.randperm(32768, generator=g)[:4200]
tokens = vocab_used[torch.randint(0, 4200, (16384,), generator=g)].to(torch.int32)
grad = (torch.randn(16384, 1024, generator=g) * 0.01).bfloat16()
inv, ids = tm._compact_ids(tokens)
scale_fn = torch.compile(tm._emb8_scale, backend="neuron", dynamic=False)
expand = torch.compile(tm._expand_rows, backend="neuron", dynamic=False)
gd, td = grad.to(dev), tokens.to(dev)
sc = scale_fn(gd)
full = tm.embedding_bwd8[2](td, gd, sc, 32768)
rows = tm.embedding_bwd8[2](inv.to(dev), gd, sc, tm.EMB_COMPACT_VOCAB)
dense = expand(rows, ids.to(dev), 32768)
torch.neuron.synchronize()
def bench(fn, n=10):
    fn(); torch.neuron.synchronize(); t = time.monotonic()
    for _ in range(n): fn()
    torch.neuron.synchronize(); return (time.monotonic() - t) / n * 1e3
t_full = bench(lambda: tm.embedding_bwd8[2](td, gd, sc, 32768))
invd, idsd = inv.to(dev), ids.to(dev)
t_compact = bench(lambda: expand(tm.embedding_bwd8[2](invd, gd, sc, tm.EMB_COMPACT_VOCAB), idsd, 32768))
f, d = full.cpu(), dense.cpu()
print(json.dumps({"max_abs_diff": float((f - d).abs().max()), "full_absmax": float(f.abs().max()),
                  "bitwise_equal": bool(torch.equal(f, d)), "full_ms": round(t_full, 3), "compact_plus_scatter_ms": round(t_compact, 3)}))
