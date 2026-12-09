"""Single-core device timing of one training forward+backward of the full model (no collectives, no optimizer).

Usage (repository root, native venv, LNC2 env, one visible core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/61-depth-grow-fast/support/bench_step.py SOURCE OUT.json [VARIANT ...]
Unscored timing of the per-rank compute that dominates a 64-rank update. Variants monkeypatch the loaded source
only inside this process: they measure candidate repairs before any source change.
  base        source as given, growth inactive (19 blocks)
  grown       growth active (22 blocks)
  noattnckpt  attention/mix replay disabled (activations retained)
  fp8off/fp8on  61's FP8 SwiGLU down-projection + fused backward off/on (19 blocks)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch_neuronx  # noqa: F401

source, out_path, variants = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or ["base"]
spec = importlib.util.spec_from_file_location("cand", source)
t = importlib.util.module_from_spec(spec)
sys.modules["cand"] = t
spec.loader.exec_module(t)
dev = torch.device("neuron")
t.COMPUTE_DTYPE = torch.bfloat16
t.HOSTMEM_EXTERNAL = True
B, T = t.DEVICE_BATCH_SIZE, t.SEQ_LEN


def timed(fn, warm=3, iters=8):
    ts = []
    for i in range(warm + iters):
        s = time.perf_counter()
        fn()
        t.synchronize(dev)
        if i >= warm:
            ts.append(time.perf_counter() - s)
    ts.sort()
    return round(1000 * ts[len(ts) // 2], 2), [round(1000 * v, 2) for v in ts]


def build(grown):
    torch.manual_seed(42)
    config = t.build_config()
    if hasattr(config, "growth_active"):
        config.growth_active = grown
    model = t.GPT(config)
    model.init_weights()
    with torch.no_grad():   # zero-init branches would make the timed work unrepresentative of training
        for p in model.parameters():
            if p.dim() == 2 and p.abs().max() == 0 and p.numel() < 1e8:
                p.normal_(0, 0.01)
    model.to(dev)
    t.install_compiled_islands(model)
    return model


g = torch.Generator().manual_seed(1)
x = torch.randint(0, 32768, (B, T), generator=g, dtype=torch.int32).to(dev)
y = torch.randint(0, 32768, (B, T), generator=g, dtype=torch.int32).to(dev)
results = {"source": str(source), "batch": [B, T]}
for variant in variants:
    if variant in ("fp8off", "fp8on"):
        t.SWIGLU_OUT_FP8 = t.SWIGLU_BWD_FUSED = variant == "fp8on"
    if variant == "noattnckpt":
        t.recompute_mixed_attention = t._mixed_attention
        t.recompute_attention = lambda attn, h, cos, sin, ve: attn(h, cos, sin, ve)
    model = build(grown=(variant == "grown"))
    heads = model.config.hostmem_heads * model.config.hostmem_dim

    def step():
        mem = {} if not heads else {"mem": torch.zeros((B, T, heads), dtype=torch.bfloat16, device=dev,
                                                       requires_grad=True)}
        model.zero_grad(set_to_none=True)
        t._FP8_PREP_CACHE.clear()
        model.fp8_stale = True
        loss = model(x, y, **mem)
        loss.backward()

    s = time.perf_counter()
    step()
    t.synchronize(dev)
    first = time.perf_counter() - s
    torch.neuron.reset_peak_memory_stats() if hasattr(torch.neuron, "reset_peak_memory_stats") else None
    med, all_ms = timed(step)
    results[variant] = {"first_call_s": round(first, 1), "median_ms": med, "ms": all_ms,
                        "peak_allocated_gb": round(torch.neuron.max_memory_allocated() / 1e9, 3),
                        "blocks": len(model.application_indices()) if hasattr(model, "application_indices")
                        else len(model.blocks)}
    print(variant, results[variant], flush=True)
    del model
    out_path.write_text(json.dumps(results, indent=2) + "\n")
