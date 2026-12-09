"""119 v25 fp8 OLT kernels on one NeuronCore: compile each with full diagnostics, check against torch, time them.
Imports the kernels from a train.py (default the v25 candidate) without running training. Usage: olt_fp8_test.py [train.py]"""
import importlib.util
import os
import sys
import time
import traceback

import torch

SRC = sys.argv[1] if len(sys.argv) > 1 else "/mnt/frontier-data/autodata-analysis/taskmix/train_v25.py"
spec = importlib.util.spec_from_file_location("t25", SRC)
m = importlib.util.module_from_spec(spec)
sys.modules["t25"] = m
spec.loader.exec_module(m)
dev = torch.device("neuron")
F8 = torch.float8_e4m3fn
R, D, V, N, W = 221807, 512, 32768, 16384, 64
n = N // 8
M = W * n
g = torch.Generator().manual_seed(0)
sync = torch.neuron.synchronize


def timed(fn, reps=6):
    fn(); sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps * 1000


def run(name, fn):
    try:
        out = fn()
        print(f"{name}: OK {out}", flush=True)
    except Exception:  # noqa: BLE001
        print(f"{name}: FAILED\n{traceback.format_exc()[-3000:]}", flush=True)


table_c = (torch.randn(R + 128, D, generator=g) * 2).to(torch.bfloat16)
ids_c = torch.randint(0, R, (M,), generator=g, dtype=torch.int32)
table, ids = table_c.to(dev), ids_c.to(dev)
sbuf = torch.empty((M, D // 2), dtype=torch.bfloat16, device=dev)   # fp8 bytes


def t_gather():
    m.olt_gather_cast(sbuf, table, ids)
    sync()
    err = (sbuf.cpu().view(F8).float() - table_c[ids_c.long()].float()).abs().max().item()
    return f"max abs err {err:.3f} | {timed(lambda: m.olt_gather_cast(sbuf, table, ids)):.2f} ms"


run("olt_gather_cast", t_gather)
logits_c = (torch.randn(N, V, generator=g) * 2).to(torch.bfloat16)
logits = logits_c.to(dev)
pos = torch.arange(2 * n, 3 * n, dtype=torch.int32).to(dev)
got_c = (torch.randn(M, D, generator=g) * 2).to(F8)
got = got_c.view(torch.bfloat16).to(dev)


def t_add():
    m.olt_add_rows(logits, got, pos, True)
    sync()
    want = logits_c.float()
    want[2 * n:3 * n] += got_c.float().view(W, n, D).permute(1, 0, 2).reshape(n, V)
    err = (logits.cpu().float() - want).abs().max().item()
    return f"max abs err {err:.3f} | {timed(lambda: m.olt_add_rows(logits, got, pos, True)):.2f} ms"


run("olt_add_rows fp8", t_add)
grad_c = (torch.randn(N, V, generator=g) * 3e-5).to(torch.bfloat16)
grad = grad_c.to(dev)


def t_take():
    m.olt_take_rows(sbuf, grad, pos, m.OLT_FP8_GSCALE)
    sync()
    ref = (grad_c[2 * n:3 * n].float() * m.OLT_FP8_GSCALE).reshape(n, W, D).permute(1, 0, 2).reshape(M, D)
    rel = ((sbuf.cpu().view(F8).float() - ref).abs().max() / ref.abs().max()).item()
    return f"max rel err {rel:.4f} | {timed(lambda: m.olt_take_rows(sbuf, grad, pos, m.OLT_FP8_GSCALE)):.2f} ms"


run("olt_take_rows fp8", t_take)
tab = torch.zeros((R + 128, D), dtype=torch.bfloat16, device=dev)
coef = torch.tensor([-819.2 / m.OLT_FP8_GSCALE], dtype=torch.float32, device=dev)


def t_scatter():
    m.olt_scatter_rmw(tab, ids, sbuf, coef)
    sync()
    ref = torch.zeros(R + 128, D)
    ref.index_add_(0, ids_c.long(), sbuf.cpu().view(F8).float() * coef.cpu())
    rel = ((tab.cpu().float()[:R] - ref[:R]).abs().max() / ref.abs().max()).item()
    return f"max rel err {rel:.4f} | {timed(lambda: m.olt_scatter_rmw(tab, ids, sbuf, coef)):.2f} ms"


run("olt_scatter_rmw fp8", t_scatter)
