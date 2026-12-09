"""119 one-core timing of the LM-head + cross-entropy paths at the training shape (x [16, 1024, 1536] bf16,
W [32768, 1536], N=16384): (A) the fused path (head_ce_fwd -> head loss; softcap_ce_bwd3 -> head_bwd) vs (B) the OLT path
(head_ce_fwd raw logits, softcap_ce_fwd re-read, softcap_ce_bwd_ip in place, head_bwd). Usage: head_path_bench.py [train.py]"""
import importlib.util
import sys
import time

import torch

SRC = sys.argv[1] if len(sys.argv) > 1 else "/mnt/frontier-data/autodata-analysis/taskmix/train_v28.py"
spec = importlib.util.spec_from_file_location("t28", SRC)
m = importlib.util.module_from_spec(spec)
sys.modules["t28"] = m
spec.loader.exec_module(m)
dev = torch.device("neuron")
g = torch.Generator().manual_seed(0)
x = (torch.randn(16, 1024, 1536, generator=g)).to(torch.bfloat16).to(dev)
W = (torch.randn(32768, 1536, generator=g) * 0.02).to(torch.bfloat16).to(dev)
tg = torch.randint(0, 32768, (16384,), generator=g, dtype=torch.int32).to(dev)
cap = m.LOGIT_SOFTCAP
gs = torch.full((1,), 1.0 / 16384, dtype=torch.float32, device=dev)
prep = m._compiled("head_prep", m._head_prep)
hbwd = m._compiled("head_bwd", m._head_bwd)


def sync():
    torch.neuron.synchronize()


def timed(fn, reps=8):
    fn(); sync(); fn(); sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps * 1000


def fwd_only():
    xn, wT = prep(x, W)
    return m.head_ce_fwd[2](xn, wT, cap)


def fused_path():
    xn, wT = prep(x, W)
    logits, lse = m.head_ce_fwd[2](xn, wT, cap)
    dz = m.softcap_ce_bwd3[2](logits, tg, lse, gs, cap, chunk=2048)
    hbwd(dz, x, W)


def olt_path():
    xn, wT = prep(x, W)
    logits, _ = m.head_ce_fwd[2](xn, wT, cap)
    loss_rows, lse = m.softcap_ce_fwd[2](logits, tg, cap, mode="tanh")
    m.softcap_ce_bwd_ip[2](logits, tg, lse, gs, cap)
    hbwd(logits, x, W)


def ce_fwd_only():
    return m.softcap_ce_fwd[2](lg, tg, cap, mode="tanh")


lg, _ = fwd_only()
res = {"head_ce_fwd": timed(fwd_only), "softcap_ce_fwd alone": timed(ce_fwd_only),
       "A fused path fwd+bwd": timed(fused_path), "B OLT path fwd+bwd": timed(olt_path)}
for k, v in res.items():
    print(f"{k}: {v:.2f} ms", flush=True)
print(f"OLT path extra: {res['B OLT path fwd+bwd'] - res['A fused path fwd+bwd']:.2f} ms per update", flush=True)
