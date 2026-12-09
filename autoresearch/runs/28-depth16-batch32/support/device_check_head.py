"""Device check: fused head backward vs production softcap_ce_bwd3 + XLA head backward (one core)."""
import importlib.util
import json
import sys
import time
import torch
import torch_neuronx  # noqa: F401
spec = importlib.util.spec_from_file_location("t24", sys.argv[1])
tm = importlib.util.module_from_spec(spec); sys.modules["t24"] = tm; spec.loader.exec_module(tm)
dev = torch.device("neuron"); g = torch.Generator().manual_seed(0)
N, C, V = 16384, 1024, 32768
x = torch.randn(N, C, generator=g).bfloat16()
w = torch.randn(V, C, generator=g) * 0.05
t32 = torch.randint(0, V, (N,), generator=g, dtype=torch.int32)
xd, wd, td = x.to(dev), w.to(dev), t32.to(dev)
xn, wT, wb = tm._compiled("head_prep2", tm._head_prep2)(xd, wd)
logits, lse = tm.head_ce_fwd[2](xn, wT, tm.LOGIT_SOFTCAP)
gscale = torch.full((1,), 1.0 / N, dtype=torch.float32).to(dev)


def old():
    dz = tm.softcap_ce_bwd3[2](logits, td, lse, gscale, tm.LOGIT_SOFTCAP, chunk=2048)
    return (dz,) + tm._compiled("head_bwd", tm._head_bwd)(dz, xd, wd)


def new():
    dz, dxn, delta = tm.head_ce_bwd_dx[2](logits, td, lse, gscale, wb, tm.LOGIT_SOFTCAP)
    return (dz,) + tm._compiled("head_bwd2", tm._head_bwd2)(dz, dxn, delta, td, xd, wb)


def timed(fn, reps=10):
    for _ in range(3):
        fn()
    torch.neuron.synchronize()
    t = time.monotonic()
    for _ in range(reps):
        fn()
    torch.neuron.synchronize()
    return (time.monotonic() - t) / reps * 1e3


dz_o, dx_o, dw_o = (a.cpu() for a in old())
dz_n, dx_n, dw_n = (a.cpu() for a in new())
# fp32 reference for the input gradient on row slices from both programs' halves
rows = torch.cat([torch.arange(0, 512), torch.arange(N // 2, N // 2 + 512)])
xf = x[rows].float()
r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + torch.finfo(torch.bfloat16).eps)
dxn_ref = dz_o[rows].float() @ w.bfloat16().float()
y = xf * r
dx_ref = r * (dxn_ref - y * (dxn_ref * y).mean(-1, keepdim=True))
rel = lambda a, b: float((a.float() - b.float()).abs().max() / b.float().abs().max())
print("DEVCHECK", json.dumps({
    "dz_bitwise": bool(torch.equal(dz_o, dz_n)),
    "dx_new_vs_fp32ref": rel(dx_n[rows], dx_ref), "dx_old_vs_fp32ref": rel(dx_o[rows], dx_ref),
    "dx_new_vs_old": rel(dx_n, dx_o), "dw_new_vs_old": rel(dw_n, dw_o),
    "old_ms": round(timed(old), 2), "new_ms": round(timed(new), 2)}))
