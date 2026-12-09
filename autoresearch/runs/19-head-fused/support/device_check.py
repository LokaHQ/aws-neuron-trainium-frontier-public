"""On-device numeric check of head_ce_fwd_t and softcap_ce_bwd3(chunk=2048) vs CPU references (one LNC2 core)."""
import json
import sys
import torch
import torch_neuronx  # noqa: F401
import nki
import nki.isa as nisa
import nki.language as nl
ns = dict(nki=nki, nl=nl, nisa=nisa, _NKI_AVAILABLE=True, torch=torch)
for path in ("x_ceblock.py", "kv.py"):
    src = open(path).read()
    exec(compile(src if not src.startswith("    ") else "if True:\n" + src, path, "exec"), ns)
dev = torch.device("neuron")
g = torch.Generator().manual_seed(0)
N, C, V, cap = 4096, 1024, 32768, 10.0
x = torch.randn(N, C, generator=g); x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
xn = x.bfloat16(); w = (torch.randn(V, C, generator=g) * 0.08).bfloat16()
logits, lse = ns["head_ce_fwd_t"][2](xn.to(dev), w.t().contiguous().to(dev), cap)
logits, lse = logits.cpu(), lse.cpu()
z = xn.float() @ w.float().t()
c = cap * torch.tanh(z / cap); lse_ref = torch.logsumexp(c.double(), -1, keepdim=True)
out = {"fwd_logits_max_abs_err": float((logits.float() - z).abs().max()), "fwd_logits_absmax": float(z.abs().max()),
       "fwd_lse_max_abs_err": float((lse.double() - lse_ref).abs().max())}
tg = torch.randint(0, V, (N,), generator=g, dtype=torch.int32)
gs = torch.tensor([1.0 / N])
zb = z.bfloat16()
dz = ns["softcap_ce_bwd3"][2](zb.to(dev), tg.to(dev), lse_ref.float().to(dev), gs.to(dev), cap, chunk=2048).cpu().double()
zf = zb.double(); t = torch.tanh(zf / cap); p = torch.exp(cap * t - lse_ref)
oh = torch.zeros_like(p); oh[torch.arange(N), tg.long()] = 1
ref = (p - oh) * (1 - t * t) * gs.double()
dz_old = ns["softcap_ce_bwd"][2](zb.to(dev), tg.to(dev), lse_ref.float().to(dev), gs.to(dev), cap).cpu().double()
sc = float(ref.abs().max())
out.update(bwd3_max_rel=float((dz - ref).abs().max()) / sc, bwd_old_max_rel=float((dz_old - ref).abs().max()) / sc,
           bwd3_target_max_rel=float((dz[torch.arange(N), tg.long()] - ref[torch.arange(N), tg.long()]).abs().max()) / sc,
           bwd3_vs_old_max_rel=float((dz - dz_old).abs().max()) / sc)
print(json.dumps(out))
