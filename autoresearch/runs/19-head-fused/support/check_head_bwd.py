"""CPU check: 19's `_head_bwd` and `_head_loss` against autograd of the eager head + softcapped CE."""
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location("t19", Path(__file__).resolve().parents[1] / "train.py")
tm = importlib.util.module_from_spec(spec)
sys.modules["t19"] = tm
spec.loader.exec_module(tm)
torch.manual_seed(0)
N, C, V, cap = 256, 1024, 2048, tm.LOGIT_SOFTCAP
x = (torch.randn(2, N // 2, C) * 3).bfloat16().requires_grad_()
w = (torch.randn(V, C) * 0.05).requires_grad_()
tgt = torch.randint(0, V, (2, N // 2), dtype=torch.int32)
logits = F.linear(tm.norm(x), w.to(x.dtype))
c = cap * torch.tanh(logits.float() / cap)
loss = F.cross_entropy(c.reshape(-1, V), tgt.reshape(-1).long())
loss.backward()
# Same dz as autograd hands the GEMM, then the hand-written backward.
z = logits.detach().reshape(-1, V)
p = torch.softmax(cap * torch.tanh(z.float() / cap), -1)
onehot = F.one_hot(tgt.reshape(-1).long(), V).float()
dz = ((p - onehot) * (1 - torch.tanh(z.float() / cap) ** 2) / N).to(x.dtype)
dx, dw = tm._head_bwd(dz, x.detach(), w.detach())
lse = torch.logsumexp(cap * torch.tanh(z.float() / cap), -1, keepdim=True)
loss2 = tm._head_loss(z, lse, tgt.reshape(-1))
rel = lambda a, b: float((a.float() - b.float()).abs().max() / b.float().abs().max())
out = {"dx_rel": rel(dx, x.grad), "dw_rel": rel(dw, w.grad), "loss_abs": float((loss2 - loss).abs())}
out["passed"] = out["dx_rel"] < 2e-2 and out["dw_rel"] < 2e-2 and out["loss_abs"] < 1e-4
print(json.dumps(out))
sys.exit(0 if out["passed"] else 1)
