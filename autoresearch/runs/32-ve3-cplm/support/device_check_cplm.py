"""Device checks for 32-ve3-cplm on one LNC2 core (unscored, no training).

1. softcap_ce_bwd_ab against an fp32 reference (a * softmax + b * onehot) * (1 - t^2), and against
   the production softcap_ce_bwd3 at a = g, b = -g.
2. The scoring path (eager forward, copy mixture over the full vocabulary) on Neuron against CPU,
   with the same weights, for a 2-block model at the evaluation length.
Usage: python3 device_check_cplm.py <train.py>
"""
import importlib.util
import json
import sys

import torch
import torch_neuronx  # noqa: F401

spec = importlib.util.spec_from_file_location("t32", sys.argv[1])
tm = importlib.util.module_from_spec(spec)
sys.modules["t32"] = tm
spec.loader.exec_module(tm)
dev = torch.device("neuron")
g = torch.Generator().manual_seed(0)
out = {}

# 1. kernel
N, V = 4096, 32768
logits = (torch.randn(N, V, generator=g) * 4).bfloat16()
t32 = torch.randint(0, V, (N,), generator=g, dtype=torch.int32)
s = tm.LOGIT_SOFTCAP * torch.tanh(logits.float() / tm.LOGIT_SOFTCAP)
lse = s.logsumexp(-1, keepdim=True)
a = torch.rand(N, generator=g) / N
b = -torch.rand(N, generator=g) / N
ref = (a[:, None] * torch.softmax(s, -1)) * (1 - torch.tanh(logits.float() / tm.LOGIT_SOFTCAP) ** 2)
ref[torch.arange(N), t32.long()] += b * (1 - torch.tanh(logits.float()[torch.arange(N), t32.long()] / tm.LOGIT_SOFTCAP) ** 2)
ld, td, lsed = logits.to(dev), t32.to(dev), lse.to(dev)
dz = tm.softcap_ce_bwd_ab[2](ld, td, lsed, a.to(dev), b.to(dev), tm.LOGIT_SOFTCAP, chunk=2048).cpu().float()
err = (dz - ref).abs()
out["ab_vs_fp32_max_abs"] = float(err.max())
out["ab_vs_fp32_max_rel_of_max"] = float(err.max() / ref.abs().max())
gs = torch.full((1,), 1.0 / N)
d3 = tm.softcap_ce_bwd3[2](ld, td, lsed, gs.to(dev), tm.LOGIT_SOFTCAP, chunk=2048).cpu().float()
dab = tm.softcap_ce_bwd_ab[2](ld, td, lsed, torch.full((N,), 1.0 / N).to(dev), torch.full((N,), -1.0 / N).to(dev),
                              tm.LOGIT_SOFTCAP, chunk=2048).cpu().float()
mask = torch.ones_like(d3, dtype=torch.bool)
mask[torch.arange(N), t32.long()] = False
out["ab_vs_bwd3_dense_bitwise"] = bool(torch.equal(dab[mask], d3[mask]))
out["ab_vs_bwd3_target_max_abs"] = float((dab[~mask] - d3[~mask]).abs().max())
out["ab_vs_bwd3_target_max_ulp_rel"] = float(((dab[~mask] - d3[~mask]).abs() / d3[~mask].abs().clamp_min(1e-30)).max())

# 2. scoring path, device vs CPU
cfg = tm.GPTConfig(sequence_len=1024, vocab_size=tm.TOKENIZER_VOCAB_SIZE, n_layer=2, n_head=8, n_embd=1024,
                   use_bigram_hash=False, xsa_last_n=1, use_smear=True, value_embeds=1, cplm=True)
torch.manual_seed(0)
model = tm.GPT(cfg)
model.init_weights()
with torch.no_grad():
    model.copy_logit.normal_(0.0, 0.5)
    model.lm_head.weight.normal_(0.0, 0.02)
span = torch.randint(0, 32768, (1, 64), generator=g)
idx = torch.cat([span, torch.randint(0, 32768, (1, 448), generator=g)] + [span] * 8, dim=1)[:, :1024]
tm.COMPUTE_DTYPE = torch.bfloat16
with torch.no_grad():
    cpu = model(idx).float()
    md = model.to(dev).eval()
    devlp = md(idx.to(dev)).cpu().float()
diff = (devlp - cpu).abs()
p_cpu, p_dev = cpu.exp(), devlp.exp()
out["eval_logp_max_abs"] = float(diff.max())
out["eval_prob_max_abs"] = float((p_dev - p_cpu).abs().max())
out["eval_mass_dev"] = float((p_dev.sum(-1) - 1).abs().max())
tgt = torch.roll(idx, -1, 1)[0, :-1]
out["eval_nll_cpu"] = float(-cpu[0, torch.arange(1023), tgt].mean())
out["eval_nll_dev"] = float(-devlp[0, torch.arange(1023), tgt].mean())
print("DEVCHECK", json.dumps(out))
