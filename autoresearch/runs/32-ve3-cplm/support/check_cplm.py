"""CPU checks for the CPLM copy head of 32-ve3-cplm (no Neuron device, NKI kernel or compiled island).

Run from the repository root: PYTHONPATH=. python3 autoresearch/runs/32-ve3-cplm/support/check_cplm.py
Writes artifacts/cplm-cpu-checks.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t32", RUN / "train.py")
tm = importlib.util.module_from_spec(spec)
sys.modules["t32"] = tm
spec.loader.exec_module(tm)
tm.COMPUTE_DTYPE = torch.float32   # CPU reference precision
torch.manual_seed(0)
results = {}

# A small model on the real vocabulary; repeated token spans make copying matter.
cfg = tm.GPTConfig(sequence_len=64, vocab_size=tm.TOKENIZER_VOCAB_SIZE, n_layer=4, n_head=2, n_embd=256,
                   use_bigram_hash=False, xsa_last_n=1, use_smear=True, value_embeds=1, cplm=True)
model = tm.GPT(cfg).float()
model.init_weights()
with torch.no_grad():                       # move the copy head away from its near-closed start
    model.copy_logit.normal_(0.0, 0.5)
    model.lm_head.weight.normal_(0.0, 0.02)
span = torch.randint(0, 32768, (2, 16))
idx = torch.cat([span, torch.randint(0, 32768, (2, 16)), span, span[:, :16]], dim=1)[:, :64]
targets = torch.roll(idx, -1, dims=1)
targets[:, -1] = idx[:, 0]

# capture the normed final hidden state entering lm_head
captured = {}
model.lm_head.register_forward_hook(lambda m, inp, out: captured.update(xn=inp[0]))
logp = model(idx)                                            # scoring path: log p over the vocabulary
xn = captured["xn"]
eval_loss = F.cross_entropy(logp.reshape(-1, logp.size(-1)), targets.reshape(-1))

# A. training-path formula from (lse, softcapped target logit) equals the scoring-path loss
raw = model.lm_head(xn).float()
s = tm.LOGIT_SOFTCAP * torch.tanh(raw / tm.LOGIT_SOFTCAP)
lse = s.logsumexp(-1).reshape(-1)
s_t = s.reshape(-1, s.size(-1)).gather(1, targets.reshape(-1, 1)).reshape(-1)
train_loss = tm._cplm_loss(xn, lse, s_t, idx, targets, model.copy_qk_bank, model.copy_k_sink,
                           model.copy_qk_gain, model.copy_logit)
results["train_vs_eval_loss_abs"] = abs(float(train_loss) - float(eval_loss))
results["lm_only_loss"] = float(F.cross_entropy(s.reshape(-1, s.size(-1)), targets.reshape(-1)))
results["mixture_loss"] = float(eval_loss)

# B. per-row coefficients: d loss / d z = (a * softmax(s) + b * onehot) * (1 - t^2), a = dL/dlse, b = dL/ds_t
z = (torch.randn(6, 50, dtype=torch.float64) * 8).requires_grad_()
y = torch.randint(0, 50, (6,))
sc = 10.0 * torch.tanh(z / 10.0)
L, st = sc.logsumexp(-1), sc.gather(1, y[:, None])[:, 0]
w = torch.rand(6, dtype=torch.float64)
f = (-(torch.log(torch.exp(st - L) * (1 - w) + w * 0.3))).sum()
gz, = torch.autograd.grad(f, z, retain_graph=True)
ga, gb = torch.autograd.grad(f, (L, st))
t = torch.tanh(z / 10.0)
formula = (ga[:, None] * torch.softmax(sc, -1) + gb[:, None] * F.one_hot(y, 50)) * (1 - t * t)
results["ab_formula_max_abs"] = float((formula - gz).abs().max())

# C. the mixture is a distribution over the vocabulary (up to the 1e-9 floor per token)
mass = logp.exp().sum(-1)
results["mass_max_dev"] = float((mass - 1).abs().max())

# D. causality: changing later tokens leaves earlier predictions unchanged
idx2 = idx.clone()
idx2[:, 40:] = torch.randint(0, 32768, (2, 24))
logp2 = model(idx2)
results["causal_max_abs"] = float((logp2[:, :40] - logp[:, :40]).abs().max())

# E. batch independence: a row alone equals the same row in the batch
logp_row = model(idx[1:2])
results["batch_independence_max_abs"] = float((logp_row[0] - logp[1]).abs().max())

# F. gradients reach every copy-head parameter through the scoring path
eval_loss.backward()
results["copy_grad_norms"] = {n: float(getattr(model, n).grad.norm())
                              for n in ("copy_qk_bank", "copy_k_sink", "copy_qk_gain", "copy_logit")}

results["passed"] = (results["train_vs_eval_loss_abs"] < 1e-4 and results["ab_formula_max_abs"] < 1e-10
                     and results["mass_max_dev"] < 1e-4 and results["causal_max_abs"] == 0.0
                     and results["batch_independence_max_abs"] < 1e-5
                     and all(v > 0 for v in results["copy_grad_norms"].values()))
(RUN / "artifacts/cplm-cpu-checks.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
