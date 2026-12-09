"""Time the eager scoring path of 32-ve3-cplm on one LNC2 core, piece by piece (unscored).

Usage: python3 profile_scoring.py <train.py> [batch]
"""
import importlib.util
import json
import sys
import time

import torch
import torch_neuronx  # noqa: F401

spec = importlib.util.spec_from_file_location("t32", sys.argv[1])
tm = importlib.util.module_from_spec(spec)
sys.modules["t32"] = tm
spec.loader.exec_module(tm)
dev = torch.device("neuron")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1
T, V, C = 1024, 32768, 1024
tm.COMPUTE_DTYPE = torch.bfloat16
torch.manual_seed(0)
cfg = tm.GPTConfig(sequence_len=T, vocab_size=tm.TOKENIZER_VOCAB_SIZE, n_layer=2, n_head=8, n_embd=C,
                   use_bigram_hash=False, xsa_last_n=1, use_smear=True, value_embeds=1, cplm=True)
model = tm.GPT(cfg)
model.init_weights()
model = model.to(dev).eval()
idx = torch.randint(0, V, (B, T)).to(dev)
xn = torch.randn(B, T, C).bfloat16().to(dev)
logits = (torch.randn(B, T, V) * 3).to(dev)


def timed(name, fn, reps=5):
    with torch.no_grad():
        fn()
        torch.neuron.synchronize()
        t = time.monotonic()
        for _ in range(reps):
            r = fn()
        torch.neuron.synchronize()
    out[name] = round((time.monotonic() - t) / reps * 1e3, 2)
    return r


out = {"batch": B}
timed("full_forward_cplm", lambda: model(idx))
model.config.cplm = False
timed("full_forward_no_cplm", lambda: model(idx))
model.config.cplm = True
attn, a_sink = timed("pointer", lambda: tm._cplm_pointer(xn, idx, model.copy_qk_bank, model.copy_k_sink, model.copy_qk_gain))
lse = timed("logsumexp", lambda: logits.logsumexp(dim=-1))
alpha = timed("gate", lambda: tm._cplm_gate(xn, model.copy_logit, lse))
p = timed("exp_p", lambda: torch.exp(logits - lse[..., None]))
timed("mul_", lambda: p.mul_((1.0 - alpha * (1.0 - a_sink))[..., None]))
src = idx[:, None, :].expand(B, T, T)
timed("scatter_add_", lambda: p.scatter_add_(2, src, attn * alpha[..., None]))
timed("add_log_", lambda: p.add_(1e-9).log_())
print("PROFILE", json.dumps(out))
