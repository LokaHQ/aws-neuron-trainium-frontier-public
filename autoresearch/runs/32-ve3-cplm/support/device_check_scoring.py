"""Device check for the NKI scoring kernel cplm_mix_logp of 32-ve3-cplm (one LNC2 core, unscored).

Compares the fused kernel path of _cplm_log_probs with the eager reference path (scatter_add) on the
same inputs, and times both, at batch 1 and 4. Usage: python3 device_check_scoring.py <train.py>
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
T, V, C = 1024, 32768, 1024
tm.COMPUTE_DTYPE = torch.bfloat16
torch.manual_seed(0)
cfg = tm.GPTConfig(sequence_len=T, vocab_size=tm.TOKENIZER_VOCAB_SIZE, n_layer=2, n_head=8, n_embd=C,
                   use_bigram_hash=False, xsa_last_n=1, use_smear=True, value_embeds=1, cplm=True)
model = tm.GPT(cfg)
model.init_weights()
with torch.no_grad():
    model.copy_logit.normal_(0.0, 0.5)
    model.lm_head.weight.normal_(0.0, 0.02)
model = model.to(dev).eval()


def run(fn, reps=5):
    with torch.no_grad():
        r = fn()
        torch.neuron.synchronize()
        t = time.monotonic()
        for _ in range(reps):
            fn()
        torch.neuron.synchronize()
    return r, (time.monotonic() - t) / reps * 1e3


out = {}
for B in (1, 4):
    span = torch.randint(0, V, (B, 64))
    idx = torch.cat([span, torch.randint(0, V, (B, 448))] + [span] * 8, dim=1)[:, :T].to(dev)
    tgt = torch.roll(idx, -1, 1)[:, :-1].cpu()
    fast, t_fast = run(lambda: model(idx))
    tm._NKI_AVAILABLE = False
    ref, t_ref = run(lambda: model(idx), reps=2)
    tm._NKI_AVAILABLE = True
    fast, ref = fast.cpu().float(), ref.cpu().float()
    nll = lambda lp: float(-lp[:, :-1].gather(2, tgt[..., None]).mean())
    out[f"b{B}"] = {
        "ms_kernel_forward": round(t_fast, 2), "ms_eager_forward": round(t_ref, 2),
        "logp_max_abs": float((fast - ref).abs().max()),
        "prob_max_abs": float((fast.exp() - ref.exp()).abs().max()),
        "mass_dev": float((fast.exp().sum(-1) - 1).abs().max()),
        "nll_kernel": nll(fast), "nll_eager": nll(ref),
    }
print("SCORING", json.dumps(out))
