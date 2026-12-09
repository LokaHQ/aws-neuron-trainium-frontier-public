"""119 v26 in-place CE backward check on one NeuronCore: softcap_ce_bwd_ip (dlogits written over the logits) must equal
softcap_ce_bwd bitwise at the training shape [16384, 32768]. Usage: ce_inplace_test.py [train.py]"""
import importlib.util
import sys
import time

import torch

SRC = sys.argv[1] if len(sys.argv) > 1 else "/mnt/frontier-data/autodata-analysis/taskmix/train_v26.py"
spec = importlib.util.spec_from_file_location("t26", SRC)
m = importlib.util.module_from_spec(spec)
sys.modules["t26"] = m
spec.loader.exec_module(m)
dev = torch.device("neuron")
N, V = 16384, 32768
g = torch.Generator().manual_seed(0)
logits = (torch.randn(N, V, generator=g) * 3).to(torch.bfloat16).to(dev)
targets = torch.randint(0, V, (N,), generator=g, dtype=torch.int32).to(dev)
loss_rows, lse = m.softcap_ce_fwd[2](logits, targets, m.LOGIT_SOFTCAP, mode="tanh")
gscale = torch.full((1,), 1.0 / N, dtype=torch.float32, device=dev)
ref = m.softcap_ce_bwd[2](logits, targets, lse, gscale, m.LOGIT_SOFTCAP)
work = logits.clone()
m.softcap_ce_bwd_ip[2](work, targets, lse, gscale, m.LOGIT_SOFTCAP)
torch.neuron.synchronize()
a, b = ref.cpu(), work.cpu()
print("in-place == out-of-place bitwise:", torch.equal(a, b), "| max abs diff", (a.float() - b.float()).abs().max().item(), flush=True)
def timed(fn, reps=5):
    fn(); torch.neuron.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.neuron.synchronize(); return (time.perf_counter() - t) / reps * 1000
print(f"bwd {timed(lambda: m.softcap_ce_bwd[2](logits, targets, lse, gscale, m.LOGIT_SOFTCAP)):.2f} ms | bwd_ip "
      f"{timed(lambda: m.softcap_ce_bwd_ip[2](work, targets, lse, gscale, m.LOGIT_SOFTCAP)):.2f} ms", flush=True)
