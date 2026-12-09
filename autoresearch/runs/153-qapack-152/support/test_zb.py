import importlib.util
import os
import sys
os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", NEURON_PLATFORM_TARGET_OVERRIDE="trn2")
import torch
import torch.nn.functional as F
def load(on):
    os.environ["R153_ZB_MASK"] = "1" if on else "0"
    spec = importlib.util.spec_from_file_location(f"t164_{on}", os.environ["SRC164"]); m = importlib.util.module_from_spec(spec)
    sys.modules[f"t164_{on}"] = m; sys.argv = ["x"]; spec.loader.exec_module(m); return m
off, on = load(False), load(True)
g = torch.Generator().manual_seed(0)
x = torch.randn(2, 5, 32768, generator=g)
x[..., 32759:] += 3.0   # give the special tokens real mass, like a model that predicts BOS
y = torch.randint(0, 32759, (2, 5), generator=g)
a = off._r153_zb(x.clone()); b = on._r153_zb(x.clone())
assert torch.equal(a, x), "off must be identity"
assert torch.equal(b[..., :32759], x[..., :32759]) and bool((b[..., 32759:] == -1e4).all()), "on must touch only ids 32759-32767"
la = F.cross_entropy(a.view(-1, 32768), y.view(-1)); lb = F.cross_entropy(b.view(-1, 32768), y.view(-1))
assert lb < la
print(f"zb mask OK: off identity; on masks exactly ids 32759-32767; CE on byte-carrying targets {la:.5f} -> {lb:.5f}")
