import importlib.util
import json
import sys
import time
import torch
import torch_neuronx  # noqa: F401
spec = importlib.util.spec_from_file_location("t20", sys.argv[1])
tm = importlib.util.module_from_spec(spec); sys.modules["t20"] = tm; spec.loader.exec_module(tm)
sys.path.insert(0, "."); import pjmod
dev = torch.device("neuron"); g = torch.Generator().manual_seed(0)
y = torch.randn(16, 8, 1024, 128, generator=g).bfloat16()
w = (torch.randn(1024, 1024, generator=g) * 0.03)
dy = (torch.randn(16384, 1024, generator=g) * 1e-2).bfloat16()
wb = w.bfloat16()
yd, wd, dyd = y.to(dev), wb.to(dev), dy.to(dev)
merged = tm.merge_fwd_pm[2](yd).cpu().reshape(16384, 1024).float()          # production merge
dmerged = (dy.float() @ wb.float()).bfloat16()
dy_pm_ref = tm.merge_bwd_pm[2](dmerged.reshape(16, 1024, 1024).to(dev)).cpu()   # production un-merge
dw_ref = (dy.float().t() @ merged).bfloat16().float()
fwd_ref = (merged @ wb.float().t()).bfloat16().float()
dpm, dw = pjmod.proj_pm_bwd[2](dyd, yd, wd)
out_f = pjmod.proj_pm_fwd[2](yd, wd).cpu().float()
dpm, dw = dpm.cpu().float(), dw.cpu()
rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
print("DEVCHECK", json.dumps({"fwd_rel": rel(out_f, fwd_ref), "dy_pm_rel": rel(dpm, dy_pm_ref.float()), "dw_rel": rel(dw, dw_ref)}))
