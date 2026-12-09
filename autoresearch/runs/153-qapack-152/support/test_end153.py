import importlib.util
import os
import sys
import copy
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"); os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import torch
spec = importlib.util.spec_from_file_location("t154", os.environ["SRC154"]); m = importlib.util.module_from_spec(spec)
sys.argv = ["x"]; sys.modules["t154"] = m; spec.loader.exec_module(m)
cls = getattr(m, os.environ["CLS154"])
# the f2 layout scaled down: count 55 chunks, world 64, gathered = last world*chunk bf16 slots of the fp32 live buffer
count, world, chunk = 55, 64, 96
def make(seed):
    g = torch.Generator().manual_seed(seed)
    live = torch.randn(count * chunk, generator=g)
    lb = live.view(torch.bfloat16)
    need = world * chunk
    gathered = lb[lb.numel() - need:]
    gathered.copy_(torch.randn(need, generator=g).to(torch.bfloat16))
    grads = torch.randn(world * chunk, generator=g)
    return dict(live=live, gathered=gathered, grads_buf=grads, count=count, chunk=chunk)
res = {}
for mode in ("clone", "scratch"):
    o = cls.__new__(cls); o._muon = make(7)
    want = o._muon["gathered"][:count * chunk].float().clone()
    m._LIVE150.clear(); m._LIVE150.update(stale=True, valid=True, alias152=True)
    sc = o.end_scratch153() if mode == "scratch" else None
    assert (sc is not None) == (mode == "scratch"), mode
    o.materialize_live150(scratch=sc)
    assert torch.equal(o._muon["live"], want), mode
    assert torch.equal(m._LIVE150["w_backup152"].float(), want), mode
    res[mode] = o._muon["live"].clone()
assert torch.equal(res["clone"], res["scratch"])
# overlap refusal: a gradient buffer that is the live buffer itself
o = cls.__new__(cls); d = make(3); d["grads_buf"] = d["live"]; o._muon = d
m._LIVE150.clear(); m._LIVE150.update(stale=True, valid=True, alias152=True)
assert o.end_scratch153() is None
# not aliased -> None (the 152a path keeps its own copy)
m._LIVE150["alias152"] = False; o._muon = make(5); assert o.end_scratch153() is None
print("end_scratch153 OK: scratch path == clone path bit for bit; overlap and non-alias cases refuse")
