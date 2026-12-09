"""CPU fp32 cancellation of the VE-lambda gradients (devcheck-04 scalar analysis): dlam and cos(dW_v, W_v) per VE layer.

Run from the repository root: PYTHONPATH=$PWD python3 autoresearch/runs/41-width1536/support/lambda_cancellation.py
Same inputs as device_check_width.py (seed-1 tokens, batch 4, build(t, 5)). CPU only.
"""
import importlib.util
import sys
import torch
sys.path.insert(0, "autoresearch/runs/41-width1536/support")
spec = importlib.util.spec_from_file_location("dcw", "autoresearch/runs/41-width1536/support/device_check_width.py")
dcw = importlib.util.module_from_spec(spec); spec.loader.exec_module(dcw)
torch.set_num_threads(16)
gen = torch.Generator().manual_seed(1)
x = torch.randint(0, 32768, (4, 1024), generator=gen, dtype=torch.int32)
y = torch.randint(0, 32768, (4, 1024), generator=gen, dtype=torch.int32)
for name, path in (("control33", "autoresearch/runs/33-bigram-ve/train.py"), ("candidate41", "autoresearch/runs/41-width1536/train.py")):
    t = dcw.load(name, dcw.Path(path))
    m = dcw.build(t, 5); m.float().train()
    caps = {}
    for i, blk in enumerate(m.transformer.h):
        if blk.attn.ve_lambdas is None:
            continue
        def hook(mod, inp, out, i=i):
            caps[i] = out
        blk.attn.c_qkv.register_forward_hook(hook)
    m(x, y).backward()
    for i, blk in enumerate(m.transformer.h):
        if blk.attn.ve_lambdas is None:
            continue
        c = m.config.n_embd
        W = blk.attn.c_qkv.weight
        dWv, Wv = W.grad[2 * c:], W.data[2 * c:]
        cos0 = (dWv * Wv).sum().item() / (dWv.norm() * Wv.norm()).item()
        print(f"{name} layer {i:2d} dlam={blk.attn.ve_lambdas.grad.tolist()} cos(dWv,Wv)={cos0:+.5f}")
