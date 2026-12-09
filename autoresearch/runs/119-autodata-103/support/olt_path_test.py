"""119 OLT full-path device test (64 ranks): OLTrainer.add_bias forward + backward through the NKI kernels with the
bf16 exchange and with the fp8 exchange (R119_OLT_FP8), on the same inputs; compares the logits and the table update
of fp8 against bf16 (the bf16 path reproduces v22's training losses). Usage: torchrun ... olt_path_test.py [train.py]"""
import importlib.util
import os
import sys

import torch
import torch.distributed as dist

SRC = sys.argv[1] if len(sys.argv) > 1 else "/mnt/frontier-data/autodata-analysis/taskmix/train_v25.py"
CHUNKS = int(os.environ.get("OLT_TEST_CHUNKS", "16"))


def main():
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]:
        del os.environ[k]
    spec = importlib.util.spec_from_file_location("t25", SRC)
    m = importlib.util.module_from_spec(spec)
    sys.modules["t25"] = m
    spec.loader.exec_module(m)
    dist.init_process_group("neuron")
    dev = torch.device("neuron")
    W, rank = dist.get_world_size(), dist.get_rank()
    m.OLT_CHUNKS = CHUNKS
    R, V, B, T = 221807, 32768, 16, 1024

    class Cfg:
        olt_rows, olt_mults = R, (40503, 52517)
    g = torch.Generator().manual_seed(1000 + rank)
    idx = torch.randint(0, 32768, (B, T), generator=g, dtype=torch.int32).to(dev)
    w0 = (torch.randn(R + 128, V // W, generator=g) * 0.5).to(torch.bfloat16)
    base_c = (torch.randn(B * T, V, generator=g)).to(torch.bfloat16)
    cg_c = (torch.randn(B * T, V, generator=g) * 2e-5).to(torch.bfloat16)
    out = {}
    for name, fp8 in (("bf16", False), ("fp8", True)):
        m.OLT_FP8 = fp8
        tr = m.OLTrainer(Cfg, V, dev, B * T)
        tr.weight.copy_(w0.to(dev))
        tr.step.fill_(819.2)
        tr.coef8.fill_(-819.2 / m.OLT_FP8_GSCALE)
        base = base_c.to(dev).requires_grad_(True)
        logits = base * 1.0
        logits = tr.add_bias(logits, idx)
        cg = cg_c.to(dev)
        (logits.float() * cg.float()).sum().backward()
        torch.neuron.synchronize()
        out[name] = (logits.detach().cpu().float(), (tr.weight.cpu().float() - w0.float())[:R], base.grad.cpu().float())
        del tr, logits, base
    lb, ub, gb = out["bf16"]
    lf, uf, gf = out["fp8"]
    res = torch.tensor([
        (lf - lb).abs().max().item(), (lb - base_c.float()).abs().max().item(),
        (uf - ub).abs().max().item(), ub.abs().max().item(), (gf - gb).abs().max().item(),
        float(torch.isfinite(uf).all()), float(torch.isfinite(lf).all())])
    allr = [torch.zeros_like(res) for _ in range(W)]
    dist.all_gather_object(allr, res) if False else None
    if rank in (0, 1, 63):
        print(f"rank {rank}: logits |fp8-bf16| max {res[0]:.4f} (bias max {res[1]:.3f}) | update |fp8-bf16| max {res[2]:.3e} "
              f"(update max {res[3]:.3e}) | head grad diff {res[4]:.2e} | finite update {bool(res[5])} logits {bool(res[6])}",
              flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
