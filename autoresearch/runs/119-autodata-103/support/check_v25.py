"""119 v20 CPU checks of the output logit table (device-free; run under the guard): the row hash, the vocab-parallel
exchange at world 4 over gloo (forward rows against the dense table; the in-backward update against a dense SGD
reference), the export into one [R, V] table, the in-place training head of a small GPT at world 1 (unchanged loss and
head gradients with a zero table, the table update, the loss falling over steps), and its scoring forward.
Usage: check_v20.py [train_v20.py path]"""
import importlib.util
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SRC = sys.argv[1] if len(sys.argv) > 1 else "/mnt/frontier-data/autodata-analysis/taskmix/train_v25.py"
W, R, V, B, T = 4, 13, 64, 2, 12
STEP = 0.5


def load():
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]:
        del os.environ[k]
    spec = importlib.util.spec_from_file_location("t25", SRC)
    m = importlib.util.module_from_spec(spec)
    sys.modules["t25"] = m
    spec.loader.exec_module(m)
    return m


def data(rank):
    g = torch.Generator().manual_seed(1000 + rank)
    return torch.randint(0, 32768, (B, T), generator=g), torch.randn(B * T, V, generator=g)


def worker(rank, shm, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29631", HOSTMEM_SHM_ROOT=shm)
    dist.init_process_group("gloo", rank=rank, world_size=W)
    m = load()
    mults = (40503, 52517)
    full = torch.randn(R, V, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    cols = V // W
    m.OLT_CHUNKS = 4

    class Cfg0:
        olt_rows, olt_mults = R, mults
    tr0 = m.OLTrainer(Cfg0, V, torch.device("cpu"), B * T)
    tr0.weight[:R].copy_(full[:, rank * cols:(rank + 1) * cols])
    tr0.step.fill_(STEP)
    idx, c = data(rank)
    rows = m.olt_rows(idx, mults, R).reshape(-1)
    base = torch.zeros(B * T, V, requires_grad=True)
    logits = base * 1.0
    logits = tr0.add_bias(logits, idx)
    ok_fwd = torch.equal(logits, full[rows].float())
    (logits * c).sum().backward()
    ok_grad = torch.equal(base.grad, c)
    w = tr0.weight[:R]
    upd = torch.zeros(R, V)
    for r in range(W):
        idx_r, c_r = data(r)
        upd.index_add_(0, m.olt_rows(idx_r, mults, R).reshape(-1), c_r.to(torch.bfloat16).float())
    ref = full.float() - STEP * upd
    ok_bwd = ok_grad and torch.allclose(w.float(), ref[:, rank * cols:(rank + 1) * cols], rtol=2e-2, atol=5e-2)

    class Cfg:
        olt_rows, olt_mults = R, mults
    tr = m.OLTrainer(Cfg, V, torch.device("cpu"), B * T)
    tr.weight[:R].copy_(full[:, rank * cols:(rank + 1) * cols])
    table = tr.export()
    ok_exp = True if rank else torch.equal(table, full)
    dist.barrier()
    tr.close()
    tr.set_lrm(0.5)
    ok_lrm = abs(float(tr.step) - m.OLT_LR * 0.5 * B * T) < 1e-6
    m.OLT_FP8 = True
    tr8 = m.OLTrainer(Cfg0, V, torch.device("cpu"), B * T)
    tr8.weight[:R].copy_(full[:, rank * cols:(rank + 1) * cols])
    tr8.step.fill_(STEP / 1e-5)   # realistic step (~819 in training) so bf16 keeps the update
    tr8.coef8.fill_(-(STEP / 1e-5) / m.OLT_FP8_GSCALE)
    base8 = torch.zeros(B * T, V, requires_grad=True)
    lg8 = tr8.add_bias(base8 * 1.0, idx)
    rel_fwd = float((lg8 - full[rows].float()).abs().max() / full.float().abs().max())
    (lg8 * (c * 1e-5)).sum().backward()   # realistic logit-gradient magnitudes (<= ~6e-5)
    ref8 = full.float() - STEP * upd
    rel_bwd = float((tr8.weight[:R].float() - ref8[:, rank * cols:(rank + 1) * cols]).abs().max()
                    / (STEP * upd[:, rank * cols:(rank + 1) * cols].abs().max()))
    m.OLT_FP8 = False
    results[rank] = (ok_fwd, ok_bwd, ok_exp, ok_lrm, rel_fwd, rel_bwd)
    dist.destroy_process_group()


def main():
    m = load()
    idx = torch.randint(0, 32768, (3, 9), generator=torch.Generator().manual_seed(3))
    mults, rows = (40503, 52517, 29129), 221807
    got = m.olt_rows(idx, mults, rows)
    ref = [[sum(mu * (int(idx[b, p - j]) if p - j >= 0 else 0) for j, mu in enumerate(mults)) % rows
            for p in range(9)] for b in range(3)]
    print("olt_rows matches reference:", got.tolist() == ref, "| int32:", got.dtype == torch.int32,
          "| max product < 2**31:", 61403 * 32767 < 2 ** 31)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as shm:
        results = mp.Manager().dict()
        mp.spawn(worker, args=(shm, results), nprocs=W, join=True)
        print("world 4 add_bias (pipelined function, one id all-gather, 4 chunks) == dense rows:", all(results[r][0] for r in range(W)))
        print("world 4 head gradient unchanged + in-backward update == dense SGD reference:", all(results[r][1] for r in range(W)))
        print("export assembles the [R, V] table:", results[0][2], "| shm file removed:", not os.listdir(shm))
        print("set_lrm scales the step:", all(results[r][3] for r in range(W)))
        print("FP8 exchange: max rel error forward %.4f, update %.4f" % (max(results[r][4] for r in range(W)),
                                                                    max(results[r][5] for r in range(W))))

    # training head at world 1: in-place add, gradients, table update, learning
    cfg = m.GPTConfig(sequence_len=16, vocab_size=32768, n_layer=2, n_head=2, n_embd=128, olt_rows=R,
                      olt_mults=(40503, 52517))
    m.OLT_EXTERNAL = True
    model = m.GPT(cfg)
    model.init_weights()
    print("training GPT holds no olt:", model.olt is None)
    x = torch.randint(0, 32768, (2, 16), generator=torch.Generator().manual_seed(5))
    y = torch.randint(0, 32768, (2, 16), generator=torch.Generator().manual_seed(6))
    m._OLT_TRAIN = None
    base = model(x, y)
    base.backward()
    gh = model.lm_head.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    tr = m.OLTrainer(cfg, model.lm_head.weight.shape[0], torch.device("cpu"), 2 * 16)
    m._OLT_TRAIN = tr
    l0 = model(x, y)
    l0.backward()
    print("zero table: same loss", abs(l0.item() - base.item()) < 1e-5, "| same head gradient",
          torch.allclose(model.lm_head.weight.grad, gh, atol=1e-6))
    w1 = tr.weight[:R].float().clone()
    rows = m.olt_rows(x, cfg.olt_mults, R).reshape(-1)
    print("table moved only on the used rows:", bool((w1.abs().sum(1) > 0)[rows].all()),
          int((w1.abs().sum(1) > 0).sum()), "of", R, "rows")
    tgt = y.reshape(-1)
    print("target logits went up:", bool((w1[rows, tgt] > 0).all()))
    losses = [l0.item()]
    for _ in range(20):
        model.zero_grad(set_to_none=True)
        loss = model(x, y)
        loss.backward()
        losses.append(loss.item())
    print("20 table steps lower the loss:", round(losses[0], 3), "->", round(losses[-1], 3))

    # scoring forward of a small GPT with the table (host-resident)
    m.OLT_EXTERNAL = False
    m._OLT_TRAIN = None
    model = m.GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        model.olt.weight.copy_(torch.randn(R, model.olt.weight.shape[1]).to(torch.bfloat16))
    model.eval()
    with torch.no_grad():
        out = model(x)
        keep, model.olt = model.olt, None
        base = model(x)
        model.olt = keep
        raw = m.LOGIT_SOFTCAP * torch.atanh((base / m.LOGIT_SOFTCAP).clamp(-0.999999, 0.999999))
        rows = m.olt_rows(x, cfg.olt_mults, R)
        expect = m.LOGIT_SOFTCAP * torch.tanh((raw + keep.weight[rows].float()[..., :32768]) / m.LOGIT_SOFTCAP)
    print("scoring forward == softcap(logits + table rows):", torch.allclose(out, expect, atol=2e-2),
          "| shape", tuple(out.shape), "| state_dict olt.weight", tuple(model.state_dict()["olt.weight"].shape))


if __name__ == "__main__":
    main()
