"""119 v20 OLT device micro-benchmark (64 ranks, LNC2): time each piece of one update's table exchange at the
training shape (16 x 1024 positions per rank, 221,807 rows x 512 columns per rank, V = 32768), for several chunk
counts, each piece synchronized on its own and the whole forward+backward loop without per-piece syncs.
Usage (torchrun, run_probe's environment): olt_bench.py [chunks ...]"""
import os
import sys
import time

import torch
import torch.distributed as dist

dist.init_process_group("neuron")
dev = torch.device("neuron")
W, rank = dist.get_world_size(), dist.get_rank()
P, V, R = 16 * 1024, 32768, int(os.environ.get("OLT_BENCH_ROWS", "221807"))
cols = V // W
sync = torch.neuron.synchronize
table = torch.zeros((R, cols), dtype=torch.bfloat16, device=dev)
logits = torch.zeros((P, V), dtype=torch.bfloat16, device=dev)
g = torch.Generator().manual_seed(rank)
rows = torch.randint(0, R, (P,), generator=g, dtype=torch.int32).to(dev)
step = torch.full((), -1e-3, dtype=torch.bfloat16, device=dev)


def timed(fn, reps=8):
    fn()
    sync()
    fn()
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps * 1000


for C in [int(a) for a in sys.argv[1:]] or [16, 8]:
    n = P // C
    chunks = [rows[i * n:(i + 1) * n].clone() for i in range(C)]
    pos = [torch.arange(i * n, (i + 1) * n, dtype=torch.int32).to(dev) for i in range(C)]
    ids_all = torch.empty(W * n, dtype=torch.int32, device=dev)
    sent = torch.empty((W * n, cols), dtype=torch.bfloat16, device=dev)
    got = torch.empty_like(sent)
    part = torch.empty((n, V), dtype=torch.bfloat16, device=dev)
    res = {}
    res["all_gather ids"] = timed(lambda: dist.all_gather_into_tensor(ids_all, chunks[0]))
    res["index_select rows"] = timed(lambda: table.index_select(0, ids_all))
    res["all_to_all"] = timed(lambda: dist.all_to_all_single(got, sent))
    res["permute to [n,V]"] = timed(lambda: got.view(W, n, cols).permute(1, 0, 2).reshape(n, V).contiguous())
    res["logits index_add"] = timed(lambda: logits.index_add_(0, pos[0], part))
    res["grad index_select"] = timed(lambda: logits.index_select(0, pos[0]))
    res["grad permute back"] = timed(lambda: part.reshape(n, W, cols).permute(1, 0, 2).contiguous())
    res["table index_add"] = timed(lambda: table.index_add_(0, ids_all, got.mul(step)))

    def loop():
        for i in range(C):
            dist.all_gather_into_tensor(ids_all, chunks[i])
            s = table.index_select(0, ids_all)
            r = torch.empty_like(s)
            dist.all_to_all_single(r, s)
            logits.index_add_(0, pos[i], r.view(W, n, cols).permute(1, 0, 2).reshape(n, V))
        for i in range(C):
            gr = logits.index_select(0, pos[i]).reshape(n, W, cols).permute(1, 0, 2).contiguous().view(W * n, cols)
            r = torch.empty_like(gr)
            dist.all_to_all_single(r, gr)
            table.index_add_(0, ids_all, r.mul_(step))
    res["WHOLE fwd+bwd loop"] = timed(loop, reps=4)
    if rank == 0:
        print(f"chunks {C} (n={n}): " + " | ".join(f"{k} {v:.1f} ms" for k, v in res.items())
              + f" | per-update estimate {C} x pieces = "
              + f"{C * sum(v for k, v in res.items() if not k.startswith('WHOLE')):.0f} ms", flush=True)
dist.barrier()
dist.destroy_process_group()
