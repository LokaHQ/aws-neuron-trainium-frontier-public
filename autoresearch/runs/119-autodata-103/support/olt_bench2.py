"""119 OLT device micro-benchmark 2 (64 ranks): candidate replacements for the table's scatter-add (index_add_ of
W*n rows x 512 with duplicate ids: 28 ms per 16-chunk in olt_bench.py) and larger all-to-alls.
  A index_add_ (reference)                 B index_add_ on sorted ids
  C index_put_ unique rows (no accumulate) D dedupe by sort + cumsum segment sums + gather/add + index_put_ (one graph)
Each timed alone after warmup; D is checked against A on one rank. Usage: olt_bench2.py"""
import time

import torch
import torch.distributed as dist

dist.init_process_group("neuron")
dev = torch.device("neuron")
W, rank = dist.get_world_size(), dist.get_rank()
R, cols, V, P = 221807, 512, 32768, 16 * 1024
sync = torch.neuron.synchronize


def timed(fn, reps=6):
    fn(); sync(); fn(); sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps * 1000


def dedupe_update(table, ids, rows):
    """table[R + 1, cols] (last row = dummy): table[ids] += rows summed per id, without an accumulating scatter."""
    n = ids.shape[0]
    order = torch.argsort(ids)
    ids_s = ids[order]
    g_s = rows[order].float()
    first = torch.ones_like(ids_s, dtype=torch.bool)
    first[1:] = ids_s[1:] != ids_s[:-1]
    last = torch.ones_like(first)
    last[:-1] = first[1:]
    cs = torch.cumsum(g_s, dim=0)
    pos = torch.arange(n, device=ids.device, dtype=torch.int32)
    seg = torch.cumsum(first.to(torch.int32), dim=0) - 1
    start = torch.zeros(n + 1, dtype=torch.int32, device=ids.device)
    start.index_put_((torch.where(first, seg, n),), pos)            # unique writes (+ dummy slot n)
    st = start[seg]
    before = torch.where((st > 0).unsqueeze(1), cs[(st - 1).clamp(min=0)], torch.zeros_like(cs))
    seg_sum = cs - before
    tgt = torch.where(last, ids_s, R)                                 # non-last rows go to the dummy row R
    new = table[tgt].float() + seg_sum
    table.index_put_((tgt,), new.to(table.dtype))


res = {}
for n in (65536, 131072):            # one 16-chunk / one 8-chunk of W * n_local positions
    g = torch.Generator().manual_seed(rank)
    ids = (torch.randint(0, 4000, (n,), generator=g) ** 1.6 % R).to(torch.int32).to(dev)   # skewed, many duplicates
    rows = (torch.randn(n, cols, generator=g) * 1e-3).to(torch.bfloat16).to(dev)
    table = torch.zeros((R + 1, cols), dtype=torch.bfloat16, device=dev)
    ids_sorted = torch.sort(ids).values
    uniq = torch.randperm(R, generator=g)[:min(n, R)].to(torch.int32).to(dev)
    res[f"n={n} A index_add"] = timed(lambda: table.index_add_(0, ids, rows))
    res[f"n={n} B index_add sorted"] = timed(lambda: table.index_add_(0, ids_sorted, rows))
    res[f"n={n} C index_put unique"] = timed(lambda: table.index_put_((uniq,), rows[:uniq.numel()]))
    fn = torch.compile(dedupe_update, backend="neuron", dynamic=False)
    try:
        res[f"n={n} D dedupe compiled"] = timed(lambda: fn(table, ids, rows))
    except Exception as e:  # noqa: BLE001
        res[f"n={n} D dedupe compiled"] = float("nan")
        if rank == 0:
            print("D compiled failed:", repr(e)[:300], flush=True)
        try:
            res[f"n={n} D dedupe eager"] = timed(lambda: dedupe_update(table, ids, rows))
        except Exception as e2:  # noqa: BLE001
            if rank == 0:
                print("D eager failed:", repr(e2)[:300], flush=True)
    if n == 65536:
        a = torch.zeros((R + 1, cols), dtype=torch.bfloat16, device=dev)
        a.index_add_(0, ids, rows)
        b = torch.zeros((R + 1, cols), dtype=torch.bfloat16, device=dev)
        try:
            dedupe_update(b, ids, rows)
            err = float((a[:R].float() - b[:R].float()).abs().max())
        except Exception:  # noqa: BLE001
            err = float("nan")
        res["D vs A max abs diff"] = err
for nbytes_rows in (131072, 262144):  # all-to-all of 128 MB and 256 MB per rank
    s = torch.empty((nbytes_rows, cols), dtype=torch.bfloat16, device=dev)
    r = torch.empty_like(s)
    res[f"all_to_all {nbytes_rows * cols * 2 >> 20} MB"] = timed(lambda: dist.all_to_all_single(r, s), reps=4)
if rank == 0:
    for k, v in res.items():
        print(f"{k}: {v:.3f}" + (" ms" if "diff" not in k else ""), flush=True)
dist.barrier()
dist.destroy_process_group()
