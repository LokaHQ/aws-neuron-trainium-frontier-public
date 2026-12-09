"""xolt2 device test (2 ranks, a few minutes): the XOLT v2 update path that is new on the device, at real per-rank shapes.
The three functions are exec'd from the build named by $XB_SRC (sha256 prefix $XB_SHA checked; this script never imports
the training module, and no train*.py path appears on the command line):
  _xolt_host_counts  ids (int32 [16, 1024] on the device) -> host bincount [32896] fp32, then all_reduce over gloo
  _xolt_row_step     host float64 per-row step (ema rule, n0 1, T 0, HCAP 512, lr 1, lrm 0.7)
  _xolt_apply        eager device ops on this rank's block: w [32768, 512] fp32 -= step[:, None] * g[:32768],
                     clamp +-32, bf16 fetch copy [32896, 512] (scratch rows untouched), g [32896, 512] fp32 zeroed
Checks: counts == the exact global bincount; step == closed form; device w == CPU fp32 reference (max |err| <= 1e-6 x
max |w|), bf16 copy == bf16(device w) bitwise, scratch rows unchanged, g == 0; a second identical round bitwise equal
(determinism); every rank's step identical. Times count + step + H2D + apply (mean of 20). Prints ALL PASS / FAIL.
Run (device idle, guarded):
  cd <a scratch dir>; source /home/ubuntu/workspace/native_venv/bin/activate; export PATH=/opt/aws/neuron/bin:$PATH
  export NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--logical-nc-config=2
  export PYTHONPATH=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps
  XB_SRC=/mnt/frontier-data/autodata-analysis/taskmix/train_xolt2h.py XB_SHA=87eba35f \
    torchrun --standalone --nproc_per_node=2 /mnt/frontier-data/autodata-analysis/taskmix/xolt2_devtest.py
"""
import ast
import hashlib
import math
import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

SRC = os.environ["XB_SRC"]
text = open(SRC).read()
sha = hashlib.sha256(text.encode()).hexdigest()
if not sha.startswith(os.environ.get("XB_SHA", "-")):
    sys.exit(f"build sha {sha[:8]} != XB_SHA {os.environ.get('XB_SHA')}")
tree = ast.parse(text)
want = {"_xolt_host_counts", "_xolt_row_step", "_xolt_apply"}
mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want], type_ignores=[])
ns = {"torch": torch}
exec(compile(mod, SRC, "exec"), ns)
assert want <= set(ns), f"functions missing in the build: {want - set(ns)}"

CPU = os.environ.get("XB_CPU") == "1"     # dry run of this script's logic off the device (gloo, CPU tensors)
dist.init_process_group("gloo" if CPU else "neuron")
world, rank = dist.get_world_size(), dist.get_rank()
gloo = dist.new_group(backend="gloo", timeout=timedelta(seconds=600))
dev = torch.device("cpu" if CPU else "neuron")


def sync():
    if not CPU:
        torch.neuron.synchronize()
R, D, P, N = 32768, 512, 128, 16 * 1024
ok = {}


def report(name, cond, detail=""):
    t = torch.tensor([1 if cond else 0], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=gloo)
    ok[name] = bool(t.item())
    if rank == 0:
        print(f"[{'PASS' if ok[name] else 'FAIL'}] {name} {detail}", flush=True)


def ids_for(r, it):
    g = torch.Generator().manual_seed(1000 * it + r)
    return (torch.exp(torch.rand(16, 1024, generator=g) * math.log(R)).long() - 1).clamp(0, R - 1).to(torch.int32)


# ---- counts: device ids -> host bincount -> gloo all-reduce
ids_dev = ids_for(rank, 0).to(dev)
t0 = time.monotonic()
counts = ns["_xolt_host_counts"](ids_dev.detach().reshape(-1).to("cpu"), R + P)
dist.all_reduce(counts, group=gloo)
t_count = time.monotonic() - t0
ref = sum(torch.bincount(ids_for(r, 0).reshape(-1).long(), minlength=R + P) for r in range(world)).float()
report("counts == global bincount", torch.equal(counts, ref) and counts.dtype == torch.float32 and counts.numel() == R + P,
       f"total {int(counts.sum())} (expect {world * N}), {t_count * 1e3:.1f} ms")

# ---- host step (two updates: the cap engages on frequent rows)
hits = torch.zeros(R, dtype=torch.float64)
lr_total = 1.0 * world * N
step1 = ns["_xolt_row_step"](hits, counts, 0.7, lr_total, 1.0, 1.0, "ema", 512.0)
c1 = torch.clamp(counts[:R].double(), max=512.0)
exp1 = (0.7 * lr_total) / (torch.maximum(c1, counts[:R].double()) + 1.0)
report("step 1 closed form", torch.allclose(step1.double(), exp1, rtol=1e-6) and step1.dtype == torch.float32)
step2 = ns["_xolt_row_step"](hits, counts, 0.7, lr_total, 1.0, 1.0, "ema", 512.0)
c2 = torch.clamp(c1 + counts[:R].double(), max=512.0)
exp2 = (0.7 * lr_total) / (torch.maximum(c2, counts[:R].double()) + 1.0)
report("step 2 closed form (hit cap 512)", torch.allclose(hits, c2) and torch.allclose(step2.double(), exp2, rtol=1e-6),
       f"capped rows {int((c2 >= 512).sum())}")
st = [torch.empty_like(step2) for _ in range(world)]
dist.all_gather(st, step2, group=gloo)
report("every rank has the same per-row step", all(torch.equal(s, step2) for s in st))

# ---- device apply at real shapes
g = torch.Generator().manual_seed(7 + rank)
w_cpu = torch.randn(R, D, generator=g) * 0.5
g_cpu = torch.zeros(R + P, D)
g_cpu[:R] = torch.randn(R, D, generator=g) * 1e-6
g_cpu[R:] = torch.randn(P, D, generator=g)          # scratch rows: must not reach w
wb_cpu = torch.randn(R + P, D, generator=g).to(torch.bfloat16)
w_ref = (w_cpu - g_cpu[:R] * step2[:, None]).clamp(-32, 32)


def one_round():
    w = w_cpu.to(dev)
    gf = g_cpu.to(dev)
    wb = wb_cpu.to(dev)
    ns["_xolt_apply"](gf, w, wb, step2.to(dev), 32.0)
    sync()
    return w.cpu(), gf.cpu(), wb.cpu()


try:
    w1, g1, wb1 = one_round()
    err = float((w1 - w_ref).abs().max())
    report("device apply == CPU fp32 reference", err <= 1e-6 * float(w_ref.abs().max()), f"max |err| {err:.2e}")
    report("bf16 fetch copy == bf16(w), scratch rows unchanged",
           torch.equal(wb1[:R], w1.to(torch.bfloat16)) and torch.equal(wb1[R:], wb_cpu[R:]))
    report("gradient block zeroed", float(g1.abs().sum()) == 0.0)
    w2, g2, wb2 = one_round()
    report("deterministic (second round bitwise)", torch.equal(w1, w2) and torch.equal(wb1, wb2))
    # timing on resident tensors (what finish() does each update after the exchange kernel)
    w = w_cpu.to(dev)
    gf = g_cpu.to(dev)
    wb = wb_cpu.to(dev)
    sync()
    times = []
    for it in range(20):
        t0 = time.monotonic()
        c = ns["_xolt_host_counts"](ids_dev.detach().reshape(-1).to("cpu"), R + P)
        dist.all_reduce(c, group=gloo)
        s = ns["_xolt_row_step"](hits, c, 1.0, lr_total, 1.0, 1.0, "ema", 512.0)
        ns["_xolt_apply"](gf, w, wb, s.to(dev), 32.0)
        sync()
        times.append(time.monotonic() - t0)
    tm = torch.tensor([sum(times[5:]) / len(times[5:])], dtype=torch.float64)
    dist.all_reduce(tm, op=dist.ReduceOp.MAX, group=gloo)
    if rank == 0:
        print(f"[time] count + all-reduce + step + H2D + apply: {float(tm) * 1e3:.2f} ms per update (max over ranks)", flush=True)
except Exception as e:   # a compile / runtime failure of the eager ops is the thing under test
    report("device apply ran", False, repr(e)[:400])

if rank == 0:
    print("ALL PASS" if ok and all(ok.values()) else "FAIL", flush=True)
dist.barrier(group=gloo)
dist.destroy_process_group()
