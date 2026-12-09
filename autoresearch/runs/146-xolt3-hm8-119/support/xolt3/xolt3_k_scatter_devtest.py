"""(xolt3) Test of taskmix/xolt3_k_scatter.py: NKI CPU simulator (--sim, no device) or device (torchrun, 4 or 64 ranks).

Kernels come from text, never from an import of train*.py: the v4 block is cut out of train_xolt2h.py (sha 87eba35f,
from "# (v29) OLT v4 kernels" to "def xolt_fp8_round") and exec'd together with xolt3_k_scatter.py's kernel and host
sections in one namespace (what the integrator embeds into train_xolt3h.py).

Shapes: tables prev, t-2, t-3, t-4 [32768 rows] + ctx [90752 rows] stacked (R_tot = 221824, + 128: no-key row R_tot, 127
scratch rows), D = 512 columns per rank; ids from one common seed: a log-uniform token stream (46% of the mass in token
ids < 128: a very skewed first block) shifted into the 4 token tables, ctx ids uniform with 40% "none" (= R_tot).
Real (default): N = 16384 positions per rank in C = 16 chunks; --small: N = 1024 in C = 4 (fast compile).
Device variants (each its own compile; order = --variants). Planned = olt_exchange_scatter_apply_planned with the v2 plan
(span list: one 4-row gather per (position, t-k token tables) anchor; plain list: one row per entry), --layout stack (the
integrator's stacked tables, through xolt3_vperm_interleave) or inter (rows 4*tok + k):
  tight     split=1 (LNC cores own disjoint blocks), fp32 master, static capacity = used + 5% + 2 batches  <- the build
  tightoob  tight with out-of-bounds pad skipping (oob=1)
  oob       split=1, hard capacity (xolt3_capacity: always fits), pads skipped by the DMA (oob=1)
  rows      split=1, hard capacity, pads executed (the worst case of a static plan)
  cols      split=0 (both cores, 256-column halves), hard capacity
  bf16      split=1, merged=1, bf16 master with stochastic rounding;  merged: the same with an fp32 master
  xonly     planned kernel with an empty plan: the exchange + in-place copy-back alone
  legacy    olt_exchange_scatter_apply (binding signature, v4 structure)
Checks (PASS criteria; master columns checked: 48 spread over both 256-column halves, every row):
  exchange: rbuf after the call == torch all_to_all of the send buffer (bitwise; planned kernels)
  fp32: max |master - fp64 reference| <= 2e-6 * max|reference| + 4e-6 * max|update| (fp32 RMW rounding, any order);
        no-key row == 0; a second call from the same start == the first (bitwise: determinism / RMW ordering)
  bf16: every element is one of the two bf16 neighbours of the fp64 reference (stochastic rounding), the mean signed
        rounding error over changed elements is within 0.02 ulp of 0 (unbiased); no-key row == 0
Timing: mean ms per call over --iters (max over ranks) for each variant and every K in --ks (K tables = the first K).
Prints [PASS]/[FAIL] lines, [time] lines, then ALL PASS or FAIL.

Run (CPU simulator; guarded, never opens the device):
  bash /tmp/claude-1000/-home-ubuntu/8d11f2b7-ccf7-4580-8fab-ad10a8464f8a/scratchpad/run_guarded.sh \
    /mnt/frontier-data/autodata-analysis/taskmix/xolt3_k_scatter_devtest.py --sim
Run (device idle; 4-rank small first, then 64-rank full):
  source /home/ubuntu/workspace/native_venv/bin/activate; export PATH=/opt/aws/neuron/bin:$PATH
  export NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--logical-nc-config=2
  export PYTHONPATH=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps
  export TMPDIR=/mnt/frontier-data/frontier-tmp/xolt3-scatter/tmp; mkdir -p $TMPDIR; cd /mnt/frontier-data/frontier-tmp/xolt3-scatter
  torchrun --standalone --nproc_per_node=4 /mnt/frontier-data/autodata-analysis/taskmix/xolt3_k_scatter_devtest.py --small
  torchrun --standalone --nproc_per_node=64 /mnt/frontier-data/autodata-analysis/taskmix/xolt3_k_scatter_devtest.py
"""
import argparse
import contextlib
import hashlib
import math
import os
import sys
import time
import traceback

import numpy as np

TASKMIX = "/mnt/frontier-data/autodata-analysis/taskmix"
V4_SRC = f"{TASKMIX}/train_xolt2h.py"
V4_SHA = "87eba35f"
X3_SRC = f"{TASKMIX}/xolt3_k_scatter.py"

ap = argparse.ArgumentParser()
ap.add_argument("--sim", action="store_true", help="NKI CPU simulator at small shapes (no device, no torchrun)")
ap.add_argument("--small", action="store_true", help="N 1024 per rank in 4 chunks")
ap.add_argument("--variants", default="tight,tightoob,oob,rows,xonly,legacy",
                help="comma list (see docstring): tight, tightoob, oob, rows, cols, bf16, merged, xonly, legacy")
ap.add_argument("--ks", default="5,1", help="table counts timed (correctness is checked at the first)")
ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--S", type=int, default=8)
ap.add_argument("--tb", type=int, default=8)
ap.add_argument("--copy_all", type=int, default=0)
ap.add_argument("--fence", type=int, default=1)
ap.add_argument("--layout", default="stack", choices=("stack", "inter"), help="token tables stacked (+ vperm) or 4*tok+k")
ap.add_argument("--span", type=int, default=1)
ap.add_argument("--out", default="", help="directory of the generated kernel module (default ./x3mod)")
ap.add_argument("--neff", default="", help="CPU only: compile to NEFF at full shapes for world W (e.g. --neff 4,64)")
args = ap.parse_args()

if args.sim or args.neff:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import torch  # noqa: E402

# ------------------------------------------------------------------------------------------------ kernel namespace
text = open(V4_SRC).read()
if not hashlib.sha256(text.encode()).hexdigest().startswith(V4_SHA):
    sys.exit(f"{V4_SRC} is not sha {V4_SHA}")
a = text.index("    # (v29) OLT v4 kernels: collectives only at the start and the end of the update\n")
b = text.index("\ndef xolt_fp8_round", a)
V4 = text[a:b]
x3 = open(X3_SRC).read()
X3K = x3[x3.index("# >>> xolt3 kernels"):x3.index("# <<< xolt3 kernels")]
X3H = x3[x3.index("# >>> xolt3 host"):x3.index("# <<< xolt3 host")]
PRELUDE = '''"""Generated by xolt3_k_scatter_devtest.py: imports + the OLT v4 kernel block of train_xolt2h.py (87eba35f) +
xolt3_k_scatter.py's kernel and host sections. Do not edit."""
import contextlib
import os

import torch
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

if True:
'''


def build_module(outdir):
    """Write the kernel module file (nki.jit needs a real source file: an exec'd namespace gives the entry symbol
    '.<name>' and the lowering fails with 'entry function not found') and import it."""
    text = PRELUDE + V4 + "\n\n" + X3K + "\n\n" + X3H
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "xolt3_scatter_mod.py")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)   # every rank writes the same bytes; atomic
    sys.path.insert(0, outdir)
    import xolt3_scatter_mod as xm  # noqa: E402
    return xm, hashlib.sha256(text.encode()).hexdigest()[:12]


if not args.out and (args.sim or args.neff):
    import tempfile
    args.out = tempfile.mkdtemp(prefix="xolt3_scatter_")
_MOD, MOD_SHA = build_module(args.out or os.path.join(os.getcwd(), "x3mod"))
H = vars(_MOD)
nki = H["nki"]

P, D = 128, 512
RK = [32768, 32768, 32768, 32768]
RCTX = 90752
OFFS = np.cumsum([0] + RK + [RCTX])
R_TOT = int(OFFS[-1])
F8 = torch.float8_e4m3fn


def make_ids(W, N, K, seed=7, layout="stack", seqT=2048):
    """global ids [W*K, N] (common seed): tables 0..3 = token t, t-1, t-2, t-3 (stack: rows OFFS[k] + tok; inter: rows
    4*tok + k, the interleaved layout), no key (R_TOT) for t - k before a sequence start (rows of seqT positions);
    table 4 = ctx (rows OFFS[4] + c, 40% no key)."""
    g = np.random.default_rng(seed)
    out = np.empty((W, 5, N), np.int64)
    pos = np.arange(N) % seqT
    for j in range(W):
        tok = np.floor(np.exp(g.random(N + 3) * np.log(RK[0] + 1.0)) - 1).astype(np.int64).clip(0, RK[0] - 1)
        for k in range(4):
            t = tok[3 - k:3 - k + N]
            out[j, k] = (4 * t + k) if layout == "inter" else (t + OFFS[k])
            out[j, k][pos < k] = R_TOT
        c = g.integers(0, RCTX, N) + OFFS[4]
        c[g.random(N) < 0.4] = R_TOT
        out[j, 4] = c
    return out[:, :K].reshape(W * K, N).astype(np.int32)


def make_vperm(layout):
    return H["xolt3_vperm_interleave"](OFFS[:4], RK[0], R_TOT) if layout == "stack" else None


def make_step():
    g = np.random.default_rng(11)
    c = np.floor(np.exp(g.random(R_TOT) * np.log(600.0)))
    s = np.zeros(R_TOT + P, np.float32)
    s[:R_TOT] = -1.0 / ((1.0 + np.minimum(c, 512.0)) * 128.0)
    return s


CHECK_COLS = np.array(sorted(set(list(range(0, 512, 23)) + [255, 256, 257, 511] + list(range(260, 512, 29)))))[:48]


def bf16_neighbours_ok(out_bf, ref64, start=None):
    """stochastic-rounding check: |out - ref| <= one bf16 ulp of ref (+ fp32 slack), i.e. out is a bf16 neighbour of ref,
    and the mean signed error (out - ref) / ulp over elements whose ref is off the bf16 grid (unbiased: ~0)."""
    o = out_bf.double()
    a = ref64.abs().clamp_min(1e-30)
    ulp = torch.exp2(torch.floor(torch.log2(a)) - 7.0)
    d = o - ref64
    mag = a if start is None else torch.maximum(a, start.double().abs())   # fp32 rounding of w + upd (cancellation)
    ok = bool((d.abs() <= ulp * (1.0 + 1e-6) + 4e-7 * mag).all())
    off = (ref64.float().to(torch.bfloat16).double() != ref64) & (ref64.abs() > 1e-30) & (d.abs() <= ulp)
    bias = float((d / ulp)[off].mean()) if bool(off.any()) else 0.0
    return ok, bias, int(off.sum())


# ======================================================================================================== simulator
def run_sim():
    import torch as T
    ok = {}
    W, C, n, K = 4, 2, 256, 5
    N = C * n
    M = W * n
    ids = make_ids(W, N, K, layout="stack", seqT=128)
    step = make_step()
    g = T.Generator().manual_seed(3)
    recv8 = (T.randn(C * M, D, generator=g) * 16).clamp(-200, 200).to(F8)
    rbuf = recv8.view(T.bfloat16).reshape(C * M, D // 2).contiguous()
    m0 = T.randn(R_TOT + P, D, generator=g) * 0.5
    m0[R_TOT] = 0
    ref = H["xolt3_reference"](m0, recv8.float(), ids, K, step, R_TOT, C)
    upd = (ref - m0[:R_TOT].double()).abs().max().item()
    tol = 2e-6 * ref.abs().max().item() + 4e-6 * upd

    def rep(name, cond, detail=""):
        ok[name] = bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

    sd = T.tensor([[12345], [67891]], dtype=T.int32)
    for (layout, split, merged, oob, dt) in [("stack", 1, 0, 0, "f32"), ("inter", 1, 0, 0, "f32"), ("stack", 0, 0, 0, "f32"),
                                             ("stack", 1, 0, 1, "f32"), ("stack", 1, 1, 0, "f32"), ("inter", 0, 1, 1, "f32"),
                                             ("stack", 1, 1, 0, "bf16"), ("inter", 1, 1, 1, "bf16")]:
        idsl = make_ids(W, N, K, layout=layout, seqT=128)
        vp = make_vperm(layout)
        refl = H["xolt3_reference"](m0, recv8.float(), idsl, K, step, R_TOT, C)
        pl = H["xolt3_plan"](idsl, K, R_TOT, C, S=2, tb=4, split=split, merged=merged, oob=oob, vperm=vp)
        u = pl["meta"]["used"]
        tcap = tuple((max(x) // 4 + 2) * 4 for x in u)          # tight static capacity (+ >= 1 pad batch): sim speed
        pl = H["xolt3_plan"](idsl, K, R_TOT, C, S=2, tb=4, split=split, merged=merged, oob=oob, vperm=vp, tcap=tcap)
        pst = T.from_numpy(H["xolt3_plan_step"](pl["ptgt"], step, R_TOT))
        m = (m0.clone() if dt == "f32" else m0.to(T.bfloat16))
        rb = rbuf.clone()
        t0 = time.time()
        kern = H["olt_exchange_scatter_apply_planned"]
        nki.simulate(kern[2])(m, rb, T.from_numpy(pl["spent"]), T.from_numpy(pl["pent"]), T.from_numpy(pl["ptgt"]), pst,
                              T.from_numpy(pl["pkeep"]), sd, W, C, split, 4, merged, 1, oob, 3, 1, 1, 0, 0)
        dts = time.time() - t0
        mt = pl["meta"]
        name = f"sim planned {layout} split={split} merged={merged} oob={oob} {dt}"
        info = f"spans {mt['span_entries']} ({mt['span_members']} entries), plain {mt['plain_entries']}, used {u}, {dts:.0f} s"
        if dt == "f32":
            err = (m[:R_TOT].double() - refl).abs().max().item()
            rep(name, err <= tol and float(m[R_TOT].abs().max()) == 0.0, f"max|err| {err:.2e} (tol {tol:.1e}); {info}")
        else:
            refb = H["xolt3_reference"](m0.to(T.bfloat16).float(), recv8.float(), idsl, K, step, R_TOT, C)
            nb_ok, bias, nch = bf16_neighbours_ok(m[:R_TOT], refb, m0.to(T.bfloat16)[:R_TOT])
            rep(name, nb_ok and abs(bias) < 0.05 and float(m[R_TOT].float().abs().max()) == 0.0,
                f"bf16 neighbours {nb_ok}, mean rounding error {bias:+.4f} ulp over {nch} elements; {info}")
    # legacy (binding signature) on the received layout
    m = m0.clone()
    st = T.from_numpy(step).reshape(-1, 1).contiguous()
    t0 = time.time()
    nki.simulate(H["olt_exchange_scatter_apply"][2])(m, rbuf.clone(), T.from_numpy(ids), st, C, K, 3, 1, 1, 2, 0)
    err = (m[:R_TOT].double() - ref).abs().max().item()
    rep("sim legacy olt_exchange_scatter_apply (exchange=0)", err <= tol and float(m[R_TOT].abs().max()) == 0.0,
        f"max|err| {err:.2e} (tol {tol:.1e}), {time.time() - t0:.1f} s")
    print("ALL PASS" if all(ok.values()) else "FAIL", flush=True)


# =========================================================================================================== device
def run_device():
    import torch.distributed as dist
    dist.init_process_group("neuron")
    rank, W = dist.get_rank(), dist.get_world_size()
    dev = torch.device("neuron")
    C, n = (4, 256) if args.small else (16, 1024)
    N = C * n
    M = W * n
    Kmax = max(int(k) for k in args.ks.split(","))
    ids5 = make_ids(W, N, max(Kmax, 1), layout=args.layout)
    vperm = make_vperm(args.layout)
    step = make_step()
    VERD = {}

    def p0(*a):
        if rank == 0:
            print(*a, flush=True)

    def allred(x, op):
        t = torch.tensor([float(x)], dtype=torch.float32, device=dev)
        dist.all_reduce(t, op=op)
        return t.item()

    def verdict(name, okv, detail=""):
        okv = allred(0.0 if okv else 1.0, dist.ReduceOp.MAX) == 0.0
        VERD[name] = okv
        p0(f"[{'PASS' if okv else 'FAIL'}] {name} {detail}")

    def sync():
        torch.neuron.synchronize()

    g = torch.Generator().manual_seed(100 + rank)
    send8 = (torch.randn(C * M, D, generator=g) * 16).clamp(-200, 200).to(F8)     # this rank's taken dlogits * 128
    send_bf = send8.view(torch.bfloat16).reshape(C * M, D // 2).contiguous()
    m0 = torch.randn(R_TOT + P, D, generator=g) * 0.5
    m0[R_TOT] = 0
    seed = torch.tensor([[1000 + 2 * rank], [1001 + 2 * rank]], dtype=torch.int32).to(dev)
    p0(f"[xolt3 scatter] world {W}, N {N} (C {C} x n {n}), R_tot {R_TOT}, D {D}, S {args.S}, tb {args.tb}, "
       f"variants {args.variants}, ks {args.ks}")
    # received rows (torch all_to_all per chunk), the reference input
    recv8 = torch.empty_like(send8)
    for i in range(C):
        s = send_bf[i * M:(i + 1) * M].to(dev)
        r = torch.empty_like(s)
        dist.all_to_all_single(r, s)
        recv8[i * M:(i + 1) * M] = r.cpu().view(F8)
    del s, r
    recv_cols = recv8.view(torch.uint8)[:, torch.from_numpy(CHECK_COLS)].view(F8).float()   # [C*M, 48]
    times = {}

    def call_planned(m_d, rb_d, plan_d, split, merged, oob):
        with H["O4_collectives_dispatch"]():
            H["olt_exchange_scatter_apply_planned"][2](m_d, rb_d, plan_d["spent"], plan_d["pent"], plan_d["ptgt"],
                                                       plan_d["pstep"], plan_d["pkeep"], seed, W, C, split, args.tb,
                                                       merged, 1, oob, 3, args.fence, 1, 1, args.copy_all)

    def to_dev_plan(pl):
        d = {k: torch.from_numpy(np.ascontiguousarray(pl[k])).to(dev) for k in ("spent", "pent", "ptgt", "pkeep")}
        d["pstep"] = torch.from_numpy(H["xolt3_plan_step"](pl["ptgt"], step, R_TOT)).to(dev)
        return d

    def timed(fn):
        fn()
        sync()
        dist.barrier()
        t = time.perf_counter()
        for _ in range(args.iters):
            fn()
        sync()
        return allred((time.perf_counter() - t) / args.iters * 1000, dist.ReduceOp.MAX)

    for var in args.variants.split(","):
        for ki, K in enumerate(int(k) for k in args.ks.split(",")):
            ids = ids5.reshape(W, -1, N)[:, :K].reshape(W * K, N)
            check = ki == 0
            try:
                t0 = time.perf_counter()
                if var == "legacy":
                    m_d = m0.to(dev)
                    rb_d = send_bf.to(dev)
                    ids_d = torch.from_numpy(ids).to(dev)
                    st_d = torch.from_numpy(step).reshape(-1, 1).to(dev)

                    def fn():
                        with H["O4_collectives_dispatch"]():
                            H["olt_exchange_scatter_apply"][2](m_d, rb_d, ids_d, st_d, C, K, 3, args.fence, 1, 8, 1)
                    fn()
                    sync()
                    tc = time.perf_counter() - t0
                    if check:
                        ref = H["xolt3_reference"](m0[:, CHECK_COLS], recv_cols, ids, K, step, R_TOT, C)
                        got = m_d.cpu()[:, CHECK_COLS]
                        err = (got[:R_TOT].double() - ref).abs().max().item()
                        upd = (ref - m0[:R_TOT, CHECK_COLS].double()).abs().max().item()
                        tol = 2e-6 * ref.abs().max().item() + 4e-6 * upd
                        verdict(f"legacy K={K} master == fp64 reference", err <= tol and float(got[R_TOT].abs().max()) == 0,
                                f"max|err| {allred(err, dist.ReduceOp.MAX):.2e} (tol {tol:.1e}); first call {tc:.0f} s")
                    times[(var, K)] = timed(fn)
                    p0(f"[time] {var} K={K}: {times[(var, K)]:.2f} ms per call")
                    continue
                split = 0 if var == "cols" else 1
                merged = 1 if var in ("bf16", "merged") else 0
                oob = 1 if var in ("oob", "tightoob") else 0
                ids_v = ids if var != "xonly" else np.full_like(ids, R_TOT)
                tcap = (args.tb, args.tb) if var == "xonly" else None
                kw = dict(S=args.S, tb=args.tb, split=split, merged=merged, oob=oob, vperm=vperm, span=args.span)
                if var in ("tight", "tightoob"):   # static capacity = used + 5% + 2 batches (what the build would fix)
                    u = H["xolt3_plan"](ids_v, K, R_TOT, C, **kw)["meta"]["used"]
                    tcap = tuple(((int(max(x) * 1.05) // args.tb) + 2) * args.tb for x in u)
                pl = H["xolt3_plan"](ids_v, K, R_TOT, C, tcap=tcap, **kw)
                plan_d = to_dev_plan(pl)
                mdt = torch.bfloat16 if var == "bf16" else torch.float32
                m_d = m0.to(mdt).to(dev)
                rb_d = send_bf.to(dev)
                call_planned(m_d, rb_d, plan_d, split, merged, oob)
                sync()
                tc = time.perf_counter() - t0
                meta = pl["meta"]
                p0(f"  {var} K={K}: plan used {meta['used']} of caps {meta['caps']} super-tiles (span, plain per core); "
                   f"spans {meta['span_entries']} ({meta['span_members']} entries), plain {meta['plain_entries']}; "
                   f"first call (compile + load) {tc:.0f} s")
                if check:
                    rbx = rb_d.cpu().view(F8)
                    bad = int((rbx.view(torch.uint8) != recv8.view(torch.uint8)).sum())
                    verdict(f"{var} K={K} exchange: rbuf == torch all_to_all (bitwise)", bad == 0,
                            f"byte mismatches {allred(bad, dist.ReduceOp.SUM):.0f}")
                    if var != "xonly":
                        ref = H["xolt3_reference"](m0[:, CHECK_COLS], recv_cols, ids, K, step, R_TOT, C)
                        got = m_d.cpu()[:, CHECK_COLS]
                        if mdt == torch.float32:
                            err = (got[:R_TOT].double() - ref).abs().max().item()
                            upd = (ref - m0[:R_TOT, CHECK_COLS].double()).abs().max().item()
                            tol = 2e-6 * ref.abs().max().item() + 4e-6 * upd
                            verdict(f"{var} K={K} master == fp64 reference", err <= tol and
                                    float(got[R_TOT].abs().max()) == 0.0,
                                    f"max|err| {allred(err, dist.ReduceOp.MAX):.2e} (tol {tol:.1e}, max|upd| {upd:.2e})")
                            first = m_d.cpu()
                            m_d.copy_(m0.to(dev))
                            rb_d.copy_(send_bf.to(dev))
                            call_planned(m_d, rb_d, plan_d, split, merged, oob)
                            sync()
                            nd = int((m_d.cpu() != first).sum())
                            verdict(f"{var} K={K} deterministic (second call bitwise)", nd == 0,
                                    f"differing {allred(nd, dist.ReduceOp.SUM):.0f}")
                            del first
                        else:
                            m0b = m0.to(torch.bfloat16).double()
                            ref = H["xolt3_reference"](m0b[:, CHECK_COLS], recv_cols, ids, K, step, R_TOT, C)
                            nb_ok, bias, nch = bf16_neighbours_ok(got[:R_TOT], ref, m0b[:R_TOT, CHECK_COLS])
                            verdict(f"{var} K={K} bf16 SR: neighbours of the fp64 reference, unbiased",
                                    nb_ok and abs(bias) < 0.02 and float(got[R_TOT].float().abs().max()) == 0.0,
                                    f"neighbours {nb_ok}, mean error {allred(abs(bias), dist.ReduceOp.MAX):.4f} ulp "
                                    f"over {nch} elements")
                times[(var, K)] = timed(lambda: call_planned(m_d, rb_d, plan_d, split, merged, oob))
                p0(f"[time] {var} K={K}: {times[(var, K)]:.2f} ms per call (used {meta['used']} / caps {meta['caps']})")
                del m_d, rb_d, plan_d
            except Exception:  # noqa: BLE001
                print(f"[rank {rank}] {var} K={K} FAILED\n{traceback.format_exc()[-3000:]}", flush=True)
                VERD[f"{var} K={K} ran"] = False
                p0(f"[FAIL] {var} K={K} ran")
    p0("[summary] " + " ".join(f"{k[0]}/K{k[1]}={v:.1f}ms" for k, v in times.items()))
    p0("ALL PASS" if VERD and all(VERD.values()) else "FAIL")
    dist.barrier()
    dist.destroy_process_group()


def run_neff():
    """CPU only: lower + compile to NEFF (neuronx-cc, backend optimizations off as the fetch kernels) at full per-rank
    shapes for each world in --neff, the planned kernel (tight caps from a real plan, K in --ks) and the legacy kernel."""
    import tempfile
    import ml_dtypes
    from nki.framework.compiled import compile_kernel_to_nir
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff
    bf = ml_dtypes.bfloat16
    C, n = (4, 256) if args.small else (16, 1024)
    N = C * n
    ok = True
    for W in [int(x) for x in args.neff.split(",")]:
        M = W * n
        for K in [int(k) for k in args.ks.split(",")]:
            ids = make_ids(W, N, K, layout=args.layout)
            kw = dict(S=args.S, tb=args.tb, split=1, merged=0, oob=0, vperm=make_vperm(args.layout), span=args.span)
            u = H["xolt3_plan"](ids, K, R_TOT, C, **kw)["meta"]["used"]
            tcap = tuple(((int(max(x) * 1.05) // args.tb) + 2) * args.tb for x in u)
            pl = H["xolt3_plan"](ids, K, R_TOT, C, tcap=tcap, **kw)
            cases = {"planned": (H["olt_exchange_scatter_apply_planned"], dict(
                master=np.zeros((R_TOT + P, D), np.float32), rbuf=np.zeros((C * M, D // 2), bf), spent=pl["spent"],
                pent=pl["pent"], ptgt=pl["ptgt"], pstep=np.zeros(pl["ptgt"].shape, np.float32), pkeep=pl["pkeep"],
                seed=np.zeros((2, 1), np.int32), world=W, chunks=C, split=1, tb=args.tb, merged=0, sr=1, oob=0, nbuf=3,
                fence=args.fence, bar_sync=1, exchange=1, copy_all=args.copy_all)),
                "legacy": (H["olt_exchange_scatter_apply"], dict(
                master=np.zeros((R_TOT + P, D), np.float32), rbuf=np.zeros((C * M, D // 2), bf),
                ids_g=np.zeros((W * K, N), np.int32), step=np.zeros((R_TOT + P, 1), np.float32), chunks=C, ntab=K, nbuf=3,
                fence=args.fence, bar_sync=1, group=8, exchange=1))}
            for name, (f, inp) in cases.items():
                if name == "legacy" and "legacy" not in args.variants:
                    continue
                t = time.time()
                try:
                    d = tempfile.mkdtemp(prefix=f"x3neff_{name}_W{W}_K{K}_", dir=args.out or None)
                    opts = CompileOptions(target="trn2", lnc=2, artifacts_dir=d, output_path="kernel.neff",
                                          neuronx_cc_path=os.path.join(os.path.dirname(sys.executable), "neuronx-cc"))
                    opts = opts.disable_backend_optimizations()
                    nir = compile_kernel_to_nir(f.func if hasattr(f, "func") else f, inputs=inp, compile_opts=opts,
                                                enable_cache=False)
                    t1 = time.time()
                    arrs = [v for v in inp.values() if isinstance(v, np.ndarray)]
                    names = [k for k, v in inp.items() if isinstance(v, np.ndarray)]
                    ck = compile_bir_to_neff(opts, nir, arrs, names, [])
                    print(f"[PASS] neff {name} W={W} K={K}: lower {t1 - t:.0f} s, neuronx-cc {time.time() - t1:.0f} s, "
                          f"{os.path.getsize(ck.neff_path)} B; caps {pl['meta']['caps']} used {u}; {d}", flush=True)
                except Exception:  # noqa: BLE001
                    ok = False
                    print(f"[FAIL] neff {name} W={W} K={K} ({time.time() - t:.0f} s)\n{traceback.format_exc()[-3000:]}",
                          flush=True)
    print("ALL PASS" if ok else "FAIL", flush=True)


if args.neff:
    run_neff()
elif args.sim:
    run_sim()
else:
    run_device()
