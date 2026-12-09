"""(146) Device test of run 146's planned XOLT scatter, from the EXACT run-146 train.py (kernels, host planners and the
dispatch helper xolt3_scatter_call are imported from ../../train.py; its sha256 is printed and recorded). Planned only:
the legacy kernel is never called.

Three modes (CPU modes refuse to run unless TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2):
  --prepare DIR [--tokens TOKDIR]   CPU: write the id cases (int32 [W*K, N] .npy, W 64, N 16384, K 5, interleaved,
                                    R_tot 221808) + manifest.json (sha256 of every file, the plan passes at the default
                                    capacity). TOKDIR = test_xolt3_safety.py --capacity's dump of the real 64-rank stream.
  --sim                             CPU: NKI simulator, small shapes (W 4, N 512, S 2, tb 4): the pass sequence of
                                    xolt3_plan_passes (exchange=0 passes, as the second and later device passes), 1-3
                                    passes == fp64 reference; the all-pad pass leaves rows 0..R_tot bitwise unchanged.
  device (torchrun 64 ranks) --cases DIR   for every case: pass 0 exchange=1, passes 1.. exchange=0 through
                                    xolt3_scatter_call at the static capacity (default 960,704); checks below.
Cases (prepared once on the CPU, identical on every rank):
  real_post   real stream rows of update FREEZE+3 with the in-run ctx selection of updates 0..FREEZE (1 pass)
  real_pre    real rows of update 100, ctx before the freeze (no ctx key anywhere: every ctx entry is no key)
  zipf_post   log-uniform tokens, ctx keys = the batch's top contexts (ctx-heavy)
  repeat      a 5-token pattern repeated: heavily repeated ids (2 passes)
  skew1       one token everywhere: every span in one block, every ctx id in one row (2 passes)
  nokey       every id = R_tot (pads only)
  zipf_3pass  zipf_post forced into 3 position passes [0,5000) [5000,11000) [11000,N) (1 exchange + 2 exchange=0)
Checks per case (PASS criteria; master columns checked: 48 spread over both 256-column halves, every row; tolerance as the
scatter devtest: 2e-6 max|ref| + 4e-6 max|upd|):
  exchange: rbuf after the passes == torch all_to_all of the send buffer (bitwise)
  master == fp64 reference over all passes; no-key row R_tot == 0
  determinism: the same passes again from the same start == the first result (bitwise, all columns, all rows)
  warm-up: one more exchange=0 pass on the all-pad plan (pstep 0) leaves rows 0..R_tot bitwise unchanged
Timing (mean ms per call, max over ranks): 1 pass (exchange=1), exchange=0 alone, 2 passes.
Failure handling: every rank-local exception (preparation, check) is agreed through a gloo MAX all-reduce BEFORE the next
device collective; on any failure every rank prints, drains the device and exits nonzero. Final line: ALL PASS or FAIL.

Run (the main session only, device idle; see the run-146 handoff for the exact command):
  torchrun --standalone --nproc_per_node=64 xolt3_k_scatter_devtest146.py --cases DIR
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "train.py"

ap = argparse.ArgumentParser()
ap.add_argument("--prepare", default="", help="CPU: write the id cases into this directory")
ap.add_argument("--tokens", default="", help="(--prepare) the real-stream dump of test_xolt3_safety.py --capacity")
ap.add_argument("--sim", action="store_true", help="CPU: NKI simulator multi-pass check at small shapes")
ap.add_argument("--cases", default="", help="device: the prepared case directory")
ap.add_argument("--only", default="", help="device: comma list of case names (default all in the manifest)")
ap.add_argument("--tcap", default="", help="static capacity span,plain (default: train.py's XOLT_PLAN_TCAP_DEFAULT)")
ap.add_argument("--iters", type=int, default=5)
args = ap.parse_args()

CPU_MODE = bool(args.prepare or args.sim)
if CPU_MODE and (os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0"
                 or os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn2"):
    sys.exit("CPU modes: set TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2")
import torch  # noqa: E402

V, W, N, C, K = 32768, 64, 16384, 16, 5
TABLES = (("prev", 1, V), ("skip", 2, V), ("skip", 3, V), ("skip", 4, V), ("ctx", 2, 90736))
R_TOT = 4 * V + 90736
FREEZE = 200
P, D = 128, 512
F8 = torch.float8_e4m3fn
ENV = {"R119_XOLT": "1", "R119_XOLT_V3": "1", "R119_XOLT_SKIP": "2,3,4", "R119_XOLT_CTX": "90736",
       "R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_SCATTER": "planned"}
SRC_SHA = hashlib.sha256(SRC.read_bytes()).hexdigest()


def load_train():
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]:
        del os.environ[k]
    os.environ.update(ENV)
    spec = importlib.util.spec_from_file_location("train146", str(SRC))
    m = importlib.util.module_from_spec(spec)
    sys.modules["train146"] = m
    spec.loader.exec_module(m)
    return m


m = load_train()
TCAP = m.xolt3_static_capacity(args.tcap, W, N, K, R_TOT)
CHECK_COLS = np.array(sorted(set(list(range(0, 512, 23)) + [255, 256, 257, 511] + list(range(260, 512, 29)))))[:48]


def make_step(R, seed=11):
    g = np.random.default_rng(seed)
    c = np.floor(np.exp(g.random(R) * np.log(600.0)))
    s = np.zeros(R + P, np.float32)
    s[:R] = -1.0 / ((1.0 + np.minimum(c, 512.0)) * 128.0)
    return s


def masked(ids, lo, hi, none):
    sub = torch.full_like(ids, none)
    sub[:, lo:hi] = ids[:, lo:hi]
    return sub


def forced_passes(ids, ranges, R, tcap, planner, chunks, **kw):
    """plans of the given position ranges (each must fit), as xolt3_plan_passes would return them."""
    return [dict(lo=lo, hi=hi, plan=planner(masked(ids, lo, hi, R), ntab=K, R_tot=R, chunks=chunks, tcap=tcap, **kw))
            for lo, hi in ranges]


# ======================================================================================================= --prepare
def prepare(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def ids_of(batches, keys):
        return torch.cat([m.xolt3_global(m.xolt3_rows(x, TABLES, keys), TABLES, "interleaved", R_TOT).reshape(K, -1)
                          .to(torch.int32) for x in batches]).contiguous()

    def keys_of(batches):
        sel = m.CtxSelector(90736, 0, None)
        for x in batches:
            sel.observe(x.numpy())
        sel.maybe_freeze(0)
        return sel.keys

    g = np.random.default_rng(7)
    zb = [torch.from_numpy(np.floor(np.exp(g.random(N) * np.log(V + 1.0)) - 1).astype(np.int64).clip(0, V - 1)
                           .reshape(16, 1024)) for _ in range(W)]
    rp = [torch.from_numpy(np.tile(np.array([17, 4093, 17, 4093, 911]), N // 5 + 1)[:N].reshape(16, 1024))
          for _ in range(W)]
    sk = [torch.full((16, 1024), 5, dtype=torch.int64) for _ in range(W)]
    cases = {}
    if args.tokens:
        tok = [np.load(Path(args.tokens) / f"rank{r:02d}.npy", mmap_mode="r") for r in range(W)]
        sel = m.CtxSelector(90736, FREEZE, None)
        for u in range(FREEZE + 1):
            for r in range(W):
                sel.observe(np.asarray(tok[r][u]))
        sel.maybe_freeze(FREEZE)
        cases["real_post"] = ids_of([torch.from_numpy(np.asarray(tok[r][FREEZE + 3]).astype(np.int64)) for r in range(W)],
                                    sel.keys)
        cases["real_pre"] = ids_of([torch.from_numpy(np.asarray(tok[r][100]).astype(np.int64)) for r in range(W)], None)
    cases["zipf_post"] = ids_of(zb, keys_of(zb))
    cases["repeat"] = ids_of(rp, keys_of(rp))
    cases["skew1"] = ids_of(sk, keys_of(sk))
    cases["nokey"] = torch.full((W * K, N), R_TOT, dtype=torch.int32)
    man = {"src_sha256": SRC_SHA, "tcap": list(TCAP), "W": W, "N": N, "K": K, "R_tot": R_TOT, "cases": {}}
    for name, ids in cases.items():
        passes = m.xolt3_plan_passes(ids, K, R_TOT, TCAP, 3, m.xolt3_plan_native, chunks=C)
        f = out / f"ids_{name}.npy"
        np.save(f, ids.numpy())
        man["cases"][name] = {"file": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                              "ranges": [[p["lo"], p["hi"]] for p in passes],
                              "used": [p["plan"]["meta"]["used"] for p in passes]}
        print(f"{name}: passes {man['cases'][name]['ranges']} used {man['cases'][name]['used']}", flush=True)
    man["cases"]["zipf_3pass"] = dict(man["cases"]["zipf_post"], ranges=[[0, 5000], [5000, 11000], [11000, N]])
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"prepared {len(man['cases'])} cases in {out} for train.py {SRC_SHA}", flush=True)


# =========================================================================================================== --sim
def run_sim():
    import nki
    ok = {}
    Ws, Cs, n, Ks = 4, 2, 256, 5
    Ns = Cs * n
    M = Ws * n
    g = np.random.default_rng(3)
    tok = [torch.from_numpy(np.floor(np.exp(g.random(Ns) * np.log(V + 1.0)) - 1).astype(np.int64).clip(0, V - 1)
                            .reshape(4, 128)) for _ in range(Ws)]
    sel = m.CtxSelector(90736, 0, None)
    for x in tok:
        sel.observe(x.numpy())
    sel.maybe_freeze(0)
    ids = torch.cat([m.xolt3_global(m.xolt3_rows(x, TABLES, sel.keys), TABLES, "interleaved", R_TOT).reshape(Ks, -1)
                     .to(torch.int32) for x in tok]).contiguous()
    step = make_step(R_TOT)
    gt = torch.Generator().manual_seed(3)
    recv8 = (torch.randn(Cs * M, D, generator=gt) * 16).clamp(-200, 200).to(F8)
    rbuf = recv8.view(torch.bfloat16).reshape(Cs * M, D // 2).contiguous()
    m0 = torch.randn(R_TOT + P, D, generator=gt) * 0.5
    m0[R_TOT] = 0
    ref = m.xolt3_reference(m0, recv8.float(), ids, Ks, step, R_TOT, Cs)
    upd = (ref - m0[:R_TOT].double()).abs().max().item()
    tol = 2e-6 * ref.abs().max().item() + 4e-6 * upd
    kw = dict(S=2, tb=4, split=1, oob=0)
    one = m.xolt3_plan(ids, Ks, R_TOT, Cs, **kw)["meta"]["used"]
    sd = torch.tensor([[12345], [67891]], dtype=torch.int32)
    kern = nki.simulate(m.olt_exchange_scatter_apply_planned[2])

    def run(mt, plan):
        pst = torch.from_numpy(m.xolt3_plan_step(np.asarray(plan["ptgt"]), step, R_TOT))
        kern(mt, rbuf.clone(), torch.as_tensor(np.asarray(plan["spent"])), torch.as_tensor(np.asarray(plan["pent"])),
             torch.as_tensor(np.asarray(plan["ptgt"])), pst, torch.as_tensor(np.asarray(plan["pkeep"])), sd, Ws, Cs, 1,
             4, 0, 1, 0, 3, 1, 1, 0, 0)
    cap1 = tuple((max(x) // 4 + 2) * 4 for x in one)
    cap2 = None
    for f in (0.9, 0.8, 0.7, 0.6, 0.5):   # a smaller capacity at which the bisection needs 2-3 passes
        c2 = tuple(max(4, int(max(x) * f) // 4 * 4) for x in one)
        try:
            if len(m.xolt3_plan_passes(ids, Ks, R_TOT, c2, 3, m.xolt3_plan, chunks=Cs, **kw)) >= 2:
                cap2 = c2
                break
        except m.XoltPlanOverflow:
            continue
    for npass, tcap in ((1, cap1), (2, cap2), (3, cap1)):
        if tcap is None:
            ok["sim: a capacity giving 2-3 bisection passes"] = False
            print("[FAIL] sim: no capacity gave 2-3 bisection passes", flush=True)
            continue
        if npass == 3:   # three forced ranges at the 1-pass capacity
            passes = forced_passes(ids, [(0, 100), (100, 300), (300, Ns)], R_TOT, tcap, m.xolt3_plan, Cs, **kw)
        else:
            passes = m.xolt3_plan_passes(ids, Ks, R_TOT, tcap, 3, m.xolt3_plan, chunks=Cs, **kw)
        mt = m0.clone()
        t0 = time.time()
        for p in passes:
            run(mt, p["plan"])
        err = (mt[:R_TOT].double() - ref).abs().max().item()
        name = f"sim {len(passes)} pass(es) (exchange=0 each), cap {tcap}"
        ok[name] = err <= tol and float(mt[R_TOT].abs().max()) == 0.0 and (len(passes) >= 2 if npass == 2 else
                                                                            len(passes) == npass)
        print(f"[{'PASS' if ok[name] else 'FAIL'}] {name}: max|err| {err:.2e} (tol {tol:.1e}); ranges "
              f"{[(p['lo'], p['hi']) for p in passes]}; {time.time() - t0:.0f} s", flush=True)
    pad = m.xolt3_plan(torch.full_like(ids, R_TOT), Ks, R_TOT, Cs, tcap=cap1, **kw)
    mt = m0.clone()
    before = mt.clone()
    kern(mt, rbuf.clone(), torch.as_tensor(pad["spent"]), torch.as_tensor(pad["pent"]), torch.as_tensor(pad["ptgt"]),
         torch.zeros(pad["ptgt"].shape, dtype=torch.float32), torch.as_tensor(pad["pkeep"]), sd, Ws, Cs, 1, 4, 0, 1, 0,
         3, 1, 1, 0, 0)
    name = "sim all-pad exchange=0 pass (pstep 0): rows 0..R_tot bitwise unchanged"
    ok[name] = torch.equal(mt[:R_TOT + 1].view(torch.int32), before[:R_TOT + 1].view(torch.int32))
    print(f"[{'PASS' if ok[name] else 'FAIL'}] {name}", flush=True)
    print(f"train.py sha256 {SRC_SHA}", flush=True)
    print("ALL PASS" if all(ok.values()) else "FAIL", flush=True)
    return 0 if all(ok.values()) else 1


# ========================================================================================================== device
def run_device():
    import torch.distributed as dist
    from datetime import timedelta
    dist.init_process_group("neuron")
    rank, Wd = dist.get_rank(), dist.get_world_size()
    ctl = dist.new_group(backend="gloo", timeout=timedelta(seconds=1800))
    dev = torch.device("neuron")
    VERD = {}
    times = {}

    def p0(*a):
        if rank == 0:
            print(*a, flush=True)

    def sync():
        torch.neuron.synchronize()

    def agree(ok_local, what):
        """gloo MAX of the failure flag: on any rank-local failure every rank drains the device and exits nonzero."""
        t = torch.tensor([0 if ok_local else 1], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=ctl)
        if int(t):
            p0(f"[FAIL] {what}: a rank failed; every rank stops")
            p0("FAIL")
            sync()
            sys.stdout.flush()
            sys.exit(3)

    def allmax(x):
        t = torch.tensor([float(x)], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=ctl)
        return float(t)

    def allsum(x):
        t = torch.tensor([float(x)], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=ctl)
        return float(t)

    def verdict(name, okv, detail=""):
        okv = allmax(0.0 if okv else 1.0) == 0.0
        VERD[name] = okv
        p0(f"[{'PASS' if okv else 'FAIL'}] {name} {detail}")

    err = None
    try:
        if Wd != W:
            raise ValueError(f"world {Wd} != {W}")
        man = json.loads((Path(args.cases) / "manifest.json").read_text())
        if man["src_sha256"] != SRC_SHA or tuple(man["tcap"]) != TCAP:
            raise ValueError(f"cases prepared for train.py {man['src_sha256'][:12]} / tcap {man['tcap']}, "
                             f"now {SRC_SHA[:12]} / {TCAP}")
        names = [x for x in (args.only.split(",") if args.only else man["cases"])]
        n = N // C
        M = W * n
        step = make_step(R_TOT)
        g = torch.Generator().manual_seed(100 + rank)
        send8 = (torch.randn(C * M, D, generator=g) * 16).clamp(-200, 200).to(F8)
        send_bf = send8.view(torch.bfloat16).reshape(C * M, D // 2).contiguous()
        m0 = torch.randn(R_TOT + P, D, generator=g) * 0.5
        m0[R_TOT] = 0
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        print(f"[rank {rank}] setup failed\n{err[-3000:]}", flush=True)
    agree(err is None, "setup")
    p0(f"[xolt3 scatter 146] train.py {SRC} sha256 {SRC_SHA}; world {W}, N {N}, K {K}, R_tot {R_TOT}, D {D}, tcap {TCAP}; "
       f"cases {names}")
    recv8 = torch.empty_like(send8)
    for i in range(C):   # the received rows (torch all_to_all per chunk): the reference input
        s = send_bf[i * M:(i + 1) * M].to(dev)
        r = torch.empty_like(s)
        dist.all_to_all_single(r, s)
        recv8[i * M:(i + 1) * M] = r.cpu().view(F8)
    del s, r
    recv_cols = recv8.view(torch.uint8)[:, torch.from_numpy(CHECK_COLS)].view(F8).float()
    st_d = torch.from_numpy(step).reshape(-1, 1).to(dev)
    sets = None
    pkeep = seed = None
    m_d = m0.to(dev)
    rb_d = send_bf.to(dev)
    pad_set = None
    for name in names:
        err = None
        try:
            c = man["cases"][name]
            f = Path(args.cases) / c["file"]
            if hashlib.sha256(f.read_bytes()).hexdigest() != c["sha256"]:
                raise ValueError(f"{f} sha256 mismatch")
            ids = torch.from_numpy(np.load(f))
            if name.endswith("3pass"):
                passes = forced_passes(ids, [tuple(x) for x in c["ranges"]], R_TOT, TCAP, m.xolt3_plan_native, C)
            else:
                passes = m.xolt3_plan_passes(ids, K, R_TOT, TCAP, 3, m.xolt3_plan_native, chunks=C)
            if [[p["lo"], p["hi"]] for p in passes] != c["ranges"]:
                raise ValueError(f"passes {[(p['lo'], p['hi']) for p in passes]} != manifest {c['ranges']}")
            if sets is None:   # the trainer's buffer sets: the all-pad plan at the static capacity, 3 sets + pad set
                pad = m.xolt3_plan_native(torch.full((W * K, N), R_TOT, dtype=torch.int32), ntab=K, R_tot=R_TOT, chunks=C,
                                          tcap=TCAP)
                mk = lambda: {k: torch.as_tensor(np.ascontiguousarray(np.asarray(pad[k]))).to(dev)  # noqa: E731
                              for k in ("spent", "pent", "ptgt")}
                sets = [mk() for _ in range(3)]
                for d in sets:
                    d["pstep"] = torch.zeros(d["ptgt"].shape, dtype=torch.float32, device=dev)
                pad_set = mk()
                pad_set["pstep"] = torch.zeros(pad_set["ptgt"].shape, dtype=torch.float32, device=dev)
                pkeep = torch.zeros(np.asarray(pad["pkeep"]).shape, dtype=torch.float32, device=dev)
                seed = torch.zeros((2, 1), dtype=torch.int32, device=dev)
            holder = type("H", (), {})()
            holder.pdev_sets = sets
            m.XOLT3Trainer._upload(holder, passes, st_d)          # the trainer's exact upload + device pstep gather
            ref = m.xolt3_reference(m0[:, CHECK_COLS], recv_cols, ids, K, step, R_TOT, C)
            upd = (ref - m0[:R_TOT, CHECK_COLS].double()).abs().max().item()
            tol = 2e-6 * ref.abs().max().item() + 4e-6 * upd
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            print(f"[rank {rank}] {name}: preparation failed\n{err[-3000:]}", flush=True)
        agree(err is None, f"{name} preparation")

        def run_passes():
            for i in range(len(passes)):
                m.xolt3_scatter_call(m_d, rb_d, sets[i], pkeep, seed, W, C, 8, 1, i == 0)
        t0 = time.perf_counter()
        m_d.copy_(m0.to(dev))
        rb_d.copy_(send_bf.to(dev))
        sync()
        run_passes()
        sync()
        tc = time.perf_counter() - t0
        err = None
        try:
            bad = int((rb_d.cpu().view(torch.uint8) != recv8.view(torch.uint8)).sum())
            first = m_d.cpu()
            got = first[:, CHECK_COLS]
            e = (got[:R_TOT].double() - ref).abs().max().item()
            nz = float(first[R_TOT].abs().max())
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            print(f"[rank {rank}] {name}: check failed\n{err[-3000:]}", flush=True)
        agree(err is None, f"{name} checks")
        info = f"passes {[(p['lo'], p['hi']) for p in passes]} used {[p['plan']['meta']['used'] for p in passes]}"
        p0(f"  {name}: {info}; first call(s) {tc:.0f} s")
        verdict(f"{name} exchange: rbuf == torch all_to_all (bitwise)", bad == 0, f"byte mismatches {allsum(bad):.0f}")
        verdict(f"{name} {len(passes)}-pass master == fp64 reference, no-key row 0", e <= tol and nz == 0.0,
                f"max|err| {allmax(e):.2e} (tol {tol:.1e}, max|upd| {upd:.2e})")
        m_d.copy_(m0.to(dev))
        rb_d.copy_(send_bf.to(dev))
        sync()
        run_passes()
        sync()
        second = m_d.cpu()
        nd = int((second.view(torch.int32) != first.view(torch.int32)).sum())
        verdict(f"{name} deterministic (second run bitwise, all rows / columns)", nd == 0,
                f"differing {allsum(nd):.0f}")
        m.xolt3_scatter_call(m_d, rb_d, pad_set, pkeep, seed, W, C, 8, 1, 0)   # the update-0 warm-up pass
        sync()
        third = m_d.cpu()
        nw = int((third[:R_TOT + 1].view(torch.int32) != second[:R_TOT + 1].view(torch.int32)).sum())
        verdict(f"{name} all-pad exchange=0 warm-up leaves rows 0..R_tot bitwise unchanged", nw == 0,
                f"differing {allsum(nw):.0f}")
        del first, second, third
        if name in ("real_post", "zipf_post") and "t1" not in times:
            def timed(fn):
                fn()
                sync()
                dist.barrier(group=ctl)
                t = time.perf_counter()
                for _ in range(args.iters):
                    fn()
                sync()
                return allmax((time.perf_counter() - t) / args.iters * 1000)
            times["t1"] = timed(lambda: m.xolt3_scatter_call(m_d, rb_d, sets[0], pkeep, seed, W, C, 8, 1, 1))
            times["t0x"] = timed(lambda: m.xolt3_scatter_call(m_d, rb_d, sets[0], pkeep, seed, W, C, 8, 1, 0))
            times["t2"] = timed(lambda: (m.xolt3_scatter_call(m_d, rb_d, sets[0], pkeep, seed, W, C, 8, 1, 1),
                                         m.xolt3_scatter_call(m_d, rb_d, pad_set, pkeep, seed, W, C, 8, 1, 0)))
            p0(f"[time] {name} at cap {TCAP}: 1 pass (exchange=1) {times['t1']:.2f} ms; exchange=0 pass alone "
               f"{times['t0x']:.2f} ms; 2 passes {times['t2']:.2f} ms per update")
    p0(f"[summary] train.py sha256 {SRC_SHA}; tcap {TCAP}; times {json.dumps({k: round(v, 2) for k, v in times.items()})}")
    allok = bool(VERD) and all(VERD.values())
    p0("ALL PASS" if allok else "FAIL")
    sync()
    dist.barrier(group=ctl)
    sys.stdout.flush()
    sys.exit(0 if allok else 1)


if args.prepare:
    prepare(args.prepare)
elif args.sim:
    sys.exit(run_sim())
else:
    run_device()
