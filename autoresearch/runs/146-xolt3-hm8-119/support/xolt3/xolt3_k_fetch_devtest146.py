"""(146) Device test of run 146's XOLT fetch, from the EXACT run-146 train.py (sha256 printed and recorded): a real
XOLT3Trainer (production tables prev + skip 2,3,4 + ctx 90,736, interleaved, K 5, bf16 fetch copy, acc=3, shifts
(0, 1, 2, 3)) drives its own stage() / prefetch() / finish(), so the fetch is exactly the production call
  xolt3_fetch_sum(rbuf, ids_g, src, ids_dev, XOLT_CHUNKS, XOLT_FENCE, acc=3, shifts=self.shifts)
on the bf16 copy refreshed as finish() refreshes it. The legacy scatter is never called.

Modes (CPU modes refuse to run unless TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2):
  --prepare DIR --tokens TOKDIR   CPU: the in-run ctx selection (CtxSelector, count, updates 0..FREEZE of the real
                                  64-rank stream dumped by test_xolt3_safety.py --capacity) -> DIR/keys.npy + manifest.json
                                  (train.py sha256, keys sha256, token files). Sizing/test input only: no run reads it.
  --sim [--tokens TOKDIR]         CPU: NKI simulator of olt_fetch_sum_rows from train.py (loop=1: no collectives, rbuf chunk
                                  i = this rank's send rows), acc=3, shifts (0,1,2,3), bf16 table, K 5, interleaved ids from
                                  xolt3_rows / xolt3_global (real tokens if given, else zipf; pre- and post-freeze; padding
                                  case), small shapes (W 2, C 2, n 256, D 128), vs xolt3_send_chunk_ref (bytes, rule below).
  --cpu-dry DIR                   CPU: the device worker under gloo world 4 (vocab 2048 -> 512 columns per rank, N 4096 =
                                  4 real rows per rank) with the two kernels replaced by torch emulations of their semantics
                                  (fetch: all-gather + fp8(fp32 sum) + all_to_all; scatter: exchange + xolt3_apply_plan_cpu
                                  per pass): the harness, references, checks and the agreed abort, not the kernels.
  device (torchrun 64 ranks) --cases DIR [--tokens TOKDIR]
Cases: pre (real rows of update 100, ctx before the freeze: every ctx id no key), post (real rows of update FREEZE + 3,
the prepared in-run keys installed as the frozen selection), pad (prev ids of the post batch, every skip / ctx id no key;
direct call with the same arguments except the ids tensors).
Checks per case (PASS criteria; tolerance rule of the existing fetch devtest, not loosened):
  ids_g == the all-gathered ids (exact; for pre/post: == the trainer's gloo-gathered ids_g_host)
  rbuf == fp8(fp32 sum in table order of the K rows of the bf16 copy) of every rank's ids, moved by torch all_to_all
    (bytes: PASS = bitwise, or <= 1e-4 of bytes off by exactly one fp8 step with every mismatch one step; printed)
  determinism over --repeat further calls (bitwise)
  integrated step (pre, post): a synthetic head gradient (fp8 bytes) written into rbuf, then finish() (the planned
    scatter passes + bf16 copy refresh): rbuf == torch all_to_all of the gradient (bitwise), master == fp64 reference
    (2e-6 max|ref| + 4e-6 max|upd|, 48 columns, every row), no-key row 0, copy[:R_tot] == bf16(master[:R_tot]) bitwise;
    post only: a second fetch from the refreshed copy == its reference (same byte rule)
Timing: mean ms per fetch call (max over ranks), --iters calls.
Failure handling: rank-local exceptions are agreed through a gloo MAX all-reduce before the next device collective; on any
failure every rank drains the device and exits nonzero. Final line: ALL PASS or FAIL.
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
ap.add_argument("--prepare", default="")
ap.add_argument("--tokens", default="", help="the real-stream dump (rank*.npy) of test_xolt3_safety.py --capacity")
ap.add_argument("--sim", action="store_true")
ap.add_argument("--cpu-dry", default="", help="CPU: gloo world 4 dry run with this prepared case directory")
ap.add_argument("--cases", default="", help="device: the prepared case directory")
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--dry-rank", type=int, default=-1, help=argparse.SUPPRESS)
args = ap.parse_args()

CPU_MODE = bool(args.prepare or args.sim or args.cpu_dry)
if CPU_MODE and (os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0"
                 or os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn2"):
    sys.exit("CPU modes: set TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2")
import torch  # noqa: E402

V, K = 32768, 5
TABLES = (("prev", 1, V), ("skip", 2, V), ("skip", 3, V), ("skip", 4, V), ("ctx", 2, 90736))
R_TOT = 4 * V + 90736
FREEZE = 200
P = 128
F8 = torch.float8_e4m3fn
ENV = {"R119_XOLT": "1", "R119_XOLT_V3": "1", "R119_XOLT_SKIP": "2,3,4", "R119_XOLT_CTX": "90736",
       "R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_SCATTER": "planned"}
SRC_SHA = hashlib.sha256(SRC.read_bytes()).hexdigest()
CHECK_COLS = np.array(sorted(set(list(range(0, 512, 23)) + [255, 256, 257, 511] + list(range(260, 512, 29)))))[:48]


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


def compare_f8(got_u8, ref_u8):
    """(byte mismatches (+-0 equal), mismatches that are not exactly one fp8 step with the same sign, max |decoded diff|)
    -- the existing fetch devtest's rule, unchanged."""
    a, b = got_u8.int(), ref_u8.int()
    ne = (a != b) & ~(((a & 0x7F) == 0) & ((b & 0x7F) == 0))
    nbad = int(ne.sum())
    if nbad == 0:
        return 0, 0, 0.0
    same_sign = (a & 0x80) == (b & 0x80)
    one = ne & same_sign & ((a - b).abs() == 1)
    far = int((ne & ~one).sum())
    d = (got_u8[ne].view(F8).float() - ref_u8[ne].view(F8).float()).abs().max()
    return nbad, far, float(d)


def bytes_ok(nb, far, total):
    return nb == 0 or (far == 0 and nb / total <= 1e-4)


def zipf(g, n):
    return np.floor(np.exp(g.random(n) * np.log(V + 1.0)) - 1).astype(np.int64).clip(0, V - 1)


# ======================================================================================================= --prepare
def prepare(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = [np.load(Path(args.tokens) / f"rank{r:02d}.npy", mmap_mode="r") for r in range(64)]
    sel = m.CtxSelector(90736, FREEZE, None)
    for u in range(FREEZE + 1):
        for r in range(64):
            sel.observe(np.asarray(tok[r][u]))
    sel.maybe_freeze(FREEZE)
    np.save(out / "keys.npy", sel.keys.numpy())
    man = {"src_sha256": SRC_SHA, "tokens": str(Path(args.tokens).resolve()),
           "keys_sha256": hashlib.sha256((out / "keys.npy").read_bytes()).hexdigest(), "ctx_info": sel.info,
           "pre_update": 100, "post_update": FREEZE + 3}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(f"prepared {out}: keys {man['keys_sha256'][:12]}, coverage {sel.info['observed_coverage']:.6f}, train.py "
          f"{SRC_SHA}", flush=True)


# =========================================================================================================== --sim
def run_sim():
    import ml_dtypes
    import nki
    bf = ml_dtypes.bfloat16
    Ws, Cs, n, D = 2, 2, 256, 128
    Ns = Cs * n
    g = np.random.default_rng(11)
    if args.tokens:
        raw = [np.asarray(np.load(Path(args.tokens) / f"rank{r:02d}.npy", mmap_mode="r")[FREEZE + 3])[:1, :Ns]
               for r in range(Ws)]
    else:
        raw = [zipf(g, Ns).reshape(1, Ns) for _ in range(Ws)]
    x = [torch.from_numpy(r.astype(np.int64).reshape(1, Ns)) for r in raw]
    sel = m.CtxSelector(90736, 0, None)
    for xx in x:
        sel.observe(xx.numpy())
    sel.maybe_freeze(0)
    t32 = (torch.randn(R_TOT + P, D, generator=torch.Generator().manual_seed(5)) * 3.0).clamp(-32, 32)
    t32[R_TOT] = 0.0
    t32[R_TOT + 1:] = 777.0
    tb16 = t32.to(torch.bfloat16)
    ok = {}
    for case, keys in (("pre-freeze", None), ("post-freeze", sel.keys), ("padding", "pad")):
        ids = []
        for xx in x:
            gl = m.xolt3_global(m.xolt3_rows(xx, TABLES, None if keys == "pad" else keys), TABLES, "interleaved", R_TOT)
            gl = gl.reshape(K, -1)
            if keys == "pad":
                gl[1:] = R_TOT
            ids.append(gl.to(torch.int32))
        ids_all = torch.cat(ids)
        viol = sum(m.xolt3_check_interleaved(i, (0, 1, 2, 3), R_TOT) for i in ids)
        for rank in range(Ws):
            rbuf = np.zeros((Cs * Ws * n, D // 2), dtype=bf)
            t0 = time.time()
            nki.simulate(m.olt_fetch_sum_rows[2])(rbuf, ids_all.numpy().copy(), tb16.float().numpy().astype(bf),
                                                  ids[rank].numpy().copy(), Cs, K, 3, 0, 1, 4, 1, 3, 1, (0, 1, 2, 3), 0)
            got = torch.from_numpy(rbuf.view(np.uint8).copy()).reshape(Cs * Ws * n, D)
            nb = far = 0
            dm = 0.0
            for i in range(Cs):
                ref = m.xolt3_send_chunk_ref(tb16, ids_all.long(), K, i, n).view(torch.uint8)
                b_, f_, d_ = compare_f8(got[i * Ws * n:(i + 1) * Ws * n], ref)
                nb, far, dm = nb + b_, far + f_, max(dm, d_)
            name = f"sim {case} rank {rank} (acc=3, bf16, K 5)"
            ok[name] = bytes_ok(nb, far, got.numel()) and viol == 0
            print(f"[{'PASS' if ok[name] else 'FAIL'}] {name}: byte mismatches {nb} (not one step {far}, max |diff| {dm:g}) "
                  f"of {got.numel()}; interleaved-contract violations {viol}; {time.time() - t0:.0f} s", flush=True)
    print(f"train.py sha256 {SRC_SHA}", flush=True)
    print("ALL PASS" if all(ok.values()) else "FAIL", flush=True)
    return 0 if all(ok.values()) else 1


# =================================================================================================== device / dry
def run_worker(cases_dir, dry):
    import torch.distributed as dist
    from datetime import timedelta
    if dry:
        dist.init_process_group("gloo")
        dev = torch.device("cpu")
    else:
        dist.init_process_group("neuron")
        dev = torch.device("neuron")
    rank, W = dist.get_rank(), dist.get_world_size()
    ctl = dist.new_group(backend="gloo", timeout=timedelta(seconds=1800))
    B = 4 if dry else 16
    vocab = 512 * W
    N = B * 1024
    C = m.XOLT_CHUNKS
    n = N // C
    M = W * n
    D = vocab // W
    VERD = {}
    times = {}

    def p0(*a):
        if rank == 0:
            print(*a, flush=True)

    def sync():
        if not dry:
            torch.neuron.synchronize()

    def red(x, op):
        t = torch.tensor([float(x)], dtype=torch.float64)
        dist.all_reduce(t, op=op, group=ctl)
        return float(t)

    def agree(ok_local, what):
        if red(0.0 if ok_local else 1.0, dist.ReduceOp.MAX):
            p0(f"[FAIL] {what}: a rank failed; every rank stops")
            p0("FAIL")
            sync()
            sys.stdout.flush()
            sys.exit(3)

    def verdict(name, okv, detail=""):
        okv = red(0.0 if okv else 1.0, dist.ReduceOp.MAX) == 0.0
        VERD[name] = okv
        p0(f"[{'PASS' if okv else 'FAIL'}] {name} {detail}")

    def a2a_u8(send_u8):
        """this rank's received rows [W*n, D] of a CPU byte send buffer (torch all_to_all), as CPU uint8."""
        s = send_u8.contiguous().view(torch.bfloat16)
        if dry:
            parts = [torch.empty_like(s) for _ in range(W)]
            dist.all_gather(parts, s, group=ctl)
            return torch.cat([q.view(W, n, D // 2)[rank] for q in parts]).view(torch.uint8)
        s = s.to(dev)
        r = torch.empty_like(s)
        dist.all_to_all_single(r, s)
        return r.cpu().view(torch.uint8)

    fetch_calls = []
    if dry:   # torch emulations of the two kernels' semantics (the harness check; the kernels run on the device only)
        def fetch_emu(rbuf, ids_g, table, ids_local, chunks, fence, acc=-1, shifts=(), **kw):
            fetch_calls.append((acc, tuple(shifts), chunks, fence, table.data_ptr()))
            parts = [torch.empty_like(ids_local) for _ in range(W)]
            dist.all_gather(parts, ids_local.contiguous(), group=ctl)
            ids_g.copy_(torch.cat(parts))
            ru = rbuf.view(torch.uint8).view(C * M, D)
            for i in range(C):
                ru[i * M:(i + 1) * M] = a2a_u8(m.xolt3_send_chunk_ref(table, ids_g.long(), K, i, n).view(torch.uint8))

        def scatter_emu(master, rbuf, d, pkeep, seed, world, chunks, tb, fence, exchange):
            ru = rbuf.view(torch.uint8).view(C * M, D)
            if exchange:
                for i in range(C):
                    ru[i * M:(i + 1) * M] = a2a_u8(ru[i * M:(i + 1) * M].clone())
            Lc = 2
            meta = {"S": 8, "tb": tb, "Lc": Lc, "merged": 0,
                    "NB": [d["spent"].shape[0] // (Lc * P), d["pent"].shape[0] // (Lc * P)]}
            plan = {"spent": d["spent"].numpy(), "pent": d["pent"].numpy(), "ptgt": d["ptgt"].numpy(),
                    "pkeep": pkeep.numpy(), "meta": meta}
            m.xolt3_apply_plan_cpu(master.numpy(), ru.view(F8).float().numpy(), plan, d["pstep"].numpy())
        m.xolt3_fetch_sum = fetch_emu
        m.xolt3_scatter_call = scatter_emu
    else:
        orig_fetch = m.xolt3_fetch_sum

        def fetch_rec(rbuf, ids_g, table, ids_local, chunks, fence, acc=-1, shifts=(), **kw):
            fetch_calls.append((acc, tuple(shifts), chunks, fence, table.data_ptr()))
            return orig_fetch(rbuf, ids_g, table, ids_local, chunks, fence, acc=acc, shifts=shifts, **kw)
        m.xolt3_fetch_sum = fetch_rec
    legacy = []
    if hasattr(m, "olt_exchange_scatter_apply"):
        m.olt_exchange_scatter_apply = {2: lambda *a, **k: legacy.append(1)}

    err = None
    tr = None
    try:
        if not dry and W != 64:
            raise ValueError(f"world {W} != 64")
        man = json.loads((Path(cases_dir) / "manifest.json").read_text())
        if man["src_sha256"] != SRC_SHA:
            raise ValueError(f"cases prepared for train.py {man['src_sha256'][:12]}, now {SRC_SHA[:12]}")
        kf = Path(cases_dir) / "keys.npy"
        if hashlib.sha256(kf.read_bytes()).hexdigest() != man["keys_sha256"]:
            raise ValueError("keys.npy sha256 mismatch")
        keys = torch.from_numpy(np.load(kf))
        tok = np.load(Path(args.tokens or man["tokens"]) / f"rank{rank:02d}.npy", mmap_mode="r")
        x_pre = torch.from_numpy(np.asarray(tok[man["pre_update"]][:B]).astype(np.int64))
        x_post = torch.from_numpy(np.asarray(tok[man["post_update"]][:B]).astype(np.int64))
        tr = m.XOLT3Trainer(TABLES, vocab, dev, N)
        if dry:
            tr.v4 = True
            tr._alloc_v4()
        prod = (tr.fetch_acc == 3 and tr.fetch_src == "bf16" and tr.copy is not None and tr.src is tr.copy
                and tr.shifts == (0, 1, 2, 3) and tr.layout == "interleaved" and tr.K == K and tr.rows == R_TOT
                and tr.cols == D and tr.v4 and tr.planned)
        if not prod:
            raise ValueError(f"not the production fetch: acc {tr.fetch_acc} src {tr.fetch_src} shifts {tr.shifts}")
        g = torch.Generator().manual_seed(100 + rank)
        m0 = (torch.randn(R_TOT + P, D, generator=g) * 3.0).clamp(-32, 32)
        m0[R_TOT:] = 0.0
        tr.master.copy_(m0.to(dev))
        tr.refresh_copy()                                        # finish()'s copy refresh
        with torch.no_grad():
            tr.copy[R_TOT + 1:] = 777.0                          # scratch rows: never read by the fetch
        send8 = (torch.randn(C * M, D, generator=g) * 16).clamp(-200, 200).to(F8)   # synthetic head gradient bytes
        send_u8 = send8.view(torch.uint8)
        idx = torch.zeros(B, 1024, dtype=torch.int32, device=dev)
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        print(f"[rank {rank}] setup failed\n{err[-3000:]}", flush=True)
    agree(err is None, "setup")
    p0(f"[xolt3 fetch 146] train.py {SRC} sha256 {SRC_SHA}; world {W}, N {N}, K {K}, R_tot {R_TOT}, D {D}, "
       f"{'CPU DRY RUN (kernels emulated)' if dry else 'device'}; production fetch acc {tr.fetch_acc} src {tr.fetch_src} "
       f"shifts {tr.shifts}")
    recv_g = torch.cat([a2a_u8(send_u8[i * M:(i + 1) * M]) for i in range(C)])     # the gradient as received
    recv_cols = recv_g.view(F8)[:, torch.from_numpy(CHECK_COLS)].float()

    def fetch_call(ids_g, ids_local):   # the exact argument list of XOLT3Trainer.prefetch
        m.xolt3_fetch_sum(tr.rbuf, ids_g, tr.src, ids_local, m.XOLT_CHUNKS, m.XOLT_FENCE, acc=3, shifts=tr.shifts)

    def check_rbuf(name, ids_all):
        err = None
        try:
            got = tr.rbuf.cpu().view(torch.uint8).view(C * M, D).clone()
            table = tr.copy.cpu().clone()
            nb = far = 0
            dm = 0.0
            for i in range(C):
                ref = a2a_u8(m.xolt3_send_chunk_ref(table, ids_all.long(), K, i, n).view(torch.uint8))
                b_, f_, d_ = compare_f8(got[i * M:(i + 1) * M], ref)
                nb, far, dm = nb + b_, far + f_, max(dm, d_)
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            print(f"[rank {rank}] {name}: reference failed\n{err[-3000:]}", flush=True)
        agree(err is None, f"{name} reference")
        nbt, fart = red(nb, dist.ReduceOp.SUM), red(far, dist.ReduceOp.SUM)
        tot = C * M * D * W
        verdict(f"{name}: rbuf == fp8(fp32 sum of the K bf16-copy rows) moved by all_to_all", bytes_ok(nbt, fart, tot),
                f"byte mismatches {nbt:.0f} ({nbt / tot:.2e}), not one fp8 step {fart:.0f}, max |diff| "
                f"{red(dm, dist.ReduceOp.MAX):g}")
        return got

    def determinism(name, ids_g, ids_local, first):
        flips = 0
        for _ in range(args.repeat):
            fetch_call(ids_g, ids_local)
            sync()
            flips += int((tr.rbuf.cpu().view(torch.uint8).view(C * M, D) != first).sum())
        verdict(f"{name}: deterministic over {args.repeat} repeats (bitwise)", flips == 0,
                f"flipped bytes {red(flips, dist.ReduceOp.SUM):.0f}")

    for case in ("pre", "post", "pad"):
        err = None
        try:
            if case == "post":   # the in-run selection (prepared) installed as the frozen keys
                tr.ctx.keys = keys.clone()
                tr.ctx.frozen = True
            if case in ("pre", "post"):
                tr.stage(x_pre if case == "pre" else x_post, 1.0)      # production host work + plan upload
                ids_all = tr.ids_g_host.clone()
                ids_g, ids_local = tr.ids_g, tr.ids_dev
            else:
                loc = tr.ids_dev.cpu().clone()
                loc[1:] = R_TOT                                         # every skip / ctx id no key
                parts = [torch.empty_like(loc) for _ in range(W)]
                dist.all_gather(parts, loc, group=ctl)
                ids_all = torch.cat(parts)
                ids_local = loc.to(dev)
                ids_g = torch.zeros((W * K, N), dtype=torch.int32, device=dev)
            viol = m.xolt3_check_interleaved(ids_all.view(W, K, N)[rank], (0, 1, 2, 3), R_TOT)
            if viol:
                raise ValueError(f"{viol} interleaved-contract violations")
            nfc = len(fetch_calls)
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            print(f"[rank {rank}] {case}: preparation failed\n{err[-3000:]}", flush=True)
        agree(err is None, f"{case} preparation")
        t0 = time.perf_counter()
        if case in ("pre", "post"):
            tr.prefetch(idx)                                            # THE production launch
        else:
            fetch_call(ids_g, ids_local)
        sync()
        tc = time.perf_counter() - t0
        ok_call = len(fetch_calls) == nfc + 1 and fetch_calls[-1][:4] == (3, (0, 1, 2, 3), m.XOLT_CHUNKS, m.XOLT_FENCE) \
            and fetch_calls[-1][4] == tr.copy.data_ptr()
        verdict(f"{case}: one fetch launch with the production arguments (acc 3, shifts (0,1,2,3), chunks "
                f"{m.XOLT_CHUNKS}, fence {m.XOLT_FENCE}, src = the bf16 copy)", ok_call, f"first call {tc:.1f} s")
        bad_ids = int((ids_g.cpu() != ids_all).sum())
        verdict(f"{case}: ids_g == the all-gathered ids (exact)", bad_ids == 0,
                f"mismatches {red(bad_ids, dist.ReduceOp.SUM):.0f}")
        first = check_rbuf(case, ids_all)
        determinism(case, ids_g, ids_local, first)
        if "t" not in times and case == "post":
            fetch_call(ids_g, ids_local)
            sync()
            dist.barrier(group=ctl)
            t = time.perf_counter()
            for _ in range(args.iters):
                fetch_call(ids_g, ids_local)
            sync()
            times["t"] = red((time.perf_counter() - t) / args.iters * 1000, dist.ReduceOp.MAX)
            p0(f"[time] production fetch (K 5, acc 3, bf16 copy): {times['t']:.2f} ms per call")
        if case == "pad":
            continue
        # integrated step: the head's gradient into rbuf, then finish() (scatter passes + copy refresh)
        err = None
        try:
            before = tr.master.cpu().clone()
            step = tr.step_dev.cpu().reshape(-1).numpy().copy()
            tr.rbuf.view(torch.uint8).view(C * M, D).copy_(send_u8.to(dev))
            tr.pending = True
            npass = tr.n_passes
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            print(f"[rank {rank}] {case}: integrated-step preparation failed\n{err[-3000:]}", flush=True)
        agree(err is None, f"{case} integrated-step preparation")
        tr.finish(1.0)
        sync()
        err = None
        try:
            after = tr.master.cpu().clone()
            cp = tr.copy.cpu().clone()
            rb_bad = int((tr.rbuf.cpu().view(torch.uint8).view(C * M, D) != recv_g).sum())
            ref = m.xolt3_reference(before[:, CHECK_COLS], recv_cols, ids_all, K, step, R_TOT, C)
            upd = (ref - before[:R_TOT, CHECK_COLS].double()).abs().max().item()
            tol = 2e-6 * ref.abs().max().item() + 4e-6 * upd
            e = (after[:R_TOT, CHECK_COLS].double() - ref).abs().max().item()
            nz = float(after[R_TOT].abs().max())
            cbad = int((cp[:R_TOT].view(torch.int16) != after[:R_TOT].to(torch.bfloat16).view(torch.int16)).sum())
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            print(f"[rank {rank}] {case}: integrated-step check failed\n{err[-3000:]}", flush=True)
        agree(err is None, f"{case} integrated-step checks")
        verdict(f"{case} step: finish() exchange: rbuf == torch all_to_all of the gradient (bitwise)", rb_bad == 0,
                f"byte mismatches {red(rb_bad, dist.ReduceOp.SUM):.0f}; {npass} pass(es)")
        verdict(f"{case} step: master == fp64 reference, no-key row 0", e <= tol and nz == 0.0,
                f"max|err| {red(e, dist.ReduceOp.MAX):.2e} (tol {tol:.1e}, max|upd| {upd:.2e})")
        verdict(f"{case} step: bf16 copy == bf16(master) (bitwise)", cbad == 0,
                f"differing {red(cbad, dist.ReduceOp.SUM):.0f}")
        if case == "post":
            tr.staged = True                                            # same update's ids: no new stage()
            tr.prefetch(idx)
            sync()
            check_rbuf("post, from the refreshed copy", ids_all)
    verdict("legacy scatter never called", not legacy)
    p0(f"[summary] train.py sha256 {SRC_SHA}; times {json.dumps({k: round(v, 2) for k, v in times.items()})}")
    allok = bool(VERD) and all(VERD.values())
    p0("ALL PASS" if allok else "FAIL")
    sync()
    dist.barrier(group=ctl)
    sys.stdout.flush()
    sys.exit(0 if allok else 1)


def launch_dry(cases_dir):
    """the gloo world-4 dry run: four processes of this script (rank env as torchrun sets it)."""
    import subprocess
    procs = []
    for r in range(4):
        e = {**os.environ, "RANK": str(r), "LOCAL_RANK": str(r), "WORLD_SIZE": "4", "MASTER_ADDR": "127.0.0.1",
             "MASTER_PORT": "29915"}
        procs.append(subprocess.Popen([sys.executable, __file__, "--cpu-dry", cases_dir, "--dry-rank", str(r),
                                       "--repeat", "1", "--iters", "1"] + (["--tokens", args.tokens] if args.tokens else []),
                                      env=e))
    codes = [p.wait(timeout=1800) for p in procs]
    print(f"dry-run exit codes {codes}", flush=True)
    return 0 if set(codes) == {0} else 1


if args.prepare:
    prepare(args.prepare)
elif args.sim:
    sys.exit(run_sim())
elif args.cpu_dry and args.dry_rank < 0:
    sys.exit(launch_dry(args.cpu_dry))
elif args.cpu_dry:
    run_worker(args.cpu_dry, True)
else:
    run_worker(args.cases, False)
