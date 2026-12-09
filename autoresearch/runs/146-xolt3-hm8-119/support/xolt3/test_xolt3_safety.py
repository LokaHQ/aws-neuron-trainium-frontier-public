"""(146) CPU safety checks of run 146's XOLT v3 planned scatter (exact source: ../../train.py). Device-free.

  source ~/frontier-env.sh
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2
  python3 test_xolt3_safety.py [--quick] [--no-main]   # S1-S9 below; exit 0 only if every check passes
  python3 test_xolt3_safety.py --capacity DIR          # S0: real-token post-freeze capacity usage (sizing only)

S0  (--capacity) capacity of the production plan from REAL training rows: the stream packer _stream_rows of this train.py
    with the parent's data switches (support/parent/fp8x2ng-01.env `common`) for 64 ranks x (FREEZE + 1 + post) updates of
    16 x 1024 tokens (prepare's reader, shards 00000-06499), the exact in-run ctx selection (CtxSelector, count, the
    batches of updates 0..FREEZE), then the per-core super-tile use of every update's plan before / after the freeze.
    This sizes a static shape only: nothing it computes is read by a run.
S1  multi-pass planner (xolt3_plan_passes): every (rank, position, table) entry in exactly one pass, spans broken at a pass
    boundary become plain entries, overflow beyond P raises XoltPlanOverflow; numpy and native planners byte-identical
    per pass (normal, skewed, repeated, no-key, ctx-heavy ids).
S2  CPU emulation of the kernel phase 2 (xolt3_apply_plan_cpu) over all passes == fp64 dense reference (tolerance of the
    scatter devtest: 2e-6 max|ref| + 4e-6 max|upd|), no-key row exactly 0, for 1..P passes.
S3  the all-pad warm-up plan leaves master rows [0, R_tot] bitwise unchanged (pads: slot 255 / mask 0, scratch targets,
    step 0); the zero-master clamp warm-up is a bitwise no-op.
S4  XOLT3Trainer (world 1 and gloo world 4): stage()/finish() planned multi-pass == dense reference; passes agreed.
S5  gloo world 4 failure injection on one rank (planner exception, overflow beyond P, preparation failure): every rank
    raises XoltStageAbort from the same stage, no device dispatch (plan upload / scatter call) after the failure, every
    worker exits nonzero within the timeout.
S6  legacy scatter unreachable: device-mode XOLT3Trainer never calls olt_exchange_scatter_apply (through stage overflow,
    update 0, multi-pass); R119_XOLT_SCATTER=legacy on device ranks is rejected; "tight" capacity rejected.
S7  (unless --no-main) main() over gloo world 4 on CPU with a tiny model: an injected one-rank planner failure makes every
    rank exit nonzero, no final.pt, no plan application after the failing stage.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0" or os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn2":
    sys.exit("set TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 (never open /dev/neuron*)")

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent
SRC = RUN / "train.py"
REPO = RUN.parent.parent.parent
SRC_SHA = hashlib.sha256(SRC.read_bytes()).hexdigest()
RESULTS = {}


def check(name, ok, detail=""):
    RESULTS[name] = {"pass": bool(ok), "detail": detail}
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def load(name, env=None):
    """train.py as a fresh module under `env` (every R119_* switch cleared first)."""
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]:
        del os.environ[k]
    os.environ.update(env or {})
    spec = importlib.util.spec_from_file_location(name, str(SRC))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# production stack (run 146): prev + skip 2,3,4 (interleaved 4*tok + k) + 90,736 ctx rows; 64 ranks x 16384 positions
V = 32768
PROD_TABLES = (("prev", 1, V), ("skip", 2, V), ("skip", 3, V), ("skip", 4, V), ("ctx", 2, 90736))
PROD_W, PROD_N, PROD_C = 64, 16384, 16
PROD_R = 4 * V + 90736
FREEZE = 200


def parent_data_env():
    """the parent's data switches (support/parent/fp8x2ng-01.env: `common`), no XOLT, no device-only switches."""
    txt = (RUN / "support" / "parent" / "fp8x2ng-01.env").read_text()
    line = [ln for ln in txt.splitlines() if ln.startswith("common=")][0]
    env = {}
    for kv in line.split("=", 1)[1].strip().strip('"').split():
        k, v = kv.split("=", 1)
        env[k] = v
    env["R119_MASK"] = ""
    return env


# ------------------------------------------------------------------------------------------------------------- S0
def _dump_rank(args):
    rank, out, updates = args
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank % 8), WORLD_SIZE=str(PROD_W))
    path = Path(out) / f"rank{rank:02d}.npy"
    if path.exists():
        return rank, 0.0
    t0 = time.time()
    m = load(f"cap{rank}", parent_data_env())
    tok = m.ensure_tokenizer(build_if_missing=False)
    rows = m._stream_rows(tok, 16, m.SEQ_LEN, 2, 128)
    arr = np.empty((updates, 16, m.SEQ_LEN), dtype=np.int32)
    for u in range(updates):
        arr[u] = next(rows)[0].numpy()
    np.save(str(path) + ".tmp.npy", arr)
    os.replace(str(path) + ".tmp.npy", path)
    return rank, time.time() - t0


def s0_capacity(out, post=12, procs=32):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    updates = FREEZE + 1 + post
    t0 = time.time()
    todo, live = list(range(PROD_W)), {}
    while todo or live:   # one process per rank (the reader forks its own miner: no daemonic pool)
        while todo and len(live) < procs:
            r = todo.pop(0)
            live[r] = subprocess.Popen([sys.executable, __file__, "--dump-rank", str(r), str(out), str(updates)])
        for r, p in list(live.items()):
            if p.poll() is not None:
                if p.returncode:
                    raise RuntimeError(f"rank {r} dump failed rc {p.returncode}")
                print(f"  rank {r} dumped ({time.time() - t0:.0f} s)", flush=True)
                del live[r]
        time.sleep(1)
    print(f"S0 rows dumped in {time.time() - t0:.0f} s", flush=True)
    m = load("cap_an", {"R119_XOLT": "1", "R119_XOLT_V3": "1", "R119_XOLT_SKIP": "2,3,4", "R119_XOLT_CTX": "90736",
                        "R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_SCATTER": "planned"})
    toks = [np.load(out / f"rank{r:02d}.npy", mmap_mode="r") for r in range(PROD_W)]
    sel = m.CtxSelector(90736, FREEZE, None)
    for u in range(FREEZE + 1):          # stage u observes update u's batch; the freeze runs at stage FREEZE
        for r in range(PROD_W):
            sel.observe(np.asarray(toks[r][u]))
    sel.maybe_freeze(FREEZE)
    info = sel.info
    print(f"S0 ctx selection: {json.dumps({k: info[k] for k in ('selected', 'threshold_count', 'top_count', 'observed_coverage', 'positions_global')})}", flush=True)
    bound = m.xolt3_capacity(PROD_W, PROD_N, 5, PROD_R, 8, 8, 0)
    planner = m.xolt3_plan_native
    rep = {"src_sha256": SRC_SHA, "ctx": {k: info[k] for k in ("selected", "threshold_count", "top_count",
                                                              "observed_coverage", "positions_global")},
           "bound_split0": list(bound), "updates": {}}
    for u in [0, 1, 100, FREEZE - 1] + list(range(FREEZE, FREEZE + 1 + post)):
        keys = sel.keys if u >= FREEZE else None
        glob = []
        for r in range(PROD_W):
            x = torch.from_numpy(np.asarray(toks[r][u])).long()
            loc = m.xolt3_rows(x, PROD_TABLES, keys)
            glob.append(m.xolt3_global(loc, PROD_TABLES, "interleaved", PROD_R).reshape(5, -1).to(torch.int32))
        ids = torch.cat(glob)
        t1 = time.time()
        pl = planner(ids, ntab=5, R_tot=PROD_R, chunks=PROD_C, S=8, tb=8, split=1, oob=0, tcap=bound)
        mt = pl["meta"]
        ctx_ent = int((ids.view(PROD_W, 5, -1)[:, 4] < PROD_R).sum())
        row = {"used": mt["used"], "span_entries": mt["span_entries"], "span_members": mt["span_members"],
               "plain_entries": mt["plain_entries"], "ctx_entries": ctx_ent, "plan_ms": round((time.time() - t1) * 1e3)}
        rep["updates"][u] = row
        print(f"  update {u}: {json.dumps(row)}", flush=True)
    post_used = [rep["updates"][u]["used"] for u in range(FREEZE, FREEZE + 1 + post)]
    rep["max_post"] = [max(max(x[0]) for x in post_used), max(max(x[1]) for x in post_used)]
    pre_used = [rep["updates"][u]["used"] for u in (0, 1, 100, FREEZE - 1)]
    rep["max_pre"] = [max(max(x[0]) for x in pre_used), max(max(x[1]) for x in pre_used)]
    (out / f"capacity-{SRC_SHA[:12]}.json").write_text(json.dumps(rep, indent=1))
    print(f"S0 max per-core use: pre-freeze {rep['max_pre']}, post-freeze {rep['max_post']} (span, plain); "
          f"bound without halving {list(bound)}", flush=True)
    return rep


# ------------------------------------------------------------------------------------------------------------- shared
ENV_PROD = {"R119_XOLT": "1", "R119_XOLT_V3": "1", "R119_XOLT_SKIP": "2,3,4", "R119_XOLT_CTX": "90736",
            "R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_SCATTER": "planned"}
F8 = torch.float8_e4m3fn
TOKENS_DIR = None   # --tokens DIR: S0's dumped real rows (rank*.npy) for the real-token cases


def _zipf_tokens(g, n, vocab=V):
    return np.floor(np.exp(g.random(n) * np.log(vocab + 1.0)) - 1).astype(np.int64).clip(0, vocab - 1)


def _batches(kind, W=PROD_W, B=16, T=1024, seed=7):
    """per-rank token batches [W][B, T] int64 of one update."""
    g = np.random.default_rng(seed)
    out = []
    for j in range(W):
        if kind == "zipf":
            x = _zipf_tokens(g, B * T)
        elif kind == "skew1":          # every token the same: every span in one block, every ctx id in one row
            x = np.full(B * T, 5, dtype=np.int64)
        elif kind == "skewhalf":       # the first 3/4 of every row one token, the rest zipf
            x = _zipf_tokens(g, B * T).reshape(B, T)
            x[:, :3 * T // 4] = 5
            x = x.reshape(-1)
        elif kind == "repeat":         # a short pattern repeated: heavily repeated ids in every table
            x = np.tile(np.array([17, 4093, 17, 4093, 911], dtype=np.int64), B * T // 5 + 1)[:B * T]
        elif kind == "ctxheavy":       # a 2000-token alphabet: most order-2 contexts selected (coverage ~1)
            x = g.integers(0, 2000, B * T)
        elif kind == "real":
            arr = np.load(Path(TOKENS_DIR) / f"rank{j:02d}.npy", mmap_mode="r")
            x = np.asarray(arr[FREEZE + 3]).astype(np.int64).reshape(-1)
        else:
            raise ValueError(kind)
        out.append(torch.from_numpy(x.reshape(B, T).copy()))
    return out


def _keys_for(m, batches, n=90736):
    sel = m.CtxSelector(n, 0, None)
    for x in batches:
        sel.observe(x.numpy())
    sel.maybe_freeze(0)
    return sel.keys


def _real_keys(m):
    sel = m.CtxSelector(90736, FREEZE, None)
    for u in range(FREEZE + 1):
        for r in range(PROD_W):
            sel.observe(np.asarray(np.load(Path(TOKENS_DIR) / f"rank{r:02d}.npy", mmap_mode="r")[u]))
    sel.maybe_freeze(FREEZE)
    return sel.keys


def _ids(m, batches, tables, keys, layout="interleaved"):
    R = sum(t[2] for t in tables)
    K = len(tables)
    glob = [m.xolt3_global(m.xolt3_rows(x, tables, keys), tables, layout, R).reshape(K, -1).to(torch.int32)
            for x in batches]
    return torch.cat(glob).contiguous()


def _make_step(R, seed=11):
    g = np.random.default_rng(seed)
    c = np.floor(np.exp(g.random(R) * np.log(600.0)))
    s = np.zeros(R + 128, np.float32)
    s[:R] = -1.0 / ((1.0 + np.minimum(c, 512.0)) * 128.0)
    return s


def _apply_passes(m, master, recv, passes, step, R):
    for p in passes:
        pl = {k: (np.asarray(v) if hasattr(v, "shape") else v) for k, v in p["plan"].items()}
        ps = m.xolt3_plan_step(pl["ptgt"], step, R)
        m.xolt3_apply_plan_cpu(master, recv, pl, ps)
    return master


def _same_passes(a, b):
    if len(a) != len(b):
        return False
    for p, q in zip(a, b):
        if (p["lo"], p["hi"]) != (q["lo"], q["hi"]) or p["plan"]["meta"]["used"] != q["plan"]["meta"]["used"]:
            return False
        for k in ("spent", "pent", "ptgt", "pkeep"):
            if not np.array_equal(np.asarray(p["plan"][k]).view(np.uint8), np.asarray(q["plan"][k]).view(np.uint8)):
                return False
    return True


# ---------------------------------------------------------------------------------------------------------- S1-S3
def s123_planner(quick=False):
    m = load("x146_plan", ENV_PROD)
    R, K, W, N, C = PROD_R, 5, PROD_W, PROD_N, PROD_C
    D = 8
    tc = m.xolt3_static_capacity("", W, N, K, R)
    check("S1 default static capacity", tc == (960, 704), f"{tc}")
    g = torch.Generator().manual_seed(3)
    recv = (torch.randn(C * W * (N // C), D, generator=g) * 16).clamp(-200, 200).to(F8).float().numpy()
    m0 = (torch.randn(R + 128, D, generator=g) * 0.5).numpy()
    m0[R] = 0.0
    step = _make_step(R)
    cases = []
    zb = _batches("zipf")
    zkeys = _keys_for(m, zb)
    cases += [("zipf pre-freeze", _ids(m, zb, PROD_TABLES, None), tc, 3, 1),
              ("zipf post-freeze", _ids(m, zb, PROD_TABLES, zkeys), tc, 3, 1)]
    if TOKENS_DIR:
        rb = _batches("real")
        cases.append(("real post-freeze (update FREEZE+3, in-run selection)", _ids(m, rb, PROD_TABLES, _real_keys(m)),
                      tc, 3, 1))
    sk = _batches("skew1")
    skeys = _keys_for(m, sk)
    cases += [("skew1 (one token) post-freeze", _ids(m, sk, PROD_TABLES, skeys), tc, 3, 2),
              ("skew1 at caps (384, 704): 4 passes", _ids(m, sk, PROD_TABLES, skeys), (384, 704), 4, 4),
              ("skewhalf post-freeze", _ids(m, _batches("skewhalf"), PROD_TABLES, skeys), tc, 3, None)]
    rp = _batches("repeat")
    cases.append(("repeated ids post-freeze", _ids(m, rp, PROD_TABLES, _keys_for(m, rp)), tc, 3, None))
    cb = _batches("ctxheavy")
    cases.append(("ctx-heavy (coverage ~1) post-freeze", _ids(m, cb, PROD_TABLES, _keys_for(m, cb)), tc, 3, None))
    cases.append(("no key anywhere", torch.full((W * K, N), R, dtype=torch.int32), tc, 3, 1))
    if quick:
        cases = [c for c in cases if c[0].startswith(("zipf post", "skew1 (", "no key"))]
    seen = set()
    for name, ids, cap, P, want in cases:
        t0 = time.time()
        pn = m.xolt3_plan_passes(ids, K, R, cap, P, m.xolt3_plan_native, chunks=C)
        t1 = time.time()
        pp = m.xolt3_plan_passes(ids, K, R, cap, P, m.xolt3_plan, chunks=C)
        seen.add(len(pn))
        valid = int((ids < R).sum())
        got = sum(p["plan"]["meta"]["span_members"] + p["plan"]["meta"]["plain_entries"] for p in pn)
        cover = [(p["lo"], p["hi"]) for p in pn]
        contiguous = cover[0][0] == 0 and cover[-1][1] == N and all(a[1] == b[0] for a, b in zip(cover, cover[1:]))
        check(f"S1 [{name}] passes {len(pn)} (P {P}, cap {cap}): native == numpy byte-identical per pass; entries "
              f"{got} == valid {valid}; ranges partition [0, N)",
              _same_passes(pn, pp) and got == valid and contiguous and (want is None or len(pn) == want),
              f"ranges {cover}; used {[p['plan']['meta']['used'] for p in pn]}; native {1e3 * (t1 - t0):.0f} ms")
        if len(pn) > 1:
            one = m.xolt3_plan(ids, K, R, C, tcap=m.xolt3_capacity(W, N, K, R, 8, 8, 0))["meta"]
            sp = sum(p["plan"]["meta"]["span_members"] for p in pn)
            check(f"S1 [{name}] spans cut at a pass boundary become plain entries",
                  sp <= one["span_members"] and got == one["span_members"] + one["plain_entries"],
                  f"span members {sp} (one plan {one['span_members']}), total {got}")
        ref = m.xolt3_reference(m0, recv, ids, K, step, R, C)
        upd = float((ref - torch.from_numpy(m0[:R]).double()).abs().max())
        tol = 2e-6 * float(ref.abs().max()) + 4e-6 * upd
        out = _apply_passes(m, m0.copy(), recv, pn, step, R)
        err = float((torch.from_numpy(out[:R]).double() - ref).abs().max())
        check(f"S2 [{name}] {len(pn)}-pass emulation == fp64 reference; no-key row 0",
              err <= tol and float(np.abs(out[R]).max()) == 0.0, f"max|err| {err:.2e} (tol {tol:.1e}, max|upd| {upd:.2e})")
    if not quick:
        check("S1 pass counts covered (1, 2 and >= 3)", {1, 2} <= seen and max(seen) >= 3, f"{sorted(seen)}")
    ids = _ids(m, sk, PROD_TABLES, skeys)
    try:
        m.xolt3_plan_passes(ids, K, R, (384, 704), 3, m.xolt3_plan_native, chunks=C)
        over = False
    except m.XoltPlanOverflow as e:
        over = "more than 3 passes" in str(e)
    check("S1 more than P passes raises XoltPlanOverflow", over)
    # S3: the all-pad warm-up plan and the clamp warm-up
    pad = m.xolt3_plan_native(torch.full((W * K, N), R, dtype=torch.int32), ntab=K, R_tot=R, chunks=C, tcap=tc)
    padn = m.xolt3_plan(torch.full((W * K, N), R, dtype=torch.int32), K, R, C, tcap=tc)
    sp = np.asarray(pad["spent"]).view(np.uint32)
    pe = np.asarray(pad["pent"]).view(np.uint32)
    pt = np.asarray(pad["ptgt"]).astype(np.int64)
    ps = m.xolt3_plan_step(pt, step, R)
    struct = (bool(((sp >> 28) == 0).all()) and bool((((pe >> 21) & 255) == 255).all()) and bool((pt >= R + 1).all())
              and bool((pt < R + 128).all()) and float(np.abs(ps).max()) == 0.0
              and _same_passes([dict(lo=0, hi=N, plan=pad)], [dict(lo=0, hi=N, plan=padn)]))
    mm = (np.random.default_rng(5).standard_normal((R + 128, D)) * 3).astype(np.float32)
    mm[R] = 0.0
    before = mm.copy()
    m.xolt3_apply_plan_cpu(mm, recv, {k: (np.asarray(v) if hasattr(v, "shape") else v) for k, v in pad.items()},
                           np.zeros_like(ps))
    check("S3 all-pad plan: mask 0 / slot 255 / scratch targets / step 0; rows 0..R_tot bitwise unchanged",
          struct and np.array_equal(mm[:R + 1].view(np.uint32), before[:R + 1].view(np.uint32)),
          f"ptgt range [{pt.min()}, {pt.max()}], R_tot {R}")
    z = torch.zeros(R + 128, D)
    z[:R].clamp_(-32.0, 32.0)
    check("S3 clamp warm-up on zero masters is a bitwise no-op", torch.equal(z.view(torch.int32),
                                                                            torch.zeros(R + 128, D).view(torch.int32)))
    for spec, ok in (("tight", False), ("960,700", False), ("8,8", True)):
        try:
            m.xolt3_static_capacity(spec, W, N, K, R)
            res = True
        except ValueError:
            res = False
        check(f"S6 R119_XOLT_PLAN_TCAP={spec!r} {'accepted' if ok else 'rejected'}", res == ok)
    try:
        load("x146_tight", {**ENV_PROD, "R119_XOLT_PLAN_TCAP": "tight"})
        rej = False
    except ValueError:
        rej = True
    check("S6 module import rejects R119_XOLT_PLAN_TCAP=tight", rej)
    src = SRC.read_text()
    calls = [ln for ln in src.splitlines() if "olt_exchange_scatter_apply[" in ln]
    check("S6 the legacy kernel olt_exchange_scatter_apply is launched nowhere in train.py (static)", not calls, f"{calls}")


# ------------------------------------------------------------------------------------------------------- S4 / S5
TAB4 = (("prev", 1, 32), ("skip", 2, 32), ("skip", 3, 32), ("skip", 4, 32), ("ctx", 2, 64))
W4, V4, B4, T4 = 4, 256, 4, 1024
N4 = B4 * T4
ENV4 = {"R119_XOLT": "1", "R119_XOLT_V3": "1", "R119_XOLT_SKIP": "2,3,4", "R119_XOLT_CTX": "64",
        "R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_SCATTER": "planned", "R119_XOLT_PLAN_TCAP": "8,8",
        "R119_XOLT_CTX_FREEZE": "1", "R119_XOLT_FP8": "1", "R119_XOLT_LR": "0.9"}


def _b4(rank, u, kind="small"):
    g = torch.Generator().manual_seed(1000 * u + rank)
    if kind == "skew":             # one order-2 context pair (4, 5) everywhere: every ctx id in two rows
        return torch.tensor([4, 5], dtype=torch.int64).repeat(B4, T4 // 2)
    x = torch.randint(0, 32, (B4, T4), generator=g)
    x[:, 5:40] = torch.tensor([4, 5] * 17 + [4])
    return x


def _s4_worker(rank, port, out, env):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(W4),
                      LOCAL_RANK=str(rank))
    import torch.distributed as dist
    dist.init_process_group("gloo", rank=rank, world_size=W4)
    res = {"ok": [], "passes": []}
    try:
        m = load("x146_w4", env)
        tr = m.XOLT3Trainer(TAB4, V4, torch.device("cpu"), N4)
        R, cols = tr.rows, V4 // W4
        full = torch.cat([torch.randn(R, V4, generator=torch.Generator().manual_seed(5)) * 2, torch.zeros(128, V4)])
        tr.master.copy_(full[:, rank * cols:(rank + 1) * cols])
        tr.refresh_copy()
        refm = full.clone()
        for u in range(3):
            x = _b4(rank, u)
            tr.stage(x, 1.0)
            tr.torch_rows(x)
            ids_all = tr.ids_all.clone()
            dz = torch.randn(N4, V4, generator=torch.Generator().manual_seed(900 + 10 * u + rank)) * 1e-2
            tr.torch_grad(dz)
            step = tr.step_dev.clone()
            tr.finish(1.0)
            for r in range(W4):
                gr = torch.randn(N4, V4, generator=torch.Generator().manual_seed(900 + 10 * u + r)) * 1e-2
                q = m.xolt_fp8_round(gr * tr.gscale)
                for k in range(len(TAB4)):
                    idk = ids_all[r, k].long()
                    refm.index_add_(0, idk, q * step[idk])
            res["ok"].append(bool(torch.allclose(tr.master, refm[:, rank * cols:(rank + 1) * cols], rtol=1e-5, atol=1e-6))
                             and float(tr.master[R].abs().max()) == 0.0)
            res["passes"].append(tr.n_passes)
        # S6: legacy scatter on device ranks is refused before any allocation (fake neuron device, v4 world 4)
        class _Dev:
            type = "neuron"
        m.XOLT_SCATTER = "legacy"
        m._NKI_AVAILABLE = True
        try:
            m.XOLT3Trainer(TAB4, 2048, _Dev(), N4)                  # 512 columns per rank: the v4 tiling holds
            res["legacy_refused"] = False
        except ValueError as e:
            res["legacy_refused"] = "SCATTER=planned" in str(e)
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()
    Path(out, f"s4-{rank}.json").write_text(json.dumps(res))
    dist.barrier()
    dist.destroy_process_group()


def _run_workers(target, args_fn, timeout=300):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=target, args=args_fn(r)) for r in range(W4)]
    t0 = time.time()
    for p in ps:
        p.start()
    for p in ps:
        p.join(max(1.0, timeout - (time.time() - t0)))
    alive = [p.is_alive() for p in ps]
    for p in ps:
        if p.is_alive():
            p.kill()
            p.join()
    return [p.exitcode for p in ps], alive, time.time() - t0


def s4_world4(tmp):
    codes, alive, dt = _run_workers(_s4_worker, lambda r: (r, 29861, tmp, ENV4))
    res = [json.loads(Path(tmp, f"s4-{r}.json").read_text()) if Path(tmp, f"s4-{r}.json").exists() else {"error": "none"}
           for r in range(W4)]
    errs = [x.get("error") for x in res if x.get("error")]
    if errs:
        print(errs[0][-3000:])
    check("S4 gloo world 4, TCAP 8,8: multi-pass planned scatter == dense reference on every rank, every update",
          not errs and all(all(x["ok"]) and len(x["ok"]) == 3 for x in res) and not any(alive) and set(codes) == {0},
          f"passes per update {[x.get('passes') for x in res]}, {dt:.0f} s")
    check("S4 passes agreed and >= 2 at least once", not errs and all(x["passes"] == res[0]["passes"] for x in res)
          and max(res[0]["passes"]) >= 2, f"{res[0].get('passes')}")
    check("S6 R119_XOLT_SCATTER=legacy refused on (fake) device ranks before any allocation",
          not errs and all(x.get("legacy_refused") for x in res))


def _s5_worker(rank, port, out, env, mode):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(W4),
                      LOCAL_RANK=str(rank))
    import torch.distributed as dist
    ev = []
    res = {"events": ev, "abort": None}
    try:
        dist.init_process_group("gloo", rank=rank, world_size=W4)
        m = load("x146_s5", env)
        tr = m.XOLT3Trainer(TAB4, V4, torch.device("cpu"), N4)
        # device mode on the CPU: the v4 buffers (plan sets, pkeep, seed) and every device dispatch recorded
        tr.v4 = True
        tr._alloc_v4()
        m.xolt3_scatter_call = lambda *a, **k: ev.append(["scatter", tr.updates, int(a[-1])])
        m.xolt3_fetch_sum = lambda *a, **k: ev.append(["fetch", tr.updates])

        def legacy(*a, **k):
            ev.append(["LEGACY", tr.updates])
        if hasattr(m, "olt_exchange_scatter_apply"):
            m.olt_exchange_scatter_apply = {2: legacy}
        up = tr._upload
        tr._upload = lambda passes, sd: (ev.append(["upload", tr.stage_count, len(passes)]), up(passes, sd))
        st = tr.stage
        FAIL = 3

        def stage(x, lrm=1.0):
            ev.append(["stage_enter", tr.stage_count])
            if tr.stage_count == FAIL:
                if mode == "prep" and rank == 2:
                    x = x[:, :7]                                         # malformed batch on one rank
                if mode == "overflow":
                    x = _b4(rank, 99, "skew")                            # needs 2 passes; P = 1 on every rank
            return st(x, lrm)
        tr.stage = stage
        pp = m.xolt3_plan_passes

        def planner(*a, **k):
            if tr.stage_count == FAIL and mode == "planner" and rank == 1:
                raise RuntimeError("injected planner failure")
            if tr.stage_count == FAIL and mode == "overflow1" and rank == 1:
                raise m.XoltPlanOverflow("injected one-rank overflow")
            return pp(*a, **k)
        m.xolt3_plan_passes = planner
        dg = m.xolt3_passes_digest
        m.xolt3_passes_digest = lambda p: dg(p) + (1 if (tr.stage_count == FAIL and mode == "disagree" and rank == 3)
                                                   else 0)
        if mode == "ctxfreeze" and rank == 1:
            mf = tr.ctx.maybe_freeze

            def bad_freeze(u):
                if u >= tr.ctx.freeze_update:
                    raise MemoryError("injected failure inside the ctx freeze")
                return mf(u)
            tr.ctx.maybe_freeze = bad_freeze
        idx = torch.zeros(B4, T4, dtype=torch.int32)
        tr.stage(_b4(rank, 0))                                     # main(): update 0's host work before the loop
        for step in range(6):
            tr.prefetch(idx)
            tr.pending = True
            tr.finish(1.0)
            tr.stage(_b4(rank, step + 1), 1.0)                    # main(): the next update's host work
        res["abort"] = "none"
    except Exception as e:  # noqa: BLE001
        res["abort"] = f"{type(e).__name__}: {e}"
        Path(out, f"s5-{mode}-{rank}.json").write_text(json.dumps(res))
        raise
    Path(out, f"s5-{mode}-{rank}.json").write_text(json.dumps(res))


def s5_failures(tmp):
    codes, alive, dt = _run_workers(_s5_worker, lambda r: (r, 29869, tmp, {**ENV4, "R119_XOLT_PLAN_TCAP": "16,16"}, "warm"),
                                    timeout=240)
    res = [json.loads(Path(tmp, f"s5-warm-{r}.json").read_text()) if Path(tmp, f"s5-warm-{r}.json").exists()
           else {"events": [], "abort": "no record"} for r in range(W4)]
    ok = set(codes) == {0} and all(x["abort"] == "none" for x in res)
    for x in res:
        sc = [e for e in x["events"] if e[0] == "scatter"]
        ok &= [e[2] for e in sc if e[1] == 0] == [1, 0]                       # update 0: exchange pass + warm-up
        ok &= all([e[2] for e in sc if e[1] == u] == [1] for u in range(1, 6))  # then one exchange per update
        ok &= not any(e[0] == "LEGACY" for e in x["events"])
        ok &= all(e[2] == 1 for e in x["events"] if e[0] == "upload")
    check("S6 caps 16,16 (one pass): update 0 = exchange pass + exchange=0 all-pad warm-up, updates 1-5 one exchange, "
          "no legacy call, every worker exits 0", ok and not any(alive), f"exit codes {codes}; rank 0 "
          f"{[e for e in res[0]['events'] if e[0] == 'scatter']}")
    modes = {"planner": {}, "overflow1": {}, "prep": {}, "disagree": {},
             "overflow": {"R119_XOLT_PLAN_PASSES": "1", "R119_XOLT_PLAN_TCAP": "16,8"},
             "ctxfreeze": {"R119_XOLT_CTX_FREEZE": "3"}}
    for i, (mode, extra) in enumerate(modes.items()):
        env = {**ENV4, **extra}
        codes, alive, dt = _run_workers(_s5_worker, lambda r: (r, 29871 + i, tmp, env, mode), timeout=240)
        res = [json.loads(Path(tmp, f"s5-{mode}-{r}.json").read_text()) if Path(tmp, f"s5-{mode}-{r}.json").exists()
               else {"events": [], "abort": "no record"} for r in range(W4)]
        aborts = [x["abort"] for x in res]
        same_stage = all(a and a.startswith("XoltStageAbort: xolt3 stage 3") for a in aborts)
        clean = True
        for x in res:
            evs = x["events"]
            k = max([i for i, e in enumerate(evs) if e[0] == "stage_enter" and e[1] == 3] or [-1])
            clean &= k >= 0 and k == len(evs) - 1          # nothing at all after entering the failing stage
            clean &= not any(e[0] == "LEGACY" for e in evs)
        check(f"S5 [{mode}] every worker exits nonzero within the timeout, all from stage 3 with XoltStageAbort, no "
              f"upload / scatter / fetch after the failure, no legacy call",
              not any(alive) and all(c not in (0, None) for c in codes) and same_stage and clean,
              f"exit codes {codes}, {dt:.0f} s; {aborts[0][:150] if aborts[0] else None}")


# ------------------------------------------------------------------------------------------------------------- S7
RUNNER7 = r'''
import json, os, sys, importlib.util
src, out, fail_rank, fail_stage = os.environ["X146_SRC"], sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
spec = importlib.util.spec_from_file_location("trainmod", src)
m = importlib.util.module_from_spec(spec)
sys.modules["trainmod"] = m
spec.loader.exec_module(m)
orig = m.build_config
m.build_config = lambda depth=None, n_embd=None: orig(depth=4, n_embd=128)   # depth 2 leaves skip_weights unused
m.HOSTMEM_HEADS = ()
rank = int(os.environ["RANK"])
log = open(os.path.join(out, f"events-{rank}.jsonl"), "a")
ap = m.xolt3_apply_plan_cpu
def apply(*a, **k):
    log.write(json.dumps(["apply", m._XOLT_TRAIN.updates, m._XOLT_TRAIN.stage_count]) + "\n"); log.flush()
    return ap(*a, **k)
m.xolt3_apply_plan_cpu = apply
pp = m.xolt3_plan_passes
def planner(*a, **k):
    sc = m._XOLT_TRAIN.stage_count
    log.write(json.dumps(["plan", sc]) + "\n"); log.flush()
    if rank == fail_rank and sc == fail_stage:
        raise RuntimeError("injected planner failure (S7)")
    return pp(*a, **k)
m.xolt3_plan_passes = planner
sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", "4", "--device-batch-size", "2",
            "--global-batch-tokens", str(4 * 2 * m.SEQ_LEN), "--max-train-seconds", "600", "--out-dir", out]
m.main()
'''


def s7_main(tmp):
    out = Path(tmp, "s7")
    out.mkdir(parents=True, exist_ok=True)
    rp = Path(tmp, "runner7.py")
    rp.write_text(RUNNER7)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("R119_", "R97_"))}
    env.update({"R119_XOLT": "1", "R119_XOLT_V3": "1", "R119_XOLT_PREV": "1", "R119_XOLT_CTX": "512",
                "R119_XOLT_CTX_FREEZE": "2", "R119_XOLT_SCATTER": "planned", "OMP_NUM_THREADS": "4",
                "X146_SRC": str(SRC), "PYTHONPATH": f"{REPO}:{env.get('PYTHONPATH', '')}",
                "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29891", "WORLD_SIZE": "4"})
    procs = []
    t0 = time.time()
    for r in range(4):
        e = {**env, "RANK": str(r), "LOCAL_RANK": str(r)}
        procs.append(subprocess.Popen([sys.executable, str(rp), str(out), "1", "4"], env=e, cwd=str(REPO),
                                      stdout=open(out / f"log-{r}.txt", "w"), stderr=subprocess.STDOUT))
    codes = []
    for p in procs:
        try:
            codes.append(p.wait(timeout=max(1, 900 - (time.time() - t0))))
        except subprocess.TimeoutExpired:
            p.kill()
            codes.append(None)
    logs = [(out / f"log-{r}.txt").read_text() for r in range(4)]
    evs = [[json.loads(ln) for ln in (out / f"events-{r}.jsonl").read_text().splitlines()]
           if (out / f"events-{r}.jsonl").exists() else [] for r in range(4)]
    abort = all("XoltStageAbort: xolt3 stage 4: failure on ranks [1]" in lg for lg in logs)
    late = [e for ev in evs for e in ev if e[0] == "apply" and e[2] > 4]
    applied = [sorted({e[1] for e in ev if e[0] == "apply"}) for ev in evs]
    ok = (all(c not in (0, None) for c in codes) and abort and not late and not (out / "final.pt").exists()
          and all(a == [0, 1, 2, 3] for a in applied))
    check("S7 main() gloo world 4: injected one-rank planner failure at stage 4 -> every rank exits nonzero with the "
          "agreed XoltStageAbort, no plan applied after it, no final.pt", ok,
          f"exit codes {codes}, {time.time() - t0:.0f} s; updates applied per rank {applied}")
    if not ok:
        for r in range(4):
            print(f"--- rank {r} log tail\n{logs[r][-2500:]}")


def main():
    global TOKENS_DIR
    if "--tokens" in sys.argv:
        TOKENS_DIR = sys.argv[sys.argv.index("--tokens") + 1]
    torch.set_num_threads(8)
    print(f"test_xolt3_safety on {SRC} sha256 {SRC_SHA}", flush=True)
    tmp = tempfile.mkdtemp(prefix="x146safety-", dir=os.environ.get("TMPDIR") or None)
    try:
        s123_planner(quick="--quick" in sys.argv)
        s4_world4(tmp)
        s5_failures(tmp)
        if "--no-main" not in sys.argv:
            s7_main(tmp)
    except Exception:  # noqa: BLE001
        check("harness completed", False, traceback.format_exc()[-3000:])
    out = Path(tmp, "results.json")
    out.write_text(json.dumps({"src_sha256": SRC_SHA, "results": RESULTS}, indent=1))
    n_bad = sum(not r["pass"] for r in RESULTS.values())
    print(f"{len(RESULTS) - n_bad}/{len(RESULTS)} passed; results {out}; train.py sha256 {SRC_SHA}", flush=True)
    print("ALL PASS" if RESULTS and not n_bad else "FAIL", flush=True)
    return 0 if RESULTS and not n_bad else 1


if __name__ == "__main__" and "--dump-rank" in sys.argv:
    i = sys.argv.index("--dump-rank")
    torch.set_num_threads(2)
    _dump_rank((int(sys.argv[i + 1]), sys.argv[i + 2], int(sys.argv[i + 3])))
    sys.exit(0)
if __name__ == "__main__" and "--capacity" in sys.argv:
    torch.set_num_threads(8)
    s0_capacity(sys.argv[sys.argv.index("--capacity") + 1])
    sys.exit(0)
if __name__ == "__main__":
    sys.exit(main())
