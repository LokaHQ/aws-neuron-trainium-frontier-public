"""CPU checks of run 146's canonical train.py (R119_XOLT_V3: the multi-table stack) and inference.py. Device-free:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2 are set here before torch is imported, and the
spawned workers / main() subprocesses inherit them. Exit status 0 only if every check passed (1 otherwise).
  source ~/frontier-env.sh; python3 autoresearch/runs/146-xolt3-hm8-119/support/xolt3/test_xolt3.py [--main]
  [--t5-interleaved] [--t5-eval]   (--t5-eval re-scores an earlier T5 final.pt: set XOLT3_CHECK_DIR to that scratch dir)
Sources (no live aliases): SRC = run 146 train.py, INF = run 146 inference.py, BASE = the T1/T4 reference build
artifacts/sources/train_xolt2h-87eba35f.py (snapshot of taskmix/train_xolt2h.py, sha256 checked). Scratch:
$XOLT3_CHECK_DIR, default /mnt/frontier-data/frontier-tmp/146-host-<UTC time>/; the export tests' HOSTMEM_SHM_ROOT is a
fresh /dev/shm/146-host-<UTC time>/ (production's tmpfs), removed at the end. The sha256 of every source is recorded at
the start and the end (a source edited during the run fails the run) in <scratch>/test_xolt3.json.
T1  R119_XOLT_V3 unset: bitwise train_xolt2h (tiny GPT loss / grads / eval logits / state_dict keys / saved config);
    static warnings = the base's minus its known __import__() (fixed in run 146), nothing new; with R119_XOLT=1 only
    (xolt2 mode) the training head, its table gradient block and the SGD step equal train_xolt2h's.
T2  world 1, fp8 emulation off, tables prev + skip2 + skip3 + ctx: key rows (shift, causal ctx lookup); the training
    head == autograd of the dense scoring model (loss, backbone grads); finish() == master - s_hit * (sum over hits of
    dz) per table row with s_hit = lr_kind * lrm / (n0 + max(min(C, H), hits)); no-key row unchanged; hit EMA + cap
    over two updates; repeated updates lower the loss.
T3  world 4 over gloo, fp8 emulation on: the order-2 context selection (identical keys on every rank == the exact
    global top-n); exchanged rows == fp8(sum_k table[id_k]); the scatter-apply == a dense reference over all ranks
    (torch path + stacked; planned + interleaved at the default static capacity). Run 146 removed PLAN_TCAP=tight.
T4  (--main) off main(): per-step losses == train_xolt2h's main() while the lrm histories agree.
T5  (--main) main() with prev + skip 2 + ctx 512 + the n-gram store: export -> final.pt -> load_for_eval; xolt_weight and
    xolt_ctx_keys stored; scoring == softcap(raw + sum of table rows); causal and batch independent with the mixture
    on; checkpoint_size_report: tables credited as parameters, ctx keys counted as stored data, within 1 GiB.
T6  (--main) R119_XOLT_SCREEN_STEPS exit with the stack.
T7  world 4 over gloo, full-vocabulary prev + skip2 tables + 64 ctx rows, both layouts: the distributed export (column
    blocks into one /dev/shm file) -> the main()'s checkpoint entries (xolt_checkpoint_state) and save_checkpoint ->
    inference.py load_for_eval: saved keys / dtypes / shapes; trained rows == bf16 of the fp32 masters bitwise; no-key row
    all zero bits although the masters' no-key and scratch rows are nonzero; the scoring model adopts the memory-mapped
    tensors (no copy, no dtype change); full logits (fp32) == softcap(raw + sum_k fp32(bf16 master row)) of an
    independent key/layout reference; causal prefix (future tokens perturbed); batch invariance (permuted batch, rows
    scored singly); state preserved (the trusted evaluator's snapshot) and the trusted validate_inference_behavior;
    prepare.checkpoint_size_report. Failure agreement: one rank's injected failure in each export phase (rank 0
    fallocate ENOSPC, rank 3 wrong block shape, rank 2 memmap I/O error) raises on every rank within 60 s, and close()
    leaves no file behind.
T8  scoring host sum (xolt3_host_sum, every chunk size, 1 and 4 threads) and xolt3_add_rows == the previous scoring
    arithmetic (W[ids].float().sum(0) added to the logits) bitwise, on adversarial rows (signed zeros, exact
    cancellations, magnitudes 1e-30..1e30, repeated ids, the no-key row, all-no-key positions)."""
import os

for _k, _v in (("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"), ("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")):
    if os.environ.get(_k, _v) != _v:
        raise SystemExit(f"{_k}={os.environ[_k]!r}: these checks must run with {_k}={_v} (never on the device)")
    os.environ[_k] = _v

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]                                   # autoresearch/runs/146-xolt3-hm8-119
REPO = RUN.parents[2]
SRC = str(RUN / "train.py")
INF = str(RUN / "inference.py")
BASE = str(RUN / "artifacts" / "sources" / "train_xolt2h-87eba35f.py")
BASE_SHA256 = "87eba35f8a4071c05f321304deef8aa5b0101512c96d85098cd407c1e3702568"
_TS = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
# the spawned workers re-import this module: they inherit the parent's scratch / shm directories through the environment
os.environ.setdefault("XOLT3_CHECK_DIR", f"/mnt/frontier-data/frontier-tmp/146-host-{_TS}")
os.environ.setdefault("XOLT3_SHM_DIR", f"/dev/shm/146-host-{_TS}")
SCR = os.environ["XOLT3_CHECK_DIR"]
SHM = os.environ["XOLT3_SHM_DIR"]
RESULTS = {}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {str(Path(p).relative_to(REPO)): sha256(p) for p in (SRC, INF, BASE, __file__)}


def load(path, name, env=None):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]:
        del os.environ[k]
    os.environ.update(env or {})
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check(name, ok, detail=""):
    RESULTS[name] = {"pass": bool(ok), "detail": detail}
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tiny_cfg(m, seq=64, **kw):
    return m.GPTConfig(sequence_len=seq, vocab_size=32768, n_layer=2, n_head=2, n_embd=128, **kw)


RUNNER = r'''
import importlib.util, os, sys
src, out, secs = os.environ["XB_SRC"], sys.argv[1], sys.argv[2]   # the build path never on the command line
spec = importlib.util.spec_from_file_location("trainmod", src)
m = importlib.util.module_from_spec(spec)
sys.modules["trainmod"] = m
spec.loader.exec_module(m)
orig = m.build_config
m.build_config = lambda depth=None, n_embd=None: orig(depth=2, n_embd=128)
m.HOSTMEM_HEADS = ()
sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", "1", "--device-batch-size", "2",
            "--global-batch-tokens", str(2 * m.SEQ_LEN), "--max-train-seconds", secs, "--out-dir", out]
m.main()
'''


def run_main(src, out, env, secs):
    """main() of `src` on a tiny CPU config (depth 2, width 128, batch 2, world 1) in a subprocess."""
    os.makedirs(out, exist_ok=True)
    rp = os.path.join(SCR, "runner.py")
    open(rp, "w").write(RUNNER)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("R119_", "R97_"))}
    e.update(env)
    e["PYTHONPATH"] = str(REPO) + ":" + e.get("PYTHONPATH", "")
    e["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"            # never open /dev/neuron*
    e["XB_SRC"] = src
    t0 = time.time()
    p = subprocess.run([sys.executable, rp, out, str(secs)], env=e, capture_output=True, text=True, cwd=str(REPO))
    log = p.stdout + p.stderr
    open(os.path.join(out, "stdout.log"), "w").write(log)
    losses = {int(a): (float(b), float(c)) for a, b, c in
              re.findall(r"^step (\d+) \| loss ([\d.]+) \| lrm ([\d.]+)", log, re.M)}
    return p.returncode, losses, log, time.time() - t0


# ----------------------------------------------------------------------------------------------------------------- T1
def t1_off():
    a = load(BASE, "x2h")
    b = load(SRC, "x3h_off")
    check("T1 switch off by default", not b.XOLT3 and b.XOLT_TABLES == () and b.build_config().xolt_tables == ())
    outs = []
    for m in (a, b):
        torch.manual_seed(0)
        model = m.GPT(tiny_cfg(m))
        model.init_weights()
        x = torch.randint(0, 32768, (2, 64), generator=torch.Generator().manual_seed(1))
        y = torch.randint(0, 32768, (2, 64), generator=torch.Generator().manual_seed(2))
        loss = model(x, y)
        loss.backward()
        g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        model.eval()
        with torch.no_grad():
            lg = model(x)
        outs.append((loss.detach(), g, lg, set(model.state_dict()), m._fp8h_config_dict(m.build_config())))
    check("T1 off == xolt2h bitwise (loss, grads, eval logits, state_dict keys, saved config)",
          all(torch.equal(outs[0][i], outs[1][i]) for i in range(3)) and outs[0][3] == outs[1][3] and outs[0][4] == outs[1][4])
    sys.path.insert(0, str(REPO))
    import prepare
    known = "forbidden call: __import__()"
    wa = [w.split(": ", 1)[-1] for w in prepare._python_submission_warnings(Path(BASE))]
    wb = [w.split(": ", 1)[-1] for w in prepare._python_submission_warnings(Path(SRC))]
    check("T1 static submission warnings: the base's minus its __import__() (fixed in run 146), nothing new",
          wb == [w for w in wa if w != known] and known not in wb, f"base {wa}; run 146 {wb}")
    # xolt2 mode (R119_XOLT=1, no V3) in both builds: same head loss, table gradient and step
    res = []
    for path, name in ((BASE, "x2h_v2"), (SRC, "x3h_v2")):
        m = load(path, name, dict(R119_XOLT="1", R119_XOLT_FP8="0"))
        cfg = tiny_cfg(m, xolt_rows=4096)
        m.XOLT_EXTERNAL = True
        torch.manual_seed(0)
        tm = m.GPT(cfg)
        tm.init_weights()
        tr = m.XOLTrainer(4096, tm.lm_head.weight.shape[0], torch.device("cpu"), 128)
        m._XOLT_TRAIN = tr
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            tr.master.copy_(torch.randn(tr.master.shape, generator=g) * 0.3)
            tr.table[:4096].copy_(tr.master)
        x = torch.randint(0, 4096, (2, 64), generator=g)
        y = torch.randint(0, 32768, (2, 64), generator=g)
        tr.prefetch(x)
        loss = tm(x, y)
        loss.backward()
        tr.finish(0.5)
        res.append((loss.detach(), tr.master.clone()))
        m._XOLT_TRAIN = None
    check("T1 xolt2 mode identical in both builds (head loss, table after one step)",
          torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1]))


# ----------------------------------------------------------------------------------------------------------------- T2
TAB2 = (("prev", 1, 4096), ("skip", 2, 4096), ("skip", 3, 4096), ("ctx", 2, 64))
ENV2 = dict(R119_XOLT="1", R119_XOLT_V3="1", R119_XOLT_FP8="0", R119_XOLT_FETCH="fp32", R119_XOLT_LR="0.7", R119_XOLT_N0="2.0",
            R119_XOLT_LR_SKIP="0.5", R119_XOLT_LR_CTX="1.5", R119_XOLT_HCAP="3", R119_XOLT_HCAP_CTX="3", R119_XOLT_SKIP="2,3", R119_XOLT_CTX="64")


def _s_hit(m, tables, counts, c_prev, lrm, layout="stacked"):
    lr = torch.zeros(sum(t[2] for t in tables), dtype=torch.float64)
    for t, (base, stride, phase) in zip(tables, m.xolt3_layout(tables, layout)):
        lr[base + stride * torch.arange(t[2]) + phase] = 0.7 * (0.5 if t[0] == "skip" else 1.5 if t[0] == "ctx" else 1.0)
    n = counts[:sum(t[2] for t in tables)].double()
    c = torch.minimum(c_prev + n, torch.full_like(n, 3.0))
    return lr * lrm / (torch.maximum(c, n) + 2.0), c


def t2_world1(layout="stacked"):
    m = load(SRC, "x3h_w1_" + layout, {**ENV2, "R119_XOLT_LAYOUT": layout})
    gen = torch.Generator().manual_seed(11)
    x = torch.randint(0, 4096, (2, 64), generator=gen)
    x[0, 10:20] = torch.tensor([5, 9] * 5)                    # a repeated order-2 context
    x[1, 30:36] = 7
    y = torch.randint(0, 32768, (2, 64), generator=gen)
    # key rows
    keys_all = m.ctx_keys_of(x).reshape(-1)
    u, c = torch.unique(keys_all[keys_all >= 0], return_counts=True)
    sel = torch.sort(u[torch.argsort(c, descending=True, stable=True)[:64]]).values.to(torch.int32)
    rows = m.xolt3_rows(x, TAB2, sel)
    ok_shift = torch.equal(rows[1][:, 1:], x[:, :-1]) and bool((rows[1][:, 0] == -1).all()) and \
        torch.equal(rows[2][:, 2:], x[:, :-2]) and bool((rows[2][:, :2] == -1).all())
    x2 = x.clone()
    x2[:, 40:] = torch.flip(x2[:, 40:], dims=[1])
    rows2 = m.xolt3_rows(x2, TAB2, sel)
    hit = rows[3] >= 0
    ok_ctx = bool((rows[3][:, 0] == -1).all()) and torch.equal(rows[3][:, :40], rows2[3][:, :40]) and int(hit.sum()) > 0 \
        and bool((sel.long()[rows[3][hit]] == m.ctx_keys_of(x)[hit]).all())
    check("T2 key rows: skip shifts (t-1, t-2), causal ctx lookup, no key at the row start", ok_shift and ok_ctx,
          f"ctx hits {int(hit.sum())} of {hit.numel()}")
    cfg = tiny_cfg(m, xolt_rows=sum(t[2] for t in TAB2), xolt_tables=TAB2, xolt_layout=layout)
    m.XOLT_EXTERNAL = True
    torch.manual_seed(0)
    tm = m.GPT(cfg)
    tm.init_weights()
    V = tm.lm_head.weight.shape[0]
    tr = m.XOLT3Trainer(TAB2, V, torch.device("cpu"), 2 * 64)
    m._XOLT_TRAIN = tr
    R = tr.rows
    with torch.no_grad():
        tr.master[:R].copy_(torch.randn(R, V, generator=gen) * 0.3)
    tr.ctx.keys, tr.ctx.frozen = sel, True
    tr.stage(x, 0.5)
    if layout == "interleaved":   # the fetch agent's acc=3 id contract
        nv = m.xolt3_check_interleaved(tr.cur_ids, tr.shifts, tr.rows)
        check("[interleaved] T2 staged ids satisfy the acc=3 contract (xolt3_check_interleaved)", nv == 0,
              f"violations {nv}; shifts {tr.shifts}; fetch acc {tr.fetch_acc}")
    loss = tm(x, y)
    loss.backward()
    m.XOLT_EXTERNAL = False
    m._XOLT_TRAIN = None
    sm = m.GPT(cfg)
    sm.init_weights()
    sd = {**tm.state_dict(), "xolt_host.weight": tr.master[:R + 1].to(torch.bfloat16), "xolt_host.keys": sel}
    sm.load_state_dict(sd, strict=True)
    sm.xolt_host.weight = torch.nn.Parameter(tr.master[:R + 1].clone())   # row R: the zero no-key row
    ref = sm(x, y)
    ref.backward()
    m._XOLT_TRAIN = tr
    gb = {n: p.grad for n, p in tm.named_parameters() if p.grad is not None}
    gr = {n: p.grad for n, p in sm.named_parameters() if p.grad is not None and n != "xolt_host.weight"}
    check(f"[{layout}] " + "T2 loss == dense autograd", abs(loss.item() - ref.item()) < 1e-5, f"{loss.item():.6f} vs {ref.item():.6f}")
    check(f"[{layout}] " + "T2 backbone gradients == dense autograd",
          set(gb) == set(gr) and all(torch.allclose(gb[n], gr[n], rtol=1e-4, atol=1e-6) for n in gb))
    gW = sm.xolt_host.weight.grad[:R]                                          # d(mean loss)/d(table row), all tables
    counts = tr.counts.clone()
    s_hit, c1 = _s_hit(m, TAB2, counts, torch.zeros(R, dtype=torch.float64), 0.5, layout)
    w0 = tr.master.clone()
    tr.finish(0.5)
    exp = w0[:R] - (s_hit[:, None] * (2 * 64)).float() * gW          # sum over hits of dz = N * d(mean loss)/d(row)
    err = float((tr.master[:R] - exp).abs().max())
    check(f"[{layout}] " + "T2 scatter-apply == master - s_hit * sum_hits dz (every table's rows; lr per kind, cap, n0)",
          err <= 1e-5 * float(exp.abs().max()) and float(tr.master[R:].abs().sum()) == 0.0
          and torch.allclose(tr.hits, c1), f"max err {err:.2e}; rows hit {int((counts[:R] > 0).sum())}")
    # second update: the cap engages on the repeated rows
    tm.zero_grad(set_to_none=True)
    tr.stage(x, 1.0)
    s2, c2 = _s_hit(m, TAB2, tr.counts, c1, 1.0, layout)
    check(f"[{layout}] " + "T2 second update: C = min(C + hits, H) (cap engaged), step lr / (n0 + max(C, hits))",
          torch.allclose(tr.hits, c2) and int((c2 >= 3).sum()) > 0)
    losses = []
    for i in range(6):
        if i:
            tm.zero_grad(set_to_none=True)
            tr.stage(x, 1.0)
        lo = tm(x, y)
        lo.backward()
        tr.finish(1.0)
        losses.append(lo.item())
    check(f"[{layout}] " + "T2 repeated stack updates lower the loss", losses[-1] < losses[0] - 0.3, f"{losses[0]:.3f} -> {losses[-1]:.3f}")
    m._XOLT_TRAIN = None


# ----------------------------------------------------------------------------------------------------------------- T3
W3, V3, N3 = 4, 256, 48
TAB3 = (("prev", 1, 96), ("skip", 2, 96), ("ctx", 2, 32))   # 2n = 64 >= each rank's distinct contexts: exact


def _t3_ids(rank):
    g = torch.Generator().manual_seed(800 + rank)
    x = torch.randint(0, 24, (2, N3 // 2), generator=g)          # small alphabet: shared order-2 contexts
    x[:, 3:9] = torch.tensor([4, 5, 4, 5, 4, 5])
    return x


def _t3_worker(rank, shm, port, results, extra):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), HOSTMEM_SHM_ROOT=shm)
    dist.init_process_group("gloo", rank=rank, world_size=W3)
    m = load(SRC, "x3h_w4", dict(R119_XOLT="1", R119_XOLT_V3="1", R119_XOLT_FP8="1", R119_XOLT_LR="0.9",
                                 R119_XOLT_SKIP="2", R119_XOLT_CTX="32", R119_XOLT_CTX_FREEZE="1", **extra))
    tr = m.XOLT3Trainer(TAB3, V3, torch.device("cpu"), N3)
    R = tr.rows
    cols = V3 // W3
    full = torch.cat([torch.randn(R, V3, generator=torch.Generator().manual_seed(5)) * 2, torch.zeros(128, V3)])
    with torch.no_grad():
        tr.master.copy_(full[:, rank * cols:(rank + 1) * cols])
    tr.refresh_copy()
    if tr.fetch_src == "bf16":   # the forward reads the bf16 copy
        full_f = full.to(torch.bfloat16).float()
    else:
        full_f = full
    x = _t3_ids(rank)
    tr.stage(x, 1.0)              # update 0: observe; ctx freezes at stage 1
    tr.stage(x, 1.0)
    keys = tr.ctx.keys.clone()
    # exact global top-16 order-2 contexts over every rank's two observed batches
    allk = torch.cat([m.ctx_keys_of(_t3_ids(r)).reshape(-1) for r in range(W3)] * 1)
    allk = allk[allk >= 0]
    u, c = torch.unique(allk, return_counts=True)
    top = torch.sort(u[torch.argsort(-c, stable=True)[:32]]).values.to(torch.int32)
    ok_ctx = torch.equal(keys[:top.numel()], top)
    rows = tr.torch_rows(x)
    ids_all = tr.ids_all.clone()                                   # [W, K, N] global
    # rows I receive: for my positions, every owner's columns of fp8(sum over tables)
    ref = m.xolt_fp8_round(full_f[torch.cat([ids_all[rank, k:k + 1] for k in range(len(TAB3))]).long()].sum(0))
    ok_fwd = torch.allclose(rows, ref, atol=0, rtol=0) or float((rows - ref).abs().max()) <= 1e-6 * float(ref.abs().max())
    g = torch.Generator().manual_seed(900 + rank)
    dz = torch.randn(N3, V3, generator=g) * 1e-2
    tr.torch_grad(dz)
    step = tr.step_dev.clone()
    tr.finish(1.0)
    # dense reference: every rank's fp8(dz * gscale) rows added at each table's ids, scaled by step[id]
    refm = full.clone()
    for r in range(W3):
        gr = torch.randn(N3, V3, generator=torch.Generator().manual_seed(900 + r)) * 1e-2
        q = m.xolt_fp8_round(gr * tr.gscale)
        for k in range(len(TAB3)):
            idk = ids_all[r, k].long()
            refm.index_add_(0, idk, q * step[idk])
    ok_bwd = torch.allclose(tr.master, refm[:, rank * cols:(rank + 1) * cols], rtol=1e-5, atol=1e-6)
    results[rank] = (ok_ctx, ok_fwd, ok_bwd, keys.clone())
    dist.barrier()
    dist.destroy_process_group()


def t3_world4(extra=None):
    extra = extra or {}
    tag = "[" + ",".join(f"{k[9:].lower()}={v}" for k, v in extra.items()) + "] " if extra else ""
    shm = os.path.join(SHM, "t3-" + "-".join(f"{v}" for v in extra.values()))
    os.makedirs(shm, exist_ok=True)
    results = mp.Manager().dict()
    mp.spawn(_t3_worker, args=(shm, free_port(), results, extra), nprocs=W3, join=True)
    r = [results[i] for i in range(W3)]
    check(tag + "T3 world 4: ctx keys identical on every rank == the exact global top-n", all(x[0] for x in r)
          and all(torch.equal(x[3], r[0][3]) for x in r))
    check(tag + "T3 world 4: exchanged rows == fp8(sum over tables of the rows)", all(x[1] for x in r))
    check(tag + "T3 world 4: scatter-apply == dense reference (all ranks, all tables, step[id])", all(x[2] for x in r))


# ----------------------------------------------------------------------------------------------------------------- main
def t4_off_main():
    outs = []
    for src, tag in ((BASE, "x2h"), (SRC, "x3hoff")):
        rc, losses, log, dt = run_main(src, os.path.join(SCR, f"off-{tag}"), {"OMP_NUM_THREADS": "4"}, 300)
        outs.append((rc, losses))
        print(f"  {tag}: rc {rc}, {len(losses)} logged steps, {dt:.0f} s", flush=True)
        if rc:
            print(log[-3000:])
    common = []
    for k in sorted(set(outs[0][1]) & set(outs[1][1])):
        if outs[0][1][k][1] != outs[1][1][k][1]:
            break
        common.append(k)
    check("T4 off main(): identical per-step losses to xolt2h's main()",
          outs[0][0] == 0 and outs[1][0] == 0 and len(common) >= 10
          and all(outs[0][1][k][0] == outs[1][1][k][0] for k in common), f"{len(common)} steps")


ENV5 = dict(R119_XOLT="1", R119_XOLT_V3="1", R119_XOLT_SKIP="2", R119_XOLT_CTX="512", R119_XOLT_CTX_FREEZE="10",
            OMP_NUM_THREADS="4", R119_NGRAM="1", R119_NGRAM_ORDERS="4,8,16", R119_NGRAM_BUCKETS=str(1 << 15),
            R119_NGRAM_WORKERS="2", R119_NGRAM_BITS1="30", R119_NGRAM_BITS2="28", R119_NGRAM_MAX_TOKENS="3e6",
            R119_NGRAM_GO_STEP="1", R119_NGRAM_FIT_START="0", R119_NGRAM_FIT_EVERY="1", R119_NGRAM_FIT_BATCHES="16",
            R119_NGRAM_SHM_ROOT=SCR, R119_NGRAM_RESERVE_SECONDS="0")


def t5_main(extra=None, tag=""):
    out = os.path.join(SCR, "on-main" + tag)
    rc, losses, log, dt = run_main(SRC, out, {**ENV5, **(extra or {})}, 1500)
    print(f"  on: rc {rc}, {len(losses)} logged steps, {dt:.0f} s", flush=True)
    if rc:
        print(log[-4000:])
    frz = re.findall(r"^xolt3: ctx keys frozen.*$", log, re.M)
    check("T5 main() with prev + skip2 + ctx512 + n-gram store runs to final.pt; ctx frozen in-run",
          rc == 0 and os.path.exists(os.path.join(out, "final.pt")) and bool(frz), f"{dt:.0f} s; {frz[:1]}")
    if rc:
        return
    t5_eval(out)


def t5_eval(out):
    """the scoring checks of T5 on the final.pt in `out` (re-runnable without retraining: --t5-eval)"""
    m = load(SRC, "x3h_eval", {})
    payload = torch.load(os.path.join(out, "final.pt"), map_location="cpu", weights_only=True, mmap=True)
    tabs = tuple(tuple(t) for t in payload["model_config"]["xolt_tables"])
    ev = m.load_for_eval(os.path.join(out, "final.pt"), torch.device("cpu"))
    names = [n for n, _ in ev.named_parameters()]
    R = sum(t[2] for t in tabs)
    keys = ev.xolt_host.keys
    check("T5 stored: xolt_host.weight [R_tot, V] parameter left on the host (memory-mapped checkpoint storage); "
          "xolt_host.keys int32 sorted buffer (not a parameter)",
          "xolt_host.weight" in names and tuple(ev.xolt_host.weight.shape) == (R + 1, 32768)
          and float(ev.xolt_host.weight[R].float().abs().sum()) == 0.0 and keys is not None
          and keys.dtype == torch.int32 and bool((keys[1:] >= keys[:-1]).all()) and "xolt_host.keys" not in names
          and ev.xolt_host.weight.dtype == torch.bfloat16,
          f"tables {tabs}; keys used {int((keys < 2 ** 31 - 1).sum())}")
    sys.path.insert(0, str(REPO))
    import prepare
    rep = prepare.checkpoint_size_report(os.path.join(out, "final.pt"), ev)
    check("T5 checkpoint_size_report: tables credited as parameters, ctx keys + store as stored data, within 1 GiB",
          rep["within_cap"] and rep["param_bytes"] >= 2 * R * 32768 and rep["non_param_bytes"] >= keys.numel() * 4,
          json.dumps({k: rep[k] for k in ("checkpoint_bytes", "param_bytes", "non_param_bytes")}))
    gen = torch.Generator().manual_seed(9)
    x = torch.randint(0, 32768, (2, m.SEQ_LEN), generator=gen)
    x[:, 1:9] = torch.tensor([int(keys[0]) // 32768, int(keys[0]) % 32768] * 4) if int(keys[0]) < 2 ** 30 else x[:, 1:9]
    cap = {}
    orig = m.xolt3_add_rows

    def spy(logits, idx, host, tables, *rest):
        cap["raw"] = logits.detach().clone()
        return orig(logits, idx, host, tables, *rest)
    m.xolt3_add_rows = spy
    ng, ev.ngram = ev.ngram, None
    with torch.no_grad():
        out_t = ev(x)
    ev.ngram = ng
    m.xolt3_add_rows = orig
    rows = m.xolt3_rows(x, tabs, keys)
    layout = payload["model_config"].get("xolt_layout") or "stacked"
    W = ev.xolt_host.weight.detach()
    gids = m.xolt3_global(rows, tabs, layout, R)                     # no key -> the zero row R
    add = sum(W[gids[k]].float() for k in range(len(tabs)))
    manual = m.LOGIT_SOFTCAP * torch.tanh((cap["raw"].float() + add)[..., :32768] / m.LOGIT_SOFTCAP)
    check("T5 scoring == softcap(raw + sum over tables of the rows) (n-gram off)",
          torch.allclose(out_t, manual, atol=1e-5), f"max err {float((out_t - manual).abs().max()):.2e}; "
          f"ctx hits in x {int((rows[-1] >= 0).sum())}")
    with torch.no_grad():
        full_o = ev(x)
        x2 = x.clone()
        cut = m.SEQ_LEN // 2
        x2[:, cut:] = torch.flip(x2[:, cut:], dims=[1])
        o2 = ev(x2)
        o1 = ev(x[1:2])
    check("T5 causal and batch independent with the n-gram mixture on",
          float((full_o[:, :cut - 1] - o2[:, :cut - 1]).abs().max()) <= 1e-5 and torch.allclose(full_o[1:2], o1, atol=1e-5))


def t6_screen():
    out = os.path.join(SCR, "screen-main")
    env = dict(R119_XOLT="1", R119_XOLT_V3="1", R119_XOLT_SKIP="2,3", R119_XOLT_CTX="256", R119_XOLT_CTX_FREEZE="5",
               R119_XOLT_SCREEN_STEPS="20", OMP_NUM_THREADS="4")
    rc, losses, log, dt = run_main(SRC, out, env, 3000)
    ok = rc == 0 and not os.path.exists(os.path.join(out, "final.pt")) and "xolt2 screen: stopped after 20 updates" in log
    check("T6 screen exit with the stack (no checkpoint)", ok,
          f"rc {rc}, {dt:.0f} s; {re.findall(r'^xolt3: .*$', log, re.M)[-1:]}")
    if not ok:
        print(log[-3000:])


# ----------------------------------------------------------------------------------------------------------------- T7
W7, V7, T7 = 4, 32768, 1024
TAB7 = (("prev", 1, 32768), ("skip", 2, 32768), ("ctx", 2, 64))
SENT = 2 ** 31 - 1


def _t7_env(layout, tables):
    skip = ",".join(str(t[1]) for t in tables if t[0] == "skip")
    ctx = [t[2] for t in tables if t[0] == "ctx"]
    return dict(R119_XOLT="1", R119_XOLT_V3="1", R119_XOLT_FP8="0", R119_XOLT_SKIP=skip, R119_XOLT_LAYOUT=layout,
                **({"R119_XOLT_CTX": str(ctx[0])} if ctx else {}))


def _t7_block(rank, rows, cols):
    """rank's fp32 master column block [rows + 128, cols]: every row nonzero, the no-key row and scratch rows too"""
    b = torch.randn(rows + 128, cols, generator=torch.Generator().manual_seed(7000 + rank)) * 0.5
    b[rows:] += 3.0
    return b


def _t7_ref_table(rows, vocab, world):
    """bf16(trained fp32 masters) [rows, vocab], assembled from every rank's block"""
    cols = vocab // world
    out = torch.empty(rows, vocab, dtype=torch.bfloat16)
    for r in range(world):
        out[:, r * cols:(r + 1) * cols] = _t7_block(r, rows, cols)[:rows].to(torch.bfloat16)
    return out


def _t7_batch():
    """[3, 1024] tokens over the full vocabulary with repeated order-2 contexts (ctx hits), and the frozen ctx keys:
    the 60 most frequent contexts of the batch (sorted int32) + 4 sentinel pads"""
    g = torch.Generator().manual_seed(77)
    x = torch.randint(0, V7, (3, T7), generator=g)
    for b in range(3):
        x[b, 100 + b:600:7] = 11 + b
        x[b, 101 + b:600:7] = 30000 + b
        x[b, 700:900:3] = torch.randint(0, 40, (len(range(700, 900, 3)),), generator=g)
    k = (x[:, :-1] * V7 + x[:, 1:]).reshape(-1)
    u, c = torch.unique(k, return_counts=True)
    top = torch.sort(u[torch.argsort(-c, stable=True)[:60]]).values
    keys = torch.cat([top, torch.full((4,), SENT, dtype=torch.int64)]).to(torch.int32)
    return x, keys


def _t7_ref_ids(x, keys, tables, layout, R):
    """independent reference of the global row ids [K, B, T] (no key -> R): prev x[t]; skip d x[t-d+1]; ctx index of
    x[t-1] * V + x[t] in keys; stacked: tables one after the other; interleaved: Kt * token + slot, ctx rows after"""
    B, T = x.shape
    idx = {int(k): i for i, k in enumerate(keys.tolist()) if k != SENT}
    local = []
    for kind, arg, _rows in tables:
        r = torch.full((B, T), -1, dtype=torch.int64)
        if kind == "prev":
            r = x.clone()
        elif kind == "skip":
            r[:, arg - 1:] = x[:, :T - arg + 1]
        else:
            for b in range(B):
                for t in range(1, T):
                    r[b, t] = idx.get(int(x[b, t - 1]) * V7 + int(x[b, t]), -1)
        local.append(r)
    tok = [i for i, t in enumerate(tables) if t[0] != "ctx"]
    out = []
    for i, (kind, _arg, _rows) in enumerate(tables):
        if layout == "interleaved" and kind != "ctx":
            g = len(tok) * local[i] + tok.index(i)
        else:   # stacked: the tables in order; interleaved: the ctx rows after all token rows (ctx is last here)
            g = sum(t[2] for t in tables[:i]) + local[i]
        out.append(torch.where(local[i] >= 0, g, torch.full_like(g, R)))
    return torch.stack(out)


def _t7_worker(rank, layout, shm, scr, port, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), HOSTMEM_SHM_ROOT=shm)
    torch.set_num_threads(4)
    dist.init_process_group("gloo", rank=rank, world_size=W7)
    try:
        m = load(SRC, f"x3h_t7_{rank}", _t7_env(layout, TAB7))
        tr = m.XOLT3Trainer(TAB7, V7, torch.device("cpu"), 2 * T7)
        R, cols = tr.rows, tr.cols
        with torch.no_grad():
            tr.master.copy_(_t7_block(rank, R, cols))
        tr.refresh_copy()
        _x, keys = _t7_batch()
        tr.ctx.keys, tr.ctx.frozen = keys.clone(), True
        t0 = time.time()
        out = tr.export()
        dt = time.time() - t0
        res = {"rank": rank, "export_s": dt, "none": out is None}
        if rank == 0:
            path = os.path.join(scr, f"t7-{layout}", "final.pt")
            cfg = tiny_cfg(m, seq=T7, xolt_rows=R, xolt_tables=TAB7, xolt_layout=layout)
            m.XOLT_EXTERNAL = True                     # the training GPT holds no table (as main() runs it)
            torch.manual_seed(0)
            model = m.GPT(cfg)
            model.init_weights()
            t1 = time.time()
            m.save_checkpoint(Path(path), model, {"step": 1, "xolt_updates": tr.updates},
                              extra_state=m.xolt_checkpoint_state(tr, out, cfg))
            res.update(save_s=time.time() - t1, path=path, shape=tuple(out.shape), dtype=str(out.dtype))
        dist.barrier()
        tr.close()
        dist.barrier()
        res["shm_left"] = sorted(os.listdir(shm))
        results[rank] = res
    except Exception:
        results[rank] = {"rank": rank, "error": traceback.format_exc()}
        raise
    finally:
        dist.destroy_process_group()


def _t7_inject_worker(rank, case, shm, port, results):
    """one rank's injected failure in one export phase; every rank must raise the agreed error"""
    import numpy as np
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), HOSTMEM_SHM_ROOT=shm)
    dist.init_process_group("gloo", rank=rank, world_size=W7)
    tabs = (("prev", 1, 4096), ("skip", 2, 4096), ("ctx", 2, 64))
    m = load(SRC, f"x3h_t7f_{rank}", _t7_env("interleaved", tabs))
    tr = m.XOLT3Trainer(tabs, V7, torch.device("cpu"), 2 * T7)
    tr.ctx.keys, tr.ctx.frozen = _t7_batch()[1], True
    if case == "fallocate" and rank == 0:
        def enospc(*a):
            raise OSError(28, "No space left on device (injected)")
        os.posix_fallocate = enospc
    if case == "shape" and rank == 3:
        tr.master = tr.master[:, :-1]
    if case == "write" and rank == 2:
        def eio(*a, **k):
            raise OSError(5, "Input/output error (injected)")
        np.memmap = eio
    t0 = time.time()
    msg = None
    try:
        tr.export()
    except RuntimeError as exc:
        msg = str(exc)
    dt = time.time() - t0
    tr.close()
    dist.barrier()
    results[rank] = {"msg": msg, "s": dt, "shm_left": sorted(os.listdir(shm))}
    dist.destroy_process_group()


def _maps_file(ptr, path):
    """True if address ptr lies in a mapping of `path` in this process"""
    real = os.path.realpath(path)
    for line in open("/proc/self/maps"):
        parts = line.split()
        if len(parts) >= 6 and os.path.realpath(parts[5]) == real:
            lo, hi = (int(v, 16) for v in parts[0].split("-"))
            if lo <= ptr < hi:
                return True
    return False


def t7_export_load(layout="interleaved"):
    tag = f"[{layout}] T7"
    shm = os.path.join(SHM, f"t7-{layout}")
    os.makedirs(shm, exist_ok=True)
    os.makedirs(os.path.join(SCR, f"t7-{layout}"), exist_ok=True)
    results = mp.Manager().dict()
    t0 = time.time()
    mp.spawn(_t7_worker, args=(layout, shm, SCR, free_port(), results), nprocs=W7, join=True)
    r = [results[i] for i in range(W7)]
    R = sum(t[2] for t in TAB7)
    ok = r[0].get("shape") == (R + 1, V7) and r[0].get("dtype") == "torch.bfloat16" and all(x["none"] for x in r[1:])
    check(f"{tag} distributed export (world 4): rank 0 gets [R_tot + 1, V] bf16, the others None; close() leaves no "
          f"file", ok and all(x["shm_left"] == [] for x in r),
          f"export {max(x['export_s'] for x in r):.1f} s, save {r[0].get('save_s', 0):.1f} s, total {time.time() - t0:.0f} s")
    path = r[0]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    st = payload["model_state"]
    ref = _t7_ref_table(R, V7, W7)
    x, keys = _t7_batch()
    xk = sorted(k for k in st if "xolt" in k)
    w = st["xolt_host.weight"]
    ok_w = (xk == ["xolt_host.keys", "xolt_host.weight"] and w.dtype == torch.bfloat16 and tuple(w.shape) == (R + 1, V7)
            and torch.equal(w[:R].view(torch.int16), ref.view(torch.int16))
            and not bool(w[R].view(torch.int16).ne(0).any()))
    ok_k = st["xolt_host.keys"].dtype == torch.int32 and torch.equal(st["xolt_host.keys"], keys)
    check(f"{tag} final.pt: only xolt_host.weight [R_tot + 1, V] bf16 + xolt_host.keys int32 [n]; trained rows == bf16 "
          f"of the fp32 masters bitwise; no-key row all zero bits (masters' no-key / scratch rows were nonzero); keys == "
          f"the frozen selection", ok_w and ok_k, f"xolt keys {xk}; tables {payload['model_config'].get('xolt_tables')}")
    del payload, st, w
    # --- scoring through the run's inference.py (the official adapter) ---
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]:
        del os.environ[k]
    sys.path.insert(0, str(REPO))
    import prepare
    from core_eval.evaluator import assert_model_state_unchanged, snapshot_model_state, validate_inference_behavior
    inf = load(INF, f"x3h_inf_{layout}")
    ev = inf.load_for_eval(path, torch.device("cpu"))
    gm = ev.model
    tm = sys.modules[type(gm).__module__]
    W = gm.xolt_host.weight
    pnames = {n for n, _ in ev.named_parameters()}
    bnames = {n for n, _ in ev.named_buffers()}
    ok_adopt = ("model.xolt_host.weight" in pnames and "model.xolt_host.keys" in bnames and W.dtype == torch.bfloat16
                and W.device.type == "cpu" and _maps_file(W.data_ptr(), path) and _maps_file(gm.xolt_host.keys.data_ptr(), path)
                and torch.equal(gm.xolt_host.keys, keys))
    check(f"{tag} load_for_eval adopts the memory-mapped checkpoint tensors (parameter weight / buffer keys, no copy, "
          f"no dtype change)", ok_adopt, f"weight in a final.pt mapping {_maps_file(W.data_ptr(), path)}")
    snap = snapshot_model_state(ev)
    cap = {}
    orig = tm.xolt3_add_rows

    def spy(logits, idx, host, tables, *rest):
        cap["raw"] = logits.detach().clone()
        return orig(logits, idx, host, tables, *rest)
    tm.xolt3_add_rows = spy
    with torch.no_grad():
        o = ev(x)
    tm.xolt3_add_rows = orig
    gid = _t7_ref_ids(x, keys, TAB7, layout, R)
    zero_row = torch.zeros(1, V7, dtype=torch.bfloat16)
    full_ref = torch.cat([ref, zero_row])
    add2 = full_ref[gid[0]].float()
    for k in range(1, len(TAB7)):
        add2 = add2 + full_ref[gid[k]].float()
    exp = tm.LOGIT_SOFTCAP * torch.tanh((cap["raw"] + add2)[..., :32768].float() / tm.LOGIT_SOFTCAP)
    err = float((o - exp).abs().max())
    hits = int((gid[-1] < R).sum())
    check(f"{tag} full logits fp32 [B, T, 32768] == softcap(raw + sum_k fp32(bf16 master row)) (independent key / layout "
          f"reference)", o.dtype == torch.float32 and tuple(o.shape) == (3, T7, 32768) and err <= 1e-5,
          f"max err {err:.2e} (bitwise {torch.equal(o, exp)}); ctx hits {hits} of {gid[-1].numel()}")
    cut = 600
    x2 = x.clone()
    x2[:, cut:] = torch.randint(0, V7, (3, T7 - cut), generator=torch.Generator().manual_seed(5))
    perm = torch.tensor([2, 0, 1])
    with torch.no_grad():
        o2 = ev(x2)
        op = ev(x[perm])
        singles = [ev(x[i:i + 1]) for i in range(3)]
    e_c = float((o[:, :cut] - o2[:, :cut]).abs().max())
    e_p = float((op - o[perm]).abs().max())
    e_s = max(float((singles[i] - o[i:i + 1]).abs().max()) for i in range(3))
    check(f"{tag} causal prefix: logits before t = {cut} unchanged when tokens >= {cut} change", e_c <= 1e-5,
          f"max diff {e_c:.2e} (bitwise {torch.equal(o[:, :cut], o2[:, :cut])}); later positions differ "
          f"{float((o[:, cut:] - o2[:, cut:]).abs().max()):.2f}")
    check(f"{tag} batch invariance: permuted batch and rows scored singly", e_p <= 1e-5 and e_s <= 1e-5,
          f"permuted {e_p:.2e}, single {e_s:.2e}")
    try:
        assert_model_state_unchanged(ev, snap)
        validate_inference_behavior(ev, torch.device("cpu"), 32768, batch_sizes=[2, 3])
        assert_model_state_unchanged(ev, snap)
        ok_state, why = True, ""
    except Exception as exc:
        ok_state, why = False, repr(exc)
    check(f"{tag} state preserved (trusted snapshot after every forward) and trusted validate_inference_behavior "
          f"(batch sizes 2, 3)", ok_state, why)
    rep = prepare.checkpoint_size_report(path, gm)      # as prepare's eval-public measures it (train.load_for_eval's GPT)
    check(f"{tag} checkpoint_size_report: the stack credited as parameters, keys + overhead as stored data, within 1 GiB",
          rep["within_cap"] and rep["param_bytes"] >= 2 * (R + 1) * V7 and rep["non_param_bytes"] >= 4 * keys.numel(),
          json.dumps({k: rep[k] for k in ("checkpoint_bytes", "param_bytes", "non_param_bytes")}))
    del ev, gm, W, ref, full_ref
    os.unlink(path)                                    # 4.3 GB per layout; the checks above are recorded


def t7_failures():
    for case, bad in (("fallocate", 0), ("shape", 3), ("write", 2)):
        shm = os.path.join(SHM, f"t7f-{case}")
        os.makedirs(shm, exist_ok=True)
        results = mp.Manager().dict()
        ctx = mp.get_context("spawn")
        port = free_port()
        ps = [ctx.Process(target=_t7_inject_worker, args=(r, case, shm, port, results)) for r in range(W7)]
        t0 = time.time()
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=300)
        hung = [i for i, p in enumerate(ps) if p.is_alive()]
        for p in ps:
            if p.is_alive():
                p.kill()
        r = [results.get(i, {}) for i in range(W7)]
        want = f"failed on rank(s) [{bad}]"
        ok = not hung and all(p.exitcode == 0 for p in ps) and all(x.get("msg") and want in x["msg"] for x in r) \
            and all(x["s"] < 60 for x in r) and all(x["shm_left"] == [] for x in r)
        check(f"T7 export failure agreement: injected {case} failure on rank {bad} raises on every rank within 60 s, "
              f"no file left", ok, f"hung {hung}; {[(x.get('msg'), round(x.get('s', -1), 2)) for x in r][:2]}; "
              f"total {time.time() - t0:.1f} s")


# ----------------------------------------------------------------------------------------------------------------- T8
def t8_host_sum():
    m = load(SRC, "x3h_t8", {})
    g = torch.Generator().manual_seed(8)
    V, R = 4096, 64
    W = (torch.randn(R + 1, V, generator=g) * torch.logspace(-30, 30, V)[torch.randperm(V, generator=g)]).to(torch.bfloat16)
    W[3] = -0.0                                  # signed zeros
    W[4] = -W[5]                                 # exact cancellation
    W[6, ::2] = -0.0
    W[R] = 0                                     # the no-key row
    K, B, T = 5, 3, 37
    ids = torch.randint(0, R + 1, (K, B, T), generator=g)
    ids[:, 0, 5] = R                             # every table without a key
    ids[:2, 1, 7] = torch.tensor([4, 5])         # x + (-x)
    ids[:, 1, 8] = 3                             # -0 everywhere
    ids[:, 2, 9] = 6
    ids[:, 2, 10:14] = 9                         # repeated ids
    ok = True
    for th in (1, 4):
        torch.set_num_threads(th)
        for b in range(B):
            ref = W.index_select(0, ids[:, b].reshape(-1)).view(K, T, -1).float().sum(0)
            for ch in (0, 1, 2, 3, 5, 32, 100):
                got = m.xolt3_host_sum(W, ids[:, b], ch)
                ok &= got.dtype == torch.float32 and torch.equal(got.view(torch.int32), ref.view(torch.int32))
    torch.set_num_threads(4)
    check("T8 xolt3_host_sum == W[ids].float().sum(0) bitwise (chunks 1..100 and the default, 1 / 4 threads, signed "
          "zeros, cancellations, 1e-30..1e30, repeated and no-key ids)", ok)
    # end to end: xolt3_add_rows (host sum + one fp32 add) == the previous scoring arithmetic
    tabs = (("prev", 1, 64), ("skip", 2, 64), ("skip", 3, 64), ("ctx", 2, 16))
    Rt = sum(t[2] for t in tabs)
    host = m.XoltHostTable(Rt, V, 16)
    with torch.no_grad():
        host.weight.copy_((torch.randn(Rt + 1, V, generator=g) * 3).to(torch.bfloat16))
        host.weight[Rt] = 0
        host.weight[7] = -0.0
    x = torch.randint(0, 64, (B, T), generator=g)
    x[:, 3:12] = 7
    k = (x[:, :-1] * 32768 + x[:, 1:]).reshape(-1)
    host.keys = torch.sort(torch.unique(k)[:16]).values.to(torch.int32)
    ok2 = True
    for layout in ("stacked", "interleaved"):
        raw = torch.randn(B, T, V, generator=g)
        rows = m.xolt3_rows(x, tabs, host.keys)
        gids = m.xolt3_global(rows, tabs, layout, Rt)
        old = raw.clone()
        for b in range(B):
            old[b] += host.weight.index_select(0, gids[:, b].reshape(-1)).view(len(tabs), T, -1).float().sum(0)
        with torch.no_grad():
            new = m.xolt3_add_rows(raw.clone(), x, host, tabs, layout)
        ok2 &= torch.equal(new.view(torch.int32), old.view(torch.int32))
    check("T8 xolt3_add_rows == the previous arithmetic (logits[b] += W[ids].float().sum(0)) bitwise, both layouts", ok2)


# ----------------------------------------------------------------------------------------------------------------- run
def _run(fn, *a):
    name = getattr(fn, "__name__", str(fn)) + (f"{a}" if a else "")
    t0 = time.time()
    try:
        fn(*a)
    except Exception:
        check(f"{name} raised", False, traceback.format_exc()[-3000:])
    print(f"  ({name}: {time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    os.makedirs(SCR, exist_ok=True)
    os.makedirs(SHM, exist_ok=True)
    torch.set_num_threads(4)
    t_start = time.time()
    h0 = source_hashes()
    print(f"scratch {SCR}; shm {SHM}; sources {json.dumps(h0)}", flush=True)
    check("sources: BASE is the 87eba35f snapshot", h0[str(Path(BASE).relative_to(REPO))] == BASE_SHA256)
    if not any(a.startswith("--t5-") for a in sys.argv):
        _run(t1_off)
        _run(t2_world1, "stacked")
        _run(t2_world1, "interleaved")
        _run(t3_world4)
        _run(t3_world4, {"R119_XOLT_SCATTER": "planned", "R119_XOLT_LAYOUT": "interleaved"})
        _run(t7_export_load, "interleaved")
        _run(t7_export_load, "stacked")
        _run(t7_failures)
        _run(t8_host_sum)
    if "--main" in sys.argv:
        _run(t4_off_main)
        _run(t5_main)
        _run(t6_screen)
    if "--t5-interleaved" in sys.argv:
        _run(t5_main, {"R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_SCATTER": "planned"}, "-interleaved")
    if "--t5-eval" in sys.argv:
        _run(t5_eval, os.path.join(SCR, "on-main"))
        _run(t6_screen)
    h1 = source_hashes()
    check("sources unchanged during the run", h1 == h0, "" if h1 == h0 else json.dumps(h1))
    shutil.rmtree(SHM, ignore_errors=True)
    ok = bool(RESULTS) and all(r["pass"] for r in RESULTS.values())
    json.dump({"pass": ok, "seconds": time.time() - t_start, "sources_start": h0, "sources_end": h1, "argv": sys.argv,
               "results": RESULTS}, open(os.path.join(SCR, "test_xolt3.json"), "w"), indent=1)
    print(f"{'ALL PASS' if ok else 'SOME FAILED'} ({sum(r['pass'] for r in RESULTS.values())}/{len(RESULTS)} checks, "
          f"{time.time() - t_start:.0f} s; {os.path.join(SCR, 'test_xolt3.json')})", flush=True)
    sys.exit(0 if ok else 1)
