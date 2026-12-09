"""CPU checks of train_xolt3h.py (R119_XOLT_V3: the multi-table stack). Device-free (TORCH_DEVICE_BACKEND_AUTOLOAD=0).
  python3 test_xolt3.py [--main]
T1  R119_XOLT_V3 unset: bitwise train_xolt2h (tiny GPT loss / grads / eval logits / state_dict keys / saved config,
    static warnings); with R119_XOLT=1 only (xolt2 mode) the training head, its table gradient block and the SGD step
    equal train_xolt2h's.
T2  world 1, fp8 emulation off, tables prev + skip2 + skip3 + ctx: key rows (shift, causal ctx lookup); the training
    head == autograd of the dense scoring model (loss, backbone grads); finish() == master - s_hit * (sum over hits of
    dz) per table row with s_hit = lr_kind * lrm / (n0 + max(min(C, H), hits)); no-key row unchanged; hit EMA + cap
    over two updates; repeated updates lower the loss.
T3  world 4 over gloo, fp8 emulation on: the order-2 context selection (identical keys on every rank == the exact
    global top-n); exchanged rows == fp8(sum_k table[id_k]); the scatter-apply == a dense reference over all ranks.
T4  (--main) off main(): per-step losses == train_xolt2h's main() while the lrm histories agree.
T5  (--main) main() with prev + skip 2 + ctx 512 + the n-gram store: export -> final.pt -> load_for_eval; xolt_weight and
    xolt_ctx_keys stored; scoring == softcap(raw + sum of table rows); causal and batch independent with the mixture
    on; checkpoint_size_report: tables credited as parameters, ctx keys counted as stored data, within 1 GiB.
T6  (--main) R119_XOLT_SCREEN_STEPS exit with the stack."""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

DIR = "/mnt/frontier-data/autodata-analysis/taskmix"
sys.path.insert(0, DIR)
import test_xolt2 as t2   # noqa: E402  (load / run_main helpers)

SRC = os.environ.get("XOLT3_SRC", f"{DIR}/train_xolt3h.py")
BASE = os.environ.get("XOLT3_BASE", f"{DIR}/train_xolt2h.py")
REPO = "/home/ubuntu/aws-neuron-trainium-frontier"
SCR = "/tmp/claude-1000/-home-ubuntu/8d11f2b7-ccf7-4580-8fab-ad10a8464f8a/scratchpad/xolt3/check"
os.makedirs(SCR, exist_ok=True)
t2.SCR = SCR
RESULTS = {}
load = t2.load


def check(name, ok, detail=""):
    RESULTS[name] = {"pass": bool(ok), "detail": detail}
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def tiny_cfg(m, **kw):
    return m.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=2, n_head=2, n_embd=128, **kw)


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
    sys.path.insert(0, REPO)
    import prepare
    wa = [w.split(": ", 1)[-1] for w in prepare._python_submission_warnings(Path(BASE))]
    wb = [w.split(": ", 1)[-1] for w in prepare._python_submission_warnings(Path(SRC))]
    check("T1 static submission warnings unchanged", wa == wb, f"{wb}")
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


def _t3_worker(rank, shm, results, extra):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29741", HOSTMEM_SHM_ROOT=shm)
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
    with tempfile.TemporaryDirectory(dir="/dev/shm") as shm:
        results = mp.Manager().dict()
        mp.spawn(_t3_worker, args=(shm, results, extra), nprocs=W3, join=True)
    r = [results[i] for i in range(W3)]
    check(tag + "T3 world 4: ctx keys identical on every rank == the exact global top-n", all(x[0] for x in r)
          and all(torch.equal(x[3], r[0][3]) for x in r))
    check(tag + "T3 world 4: exchanged rows == fp8(sum over tables of the rows)", all(x[1] for x in r))
    check(tag + "T3 world 4: scatter-apply == dense reference (all ranks, all tables, step[id])", all(x[2] for x in r))


# ----------------------------------------------------------------------------------------------------------------- main
def t4_off_main():
    outs = []
    for src, tag in ((BASE, "x2h"), (SRC, "x3hoff")):
        rc, losses, log, dt = t2.run_main(src, os.path.join(SCR, f"off-{tag}"), {"OMP_NUM_THREADS": "4"}, 300)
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
    rc, losses, log, dt = t2.run_main(SRC, out, {**ENV5, **(extra or {})}, 1500)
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
    sys.path.insert(0, REPO)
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
    rc, losses, log, dt = t2.run_main(SRC, out, env, 3000)
    ok = rc == 0 and not os.path.exists(os.path.join(out, "final.pt")) and "xolt2 screen: stopped after 20 updates" in log
    check("T6 screen exit with the stack (no checkpoint)", ok,
          f"rc {rc}, {dt:.0f} s; {re.findall(r'^xolt3: .*$', log, re.M)[-1:]}")
    if not ok:
        print(log[-3000:])


if __name__ == "__main__":
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
        sys.exit("run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 (source xolt2_sim/cpuenv.sh)")
    torch.set_num_threads(4)
    if not any(a.startswith("--t5-") for a in sys.argv):
        t1_off()
        t2_world1("stacked")
        t2_world1("interleaved")
        t3_world4()
        t3_world4({"R119_XOLT_SCATTER": "planned", "R119_XOLT_LAYOUT": "interleaved"})
    t3_world4({"R119_XOLT_SCATTER": "planned", "R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_PLAN_TCAP": "tight"})
    if "--main" in sys.argv:
        t4_off_main()
        t5_main()
        t6_screen()
    if "--t5-interleaved" in sys.argv:
        t5_main({"R119_XOLT_LAYOUT": "interleaved", "R119_XOLT_SCATTER": "planned", "R119_XOLT_PLAN_TCAP": "tight"},
                "-interleaved")
    if "--t5-eval" in sys.argv:
        t5_eval(os.path.join(SCR, "on-main"))
        t6_screen()
    if "--t5-eval-interleaved" in sys.argv:
        t5_eval(os.path.join(SCR, "on-main-interleaved"))
    json.dump(RESULTS, open(os.path.join(SCR, "test_xolt3.json"), "w"), indent=1)
    print("ALL PASS" if all(r["pass"] for r in RESULTS.values()) else "SOME FAILED", flush=True)
