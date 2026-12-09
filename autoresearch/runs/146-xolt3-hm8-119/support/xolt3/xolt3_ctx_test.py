"""CPU tests of the XOLT v3 context selection as embedded in run 146's canonical train.py (the text of xolt3_ctx.py
8d6c9760 minus one redundant import): python3 xolt3_ctx_test.py [--quick]. No device: torch CPU + gloo only, with
TORCH_DEVICE_BACKEND_AUTOLOAD=0 and NEURON_PLATFORM_TARGET_OVERRIDE=trn2 set before torch is imported. Any failure exits
nonzero (an AssertionError, or a worker that did not exit 0). Prints the sha256 of the train.py it tested."""
import os

for _k, _v in (("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"), ("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")):
    if os.environ.get(_k, _v) != _v:
        raise SystemExit(f"{_k}={os.environ[_k]!r}: these checks must run with {_k}={_v} (never on the device)")
    os.environ[_k] = _v

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "train.py"           # run 146's canonical train.py
SRC_SHA256 = hashlib.sha256(SRC.read_bytes()).hexdigest()
sys.path.insert(0, str(SRC.parents[3]))                         # the repository (train.py imports prepare)
for _k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]:
    del os.environ[_k]
_spec = importlib.util.spec_from_file_location("xolt3_ctx_train146", SRC)
X = importlib.util.module_from_spec(_spec)
sys.modules["xolt3_ctx_train146"] = X
_spec.loader.exec_module(X)

V, BOS = X.CTX_VOCAB, 32759


def ref_keys(x, order, bos):
    B, T = x.shape
    out = np.full((B, T), -1, dtype=np.int64)
    for b in range(B):
        for t in range(order - 1, T):
            w = [int(v) for v in x[b, t - order + 1:t + 1]]
            if bos is not None and bos in w[1:]:
                continue
            k = 0
            for v in w:
                k = k * V + v
            out[b, t] = k
    return out


def ref_top(keys_flat, n):
    c = Counter(int(k) for k in keys_flat if k >= 0)
    items = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return sorted(k for k, _ in items)


def zipf_ids(rng, B, T, vocab=2000, a=1.2):
    x = np.minimum(rng.zipf(a, size=(B, T)) - 1, vocab - 1).astype(np.int32)
    x[rng.random((B, T)) < 0.01] = BOS
    return x


def test_keys_rows():
    rng = np.random.default_rng(0)
    for order in (2, 3, 4):
        for bos in (None, BOS):
            x = zipf_ids(rng, 3, 50)
            x[0, 5] = V - 1
            x[1, 7] = BOS
            k = X.ctx_keys_np(x, order, bos)
            assert np.array_equal(k, ref_keys(x, order, bos)), (order, bos)
            assert np.array_equal(X.ctx_keys_of(torch.from_numpy(x), order, bos).numpy(), k)
            sel = sorted(set(int(v) for v in k[k >= 0][::2]))
            ks = torch.tensor(sel + [X.ctx_sentinel(order)] * 3, dtype=X.ctx_key_dtype(order))
            r = X.ctx_rows(x, ks, order, bos).numpy()
            idx = {v: i for i, v in enumerate(sel)}
            exp = np.vectorize(lambda v: idx.get(int(v), -1) if v >= 0 else -1)(k)
            assert np.array_equal(r, exp), (order, bos)
            rt = X.ctx_rows_torch(torch.from_numpy(x), ks, order, bos).numpy()
            assert np.array_equal(rt, exp), (order, bos)
            assert np.array_equal(X.ctx_rows(x, ks, order, bos, miss=len(sel) + 3).numpy(),
                                  np.where(exp < 0, len(sel) + 3, exp))
    # order 2 keys < 2^30 fit int32, max key exact
    x = np.array([[V - 1, V - 1]], dtype=np.int32)
    assert X.ctx_keys_np(x)[0, 1] == (1 << 30) - 1
    print("keys/rows exact: ok")


def test_causal_batch_independent():
    rng = np.random.default_rng(1)
    x = zipf_ids(rng, 8, 128)
    k = X.ctx_keys_np(x).reshape(-1)
    ks = torch.tensor(sorted(set(int(v) for v in k[k >= 0]))[:300], dtype=torch.int32)
    r = X.ctx_rows(x, ks, bos=BOS).numpy()
    for trial in range(200):          # causality: changing token s changes no row id at t < s
        b, s = rng.integers(8), rng.integers(1, 128)
        y = x.copy()
        y[b, s:] = rng.integers(0, 2000, size=128 - s)
        ry = X.ctx_rows(y, ks, bos=BOS).numpy()
        assert np.array_equal(ry[b, :s], r[b, :s])
        assert np.array_equal(np.delete(ry, b, 0), np.delete(r, b, 0))   # other rows untouched
    perm = rng.permutation(8)       # batch independence: per row, any batch composition / order
    assert np.array_equal(X.ctx_rows(x[perm], ks, bos=BOS).numpy(), r[perm])
    for b in range(8):
        assert np.array_equal(X.ctx_rows(x[b:b + 1], ks, bos=BOS).numpy()[0], r[b])
    print("causal + batch independent: ok")


def test_selector_world1():
    rng = np.random.default_rng(2)
    for order, n in ((2, 50), (2, 5000), (3, 200)):
        s = X.CtxSelector(n, freeze_update=5, order=order, bos=BOS)
        assert (X.ctx_rows(zipf_ids(rng, 2, 64), s.keys, order) == -1).all()       # sentinel: nothing selected yet
        allk = []
        for u in range(8):
            x = zipf_ids(rng, 4, 64)
            s.observe(torch.from_numpy(x))
            if u <= 5:
                allk.append(X.ctx_keys_np(x, order, BOS).reshape(-1))
            froze = s.maybe_freeze(u)
            assert froze == (u == 5)
        top = ref_top(np.concatenate(allk), n)
        got = s.keys.numpy().astype(np.int64)
        assert got[:len(top)].tolist() == top, order
        assert (got[len(top):] == X.ctx_sentinel(order)).all()
        assert s.keys.dtype == X.ctx_key_dtype(order) and s.nbytes() == n * (4 if order == 2 else 8)
        assert np.all(np.diff(got[:len(top)]) > 0) and np.all(np.diff(got) >= 0)
    print("selector world 1 exact: ok")


def test_selector_kl_world1():
    import math
    rng = np.random.default_rng(5)
    xs = [zipf_ids(rng, 4, 96, vocab=60) for _ in range(5)]
    n, pool_mult = 40, 3.0
    s = X.CtxSelector(n, freeze_update=4, bos=BOS, rank_by="kl", pool_mult=pool_mult)
    for u, x in enumerate(xs):
        s.observe(x)
        s.maybe_freeze(u)
    tri = Counter()
    for x in xs:
        for b in range(x.shape[0]):
            for t in range(1, x.shape[1] - 1):
                a, bb, y = (int(v) for v in x[b, t - 1:t + 2])
                if bb != BOS and y != BOS:
                    tri[(a, bb, y)] += 1
    cab, cby, cb, nd = Counter(), Counter(), Counter(), Counter()
    for (a, bb, y), c in tri.items():
        cab[(a, bb)] += c; cby[(bb, y)] += c; cb[bb] += c; nd[(a, bb)] += 1
    kl = Counter()
    for (a, bb, y), c in tri.items():
        kl[(a, bb)] += c * math.log((c / cab[(a, bb)]) / (cby[(bb, y)] / cb[bb]))
    pool = sorted(cab.items(), key=lambda kv: (-kv[1], kv[0][0] * V + kv[0][1]))[:int(pool_mult * n)]
    thr = pool[-1][1]
    sc = {k: max(math.floor((kl[k] - (nd[k] - 1) / 2) * 1024), 0) for k, c in cab.items() if c >= thr}
    top = sorted(sc.items(), key=lambda kv: (-kv[1], kv[0][0] * V + kv[0][1]))[:n]
    exp = sorted(k[0] * V + k[1] for k, _ in top)
    got = s.keys.numpy().astype(np.int64)
    assert got.tolist()[:len(exp)] == exp, (got[:10], exp[:10])
    print(f"selector rank_by=kl world 1 = brute-force Miller-Madow count x KL ({s.summary()}): ok")


def _dist_worker(rank, world, port, case, q):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    g = dist.new_group(backend="gloo")
    seed, n, order, skew, rank_by = case
    rng = np.random.default_rng(seed * 100 + rank)
    s = X.CtxSelector(n, freeze_update=3, group=g, order=order, bos=BOS, topn_slack=0.0 if skew else 4.0,
                      rank_by=rank_by, pool_mult=2.0)
    mine, raw = [], []
    for u in range(4):
        x = zipf_ids(rng, 4, 128, vocab=3000 if not skew else 200 + 300 * rank)
        if skew and rank == 0:
            x[:, ::2] = 7                                   # rank 0 alone holds a block of very frequent contexts
        s.observe(x)
        raw.append(x)
        mine.append(X.ctx_keys_np(x, order, BOS).reshape(-1))
        s.maybe_freeze(u)
    q.put((rank, np.concatenate(mine), s.keys.numpy().copy(), s.info, raw))
    dist.barrier()
    dist.destroy_process_group()


def test_selector_dist():
    ctx = mp.get_context("spawn")
    cases = [(world, case) for world in (2, 3, 4) for case in (
        (1, 300, 2, False, "count"), (2, 40, 2, True, "count"), (3, 120, 3, True, "count"), (5, 3000, 2, True, "count"),
        (4, 20000, 2, False, "count"), (6, 500, 2, False, "kl"), (7, 1500, 2, True, "kl"))]
    rounds = []
    for i, (world, case) in enumerate(cases):
        q = ctx.Queue()
        ps = [ctx.Process(target=_dist_worker, args=(r, world, 29800 + i, case, q)) for r in range(world)]
        for p in ps:
            p.start()
        res = sorted([q.get(timeout=120) for _ in range(world)], key=lambda t: t[0])
        for p in ps:
            p.join(60)
            assert p.exitcode == 0
        n = case[1]
        if case[4] == "count":
            top = ref_top(np.concatenate([r[1] for r in res]), n)
        else:   # the same selection by one process over every rank's batches
            one = X.CtxSelector(n, freeze_update=0, order=case[2], bos=BOS, rank_by="kl", pool_mult=2.0)
            for r in res:
                for x in r[4]:
                    one.observe(x)
            one.maybe_freeze(0)
            top = [int(v) for v in one.keys.numpy() if v != X.ctx_sentinel(case[2])]
        for r in res:
            got = r[2].astype(np.int64)
            assert got[:len(top)].tolist() == top, (world, case)
            assert np.array_equal(r[2], res[0][2])
        rounds.append(res[0][3]["topn_rounds"])
        assert case[4] == "kl" or res[0][3]["positions_global"] == sum(int((r[1] >= 0).sum()) for r in res)
    assert max(rounds) > 1, rounds      # the skewed cases exercise the widening of the exact top-n exchange
    print(f"selector distributed (gloo, worlds 2/3/4, {len(cases)} cases, top-n rounds {rounds}) exact + identical on all ranks: ok")


def test_add_rows_and_bytes():
    rng = np.random.default_rng(3)
    x = zipf_ids(rng, 2, 40)
    k = X.ctx_keys_np(x).reshape(-1)
    ks = torch.tensor(sorted(set(int(v) for v in k[k >= 0]))[:30], dtype=torch.int32)
    table = torch.randn(30, 64)
    logits = torch.randn(2, 40, 64)
    r = X.ctx_rows(x, ks)
    exp = logits.clone()
    for b in range(2):
        for t in range(40):
            if r[b, t] >= 0:
                exp[b, t] += table[r[b, t]]
    with torch.no_grad():
        got = X.ctx_add_rows(logits.clone(), torch.from_numpy(x), ks, table)
    assert torch.allclose(got, exp)
    got2 = X.ctx_add_rows(logits.clone().requires_grad_(), torch.from_numpy(x), ks, table)
    assert torch.allclose(got2, exp)

    class M(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4, 4))
            self.register_buffer("xolt_ctx_keys", torch.full((n,), X.CTX_SENTINEL32, dtype=torch.int32))
    m = M(90_736)
    params = {nm for nm, _ in m.named_parameters()}
    nonparam = sum(v.numel() * v.element_size() for kk, v in m.state_dict().items() if kk not in params)
    assert nonparam == X.ctx_store_bytes(90_736) == 362_944
    import io
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    overhead = buf.tell() - 362_944 - 64
    assert X.ngram_buckets_with_ctx(90_736) == ((1 << 30) - (1 << 20)) // 64          # fits: no shrink
    cap = max(n for n in range(120_000, 140_000) if X.ngram_buckets_with_ctx(n) == ((1 << 30) - (1 << 20)) // 64)
    b3 = X.ngram_buckets_with_ctx(90_736, order=3)
    print(f"add_rows exact; 90,736 int32 keys = 362,944 B (torch.save overhead of the 2-tensor dict {overhead} B); "
          f"order-2 cap without shrinking the store {cap:,} rows; order 3 needs R119_NGRAM_BUCKETS={b3:,} "
          f"({((1 << 30) - (1 << 20)) // 64 - b3:,} fewer): ok")


def test_speed():
    rng = np.random.default_rng(4)
    keys = torch.from_numpy(np.sort(rng.choice(1 << 30, 90_736, replace=False)).astype(np.int32))
    x = torch.from_numpy(rng.integers(0, V, size=(16, 1024)).astype(np.int32))
    x[:, ::7] = (keys[:16 * 147].reshape(16, 147) % V).to(torch.int32)[:, :x[:, ::7].shape[1]]
    for name, fn in (("ctx_rows (numpy)", lambda: X.ctx_rows(x, keys, bos=BOS)),
                     ("ctx_rows_torch (CPU)", lambda: X.ctx_rows_torch(x, keys, bos=BOS))):
        for _ in range(3):
            fn()
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        med = float(np.median(ts)) * 1e3
        print(f"speed {name}: 16,384 positions x 90,736 keys median {med:.3f} ms, max {max(ts) * 1e3:.3f} ms")
        assert med < 5.0
    s = X.CtxSelector(90_736, freeze_update=256, bos=BOS)
    real = "/mnt/frontier-data/autodata-analysis/taskmix/ngram1_scratch/tok/00000.npy"
    tok = np.load(real, mmap_mode="r") if os.path.exists(real) else None
    t_obs = []
    for u in range(257):
        if tok is not None:
            xb = np.asarray(tok[u * 16384:(u + 1) * 16384]).astype(np.int32).reshape(16, 1024)
        else:
            xb = zipf_ids(rng, 16, 1024, vocab=V - 16)
        t0 = time.perf_counter()
        s.observe(xb)
        t_obs.append(time.perf_counter() - t0)
        s.maybe_freeze(u)
    print(f"speed observe median {np.median(t_obs) * 1e3:.3f} ms; freeze after 257 updates (4.2 M positions, world 1): "
          f"{s.info['seconds']}; {s.summary()}")


if __name__ == "__main__":
    print(f"testing {SRC} sha256 {SRC_SHA256}", flush=True)
    test_keys_rows()
    test_causal_batch_independent()
    test_selector_world1()
    test_selector_kl_world1()
    test_add_rows_and_bytes()
    test_speed()
    if "--quick" not in sys.argv:
        test_selector_dist()
    end = hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert end == SRC_SHA256, f"train.py changed during the run: {SRC_SHA256} -> {end}"
    print(f"ALL OK (train.py sha256 {SRC_SHA256})")
