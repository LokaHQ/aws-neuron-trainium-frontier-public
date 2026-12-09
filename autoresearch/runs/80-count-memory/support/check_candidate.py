"""CPU checks for 80-count-memory (run 75 plus the exact n-gram count memory). No Neuron device is used.

    python3 autoresearch/runs/80-count-memory/support/check_candidate.py [--plan] [--data-cache DIR] [--only a,b]

Sections: source (train.py is run 75's bytes plus the rendered edits, inference is unchanged), config (device-side optimizer
groups equal 75's), count (table, hash and update rule properties), score (scoring path, checkpoint round trip, size rule),
exchange (4 gloo ranks: the host-memory update with count heads against an exact single-process reference), main (2-rank
end-to-end training, checkpoint and scoring load on real shards from --data-cache) and contract (prepare.py static check).
The save section was added after the first official attempt failed at its checkpoint write: it interrupts the first attempt's save and the
fixed save with the SIGTERM handler's SystemExit and checks which one leaves a final.pt.
Results are written to artifacts/local-checks.json.
"""
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
sys.path.insert(0, str(REPO))
PARENT = REPO / "autoresearch/runs/75-hostmem-4gram"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
EX = dict(world=4, batch=2, seq=64, steps=6, vocab=50, chunk=16, lrm=(0.5, 1.0, 1.0, 0.75, 0.5, 0.25), rows=1 << 20,
          prime=1048573, dim=16)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -----------------------------------------------------------------------------
# Source and configuration

def check_source() -> dict:
    render = load("render80", RUN / "support/render_candidate.py")
    assert (RUN / "train.py").read_text() == render.render(), "train.py must equal run 75's source plus the declared edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference must be run 75's"
    return {"parent_train_sha256": render.PARENT_SHA256, "train_sha256": digest(RUN / "train.py"),
            "edits": len(render.EDITS), "inference_sha256": digest(RUN / "inference.py"), "inference_identical_to_75": True}


def groups(m):
    m.COMPUTE_DTYPE = torch.float32
    m.HOSTMEM_EXTERNAL = True
    torch.manual_seed(42)
    g = m.GPT(m.build_config())
    return sorted((x["kind"], round(x["lr"], 12), len(x["params"])) for x in g.setup_optimizer().param_groups)


def check_config(t, p) -> dict:
    ct, cp = dict(vars(t.build_config())), dict(vars(p.build_config()))
    for key in ("hostmem_heads", "count_orders", "count_slots", "count_chunk_bits", "count_seed"):
        ct.pop(key), cp.pop(key, None)
    assert ct == cp, "configuration must be 75's apart from the count fields"
    assert groups(t) == groups(p), "device-side optimizer groups must be 75's"
    cfg = t.build_config()
    assert cfg.hostmem_heads == len(t.HOSTMEM_HEADS) + len(t.COUNT_ORDERS) == 11
    assert cfg.hostmem_heads * cfg.hostmem_dim <= cfg.n_embd
    assert all(slots <= (-(-slots >> t.COUNT_CHUNK_BITS)) << t.COUNT_CHUNK_BITS for slots in t.COUNT_SLOTS)
    assert all(slots < 1 << 34 for slots in t.COUNT_SLOTS) and t.COUNT_TAGS * (1 << 18) < 1 << 31
    assert t.COUNT_KEYS == 1 << 18 and t.COUNT_KEY_MULT % 2 == 1 and t.build_config().hostmem_prime // t.COUNT_KEYS >= 2
    hashed = len(t.HOSTMEM_HEADS) * t.HOSTMEM_ROWS * t.HOSTMEM_DIM
    chunks = sum(-(-s >> t.COUNT_CHUNK_BITS) << t.COUNT_CHUNK_BITS for s in t.COUNT_SLOTS)
    heads = len(t.COUNT_ORDERS) * t.COUNT_KEYS * t.HOSTMEM_DIM
    return {"config_identical_to_75_except_count_fields": True, "optimizer_groups_identical_to_75": True,
            "hostmem_heads": cfg.hostmem_heads, "count_orders": list(t.COUNT_ORDERS), "count_slots": list(t.COUNT_SLOTS),
            "hashed_table_parameters": hashed, "count_head_parameters": heads, "count_table_parameters": chunks,
            "count_table_bytes": chunks * 4, "reserve_seconds": t.HOSTMEM_RESERVE_SECONDS}


# -----------------------------------------------------------------------------
# Count memory properties

def check_count(t) -> dict:
    torch.manual_seed(0)
    order, prime, bits = 6, 1009, 6
    mults = t.count_multipliers(order, 1)
    fresh = lambda: [torch.zeros(1 << bits, dtype=torch.int32) for _ in range(16)]
    window = torch.randint(0, 32768, (3, 41))
    # Hash exactness against a brute-force evaluation of the definition.
    slot, tag = t.count_slot_tag(window[:, :40], order, mults, prime)
    for b in range(3):
        for p in range(order - 1, 40):
            ctx = [int(window[b, p - j]) + 1 for j in range(order)]
            assert int(slot[b, p - order + 1]) == sum(a * c for a, c in zip(mults[0], ctx)) % prime
            assert int(tag[b, p - order + 1]) == 1 + sum(a * c for a, c in zip(mults[1], ctx)) % t.COUNT_TAGS
    # A lookup never sees its own batch: everything misses on an empty table, even though the batch is inserted.
    chunks = fresh()
    hit, key = t.count_features(chunks, window, order, mults, prime, bits, True)
    assert not hit.any() and not key.any()
    hit, key = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False)
    assert not hit[:, :order - 1].any() and hit[:, order - 1:].float().mean() > 0.9   # a 1009-slot table loses a few
    ok = hit & (key // 8 == window[:, 1:])
    assert ok[:, order - 1:].float().mean() > 0.9 and (key[hit] % 8 >= 1).all()
    # Counts saturate at 7; a different next token decays the count and replaces the token at 1.
    for _ in range(10):
        t.count_features(chunks, window, order, mults, prime, bits, True)
    _, key = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False)
    assert int((key % 8).max()) == 7
    ctx = torch.randint(0, 32768, (1, 7))
    first, other = ctx.clone(), ctx.clone()
    first[0, 6], other[0, 6] = 9, 5
    for _ in range(4):
        t.count_features(chunks, first, order, mults, prime, bits, True)
    read = lambda: t.count_features(chunks, first[:, :6], order, mults, prime, bits, False)[1][0, 5].item()
    assert read() == 9 * 8 + 4
    trace = []
    for _ in range(7):
        t.count_features(chunks, other, order, mults, prime, bits, True)
        trace.append(read())
    assert trace[:3] == [9 * 8 + 3, 9 * 8 + 2, 9 * 8 + 1] and trace[3:] == [5 * 8 + 1, 5 * 8 + 2, 5 * 8 + 3, 5 * 8 + 4], trace
    # Chunked storage equals one big chunk.
    big, small = [torch.zeros(1 << 10, dtype=torch.int32)], fresh()
    t.count_features(big, window, order, mults, prime, 10, True)
    t.count_features(small, window, order, mults, prime, bits, True)
    left = t.count_features(big, window[:, :40], order, mults, prime, 10, False)
    right = t.count_features(small, window[:, :40], order, mults, prime, bits, False)
    assert all(torch.equal(a, b) for a, b in zip(left, right))
    # Positions shorter than the order give no feature; feature rows are a bijection of the keys.
    short = torch.randint(0, 32768, (2, 4))
    assert not any(x.any() for x in t.count_features(fresh(), short, order, mults, prime, bits, False))
    rows = t.count_key_rows(torch.arange(t.COUNT_KEYS))
    assert rows.unique().numel() == t.COUNT_KEYS
    return {"hash_equals_definition": True, "lookup_never_sees_own_batch": True, "count_saturates_at_7": True,
            "different_token_decays_then_replaces": True, "chunked_equals_single": True, "key_rows_bijective": True}


# -----------------------------------------------------------------------------
# Scoring path, checkpoint, size rule (tiny tables)

def tiny_config(t):
    return t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=3, n_head=2, n_embd=64, xsa_last_n=1, value_embeds=1,
                       ngram_tables=1, hostmem_heads=4, hostmem_rows=37, hostmem_dim=4, hostmem_prime=31,
                       hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5), count_slots=(1009, 2003),
                       count_chunk_bits=7, count_seed=5)


def check_score(t, inference) -> dict:
    import prepare
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_EXTERNAL = False
    cfg = tiny_config(t)
    torch.manual_seed(0)
    model = t.GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        for table in model.hostmem:
            table.weight.normal_(std=0.5)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02)
    gen = torch.Generator().manual_seed(3)
    stream = torch.randint(0, 200, (4, 65), generator=gen)
    for k, table in enumerate(model.countmem):
        t.count_features(list(table.chunks), stream, cfg.count_orders[k], model._count_mults[k], cfg.count_slots[k],
                         cfg.count_chunk_bits, True)
    idx = stream[:, :64]
    model.eval()
    with torch.no_grad():
        mem = model.hostmem_lookup(idx)
        seen = (mem[..., 8:].abs().sum(-1) > 0).float().mean().item()
        unseen = model.hostmem_lookup(torch.randint(300, 400, (2, 64), generator=gen))[..., 8:].abs().sum().item()
        logits = model(idx)
    assert seen > 0.5 and unseen == 0.0 and torch.isfinite(logits).all()
    # A count-head row is the learned row of the looked-up key, zero on a miss.
    with torch.no_grad():
        hit, key = t.count_features(list(model.countmem[0].chunks), idx, 3, model._count_mults[0], cfg.count_slots[0],
                                    cfg.count_chunk_bits, False)
        want = model.hostmem[2](t.count_key_rows(key)) * hit.unsqueeze(-1)
    assert torch.equal(mem[..., 8:12], want)
    # Stateless and batch independent.
    with torch.no_grad():
        assert torch.equal(model(idx), logits) and torch.equal(model(idx[:2]), logits[:2])
    t.HOSTMEM_EXTERNAL = True
    train_model = t.GPT(cfg)
    t.HOSTMEM_EXTERNAL = False
    train_model.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith(("hostmem.", "countmem."))})
    extra = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(("hostmem.", "countmem."))}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "final.pt"
        t.save_checkpoint(path, train_model, {"check": "count"}, extra_state=extra)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS)
        wrapper = inference.ModelWrapper(t.load_for_eval(str(path), torch.device("cpu")))   # tiny context: no 1024 check
        wrapper.max_seq_len = 64
        report = prepare.checkpoint_size_report(path, wrapper.model)
        names = {name for name, _ in wrapper.model.named_parameters()}
        assert set(extra) <= names and all(p.dtype == torch.int32 and not p.requires_grad
                                           for n, p in wrapper.model.named_parameters() if "countmem" in n)
        with torch.no_grad():
            diff = (wrapper(idx).float() - logits.float()).abs().max().item()
        table_bytes = sum(v.numel() * v.element_size() for v in extra.values())
        assert diff == 0.0 and report["within_cap"] and report["param_bytes"] >= table_bytes
    return {"passed": True, "count_rows_equal_learned_rows_of_looked_up_keys": True, "misses_read_zeros": True,
            "round_trip_max_abs_logit_diff": diff, "count_tables_are_int32_parameters": True,
            "param_bytes": report["param_bytes"], "non_param_bytes": report["non_param_bytes"],
            "within_cap": report["within_cap"]}


# -----------------------------------------------------------------------------
# Multi-process exchange against a single-process reference

def ex_config(t):
    return t.GPTConfig(sequence_len=EX["seq"], vocab_size=32768, n_layer=1, n_head=4, n_embd=64, hostmem_heads=4,
                       hostmem_rows=EX["rows"], hostmem_dim=EX["dim"], hostmem_prime=EX["prime"],
                       hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5), count_slots=(509, 1021),
                       count_chunk_bits=9, count_seed=1)


def ex_inputs(rank, step):
    gen = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randint(0, EX["vocab"], (EX["batch"], EX["seq"]), generator=gen, dtype=torch.int32)


def ex_counts(rank, step):
    """Synthetic count lookups (the real ones depend on the racing shared tables): hit mask and key = token * 8 + count."""
    gen = torch.Generator().manual_seed(5000 * step + rank + 11)
    shape = (EX["batch"], EX["seq"], 2)
    hit = torch.rand(shape, generator=gen) < 0.4
    key = torch.randint(0, EX["vocab"], shape, generator=gen) * 8 + torch.randint(1, 8, shape, generator=gen)
    return hit, torch.where(hit, key, torch.zeros_like(key))


def ex_grad(rank, step, gathered):
    gen = torch.Generator().manual_seed(7000 + 100 * step + rank)
    return (0.25 * gathered.float() - 0.004 + torch.randn(gathered.shape, generator=gen) * 0.01).to(torch.bfloat16)


def ex_keys(t, cfg, rank, step):
    stride = cfg.hostmem_prime // t.COUNT_KEYS
    null = rank * (cfg.hostmem_rows // EX["world"])
    null = null + (1 - null) % stride
    hit, key = ex_counts(rank, step)
    rows = t.hostmem_rows(ex_inputs(rank, step), cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
    crow = torch.where(hit, t.count_key_rows(key) * stride, torch.full_like(key, null))
    offsets = torch.arange(cfg.hostmem_heads) * cfg.hostmem_rows
    return torch.cat((rows, crow), dim=2).add(offsets).view(-1), hit


def exchange_worker(out_dir: Path) -> None:
    import torch.distributed as dist
    t = load("cand80_worker", RUN / "train.py")
    t.HOSTMEM_CHUNK = EX["chunk"]
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    group = dist.new_group(backend="gloo")
    hm = t.HostMemory(ex_config(t), EX["batch"], EX["seq"], torch.device("cpu"), group)
    shm_dir = str(hm.dir)
    gathered = []
    hm.gather(ex_inputs(rank, 0), ex_counts(rank, 0))
    gathered.append(hm.mem.detach().clone())
    for s in range(EX["steps"]):
        hm.mem.grad = ex_grad(rank, s, gathered[s])
        hm.gather(ex_inputs(rank, s + 1), ex_counts(rank, s + 1))
        gathered.append(hm.mem.detach().clone())
        hm.push(s, EX["lrm"][s])
    hm.drain()
    result = {"gathered": torch.stack(gathered), "updates": hm.updates, "dir": shm_dir}
    if rank == 0:
        result.update(state=hm._state.clone(), shadow=hm._shadow.clone(),
                      export={k: v.clone() for k, v in hm.export().items() if k.startswith("hostmem.")})
    dist.barrier()
    hm.close()
    torch.save(result, out_dir / f"rank{rank}.pt")
    dist.destroy_process_group()


def unpack_state(state, d):
    moments = state[:, d:].contiguous().view(torch.bfloat16)
    return state[:, :d].contiguous().view(torch.float32), moments[:, :d], moments[:, d:]


def ex_reference(t):
    """Dense single-process emulation: rank-ordered sums, mean over ranks, Adam on touched rows (fp32 masters, bf16
    moments); the gather of batch j sees the tables after update j - 1 - staleness, and a miss reads zeros."""
    torch.set_num_threads(1)
    cfg = ex_config(t)
    k_, r_, d_, w_ = cfg.hostmem_heads, cfg.hostmem_rows, cfg.hostmem_dim, EX["world"]
    kh = k_ - 2
    w = torch.zeros(k_ * r_, d_)
    m16, v16 = (torch.zeros(k_ * r_, d_, dtype=torch.bfloat16) for _ in range(2))
    lr0 = t.VALUE_EMBED_LR * (cfg.n_embd / 768) ** -0.5
    (b1, b2), eps = t.HOSTMEM_BETAS, t.HOSTMEM_EPS
    visible = {-1: w.to(torch.bfloat16)}

    def gather(r, j):
        keys, hit = ex_keys(t, cfg, r, j)
        rows = visible[max(j - 1 - t.HOSTMEM_STALENESS, -1)][keys].view(EX["batch"], EX["seq"], k_, d_).clone()
        rows[:, :, kh:] *= hit.unsqueeze(-1).to(rows.dtype)
        return rows.view(EX["batch"], EX["seq"], k_ * d_)

    gathered = {r: [gather(r, 0)] for r in range(w_)}
    for s in range(EX["steps"]):
        acc = torch.zeros(k_ * r_, d_)
        for r in range(w_):
            acc.index_add_(0, ex_keys(t, cfg, r, s)[0], ex_grad(r, s, gathered[r][s]).view(-1, d_).float())
        rows = torch.unique(torch.cat([ex_keys(t, cfg, r, s)[0] for r in range(w_)]))
        g, n = acc[rows] / w_, s + 1
        step_size, bias2_sqrt = lr0 * EX["lrm"][s] / (1.0 - b1 ** n), math.sqrt(1.0 - b2 ** n)
        wr, m, v = w[rows], m16[rows].float(), v16[rows].float()
        m.lerp_(g, 1.0 - b1)
        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
        m16[rows], v16[rows] = m.to(torch.bfloat16), v.to(torch.bfloat16)
        den = torch.sqrt(v)
        den.div_(bias2_sqrt).add_(eps)
        wr.addcdiv_(m, den, value=-step_size)
        w[rows] = wr
        visible[s] = w.to(torch.bfloat16)
        for r in range(w_):
            gathered[r].append(gather(r, s + 1))
    return {"w": w, "m": m16, "v": v16, "gathered": {r: torch.stack(gathered[r]) for r in range(w_)}}


def run_exchange(scratch: Path, shm_root: Path, tag: str):
    out = scratch / f"exchange80-{tag}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="1")
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={EX['world']}", str(Path(__file__).resolve()), "--exchange-worker", str(out)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"exchange worker failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return [torch.load(out / f"rank{r}.pt", weights_only=True) for r in range(EX["world"])]


def check_exchange(t, scratch: Path) -> dict:
    shm_root = Path(tempfile.mkdtemp(prefix="claude-count80-check-", dir="/dev/shm"))
    try:
        a, b = run_exchange(scratch, shm_root, "a"), run_exchange(scratch, shm_root, "b")
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        shutil.rmtree(shm_root, ignore_errors=True)
    assert not leftovers, f"rank 0 must remove its shared-memory directory: {leftovers}"
    ref = ex_reference(t)
    d_ = EX["dim"]
    deterministic = torch.equal(a[0]["state"], b[0]["state"]) and all(
        torch.equal(a[r]["gathered"], b[r]["gathered"]) for r in range(EX["world"]))
    assert deterministic, "two identical runs must give bitwise-identical tables"
    w, m, v = unpack_state(a[0]["state"], d_)
    assert torch.equal(w, ref["w"]) and torch.equal(m, ref["m"]) and torch.equal(v, ref["v"]), \
        "masters and bf16 moments must equal the single-process reference bitwise"
    assert all(torch.equal(a[r]["gathered"], ref["gathered"][r]) for r in range(EX["world"])), \
        "every gather must see exactly the tables after update j-1-staleness, with misses zeroed"
    cfg = ex_config(t)
    stride = cfg.hostmem_prime // t.COUNT_KEYS
    exported = a[0]["export"]
    for k in (2, 3):
        table = exported[f"hostmem.{k}.weight"]
        shadow = a[0]["shadow"][k * cfg.hostmem_rows:(k + 1) * cfg.hostmem_rows]
        assert table.shape == (t.COUNT_KEYS, d_)
        assert torch.equal(table, shadow[::stride][:t.COUNT_KEYS])
    assert all(exported[f"hostmem.{k}.weight"].shape[0] == EX["rows"] for k in (0, 1))
    touched = [int((v[k * cfg.hostmem_rows:(k + 1) * cfg.hostmem_rows] != 0).any(dim=1).sum()) for k in range(4)]
    assert all(n > 0 for n in touched) and all(r["updates"] == EX["steps"] for r in a + b)
    return {"passed": True, "world": EX["world"], "steps": EX["steps"], "heads": 4, "count_heads": 2,
            "masters_and_bf16_moments_equal_single_process_reference_bitwise": True,
            "gathers_equal_reference_with_misses_zeroed_bitwise": True, "deterministic_across_two_runs_bitwise": True,
            "compact_count_head_export_equals_strided_shadow": True, "touched_rows_per_head": touched,
            "shm_directory_removed": True}


# -----------------------------------------------------------------------------
# End-to-end main() on CPU

MAIN = dict(world=2, depth=6, n_embd=512, dim=32, batch=2, seconds=40)


def main_worker(out_dir: Path) -> None:
    t = load("cand80_main", RUN / "train.py")
    build_config = t.build_config
    t.build_config = lambda: build_config(depth=MAIN["depth"], n_embd=MAIN["n_embd"])
    t.HOSTMEM_ROWS, t.HOSTMEM_PRIME, t.HOSTMEM_DIM = 1 << 20, 1048573, MAIN["dim"]
    t.COUNT_SLOTS, t.COUNT_CHUNK_BITS = (1_000_003,) * 3, 18
    t.PACKED_COMM = False
    t.CHECKPOINT_RESERVE_SECONDS = t.HOSTMEM_RESERVE_SECONDS = 0.0
    t.TRAIN_STARTUP_STEPS_EXCLUDED = 1
    sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", str(MAIN["world"]),
                "--device-batch-size", str(MAIN["batch"]), "--global-batch-tokens", str(MAIN["batch"] * 1024 * MAIN["world"]),
                "--max-train-seconds", str(MAIN["seconds"]), "--num-steps", "100000", "--no-eval-public", "--out-dir", str(out_dir)]
    t.main()


def check_main(scratch: Path, cache: Path | None) -> dict:
    import prepare
    if cache is None:
        return {"passed": None, "skipped": "no --data-cache with corpus shards and tokenizer was given"}
    out = scratch / "main80"
    if out.exists():
        shutil.rmtree(out)
    shm_root = Path(tempfile.mkdtemp(prefix="claude-count80-main-", dir="/dev/shm"))
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="2", NEURON_COMPETITION_R2_CACHE_DIR=str(cache))
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={MAIN['world']}", str(Path(__file__).resolve()), "--main-worker", str(out)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        shutil.rmtree(shm_root, ignore_errors=True)
    if proc.returncode:
        raise RuntimeError(f"main() failed:\n{(proc.stdout + proc.stderr)[-6000:]}")
    assert not leftovers, leftovers
    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=True, mmap=True)
    meta, state = payload["meta"], payload["model_state"]
    assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS) and meta["hostmem_updates"] == meta["step"] >= 5
    heads = [state[f"hostmem.{k}.weight"] for k in range(11)]
    assert all(h.dtype == torch.bfloat16 for h in heads) and all(h.shape[0] == (1 << 20) for h in heads[:8])
    assert all(h.shape[0] == 1 << 18 for h in heads[8:])
    count_tables = {k: v for k, v in state.items() if k.startswith("countmem.")}
    filled = [int(torch.count_nonzero(v)) for v in count_tables.values()]
    assert len(count_tables) == 12 and all(v.dtype == torch.int32 for v in count_tables.values()) and sum(filled) > 0
    inference = load("inference80", RUN / "inference.py")
    wrapper = inference.load_for_eval(str(out / "final.pt"), torch.device("cpu"))
    report = prepare.checkpoint_size_report(out / "final.pt", wrapper.model)
    with torch.no_grad():
        logits = wrapper(torch.from_numpy(np.random.default_rng(10).integers(0, 32768, size=(1, 64))))
    assert torch.isfinite(logits).all() and report["within_cap"]
    steps = meta["step"]
    shutil.rmtree(out)
    return {"passed": True, "ranks": MAIN["world"], "steps": steps, "hostmem_updates": meta["hostmem_updates"],
            "count_tables": len(count_tables), "filled_slots": sum(filled), "non_param_bytes": report["non_param_bytes"],
            "within_cap": report["within_cap"], "shm_directory_removed": True}


# -----------------------------------------------------------------------------
# Atomic save: an interrupted save must not leave a final.pt (run 80's failure)

def interrupted_save(module, folder: Path, tag: str):
    """Run module.save_checkpoint with a timer that raises SystemExit(143) (the SIGTERM handler of the training source) mid-write."""
    import signal
    t = module
    t.HOSTMEM_EXTERNAL = True
    cfg = tiny_config(t)
    torch.manual_seed(1)
    model = t.GPT(cfg)
    t.HOSTMEM_EXTERNAL = False
    extra = {f"hostmem.{i}.weight": torch.randn(3_000_000) for i in range(100)}   # 100 records of 12 MB
    path = folder / f"{tag}.pt"
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    signal.setitimer(signal.ITIMER_REAL, 0.25)
    interrupted = False
    try:
        t.save_checkpoint(path, model, {"check": tag}, extra_state=extra)
    except SystemExit:
        interrupted = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return path, interrupted, len(model.state_dict()) + len(extra)


def check_save(t) -> dict:
    import zipfile
    # The first official attempt's packaged source (its save is the plain torch.save that failed), from the tracked ZIP.
    with zipfile.ZipFile(RUN / "artifacts/submission-20261018-01.zip") as archive, tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "train.py").write_bytes(archive.read("train.py"))
        p = load("first_attempt_80", Path(folder) / "train.py")
    out = {}
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as folder:
        folder = Path(folder)
        # The first attempt's save, interrupted: a file that has a central directory but lacks the last records and fails exactly as the
        # official run did (cut inside a record gives a different error, "failed finding central directory").
        path, interrupted, records = interrupted_save(p, folder, "first_attempt")
        assert interrupted and path.exists()
        written = sum("/data/" in n for n in zipfile.ZipFile(path).namelist())
        assert 0 < written < records, (written, records)
        try:
            torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            raise AssertionError("an interrupted first-attempt save must not load")
        except RuntimeError as exc:
            assert "failed locating file data/" in str(exc) and "file not found" in str(exc), str(exc)[:200]
            out["first_attempt_interrupted_save_error"] = str(exc).split(". This is")[0]
        out["first_attempt_interrupted_after_records"] = f"{written} of {records}"
        path.unlink()
        # The fixed save, interrupted: no final.pt and no leftover.
        path, interrupted, _ = interrupted_save(t, folder, "fixed")
        assert interrupted and not path.exists() and not list(folder.glob("*.partial")), list(folder.iterdir())
        # The fixed save, finished: final file only, and it loads.
        t.HOSTMEM_EXTERNAL = True
        model = t.GPT(tiny_config(t))
        t.HOSTMEM_EXTERNAL = False
        done = folder / "done.pt"
        t.save_checkpoint(done, model, {"check": "done"}, extra_state={"hostmem.0.weight": torch.zeros(4, 4)})
        assert done.exists() and not list(folder.glob("*.partial"))
        torch.load(done, map_location="cpu", weights_only=True, mmap=True)
    out.update({"passed": True, "interrupted_save_leaves_no_final_pt": True, "finished_save_loads_and_leaves_no_partial": True,
                "reserve_seconds": t.HOSTMEM_RESERVE_SECONDS, "parent_reserve_seconds": p.HOSTMEM_RESERVE_SECONDS})
    assert t.HOSTMEM_RESERVE_SECONDS == 600.0 and p.HOSTMEM_RESERVE_SECONDS == 360.0
    assert t.CHECKPOINT_RESERVE_SECONDS + t.HOSTMEM_RESERVE_SECONDS < 0.1 * t.TRAIN_TIME_BUDGET_SECONDS
    return out


# -----------------------------------------------------------------------------
# Contract and cost

def check_contract() -> dict:
    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
    return {"prepare_check": "check passed", "launch_command": LAUNCH}


def check_cost(t) -> dict:
    """Observe time per production batch (16 x 1024 tokens, three orders) on 2 GB-per-order tables: indicative only."""
    torch.set_num_threads(1)
    bits, slots = 27, (1 << 29) - 3
    chunks = [[torch.empty(1 << bits, dtype=torch.int32) for _ in range(4)] for _ in range(3)]
    for per_order in chunks:
        for c in per_order:
            c.random_(0, 1 << 30)
    mults = [t.count_multipliers(o, 80) for o in t.COUNT_ORDERS]
    times = []
    for i in range(8):
        window = torch.randint(0, 32768, (16, 1025))
        t0 = time.perf_counter()
        for k, order in enumerate(t.COUNT_ORDERS):
            t.count_features(chunks[k], window, order, mults[k], slots, bits, True)
        times.append(time.perf_counter() - t0)
    return {"observe_ms_per_batch_16x1024_3_orders": round(1e3 * sum(times[2:]) / len(times[2:]), 1),
            "scope": "one desktop core, 2 GB tables; the server's 64-rank random-access cost is unmeasured"}


def main() -> None:
    if "--exchange-worker" in sys.argv:
        exchange_worker(Path(sys.argv[sys.argv.index("--exchange-worker") + 1]))
        return
    if "--main-worker" in sys.argv:
        main_worker(Path(sys.argv[sys.argv.index("--main-worker") + 1]))
        return
    torch.set_num_threads(4)
    cache = Path(sys.argv[sys.argv.index("--data-cache") + 1]) if "--data-cache" in sys.argv else None
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    scratch = Path(tempfile.mkdtemp(prefix="check80-"))
    t = load("cand80", RUN / "train.py")
    p = load("par75", PARENT / "train.py")
    inference = load("inference80_static", RUN / "inference.py")
    sections = [("source", check_source), ("config", lambda: check_config(t, p)), ("count", lambda: check_count(t)),
                ("score", lambda: check_score(t, inference)), ("save", lambda: check_save(t)), ("exchange", lambda: check_exchange(t, scratch)),
                ("main", lambda: check_main(scratch, cache)), ("contract", check_contract), ("cost", lambda: check_cost(t))]
    out = {}
    path = RUN / "artifacts/local-checks.json"
    if only and path.exists():
        out = json.loads(path.read_text())
    for name, fn in sections:
        if only and name not in only:
            continue
        t0 = time.time()
        out[name] = fn()
        print(f"{name}: PASS ({time.time() - t0:.1f}s)", flush=True)
    out["checked_at_utc"] = datetime.now(timezone.utc).isoformat()
    out["scope"] = "CPU only; no Neuron device, NKI kernel, compiled island or full-size table executes"
    path.write_text(json.dumps(out, indent=2) + "\n")
    shutil.rmtree(scratch, ignore_errors=True)
    print("80-count-memory CPU checks: PASS")


if __name__ == "__main__":
    main()
