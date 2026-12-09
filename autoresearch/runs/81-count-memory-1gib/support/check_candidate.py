"""CPU checks for 81-count-memory-1gib (run 80 with the count tables limited to 1 GiB of stored data). No Neuron device is used.

    python3 autoresearch/runs/81-count-memory-1gib/support/check_candidate.py [--data-cache DIR] [--only a,b]

Sections: source (train.py is run 80's bytes plus the rendered edits, inference unchanged), config (stored-data bytes and hash
constants), count (scratch-table properties, gated lookups), compact (compaction against a dictionary reference, bucket
priority, false positives, 4 gloo ranks equal one process bitwise), score (scoring path, tiny checkpoint, the official size
rule applied to a checkpoint holding the full-size 940 MB compact tables), save, exchange (4 gloo ranks, host-memory update,
unchanged from run 80), main (2-rank end-to-end training, compaction and scoring load on real shards from --data-cache),
contract (prepare.py static check) and cost (compaction time on a local table). Results go to artifacts/local-checks.json.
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
PARENT = REPO / "autoresearch/runs/80-count-memory"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
ALLOWANCE = 1 << 30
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
    render = load("render81", RUN / "support/render_candidate.py")
    assert (RUN / "train.py").read_text() == render.render(), "train.py must equal run 80's source plus the declared edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference must be run 80's"
    return {"parent_train_sha256": render.PARENT_SHA256, "train_sha256": digest(RUN / "train.py"),
            "edits": len(render.EDITS), "inference_sha256": digest(RUN / "inference.py"), "inference_identical_to_80": True}


def groups(m):
    m.COMPUTE_DTYPE = torch.float32
    m.HOSTMEM_EXTERNAL = True
    torch.manual_seed(42)
    g = m.GPT(m.build_config())
    return sorted((x["kind"], round(x["lr"], 12), len(x["params"])) for x in g.setup_optimizer().param_groups)


def check_config(t, p) -> dict:
    ct, cp = dict(vars(t.build_config())), dict(vars(p.build_config()))
    for key in ("count_orders", "count_seed", "count_keep", "count_min"):
        ct.pop(key), cp.pop(key, None)
    assert ct == cp, "configuration must be 80's apart from the count fields"
    assert groups(t) == groups(p), "device-side optimizer groups must be 80's"
    cfg = t.build_config()
    assert cfg.hostmem_heads == len(t.HOSTMEM_HEADS) + len(t.COUNT_ORDERS) == 11, "the device graph keeps 80's width"
    assert len(t.COUNT_ORDERS) == len(t.COUNT_SLOTS) == len(t.COUNT_KEEP) == 3
    assert all(n % t.COUNT_BUCKET == 0 and n // t.COUNT_BUCKET < 2147483647 for n in t.COUNT_KEEP)
    assert all(slots < 1 << 34 for slots in t.COUNT_SLOTS) and t.COUNT_TAGS * (1 << 18) < 1 << 31
    assert len(t.COUNT_MINS) == 3 and all(m >= 2 for m in t.COUNT_MINS) and t.COUNT_BUCKET == 8
    table_bytes = 4 * sum(t.COUNT_KEEP)
    assert table_bytes <= 0.9 * ALLOWANCE, "tables must leave room for buffers, metadata and serialization overhead"
    hashed = len(t.HOSTMEM_HEADS) * t.HOSTMEM_ROWS * t.HOSTMEM_DIM
    return {"config_identical_to_80_except_count_fields": True, "optimizer_groups_identical_to_80": True,
            "hostmem_heads": cfg.hostmem_heads, "count_orders": list(t.COUNT_ORDERS), "count_mins": list(t.COUNT_MINS),
            "scratch_slots_per_order": list(t.COUNT_SLOTS), "compact_slots_per_order": list(t.COUNT_KEEP),
            "stored_table_bytes": table_bytes, "stored_table_fraction_of_allowance": round(table_bytes / ALLOWANCE, 4),
            "hashed_table_parameters": hashed, "count_head_parameters": len(t.COUNT_ORDERS) * t.COUNT_KEYS * t.HOSTMEM_DIM,
            "reserve_seconds": t.HOSTMEM_RESERVE_SECONDS}


# -----------------------------------------------------------------------------
# Scratch-table properties (run 80's, plus the count gate)

def check_count(t) -> dict:
    assert tuple(t.COUNT_ORDERS) == tuple(t.build_config().count_orders)
    torch.manual_seed(0)
    order, prime, bits = 6, 1009, 6
    mults = t.count_multipliers(order, 1)
    fresh = lambda: [torch.zeros(1 << bits, dtype=torch.int32) for _ in range(16)]
    window = torch.randint(0, 32768, (3, 41))
    slot, tag = t.count_slot_tag(window[:, :40], order, mults, prime)
    for b in range(3):
        for p in range(order - 1, 40):
            ctx = [int(window[b, p - j]) + 1 for j in range(order)]
            assert int(slot[b, p - order + 1]) == sum(a * c for a, c in zip(mults[0], ctx)) % prime
            assert int(tag[b, p - order + 1]) == 1 + sum(a * c for a, c in zip(mults[1], ctx)) % t.COUNT_TAGS
    chunks = fresh()
    hit, key = t.count_features(chunks, window, order, mults, prime, bits, True)
    assert not hit.any() and not key.any(), "a lookup never sees its own batch"
    # The gate: after one sighting every context hits at count 1 but not at min_count 2; after two it does.
    h1, _ = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False, 1)
    h2, _ = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False, 2)
    assert h1[:, order - 1:].float().mean() > 0.9 and not h2.any()
    t.count_features(chunks, window, order, mults, prime, bits, True)
    h2, key2 = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False, 2)
    assert h2[:, order - 1:].float().mean() > 0.85 and (key2[h2] % 8 >= 2).all()
    # Without a gate the lookup is run 80's.
    h0, k0 = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False)
    assert (k0[h0] % 8 >= 1).all() and h0.sum() >= h2.sum()
    # Counts saturate at 7; a different token decays the count and replaces it at 1.
    for _ in range(10):
        t.count_features(chunks, window, order, mults, prime, bits, True)
    _, key = t.count_features(chunks, window[:, :40], order, mults, prime, bits, False)
    assert int((key % 8).max()) == 7
    return {"hash_equals_definition": True, "lookup_never_sees_own_batch": True, "gate_hides_entries_below_min_count": True,
            "count_saturates_at_7": True}


# -----------------------------------------------------------------------------
# Compaction

def toy_config(t, keep, min_count=None, orders=(3, 5), slots=(509, 1021), bits=9, seed=7):
    min_count = tuple(min_count) if min_count is not None else (2,) * len(orders)
    return t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=1, n_head=2, n_embd=64, hostmem_heads=2 + len(orders),
                       hostmem_rows=37, hostmem_dim=4, hostmem_prime=31, hostmem_spec=((3, 5), (7, 11, 13)),
                       count_orders=orders, count_slots=slots, count_chunk_bits=bits, count_seed=seed, count_keep=keep,
                       count_min=min_count)


def fill_scratch(t, memory, rounds, seed=0, docs=300, length=48, vocab=30):
    """Observe `docs` random documents (vocab-limited so that contexts repeat) `rounds[i]` times each: document i gets count ~ rounds[i]."""
    gen = torch.Generator().manual_seed(seed)
    stream = torch.randint(0, vocab, (docs, length + 1), generator=gen)
    for i in range(docs):
        for _ in range(rounds[i % len(rounds)]):
            memory.observe(stream[i:i + 1])
    return stream


def reference_compact(t, memory, keep, min_count):
    """Dictionary reference of the compaction: (identity -> packed) of the scratch tables, bucketed with the highest counts first."""
    result = []
    for k, order in enumerate(memory.orders):
        nb = keep[k] // t.COUNT_BUCKET
        params = t.count_compact_params(order, memory.seed)
        entries = []
        for c, chunk in enumerate(memory.chunks[k]):
            idx = ((chunk & 7) >= min_count[k]).nonzero().flatten()
            for i in idx.tolist():
                e = int(chunk[i])
                slot, tg = c * chunk.numel() + i, e >> 18
                b, ct = t.count_compact_hash(torch.tensor([slot]), torch.tensor([tg]), nb, params)
                entries.append((int(b), 7 - (e & 7), (int(ct) << 18) | (e & 0x3FFFF)))
        entries.sort()
        table, used = torch.zeros(keep[k], dtype=torch.int32), {}
        for b, _inv, v in entries:
            n = used.get(b, 0)
            if n < t.COUNT_BUCKET:
                table[b * t.COUNT_BUCKET + n] = v
                used[b] = n + 1
        result.append((table, len(entries), sum(used.values())))
    return result


def check_compact(t) -> dict:
    out = {}
    torch.manual_seed(0)
    for label, keep in (("roomy", (4096, 4096)), ("tight", (96, 56))):
        with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
            cfg = toy_config(t, keep, orders=(3, 5), slots=(509, 1021))
            memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
            stream = fill_scratch(t, memory, rounds=[1, 2, 3, 5, 8, 12])
            stats = memory.compact(1, lambda: None)
            ref = reference_compact(t, memory, keep, cfg.count_min)
            for k in range(2):
                assert torch.equal(memory.compacted[k], ref[k][0]), f"{label}: compact table {k} must equal the reference"
                assert stats["scanned"][k] == ref[k][1] and stats["kept"][k] == ref[k][2]
                assert stats["kept"][k] + stats["dropped"][k] == stats["scanned"][k]
            assert all(int(table.numel()) == n for table, n in zip(memory.compacted, keep))
            # Bucket priority: no kept entry has a lower count than a dropped one in the same bucket (reference does the same sort).
            if label == "tight":
                assert stats["dropped"][0] > 0, "the tight table must overflow"
            # Scoring lookups equal the gated scratch lookups for the contexts that were kept.
            if label == "roomy":
                for k, order in enumerate(memory.orders):
                    params = t.count_compact_params(order, memory.seed)
                    window = stream[:, :48]
                    h_s, k_s = t.count_features(memory.chunks[k], window, order, memory.mults[k], memory.slots[k], memory.bits,
                                                False, cfg.count_min[k])
                    h_c, k_c = t.count_compact_lookup(memory.compacted[k], window, order, memory.mults[k], memory.slots[k], params)
                    assert stats["dropped"][k] == 0
                    both = h_s & h_c
                    assert not (h_s & ~h_c).any(), "every gated scratch hit must be a compact hit"
                    assert float((k_s[both] == k_c[both]).float().mean()) > 0.995, "and read the same candidate and count"
                    extra = float((h_c & ~h_s).float().mean())
                    fill = int((memory.compacted[k] != 0).sum()) / memory.compacted[k].numel()
                    assert extra <= 3 * t.COUNT_BUCKET * fill / t.COUNT_TAGS + 1e-4, (extra, fill)
                    out[f"roomy_order{order}_extra_hit_fraction"] = round(extra, 6)
                out["roomy_compact_hits_contain_scratch_hits_with_equal_keys"] = True
            out[label] = {"scanned": stats["scanned"], "kept": stats["kept"], "dropped": stats["dropped"]}
            memory.compacted = memory.chunks = None
    # False hits: random absent contexts against a filled compact table.
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        keep = (8192,)
        cfg = toy_config(t, keep, orders=(4,), slots=(1009,), bits=10)
        memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
        fill_scratch(t, memory, rounds=[2, 3], docs=400, length=60, vocab=32000)
        stats = memory.compact(1, lambda: None)
        params = t.count_compact_params(4, memory.seed)
        absent = torch.randint(0, 32768, (4000, 60), generator=torch.Generator().manual_seed(99))
        hit, _ = t.count_compact_lookup(memory.compacted[0], absent, 4, memory.mults[0], memory.slots[0], params)
        rate = float(hit[:, 3:].float().mean())
        fill = int((memory.compacted[0] != 0).sum()) / keep[0]
        bound = t.COUNT_BUCKET * fill / t.COUNT_TAGS * 3 + 1e-4
        assert rate <= bound, (rate, bound)
        out["false_hit_rate_on_absent_contexts"] = round(rate, 6)
        out["false_hit_rate_bound_at_this_fill"] = round(bound, 6)
        memory.compacted = memory.chunks = None
    out["compaction_equals_dictionary_reference"] = True
    return out


def compact_worker(out_dir: Path) -> None:
    import torch.distributed as dist
    t = load("cand81_cw", RUN / "train.py")
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    keep = (240, 128)
    cfg = toy_config(t, keep, orders=(3, 5), slots=(1009, 2003), bits=9)
    folder = Path(os.environ["COMPACT_CHECK_DIR"])
    memory = t.CountMemory(cfg, folder, rank, dist.barrier)
    if rank == 0:
        fill_scratch(t, memory, rounds=[1, 2, 3, 5, 8, 12], docs=300)
    dist.barrier()
    stats = memory.compact(world, dist.barrier)
    if rank == 0:
        torch.save({"tables": [x.clone() for x in memory.compacted], "stats": stats}, out_dir / "multi.pt")
    dist.barrier()
    dist.destroy_process_group()


def check_compact_ranks(t, scratch: Path) -> dict:
    out = scratch / "compact81"
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        env = dict(os.environ, COMPACT_CHECK_DIR=folder, OMP_NUM_THREADS="1")
        cmd = ["torchrun", "--standalone", "--nproc_per_node=4", str(Path(__file__).resolve()), "--compact-worker", str(out)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"compact worker failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
        leftovers = sorted(p.name for p in Path(folder).glob("scan*"))   # the small cstat files go with the run's directory
    multi = torch.load(out / "multi.pt", weights_only=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        keep = (240, 128)
        cfg = toy_config(t, keep, orders=(3, 5), slots=(1009, 2003), bits=9)
        memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
        fill_scratch(t, memory, rounds=[1, 2, 3, 5, 8, 12], docs=300)
        stats = memory.compact(1, lambda: None)
        single = [x.clone() for x in memory.compacted]
        memory.compacted = memory.chunks = None
    assert all(torch.equal(a, b) for a, b in zip(multi["tables"], single)), "4 ranks must equal one process bitwise"
    for key in ("scanned", "kept", "dropped"):
        assert multi["stats"][key] == stats[key]
    assert stats["dropped"][0] > 0 and sum(stats["kept"]) > 0
    assert not leftovers, f"scan scratch files must be removed: {leftovers}"
    return {"passed": True, "ranks": 4, "equal_to_single_process_bitwise": True, "stats": {k: stats[k] for k in ("scanned", "kept", "dropped")},
            "scratch_files_removed": True}


# -----------------------------------------------------------------------------
# Scoring path, checkpoint, size rule

def tiny_config(t, keep=(512, 256)):
    return t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=3, n_head=2, n_embd=64, xsa_last_n=1, value_embeds=1,
                       ngram_tables=1, hostmem_heads=4, hostmem_rows=37, hostmem_dim=4, hostmem_prime=31,
                       hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5), count_slots=(1009, 2003),
                       count_chunk_bits=7, count_seed=5, count_keep=keep, count_min=(2, 2))


def check_score(t, inference) -> dict:
    import prepare
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_EXTERNAL = False
    full = tiny_config(t, keep=tuple(t.COUNT_KEEP[:2]))     # full-size compact tables, tiny model
    cfg = tiny_config(t)
    torch.manual_seed(0)
    model = t.GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        for table in model.hostmem:
            table.weight.normal_(std=0.5)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02)
    assert not any("countmem" in n for n, _ in model.named_parameters()), "count tables must not be parameters"
    assert {n for n, _ in model.named_buffers() if "countmem" in n} == {"countmem.0.table", "countmem.1.table"}
    # Fill the compact tables from a scratch CountMemory so scoring sees real compacted entries.
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        mem_cfg = toy_config(t, cfg.count_keep, orders=cfg.count_orders, slots=cfg.count_slots, bits=7, seed=cfg.count_seed)
        memory = t.CountMemory(mem_cfg, Path(folder), 0, lambda: None)
        gen = torch.Generator().manual_seed(3)
        stream = torch.randint(0, 40, (4, 65), generator=gen)
        for _ in range(3):
            memory.observe(stream)
        memory.compact(1, lambda: None)
        for k in range(2):
            model.countmem[k].table.copy_(memory.compacted[k])
        memory.compacted = memory.chunks = None
    idx = stream[:, :64]
    model.eval()
    with torch.no_grad():
        mem = model.hostmem_lookup(idx)
        seen = (mem[..., 8:].abs().sum(-1) > 0).float().mean().item()
        unseen = model.hostmem_lookup(torch.randint(300, 400, (2, 64), generator=gen))[..., 8:].abs().sum().item()
        logits = model(idx)
        assert torch.equal(model(idx), logits) and torch.equal(model(idx[:2]), logits[:2])
    assert seen > 0.3 and unseen == 0.0 and torch.isfinite(logits).all(), (seen, unseen)
    # Checkpoint round trip through the official loader, and the official size rule with the tables counted as stored data.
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
        wrapper = inference.ModelWrapper(t.load_for_eval(str(path), torch.device("cpu")))
        wrapper.max_seq_len = 64
        with torch.no_grad():
            diff = (wrapper(idx).float() - logits.float()).abs().max().item()
        assert diff == 0.0
    # The same with the full-size compact tables (940 MB, three orders): prepare's own check counts them as non-parameter bytes.
    size_cfg = t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=3, n_head=2, n_embd=64, xsa_last_n=1, value_embeds=1,
                           ngram_tables=1, hostmem_heads=5, hostmem_rows=37, hostmem_dim=4, hostmem_prime=31,
                           hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5, 7), count_slots=(1009, 2003, 3001),
                           count_chunk_bits=7, count_seed=5, count_keep=tuple(t.COUNT_KEEP), count_min=(2, 2, 2))
    scoring = t.GPT(size_cfg)
    extra = {k: v for k, v in scoring.state_dict().items() if k.startswith(("hostmem.", "countmem."))}
    t.HOSTMEM_EXTERNAL = True
    train_model = t.GPT(size_cfg)
    t.HOSTMEM_EXTERNAL = False
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "final.pt"
        t.save_checkpoint(path, train_model, {"check": "size"}, extra_state=extra)
        wrapper = inference.ModelWrapper(t.load_for_eval(str(path), torch.device("cpu")))
        report = prepare.checkpoint_size_report(path, wrapper.model)
    tables = 4 * sum(t.COUNT_KEEP)
    assert report["within_cap"] and report["non_param_bytes"] >= tables and report["non_param_bytes"] < ALLOWANCE, report
    return {"passed": True, "count_tables_are_buffers_not_parameters": True, "round_trip_max_abs_logit_diff": diff,
            "misses_read_zeros": True, "stateless_and_batch_independent": True,
            "full_size_checkpoint_bytes": report["checkpoint_bytes"], "full_size_param_bytes": report["param_bytes"],
            "full_size_non_param_bytes": report["non_param_bytes"], "count_table_bytes": tables,
            "non_table_overhead_bytes": report["non_param_bytes"] - tables, "allowance_bytes": ALLOWANCE,
            "headroom_bytes": ALLOWANCE - report["non_param_bytes"], "within_cap": report["within_cap"]}


# -----------------------------------------------------------------------------
# Multi-process exchange against a single-process reference

def ex_config(t):
    return t.GPTConfig(sequence_len=EX["seq"], vocab_size=32768, n_layer=1, n_head=4, n_embd=64, hostmem_heads=4,
                       hostmem_rows=EX["rows"], hostmem_dim=EX["dim"], hostmem_prime=EX["prime"],
                       hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(3, 5), count_slots=(509, 1021),
                       count_chunk_bits=9, count_seed=1, count_keep=(512, 512), count_min=(2, 2))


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
    t = load("cand81_worker", RUN / "train.py")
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
    hm.compact_counts()   # nothing was observed here: empty compact tables, but the collective path runs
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
    out = scratch / f"exchange81-{tag}"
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
    shm_root = Path(tempfile.mkdtemp(prefix="claude-count81-check-", dir="/dev/shm"))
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

MAIN = dict(world=2, depth=6, n_embd=512, dim=32, batch=2, seconds=40, keep=(8192, 8192, 4096))


def main_worker(out_dir: Path) -> None:
    t = load("cand81_main", RUN / "train.py")
    build_config = t.build_config
    t.build_config = lambda: build_config(depth=MAIN["depth"], n_embd=MAIN["n_embd"])
    t.HOSTMEM_ROWS, t.HOSTMEM_PRIME, t.HOSTMEM_DIM = 1 << 20, 1048573, MAIN["dim"]
    t.COUNT_SLOTS, t.COUNT_CHUNK_BITS, t.COUNT_KEEP = (1_000_003,) * 3, 18, MAIN["keep"]
    t.COUNT_MINS = (2, 2, 2)    # the 40 s fixture sees too few repeats for the production gates (3, 4, 2)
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
    out = scratch / "main81"
    if out.exists():
        shutil.rmtree(out)
    shm_root = Path(tempfile.mkdtemp(prefix="claude-count81-main-", dir="/dev/shm"))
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
    assert "count_compaction" in meta and meta["count_compaction"]["scanned"] and sum(meta["count_compaction"]["kept"]) > 0
    tables = {k: v for k, v in state.items() if k.startswith("countmem.")}
    assert sorted(tables) == [f"countmem.{k}.table" for k in range(3)] and all(v.dtype == torch.int32 for v in tables.values())
    assert [v.numel() for _, v in sorted(tables.items())] == list(MAIN["keep"])
    filled = [int(torch.count_nonzero(v)) for _, v in sorted(tables.items())]
    assert sum(filled) == sum(meta["count_compaction"]["kept"])
    inference = load("inference81", RUN / "inference.py")
    wrapper = inference.load_for_eval(str(out / "final.pt"), torch.device("cpu"))
    report = prepare.checkpoint_size_report(out / "final.pt", wrapper.model)
    with torch.no_grad():
        logits = wrapper(torch.from_numpy(np.random.default_rng(10).integers(0, 32768, size=(1, 64))))
    assert torch.isfinite(logits).all() and report["within_cap"]
    steps, compaction = meta["step"], meta["count_compaction"]
    shutil.rmtree(out)
    return {"passed": True, "ranks": MAIN["world"], "steps": steps, "hostmem_updates": meta["hostmem_updates"],
            "compaction": compaction, "filled_slots": filled, "non_param_bytes": report["non_param_bytes"],
            "within_cap": report["within_cap"], "shm_directory_removed": True}


# -----------------------------------------------------------------------------
# Atomic save (inherited from run 80)

def check_save(t) -> dict:
    import signal
    cfg = tiny_config(t)
    t.HOSTMEM_EXTERNAL = True
    model = t.GPT(cfg)
    t.HOSTMEM_EXTERNAL = False
    extra = {f"hostmem.{i}.weight": torch.randn(3_000_000) for i in range(100)}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
        signal.setitimer(signal.ITIMER_REAL, 0.25)
        interrupted = False
        try:
            t.save_checkpoint(folder / "x.pt", model, {"check": "x"}, extra_state=extra)
        except SystemExit:
            interrupted = True
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        assert interrupted and not (folder / "x.pt").exists() and not list(folder.glob("*.partial")), list(folder.iterdir())
        t.save_checkpoint(folder / "done.pt", model, {"check": "done"}, extra_state={"hostmem.0.weight": torch.zeros(4, 4)})
        assert (folder / "done.pt").exists() and not list(folder.glob("*.partial"))
        torch.load(folder / "done.pt", map_location="cpu", weights_only=True, mmap=True)
    assert t.HOSTMEM_RESERVE_SECONDS == 600.0
    assert t.CHECKPOINT_RESERVE_SECONDS + t.HOSTMEM_RESERVE_SECONDS < 0.1 * t.TRAIN_TIME_BUDGET_SECONDS
    return {"passed": True, "interrupted_save_leaves_no_final_pt": True, "finished_save_loads_and_leaves_no_partial": True,
            "reserve_seconds": t.HOSTMEM_RESERVE_SECONDS}


# -----------------------------------------------------------------------------
# Contract and cost

def check_contract() -> dict:
    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
    return {"prepare_check": "check passed", "launch_command": LAUNCH}


def check_cost(t) -> dict:
    """Compaction time on a local scratch table (3 x 1 GiB-ish, one process), indicative of the per-rank scan rate only."""
    torch.set_num_threads(4)
    bits = 27
    slots = (1 << 28) - 3
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        cfg = t.GPTConfig(sequence_len=64, vocab_size=32768, n_layer=1, n_head=2, n_embd=64, hostmem_heads=5, hostmem_rows=37,
                          hostmem_dim=4, hostmem_prime=31, hostmem_spec=((3, 5), (7, 11, 13)), count_orders=(12, 16, 24),
                          count_slots=(slots,) * 3, count_chunk_bits=bits, count_seed=81,
                          count_keep=(6_000_000, 4_000_000, 3_000_000), count_min=(2, 2, 2))
        memory = t.CountMemory(cfg, Path(folder), 0, lambda: None)
        gen = torch.Generator().manual_seed(1)
        for k in range(3):
            for chunk in memory.chunks[k]:
                chunk.copy_(torch.randint(0, 1 << 31, chunk.shape, dtype=torch.int32, generator=gen))
                chunk.copy_(torch.where((chunk & 0x38) != 0, chunk & ~7, chunk))     # roughly 1 in 8 entries has count >= 2
        t0 = time.perf_counter()
        stats = memory.compact(1, lambda: None)
        seconds = time.perf_counter() - t0
        scanned_gib = 3 * 2 * (1 << bits) * 4 / 2 ** 30
        memory.compacted = memory.chunks = None
    return {"scratch_gib_scanned": scanned_gib, "seconds_one_process": round(seconds, 1), "stats": {k: stats[k] for k in ("scanned", "kept", "dropped")},
            "scope": "one desktop process; the server's 64 ranks scan 206 GB of scratch, about 3.2 GB each; compaction time there is unmeasured"}


def main() -> None:
    if "--exchange-worker" in sys.argv:
        exchange_worker(Path(sys.argv[sys.argv.index("--exchange-worker") + 1]))
        return
    if "--main-worker" in sys.argv:
        main_worker(Path(sys.argv[sys.argv.index("--main-worker") + 1]))
        return
    if "--compact-worker" in sys.argv:
        compact_worker(Path(sys.argv[sys.argv.index("--compact-worker") + 1]))
        return
    torch.set_num_threads(4)
    cache = Path(sys.argv[sys.argv.index("--data-cache") + 1]) if "--data-cache" in sys.argv else None
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    scratch = Path(tempfile.mkdtemp(prefix="check81-"))
    t = load("cand81", RUN / "train.py")
    p = load("par80", PARENT / "train.py")
    inference = load("inference81_static", RUN / "inference.py")
    sections = [("source", check_source), ("config", lambda: check_config(t, p)), ("count", lambda: check_count(t)),
                ("compact", lambda: check_compact(t)), ("compact_ranks", lambda: check_compact_ranks(t, scratch)),
                ("score", lambda: check_score(t, inference)), ("save", lambda: check_save(t)),
                ("exchange", lambda: check_exchange(t, scratch)), ("main", lambda: check_main(scratch, cache)),
                ("contract", check_contract), ("cost", lambda: check_cost(t))]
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
    out["scope"] = "CPU only; no Neuron device, NKI kernel, compiled island or full-size scratch table executes"
    path.write_text(json.dumps(out, indent=2) + "\n")
    shutil.rmtree(scratch, ignore_errors=True)
    print("81-count-memory-1gib CPU checks: PASS")


if __name__ == "__main__":
    main()
