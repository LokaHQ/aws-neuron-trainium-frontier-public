"""CPU checks for 47-hostmem-gated: 46-hostmem-rows67m's source plus the CHANGES below (48 plus a context-gated, projected memory residual after blocks 2 and 9 (45's Engram branch), keeping 48's value injection).

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/47-hostmem-gated/support/check_candidate.py [--write] [--plan] [--scratch DIR]
        [--skip-full] [--only SECTIONS [--merge]]
--write regenerates train.py from 42's source and the CHANGES below; without it the checks only verify.
Writes artifacts/local-checks.json (--only with --merge updates those sections in place). CPU only: no Neuron
device, NKI kernel or compiled island executes. The exchange check runs torchrun on CPU with gloo and tiny
tables in a private /dev/shm directory that it removes. The host pipeline is 40's except that the device rows
alternate between two leaves by batch parity, like 42's input buffer sets; its cost is measured on the device.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/42-width1536-fast"   # memory-off equivalence reference
PARENT = REPO / "autoresearch/runs/46-hostmem-rows67m"   # rendered source: PARENT plus CHANGES
WORLD = 64
SMALL_ROWS, SMALL_PRIME = 4096, 4093
# Exchange check: 4 gloo ranks, production heads and width, tiny tables, a 50-token vocabulary (many repeats).
EX = dict(world=4, batch=2, seq=64, steps=6, vocab=50, chunk=16, lrm=(0.5, 1.0, 1.0, 0.75, 0.5, 0.25))
# Small functional sections (at most 4 single-threaded ranks, tiny tables, under a minute each) may run while
# another session uses the device; the full-model, full-size and timing sections may not.
SMALL_SECTIONS = ("source", "hash", "exchange", "main")
LAUNCH = ("NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --device-type neuron "
          "--expected-world-size 64 --device-batch-size 16 --global-batch-tokens 1048576 --max-train-seconds 1800 "
          "--num-steps 1000000")

CHANGES = [
    (r'''    hostmem_spec: tuple = ()
''',
     r'''    hostmem_spec: tuple = ()
    engram_layers: tuple = ()
'''),
    (r'''
_HOSTMEM_BUILD_DEVICE = "cpu"
''',
     r'''
_HOSTMEM_BUILD_DEVICE = "cpu"
# 50-hostmem-gated: a context-gated, projected residual of the memory rows after this block (45's Engram branch), added
# to 48's value injection; the table and update pipeline are 48's.
ENGRAM_LAYERS = (2,)
ENGRAM_PROJECTION_LR = 0.001
'''),
    (r'''class HostEmbedding(nn.Embedding):
''',
     r'''def _engram_branch(h, mem, key_weight, value_weight):
    """Return a causal, context-gated memory value without modifying the residual."""
    dtype = h.dtype
    key = F.linear(mem.to(dtype), key_weight.to(dtype))
    value = F.linear(mem.to(dtype), value_weight.to(dtype))
    query_norm = F.rms_norm(h.float(), (h.shape[-1],), eps=1e-6)
    key_norm = F.rms_norm(key.float(), (key.shape[-1],), eps=1e-6)
    gate = torch.sigmoid((query_norm * key_norm).sum(-1, keepdim=True) * h.shape[-1] ** -0.5)
    return (gate * value.float()).to(dtype)


class EngramGate(nn.Module):
    """Project the host-memory rows and gate them with the current causal hidden state."""

    compiled_forward = None

    def __init__(self, memory_width: int, hidden_width: int):
        super().__init__()
        if memory_width > hidden_width:
            raise ValueError("memory width must not exceed the hidden width")
        # No RNG draw: preserve every shared initial weight and the control RNG stream.
        weight = torch.zeros(hidden_width, memory_width)
        weight[:memory_width].copy_(torch.eye(memory_width))
        self.key_weight = nn.Parameter(weight.clone())
        # Attempt 02: the value projection starts at zero, so the branch is off and the model equals 48 at
        # initialization (attempt 01, with an identity value projection, diverged at update 20).
        self.value_weight = nn.Parameter(torch.zeros(hidden_width, memory_width))

    def forward(self, h: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        fn = self.compiled_forward or _engram_branch
        return fn(h, mem, self.key_weight, self.value_weight)


class HostEmbedding(nn.Embedding):
'''),
    (r'''             for _ in range(config.hostmem_heads)] if not HOSTMEM_EXTERNAL else [])
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
''',
     r'''             for _ in range(config.hostmem_heads)] if not HOSTMEM_EXTERNAL else [])
        self.engram = nn.ModuleDict({str(i): EngramGate(
            config.hostmem_heads * config.hostmem_dim, config.n_embd)
            for i in config.engram_layers if config.hostmem_heads})
        if any(i < 0 or i >= config.n_layer for i in config.engram_layers):
            raise ValueError("Engram layer is outside the configured model")
        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))
'''),
    (r'''            dict(kind="adamw", params=[self.block_scales] + ve_lambdas,
''',
     r'''            *([dict(kind="adamw", params=list(self.engram.parameters()),
                    lr=ENGRAM_PROJECTION_LR * dmodel_lr_scale, betas=(0.9, 0.95),
                    eps=1e-10, weight_decay=0.0)] if self.engram else []),
            dict(kind="adamw", params=[self.block_scales] + ve_lambdas,
'''),
    (r'''            mem = (self.hostmem_lookup(idx) if mem is None else mem).to(COMPUTE_DTYPE)
''',
     r'''            mem = (self.hostmem_lookup(idx) if mem is None else mem).to(COMPUTE_DTYPE)
            mem_raw = mem   # [B, T, K*d] before the zero padding of the value path
'''),
    (r'''                x = block(x, x0, scale, cos, sin, ve)
            if layer_idx < skip_pairs:
''',
     r'''                x = block(x, x0, scale, cos, sin, ve)
            if str(layer_idx) in self.engram:
                # Only earlier causal hidden states and suffix n-gram rows enter the gate.
                x = x + self.engram[str(layer_idx)](x, mem_raw)
            if layer_idx < skip_pairs:
'''),
    (r'''    # The NKI glue path is training-only, like the islands; scoring stays eager.
    model.use_nki_glue = _NKI_AVAILABLE
''',
     r'''    for gate in model.engram.values():
        gate.compiled_forward = torch.compile(_engram_branch, backend="neuron", dynamic=False)
    # The NKI glue path is training-only, like the islands; scoring stays eager.
    model.use_nki_glue = _NKI_AVAILABLE
'''),
    (r'''    model.compiled_tail = None
    model.use_nki_glue = False
''',
     r'''    model.compiled_tail = None
    for gate in model.engram.values():
        gate.compiled_forward = None
    model.use_nki_glue = False
'''),
    (r'''        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),
''',
     r'''        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),
        engram_layers=ENGRAM_LAYERS if HOSTMEM_HEADS else (),
'''),
]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_source() -> str:
    text = (PARENT / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old[:80]
        text = text.replace(old, new)
    return text


def check_source(plan: dict | None) -> dict:
    assert (RUN / "train.py").read_text() == expected_source(), "source must be 48 plus CHANGES"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    out = {"change": ("48 plus a context-gated, projected memory residual after blocks 2 and 9 (45's Engram branch), keeping 48's value injection (CHANGES in this script)"),
           "replacements": len(CHANGES), "inference_identical_to_control": True,
           "control_train_sha256": digest(PARENT / "train.py"), "train_sha256": digest(RUN / "train.py"),
           "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["control_train_sha256"] == plan["control"]["source_sha256"]
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


class small_tables:
    """Shrink the module's table rows for CPU model checks (heads, width and hashes stay)."""

    def __init__(self, t):
        self.t = t

    def __enter__(self):
        self.saved = (self.t.HOSTMEM_ROWS, self.t.HOSTMEM_PRIME)
        self.t.HOSTMEM_ROWS, self.t.HOSTMEM_PRIME = SMALL_ROWS, SMALL_PRIME
        return self.t

    def __exit__(self, *exc):
        self.t.HOSTMEM_ROWS, self.t.HOSTMEM_PRIME = self.saved


def build(module, seed: int = 42, external: bool = False):
    module.COMPUTE_DTYPE = torch.float32
    if hasattr(module, "HOSTMEM_EXTERNAL"):
        module.HOSTMEM_EXTERNAL = external
    torch.manual_seed(seed)
    model = module.GPT(module.build_config())
    model.init_weights()
    if hasattr(module, "HOSTMEM_EXTERNAL"):
        module.HOSTMEM_EXTERNAL = False
    return model


def host_gather(t, tables_f32: list[torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
    """HostMemory's training gather on CPU: bf16 copies of fp32 tables, rows of idx, heads concatenated."""
    cfg = t.build_config()
    keys = t.hostmem_rows(idx, cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
    flat = torch.cat(tables_f32).to(torch.bfloat16)
    offs = torch.arange(cfg.hostmem_heads) * cfg.hostmem_rows
    return flat[(keys + offs).view(-1)].view(*idx.shape, -1)


# -----------------------------------------------------------------------------
# Hash

def check_hash(t) -> dict:
    spec, prime, rows = t.HOSTMEM_HEADS, t.HOSTMEM_PRIME, t.HOSTMEM_ROWS
    assert all(prime % d for d in range(2, int(prime ** 0.5) + 1)), "HOSTMEM_PRIME must be prime"
    assert all(0 < c < prime for head in spec for c in head), "multipliers must be units mod the prime"
    inv = lambda a: pow(a, prime - 2, prime)
    ratios = [tuple(c * inv(h[0]) % prime for c in h[1:]) for h in spec]
    assert len(set(ratios)) == len(ratios), "two heads with proportional multipliers would collide identically"
    assert 3 * (prime - 1) * 32767 < 2**62
    rng = np.random.default_rng(3)
    idx = torch.from_numpy(rng.integers(0, 32768, size=(4, 1024))).to(torch.int32)
    idx[0, :8] = 32767
    out = t.hostmem_rows(idx, spec, prime, rows)
    assert out.dtype == torch.int64 and out.shape == (4, 1024, len(spec))
    for k, mults in enumerate(spec):
        o = len(mults)
        for b in range(4):   # Python big-integer reference
            ref = [rows - 1 - p if p < o - 1 else sum(c * int(idx[b, p - j]) for j, c in enumerate(mults)) % prime
                   for p in range(1024)]
            assert out[b, :, k].tolist() == ref, (k, b)
        assert int(out[:, o - 1:, k].max()) < prime and int(out.max()) < rows
        assert all(bool((out[:, p, k] == rows - 1 - p).all()) for p in range(o - 1))
    windows = {}
    for p in (0, 1, 500, 1022, 1023):
        changed = idx.clone()
        changed[:, p] = (changed[:, p] + 1) % 32768
        diff = (t.hostmem_rows(changed, spec, prime, rows) != out)
        for k, mults in enumerate(spec):
            got = diff[..., k].any(dim=0).nonzero().flatten().tolist()
            want = [q for q in range(p, min(1024, p + len(mults))) if q >= len(mults) - 1]
            assert got == want, (p, k, got, want)
        windows[p] = {"bigram": diff[..., 0].any(dim=0).nonzero().flatten().tolist(),
                      "trigram": diff[..., len(spec) - 1].any(dim=0).nonzero().flatten().tolist()}
    swapped = t.hostmem_rows(idx[[2, 0, 3, 1]], spec, prime, rows)
    assert torch.equal(swapped, out[[2, 0, 3, 1]]), "rows must not depend on other batch rows"
    short = t.hostmem_rows(idx[:, :2], spec, prime, rows)
    assert torch.equal(short, out[:, :2]), "prefixes hash identically (causal)"
    agree = [float((out[:, 2:, a] == out[:, 2:, b]).float().mean()) for a in range(len(spec)) for b in range(a)]
    return {"passed": True, "prime": prime, "rows": rows, "heads": [list(h) for h in spec],
            "orders": [len(h) for h in spec], "reserved_rows": {"no_previous_token": rows - 1,
                                                               "trigram_position_1": rows - 2},
            "int64_matches_python_reference": True, "max_row": int(out.max()), "causal_windows_changed": windows,
            "batch_independent": True, "max_head_agreement_rate": max(agree)}


# -----------------------------------------------------------------------------
# Model

def logits_and_loss(model, x, y, **kw):
    model.eval()
    with torch.no_grad():
        logits = model(x, **kw)
    model.train()
    loss = model(x, y, **kw)
    return logits, loss


def check_model(t, c) -> dict:
    out = {}
    # (a) HOSTMEM disabled is 42: config, initial weights and logits.
    saved = t.HOSTMEM_HEADS
    t.HOSTMEM_HEADS = ()
    try:
        tc, cc = dict(vars(t.build_config())), dict(vars(c.build_config()))
        extra = {k: tc.pop(k) for k in [k for k in tc if k.startswith("hostmem_") or k == "engram_layers"]}
        assert tc == cc and extra == {"hostmem_heads": 0, "hostmem_rows": 0, "hostmem_dim": 0, "hostmem_prime": 0,
                                      "hostmem_spec": (), "engram_layers": ()}, (extra, tc, cc)
        off, control = build(t), build(c)
        so, sc = off.state_dict(), control.state_dict()
        assert list(so) == list(sc) and all(torch.equal(so[k], sc[k]) for k in sc)
        rng = np.random.default_rng(4)
        x = torch.from_numpy(rng.integers(0, 32768, size=(2, 128))).to(torch.int32)
        y = torch.from_numpy(rng.integers(0, 32768, size=(2, 128))).to(torch.int32)
        lo, lso = logits_and_loss(off, x, y)
        lc, lsc = logits_and_loss(control, x, y)
        assert torch.equal(lo, lc) and torch.equal(lso, lsc)
        out["disabled_reproduces_42"] = {"config": True, "state_dict_keys_and_init": True, "logits_and_loss": True}
    finally:
        t.HOSTMEM_HEADS = saved
    # (b) Full-size config; the training GPT holds no tables and its optimizer is 42's.
    cfg = t.build_config()
    assert (cfg.hostmem_heads, cfg.hostmem_rows, cfg.hostmem_dim, cfg.hostmem_prime) == (8, 67108864, 64, 67108859)
    train_model, control = build(t, external=True), build(c)
    st, sc = train_model.state_dict(), control.state_dict()
    shared = [k for k in st if not k.startswith("engram.")]
    assert shared == list(sc) and all(torch.equal(st[k], sc[k]) for k in sc)
    n_engram = len(t.ENGRAM_LAYERS) * 2 * cfg.n_embd * (cfg.hostmem_heads * cfg.hostmem_dim)
    assert sum(p.numel() for p in train_model.parameters()) == sum(p.numel() for p in control.parameters()) + n_engram
    assert [k for k in st if k.startswith("engram.")] == [f"engram.{i}.{w}" for i in t.ENGRAM_LAYERS
                                                          for w in ("key_weight", "value_weight")]
    real = t._dp_world_rank, c._dp_world_rank
    t._dp_world_rank = c._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed, cpacked = build(t, external=True).setup_optimizer(), build(c).setup_optimizer()
    finally:
        t._dp_world_rank, c._dp_world_rank = real
    eng_ids = {id(p) for p in train_model.engram.parameters()}
    all_groups = train_model.setup_optimizer().param_groups
    eng_groups = [g for g in all_groups if {id(p) for p in g["params"]} & eng_ids]
    assert len(eng_groups) == 1 and {id(p) for p in eng_groups[0]["params"]} == eng_ids and eng_groups[0]["kind"] == "adamw"
    groups = sorted((g["kind"], g["lr"], len(g["params"])) for g in all_groups if not ({id(p) for p in g["params"]} & eng_ids))
    cgroups = sorted((g["kind"], g["lr"], len(g["params"])) for g in control.setup_optimizer().param_groups)
    assert groups == cgroups
    assert (packed._muon["count"], len(packed._tables["params"])) == (cpacked._muon["count"], len(cpacked._tables["params"]))
    out["training_model"] = {"hostmem_parameters_on_device": 0, "state_dict_equal_to_42": True,
                             "optimizer_groups_equal_to_42_plus_one_engram_adamw_group": True, "engram_parameters": n_engram, "packed_chunks": packed._muon["count"],
                             "packed_tables": len(packed._tables["params"])}
    # (c) Small tables: the training path (explicit host-gathered mem) equals the scoring path (module gather).
    with small_tables(t):
        cfg = t.build_config()
        scoring, training = build(t, seed=7), build(t, seed=7, external=True)
        gen = torch.Generator().manual_seed(11)
        tables = [torch.randn(cfg.hostmem_rows, cfg.hostmem_dim, generator=gen) * 0.5 for _ in range(cfg.hostmem_heads)]
        with torch.no_grad():
            for k, table in enumerate(scoring.hostmem):
                table.weight.copy_(tables[k].to(torch.bfloat16))
            for m in (scoring, training):
                for block in m.transformer.h:
                    block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(5))
        rng = np.random.default_rng(6)
        x = torch.from_numpy(rng.integers(0, 64, size=(2, 96))).to(torch.int32)   # repeats -> shared rows
        y = torch.from_numpy(rng.integers(0, 32768, size=(2, 96))).to(torch.int32)
        mem = host_gather(t, tables, x)
        ls, lss = logits_and_loss(scoring, x, y)
        lt, lst = logits_and_loss(training, x, y, mem=mem)
        assert torch.equal(ls, lt) and torch.equal(lss, lst), "training and scoring paths must agree bitwise"
        effect = (ls - logits_and_loss(training, x, y, mem=torch.zeros_like(mem))[0]).abs().max().item()
        assert effect > 1e-3
        # (d) mem.grad equals the gradient autograd gives the gathered rows, and its per-row sums the tables'.
        leaf = mem.clone().requires_grad_(True)
        training.zero_grad(set_to_none=True)
        training(x, y, mem=leaf).backward()
        captured = {}
        hooks = []

        def capture(k):
            def hook(_module, _args, res):
                res.register_hook(lambda g: captured.__setitem__(k, g))   # gradient on the gathered rows
            return hook

        for k, table in enumerate(scoring.hostmem):
            hooks.append(table.register_forward_hook(capture(k)))
        scoring.zero_grad(set_to_none=True)
        scoring(x, y).backward()
        for h in hooks:
            h.remove()
        d = cfg.hostmem_dim
        keys = t.hostmem_rows(x, cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
        per_token, per_row_err, rows_touched = True, 0.0, []
        for k, table in enumerate(scoring.hostmem):
            g = leaf.grad[..., k * d:(k + 1) * d]
            per_token &= torch.equal(g, captured[k])
            ids = keys[..., k].reshape(-1)
            acc32 = torch.zeros(cfg.hostmem_rows, d).index_add_(0, ids, g.reshape(-1, d).float())
            acc64 = torch.zeros(cfg.hostmem_rows, d, dtype=torch.float64).index_add_(0, ids, g.reshape(-1, d).double())
            assert torch.allclose(acc32.double(), acc64, rtol=1e-6, atol=1e-9)
            tg = table.weight.grad.double()
            per_row_err = max(per_row_err, ((tg - acc64).abs().max() / acc64.abs().max().clamp_min(1e-30)).item())
            nz = (table.weight.grad.abs().sum(dim=1) > 0).nonzero().flatten()
            assert set(nz.tolist()) <= set(ids.unique().tolist())
            rows_touched.append(int(nz.numel()))
        assert per_token and per_row_err < 2e-2, (per_token, per_row_err)
        # (e) Zero tables reproduce 42's logits bitwise, in both paths.
        zero_scoring, zero_training, control = build(t, seed=7), build(t, seed=7, external=True), build(c, seed=7)
        lz, lsz = logits_and_loss(zero_scoring, x, y)
        lzt, lszt = logits_and_loss(zero_training, x, y, mem=torch.zeros_like(mem))
        lc, lsc = logits_and_loss(control, x, y)
        assert torch.equal(lz, lc) and torch.equal(lzt, lc) and torch.equal(lsz, lsc) and torch.equal(lszt, lsc)
    out.update({"passed": True, "training_equals_scoring_path_bitwise": True, "table_logit_effect": effect,
                "mem_grad_equals_gathered_row_grads_bitwise": per_token,
                "per_row_sum_vs_bf16_table_grad_rel_err": per_row_err, "rows_with_table_grad": rows_touched,
                "zero_tables_reproduce_42_logits_bitwise": True, "init_loss": lsc.item()})
    return out


# -----------------------------------------------------------------------------
# Multi-process exchange and update

def ex_config(t):
    return t.GPTConfig(sequence_len=EX["seq"], vocab_size=32768, n_layer=1, n_head=8, n_embd=1024,
                       hostmem_heads=len(t.HOSTMEM_HEADS), hostmem_rows=SMALL_ROWS, hostmem_dim=128,
                       hostmem_prime=SMALL_PRIME, hostmem_spec=tuple(t.HOSTMEM_HEADS))


def ex_inputs(rank: int, step: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randint(0, EX["vocab"], (EX["batch"], EX["seq"]), generator=gen, dtype=torch.int32)


def ex_grad(rank: int, step: int, gathered: torch.Tensor) -> torch.Tensor:
    """Synthetic mem.grad that depends on the gathered rows, so any staleness error changes the result."""
    gen = torch.Generator().manual_seed(7_000 + 100 * step + rank)
    noise = torch.randn(gathered.shape, generator=gen) * 0.01
    return (0.25 * gathered.float() - 0.004 + noise).to(torch.bfloat16)


def exchange_worker(out_dir: Path) -> None:
    import torch.distributed as dist
    t = load("candidate50_worker", RUN / "train.py")
    t.HOSTMEM_CHUNK = EX["chunk"]
    t.HOSTMEM_CPU_THREADS = int(os.environ.get("CHECK_HOSTMEM_THREADS", str(getattr(t, "HOSTMEM_CPU_THREADS", 1))))
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    group = dist.new_group(backend="gloo")
    hm = t.HostMemory(ex_config(t), EX["batch"], EX["seq"], torch.device("cpu"), group)
    shm_dir = str(hm.dir)
    gathered = []
    hm.gather(ex_inputs(rank, 0))
    gathered.append(hm.mem.detach().clone())
    for s in range(EX["steps"]):
        hm.mem.grad = ex_grad(rank, s, gathered[s])            # backward of step s
        hm.gather(ex_inputs(rank, s + 1))                       # publish of batch s+1
        gathered.append(hm.mem.detach().clone())
        hm.push(s, EX["lrm"][s])                                # after the boundary of step s
    hm.drain()
    result = {"gathered": torch.stack(gathered), "updates": hm.updates, "dir": shm_dir}
    if rank == 0:
        result.update(state=hm._state.clone(), shadow=hm._shadow.clone())
    dist.barrier()
    hm.close()
    torch.save(result, out_dir / f"rank{rank}.pt")
    dist.destroy_process_group()


def unpack_state(state: torch.Tensor, d: int):
    """HostMemory's packed int32 state rows -> (fp32 master, bf16 m, bf16 v)."""
    moments = state[:, d:].contiguous().view(torch.bfloat16)
    return state[:, :d].contiguous().view(torch.float32), moments[:, :d], moments[:, d:]


def ex_reference(t, stale: int):
    """Single-threaded wrapper: index_add_ over duplicate keys is not reproducible across runs with several CPU threads."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _ex_reference(t, stale)
    finally:
        torch.set_num_threads(threads)


def _ex_reference(t, stale: int):
    """Single-process reference of the same math: dense rank-order sums, mean over ranks, Adam on touched rows
    with fp32 masters and bf16 moments; the gather of batch j sees the tables after update j-1-stale.

    stale=t.HOSTMEM_STALENESS is the implemented schedule; other values are negative controls. Two float64
    Adams run alongside: one storing its moments in bf16 like the implementation, one with exact moments."""
    cfg = ex_config(t)
    k_, r_, d_, w_ = cfg.hostmem_heads, cfg.hostmem_rows, cfg.hostmem_dim, EX["world"]
    offs = torch.arange(k_) * r_
    keys = lambda r, s: (t.hostmem_rows(ex_inputs(r, s), cfg.hostmem_spec, cfg.hostmem_prime, r_) + offs).view(-1)
    w = torch.zeros(k_ * r_, d_)
    m16, v16 = (torch.zeros(k_ * r_, d_, dtype=torch.bfloat16) for _ in range(2))
    w64, m64, v64, x64, mx64, vx64 = (torch.zeros(k_ * r_, d_, dtype=torch.float64) for _ in range(6))
    lr0 = t.VALUE_EMBED_LR * (cfg.n_embd / 768) ** -0.5
    (b1, b2), eps = t.HOSTMEM_BETAS, t.HOSTMEM_EPS
    visible = {-1: w.to(torch.bfloat16)}                 # bf16 tables after update u
    gather = lambda r, j: visible[max(j - 1 - stale, -1)][keys(r, j)].view(EX["batch"], EX["seq"], k_ * d_)
    gathered = {r: [gather(r, 0)] for r in range(w_)}
    for s in range(EX["steps"]):
        grads = {r: ex_grad(r, s, gathered[r][s]) for r in range(w_)}
        acc = torch.zeros(k_ * r_, d_)
        acc64 = torch.zeros(k_ * r_, d_, dtype=torch.float64)
        for r in range(w_):
            acc.index_add_(0, keys(r, s), grads[r].view(-1, d_).float())
            acc64.index_add_(0, keys(r, s), grads[r].view(-1, d_).double())
        rows = torch.unique(torch.cat([keys(r, s) for r in range(w_)]))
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
        g64 = acc64[rows] / w_                                     # float64 Adams
        for master, mm, vv, rounded in ((w64, m64, v64, True), (x64, mx64, vx64, False)):
            m_new = b1 * mm[rows] + (1 - b1) * g64
            v_new = b2 * vv[rows] + (1 - b2) * g64 * g64
            if rounded:
                m_new, v_new = m_new.to(torch.bfloat16).double(), v_new.to(torch.bfloat16).double()
            mm[rows], vv[rows] = m_new, v_new
            master[rows] = master[rows] - step_size * m_new / (v_new.sqrt() / bias2_sqrt + eps)
        for r in range(w_):
            gathered[r].append(gather(r, s + 1))
    return {"w": w, "m": m16, "v": v16, "w64_bf16_moments": w64, "w64_exact_moments": x64,
            "gathered": {r: torch.stack(gathered[r]) for r in range(w_)}}


def run_exchange(scratch: Path, shm_root: Path, tag: str, threads: int = 1):
    out = scratch / f"exchange-{tag}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="1", CHECK_HOSTMEM_THREADS=str(threads))
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={EX['world']}", str(Path(__file__).resolve()),
           "--exchange-worker", str(out)]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"exchange worker failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return [torch.load(out / f"rank{r}.pt", weights_only=True) for r in range(EX["world"])], time.time() - t0


def check_exchange(t, scratch: Path) -> dict:
    shm_root = Path(tempfile.mkdtemp(prefix="claude-hostmem-check-", dir="/dev/shm"))
    try:
        a, ta = run_exchange(scratch, shm_root, "a")
        b, tb = run_exchange(scratch, shm_root, "b")
        # Production uses HOSTMEM_CPU_THREADS intra-op threads; the same reference must hold bitwise there too.
        a3, _ = run_exchange(scratch, shm_root, "a3", threads=t.HOSTMEM_CPU_THREADS)
        b3, _ = run_exchange(scratch, shm_root, "b3", threads=t.HOSTMEM_CPU_THREADS)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        for p in shm_root.glob("*/*"):
            p.unlink()
        for p in shm_root.glob("*"):
            p.rmdir()
        shm_root.rmdir()
    assert not leftovers, f"rank 0 must remove its shared-memory directory: {leftovers}"
    assert all(Path(r["dir"]).parent == shm_root for r in a + b) and a[0]["dir"] != b[0]["dir"]
    staleness = t.HOSTMEM_STALENESS
    ref = ex_reference(t, stale=staleness)
    controls = {stale: ex_reference(t, stale=stale) for stale in (staleness - 1, staleness + 1)}
    w_, steps, d_ = EX["world"], EX["steps"], 128
    deterministic = torch.equal(a[0]["state"], b[0]["state"]) and torch.equal(a[0]["shadow"], b[0]["shadow"]) and all(
        torch.equal(a[r]["gathered"], b[r]["gathered"]) for r in range(w_))
    assert deterministic, "two identical runs must give bitwise-identical tables"
    w, m, v = unpack_state(a[0]["state"], d_)
    assert torch.equal(w, ref["w"]) and torch.equal(m, ref["m"]) and torch.equal(v, ref["v"]), \
        "fp32 masters and bf16 moments must equal the single-process reference bitwise"
    assert torch.equal(a[0]["shadow"], w.to(torch.bfloat16)), "bf16 copy must be the rounded masters"
    gathered_equal = all(torch.equal(a[r]["gathered"], ref["gathered"][r]) for r in range(w_))
    assert gathered_equal, "each gather of batch j must see exactly the tables after update j-1-staleness"
    det3 = torch.equal(a3[0]["state"], b3[0]["state"]) and all(torch.equal(a3[r]["gathered"], b3[r]["gathered"]) for r in range(w_))
    assert det3, "with HOSTMEM_CPU_THREADS threads, two runs must still be bitwise identical"
    w3, m3, v3 = unpack_state(a3[0]["state"], d_)
    scale = ref["w"].abs().max().item()
    dw3 = (w3 - ref["w"]).abs().max().item() / scale
    assert torch.equal(w3, ref["w"]) and torch.equal(m3, ref["m"]) and torch.equal(v3, ref["v"]), \
        f"multi-threaded tables must equal the single-process reference bitwise (max rel dw {dw3:.2e})"
    first_difference = {}
    for stale, control in controls.items():
        differs = [j for j in range(steps + 1)
                   if not all(torch.equal(control["gathered"][r][j], ref["gathered"][r][j]) for r in range(w_))]
        assert differs and min(differs) == min(stale, staleness) + 1, (stale, differs)
        first_difference[f"staleness_{stale}"] = min(differs)
    scale = ref["w64_exact_moments"].abs().max()
    rel_rounded = ((w.double() - ref["w64_bf16_moments"]).abs().max() / scale).item()
    rel_exact = ((w.double() - ref["w64_exact_moments"]).abs().max() / scale).item()
    # bf16 moment storage rounds m and v to 2**-8 relative each update (and the rounding feeds back), so the fp32
    # masters may differ from a float64 Adam by about two bf16 units of the update scale: 2**-7 of max |w|.
    tolerance = 2.0 ** -7
    assert rel_rounded < tolerance and rel_exact < tolerance, (rel_rounded, rel_exact)
    touched = int((v != 0).any(dim=1).sum())
    assert all(r["updates"] == steps for r in a + b)
    return {"passed": True, "multi_thread": {"threads": t.HOSTMEM_CPU_THREADS, "two_runs_bitwise_identical": det3,
                                         "max_rel_master_diff_vs_1thread_reference": dw3},
            "world": w_, "steps": steps, "rows_per_head": SMALL_ROWS, "heads": len(t.HOSTMEM_HEADS),
            "dim": d_, "tokens_per_rank": EX["batch"] * EX["seq"], "vocabulary": EX["vocab"],
            "owner_chunk": EX["chunk"], "staleness": staleness, "exchange_slots": t.HOSTMEM_SLOTS,
            "touched_rows_total": touched,
            "masters_and_bf16_moments_equal_single_process_reference_bitwise": True,
            "bf16_copy_is_rounded_master": True, "deterministic_across_two_runs_bitwise": True,
            "gather_j_sees_exactly_update_j_minus_1_minus_staleness": gathered_equal,
            "other_staleness_controls_first_differ_at_batch": first_difference,
            "fp32_vs_float64_adam_rel_err_bf16_stored_moments": rel_rounded,
            "fp32_vs_float64_adam_rel_err_exact_moments": rel_exact,
            "float64_tolerance_rel_to_max_w": tolerance, "float64_tolerance_previous_fp32_moments": 1e-5,
            "shm_directory_removed": True, "torchrun_seconds": [round(ta, 1), round(tb, 1)]}


# -----------------------------------------------------------------------------
# End-to-end main() on CPU (2 gloo ranks, tiny model and tables, real data)

MAIN = dict(world=2, depth=6, n_embd=256, dim=32, batch=2, seconds=45)


def main_worker(out_dir: Path) -> None:
    t = load("candidate50_main", RUN / "train.py")
    build_config = t.build_config
    t.build_config = lambda: build_config(depth=MAIN["depth"], n_embd=MAIN["n_embd"])
    t.HOSTMEM_ROWS, t.HOSTMEM_PRIME, t.HOSTMEM_DIM = SMALL_ROWS, SMALL_PRIME, MAIN["dim"]
    t.ENGRAM_LAYERS = (1, 4)   # the main check trains a 6-block model
    t.PACKED_COMM = False                  # the packed Muon plan needs one rank per chunk (64 on device)
    t.CHECKPOINT_RESERVE_SECONDS = t.HOSTMEM_RESERVE_SECONDS = 0.0
    t.TRAIN_STARTUP_STEPS_EXCLUDED = 1     # restart the budget clock after step 0 of this short CPU run
    sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", str(MAIN["world"]),
                "--device-batch-size", str(MAIN["batch"]),
                "--global-batch-tokens", str(MAIN["batch"] * 1024 * MAIN["world"]),
                "--max-train-seconds", str(MAIN["seconds"]), "--num-steps", "100000", "--no-eval-public",
                "--out-dir", str(out_dir)]
    t.main()


def check_main(t, inference, scratch: Path) -> dict:
    import prepare
    out = scratch / "main"
    shm_root = Path(tempfile.mkdtemp(prefix="claude-hostmem-main-", dir="/dev/shm"))
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="2")
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={MAIN['world']}", str(Path(__file__).resolve()),
           "--main-worker", str(out)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        for p in shm_root.glob("*/*"):
            p.unlink()
        for p in shm_root.glob("*"):
            p.rmdir()
        shm_root.rmdir()
    log = proc.stdout + proc.stderr
    if proc.returncode:
        raise RuntimeError(f"main() failed:\n{log[-6000:]}")
    assert not leftovers, leftovers
    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=True)
    meta, state = payload["meta"], payload["model_state"]
    tables = [state[f"hostmem.{k}.weight"] for k in range(len(t.HOSTMEM_HEADS))]
    assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS) and all(x.dtype == torch.bfloat16 for x in tables)
    assert meta["hostmem_updates"] == meta["step"] and meta["late_ema_samples"] >= 1
    touched = [int((x != 0).any(dim=1).sum()) for x in tables]
    assert all(n > 0 for n in touched), touched
    wrapper = inference.load_for_eval(str(out / "final.pt"), torch.device("cpu"))
    ids = torch.from_numpy(np.random.default_rng(10).integers(0, 32768, size=(1, 64)))
    with torch.no_grad():
        logits = wrapper(ids)
    report = prepare.checkpoint_size_report(out / "final.pt", wrapper.model)
    lines = list(dict.fromkeys(line for line in log.splitlines() if line.startswith("hostmem")))
    assert torch.isfinite(logits).all() and report["within_cap"] and lines
    (out / "final.pt").unlink()
    out.rmdir()
    return {"passed": True, "ranks": MAIN["world"], "depth": MAIN["depth"], "n_embd": MAIN["n_embd"],
            "table_rows": SMALL_ROWS, "table_dim": MAIN["dim"], "steps": meta["step"],
            "hostmem_updates": meta["hostmem_updates"], "rows_trained_per_head": touched,
            "late_ema_samples": meta["late_ema_samples"], "non_param_bytes": report["non_param_bytes"],
            "shm_directory_removed": True, "log_lines": lines[:6]}


# -----------------------------------------------------------------------------
# Checkpoint

def check_checkpoint(t, c, inference, scratch: Path) -> dict:
    import prepare
    with small_tables(t):
        cfg = t.build_config()
        model = build(t, seed=7, external=True)
        with torch.no_grad():
            for block in model.transformer.h:
                block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(13))
        gen = torch.Generator().manual_seed(17)
        tables = [torch.randn(cfg.hostmem_rows, cfg.hostmem_dim, generator=gen) * 0.5 for _ in range(cfg.hostmem_heads)]
        extra = {f"hostmem.{k}.weight": table.to(torch.bfloat16) for k, table in enumerate(tables)}
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            path = Path(tmp) / "final.pt"
            t.save_checkpoint(path, model, {"check": "hostmem"}, extra_state=extra)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            assert list(payload) == list(prepare.CHECKPOINT_PAYLOAD_KEYS)
            assert all(payload["model_state"][k].dtype == torch.bfloat16 for k in extra)
            wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
            report = prepare.checkpoint_size_report(path, wrapper.model)
            names = {n for n, _ in wrapper.model.named_parameters()}
            assert set(extra) <= names
            ids = torch.from_numpy(np.random.default_rng(8).integers(0, 64, size=(1, 96)))
            model.eval()
            with torch.no_grad():
                got = wrapper(ids).float()
                want = model(ids, mem=host_gather(t, tables, ids)).float()
                max_abs = (got - want).abs().max().item()
                zero = (got - model(ids, mem=torch.zeros_like(host_gather(t, tables, ids))).float()).abs().max().item()
            table_bytes = sum(v.numel() * v.element_size() for v in extra.values())
            assert max_abs == 0.0 and zero > 1e-3 and report["within_cap"], (max_abs, zero, report)
            assert report["param_bytes"] >= table_bytes and report["non_param_bytes"] < 1 << 20
            old = Path(tmp) / "old42.pt"
            control = build(c, seed=3)
            t.save_checkpoint(old, control, {"check": "42-layout"})
            t.load_for_eval(str(old), torch.device("cpu"))   # 42 checkpoints stay loadable (config defaults)
            return {"passed": True, "max_abs_logit_diff": max_abs, "hostmem_table_logit_effect": zero,
                    "payload_keys": list(payload), "table_dtype": "torch.bfloat16",
                    "checkpoint_bytes": report["checkpoint_bytes"], "param_bytes": report["param_bytes"],
                    "table_bytes": table_bytes, "non_param_bytes": report["non_param_bytes"],
                    "within_cap": report["within_cap"], "loads_42_checkpoints": True}


# -----------------------------------------------------------------------------
# Contract at full size

def check_contract(t, inference, scratch: Path, full: bool) -> dict:
    import prepare
    t0 = time.time()
    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
    out = {"prepare_check": "check passed", "prepare_check_seconds": round(time.time() - t0, 1),
           "prepare_check_scope": "static AST checks only (forbidden calls/imports, record_step_boundary)"}
    if not full:
        return out
    threads = torch.get_num_threads()
    torch.set_num_threads(min(32, os.cpu_count() or 1))
    try:
        t0 = time.time()
        scoring = build(t, seed=42)
        t_build = time.time() - t0
        cfg = scoring.config
        n_table = sum(p.numel() for n, p in scoring.named_parameters() if n.startswith("hostmem."))
        n_model = sum(p.numel() for n, p in scoring.named_parameters() if not n.startswith("hostmem."))
        assert n_table == 8 * 67108864 * 64 and cfg.hostmem_rows == 67108864
        ids = torch.from_numpy(np.random.default_rng(9).integers(0, 32768, size=(1, 64)))
        keys = t.hostmem_rows(ids, cfg.hostmem_spec, cfg.hostmem_prime, cfg.hostmem_rows)
        gen = torch.Generator().manual_seed(21)
        with torch.no_grad():   # non-zero rows where the probe reads, so the round trip is not vacuous
            for k, table in enumerate(scoring.hostmem):
                rows = keys[..., k].reshape(-1)
                table.weight[rows] = (torch.randn(rows.numel(), cfg.hostmem_dim, generator=gen) * 0.5).to(torch.bfloat16)
            for block in scoring.transformer.h:
                block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(23))
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            path = Path(tmp) / "final.pt"
            train_model = build(t, seed=42, external=True)
            train_model.load_state_dict({k: v for k, v in scoring.state_dict().items() if not k.startswith("hostmem.")})
            t0 = time.time()
            extra = {f"hostmem.{k}.weight": table.weight.detach().clone() for k, table in enumerate(scoring.hostmem)}
            t_clone = time.time() - t0
            t0 = time.time()
            t.save_checkpoint(path, train_model, {"check": "full-size"}, extra_state=extra)
            t_save = time.time() - t0
            del extra, train_model
            t0 = time.time()
            wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
            t_load = time.time() - t0
            report = prepare.checkpoint_size_report(path, wrapper.model)
            scoring.eval()
            with torch.no_grad():
                t0 = time.time()
                got = wrapper(ids)
                t_fwd = time.time() - t0
                want = scoring(ids)
                diff = (got.float() - want.float()).abs().max().item()
                for table in scoring.hostmem:
                    table.weight.zero_()
                effect = (got.float() - scoring(ids).float()).abs().max().item()
            assert report["within_cap"] and diff == 0.0 and effect > 1e-3 and got.shape[-1] == 32768, (report, diff)
            out.update({"full_size_build_seconds": round(t_build, 1), "table_copy_seconds_32_threads": round(t_clone, 2),
                        "full_size_save_seconds": round(t_save, 1), "full_size_load_for_eval_seconds": round(t_load, 1),
                        "full_size_forward_1x64_seconds": round(t_fwd, 2),
                        "hostmem_parameters": n_table, "model_parameters": n_model,
                        "total_parameters": n_table + n_model, "checkpoint_bytes": report["checkpoint_bytes"],
                        "param_bytes": report["param_bytes"], "non_param_bytes": report["non_param_bytes"],
                        "within_cap": report["within_cap"], "logits_equal_after_round_trip": True,
                        "hostmem_logit_effect": effect})
    finally:
        torch.set_num_threads(threads)
    return out


def device_jobs_active() -> list[str]:
    """Training or scoring processes of any session (the run_control launch guard's patterns)."""
    active = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if args and (b"python" in Path(args[0].decode(errors="replace")).name.encode() or b"torchrun" in args[0]):
            if any(a.endswith(b"/train.py") or a == b"core_eval.score" for a in args) or (
                    b"prepare.py" in args and b"eval-public" in args):
                active.append(proc.name)
    return active


def main() -> None:
    if "--exchange-worker" in sys.argv:
        exchange_worker(Path(sys.argv[sys.argv.index("--exchange-worker") + 1]))
        return
    if "--main-worker" in sys.argv:
        main_worker(Path(sys.argv[sys.argv.index("--main-worker") + 1]))
        return
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(expected_source())
        (RUN / "inference.py").write_bytes((PARENT / "inference.py").read_bytes())
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t = load("candidate50", RUN / "train.py")
    c = load("control42", CONTROL / "train.py")
    inference = load("inference50", RUN / "inference.py")
    results = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed"}
    sections = [("source", lambda: check_source(plan)), ("hash", lambda: check_hash(t)),
                ("model", lambda: check_model(t, c)), ("exchange", lambda: check_exchange(t, scratch)),
                ("checkpoint", lambda: check_checkpoint(t, c, inference, scratch)),
                ("main", lambda: check_main(t, inference, scratch)),
                ("contract", lambda: check_contract(t, inference, scratch, "--skip-full" not in sys.argv))]
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    for name, fn in sections:
        if only is None or name in only:
            busy = device_jobs_active()
            if busy and name not in SMALL_SECTIONS:   # heavy sections never run under another session's device job
                raise RuntimeError(f"device jobs active {busy[:4]}; rerun {name} when the host is idle")
            t0 = time.time()
            results[name] = fn()
            results[name]["seconds"] = round(time.time() - t0, 1)
            print(name, json.dumps(results[name])[:400], flush=True)
    if only is None:
        (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    elif "--merge" in sys.argv:   # rerun of single sections, recorded into the existing file
        merged = json.loads((RUN / "artifacts/local-checks.json").read_text())
        merged.update({k: v for k, v in results.items() if k in only})
        merged.setdefault("rerun_sections", {}).update({k: results["checked_at_utc"] for k in only})
        (RUN / "artifacts/local-checks.json").write_text(json.dumps(merged, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("47-hostmem-gated CPU checks: PASS")


if __name__ == "__main__":
    main()
