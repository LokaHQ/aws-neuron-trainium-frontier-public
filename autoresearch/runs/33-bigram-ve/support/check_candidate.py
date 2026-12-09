"""CPU checks for 33-bigram-ve: 31-depth16-ve3's source plus two hashed-bigram value tables, against control 31.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/33-bigram-ve/support/check_candidate.py [--write] [--plan] [--scratch DIR]
--write regenerates train.py from 31's source and the CHANGES below; without it the checks only verify.
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/31-depth16-ve3"
WORLD = 64

CHANGES = [
    ("""# 0: full-width tables; r > 0: [vocab, r] tables with a learned r -> n_embd projection each.
VALUE_EMBED_DIM = 0
""", """# 0: full-width tables; r > 0: [vocab, r] tables with a learned r -> n_embd projection each.
VALUE_EMBED_DIM = 0
# Hashed bigram value tables (Engram-style multi-head hashing): NGRAM_TABLES [vocab, n_embd] tables, each
# indexed by its own hash of the (previous, current) token pair. Their sum is added to the value
# embedding of the first VALUE_EMBEDS layers. Zero-initialized; trained in the value-table group.
NGRAM_TABLES = 2
NGRAM_PRIME = 32749
NGRAM_HASHES = ((31337, 27191), (30011, 19997))
"""),
    ("""    value_embeds: int = 0
""", """    value_embeds: int = 0
    ngram_tables: int = 0
"""),
    ("""        value_embeds=VALUE_EMBEDS,
""", """        value_embeds=VALUE_EMBEDS,
        ngram_tables=NGRAM_TABLES,
"""),
    ("""class _NormSmear(torch.autograd.Function):
""", """def ngram_ids(idx: torch.Tensor, table: int, rows: int) -> torch.Tensor:
    \"\"\"Bucket of each (previous, current) token pair under hash head `table`, in [0, NGRAM_PRIME).

    The first position of every row has no previous token and uses the reserved last row. Causal,
    per-row and stateless; int32 arithmetic stays below 2**31 for token ids below 32768.\"\"\"
    a, b = NGRAM_HASHES[table]
    t = idx.to(torch.int32)
    pair = (a * t[:, 1:] + b * t[:, :-1]) % NGRAM_PRIME
    return torch.cat((torch.full_like(t[:, :1], rows - 1), pair), dim=1)


class _HashEmbeddingNki(torch.autograd.Function):
    \"\"\"_EmbeddingNki for hashed ids: the table gradient always comes from the full-row one-hot GEMM
    on the given ids, because the compact path's token mapping does not apply to hashed rows.\"\"\"

    @staticmethod
    def forward(ctx, ids, weight):
        ctx.save_for_backward(ids)
        ctx.vocab = weight.shape[0]
        return F.embedding(ids, weight.to(COMPUTE_DTYPE))

    @staticmethod
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        if EMB_BWD_FP8:
            return None, embedding_bwd8[2](ids.reshape(-1).to(torch.int32), flat, _COMPILED_EMB8_SCALE(flat),
                                           ctx.vocab)
        return None, embedding_bwd[2](ids.reshape(-1).to(torch.int32), flat, ctx.vocab)


class _NormSmear(torch.autograd.Function):
"""),
    ("""            if VALUE_EMBED_DIM else [])
""", """            if VALUE_EMBED_DIM else [])
        # Zero tables built without drawing from the RNG, so every other initial weight matches 31.
        self.ngram_embeds = nn.ModuleList(
            [nn.Embedding(padded_vocab_size, config.n_embd, _weight=torch.zeros(padded_vocab_size, config.n_embd))
             for _ in range(config.ngram_tables)])
"""),
    ("""        for ve in self.value_embeds:
            torch.nn.init.normal_(ve.weight, mean=0.0, std=0.8)
""", """        for ve in self.value_embeds:
            torch.nn.init.normal_(ve.weight, mean=0.0, std=0.8)
        for ng in self.ngram_embeds:
            torch.nn.init.zeros_(ng.weight)
"""),
    ("""        ve_params = [ve.weight for ve in self.value_embeds]
""", """        ve_params = [ve.weight for ve in self.value_embeds] + [ng.weight for ng in self.ngram_embeds]
"""),
    ("""            if len(self.ve_proj) > 0:
                ves = [proj(v) for proj, v in zip(self.ve_proj, ves)]
""", """            if len(self.ve_proj) > 0:
                ves = [proj(v) for proj, v in zip(self.ve_proj, ves)]
        ng = None
        if len(self.ngram_embeds) > 0:
            rows = self.ngram_embeds[0].weight.shape[0]
            ids = [ngram_ids(idx, i, rows) for i in range(len(self.ngram_embeds))]
            if self.use_nki_glue and idx.device.type == "neuron":
                parts = [_HashEmbeddingNki.apply(j, e.weight) for j, e in zip(ids, self.ngram_embeds)]
            else:
                parts = [e(j).to(COMPUTE_DTYPE) for j, e in zip(ids, self.ngram_embeds)]
            ng = parts[0]
            for part in parts[1:]:
                ng = ng + part
"""),
    ("""            ve = ves[vi] if ves is not None and vi is not None else None
""", """            ve = ves[vi] if ves is not None and vi is not None else None
            if ng is not None and ve is not None and layer_idx < self.config.value_embeds:
                ve = ve + ng
"""),
    ("""        print(f"bigram_vocab_dim:  {BIGRAM_VOCAB_SIZE}x{BIGRAM_DIM}")
""", """        print(f"bigram_vocab_dim:  {BIGRAM_VOCAB_SIZE}x{BIGRAM_DIM}")
        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on layers 0-{VALUE_EMBEDS - 1}")
"""),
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
    text = (CONTROL / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old[:80]
        text = text.replace(old, new)
    return text


def check_source(plan: dict | None) -> dict:
    assert (RUN / "train.py").read_text() == expected_source(), "source must be 31 plus CHANGES"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "31-depth16-ve3 plus two hashed-bigram value tables on layers 0-2 (CHANGES in this script)",
           "replacements": len(CHANGES), "inference_identical_to_control": True,
           "control_train_sha256": digest(CONTROL / "train.py"), "train_sha256": digest(RUN / "train.py"),
           "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["control_train_sha256"] == plan["control"]["source_sha256"]
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


def build(module, seed: int = 42):
    module.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(seed)
    model = module.GPT(module.build_config())
    model.init_weights()
    return model


def check_hash(t) -> dict:
    rng = np.random.default_rng(3)
    idx = torch.from_numpy(rng.integers(0, 32768, size=(4, 1024))).to(torch.int32)
    idx[0, :8] = 32767
    rows = 32768
    for table, (a, b) in enumerate(t.NGRAM_HASHES):
        ids = t.ngram_ids(idx, table, rows)
        ref = (a * idx[:, 1:].long() + b * idx[:, :-1].long()) % t.NGRAM_PRIME
        assert ids.dtype == torch.int32 and torch.equal(ids[:, 1:].long(), ref), "int32 hash must equal the int64 reference"
        assert torch.all(ids[:, 0] == rows - 1) and int(ids[:, 1:].max()) < t.NGRAM_PRIME < rows - 1
        changed = idx.clone()
        changed[:, 500] = (changed[:, 500] + 1) % 32768
        diff = (t.ngram_ids(changed, table, rows) != ids).any(dim=0).nonzero().flatten().tolist()
        assert diff == [500, 501], diff
    other = t.ngram_ids(idx, 1, rows)
    same = (t.ngram_ids(idx, 0, rows)[:, 1:] == other[:, 1:]).float().mean().item()
    assert max(a for a, _ in t.NGRAM_HASHES) * 32767 + max(b for _, b in t.NGRAM_HASHES) * 32767 < 2**31
    return {"passed": True, "prime": t.NGRAM_PRIME, "hashes": [list(h) for h in t.NGRAM_HASHES],
            "first_position_row": rows - 1, "causal_window": "positions p and p+1 only",
            "int32_matches_int64_reference": True, "head_agreement_rate": same}


def check_model(t, c) -> dict:
    tc, cc = dict(vars(t.build_config())), dict(vars(c.build_config()))
    assert tc.pop("ngram_tables") == 2 and "ngram_tables" not in cc and tc == cc, (tc, cc)
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    new = sorted(set(ours) - set(theirs))
    assert new == ["ngram_embeds.0.weight", "ngram_embeds.1.weight"], new
    assert set(theirs) <= set(ours) and all(torch.equal(ours[k], theirs[k]) for k in theirs), "shared init must equal 31"
    assert all(int(torch.count_nonzero(ours[k])) == 0 for k in new) and ours[new[0]].shape == (32768, 1024)
    rng = np.random.default_rng(4)
    V = model.config.vocab_size
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    model.float()
    control.float()
    model.eval()
    control.eval()
    with torch.no_grad():
        logits_equal = torch.equal(model(x), control(x))
    assert logits_equal, "zero tables must leave the initial forward unchanged"
    model.train()
    # Attention out-projections start at zero, so no value-side gradient exists at the first step (the same
    # holds for the value tables); give them small weights, as after one update, to test the gradient path.
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(5))
    loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [model.ngram_embeds[i].weight.grad for i in range(2)]
    touched = [int((g.abs().sum(dim=1) > 0).sum()) for g in grads]
    expected_rows = [len(set(t.ngram_ids(x, i, 32768).flatten().tolist())) for i in range(2)]
    assert all(0 < n <= e for n, e in zip(touched, expected_rows)), (touched, expected_rows)
    groups = model.setup_optimizer().param_groups
    cgroups = control.setup_optimizer().param_groups
    def shapes(gs):
        return sorted((g["kind"], g["lr"], len(g["params"])) for g in gs)
    ve_group = [g for g in groups if g["kind"] == "adamw" and any(p is model.ngram_embeds[0].weight for p in g["params"])]
    assert len(ve_group) == 1 and len(ve_group[0]["params"]) == 5
    assert abs(ve_group[0]["lr"] - t.VALUE_EMBED_LR * (1024 / 768) ** -0.5) < 1e-12
    ours_s, theirs_s = shapes(groups), shapes(cgroups)
    assert [s for s in ours_s if s[2] != 5] == [s for s in theirs_s if s[2] != 3], (ours_s, theirs_s)
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed = build(t).setup_optimizer()
    finally:
        t._dp_world_rank = real
    mu = packed._muon
    tables = packed._tables if hasattr(packed, "_tables") else None
    n_tables = len(tables["params"]) if isinstance(tables, dict) and "params" in tables else None
    assert mu["count"] == 54 and mu["grad"].dtype == torch.float32 and n_tables == 7, (mu["count"], n_tables)
    return {"passed": True, "config_identical_except_ngram_tables": True, "new_parameters": new,
            "init_bitwise_equal_to_control_on_shared_parameters": True, "ngram_tables_zero": True,
            "initial_logits_bitwise_equal_to_control": logits_equal, "init_loss": loss.item(),
            "ngram_rows_with_gradient": touched, "ngram_distinct_ids": expected_rows,
            "value_group_tables": 5, "value_group_lr": ve_group[0]["lr"], "other_groups_unchanged": True,
            "packed_chunks": mu["count"], "grad_shard_dtype": str(mu["grad"].dtype), "packed_tables": n_tables}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    with torch.no_grad():
        for i, ng in enumerate(model.ngram_embeds):
            ng.weight.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(11 + i))
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(13))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "bigram-ve"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        import prepare
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            max_abs = (wrapper(ids).float() - model(ids).float()).abs().max().item()
            without = model.ngram_embeds[0].weight.clone()
            model.ngram_embeds[0].weight.zero_()
            effect = (wrapper(ids).float() - model(ids).float()).abs().max().item()
            model.ngram_embeds[0].weight.copy_(without)
        assert max_abs <= 1e-5 and effect > 1e-3 and report["within_cap"], (max_abs, effect, report)
        return {"passed": True, "max_abs_logit_diff": max_abs, "ngram_table_logit_effect": effect,
                "checkpoint_bytes": path.stat().st_size, "non_param_bytes": report["non_param_bytes"]}


def main() -> None:
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(expected_source())
        (RUN / "inference.py").write_bytes((CONTROL / "inference.py").read_bytes())
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t = load("candidate33", RUN / "train.py")
    c = load("control31", CONTROL / "train.py")
    inference = load("inference33", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "hash": check_hash(t),
        "model": check_model(t, c),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("33-bigram-ve CPU checks: PASS")


if __name__ == "__main__":
    main()
