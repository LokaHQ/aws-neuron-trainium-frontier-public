"""CPU checks for 39-trigram-ve: 33-bigram-ve's source plus two hashed-trigram value tables, against control 33.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/39-trigram-ve/support/check_candidate.py [--write] [--plan] [--scratch DIR]
--write regenerates train.py from 33's source and the CHANGES below; without it the checks only verify.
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
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
WORLD = 64

CHANGES = [
    ("NGRAM_HASHES = ((31337, 27191), (30011, 19997))\n",
     "NGRAM_HASHES = ((31337, 27191), (30011, 19997))\n"
     "# Hashed trigram tables: TRIGRAM_TABLES more [vocab, n_embd] tables indexed by hashes of (t-2, t-1, t), added to the\n"
     "# same bigram sum (layers 0-2). Multipliers stay below 21845 so the three-term int32 sum cannot overflow.\n"
     "TRIGRAM_TABLES = 2\n"
     "TRIGRAM_HASHES = ((20011, 17393, 12007), (19993, 13001, 18911))\n"),
    ("    ngram_tables: int = 0\n", "    ngram_tables: int = 0\n    trigram_tables: int = 0\n"),
    ("        ngram_tables=NGRAM_TABLES,\n", "        ngram_tables=NGRAM_TABLES,\n        trigram_tables=TRIGRAM_TABLES,\n"),
    ("class _HashEmbeddingNki(torch.autograd.Function):\n",
     "def trigram_ids(idx: torch.Tensor, table: int, rows: int) -> torch.Tensor:\n"
     "    \"\"\"Bucket of each (t-2, t-1, t) token triple under trigram hash head `table`, in [0, NGRAM_PRIME).\n\n"
     "    Positions 0 and 1 of every row lack two previous tokens and use the reserved rows rows-1 and rows-2.\n"
     "    Causal, per-row and stateless; int32 arithmetic stays below 2**31 for token ids below 32768.\"\"\"\n"
     "    a, b, c = TRIGRAM_HASHES[table]\n"
     "    t = idx.to(torch.int32)\n"
     "    tri = (a * t[:, 2:] + b * t[:, 1:-1] + c * t[:, :-2]) % NGRAM_PRIME\n"
     "    return torch.cat((torch.full_like(t[:, :1], rows - 1), torch.full_like(t[:, :1], rows - 2), tri), dim=1)\n\n\n"
     "class _HashEmbeddingNki(torch.autograd.Function):\n"),
    ("             for _ in range(config.ngram_tables)])\n",
     "             for _ in range(config.ngram_tables)])\n"
     "        self.trigram_embeds = nn.ModuleList(\n"
     "            [nn.Embedding(padded_vocab_size, config.n_embd, _weight=torch.zeros(padded_vocab_size, config.n_embd))\n"
     "             for _ in range(config.trigram_tables)])\n"),
    ("        for ng in self.ngram_embeds:\n            torch.nn.init.zeros_(ng.weight)\n",
     "        for ng in self.ngram_embeds:\n            torch.nn.init.zeros_(ng.weight)\n        for tg in self.trigram_embeds:\n            torch.nn.init.zeros_(tg.weight)\n"),
    ("        ve_params = [ve.weight for ve in self.value_embeds] + [ng.weight for ng in self.ngram_embeds]\n",
     "        ve_params = ([ve.weight for ve in self.value_embeds] + [ng.weight for ng in self.ngram_embeds]\n"
     "                     + [tg.weight for tg in self.trigram_embeds])\n"),
    ("            ng = parts[0]\n            for part in parts[1:]:\n                ng = ng + part\n",
     "            ng = parts[0]\n            for part in parts[1:]:\n                ng = ng + part\n"
     "            if len(self.trigram_embeds) > 0:\n"
     "                tids = [trigram_ids(idx, i, rows) for i in range(len(self.trigram_embeds))]\n"
     "                if self.use_nki_glue and idx.device.type == \"neuron\":\n"
     "                    tparts = [_HashEmbeddingNki.apply(j, e.weight) for j, e in zip(tids, self.trigram_embeds)]\n"
     "                else:\n"
     "                    tparts = [e(j).to(COMPUTE_DTYPE) for j, e in zip(tids, self.trigram_embeds)]\n"
     "                for part in tparts:\n"
     "                    ng = ng + part\n"),
    ('        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on layers 0-{VALUE_EMBEDS - 1}")\n',
     '        print(f"ngram_tables:      {NGRAM_TABLES} bigram + {TRIGRAM_TABLES} trigram hashed tables on layers 0-{VALUE_EMBEDS - 1}")\n'),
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
    assert (RUN / "train.py").read_text() == expected_source(), "source must be 33 plus CHANGES"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "33-bigram-ve plus two hashed-trigram value tables on layers 0-2 (CHANGES in this script)",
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
    for table, (a, b, c) in enumerate(t.TRIGRAM_HASHES):
        ids = t.trigram_ids(idx, table, rows)
        ref = (a * idx[:, 2:].long() + b * idx[:, 1:-1].long() + c * idx[:, :-2].long()) % t.NGRAM_PRIME
        assert ids.dtype == torch.int32 and torch.equal(ids[:, 2:].long(), ref), "int32 hash must equal the int64 reference"
        assert torch.all(ids[:, 0] == rows - 1) and torch.all(ids[:, 1] == rows - 2) and int(ids[:, 2:].max()) < t.NGRAM_PRIME
        changed = idx.clone()
        changed[:, 500] = (changed[:, 500] + 1) % 32768
        diff = (t.trigram_ids(changed, table, rows) != ids).any(dim=0).nonzero().flatten().tolist()
        assert diff == [500, 501, 502], diff
        assert 3 * max(a, b, c) * 32767 < 2**31
    same = (t.trigram_ids(idx, 0, rows)[:, 2:] == t.trigram_ids(idx, 1, rows)[:, 2:]).float().mean().item()
    return {"passed": True, "prime": t.NGRAM_PRIME, "trigram_hashes": [list(h) for h in t.TRIGRAM_HASHES],
            "reserved_rows": [rows - 1, rows - 2], "causal_window": "positions p, p+1 and p+2 only",
            "int32_matches_int64_reference": True, "head_agreement_rate": same}


def check_model(t, c) -> dict:
    tc, cc = dict(vars(t.build_config())), dict(vars(c.build_config()))
    assert tc.pop("trigram_tables") == 2 and "trigram_tables" not in cc and tc == cc, (tc, cc)
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    new = sorted(set(ours) - set(theirs))
    assert new == ["trigram_embeds.0.weight", "trigram_embeds.1.weight"], new
    assert set(theirs) <= set(ours) and all(torch.equal(ours[k], theirs[k]) for k in theirs), "shared init must equal 33"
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
    grads = [model.trigram_embeds[i].weight.grad for i in range(2)]
    touched = [int((g.abs().sum(dim=1) > 0).sum()) for g in grads]
    expected_rows = [len(set(t.trigram_ids(x, i, 32768).flatten().tolist())) for i in range(2)]
    assert all(0 < n <= e for n, e in zip(touched, expected_rows)), (touched, expected_rows)
    groups = model.setup_optimizer().param_groups
    cgroups = control.setup_optimizer().param_groups
    def shapes(gs):
        return sorted((g["kind"], g["lr"], len(g["params"])) for g in gs)
    ve_group = [g for g in groups if g["kind"] == "adamw" and any(p is model.trigram_embeds[0].weight for p in g["params"])]
    assert len(ve_group) == 1 and len(ve_group[0]["params"]) == 7
    assert abs(ve_group[0]["lr"] - t.VALUE_EMBED_LR * (1024 / 768) ** -0.5) < 1e-12
    ours_s, theirs_s = shapes(groups), shapes(cgroups)
    vlr = ve_group[0]["lr"]
    assert [s for s in ours_s if s[1] != vlr] == [s for s in theirs_s if s[1] != vlr], (ours_s, theirs_s)
    assert [s[2] for s in theirs_s if s[1] == vlr] == [5], theirs_s
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed = build(t).setup_optimizer()
    finally:
        t._dp_world_rank = real
    mu = packed._muon
    tables = packed._tables if hasattr(packed, "_tables") else None
    n_tables = len(tables["params"]) if isinstance(tables, dict) and "params" in tables else None
    assert mu["count"] == 54 and mu["grad"].dtype == torch.float32 and n_tables == 9, (mu["count"], n_tables)
    return {"passed": True, "config_identical_except_ngram_tables": True, "new_parameters": new,
            "init_bitwise_equal_to_control_on_shared_parameters": True, "ngram_tables_zero": True,
            "initial_logits_bitwise_equal_to_control": logits_equal, "init_loss": loss.item(),
            "trigram_rows_with_gradient": touched, "trigram_distinct_ids": expected_rows,
            "value_group_tables": 7, "value_group_lr": ve_group[0]["lr"], "other_groups_unchanged": True,
            "packed_chunks": mu["count"], "grad_shard_dtype": str(mu["grad"].dtype), "packed_tables": n_tables}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    with torch.no_grad():
        for i, tg in enumerate(model.trigram_embeds):
            tg.weight.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(11 + i))
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(13))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "trigram-ve"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        import prepare
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            max_abs = (wrapper(ids).float() - model(ids).float()).abs().max().item()
            without = model.trigram_embeds[0].weight.clone()
            model.trigram_embeds[0].weight.zero_()
            effect = (wrapper(ids).float() - model(ids).float()).abs().max().item()
            model.trigram_embeds[0].weight.copy_(without)
        assert max_abs <= 1e-5 and effect > 1e-3 and report["within_cap"], (max_abs, effect, report)
        return {"passed": True, "max_abs_logit_diff": max_abs, "trigram_table_logit_effect": effect,
                "checkpoint_bytes": path.stat().st_size, "non_param_bytes": report["non_param_bytes"]}


def main() -> None:
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(expected_source())
        (RUN / "inference.py").write_bytes((CONTROL / "inference.py").read_bytes())
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t = load("candidate39", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    inference = load("inference39", RUN / "inference.py")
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
    print("39-trigram-ve CPU checks: PASS")


if __name__ == "__main__":
    main()
