"""CPU checks for the 16-layer candidate against its parent 06-norm-restore.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/25-depth16/support/check_candidate.py [--plan] [--scratch DIR]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled
island executes here, so device memory, compile time and step time stay unmeasured.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/06-norm-restore"
WORLD = 64


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(plan: dict | None) -> dict:
    run_train, parent_train = RUN / "train.py", PARENT / "train.py"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    diff = [line for line in difflib.unified_diff(
        parent_train.read_text().splitlines(), run_train.read_text().splitlines(), lineterm="", n=0)
        if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    assert diff == ["-DEPTH = 9", "+DEPTH = 16"], diff
    out = {"changed_lines": diff, "inference_identical_to_parent": True,
           "parent_train_sha256": digest(parent_train), "train_sha256": digest(run_train),
           "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["parent_train_sha256"] == plan["parent_provenance"]["parent_source_sha256"]
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


def check_config(t, p) -> dict:
    cand, parent = t.build_config(), p.build_config()
    assert cand.n_layer == 16 and parent.n_layer == 9
    a, b = dict(vars(cand)), dict(vars(parent))
    assert {k for k in a if a[k] != b[k]} == {"n_layer"}, (a, b)
    return {"passed": True, "candidate": a, "only_difference": "n_layer 9 -> 16"}


def matrix_groups(model) -> dict:
    """Matrix counts of the trainer's own Anvil groups (setup_optimizer), keyed like its log."""
    groups = [g for g in model.setup_optimizer().param_groups if g["kind"] == "anvil"]
    return {f"{g['unit_shape'][0]}x{g['unit_shape'][1]}": sum(g["splits"]) for g in groups}


def check_model(t, p) -> dict:
    t.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(42)
    model = t.GPT(t.build_config())
    model.init_weights()
    torch.manual_seed(42)
    parent = p.GPT(p.build_config())
    parent.init_weights()
    n_cand = sum(q.numel() for q in model.parameters())
    n_parent = sum(q.numel() for q in parent.parameters())
    assert n_parent == 195_036_182, n_parent
    per_layer = sum(q.numel() for q in model.blocks[1].parameters())
    block_scales_delta = 7 * model.block_scales.shape[1]
    assert n_cand == n_parent + 7 * per_layer + block_scales_delta, (n_cand, n_parent, per_layer)

    xsa = [i for i, b in enumerate(model.blocks) if b.attn.use_xsa]
    ve = {i: b.attn.ve_index for i, b in enumerate(model.blocks) if b.attn.ve_index is not None}
    assert xsa == [13, 14, 15] and ve == {0: 0, 15: 0}, (xsa, ve)
    skip_pairs = (len(model.blocks) - 1) // 2
    assert skip_pairs == 7

    groups, parent_groups = matrix_groups(model), matrix_groups(parent)
    shards = {k: math.ceil(v / WORLD) for k, v in groups.items()}
    assert all(s == 1 for s in shards.values()), (groups, shards)

    rng = np.random.default_rng(4)
    V = model.config.vocab_size
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    model.float()
    loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss) and abs(loss.item() - math.log(V)) < 1.0, loss.item()
    missing = [n for n, q in model.named_parameters() if q.grad is None]
    nonfinite = [n for n, q in model.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
    assert not nonfinite, nonfinite
    new_blocks = [n for n, q in model.named_parameters()
                  if n.startswith("transformer.h.") and int(n.split(".")[2]) >= 9 and q.grad is None]
    return {"passed": True, "parameters": n_cand, "parent_parameters": n_parent,
            "added_parameters": n_cand - n_parent, "per_block_parameters": per_layer,
            "block_matrices": groups, "parent_block_matrices": parent_groups,
            "anvil_matrices_per_rank_at_64": shards, "xsa_layers": xsa, "value_embed_layers": ve,
            "skip_pairs": skip_pairs, "init_loss": loss.item(),
            "params_without_grad": missing, "new_block_params_without_grad": new_blocks}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    t.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(7)
    model = t.GPT(t.build_config())
    model.init_weights()
    with torch.no_grad():
        for q in model.parameters():
            q.add_(0.01 * torch.randn_like(q))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "depth16"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        import prepare
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            ref = model(ids)
            got = wrapper(ids)
        assert got.shape[-1] == 32768 and torch.isfinite(got).all()
        max_abs = (got.float() - ref.float()).abs().max().item()
        assert max_abs <= 1e-5, max_abs
        assert wrapper.model.config.n_layer == 16
        assert report["within_cap"] and report["headroom_bytes"] > 0, report
        return {"passed": True, "max_abs_logit_diff": max_abs, "loaded_n_layer": 16,
                "checkpoint_bytes": path.stat().st_size,
                "size_report": {k: v for k, v in report.items() if isinstance(v, (int, float, bool, str))}}


def main() -> None:
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(32, torch.get_num_threads()))
    t = load("candidate25", RUN / "train.py")
    p = load("parent06", PARENT / "train.py")
    inference = load("inference25", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "config": check_config(t, p),
        "model": check_model(t, p),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("25-depth16 CPU checks: PASS")


if __name__ == "__main__":
    main()
