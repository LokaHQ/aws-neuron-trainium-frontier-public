"""CPU checks for 56-matrix-lr125: 33-bigram-ve's source with one hyperparameter changed, against control 33.

Change: MATRIX_LR 0.04375 -> 0.0546875 in 33-bigram-ve's source (plus a comment).
Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/56-matrix-lr125/support/check_candidate.py [--plan] [--scratch DIR] [--threads N]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
KIND = "matrix_lr125"
OLD = 'MATRIX_LR = 0.04375\n'
NEW = '# 56: 1.25 x the 9-block rate. 51 (0.75x) learned more slowly from the start (BPB +0.0046), so the rate is not too\n# high for 16 blocks; this tests the other side.\nMATRIX_LR = 0.0546875\n'


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(plan: dict | None) -> dict:
    control = (CONTROL / "train.py").read_text()
    if OLD is None:
        assert (RUN / "train.py").read_text() == control, "source must be 33's, bitwise"
    else:
        assert control.count(OLD) == 1
        assert (RUN / "train.py").read_text() == control.replace(OLD, NEW), "source must be 33 with the one change"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "MATRIX_LR 0.04375 -> 0.0546875 in 33-bigram-ve's source (plus a comment)", "inference_identical_to_control": True,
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


def groups(module, model):
    return sorted((g["kind"], round(g["lr"], 12), len(g["params"])) for g in model.setup_optimizer().param_groups)


def check_knob(t, c) -> dict:
    if KIND == "cooldown":
        assert t.COOLDOWN_FRACTION == 0.25 and c.COOLDOWN_FRACTION == 0.50
        assert t.COOLDOWN_FLOOR == c.COOLDOWN_FLOOR == 0.02 and t.WARMUP_STEPS == c.WARMUP_STEPS
        flat = [t.lr_multiplier(1000, p) for p in (0.0, 0.3, 0.5, 0.6, 0.7, 0.75)]
        assert all(v == 1.0 for v in flat), flat
        assert c.lr_multiplier(1000, 0.6) < 1.0 and t.lr_multiplier(1000, 0.8) < 1.0
        assert t.lr_multiplier(1000, 1.0) == c.lr_multiplier(1000, 1.0) == 0.02
        # Same quantized 1 - sqrt(t) shape, compressed into the final quarter.
        # x = k/32 keeps every progress value and window fraction exact in binary, so the shapes must match exactly.
        shape = [(k, t.lr_multiplier(1000, 0.75 + 0.25 * k / 32), c.lr_multiplier(1000, 0.5 + 0.5 * k / 32)) for k in range(33)]
        assert all(a == b for _, a, b in shape), shape
        assert [t.lr_multiplier(s, 0.0) for s in range(25)] == [c.lr_multiplier(s, 0.0) for s in range(25)]
        return {"cooldown_starts_at_progress": 0.75, "flat_until_0.75": True, "floor": 0.02,
                "same_shape_over_window": True, "warmup_identical": True,
                "lr_at_progress": {str(p): t.lr_multiplier(1000, p) for p in (0.5, 0.8, 0.9, 0.95, 1.0)},
                "control_lr_at_progress": {str(p): c.lr_multiplier(1000, p) for p in (0.5, 0.8, 0.9, 0.95, 1.0)}}
    if KIND == "matrix_lr":
        assert t.MATRIX_LR == 0.0328125 and c.MATRIX_LR == 0.04375
        gt, gc = groups(t, build(t)), groups(c, build(c))
        anvil_t = [g for g in gt if g[0] == "anvil"]
        anvil_c = [g for g in gc if g[0] == "anvil"]
        assert anvil_t and all(g[1] == 0.0328125 for g in anvil_t) and all(g[1] == 0.04375 for g in anvil_c)
        assert [g for g in gt if g[0] != "anvil"] == [g for g in gc if g[0] != "anvil"], "AdamW groups must be 33's"
        return {"anvil_groups": len(anvil_t), "anvil_lr": 0.0328125, "control_anvil_lr": 0.04375,
                "adamw_groups_identical": True}
    if KIND == "matrix_lr125":
        assert t.MATRIX_LR == 0.0546875 and c.MATRIX_LR == 0.04375
        gt, gc = groups(t, build(t)), groups(c, build(c))
        anvil_t = [g for g in gt if g[0] == "anvil"]
        anvil_c = [g for g in gc if g[0] == "anvil"]
        assert anvil_t and all(g[1] == 0.0546875 for g in anvil_t) and all(g[1] == 0.04375 for g in anvil_c)
        assert [g for g in gt if g[0] != "anvil"] == [g for g in gc if g[0] != "anvil"], "AdamW groups must be 33's"
        return {"anvil_groups": len(anvil_t), "anvil_lr": 0.0546875, "control_anvil_lr": 0.04375,
                "adamw_groups_identical": True}
    if KIND == "ema":
        p_t = inspect.signature(t.LateGroupEMA.__init__).parameters
        p_c = inspect.signature(c.LateGroupEMA.__init__).parameters
        assert p_t["half_life_fraction"].default == 0.05 and p_c["half_life_fraction"].default == 0.02
        for k in ("start_fraction", "period", "blend"):
            assert p_t[k].default == p_c[k].default, k
        # Sample weights of the final window: with a 5% half-life the final 10% is weighted almost evenly.
        n = 50
        w = {name: [0.5 ** ((n - 1 - i) * 0.1 / n / hl) for i in range(n)] for name, hl in (("candidate", 0.05), ("control", 0.02))}
        ratio = {name: v[0] / v[-1] for name, v in w.items()}
        return {"half_life_fraction": 0.05, "control_half_life_fraction": 0.02, "other_defaults_identical": True,
                "first_to_last_sample_weight_ratio_over_final_10pct": ratio}
    if KIND == "batch":
        assert t.resolve_batch(64, 8, 524288) == (8 * 1024 * 64, 1)
        rc = (RUN / "support/run_control.sh").read_text()
        assert "--device-batch-size 8 \\\n  --global-batch-tokens 524288 " in rc and "--device-batch-size 16" not in rc
        launch = ("NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS='--logical-nc-config=2' torchrun --standalone --nproc_per_node=64 "
                  "train.py --device-batch-size 8 --global-batch-tokens 524288")
        proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                               "--inference-py", str(RUN / "inference.py"), "--launch-command", launch],
                              cwd=REPO, capture_output=True, text=True)
        assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
        return {"tokens_per_update": 524288, "device_batch": 8, "grad_accumulation": 1, "run_control_flags": True,
                "launch_command": launch, "launch_command_chars": len(launch), "prepare_check": "check passed"}
    if KIND == "depth":
        assert t.DEPTH == 19 and c.DEPTH == 16
        ct, cc = dict(vars(t.build_config())), dict(vars(c.build_config()))
        assert ct.pop("n_layer") == 19 and cc.pop("n_layer") == 16 and ct == cc, (ct, cc)
        model = build(t)
        real = t._dp_world_rank
        t._dp_world_rank = lambda: (64, 0)
        try:
            packed = build(t).setup_optimizer()
        finally:
            t._dp_world_rank = real
        assert packed._muon["count"] == 64 and len(packed._tables["params"]) == 7
        n = sum(p.numel() for p in model.parameters())
        blocks = model.transformer.h
        ve_layers = [i for i, b in enumerate(blocks) if b.attn.ve_index is not None]
        return {"depth": 19, "control_depth": 16, "config_differs_only_in_n_layer": True, "parameters": n,
                "muon_owner_chunks": packed._muon["count"], "zero_tables": len(packed._tables["params"]),
                "value_embedding_layers": ve_layers, "skip_pairs": (len(blocks) - 1) // 2}
    raise ValueError(KIND)


def check_model(t, c) -> dict:
    if KIND == "depth":   # a different shape: the knob check covers config, chunks and parameters
        model = build(t)
        return {"builds": True, "parameters": sum(p.numel() for p in model.parameters())}
    assert dict(vars(t.build_config())) == dict(vars(c.build_config()))
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    assert list(ours) == list(theirs) and all(torch.equal(ours[k], theirs[k]) for k in ours), "init must equal 33"
    return {"config_identical_to_control": True, "init_bitwise_equal_to_control": True,
            "parameters": sum(p.numel() for p in model.parameters())}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    import prepare
    model = build(t, seed=7)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "56-matrix-lr125"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            max_abs = (wrapper(ids).float() - model(ids).float()).abs().max().item()
        assert max_abs <= 1e-5 and report["within_cap"], (max_abs, report)
        return {"passed": True, "max_abs_logit_diff": max_abs, "checkpoint_bytes": path.stat().st_size}


def main() -> None:
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 16
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(threads, torch.get_num_threads()))
    t = load("candidate_knob", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    inference = load("inference_knob", RUN / "inference.py")
    results = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
               "source": check_source(plan), "knob": check_knob(t, c), "model": check_model(t, c),
               "checkpoint": check_checkpoint(t, inference, scratch)}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("56-matrix-lr125 CPU checks: PASS")


if __name__ == "__main__":
    main()
