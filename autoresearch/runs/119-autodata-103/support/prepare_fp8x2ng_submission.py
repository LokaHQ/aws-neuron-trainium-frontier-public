"""Package the captured fp8x2ng source with its active experiment settings frozen."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import zipfile

REPO = Path(__file__).resolve().parents[4]
SNAPSHOT = REPO / "autoresearch/runs/119-autodata-103/artifacts/submission-fp8x2ng-20261031-01"


def import_source(name: str, path: Path):
    """Import a captured module under a unique name without launching training."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def freeze(source: bytes, switches: dict[str, str]) -> tuple[bytes, int]:
    """Replace R119 environment reads with captured values or their source defaults."""
    # Membership tests can occur inside a get() default; freeze them first.
    membership_count = 0
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In)
                and ast.unparse(node.comparators[0]) == "os.environ" and isinstance(node.left, ast.Constant)
                and str(node.left.value).startswith("R119_")):
            old = ast.get_source_segment(source.decode(), node).encode()
            assert source.count(old) == 1
            source = source.replace(old, repr(node.left.value in switches).encode())
            membership_count += 1
    tree = ast.parse(source)
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    edits = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and ast.unparse(node.func) == "os.environ.get"
                and node.args and isinstance(node.args[0], ast.Constant)
                and str(node.args[0].value).startswith("R119_")):
            key = node.args[0].value
            replacement = (repr(switches[key]) if key in switches else
                           ast.get_source_segment(source.decode(), node.args[1]) if len(node.args) > 1 else "None")
        elif (isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ"
              and isinstance(node.slice, ast.Constant) and str(node.slice.value).startswith("R119_")
              and isinstance(node.ctx, ast.Load)):
            replacement = repr(switches[node.slice.value]) if node.slice.value in switches else "None"
        elif (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In)
              and ast.unparse(node.comparators[0]) == "os.environ" and isinstance(node.left, ast.Constant)
              and str(node.left.value).startswith("R119_")):
            replacement = repr(node.left.value in switches)
        else:
            continue
        replacement = "(" + replacement + ")"
        edits.append((offsets[node.lineno - 1] + node.col_offset,
                      offsets[node.end_lineno - 1] + node.end_col_offset, replacement.encode()))
    # No selected expression contains another selected expression in this source.
    ascending = sorted(edits)
    assert all(a[1] <= b[0] for a, b in zip(ascending, ascending[1:]))
    for start, end, replacement in reversed(ascending):
        source = source[:start] + replacement + source[end:]
    compile(source, "train.py", "exec")
    return source, len(edits) + membership_count


def check_fp8_checkpoint(train, inference_path: Path) -> None:
    """Exercise a tiny FP8-host checkpoint with an active causal n-gram mixture."""
    import numpy as np
    import torch

    inference = import_source("_fp8x2ng_inference_check", inference_path)
    config = train.GPTConfig(
        sequence_len=1024, vocab_size=32768, n_layer=2, n_head=1, n_embd=16,
        use_bigram_hash=False, use_ortho_init=False, xsa_last_n=1, value_embeds=1,
        hostmem_heads=1, hostmem_rows=32, hostmem_dim=8, hostmem_prime=31,
        hostmem_spec=((3, 5),), hostmem_table_fp8=True, hostmem_fp8_exp=0,
        ngram_orders=(2,), ngram_buckets=32, ngram_topm=2,
    )
    torch.manual_seed(42)
    model = train.GPT(config)
    model.init_weights()
    with torch.no_grad():
        model.hostmem[0].weight.copy_(torch.linspace(-1, 1, 256).reshape(32, 8))
        h, _ = train.ngram_hashes(np.array([[1, 2, 3, 4]]), (2,))
        table, _ = train.ngram_build_table(
            32, (2,), np.array([h[2][0, 1]], dtype=np.uint64), np.array([0]), np.array([3]),
            np.array([6]), np.array([8]), np.array([1.0]),
        )
        model.ngram.table.copy_(torch.from_numpy(table))
        model.ngram.weights.fill_(-1.0)
    with tempfile.TemporaryDirectory(prefix="fp8x2ng-checkpoint-") as temp:
        path = Path(temp) / "tiny.pt"
        train.save_checkpoint(path, model, {"probe": "CPU FP8 host + active ngram"})
        wrapped = inference.load_for_eval(str(path), torch.device("cpu"))
        loaded = sys.modules[wrapped.model.__class__.__module__]
        assert wrapped.model.hostmem[0].weight.dtype == torch.float8_e4m3fn
        assert loaded.COMPUTE_DTYPE == torch.float32 and wrapped.model.ngram.ready()
        ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        with torch.no_grad():
            logits = wrapped(ids)
            assert logits.shape == (2, 4, 32768) and logits.dtype == torch.float32
            assert torch.isfinite(logits).all()
            torch.testing.assert_close(logits[:1], wrapped(ids[:1]), rtol=0, atol=0)
            changed = ids[:1].clone()
            changed[0, 3] = 7
            torch.testing.assert_close(logits[:1, :3], wrapped(changed)[:, :3], rtol=0, atol=0)
        from core_eval import evaluator
        state = evaluator.snapshot_model_state(wrapped)
        evaluator.validate_inference_behavior(wrapped, torch.device("cpu"), 32768, batch_sizes=(2,))
        evaluator.assert_model_state_unchanged(wrapped, state)
    print("CPU FP8 checkpoint + active ngram: PASS (fp32 logits, causal, batch independent, state invariant)")


def main() -> None:
    """Verify captured provenance, prepare the upload and run disposable CPU checks."""
    sys.path.insert(0, str(REPO))
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    for name, metadata in manifest.items():
        data = (SNAPSHOT / name).read_bytes()
        assert len(data) == metadata["bytes"] and hashlib.sha256(data).hexdigest() == metadata["sha256"]
    records = json.loads((SNAPSHOT / "active-environment.json").read_text())
    assert len(records) == 1
    switches = records[0]["env"]
    assert switches["R119_MASK"] == "" and switches["R119_NGRAM"] == "1"
    assert switches["R119_HOSTMEM_FP8"] == "1" and switches["R119_HOSTMEM_ROWS_MULT"] == "2"
    source, edit_count = freeze((SNAPSHOT / "train.py").read_bytes(), switches)
    upload = SNAPSHOT / "upload"
    if upload.exists():
        assert (upload / "train.py").read_bytes() == source
        assert (upload / "inference.py").read_bytes() == (SNAPSHOT / "inference.py").read_bytes()
    else:
        upload.mkdir()
        (upload / "train.py").write_bytes(source)
        (upload / "inference.py").write_bytes((SNAPSHOT / "inference.py").read_bytes())
    launch = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
    launch += " --device-type neuron --expected-world-size 64 --device-batch-size 16"
    launch += " --global-batch-tokens 1048576 --max-train-seconds 14400 --num-steps 1000000 --no-eval-public"
    (SNAPSHOT / "launch-command.txt").write_text(launch + "\n")
    os.environ.update(switches)
    original = import_source("_fp8x2ng_original", SNAPSHOT / "train.py")
    original_config = original.asdict(original.build_config())
    for key in list(os.environ):
        if key.startswith("R119_"):
            del os.environ[key]
    packaged = import_source("_fp8x2ng_packaged", upload / "train.py")
    assert packaged.asdict(packaged.build_config()) == original_config
    assert packaged.NGRAM and packaged.HOSTMEM_FP8 and packaged.HOSTMEM_ROWS == 1 << 27
    assert packaged.NGRAM_FIT_START == 0.8 and packaged.SELECT_MASK == "" and packaged.DEPTH == 22
    assert "mcspan" not in packaged.TASKMIX_KINDS
    import torch
    assert packaged.EVAL_COMPUTE_DTYPE == torch.float32
    assert packaged.compute_dtype_for(SimpleNamespace(type="neuron")) == torch.bfloat16
    sys.path.insert(0, str(REPO / "autoresearch/runs/00-baseline/support"))
    from submission_check_static_2026_10_25 import lifted
    warnings = lifted(str(REPO / "prepare.py"))["check_submission"](
        str(upload / "train.py"), launch, inference_py_path=str(upload / "inference.py"))
    assert not warnings, warnings
    checker = import_source("_fp8x2ng_contract", REPO / "autoresearch/runs/00-baseline/support/check_phase2.py")
    checker.TRAIN_PATH, checker.INFERENCE_PATH = upload / "train.py", upload / "inference.py"
    checker.main()
    check_fp8_checkpoint(packaged, upload / "inference.py")
    receipt = {
        "run_id": "119-autodata-103", "attempt": "full-14400-fp8x2ng-01",
        "status": "prepared_not_submitted", "budget_seconds": 14400, "launch_command": launch,
        "original_files": {name: manifest[name] for name in ("train.py", "inference.py")},
        "files": {name: {"bytes": (upload / name).stat().st_size,
                         "sha256": hashlib.sha256((upload / name).read_bytes()).hexdigest()}
                  for name in ("train.py", "inference.py")},
        "frozen_environment_reads": edit_count, "model_config": original_config,
        "active_environment": switches,
        "checks": ["All captured file sizes/SHA256 verified", "Model config matches captured active settings",
                   "Official static submission check", "Tiny CPU checkpoint + trusted inference contract",
                   "Tiny FP8-host + active-ngram checkpoint: fp32 logits, causality, batch independence, state invariance"],
        "limitations": ["Local four-hour run still active; final scores/checkpoint unavailable",
                        "Full-size CORE time and final checkpoint overhead not measured by CPU checks"],
        "authorization": "the user explicitly requested submission of the active run through the side browser on October 31, 2026.",
    }
    (SNAPSHOT / "submission-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    archive = SNAPSHOT.with_name("submission-fp8x2ng-20261031-01.zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as package:
        for name in ("train.py", "inference.py"):
            package.write(upload / name, name)
        for name in ("launch-command.txt", "submission-manifest.json"):
            package.write(SNAPSHOT / name, name)
    print("Prepared:", archive)
    print("Upload:", upload)
    print("Frozen R119 reads:", edit_count)


if __name__ == "__main__":
    main()
