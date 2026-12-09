"""Freeze run 148's executed settings and validate a source-only official upload."""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import tokenize
from types import SimpleNamespace
import zipfile

REPO = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parents[1]
PACKAGE = RUN / "artifacts/submission-20261101-148-02"
SOURCE_SHA = "3f6ec9bdf3549c298ef8a73b74f29657fc1c1628a7350b981f53c65e82138b71"
INFERENCE_SHA = "8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3"
ENV_SHA = "c12ec0da0afc942cc5bea7729fe60ca4d3d3d64ebde197054d46d03876be6abd"
LAUNCH = ("NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
          " --device-type neuron --expected-world-size 64 --device-batch-size 16"
          " --global-batch-tokens 1048576 --max-train-seconds 14400 --num-steps 1000000 --no-eval-public")


def load(name, path):
    """Import a source without entering its training main."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def freeze(source, settings):
    """Freeze literal experiment reads, then the R97 helper's absent override."""
    def experiment(key):
        return isinstance(key, str) and re.match(r"R\d+_", key)

    count = 0
    # Resolve nested reads from the inside out, preserving all other source bytes.
    while True:
        tree = ast.parse(source)
        offsets = [0]
        for line in source.splitlines(keepends=True):
            offsets.append(offsets[-1] + len(line))
        edits = []
        for node in ast.walk(tree):
            replacement = None
            if (isinstance(node, ast.Call) and ast.unparse(node.func) == "os.environ.get"
                    and node.args and isinstance(node.args[0], ast.Constant) and experiment(node.args[0].value)):
                key = node.args[0].value
                replacement = (repr(settings[key]) if key in settings else
                               ast.get_source_segment(source.decode(), node.args[1]) if len(node.args) > 1 else "None")
            elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                  and ast.unparse(node.value) == "os.environ" and isinstance(node.slice, ast.Constant)
                  and experiment(node.slice.value)):
                # Optional subscripts occur in branches guarded by the matching
                # environment membership test, which is frozen in the same pass.
                replacement = repr(settings.get(node.slice.value))
            elif (isinstance(node, ast.Compare) and len(node.ops) == 1
                  and isinstance(node.ops[0], (ast.In, ast.NotIn))
                  and ast.unparse(node.comparators[0]) == "os.environ"
                  and isinstance(node.left, ast.Constant) and experiment(node.left.value)):
                present = node.left.value in settings
                replacement = repr(not present if isinstance(node.ops[0], ast.NotIn) else present)
            if replacement is not None:
                edits.append((offsets[node.lineno - 1] + node.col_offset,
                              offsets[node.end_lineno - 1] + node.end_col_offset,
                              ("(" + replacement + ")").encode()))
        if not edits:
            break
        inner = [e for e in edits if not any(e[0] <= x[0] and x[1] <= e[1] and x != e for x in edits)]
        for start, end, replacement in sorted(inner, reverse=True):
            source = source[:start] + replacement + source[end:]
        count += len(inner)
    anchor = b'value = os.environ.get(f"R97_{name}")'
    assert source.count(anchor) == 1 and not any(k.startswith("R97_") for k in settings)
    source = source.replace(anchor, b'value = None  # No R97 override in the executed full-run environment.')
    compile(source, "train.py", "exec")
    return source, count + 1


def compact_documentation(source):
    """Remove comments and docstring contents, preserving every executable AST node."""
    text = source.decode()
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    tree = ast.parse(source)
    edits = []
    docs = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    edits.append((offsets[value.lineno - 1] + value.col_offset,
                                  offsets[value.end_lineno - 1] + value.end_col_offset, b'""'))
                    value.value = ""
                    docs += 1
    comments = 0
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            start = offsets[token.start[0] - 1] + len(lines[token.start[0] - 1][:token.start[1]].encode())
            end = offsets[token.end[0] - 1] + len(lines[token.end[0] - 1][:token.end[1]].encode())
            edits.append((start, end, b""))
            comments += 1
    compact = source
    for start, end, replacement in sorted(edits, reverse=True):
        compact = compact[:start] + replacement + compact[end:]
    assert ast.dump(ast.parse(compact)) == ast.dump(tree), "Executable AST changed during documentation compaction"
    assert len(compact) <= 1048576, "Portal source size limit exceeded"
    return compact, {"comments_removed": comments, "docstrings_emptied": docs,
                     "before_bytes": len(source), "after_bytes": len(compact),
                     "executable_ast_equal": True}


def active_store_check(train, inference_path):
    """Check an FP8-host checkpoint with a nonempty v2 store and trusted invariants."""
    import numpy as np
    import torch
    from core_eval import evaluator

    config = train.GPTConfig(
        sequence_len=1024, vocab_size=32768, n_layer=2, n_head=1, n_embd=16,
        use_bigram_hash=False, use_ortho_init=False, xsa_last_n=1, value_embeds=1,
        hostmem_heads=1, hostmem_rows=32, hostmem_dim=8, hostmem_prime=31,
        hostmem_spec=((3, 5),), hostmem_table_fp8=True, hostmem_fp8_exp=0,
        ngram_orders=(2,), ngram_buckets=64, ngram_topm=1, ngram_format="v2",
    )
    torch.manual_seed(42)
    model = train.GPT(config)
    model.init_weights()
    ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    hashes, _ = train.ngram_hashes(ids.numpy(), (2,))
    context = np.array([hashes[2][0, 1] & np.uint64(0xFFFFFFFFFFFF8000)], dtype=np.uint64)
    table, _ = train.ngram2_build_table(64, context, np.array([3]), np.array([8]), np.array([1.0]))
    with torch.no_grad():
        model.hostmem[0].weight.copy_(torch.linspace(-1, 1, 256).reshape(32, 8))
        model.ngram.table.copy_(torch.from_numpy(table))
        model.ngram.weights.fill_(-1)
    assert train.ngram2_lookup(table, ids.numpy(), 2)[0][0, 1]
    with tempfile.TemporaryDirectory(prefix="run148-submission-check-") as temp:
        checkpoint = Path(temp) / "tiny.pt"
        train.save_checkpoint(checkpoint, model, {"probe": "CPU FP8 host and active v2 store"})
        inference = load("_run148_inference", inference_path)
        wrapped = inference.load_for_eval(str(checkpoint), torch.device("cpu"))
        assert wrapped.model.hostmem[0].weight.dtype == torch.float8_e4m3fn
        assert wrapped.model.ngram.ready() and wrapped.model.config.ngram_format == "v2"
        assert wrapped.get_eval_worker() == {"worker_id": 0, "worker_count": 1, "is_leader": True}
        with torch.no_grad():
            logits = wrapped(ids)
            assert logits.dtype == torch.float32 and logits.shape == (2, 4, 32768)
            assert torch.isfinite(logits).all()
            torch.testing.assert_close(logits[:1], wrapped(ids[:1]), rtol=0, atol=0)
            changed = ids[:1].clone()
            changed[0, 3] = 7
            torch.testing.assert_close(logits[:1, :3], wrapped(changed)[:, :3], rtol=0, atol=0)
        state = evaluator.snapshot_model_state(wrapped)
        evaluator.validate_inference_behavior(wrapped, torch.device("cpu"), 32768, batch_sizes=(2,))
        evaluator.assert_model_state_unchanged(wrapped, state)


def main():
    """Produce a frozen package only after provenance and CPU checks pass."""
    sys.path.insert(0, str(REPO))
    import torch
    torch.set_num_threads(2)
    # The captured source has an unconditional block of unused XOLT kernel
    # definitions. A CPU-only host lacks NKI; provide only their decorator and
    # leave _NKI_AVAILABLE false. No kernel body is executed by these checks.
    try:
        import nki  # noqa: F401
        cpu_decorator_fixture = False
    except ImportError:
        builtins.nki = SimpleNamespace(jit=lambda function: function)
        cpu_decorator_fixture = True
    source = (RUN / "train.py").read_bytes()
    inference = (RUN / "inference.py").read_bytes()
    environment = (RUN / "support/best-a-full.env").read_bytes()
    assert hashlib.sha256(source).hexdigest() == SOURCE_SHA
    assert hashlib.sha256(inference).hexdigest() == INFERENCE_SHA
    assert hashlib.sha256(environment).hexdigest() == ENV_SHA
    settings = {}
    for line in environment.decode().splitlines():
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            settings[key] = ast.literal_eval(value)
    frozen, count = freeze(source, settings)
    frozen, compaction = compact_documentation(frozen)
    PACKAGE.mkdir(exist_ok=True)
    upload = PACKAGE / "upload"
    upload.mkdir(exist_ok=True)
    for name, content in (("train.py", frozen), ("inference.py", inference)):
        target = upload / name
        if target.exists():
            assert target.read_bytes() == content, target
        else:
            target.write_bytes(content)
    (PACKAGE / "launch-command.txt").write_text(LAUNCH + "\n")
    for key in list(os.environ):
        if re.match(r"R\d+_", key):
            del os.environ[key]
    os.environ.update(settings)
    original = load("_run148_executed", RUN / "train.py")
    for key in settings:
        del os.environ[key]
    packaged = load("_run148_packaged", upload / "train.py")
    assert original.asdict(original.build_config()) == packaged.asdict(packaged.build_config())
    # All primitive configuration globals must match, including training recipe and data selectors.
    primitive = (str, int, float, bool, type(None))
    compared = []
    for key, value in vars(original).items():
        if key.isupper() and not key.startswith("_") and (isinstance(value, primitive) or
                              isinstance(value, tuple) and all(isinstance(v, primitive) for v in value)):
            assert value == getattr(packaged, key), (key, value, getattr(packaged, key))
            compared.append(key)
    config = packaged.asdict(packaged.build_config())
    assert config["hostmem_heads"] == 16 and config["hostmem_rows"] == 201326592
    assert config["ngram_format"] == "v2" and packaged.NGRAM_V2
    assert packaged.EVAL_COMPUTE_DTYPE == torch.float32
    assert packaged.compute_dtype_for(SimpleNamespace(type="neuron")) == torch.bfloat16
    assert "mcspan" in packaged.TASKMIX_KINDS
    import prepare
    warnings = prepare.check_submission(str(upload / "train.py"), LAUNCH,
                                        inference_py_path=str(upload / "inference.py"))
    assert not warnings, warnings
    checker = load("_run148_contract", REPO / "autoresearch/runs/00-baseline/support/check_phase2.py")
    checker.TRAIN_PATH, checker.INFERENCE_PATH = upload / "train.py", upload / "inference.py"
    checker.main()
    active_store_check(packaged, upload / "inference.py")
    receipt = {
        "run_id": RUN.name, "attempt": "full-14400-best-a-full-01", "status": "prepared_not_submitted",
        "source_sha256": SOURCE_SHA, "inference_sha256": INFERENCE_SHA, "environment_sha256": ENV_SHA,
        "launch_command": LAUNCH, "budget_seconds": 14400, "active_environment": settings,
        "frozen_reads": count, "primitive_globals_compared": compared, "model_config": config,
        "documentation_compaction": compaction,
        "cpu_decorator_fixture": cpu_decorator_fixture,
        "cpu_scope": "CPU eager model only; unused NKI decorators stubbed when NKI is absent; no native kernel proof",
        "checks": ["Executed source/inference/environment SHA256 match server manifest",
                   "Model configuration and primitive training/data settings match captured full run",
                   "Official static submission check", "Trusted CPU checkpoint and inference contract",
                   "Active v2 store + FP8 host: FP32, causal, batch independent, state preserving"],
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in sorted(upload.iterdir()) if p.is_file()},
        "authorization": "the user explicitly requested verification and submission of run 148 on November 1, 2026.",
    }
    (PACKAGE / "submission-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with zipfile.ZipFile(PACKAGE.with_suffix(".zip"), "x", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("train.py", "inference.py"):
            bundle.write(upload / name, name)
        for name in ("launch-command.txt", "submission-manifest.json"):
            bundle.write(PACKAGE / name, name)
    print(f"Prepared {PACKAGE}; frozen {count} reads; compared {len(compared)} settings")


if __name__ == "__main__":
    main()
