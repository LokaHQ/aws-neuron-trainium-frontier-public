"""Read installed collective APIs without creating a process group or device.

Run in the existing native venv, before a separately authorized device window:
    python support/check_collectives104.py --receipt artifacts/collectives-01.json
This inspects public signatures and installed package source only. It performs no
collective, compilation, training, package installation, or runtime initialization.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import inspect
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist


def installed_sources(package: str) -> dict:
    """Find installed public collective definitions without importing Neuron."""
    try:
        distribution = importlib.metadata.distribution(package)
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False}
    matches = []
    for relative in distribution.files or ():
        name = str(relative)
        if not name.endswith(".py") or not any(s in name for s in ("distributed", "collective")):
            continue
        path = Path(distribution.locate_file(relative))
        try:
            source = path.read_text()
            tree = ast.parse(source)
        except (OSError, UnicodeError, SyntaxError) as exc:
            matches.append({"path": str(path), "error": repr(exc)})
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
                "all_gather", "all_gather_into_tensor", "reduce_scatter", "reduce_scatter_tensor",
                "all_to_all", "all_to_all_single", "new_group", "init_process_group",
            }:
                matches.append({"path": str(path), "line": node.lineno, "name": node.name,
                                "arguments": ast.unparse(node.args),
                                "source_sha256": hashlib.sha256(source.encode()).hexdigest()})
    return {"installed": True, "version": distribution.version, "definitions": matches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.receipt and args.receipt.exists():
        parser.error("receipt exists; choose a fresh evidence identity")
    functions = ("init_process_group", "new_group", "all_gather_into_tensor", "reduce_scatter_tensor",
                 "all_to_all_single", "all_reduce", "broadcast", "send", "recv")
    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "read-only API inspection; backend support and device behavior remain unmeasured",
        "runtime_env": {k: os.environ.get(k) for k in ("NEURON_LOGICAL_NC_CONFIG", "NEURON_CC_FLAGS")},
        "distributed_initialized": dist.is_initialized(),
        "torch_collectives": {n: str(inspect.signature(getattr(dist, n))) for n in functions if hasattr(dist, n)},
        "packages": {p: installed_sources(p) for p in ("torch-neuronx", "neuronx-distributed", "torch-xla")},
    }
    print(json.dumps(receipt, indent=2))
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x") as handle:
            handle.write(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
