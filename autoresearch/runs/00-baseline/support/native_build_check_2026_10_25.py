"""Does a source's HOST_NATIVE C++ kernel build from scratch under HOSTMEM_NATIVE_BUILD_ROOT, as its upload launch command
sets it? CPU only: lifts `NATIVE_BUILD_ROOT`, `_NATIVE_SRC`, `_NATIVE` and `_native_ext` from the source by syntax tree
and calls `_native_ext()` exactly as training does (torch.utils.cpp_extension.load_inline, -O3 -march=native), then checks
the five entry points the host memory calls. `_native_ext` returns None on any build failure (the torch-path fallback),
which counts as a failure here. It imports torch, but nothing that opens the device: run it with
TORCH_DEVICE_BACKEND_AUTOLOAD=0, in an idle window, with the environment's venv bin on PATH (ninja).
Usage: HOSTMEM_NATIVE_BUILD_ROOT=DIR native_build_check_2026_10_25.py TRAIN_PY OUT.json
"""
import ast
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

NAMES = {"NATIVE_BUILD_ROOT", "_NATIVE_SRC", "_NATIVE"}
ENTRY_POINTS = ("update_mom8", "update_mv", "update_lite", "gather_dequant", "gather_quant")


def lifted(train_py):
    keep = []
    for node in ast.parse(open(train_py).read()).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_native_ext":
            keep.append(node)
        elif isinstance(node, ast.Assign) and {t.id for t in node.targets if isinstance(t, ast.Name)} & NAMES:
            keep.append(node)
    ns = {"os": os, "hashlib": hashlib, "Path": Path}
    exec(compile(ast.Module(body=keep, type_ignores=[]), train_py, "exec"), ns)
    assert NAMES | {"_native_ext"} <= set(ns)
    return ns


def main():
    train_py, out = sys.argv[1], sys.argv[2]
    ns = lifted(train_py)
    tag = hashlib.sha256(ns["_NATIVE_SRC"].encode()).hexdigest()[:12]
    build = Path(ns["NATIVE_BUILD_ROOT"]) / f"hostmem98-{tag}"
    fresh = not build.exists()
    t0 = time.monotonic()
    ext = ns["_native_ext"]()
    seconds = time.monotonic() - t0
    import torch
    res = {"train_py": train_py, "source_sha256": hashlib.sha256(Path(train_py).read_bytes()).hexdigest(),
           "build_root": ns["NATIVE_BUILD_ROOT"], "tag": tag, "built_from_scratch": fresh, "seconds": round(seconds, 1),
           "loaded": ext is not None, "entry_points": {f: hasattr(ext, f) for f in ENTRY_POINTS},
           "built_files": sorted(p.name for p in build.iterdir()) if build.exists() else [],
           "toolchain": {"g++": shutil.which("g++"), "ninja": shutil.which("ninja"), "torch": torch.__version__},
           "neuron_modules_loaded": sorted(m for m in sys.modules if m.startswith(("torch_neuronx", "libneuronxla")))}
    res["passed"] = res["loaded"] and all(res["entry_points"].values()) and not res["neuron_modules_loaded"]
    print(json.dumps(res, indent=1))
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
