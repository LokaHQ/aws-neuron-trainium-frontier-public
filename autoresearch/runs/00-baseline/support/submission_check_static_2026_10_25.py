"""`prepare.py check` without importing torch. prepare.py imports torch at module level, but its submission check is static
(syntax-tree scans of the submitted files for forbidden imports and calls, the record_step_boundary call, and the launch
command's tokens). This lifts `check_submission` and everything it uses from the unmodified prepare.py by syntax tree and
runs them on their own, so the verdict is prepare's, with the same "check passed" / WARNING output and exit status. Use it
while the device or the native venv must stay untouched; `make check` remains the reference.
Usage: submission_check_static_2026_10_25.py PREPARE_PY TRAIN_PY INFERENCE_PY "LAUNCH COMMAND"
"""
import __future__
import ast
import shlex
import sys
from pathlib import Path
from typing import Iterable

NAMES = {"FORBIDDEN_IMPORT_ROOTS", "FORBIDDEN_CALLS", "FORBIDDEN_NAMES"}
FUNCS = {"check_submission", "_launch_command_warnings", "_submission_python_paths", "_python_submission_warnings",
         "_calls_step_boundary"}


def lifted(prepare_py):
    keep = []
    for node in ast.parse(open(prepare_py).read()).body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCS:
            keep.append(node)
        elif isinstance(node, ast.Assign) and {t.id for t in node.targets if isinstance(t, ast.Name)} & NAMES:
            keep.append(node)
    ns = {"ast": ast, "shlex": shlex, "Path": Path, "Iterable": Iterable}
    code = compile(ast.Module(body=keep, type_ignores=[]), prepare_py, "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)   # as in prepare.py
    exec(code, ns)
    missing = (NAMES | FUNCS) - set(ns)
    assert not missing, missing
    return ns


def main():
    prepare_py, train_py, inference_py, launch = sys.argv[1:5]
    warnings = lifted(prepare_py)["check_submission"](train_py, launch, inference_py_path=inference_py)
    for w in warnings:
        print(f"WARNING: {w}")
    if warnings:
        raise SystemExit(1)
    print("check passed")


if __name__ == "__main__":
    main()
