#!/usr/bin/env python3
"""Inspect installed nkilib source without importing kernels or starting device work."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re
import sys


def inspect_library(root: Path, query: str, doc_chars: int) -> dict:
    """Collect source paths and public top-level symbols matching a path pattern.

    Args:
        root: The nkilib package directory.
        query: Regular expression selecting relative Python paths.
        doc_chars: Maximum docstring characters per symbol.

    Returns:
        Source inventory and parse errors, without importing kernel modules.
    """
    pattern = re.compile(query)
    result = {"root": str(root), "files": [], "parse_errors": []}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if not pattern.search(relative):
            continue
        try:
            source = path.read_text()
            tree = ast.parse(source)
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            result["parse_errors"].append({"path": str(path), "error": str(exc)})
            continue
        symbols = []
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if node.name.startswith("_"):
                continue
            symbols.append({
                "name": node.name,
                "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                "line": node.lineno,
                "signature": ast.unparse(node.args) if hasattr(node, "args") else None,
                "decorators": [ast.unparse(d) for d in node.decorator_list],
                "doc": (ast.get_docstring(node) or "")[:doc_chars],
            })
        result["files"].append({
            "relative": relative,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "symbols": symbols,
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Inspect an extracted nkilib tree instead of installed package")
    parser.add_argument("--query", default=".*", help="Regex selecting relative .py paths")
    parser.add_argument("--doc-chars", type=int, default=500)
    args = parser.parse_args()
    if args.doc_chars < 0:
        parser.error("--doc-chars must be nonnegative")
    try:
        re.compile(args.query)
    except re.error as exc:
        parser.error(f"invalid --query: {exc}")
    packages = {}
    module = None
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("nkilib")
        if spec is None or not spec.submodule_search_locations:
            print("nkilib is unavailable in this interpreter; activate the selected Neuron environment", file=sys.stderr)
            return 1
        module = spec.origin
        root = Path(next(iter(spec.submodule_search_locations)))
        for name in importlib.metadata.packages_distributions().get("nkilib", []):
            distribution = importlib.metadata.distribution(name)
            packages[name] = {"version": distribution.version}
    root = root.resolve()
    if not root.is_dir():
        print(f"nkilib source directory does not exist: {root}", file=sys.stderr)
        return 1
    try:
        inventory = inspect_library(root, args.query, args.doc_chars)
    except OSError as exc:
        print(f"Cannot inspect nkilib at {root}: {exc}", file=sys.stderr)
        return 1
    inventory.update({"interpreter": sys.executable, "module": module, "distributions": packages})
    print(json.dumps(inventory, indent=2))
    return 1 if inventory["parse_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
