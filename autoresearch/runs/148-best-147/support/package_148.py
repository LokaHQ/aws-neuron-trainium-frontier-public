#!/usr/bin/env python3
"""(148) Submission package of run 148's four-hour configuration (full-14400-best-a-full-01: local val_bpb 0.702143,
CORE 0.345923), built on the user's order of 2026-11-02 ("prepare the train.py and inference.py for submission ... must be
under 1MiB"). Nothing is uploaded or submitted.

train.py = run 148's source (3f6ec9bd) with
  1. every os.environ read of an R119_/R147_/R148_/R149_/R150_ switch redirected to one frozen constant table holding
     support/best-a-full.env (unset switches keep their source defaults, as on the device), and
  2. comments and docstrings removed (ast round trip), so the file is well under 1 MiB.
Equivalence checks (refuses to write otherwise): the frozen source and the package parse to the same AST once docstrings
are dropped; no switch reads of those prefixes remain; the package is < 1 MiB.
inference.py is run 148's byte for byte. Standard library only.
Usage (repository root): python3 autoresearch/runs/148-best-147/support/package_148.py OUT_DIR
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUN = REPO / "autoresearch/runs/148-best-147"
SRC = RUN / "train.py"
INF = RUN / "inference.py"
ENVF = RUN / "support/best-a-full.env"
SRC_SHA = "3f6ec9bdf3549c298ef8a73b74f29657fc1c1628a7350b981f53c65e82138b71"
PREFIXES = ("R119_", "R147_", "R148_", "R149_", "R150_")
FROZEN = "_FROZEN_ENV"
LIMIT = 1 << 20


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_env(path: Path) -> dict:
    env = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Z][A-Z0-9_]*)='([^']*)'$", line)
        if not m:
            raise SystemExit(f"bad env line: {line}")
        env[m.group(1)] = m.group(2)
    return env


def freeze(src: str, env: dict) -> str:
    """Redirect os.environ.get("<PREFIX>...") / os.environ["<PREFIX>..."] reads to the frozen table."""
    table = {k: v for k, v in sorted(env.items()) if k.startswith(PREFIXES)}
    n = 0
    for p in PREFIXES:
        n += src.count(f'os.environ.get("{p}') + src.count(f'os.environ["{p}')
        src = src.replace(f'os.environ.get("{p}', f'{FROZEN}.get("{p}').replace(f'os.environ["{p}', f'{FROZEN}["{p}')
    # the table goes right after the module docstring / future imports: before any read
    tree = ast.parse(src)
    first = tree.body[0]
    insert_after = first.end_lineno if (isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant)
                                        and isinstance(first.value.value, str)) else 0
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insert_after = max(insert_after, node.end_lineno)
    lines = src.splitlines(keepends=True)
    lines.insert(insert_after, f"{FROZEN} = {table!r}  # run 148 four-hour switches (support/best-a-full.env)\n")
    out = "".join(lines)
    return out, n


def strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body.pop(0)
                if not body:
                    body.append(ast.Pass())
    return tree


def main():
    out_dir = Path(sys.argv[1])
    raw = SRC.read_bytes()
    if sha(raw) != SRC_SHA:
        raise SystemExit(f"run 148 train.py is not {SRC_SHA[:8]}")
    env = read_env(ENVF)
    frozen, n_reads = freeze(raw.decode(), env)
    leftover = [l for l in frozen.splitlines()
                if re.search(r"(environ|getenv)[^\n]*(" + "|".join(PREFIXES) + ")", l.split("#", 1)[0])]
    if leftover:
        raise SystemExit(f"switch reads left: {leftover[:3]}")
    t_frozen = strip_docstrings(ast.parse(frozen))
    pkg = ast.unparse(t_frozen) + "\n"
    t_pkg = strip_docstrings(ast.parse(pkg))
    if ast.dump(t_pkg, include_attributes=False) != ast.dump(t_frozen, include_attributes=False):
        raise SystemExit("package AST differs from the frozen source")
    data = pkg.encode()
    if len(data) >= LIMIT:
        raise SystemExit(f"package is {len(data):,} bytes >= 1 MiB")
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "train.py").write_bytes(data)
    (out_dir / "inference.py").write_bytes(INF.read_bytes())
    manifest = {
        "run": "148-best-147", "config": "full-14400-best-a-full-01 (local val_bpb 0.702143, CORE 0.345923)",
        "source_sha256": SRC_SHA, "env_file": str(ENVF.relative_to(REPO)), "env_sha256": sha(ENVF.read_bytes()),
        "frozen_reads": n_reads, "frozen_switches": len([k for k in env if k.startswith(PREFIXES)]),
        "train.py": {"bytes": len(data), "sha256": sha(data)},
        "inference.py": {"bytes": len(INF.read_bytes()), "sha256": sha(INF.read_bytes())},
        "source_bytes": len(raw),
        "checks": ["AST of package == AST of frozen source (docstrings dropped)", "no environment reads of "
                   + "/".join(PREFIXES) + " switches", f"< {LIMIT:,} bytes"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
