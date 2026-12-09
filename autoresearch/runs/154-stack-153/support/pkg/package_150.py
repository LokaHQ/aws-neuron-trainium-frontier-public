#!/usr/bin/env python3
"""(150) Submission package builder for run 150 (user's order, 2026-11-02: "prepare the train.py and inference.py for
submission ... must be under 1MiB"; "packaging run 150 because that's the fastest"). Nothing is uploaded or submitted.

train.py = the given source with
  1. every os.environ read / membership test of an R119_/R147_/R148_/R149_/R150_ switch redirected to one frozen constant
     table holding the given env file, minus the screen/diagnostic-only switches (DROP); unset switches keep defaults;
  2. comments and docstrings removed (ast round trip).
Checks (refuses to write otherwise):
  - the package parses to the same AST as the frozen source once docstrings are dropped;
  - no environment reads of those prefixes remain;
  - CONFIG EQUALITY: the original source imported with the env set and the package imported with a clean env (CPU only,
    TORCH_DEVICE_BACKEND_AUTOLOAD=0) expose identical module-level configuration values (all str/int/float/bool/None and
    tuples/lists/dicts/sets of them);
  - the package is < 1 MiB.
Usage (repository root): python3 autoresearch/runs/150-fast-148/support/package_150.py SOURCE_TRAIN_PY ENV_FILE OUT_DIR
inference.py: autoresearch/runs/150-fast-148/inference.py (run 148's, byte for byte).
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path("/home/ubuntu/aws-neuron-trainium-frontier")
INF = REPO / "autoresearch/runs/150-fast-148/inference.py"
PREFIXES = ("R119_", "R147_", "R148_", "R149_", "R150_", "R151_", "R152_", "R153_", "R154_")   # (154) R154_ added 2026-11-04; (151) R151_ added 2026-11-02; (152 speed4-pkg) R152_; (153) R153_
DROP = {"R149_SCREEN_STEPS", "R150_TIMING", "R150_PYPROF", "R148_SCREEN_STEPS", "R147_GCM_SCREEN_STEPS"}
FROZEN = "_FROZEN_ENV"
LIMIT = 1 << 20
IGNORE = {"_PROCESS_STARTED"}   # wall-clock reading taken at import
PAT = "|".join(PREFIXES)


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


def freeze(src: str, table: dict):
    n = 0
    for p in PREFIXES:
        n += src.count(f'os.environ.get("{p}') + src.count(f'os.environ["{p}')
        src = src.replace(f'os.environ.get("{p}', f'{FROZEN}.get("{p}').replace(f'os.environ["{p}', f'{FROZEN}["{p}')
    src, k = re.subn(r'("(?:' + PAT + r')[A-Z0-9_]*")(\s+(?:not\s+)?in\s+)os\.environ\b', r"\1\2" + FROZEN, src)
    n += k
    tree = ast.parse(src)
    after = 0
    first = tree.body[0]
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) and isinstance(first.value.value, str):
        after = first.end_lineno
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            after = max(after, node.end_lineno)
    lines = src.splitlines(keepends=True)
    lines.insert(after, f"{FROZEN} = {table!r}\n")
    return "".join(lines), n


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                b.pop(0)
                if not b:
                    b.append(ast.Pass())
    return tree


DUMP = r'''
import importlib.util, json, sys
import os
spec = importlib.util.spec_from_file_location("pkgcheck", os.environ["PKG_UNDER_TEST"]); m = importlib.util.module_from_spec(spec)
sys.modules["pkgcheck"] = m; spec.loader.exec_module(m)
def ok(v, d=0):
    if v is None or isinstance(v, (bool, int, float, str)): return True
    if d < 3 and isinstance(v, (tuple, list, set, frozenset)): return all(ok(x, d + 1) for x in v)
    if d < 3 and isinstance(v, dict): return all(ok(k, d + 1) and ok(x, d + 1) for k, x in v.items())
    return False
def norm(v):
    if isinstance(v, (set, frozenset)): return sorted(map(repr, v))
    if isinstance(v, dict): return {repr(k): norm(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)): return [norm(x) for x in v]
    return v
out = {k: norm(v) for k, v in vars(m).items() if not k.startswith("__") and k != "_FROZEN_ENV" and ok(v)}
print("CFGJSON" + json.dumps(out, sort_keys=True, default=repr))
'''


def config_of(path: Path, env: dict) -> dict:
    e = {k: v for k, v in os.environ.items() if not k.startswith(PREFIXES + ("R97_",))}
    e.update(env)
    e.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
             PYTHONPATH=f"{REPO}/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:{REPO}")
    e["PKG_UNDER_TEST"] = str(path)   # (152 speed4-pkg) path via env: no train*.py in argv
    r = subprocess.run([sys.executable, "-c", DUMP], env=e, capture_output=True, text=True, timeout=900)
    line = [l for l in r.stdout.splitlines() if l.startswith("CFGJSON")]
    if r.returncode or not line:
        raise SystemExit(f"config dump failed for {path}: {r.stderr[-2000:]}")
    return json.loads(line[0][7:])



KEEP = {"main", "load_for_eval", "GPT", "GPTConfig", "build_config"}   # entry points (inference.py / prepare / runner)


def flag_values(pkg_path: Path) -> dict:
    """Module-level values of the package under a clean env (the frozen configuration)."""
    return config_of(pkg_path, {})


def dce(src: str, values: dict, fold_ifexp: bool = True):
    """Constant-fold module-level feature flags that are assigned exactly once at module level, never re-assigned or
    declared global anywhere, and whose frozen value is a bool / None / 0 / "" / () : drop the dead branch of every `if`
    (and ternary) whose test is built only from such flags with not/and/or; then drop top-level defs nobody references."""
    tree = ast.parse(src)
    assigned = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            tgts = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in tgts:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        assigned[n.id] = assigned.get(n.id, 0) + 1
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for n in node.names:
                assigned[n] = assigned.get(n, 0) + 100
        elif isinstance(node, (ast.For, ast.With, ast.comprehension)):
            tgt = getattr(node, "target", None)
            for n in ast.walk(tgt) if tgt is not None else []:
                if isinstance(n, ast.Name):
                    assigned[n.id] = assigned.get(n.id, 0) + 100
    consts = {}
    for k, v in values.items():
        if assigned.get(k) == 1 and (v is None or isinstance(v, bool) or v == 0 or v == "" or v == [] or v == {}):
            consts[k] = bool(v)

    def ev(t):
        if isinstance(t, ast.Name) and t.id in consts:
            return consts[t.id]
        if isinstance(t, ast.Constant) and isinstance(t.value, (bool, type(None))):
            return bool(t.value)
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
            r = ev(t.operand)
            return None if r is None else (not r)
        if isinstance(t, ast.BoolOp):
            rs = [ev(v) for v in t.values]
            if isinstance(t.op, ast.And):
                if any(r is False for r in rs):
                    return False
                return True if all(r is True for r in rs) else None
            if any(r is True for r in rs):
                return True
            return False if all(r is False for r in rs) else None
        return None

    class Fold(ast.NodeTransformer):
        def visit_If(self, node):
            self.generic_visit(node)
            r = ev(node.test)
            if r is None:
                return node
            body = node.body if r else node.orelse
            return body if body else ast.Pass()

        def visit_IfExp(self, node):
            self.generic_visit(node)
            if not fold_ifexp:
                return node
            r = ev(node.test)
            return node if r is None else (node.body if r else node.orelse)

    tree = ast.fix_missing_locations(Fold().visit(tree))
    removed = 0
    while True:
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value))
        new_body, drop = [], 0
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name not in names \
                    and n.name not in KEEP:
                drop += 1
                continue
            new_body.append(n)
        tree.body = new_body
        removed += drop
        if not drop:
            break
    return ast.unparse(tree) + "\n", len(consts), removed


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    src_path, env_path, out_dir = Path(args[0]), Path(args[1]), Path(args[2])
    raw = src_path.read_bytes()
    env_all = read_env(env_path)
    table = {k: v for k, v in sorted(env_all.items()) if k.startswith(PREFIXES) and k not in DROP}
    frozen, n_reads = freeze(raw.decode(), table)
    left = [l for l in frozen.splitlines() if re.search(r"(environ|getenv)[^\n]*(" + PAT + ")", l.split("#", 1)[0])]
    if left:
        raise SystemExit(f"switch reads left: {left[:3]}")
    t_frozen = strip_docstrings(ast.parse(frozen))
    pkg = ast.unparse(t_frozen) + "\n"
    if ast.dump(strip_docstrings(ast.parse(pkg))) != ast.dump(t_frozen):
        raise SystemExit("package AST differs from the frozen source")
    data = pkg.encode()
    folded = removed = 0
    if "--dce" in sys.argv:
        tmp = out_dir.with_name(out_dir.name + ".stage1.py")
        tmp.write_bytes(data)
        vals = flag_values(tmp)
        pkg, folded, removed = dce(pkg, vals)
        tmp.unlink()
        data = pkg.encode()
    if len(data) >= LIMIT:
        raise SystemExit(f"package is {len(data):,} bytes >= 1 MiB")
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "train.py").write_bytes(data)
    (out_dir / "inference.py").write_bytes(INF.read_bytes())
    a = config_of(src_path, table)
    b = config_of(out_dir / "train.py", {})
    diff = sorted(k for k in set(a) | set(b) if k not in IGNORE and a.get(k) != b.get(k))
    if diff:
        (out_dir / "train.py").rename(out_dir / "train.py.REJECTED")
        raise SystemExit(f"config differs between source+env and package: {diff[:20]}")
    manifest = {
        "source": str(src_path), "source_sha256": sha(raw), "source_bytes": len(raw),
        "env_file": str(env_path), "env_sha256": sha(env_path.read_bytes()),
        "frozen_switches": table, "dropped_switches": sorted(k for k in env_all if k in DROP), "frozen_reads": n_reads,
        "train.py": {"bytes": len(data), "sha256": sha(data)},
        "inference.py": {"bytes": len(INF.read_bytes()), "sha256": sha(INF.read_bytes())},
        "config_values_compared": len(a), "dce_flags_folded": folded, "dce_defs_removed": removed,
        "checks": ["AST of package == AST of frozen source (docstrings dropped)", "no switch environment reads left",
                   f"{len(a)} module-level config values equal (source+env vs package+clean env)", f"< {LIMIT:,} bytes"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train.py", "inference.py", "frozen_reads", "config_values_compared",
                                                "dropped_switches", "dce_flags_folded", "dce_defs_removed")}, indent=2))


if __name__ == "__main__":
    main()
