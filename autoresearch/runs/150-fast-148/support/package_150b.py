#!/usr/bin/env python3
"""(150) Text-preserving submission package builder (user's order 2026-11-02 ~02:00Z: "package that please so I can
submit this run"). Same freezing and checks as package_150.py, but the output keeps the source's own text (no ast.unparse),
so it parses exactly as the source does (Python 3.11 syntax kept). Nothing is uploaded or submitted.

Steps on the frozen source text (package_150.freeze):
  1. docstrings removed (lines of the first-statement string constant of modules/classes/functions; `pass` if a body
     would become empty) and comments removed (tokenize COMMENT tokens), blank lines outside strings dropped;
  2. dead code: `if` statements whose test folds to a constant (module-level flags assigned exactly once, never
     re-assigned or declared global, frozen to bool/None/0/""/empty) are replaced by the taken branch (dedented), and
     top-level defs nobody references are deleted, repeated to a fixpoint. Spans holding multi-line strings are skipped.
Checks: AST of the result == AST of the same transformation done on the AST (package_150.dce on the stripped
source) with ternaries left alone; module-level configuration equal to source+env (package_150.config_of); no switch
environment reads; < 1 MiB; ruff reports no invalid syntax for Python 3.11 (reported, not required).
Usage (repository root): python3 autoresearch/runs/150-fast-148/support/package_150b.py SOURCE ENV OUT_DIR
"""
import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_150 as P  # noqa: E402


def multiline_string_rows(text: str) -> set:
    rows = set()
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.STRING and tok.start[0] != tok.end[0]:
            rows.update(range(tok.start[0], tok.end[0] + 1))
    return rows


def strip_text(text: str) -> str:
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    kill, repl = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                d = b[0]
                if len(b) == 1:
                    ind = re.match(r"\s*", lines[d.lineno - 1]).group(0)
                    repl[d.lineno] = ind + "pass\n"
                    kill.update(range(d.lineno + 1, d.end_lineno + 1))
                else:
                    kill.update(range(d.lineno, d.end_lineno + 1))
    out = []
    for i, l in enumerate(lines, 1):
        if i in repl:
            out.append(repl[i])
        elif i not in kill:
            out.append(l)
    text = "".join(out)
    # comments: cut each COMMENT token from its line
    cuts = {}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            cuts[tok.start[0]] = tok.start[1]
    ml = multiline_string_rows(text)
    lines = text.splitlines(keepends=True)
    out = []
    for i, l in enumerate(lines, 1):
        if i in cuts:
            l = l[:cuts[i]].rstrip() + "\n"
        if i not in ml and not l.strip():
            continue
        out.append(l if i in ml else l.rstrip() + "\n")
    return "".join(out)


def fold_consts(values: dict, tree) -> dict:
    assigned = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        assigned[n.id] = assigned.get(n.id, 0) + 1
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for n in node.names:
                assigned[n] = assigned.get(n, 0) + 100
        elif isinstance(node, (ast.For, ast.With, ast.comprehension)):
            tgt = getattr(node, "target", None)
            for n in (ast.walk(tgt) if tgt is not None else []):
                if isinstance(n, ast.Name):
                    assigned[n.id] = assigned.get(n.id, 0) + 100
    return {k: bool(v) for k, v in values.items()
            if assigned.get(k) == 1 and (v is None or isinstance(v, bool) or v == 0 or v == "" or v == [] or v == {})}


def make_ev(consts):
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
    return ev


def first_line(node):
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])


def fold_pass(text: str, consts: dict):
    """One pass: replace the outermost foldable ifs (text spans)."""
    tree = ast.parse(text)
    ev = make_ev(consts)
    lines = text.splitlines(keepends=True)
    ml = multiline_string_rows(text)
    cands = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ev(node.test) is not None and node.body and node.body[0].lineno > node.lineno:
            cands.append(node)
    cands.sort(key=lambda n: (n.lineno, -n.end_lineno))
    chosen, last_end = [], 0
    for n in cands:
        if n.lineno > last_end:
            if any(r in ml for r in range(n.lineno, n.end_lineno + 1)):
                continue
            chosen.append(n)
            last_end = n.end_lineno
    if not chosen:
        return text, 0
    for n in sorted(chosen, key=lambda n: -n.lineno):
        ind = n.col_offset
        is_elif = lines[n.lineno - 1][ind:ind + 4] == "elif"
        taken = n.body if ev(n.test) else n.orelse
        if not taken:
            new = [" " * ind + "pass\n"]
        elif not ev(n.test) and len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If) \
                and lines[n.orelse[0].lineno - 1][ind:ind + 4] == "elif":
            o = n.orelse[0]
            new = lines[o.lineno - 1:o.end_lineno]
            new[0] = new[0][:ind] + "if" + new[0][ind + 4:]
        else:
            a, b = first_line(taken[0]), taken[-1].end_lineno
            dd = taken[0].col_offset - ind
            new = [(l[dd:] if l[:dd].strip() == "" else l) for l in lines[a - 1:b]]
        if is_elif:   # an `elif` being folded: keep it a block of the parent's else branch
            new = [" " * ind + "else:\n"] + [(" " * 4 + l if l.strip() else l) for l in new]
        lines[n.lineno - 1:n.end_lineno] = new
    return "".join(lines), len(chosen)


def drop_unreferenced(text: str):
    tree = ast.parse(text)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value))
    lines = text.splitlines(keepends=True)
    kill = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name not in names and n.name not in P.KEEP:
            kill.update(range(first_line(n), n.end_lineno + 1))
    if not kill:
        return text, 0
    return "".join(l for i, l in enumerate(lines, 1) if i not in kill), len(kill)


def main():
    src_path, env_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    raw = src_path.read_bytes()
    env_all = P.read_env(env_path)
    table = {k: v for k, v in sorted(env_all.items()) if k.startswith(P.PREFIXES) and k not in P.DROP}
    frozen, n_reads = P.freeze(raw.decode(), table)
    left = [l for l in frozen.splitlines() if re.search(r"(environ|getenv)[^\n]*(" + P.PAT + ")", l.split("#", 1)[0])]
    if left:
        raise SystemExit(f"switch reads left: {left[:3]}")
    stripped = strip_text(frozen)
    out_dir.mkdir(parents=True, exist_ok=False)
    stage = out_dir / "stage-stripped.py"
    stage.write_text(stripped)
    values = P.config_of(stage, {})
    consts = fold_consts(values, ast.parse(stripped))
    text, folds, kills = stripped, 0, 0
    while True:
        text, nf = fold_pass(text, consts)
        text, nk = drop_unreferenced(text)
        folds += nf
        kills += nk
        if not nf and not nk:
            break
    # cross-check against the AST-level transformation (ternaries left alone in both)
    ref_src, _, _ = P.dce(stripped, values, fold_ifexp=False)
    t_text = ast.dump(ast.parse(text))
    if ast.dump(ast.parse(ref_src)) != t_text:
        (out_dir / "train.py.MISMATCH").write_text(text)
        raise SystemExit("text package AST differs from the AST-level transformation")
    data = text.encode()
    if len(data) >= P.LIMIT:
        raise SystemExit(f"package is {len(data):,} bytes >= 1 MiB")
    stage.unlink()
    (out_dir / "train.py").write_bytes(data)
    (out_dir / "inference.py").write_bytes(P.INF.read_bytes())
    a = P.config_of(src_path, table)
    b = P.config_of(out_dir / "train.py", {})
    diff = sorted(k for k in set(a) | set(b) if k not in P.IGNORE and a.get(k) != b.get(k))
    if diff:
        (out_dir / "train.py").rename(out_dir / "train.py.REJECTED")
        raise SystemExit(f"config differs between source+env and package: {diff[:20]}")
    r = subprocess.run(["ruff", "check", "--target-version", "py311", "--select", "E9", "--output-format", "concise",
                        str(out_dir / "train.py")], capture_output=True, text=True)
    syntax311 = "ok" if "invalid-syntax" not in r.stdout and "E999" not in r.stdout else r.stdout[:400]
    manifest = {
        "builder": "package_150b.py (text-preserving)",
        "source": str(src_path), "source_sha256": P.sha(raw), "source_bytes": len(raw),
        "env_file": str(env_path), "env_sha256": P.sha(env_path.read_bytes()),
        "frozen_switches": table, "dropped_switches": sorted(k for k in env_all if k in P.DROP), "frozen_reads": n_reads,
        "flags_folded_on": len(consts), "if_folds": folds, "lines_removed_unreferenced_defs": kills,
        "train.py": {"bytes": len(data), "sha256": P.sha(data)},
        "inference.py": {"bytes": len(P.INF.read_bytes()), "sha256": P.sha(P.INF.read_bytes())},
        "config_values_compared": len(a), "python311_syntax": syntax311,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train.py", "inference.py", "frozen_reads", "flags_folded_on", "if_folds",
                                                "lines_removed_unreferenced_defs", "config_values_compared",
                                                "python311_syntax", "dropped_switches")}, indent=2))


if __name__ == "__main__":
    main()
