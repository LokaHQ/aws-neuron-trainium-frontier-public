#!/usr/bin/env python3
"""(152, speed4-pkg copy of package_150b.py) Adds two dead-code rules, applied identically at text level and in the
AST-level reference (dce2 below), cross-checked by AST equality: (a) ternaries whose test folds to a constant are replaced
by the taken operand (text: "(" + its source + ")"), (b) unreferenced nested FunctionDefs (not in class bodies, not
dunder/KEEP, decorators none or nki.jit only) are deleted from any statement list, `pass` if a list would become empty.
(150) Text-preserving submission package builder (user's order 2026-11-02 ~02:00Z: "package that please so I can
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
    # (153) a container mutated in place (.extend/.append/.clear/..., item assignment) is not a constant: folding
    # `if _DROPPED_SPANS:` as False silently removed R119_BRACKET_ALL's dropped-document bracket spans from every package
    # built before 2026-11-03 (their stream left source+env's at batch 4 of rank 0)
    mutators = {"append", "extend", "clear", "pop", "popleft", "insert", "remove", "add", "update", "setdefault",
                "discard", "appendleft", "extendleft", "sort", "reverse", "__setitem__", "__delitem__"}
    mutated = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in mutators \
                and isinstance(node.func.value, ast.Name):
            mutated.add(node.func.value.id)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)) and isinstance(node.value, ast.Name):
            mutated.add(node.value.id)
    return {k: bool(v) for k, v in values.items()
            if assigned.get(k) == 1 and k not in mutated
            and (v is None or isinstance(v, bool) or v == 0 or v == "" or v == [] or v == {})}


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


def _byte_starts(data: bytes):
    starts, pos = [0], 0
    for line in data.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return starts


def fold_ifexp_pass(text: str, consts: dict):
    """One pass: replace the outermost ternaries whose test folds by "(" + taken operand source + ")"."""
    tree = ast.parse(text)
    ev = make_ev(consts)
    data = text.encode()
    st = _byte_starts(data)
    span = lambda n: (st[n.lineno - 1] + n.col_offset, st[n.end_lineno - 1] + n.end_col_offset)
    cands = sorted((span(n) + (n,) for n in ast.walk(tree) if isinstance(n, ast.IfExp) and ev(n.test) is not None),
                   key=lambda x: (x[0], -x[1]))
    chosen, last = [], -1
    for s, e, n in cands:
        if s >= last:
            chosen.append((s, e, n))
            last = e
    for s, e, n in sorted(chosen, key=lambda x: -x[0]):
        a, b = span(n.body if ev(n.test) else n.orelse)
        data = data[:s] + b"(" + data[a:b] + b")" + data[e:]
    return data.decode(), len(chosen)


def _deco_ok(d):
    f = d.func if isinstance(d, ast.Call) else d
    return isinstance(f, ast.Attribute) and f.attr == "jit" and isinstance(f.value, ast.Name) and f.value.id == "nki"


def nested_dead(s, names):
    return isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name not in names and s.name not in P.KEEP \
        and not s.name.startswith("__") and all(_deco_ok(d) for d in s.decorator_list)


def stmt_lists(tree):
    """Statement lists below module level, excluding class bodies (and everything inside classes)."""
    out = []
    def walk(node, top):
        if isinstance(node, ast.ClassDef):
            return
        for f in ("body", "orelse", "finalbody"):
            v = getattr(node, f, None)
            if isinstance(v, list) and v and isinstance(v[0], ast.stmt):
                if not top:
                    out.append(v)
                for c in v:
                    walk(c, False)
        for h in getattr(node, "handlers", []) or []:
            walk(h, False)
        for c in getattr(node, "cases", []) or []:
            walk(c, False)
    walk(tree, True)
    return out


def _names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value))
    return names


REMOVED_NESTED = []


def drop_nested(text: str):
    tree = ast.parse(text)
    names = _names(tree)
    lines = text.splitlines(keepends=True)
    kill, repl = set(), {}
    for body in stmt_lists(tree):
        dead = [s for s in body if nested_dead(s, names)]
        for s in dead:
            kill.update(range(first_line(s), s.end_lineno + 1))
            REMOVED_NESTED.append((s.name, s.end_lineno - first_line(s) + 1))
        if dead and len(dead) == len(body):
            f = first_line(body[0])
            ind = re.match(r"\s*", lines[f - 1]).group(0)
            repl[f] = ind + "pass\n"
    if not kill:
        return text, 0
    out = []
    for i, l in enumerate(lines, 1):
        if i in repl:
            out.append(repl[i])
        elif i not in kill:
            out.append(l)
    return "".join(out), len(kill)


def dce2(src: str, values: dict):
    """AST-level reference: package_150.dce's rules (ifs and ternaries folded) + the nested-def rule, to a fixpoint."""
    tree = ast.parse(src)
    consts = fold_consts(values, tree)
    ev = make_ev(consts)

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
            r = ev(node.test)
            return node if r is None else (node.body if r else node.orelse)

    tree = ast.fix_missing_locations(Fold().visit(tree))
    while True:
        names = _names(tree)
        drop = 0
        new_body = []
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name not in names \
                    and n.name not in P.KEEP:
                drop += 1
                continue
            new_body.append(n)
        tree.body = new_body
        for body in stmt_lists(tree):
            keep = [s for s in body if not nested_dead(s, names)]
            if len(keep) != len(body):
                drop += len(body) - len(keep)
                body[:] = keep or [ast.Pass()]
        if not drop:
            break
    return ast.unparse(tree) + "\n"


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
    # (152) folded flags must not be re-bound under the same name anywhere (argument, except/import/walrus/def name)
    binds = set()
    for node in ast.walk(ast.parse(stripped)):
        if isinstance(node, ast.arg):
            binds.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            binds.add(node.name)
        elif isinstance(node, ast.alias):
            binds.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.NamedExpr):
            binds.update(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            binds.add(node.name)
    shadow = sorted(k for k in consts if k in binds)
    if shadow:
        raise SystemExit(f"folded flags re-bound elsewhere: {shadow[:20]}")
    text, folds, kills, ifexp_folds, nested_kills = stripped, 0, 0, 0, 0
    while True:
        text, nf = fold_pass(text, consts)
        text, ne = fold_ifexp_pass(text, consts)
        text, nk = drop_unreferenced(text)
        text, nn = drop_nested(text)
        folds += nf
        ifexp_folds += ne
        kills += nk
        nested_kills += nn
        if not nf and not ne and not nk and not nn:
            break
    # cross-check against the AST-level transformation (ternaries left alone in both)
    ref_src = dce2(stripped, values)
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
    r = subprocess.run(["ruff", "check", "--no-cache", "--target-version", "py311", "--select", "E9", "--output-format", "concise",
                        "--stdin-filename", "pkg_under_test.py", "-"], input=(out_dir / "train.py").read_text(),
                       capture_output=True, text=True)   # (152 speed4-pkg) stdin: no train*.py in argv
    syntax311 = "ok" if "invalid-syntax" not in r.stdout and "E999" not in r.stdout else r.stdout[:400]
    manifest = {
        "builder": "package_152b.py (speed4-pkg: package_150b + ternary fold + nested-def DCE)",
        "source": str(src_path), "source_sha256": P.sha(raw), "source_bytes": len(raw),
        "env_file": str(env_path), "env_sha256": P.sha(env_path.read_bytes()),
        "frozen_switches": table, "dropped_switches": sorted(k for k in env_all if k in P.DROP), "frozen_reads": n_reads,
        "flags_folded_on": len(consts), "if_folds": folds, "lines_removed_unreferenced_defs": kills,
        "ifexp_folds": ifexp_folds, "lines_removed_unreferenced_nested_defs": nested_kills,
        "removed_nested_defs": REMOVED_NESTED,
        "train.py": {"bytes": len(data), "sha256": P.sha(data)},
        "inference.py": {"bytes": len(P.INF.read_bytes()), "sha256": P.sha(P.INF.read_bytes())},
        "config_values_compared": len(a), "python311_syntax": syntax311,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train.py", "inference.py", "frozen_reads", "flags_folded_on", "if_folds",
                                                "lines_removed_unreferenced_defs", "ifexp_folds",
                                                "lines_removed_unreferenced_nested_defs", "config_values_compared",
                                                "python311_syntax", "dropped_switches")}, indent=2))


if __name__ == "__main__":
    main()
