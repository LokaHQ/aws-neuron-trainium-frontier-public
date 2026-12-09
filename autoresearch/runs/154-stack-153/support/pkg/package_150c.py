#!/usr/bin/env python3
"""(150) Compact submission package: package_150b.py's text package (original syntax, verified) re-emitted through
ast.unparse for compact formatting, with every f-string replaced by its original source text from the text package (the
two have identical ASTs, so f-strings correspond one to one in traversal order). Result: unparse's compact layout with the
source's own (Python 3.11-valid) f-strings. Checks: AST == text package's AST; module-level configuration == source+env;
ruff py311 syntax; < 1 MiB. Nothing is uploaded or submitted.
Usage: python3 autoresearch/runs/150-fast-148/support/package_150c.py TEXT_PKG_DIR SOURCE ENV OUT_DIR
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_150 as P  # noqa: E402


def offsets(text):
    starts, pos = [0], 0
    for line in text.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return starts


def main():
    text_dir, src_path, env_path, out_dir = (Path(a) for a in sys.argv[1:5])
    text = (text_dir / "train.py").read_text()
    t_tree = ast.parse(text)
    compact = ast.unparse(t_tree) + "\n"
    c_tree = ast.parse(compact)
    if ast.dump(c_tree) != ast.dump(t_tree):
        raise SystemExit("unparse changed the AST")
    tj = [n for n in ast.walk(t_tree) if isinstance(n, ast.JoinedStr)]
    cj = [n for n in ast.walk(c_tree) if isinstance(n, ast.JoinedStr)]
    if len(tj) != len(cj):
        raise SystemExit("f-string count differs")
    cs = offsets(compact)
    edits = []
    for a, b in zip(tj, cj):
        orig = ast.get_source_segment(text, a)
        if orig is None or "\n" in orig:
            continue
        s = cs[b.lineno - 1] + b.col_offset
        e = cs[b.end_lineno - 1] + b.end_col_offset
        edits.append((s, e, orig))
    # outermost f-strings only (nested f-strings are inside their parent's original text)
    edits.sort(key=lambda x: (x[0], -x[1]))
    keep, last = [], -1
    for s, e, o in edits:
        if s >= last:
            keep.append((s, e, o))
            last = e
    restored = {(s, e) for s, e, _ in keep}
    # multi-line originals (implicit concatenation): re-quote the compact f-string so no inner quote reuses the outer one
    for a, b in zip(tj, cj):
        s = cs[b.lineno - 1] + b.col_offset
        e = cs[b.end_lineno - 1] + b.end_col_offset
        if (s, e) in restored or any(s >= x and e <= y for x, y in restored):
            continue
        seg = compact[s:e]
        if not (seg.startswith(("f'", 'f"')) and seg[1] == seg[-1]):
            continue
        q, body = seg[1], seg[2:-1]
        if q not in body:
            continue
        target = ast.dump(ast.parse(seg, mode="eval"))
        for nq in ('"', "'''", '"""'):
            if nq == q or nq in body:
                continue
            cand = "f" + nq + body + nq
            try:
                if ast.dump(ast.parse(cand, mode="eval")) == target:
                    keep.append((s, e, cand))
                    break
            except SyntaxError:
                pass
    keep.sort(key=lambda x: (x[0], -x[1]))
    nonover, last = [], -1
    for s, e, o in keep:
        if s >= last:
            nonover.append((s, e, o))
            last = e
    keep = nonover
    out = compact
    for s, e, o in sorted(keep, key=lambda x: -x[0]):
        out = out[:s] + o + out[e:]
    if ast.dump(ast.parse(out)) != ast.dump(t_tree):
        raise SystemExit("f-string restore changed the AST")
    data = out.encode()
    if len(data) >= P.LIMIT:
        raise SystemExit(f"{len(data):,} bytes >= 1 MiB")
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "train.py").write_bytes(data)
    (out_dir / "inference.py").write_bytes(P.INF.read_bytes())
    env_all = P.read_env(env_path)
    table = {k: v for k, v in sorted(env_all.items()) if k.startswith(P.PREFIXES) and k not in P.DROP}
    a = P.config_of(src_path, table)
    b = P.config_of(out_dir / "train.py", {})
    diff = sorted(k for k in set(a) | set(b) if k not in P.IGNORE and a.get(k) != b.get(k))
    if diff:
        (out_dir / "train.py").rename(out_dir / "train.py.REJECTED")
        raise SystemExit(f"config differs: {diff[:20]}")
    r = subprocess.run(["ruff", "check", "--no-cache", "--target-version", "py311", "--select", "E9", "--output-format", "concise",
                        "--stdin-filename", "pkg_under_test.py", "-"], input=(out_dir / "train.py").read_text(),
                       capture_output=True, text=True)   # (152 speed4-pkg) stdin: no train*.py in argv
    bad = [l for l in r.stdout.splitlines() if "invalid-syntax" in l or "E999" in l]
    manifest = json.loads((text_dir / "manifest.json").read_text())
    manifest.update({"builder": "package_150c.py (compact unparse + original f-strings, from " + str(text_dir) + ")",
                     "text_package_train_sha256": P.sha(text.encode()),
                     "train.py": {"bytes": len(data), "sha256": P.sha(data)}, "fstrings_restored": len(keep),
                     "config_values_compared": len(a), "python311_syntax": "ok" if not bad else bad[:5]})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train.py", "fstrings_restored", "config_values_compared", "python311_syntax")},
                     indent=2))


if __name__ == "__main__":
    main()
