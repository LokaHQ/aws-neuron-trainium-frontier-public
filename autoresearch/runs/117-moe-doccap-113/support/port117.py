"""Reproduce run117 from the immutable scored run113 snapshot; no device use."""
import argparse
import ast
import hashlib
from pathlib import Path

def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one anchored edit: {before[:100]!r}")
    return text.replace(before, after)

def replace_function(source, name, transform):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    original = "".join(lines[node.lineno - 1:node.end_lineno])
    return "".join(lines[:node.lineno - 1]) + transform(original) + "".join(lines[node.end_lineno:])

def patch_moe(source):
    def change(body):
        body = once(body, '    cap = seq_len + 1\n',
                    '    cap = seq_len + 1\n    _r117_source_rng = _r117_rng(get_dist_info()[1])\n')
        return once(body,
                    '        for pl in plan:\n'
                    '            if pl is None:\n'
                    '                toks = next(enc_plain)\n'
                    '                append_unit(toks, [0.0 if t == bos else 1.0 for t in toks], None)\n'
                    '            else:\n'
                    '                stream.append(bos)\n'
                    '                wstream.append(0.0)\n'
                    '                cstream.append(-1)\n'
                    '                total[0] += 1\n'
                    '                for _, w in pl:\n'
                    '                    toks = next(enc_flat)\n'
                    '                    append_unit(toks, _piece_weights(w, len(toks)), None)\n'
                    '            try_place()\n',
                    '        for pl in plan:\n'
                    '            if pl is None:\n'
                    '                _r117_tokens = next(enc_plain)\n'
                    '                _r117_weights = [0.0 if t == bos else 1.0 for t in _r117_tokens]\n'
                    '            else:\n'
                    '                _r117_tokens, _r117_weights = [bos], [0.0]\n'
                    '                for _, w in pl:\n'
                    '                    toks = next(enc_flat)\n'
                    '                    _r117_tokens.extend(toks)\n'
                    '                    _r117_weights.extend(_piece_weights(w, len(toks)))\n'
                    '            for _r117_unit, _r117_w in _r117_units(\n'
                    '                    _r117_tokens, _r117_source_rng,\n'
                    '                    _r117_weights):\n'
                    '                append_unit(_r117_unit, _r117_w, None)\n'
                    '            try_place()\n')
    return replace_function(source, "_weighted_rows", change)

def semantic_nodes(source):
    result = {}
    for index, node in enumerate(ast.parse(source).body):
        key = getattr(node, "name", None)
        if key is None:
            key = f"node:{index}:{type(node).__name__}"
        result[key] = ast.dump(node, include_attributes=False)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run = Path(__file__).resolve().parents[1]
    parent = run.parent / "113-moe-fast-104"
    source = (parent / "train.py").read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == "4626ac02b7729a48ba6787f76f3bc0be094fa8b3510203f79a439ba73f2325e6"
    changed = patch_moe(source)
    before, after = semantic_nodes(source), semantic_nodes(changed)
    assert [key for key in before if before[key] != after[key]] == ["_weighted_rows"]
    helper = (run / "support/data_policy117.py").read_text()
    node = ast.parse(helper).body[1]
    helper = "\n".join(helper.splitlines()[node.lineno - 1:]) + "\n\n"
    result = once(changed, 'def _select_documents(docs):\n', helper + 'def _select_documents(docs):\n')
    ast.parse(result)
    if args.check:
        assert (run / "train.py").read_text() == result
        assert (run / "inference.py").read_bytes() == (parent / "inference.py").read_bytes()
    else:
        assert not (run / "train.py").exists()
        (run / "train.py").write_text(result)
        (run / "inference.py").write_bytes((parent / "inference.py").read_bytes())
    print("Run117 source reproduction passed")


if __name__ == "__main__":
    main()
