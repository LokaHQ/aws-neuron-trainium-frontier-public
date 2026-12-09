"""(153) CPU check: JSON of every simple module-level constant of a source (under an env file) or a frozen package (empty
env), so a package's configuration can be compared with source+env over the whole module, not only the 12-update CPU main.
Usage (CPU-only env): AUDIT_SRC=<file> AUDIT_ENV=<env file or empty file> cfg_dump.py OUT.json"""
import importlib.util
import json
import os
import re
import sys
for line in open(os.environ["AUDIT_ENV"]):
    m = re.match(r"^([A-Z][A-Z0-9_]*)='([^']*)'$", line.strip())
    if m:
        os.environ[m.group(1)] = m.group(2)
os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="64")
spec = importlib.util.spec_from_file_location("t153c", os.environ["AUDIT_SRC"]); mod = importlib.util.module_from_spec(spec)
sys.modules["t153c"] = mod; spec.loader.exec_module(mod)
SIMPLE = (int, float, str, bool, type(None))


def simple(v, depth=0):
    if isinstance(v, SIMPLE):
        return True
    if depth < 3 and isinstance(v, (tuple, list, frozenset, set)):
        return all(simple(x, depth + 1) for x in v)
    if depth < 3 and isinstance(v, dict):
        return all(isinstance(k, SIMPLE) and simple(x, depth + 1) for k, x in v.items())
    return False


out = {}
for k, v in vars(mod).items():
    if k.startswith("__") or k == "_FROZEN_ENV" or not simple(v):
        continue
    out[k] = sorted(map(repr, v)) if isinstance(v, (set, frozenset)) else v
json.dump(out, open(sys.argv[1], "w"), indent=0, sort_keys=True, default=repr)
print(len(out), "constants")
