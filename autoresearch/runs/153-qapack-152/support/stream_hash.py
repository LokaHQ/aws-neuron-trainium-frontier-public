"""(153) CPU check: sha256 of rank 0's first N stream batches (inputs+targets) of a source under an env file, progress advanced
linearly to P_END, so default-off equivalence of a patched source can be checked. Usage (repo root, CPU-only env):
AUDIT_SRC=<source> AUDIT_ENV=<env> stream_hash.py N P_END [KEY=VALUE ...]"""
import hashlib
import importlib.util
import os
import re
import sys
n, p_end = int(sys.argv[1]), float(sys.argv[2])
for line in open(os.environ["AUDIT_ENV"]):
    m = re.match(r"^([A-Z][A-Z0-9_]*)='([^']*)'$", line.strip())
    if m:
        os.environ[m.group(1)] = m.group(2)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); os.environ[k] = v
os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="64")
spec = importlib.util.spec_from_file_location("t153h", os.environ["AUDIT_SRC"]); m = importlib.util.module_from_spec(spec)
sys.modules["t153h"] = m; spec.loader.exec_module(m)
from prepare import ensure_tokenizer
rows = m._stream_rows(ensure_tokenizer(build_if_missing=False), 16, 1024, 8, 128)
h = hashlib.sha256()
for i in range(n):
    m._SELECT_STATE["progress"] = p_end * i / n
    x, y, *_ = next(rows)
    h.update(x.numpy().tobytes()); h.update(y.numpy().tobytes())
    if (i + 1) % 100 == 0:
        print(i + 1, h.hexdigest()[:16], flush=True)
print("final", n, h.hexdigest())
