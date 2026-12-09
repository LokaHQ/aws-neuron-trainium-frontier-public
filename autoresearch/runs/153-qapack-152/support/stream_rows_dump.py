"""(153) CPU check: per-row sha256 of rank 0's first N stream batches (and the decoded rows of batch B) of a source under an
env file, to locate where a frozen package's stream departs from source+env. Usage: AUDIT_SRC= AUDIT_ENV= stream_rows_dump.py
N P_END OUT.json [B]"""
import hashlib
import importlib.util
import json
import os
import re
import sys
n, p_end, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
b_dump = int(sys.argv[4]) if len(sys.argv) > 4 else -1
for line in open(os.environ["AUDIT_ENV"]):
    m = re.match(r"^([A-Z][A-Z0-9_]*)='([^']*)'$", line.strip())
    if m:
        os.environ[m.group(1)] = m.group(2)
os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="64")
spec = importlib.util.spec_from_file_location("t153r", os.environ["AUDIT_SRC"]); m = importlib.util.module_from_spec(spec)
sys.modules["t153r"] = m; spec.loader.exec_module(m)
from prepare import ensure_tokenizer
tok = ensure_tokenizer(build_if_missing=False)
rows = m._stream_rows(tok, 16, 1024, 8, 128)
rec = {"rows": [], "dump": None}
for i in range(n):
    m._SELECT_STATE["progress"] = p_end * i / n
    x, y, *_ = next(rows)
    rec["rows"].append([hashlib.sha256(x[r].numpy().tobytes()).hexdigest()[:12] for r in range(x.shape[0])])
    if i == b_dump:
        rec["dump"] = [tok.decode(x[r].tolist()) for r in range(x.shape[0])]
json.dump(rec, open(out, "w"))
print("done", n)
