"""(153) CPU check: rank 0's first N stream batches of two configurations (same or different source), row by row: which rows
differ and the decoded text of differing spans. Usage (repo root, CPU-only env): SRC_A=.. ENV_A=.. SRC_B=.. ENV_B=.. stream_diff.py N"""
import importlib.util
import os
import re
import subprocess
import sys
import json
n = int(sys.argv[1])
def rows(src, envf, tag):
    env = {}
    for line in open(envf):
        m = re.match(r"^([A-Z][A-Z0-9_]*)='([^']*)'$", line.strip())
        if m: env[m.group(1)] = m.group(2)
    for k in [k for k in os.environ if re.match(r"^R1[0-9][0-9]_", k)]:
        del os.environ[k]
    os.environ.update(env); os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="64")
    spec = importlib.util.spec_from_file_location("t" + tag, src); m = importlib.util.module_from_spec(spec)
    sys.modules["t" + tag] = m; spec.loader.exec_module(m)
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer(build_if_missing=False)
    it = m._stream_rows(tok, 16, 1024, 8, 128)
    out = []
    for i in range(n):
        x, *_ = next(it)
        out.append(x.numpy().copy())
    return out, tok
mode = sys.argv[2] if len(sys.argv) > 2 else "a"
if mode == "a":
    a, tok = rows(os.environ["SRC_A"], os.environ["ENV_A"], "a")
    import numpy as np; np.save(os.environ["OUT"] + ".npy", np.stack(a))
else:
    import numpy as np
    b, tok = rows(os.environ["SRC_B"], os.environ["ENV_B"], "b")
    a = np.load(os.environ["OUT"] + ".npy")
    for i in range(n):
        for r in range(16):
            if not (a[i][r] == b[i][r]).all():
                d = np.nonzero(a[i][r] != b[i][r])[0]
                print(f"batch {i} row {r}: {len(d)} tokens differ from pos {d[0]}")
                if i < 6:
                    print("   A:", repr(tok.decode(a[i][r][d[0]:d[0] + 60].tolist()))[:400])
                    print("   B:", repr(tok.decode(b[i][r][d[0]:d[0] + 60].tolist()))[:400])
