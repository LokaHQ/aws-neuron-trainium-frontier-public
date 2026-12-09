"""119 v27 = v26 + the faster OLT kernels (two-core [2] launches; device benchmark at M=131,072: gather 3.03 -> 0.91 ms,
add fp8 1.38 -> 0.62, take fp8 0.80 -> 0.38, scatter fp8 7.23 -> 4.64 ms), used by the fp8 exchange path. Kernel source:
taskmix/olt_kernels_fast_v27src.py (helpers renamed _of_*/OLTF_* to avoid name clashes). Usage: patch_v27.py PATH"""
import re
import sys

p = sys.argv[1]
s = open(p).read()
src = open("/mnt/frontier-data/autodata-analysis/taskmix/olt_kernels_fast_v27src.py").read()
body = src[src.index("_P = 128"):]
for n in ("_P", "_HW", "_SW", "_LOAD_ENG", "_prog", "_pick_group", "_finish", "_load", "_store", "_cast"):
    body = re.sub(r"(?<![A-Za-z0-9_.])" + re.escape(n) + r"(?![A-Za-z0-9_])", "_of" + n, body)
for n in ("LNC_AUTO", "LNC_NONE", "LNC_COLS", "LNC_IDS", "CAST_VECTOR", "CAST_ALT", "CAST_NONE"):
    body = re.sub(r"(?<![A-Za-z0-9_])" + n + r"(?![A-Za-z0-9_])", "OLTF_" + n, body)
ind = "\n".join(("    " + line if line.strip() else line) for line in body.rstrip().split("\n"))
block = ("if _NKI_AVAILABLE:\n    # (v27) faster OLT kernels: one index load per program, rotating SBUF buffers, two-core [2] launches\n"
         + ind + "\n\n\n")
anchor = "def _olt_local_rows("
assert s.count(anchor) == 1
s = s.replace(anchor, block + anchor)


def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)


sub("                    olt_gather_cast(sbuf, weight, chunks[i])\n",
    "                    olt_gather_cast_fast[2](sbuf, weight, chunks[i], 4)   # (v27)\n")
sub("                    olt_add_rows(logits, rbuf, pos[i], True)\n",
    "                    olt_add_rows_fast[2](logits, rbuf, pos[i], True, 8192, 3, OLTF_CAST_NONE)   # (v27)\n")
sub("                    olt_take_rows(sbuf, grad, pos[i], OLT_FP8_GSCALE)\n",
    "                    olt_take_rows_fast[2](sbuf, grad, pos[i], OLT_FP8_GSCALE, 8192, 3, 0)   # (v27)\n")
sub("                    olt_scatter_rmw(weight, chunks[i], rbuf, coef)\n",
    "                    olt_scatter_rmw_fast[2](weight, chunks[i], rbuf, coef, 8, 2, OLTF_LNC_COLS, 0, 1)   # (v27)\n")
open(p, "w").write(s)
print("patched")
