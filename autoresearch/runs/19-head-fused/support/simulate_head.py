"""nki.simulate check of head_ce_fwd against a float64 reference (CPU only)."""
import json
import os
import sys
import time

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

assert os.environ.get("NEURON_RT_VISIBLE_CORES", "x") == ""
src = open(sys.argv[1]).read()
ns = dict(nki=nki, nl=nl, nisa=nisa)
exec(compile("if True:\n" + src, sys.argv[1], "exec"), ns)
rng = np.random.default_rng(0)
N, C, V, cap = int(sys.argv[2]), 1024, int(sys.argv[3]), 10.0
x = rng.normal(size=(N, C))
x = x / np.sqrt((x ** 2).mean(-1, keepdims=True))
xn = x.astype(ml_dtypes.bfloat16)
w = (rng.normal(size=(V, C)) * 0.05).astype(ml_dtypes.bfloat16)
wT = np.ascontiguousarray(w.T)
t = time.time()
logits, lse = nki.simulate(ns["head_ce_fwd"][2])(xn, wT, cap)
z = xn.astype(np.float64) @ w.astype(np.float64).T
c = cap * np.tanh(z / cap)
lse_ref = np.log(np.exp(c).sum(-1))
out = dict(
    seconds=time.time() - t,
    logits_max_abs_err=float(np.abs(logits.astype(np.float64) - z).max()),
    logits_max_abs=float(np.abs(z).max()),
    lse_max_abs_err=float(np.abs(lse[:, 0] - lse_ref).max()),
)
print(json.dumps(out))
