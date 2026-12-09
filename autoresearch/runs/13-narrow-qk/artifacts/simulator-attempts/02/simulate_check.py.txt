"""Run only NKI's CPU simulator; never allocate an accelerator tensor."""

import ast
import hashlib
import json
import os
import textwrap
import time
import traceback
from pathlib import Path

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import torch

DRAFT = Path(__file__).resolve().parent
parent = DRAFT / "parent-helpers.py"
kernels = DRAFT / "kernels.py"
namespace = dict(
    _NKI_AVAILABLE=True,
    nki=nki,
    nl=nl,
    nisa=nisa,
    torch=torch,
    _L8_P=128,
    _PM_P=128,
    _L8_F8=nl.float8_e4m3,
    _L8_X_SCALE=7.0,
    _QR_G=4,
    _qkv4_P_TILE=128,
    _qkv4_RMS_EPS=np.finfo(np.float32).eps,
    _QR_SIN_ENGINE_FWD=nisa.unknown_engine,
    _QR_SIN_ENGINE_BWD=nisa.unknown_engine,
)
# The helper excerpt is copied verbatim from the hash-pinned parent, not imported on device.
source = parent.read_text()
lines = source.splitlines(True)
for node in ast.parse(source).body:
    exec(textwrap.dedent("".join(lines[node.lineno - 1 : node.end_lineno])), namespace)
exec(compile(kernels.read_text(), str(kernels), "exec"), namespace)
assert os.environ.get("NKI_PRECISE_FP") == "1"
assert os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") == "trn2"
started = time.monotonic()
report = dict(
    status="running",
    mode="nki.simulate CPU only",
    target="trn2",
    grid=2,
    precise_fp=True,
    kernel_sha256=hashlib.sha256(kernels.read_bytes()).hexdigest(),
    cases=[],
)
try:
    rng = np.random.default_rng(42)
    b, t, c, h, d = 2, 512, 1024, 8, 96
    x = rng.normal(size=(b * t, c)).astype(ml_dtypes.bfloat16)
    w = (rng.normal(size=(2560, c)) * 0.02).astype(ml_dtypes.bfloat16)
    ws = np.float32(240 / float(np.abs(w.astype(np.float32)).max()))
    scales = np.array([ws, 1 / (7 * ws)], np.float32)
    angles = np.outer(np.arange(t), 100000 ** (-np.arange(0, d, 2) / d))
    cos = np.concatenate((np.cos(angles), np.cos(angles)), 1).astype(ml_dtypes.bfloat16)
    sin = np.concatenate((np.sin(angles), -np.sin(angles)), 1).astype(
        ml_dtypes.bfloat16
    )
    outputs = nki.simulate(namespace["nq_lin8rope_fwd_pm"][2])(
        x, w, scales, cos, sin, None, None
    )
    q, k, v, rstd = outputs

    def logical(a):
        return (
            a.reshape(b, h, 128, t // 128, 128)
            .transpose(0, 1, 3, 2, 4)
            .reshape(b, h, t, 128)
        )

    for a in (q, k):
        assert np.count_nonzero(logical(a)[..., 96:]) == 0
    assert all(np.isfinite(a.astype(np.float32)).all() for a in outputs)
    gradients = [rng.normal(size=q.shape).astype(ml_dtypes.bfloat16) for _ in range(3)]
    packed = nki.simulate(namespace["nq_ropenorm_bwd_pm"][2])(
        *gradients, q, k, cos, sin, rstd
    )
    assert (
        packed.shape == (b * t, 2560) and np.isfinite(packed.astype(np.float32)).all()
    )
    for has_ve in (False, True):
        gradient = np.zeros((256, 2560), dtype=ml_dtypes.bfloat16)
        gradient[:, -512:] = rng.normal(size=(256, 512)).astype(ml_dtypes.bfloat16)
        args = (gradient, w, scales)
        if has_ve:
            args += (np.array([0.5, 0.5], np.float32),)
        dx = nki.simulate(namespace["nq_lin8ve_bwd" if has_ve else "nq_lin8_bwd"][2])(
            *args
        )
        assert (
            np.isfinite(dx.astype(np.float32)).all()
            and np.linalg.norm(dx.astype(np.float32)) > 0
        )
        report["cases"].append(
            dict(has_ve=has_ve, tail_dx_l2=float(np.linalg.norm(dx.astype(np.float32))))
        )
    report["status"] = "passed"
    report["limitations"] = (
        "CPU simulation shape B2/T512/C1024/H8/QK96. Finite/layout/tail checks only; independent numeric reference is in local CPU interpreter. Not full-shape native framework/device compilation, gradients, rank hashes, memory or speed evidence."
    )
except Exception as exc:
    report.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
finally:
    report["wall_seconds"] = time.monotonic() - started
    (DRAFT / "simulator-result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
assert report["status"] == "passed", report.get("error")
