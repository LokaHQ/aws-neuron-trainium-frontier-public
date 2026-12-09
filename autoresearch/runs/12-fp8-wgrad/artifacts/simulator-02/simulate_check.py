import os
import json
import time
import hashlib
import traceback
from pathlib import Path
import numpy as np
import ml_dtypes
import nki
import nki.language as nl
import nki.isa as nisa

_NAMESPACE = dict(_NKI_AVAILABLE=True, nki=nki, nl=nl, nisa=nisa)
source = Path(__file__).with_name("kernels.py").read_text()
exec(compile(source, str(Path(__file__).with_name("kernels.py")), "exec"), _NAMESPACE)
assert os.environ.get("NKI_PRECISE_FP") == "1"
assert os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") == "trn2"
started = time.monotonic()
report = dict(
    status="running",
    mode="explicit nki.simulate CPU only",
    target="trn2",
    precise_fp=True,
    grid=2,
    source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    cases=[],
)
try:
    bits = np.arange(512 * 512, dtype=np.int64) % 240
    bits = np.where(bits < 120, bits, bits + 8).astype(np.uint8).reshape(512, 512)
    code_values = bits.view(ml_dtypes.float8_e4m3).astype(ml_dtypes.bfloat16)
    code_scales = np.ones(6, dtype=np.float32)
    actual_codes = nki.simulate(_NAMESPACE["fp8_wgrad_quantize"][2])(code_values, code_scales, 0)
    assert np.array_equal(actual_codes, bits), "All240 signed-zero/subnormal encodings must match exactly"
    report["finite_byte_roundtrip"] = {"encodings": 240, "exact": True}
    generator = np.random.default_rng(42)
    for name in ("random", "zero"):
        left = generator.normal(size=(512, 512)).astype(ml_dtypes.bfloat16)
        right = generator.normal(size=(512, 1024)).astype(ml_dtypes.bfloat16)
        if name == "zero":
            left.fill(0)
            right.fill(0)
        sl = np.float32(
            240 / max(float(np.max(np.abs(left.astype(np.float32)))), 1e-12)
        )
        sr = np.float32(
            240 / max(float(np.max(np.abs(right.astype(np.float32)))), 1e-12)
        )
        scales = np.array(
            [sl, sr, 1, 1, np.float32(1 / (sl * sr)), 1], dtype=np.float32
        )
        a = nki.simulate(_NAMESPACE["fp8_wgrad_quantize"][2])(left, scales, 0)
        b = nki.simulate(_NAMESPACE["fp8_wgrad_quantize"][2])(right, scales, 1)
        report["quantized_return_dtypes"] = [str(a.dtype), str(b.dtype)]
        assert a.dtype == b.dtype == np.uint8
        # Bit reinterpretation for CPU reference only; simulated consumer sees bytes.
        a_decoded = a.view(ml_dtypes.float8_e4m3).astype(np.float64)
        b_decoded = b.view(ml_dtypes.float8_e4m3).astype(np.float64)
        out = nki.simulate(_NAMESPACE["fp8_wgrad_matmul"][2])(a, b, scales, 0)
        reference = (
            ((a_decoded.T @ b_decoded) * scales[4])
            .astype(ml_dtypes.bfloat16)
            .astype(np.float32)
        )
        out = out.astype(np.float32)
        error = float(
            np.linalg.norm((out - reference).astype(np.float64))
            / max(np.linalg.norm(reference.astype(np.float64)), 1e-30)
        )
        assert error <= 0.005 and np.isfinite(out).all(), error
        report["cases"].append(
            dict(
                name=name,
                relative_l2_vs_quantized_fp64=error,
                quantized_dtype=str(a.dtype),
                output_shape=list(out.shape),
            )
        )
    report["status"] = "passed"
except Exception as exc:
    report["status"] = "failed"
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    report["wall_seconds"] = time.monotonic() - started
    Path(__file__).with_name("simulator-result.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)
assert report["status"] == "passed", report.get("error")
