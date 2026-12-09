"""Interpret draft ISA/addressing on CPU; this is not NKI/device validation."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
DRAFT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "nq_fp8_oracle",
    ROOT / "autoresearch/runs/12-fp8-wgrad/support/check_draft.py",
)
fp8 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fp8
spec.loader.exec_module(fp8)
cast = fp8.cast


class Tile:
    """Address-map view with writes reflected in the original allocation."""

    def __init__(self, array=None, dtype="fp32", base=None, index=None, writes=None):
        self.dtype = dtype
        if base is None:
            a = np.asarray(array, dtype=np.float32)
            self.base = a.reshape(-1).copy()
            self.index = np.arange(a.size).reshape(a.shape)
        else:
            self.base, self.index = base, index
        self.writes = writes
        self.shape = self.index.shape

    @property
    def array(self):
        return self.base[self.index]

    def __getitem__(self, key):
        return Tile(
            dtype=self.dtype, base=self.base, index=self.index[key], writes=self.writes
        )

    def ap(self, pattern, offset):
        shape = tuple(size for _, size in pattern)
        index = np.full(shape, offset, dtype=np.int64)
        for axis, (stride, size) in enumerate(pattern):
            axis_shape = [1] * len(shape)
            axis_shape[axis] = size
            index += stride * np.arange(size).reshape(axis_shape)
        assert index.min() >= 0 and index.max() < self.index.size, (
            shape,
            offset,
            self.shape,
        )
        return Tile(
            dtype=self.dtype,
            base=self.base,
            index=self.index.reshape(-1)[index],
            writes=self.writes,
        )


class Language:
    bfloat16, float32, float8_e4m3 = "bf16", "fp32", "fp8"
    shared_hbm, sbuf, psum = "hbm", "sbuf", "psum"
    copy, multiply, add, subtract, square, rsqrt, abs, maximum = (
        "copy",
        "mul",
        "add",
        "sub",
        "square",
        "rsqrt",
        "abs",
        "max",
    )
    static_range = affine_range = staticmethod(range)

    def __init__(self):
        self.pid = 0

    def program_ndim(self):
        return 1

    def program_id(self, axis):
        assert axis == 0
        return self.pid

    def num_programs(self, axes):
        assert axes == 0
        return 2

    def ndarray(self, shape, dtype, buffer):
        a = (
            np.zeros(shape, dtype=np.float32)
            if buffer == "hbm"
            else np.full(shape, np.nan, dtype=np.float32)
        )
        return Tile(
            a,
            dtype,
            writes=np.zeros(a.size, dtype=np.int8) if buffer == "hbm" else None,
        )


def value(x):
    return x.array if isinstance(x, Tile) else x


def binary(a, b, op):
    a, b = value(a), value(b)
    return {"mul": np.multiply, "add": np.add, "sub": np.subtract, "max": np.maximum}[
        op
    ](a, b)


class ISA:
    engine = SimpleNamespace(tensor="tensor")
    unknown_engine = "unknown"
    dge_mode = SimpleNamespace(hwdge="hw")
    matmul_perf_mode = SimpleNamespace(double_row="double_row")

    def store(self, dst, values):
        a = cast(np.asarray(values, dtype=np.float32), dst.dtype)
        a = (
            a.reshape(dst.shape)
            if a.size == np.prod(dst.shape)
            else np.broadcast_to(a, dst.shape)
        )
        dst.base[dst.index.reshape(-1)] = a.reshape(-1)
        if dst.writes is not None:
            np.add.at(dst.writes, dst.index.reshape(-1), 1)

    def dma_copy(self, dst, src, **kwargs):
        self.store(dst, src.array)

    def memset(self, dst, value):
        self.store(dst, value)

    def tensor_copy(self, dst, src, **kwargs):
        self.store(dst, src.array)

    def nc_transpose(self, dst, data, **kwargs):
        assert data.shape == (128, 128)
        self.store(dst, data.array.T)

    def activation(self, dst, op, data, scale=1, bias=0, **kwargs):
        a = data.array
        scale = value(scale)
        bias = value(bias)
        if isinstance(scale, np.ndarray) and scale.shape == (128, 1) and a.ndim > 2:
            scale = scale.reshape((128,) + (1,) * (a.ndim - 1))
        if op == "rsqrt":
            a = 1 / np.sqrt(a * value(scale) + value(bias))
        else:
            a = {"copy": lambda x: x, "square": np.square, "abs": np.abs}[op](
                a
            ) * value(scale) + value(bias)
        self.store(dst, a)

    def tensor_tensor(self, dst, data1, data2, op, **kwargs):
        self.store(dst, binary(data1, data2, op))

    def tensor_scalar(
        self, dst, data, op0, operand0, op1=None, operand1=None, **kwargs
    ):
        a = binary(data, operand0, op0)
        if op1 is not None:
            a = binary(a, operand1, op1)
        self.store(dst, a)

    def scalar_tensor_tensor(self, dst, data, op0, operand0, op1, operand1, **kwargs):
        self.store(dst, binary(binary(data, operand0, op0), operand1, op1))

    def tensor_reduce(self, dst, op, data, axis, **kwargs):
        a = (np.sum if op == "add" else np.max)(data.array, axis=axis)
        self.store(dst, a.reshape(dst.shape))

    def reciprocal(self, dst, data):
        self.store(dst, 1 / data.array)

    def nc_matmul(self, dst, stationary, moving, perf_mode, accumulate):
        assert stationary.dtype == moving.dtype == "fp8" and stationary.shape[
            :2
        ] == moving.shape[:2] == (128, 2)
        a = stationary.array.reshape(256, -1).T @ moving.array.reshape(256, -1)
        if accumulate:
            assert np.isfinite(dst.array).all()
            a += dst.array
        self.store(dst, a)


def namespace():
    lang = Language()
    ns = dict(
        _NKI_AVAILABLE=True,
        nki=SimpleNamespace(jit=lambda fn: fn),
        nl=lang,
        nisa=ISA(),
        torch=torch,
        _L8_P=128,
        _PM_P=128,
        _L8_F8="fp8",
        _L8_X_SCALE=7.0,
        _QR_G=4,
        _qkv4_P_TILE=128,
        _qkv4_RMS_EPS=np.finfo(np.float32).eps,
        _QR_SIN_ENGINE_FWD="unknown",
        _QR_SIN_ENGINE_BWD="unknown",
    )
    source = (ROOT / "autoresearch/runs/06-norm-restore/train.py").read_text()
    lines = source.splitlines(True)
    for name in ["_qkv4_div_ceil", "_qkv4__program_shard", "_qkv4__v"]:
        n = next(
            n
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        import textwrap

        exec(textwrap.dedent("".join(lines[n.lineno - 1 : n.end_lineno])), ns)
    exec(
        compile((DRAFT / "kernels.py").read_text(), str(DRAFT / "kernels.py"), "exec"),
        ns,
    )

    def launch(name, *args):
        outputs = []
        for pid in range(2):
            lang.pid = pid
            out = ns[name](*args)
            outputs.append(out if isinstance(out, tuple) else (out,))
        combined = []
        for a, b in zip(*outputs):
            assert np.all(a.writes + b.writes == 1), (
                "missing/duplicate ownership",
                name,
            )
            combined.append(Tile(a.array + b.array, a.dtype))
        return tuple(combined) if len(combined) > 1 else combined[0]

    return ns, launch


def pm_pack(a):
    # logical B,H,T,D -> physical B,H,p,tile,D
    b, h, t, d = a.shape
    return (
        a.reshape(b, h, t // 128, 128, d)
        .transpose(0, 1, 3, 2, 4)
        .copy()
        .reshape(b, h, t, d)
    )


def pm_unpack(a):
    b, h, t, d = a.shape
    return (
        a.reshape(b, h, 128, t // 128, d)
        .transpose(0, 1, 3, 2, 4)
        .copy()
        .reshape(b, h, t, d)
    )


def error(actual, expected, limit=0.006):
    delta = np.asarray(actual, dtype=np.float64) - expected
    rel = np.linalg.norm(delta) / max(np.linalg.norm(expected), 1e-30)
    assert np.isfinite(actual).all() and rel < limit, (rel, limit)
    return float(rel)


def run():
    torch.set_num_threads(1)
    ns, launch = namespace()
    rng = np.random.default_rng(42)
    b, t, c, h, dq = 2, 512, 1024, 8, 96
    n = b * t
    f = 2 * h * dq
    wb = cast(rng.normal(0, 0.02, (2560, c)).astype(np.float32), "bf16")
    ws = 240 / max(np.abs(wb).max(), 1e-30)
    sc = np.array([ws, 1 / (7 * ws)], np.float32)
    wq = fp8.quantize(wb * ws)
    angles = np.outer(np.arange(t), 1 / (100000 ** (np.arange(0, dq, 2) / dq)))
    co = cast(np.concatenate((np.cos(angles), np.cos(angles)), 1), "bf16")
    si = cast(np.concatenate((np.sin(angles), -np.sin(angles)), 1), "bf16")
    lam = np.array([0.5, 0.5], np.float32)
    results = []
    for has_ve in [False, True]:
        x = cast(rng.normal(0, 1, (n, c)).astype(np.float32), "bf16")
        ve = (
            cast(rng.normal(0, 1, (n, c)).astype(np.float32), "bf16")
            if has_ve
            else None
        )
        q, k, v, rs = launch(
            "nq_lin8rope_fwd_pm",
            Tile(x, "bf16"),
            Tile(wb, "bf16"),
            Tile(sc),
            Tile(co, "bf16"),
            Tile(si, "bf16"),
            None if ve is None else Tile(ve, "bf16"),
            None if ve is None else Tile(lam),
        )
        projected = (fp8.quantize(x * 7) @ wq.T) * sc[1]
        compact = cast(projected, "bf16")
        if has_ve:
            compact[:, f:] = cast(
                cast(projected[:, f:] * lam[0], "bf16") + ve * lam[1], "bf16"
            )
        qk = compact[:, :f].reshape(b, t, 2 * h, dq)
        swapped = np.concatenate((qk[..., dq // 2 :], qk[..., : dq // 2]), -1)
        rotated = cast(
            cast(qk * co[None, :, None, :], "bf16")
            + cast(swapped * si[None, :, None, :], "bf16"),
            "bf16",
        )
        rstd = 1 / np.sqrt(
            np.mean(rotated.astype(np.float32) ** 2, -1) + np.finfo(np.float32).eps
        )
        normed = cast(rotated * rstd[..., None], "bf16")
        expected = np.pad(normed, ((0, 0), (0, 0), (0, 0), (0, 32))).transpose(
            0, 2, 1, 3
        )
        np.testing.assert_array_equal(pm_unpack(q.array)[..., 96:], 0)
        np.testing.assert_array_equal(pm_unpack(k.array)[..., 96:], 0)
        relq = error(pm_unpack(q.array), expected[:, :h], 0.0001)
        relk = error(pm_unpack(k.array), expected[:, h:], 0.0001)
        relv = error(
            pm_unpack(v.array),
            compact[:, f:].reshape(b, t, h, 128).transpose(0, 2, 1, 3),
            0.005,
        )
        error(rs.array, rstd.reshape(n, 2 * h), 0.00001)
        gradients = [
            cast(rng.normal(0, 1, (b, h, t, 128)).astype(np.float32), "bf16")
            for _ in range(3)
        ]
        # Padded-lane gradients must be dropped, including deliberate nonzero values.
        grads = [Tile(pm_pack(a), "bf16") for a in gradients]
        actual = launch(
            "nq_ropenorm_bwd_pm", *grads, q, k, Tile(co, "bf16"), Tile(si, "bf16"), rs
        ).array
        out = np.concatenate(
            (pm_unpack(q.array)[..., :96], pm_unpack(k.array)[..., :96]), axis=1
        )
        rstd_actual = rs.array.reshape(b, t, 2 * h)
        g = np.concatenate((gradients[0][..., :96], gradients[1][..., :96]), axis=1)
        dot = cast(g * out, "bf16").sum(-1, dtype=np.float32)
        dz = cast(
            (g - out * (dot[..., None] / 96))
            * rstd_actual.transpose(0, 2, 1)[..., None],
            "bf16",
        ).transpose(0, 2, 1, 3)
        sw = np.concatenate((dz[..., 48:], dz[..., :48]), -1)
        # Inverse uses the opposite sine half, equivalent to -sin table.
        back = cast(
            cast(dz * co[None, :, None, :], "bf16")
            - cast(sw * si[None, :, None, :], "bf16"),
            "bf16",
        ).reshape(n, f)
        expectedg = np.concatenate(
            (back, gradients[2].transpose(0, 2, 1, 3).reshape(n, c)), 1
        )
        relg = error(actual, expectedg, 0.0001)
        results.append(
            dict(
                has_ve=has_ve,
                q_relative_l2=relq,
                k_relative_l2=relk,
                v_relative_l2=relv,
                compact_gradient_relative_l2=relg,
            )
        )
    # Exercise final four128-row tiles; the old NT//8 loop silently omitted these.
    dy = np.zeros((256, 2560), np.float32)
    dy[:, -512:] = cast(rng.normal(0, 1, (256, 512)).astype(np.float32), "bf16")
    for has_ve in [False, True]:
        g = dy.copy()
        if has_ve:
            g[:, 1536:] = cast(g[:, 1536:] * lam[0], "bf16")
        mx = np.maximum(np.abs(g).max(1, keepdims=True), 1e-30)
        gs = 240 / mx
        gsc = cast(g * gs, "bf16")
        expected = cast(
            fp8.quantize(gsc).astype(np.float64)
            @ wq.astype(np.float64)
            * (mx * sc[1] * 7 / 240),
            "bf16",
        )
        name = "nq_lin8ve_bwd" if has_ve else "nq_lin8_bwd"
        args = [Tile(dy, "bf16"), Tile(wb, "bf16"), Tile(sc)] + (
            [Tile(lam)] if has_ve else []
        )
        result = launch(name, *args).array
        assert np.linalg.norm(result) > 0
        results.append(
            dict(has_ve=has_ve, dgrad_tail_relative_l2=error(result, expected, 0.005))
        )
    return results


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
