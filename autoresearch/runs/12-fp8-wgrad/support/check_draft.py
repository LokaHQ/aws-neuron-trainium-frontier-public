"""CPU instruction interpretation and wrapper checks; this is not NKI simulation."""

import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from render_candidate import render

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "prepare.py").is_file() and (parent / "autoresearch").is_dir())
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def encode(values):
    """Independent finite legacy E4M3 nearest/even encoding, including signed zero."""
    codes = np.arange(120)
    exponent, mantissa = codes // 8, codes % 8
    levels = np.where(exponent == 0, mantissa * 2.0 ** -9,
                      (1 + mantissa / 8) * 2.0 ** (exponent - 7))
    magnitude = np.minimum(np.abs(values), 240)
    upper = np.minimum(np.searchsorted(levels, magnitude), 119)
    lower = np.maximum(upper - 1, 0)
    low_distance, high_distance = magnitude - levels[lower], levels[upper] - magnitude
    choose_low = (low_distance < high_distance) | ((low_distance == high_distance) & (lower % 2 == 0))
    return (np.where(choose_low, lower, upper).astype(np.uint8) |
            (np.signbit(values).astype(np.uint8) * 128))


def decode(bits):
    """Decode raw bytes without a numerical dtype conversion or framework FP8 map."""
    bits = np.asarray(bits, dtype=np.uint8)
    magnitude = bits & 127
    assert np.all(magnitude < 120), 'Nonfinite legacy encoding'
    exponent, mantissa = magnitude // 8, magnitude % 8
    values = np.where(exponent == 0, mantissa * 2.0 ** -9,
                      (1 + mantissa / 8) * 2.0 ** (exponent.astype(np.int32) - 7))
    return np.copysign(values, np.where(bits & 128, -1, 1)).astype(np.float32)


def quantize(values):
    return decode(encode(values))


def cast(values, dtype):
    if dtype == 'fp8':
        return quantize(values)
    if dtype == 'bf16':
        return torch.from_numpy(np.asarray(values, dtype=np.float32).copy()).bfloat16().float().numpy()
    return np.asarray(values, dtype=np.float32)


class Tile:
    """Interpret logical indices and access patterns without emulating hardware."""
    def __init__(self, array, dtype='fp32', written=None):
        self.array, self.dtype, self.written = array, dtype, written
        self.shape = array.shape

    def __getitem__(self, key):
        return Tile(self.array[key], self.dtype,
                    None if self.written is None else self.written[key])

    def view(self, dtype):
        assert (self.dtype, dtype) in (
            ('bf16', 'uint16'), ('uint16', 'bf16'),
            ('fp8', 'uint8'), ('uint8', 'fp8'),
        )
        if (self.dtype, dtype) == ('bf16', 'uint16'):
            # The oracle stores BF16 values in a float32 NumPy array. Re-round
            # to BF16 before viewing the storage bits so sign extraction is
            # identical to the device tile.
            array = torch.from_numpy(np.asarray(self.array, dtype=np.float32).copy()).bfloat16().view(torch.uint16).numpy()
        elif (self.dtype, dtype) == ('uint16', 'bf16'):
            array = torch.from_numpy(np.asarray(self.array, dtype=np.uint16)).view(torch.bfloat16).float().numpy()
        else:
            array = encode(self.array) if dtype == 'uint8' else decode(self.array)
        return Tile(array, dtype, self.written)

    def ap(self, pattern, offset):
        shape = tuple(size for _, size in pattern)
        index = np.full(shape, offset, dtype=np.int64)
        for axis, (stride, size) in enumerate(pattern):
            axis_shape = [1] * len(pattern)
            axis_shape[axis] = size
            index += stride * np.arange(size).reshape(axis_shape)
        assert index.min() >= 0 and index.max() < self.array.size
        return Tile(self.array.reshape(-1)[index], self.dtype)


class Language:
    bfloat16, float32, float8_e4m3 = 'bf16', 'fp32', 'fp8'
    uint8, uint16 = 'uint8', 'uint16'
    bitwise_or = 'bitwise_or'
    shared_hbm, sbuf, psum, copy = 'hbm', 'sbuf', 'psum', 'copy'
    static_range = staticmethod(range)

    def __init__(self):
        self.pid = 0

    def ndarray(self, shape, dtype, buffer):
        if dtype == self.uint8:
            np_dtype = np.uint8
        elif dtype == self.uint16:
            np_dtype = np.uint16
        else:
            np_dtype = np.float32
        return Tile(np.zeros(shape, dtype=np_dtype) if buffer == 'hbm'
                    else np.full(shape, np.nan, dtype=np_dtype), dtype,
                    np.zeros(shape, dtype=np.int8) if buffer == 'hbm' else None)

    @staticmethod
    def right_shift(x, y, dtype=None):
        source = x.array if isinstance(x, Tile) else np.asarray(x)
        shifted = np.right_shift(source, y)
        output_dtype = dtype or (x.dtype if isinstance(x, Tile) else 'uint16')
        return Tile(np.asarray(shifted, dtype=np.uint8 if output_dtype == 'uint8' else np.uint16), output_dtype)

    @staticmethod
    def bitwise_and(x, y, dtype=None):
        left = x.array if isinstance(x, Tile) else np.asarray(x)
        right = y.array if isinstance(y, Tile) else np.asarray(y)
        value = np.bitwise_and(left, right)
        output_dtype = dtype or (x.dtype if isinstance(x, Tile) else y.dtype)
        np_dtype = np.uint8 if output_dtype == 'uint8' else np.uint16
        return Tile(np.asarray(value, dtype=np_dtype), output_dtype)

    def program_id(self, axis):
        assert axis == 0
        return self.pid

    def num_programs(self, axes):
        assert axes == 0
        return 2


class ISA:
    matmul_perf_mode = SimpleNamespace(double_row='double_row')

    @staticmethod
    def store(dst, values):
        dst.array[...] = cast(values, dst.dtype)
        if dst.written is not None:
            dst.written[...] += 1

    def dma_copy(self, dst, src):
        self.store(dst, src.array)

    def activation(self, dst, op, data, scale=1, bias=None):
        assert op == 'copy'
        self.store(dst, data.array * (scale.array if isinstance(scale, Tile) else scale) + (0.0 if bias is None else bias))

    def tensor_copy(self, dst, src):
        self.store(dst, src.array)

    def tensor_tensor(self, dst, data1, data2, op):
        assert op == 'bitwise_or'
        self.store(dst, np.bitwise_or(data1.array, data2.array))

    def nc_matmul(self, dst, stationary, moving, perf_mode, accumulate):
        assert stationary.dtype == moving.dtype == 'fp8' and perf_mode == 'double_row'
        assert stationary.shape[:2] == moving.shape[:2] == (128, 2)
        product = stationary.array.reshape(256, -1).T @ moving.array.reshape(256, -1)
        if accumulate:
            assert np.isfinite(dst.array).all(), 'Read before accumulator initialization'
            product += dst.array
        self.store(dst, product)


def kernel_oracle(draft):
    language = Language()
    namespace = dict(_NKI_AVAILABLE=True, nki=SimpleNamespace(jit=lambda fn: fn),
                     nl=language, nisa=ISA())
    exec(compile((draft / 'kernels.py').read_text(), str(draft / 'kernels.py'), 'exec'), namespace)

    def launch(name, *args):
        outputs = []
        for pid in range(2):
            language.pid = pid
            outputs.append(namespace[name](*args))
        assert np.all(outputs[0].written + outputs[1].written == 1), 'Missing/duplicate output ownership'
        return Tile(outputs[0].array + outputs[1].array, outputs[0].dtype)

    generator = torch.Generator().manual_seed(42)
    errors = []
    for case in ('random', 'zero', 'tiny', 'outlier'):
        arrays = [torch.randn(512, width, generator=generator).bfloat16() for width in (512, 512, 1024, 1024)]
        arrays[2].abs_()
        if case == 'zero':
            arrays = [torch.zeros_like(a) for a in arrays]
        elif case == 'tiny':
            arrays = [(a * 1e-15).bfloat16() for a in arrays]
        elif case == 'outlier':
            arrays[0][0, 0] = 100
            arrays[3][-1, -1] = -80
        x, dy, r, dh = arrays
        post = (r * r).contiguous()
        values = [x, dy, post, dh]
        multipliers = [240 / a.float().abs().amax().clamp_min(1e-12) for a in values]
        scales = torch.stack([*multipliers, 1 / (multipliers[3] * multipliers[0]),
                              1 / (multipliers[1] * multipliers[2])]).numpy()
        quantized = [launch('fp8_wgrad_quantize', Tile(a.float().numpy(), 'bf16'), Tile(scales), i)
                     for i, a in enumerate(values)]
        for i, actual in enumerate(quantized):
            expected = quantize(values[i].float().numpy() * scales[i])
            assert actual.dtype == 'uint8'
            np.testing.assert_array_equal(actual.array, encode(values[i].float().numpy() * scales[i]))
            np.testing.assert_array_equal(decode(actual.array), expected)
        for product, (left, right) in enumerate(((3, 0), (1, 2))):
            actual = launch('fp8_wgrad_matmul', quantized[left], quantized[right], Tile(scales), product).array
            expected = (decode(quantized[left].array).astype(np.float64).T @ decode(quantized[right].array).astype(np.float64)) * scales[4 + product]
            rounded = cast(expected, 'bf16')
            relative = np.linalg.norm((actual - rounded).astype(np.float64)) / max(np.linalg.norm(rounded.astype(np.float64)), 1e-30)
            assert relative <= 0.005 and np.isfinite(actual).all(), (case, product, relative)
            errors.append(dict(case=case, product=product, relative_l2_vs_quantized_fp64=float(relative)))
    # Reject unsupported token/feature tails instead of silently dropping work.
    for shape in ((255, 512), (256, 511)):
        try:
            namespace['fp8_wgrad_quantize'](Tile(np.zeros(shape), 'bf16'), Tile(np.ones(6)), 0)
        except AssertionError:
            pass
        else:
            raise AssertionError('Missing tail rejection')
    probes = np.linspace(-240, 240, 10001, dtype=np.float32)
    # OCP and legacy E4M3 share encodings through240; no >240 OCP range is used.
    torch_oracle = torch.from_numpy(probes).to(torch.float8_e4m3fn).float().numpy()
    np.testing.assert_array_equal(quantize(probes), torch_oracle)
    return namespace, launch, errors


class Kernel:
    def __init__(self, function):
        self.function = function

    def __getitem__(self, grid):
        assert grid == 2
        return self.function


def wrapper_check(source):
    """Exercise the actual custom autograd wrapper with CPU stand-ins for device I/O."""
    original = {key: getattr(source, key, None) for key in
                ('_COMPILED_FP8_PREP', '_COMPILED_FP8_BWD', 'mlp8_fwd', 'mlp8_bwd',
                 'fp8_wgrad_quantize', 'fp8_wgrad_matmul')}
    generator = torch.Generator().manual_seed(93)
    fixed_dx, fixed_dh = torch.randn(256, 512, generator=generator), torch.randn(256, 1024, generator=generator).bfloat16()
    saved = {}

    def forward(x, resid, w1, w2, scales):
        saved['r'] = torch.relu(x @ w1.T)
        return resid + (saved['r'] * saved['r']) @ w2.T, saved['r']

    def quant(data, scales, index):
        return torch.from_numpy(encode(data.float().numpy() * scales[index].item()))

    def matmul(left, right, scales, index):
        assert left.dtype == right.dtype == torch.uint8
        a, b = [torch.from_numpy(decode(v.numpy())).double() for v in (left, right)]
        return ((a.T @ b) * scales[4 + index].item()).bfloat16().float()

    source._COMPILED_FP8_PREP = source._fp8_mlp_prep
    source._COMPILED_FP8_BWD = source._fp8_mlp_bwd
    source.mlp8_fwd, source.mlp8_bwd = Kernel(forward), Kernel(lambda *args: (fixed_dx, fixed_dh))
    source.fp8_wgrad_quantize, source.fp8_wgrad_matmul = Kernel(quant), Kernel(matmul)
    try:
        values = [torch.randn(256, 512, generator=generator).bfloat16() for _ in range(2)]
        values += [torch.randn(1024, 512, generator=generator), torch.randn(512, 1024, generator=generator)]
        values = [a.requires_grad_() for a in values]
        upstream = torch.randn(256, 512, generator=generator).bfloat16()
        source._Fp8Mlp.apply(*values).backward(upstream)
        torch.testing.assert_close(values[0].grad.float(), fixed_dx.bfloat16().float(), rtol=0, atol=0)
        assert torch.equal(values[1].grad, upstream)
        post, scales = source._fp8_mlp_bwd(upstream, values[0].detach(), saved['r'].detach(), fixed_dh)
        operands = [values[0].detach(), upstream, post, fixed_dh]
        q = [quant(data, scales, i) for i, data in enumerate(operands)]
        assert torch.equal(values[2].grad, matmul(q[3], q[0], scales, 0))
        assert torch.equal(values[3].grad, matmul(q[1], q[2], scales, 1))
    finally:
        for key, value in original.items():
            setattr(source, key, value)


def main():
    torch.set_num_threads(2)
    draft = Path(__file__).resolve().parent
    finite_bits = np.concatenate([np.arange(120), np.arange(128, 248)]).astype(np.uint8)
    np.testing.assert_array_equal(encode(decode(finite_bits)), finite_bits)
    midpoint = np.array([0., -0., 2**-10, -(2**-10), 240., -240.], dtype=np.float32)
    np.testing.assert_array_equal(encode(midpoint), np.array([0, 128, 0, 128, 119, 247], dtype=np.uint8))
    _, _, errors = kernel_oracle(draft)
    architecture = load('_wgrad_architecture', ROOT / 'autoresearch/runs/11-architectural-gates/support/render_candidate.py')
    checked = []
    with tempfile.TemporaryDirectory(prefix='frontier-fp8-wgrad-') as directory:
        temporary = Path(directory)
        for parent in ('06-norm-restore', '15-prefix-prediction', '11-architectural-gates'):
            parent_path = ROOT / 'autoresearch/runs' / parent / 'train.py'
            # The running original12 already contains its current gate repair.
            # Check that exact source as a possible parent without applying a
            # second generator or changing the currently selected control.
            for gates in ((False,) if parent == '11-architectural-gates' else (False, True)):
                text = parent_path.read_text()
                if gates:
                    text = architecture.render(text)
                candidate = render(text)
                before, after = ast.parse(text), ast.parse(candidate)
                unchanged = ('mlp8_fwd', 'mlp8_bwd', 'GPT', 'AnvilAdamW')
                for name in unchanged:
                    a = next(node for node in ast.walk(before) if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
                    b = next(node for node in ast.walk(after) if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
                    assert ast.dump(a) == ast.dump(b), name
                if parent == '11-architectural-gates':
                    for name in ('_GatedMixNorm', 'architectural_skip_gates',
                                 '_architectural_adamw_multi', 'run_architectural_device_parity'):
                        a = next(node for node in ast.walk(before) if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
                        b = next(node for node in ast.walk(after) if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
                        assert ast.dump(a) == ast.dump(b), name
                    assert candidate.index('        run_fp8_wgrad_device_parity(globals()') < candidate.index('        run_architectural_device_parity(globals()') < candidate.index('    train_loader = make_stream_dataloader(')
                candidate_path = temporary / 'train.py'
                candidate_path.write_text(candidate)
                source = load('_wgrad_candidate', candidate_path)
                wrapper_check(source)
                (temporary / 'inference.py').write_bytes(parent_path.with_name('inference.py').read_bytes())
                adapter = load('_wgrad_adapter', ROOT / 'autoresearch/runs/00-baseline/support/check_phase2.py')
                adapter.TRAIN_PATH, adapter.INFERENCE_PATH = candidate_path, temporary / 'inference.py'
                adapter.main()
                checked.append(dict(parent=parent, architectural_gate_draft=gates,
                                    parent_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                    rendered_sha256=hashlib.sha256(candidate.encode()).hexdigest()))
    result = dict(status='passed', verified_at_utc=datetime.now(timezone.utc).isoformat(), parents=checked,
                  numerical_checks=errors,
                  checks=['Actual kernel instruction interpretation: packed token address mapping, disjoint LNC2 output coverage, scale broadcast, quantization, accumulation, BF16 rounding',
                          'Random/zero/tiny/outlier results versus independent quantized FP64 products within0.5% relativeL2',
                          'Legacy <=240 quantization versus independent Torch OCP shared-range oracle; tail rejection',
                          'Actual autograd wrapper with CPU device-I/O stand-ins: unchanged dx/residual gradients, exact declared wgrad products',
                          'AST-identical forward/dgrad/model/optimizer; selected-parent inference unchanged; CPU checkpoint/causal/batch/stateless checks'],
                  limitations='NumPy instruction interpretation and CPU stand-ins only, NOT NKI simulation. Device compilation, quantization behavior, full-shape numerical/gradient agreement, rank hashes, peak memory, speed and quality unmeasured. Actual byte-view aliasing/native handoff remains unmeasured; original13 waits original12 handoff/selection. The exact current12 compatibility check does not select it as parent.')
    (draft / 'local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('FP8 weight-gradient draft CPU checks: PASS')


if __name__ == '__main__':
    main()
