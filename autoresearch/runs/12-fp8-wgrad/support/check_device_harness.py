"""CPU stand-ins for full-shape fixture orchestration; not device validation."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import device_check
from device_check import _wgrad_check_device_rank0, _wgrad_compare
from render_candidate import render


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        assert grid == 2
        return self.fn


def main():
    """Check actual wrapper wiring, full shapes, corruption rejection and RNG."""
    torch.set_num_threads(2)
    root = next(parent for parent in Path(__file__).resolve().parents if (parent / "prepare.py").is_file() and (parent / "autoresearch").is_dir())
    sys.path.insert(0, str(root))
    source = render((root / 'autoresearch/runs/06-norm-restore/train.py').read_text())
    assert source.index('install_compiled_islands(model)') < source.index('        run_fp8_wgrad_device_parity(globals()') < source.index('    train_loader = make_stream_dataloader(')
    with tempfile.TemporaryDirectory(prefix='frontier-wgrad-device-harness-') as folder:
        path = Path(folder) / 'train.py'
        path.write_text(source)
        spec = importlib.util.spec_from_file_location('_wgrad_harness_cpu', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module._NKI_AVAILABLE = True
        module._COMPILED_FP8_PREP = module._fp8_mlp_prep
        module._COMPILED_FP8_BWD = module._fp8_mlp_bwd
        module.synchronize = lambda device: None

        def forward(x, resid, w1b, w2b, scales):
            assert x.shape == (16384, 1024) and w1b.shape == (3072, 1024) and w2b.shape == (1024, 3072)
            return (x + resid).bfloat16(), x.abs().repeat(1, 3)

        def backward(g, r, w1b, w2b, scales):
            return g.clone(), (g.repeat(1, 3) * r).bfloat16()

        def quantize(value, scales, index):
            return (value.float() * scales[index]).clamp(-240, 240).to(torch.float8_e4m3fn).view(torch.uint8)

        def matmul(left, right, scales, index):
            assert left.dtype == right.dtype == torch.uint8
            left, right = [device_check._wgrad_decode_bytes(v) for v in (left, right)]
            return ((left.float().double().T @ right.float().double()) * scales[4 + index].double()).bfloat16().float()

        module.mlp8_fwd, module.mlp8_bwd = Kernel(forward), Kernel(backward)
        module.fp8_wgrad_quantize, module.fp8_wgrad_matmul = Kernel(quantize), Kernel(matmul)
        original_quantizer = module.fp8_wgrad_quantize
        def corrupt_zero(value, scales, index):
            encoded = quantize(value, scales, index)
            return torch.where(encoded == 128, torch.zeros_like(encoded), encoded)
        module.fp8_wgrad_quantize = Kernel(corrupt_zero)
        failure_report = {}
        try:
            _wgrad_check_device_rank0(vars(module), torch.device('cpu'), 16, failure_report)
        except AssertionError as exc:
            assert str(exc) == "Legacy byte transport changed encoding"
        else:
            raise AssertionError("Signed-zero corruption passed exact encoding gate")
        assert failure_report["byte_mismatch"]["pairs"] == [
            {"expected": 128, "actual": 0, "count": 69905}]
        assert failure_report["byte_mismatch"]["input_signbits_preserved"]
        module.fp8_wgrad_quantize = original_quantizer
        rng_before = torch.random.get_rng_state().clone()
        report = {}
        _wgrad_check_device_rank0(vars(module), torch.device('cpu'), 16, report)
        assert torch.equal(rng_before, torch.random.get_rng_state())
        for corrupted in (torch.full((2, 2), float('nan')), torch.ones(2, 2)):
            try:
                _wgrad_compare(corrupted, torch.zeros(2, 2), 0.005, 0.012)
            except AssertionError:
                pass
            else:
                raise AssertionError('Corruption passed fixture thresholds')
        # Exercise receipt exclusivity and collective failure propagation on CPU.
        native_tensor = torch.tensor
        def status_tensor(*args, **kwargs):
            kwargs.pop('device', None)
            return native_tensor(*args, **kwargs)
        collective = []
        with tempfile.TemporaryDirectory(prefix='frontier-wgrad-status-') as outputs:
            with patch.object(device_check, '_wgrad_check_device_rank0', lambda *args: None), \
                 patch.object(torch, 'tensor', status_tensor), \
                 patch.object(torch.distributed, 'is_available', return_value=True), \
                 patch.object(torch.distributed, 'is_initialized', return_value=True), \
                 patch.object(torch.distributed, 'all_reduce', lambda status, op: collective.append((int(status[0]), op))):
                fake_device = SimpleNamespace(type='neuron')
                device_check.run_fp8_wgrad_device_parity(vars(module), fake_device, 16, outputs, 0)
                receipt = Path(outputs) / 'fp8-wgrad-device-parity.json'
                original_receipt = receipt.read_bytes()
                try:
                    device_check.run_fp8_wgrad_device_parity(vars(module), fake_device, 16, outputs, 0)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('Repeated device receipt did not fail')
                assert receipt.read_bytes() == original_receipt
                assert (Path(outputs) / 'fp8-wgrad-device-parity-repeat-failed.json').exists()
                assert collective == [(0, torch.distributed.ReduceOp.MAX), (1, torch.distributed.ReduceOp.MAX)]
        result = {'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
                  'checks': ['Full N16384/C1024/H3072 CPU stand-ins; actual rendered _Fp8Mlp wrapper',
                             'Native handoff orchestration retains uint8 storage bytes, independent legacy decode, no device recast',
                             'Quantized/unquantized references and zero/random/structured cases',
                             'NaN/nonzero-zero-reference corruption rejection; global CPU RNG preserved',
                             'Startup call after compiled islands and before loader/first optimizer step',
                             'CPU status protocol: MAX failure propagation and immutable original receipt on repeat'],
                  'errors': report, 'limitations': 'CPU stand-ins only; no NKI/FP8 device compilation, native framework format mapping, gradients or rank agreement measured'}
        Path(__file__).with_name('device-harness-checks.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result))


if __name__ == '__main__':
    main()
