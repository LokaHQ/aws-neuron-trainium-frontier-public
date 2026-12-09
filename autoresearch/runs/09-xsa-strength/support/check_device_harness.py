"""Exercise the full-shape check orchestration with disposable CPU stand-ins."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

from device_check import _xsa_check_device_rank0, _xsa_compare, _xsa_pack_pm, _xsa_reference, _xsa_unpack_pm
from render_candidate import render


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        assert grid == 2
        return self.fn


def main():
    """Test layout, actual wrapper, failure thresholds and no training RNG advance."""
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    source = render((root / "autoresearch/runs/06-norm-restore/train.py").read_text())
    with tempfile.TemporaryDirectory(prefix="frontier-xsa-device-harness-") as folder:
        path = Path(folder) / "train.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("_xsa_harness_cpu", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        def forward(y, v=None, alpha=None):
            logical = _xsa_unpack_pm(y)
            if v is not None:
                logical, *_ = _xsa_reference(logical, _xsa_unpack_pm(v), torch.zeros_like(logical),
                                             torch.ones(y.shape[1]) if alpha is None else alpha)
            return logical.permute(0, 2, 1, 3).contiguous().reshape(y.shape[0], y.shape[2], -1)

        def backward(g, y, v, alpha):
            dm = g.reshape(y.shape[0], y.shape[2], y.shape[1], y.shape[3]).permute(0, 2, 1, 3).contiguous()
            _, dy, dv, da = _xsa_reference(_xsa_unpack_pm(y), _xsa_unpack_pm(v), dm, alpha)
            return _xsa_pack_pm(dy.bfloat16()), _xsa_pack_pm(dv.bfloat16()), da.float()

        assert not module.PROJ8_PM and module.ATTN_PM and module.QKV_FP8 and module.QKV_ROPE_FUSED
        assert 'y = _GatedXsaMergePM.apply(y, v, torch.tanh(self.xsa_alpha))' in source
        assert 'return self.compiled_proj(y, self.c_proj.weight)' in source
        module.merge_fwd_pm = Kernel(forward)
        module.xsa_merge_fwd_pm = Kernel(forward)
        module.gated_xsa_merge_fwd_pm = Kernel(forward)
        module.gated_xsa_merge_bwd_pm = Kernel(backward)
        module.synchronize = lambda device: None
        # Unique-address PM test includes all 128 partitions and multiple heads/tiles.
        addresses = torch.arange(2 * 3 * 256 * 4).reshape(2, 3, 256, 4)
        packed = _xsa_pack_pm(addresses)
        assert torch.equal(addresses, _xsa_unpack_pm(packed))
        for b, h, token, d in ((0, 0, 0, 0), (1, 2, 129, 3), (1, 1, 255, 2)):
            physical = (token % 128) * (256 // 128) * 4 + (token // 128) * 4 + d
            assert packed[b, h].flatten()[physical] == addresses[b, h, token, d]
        report = {}
        rng = torch.random.get_rng_state().clone()
        _xsa_check_device_rank0(vars(module), torch.device("cpu"), 16, report)
        assert torch.equal(rng, torch.random.get_rng_state())
        assert len(report["cases"]) == 4
        for actual, reference in ((torch.ones(4), torch.zeros(4)), (torch.full((4,), float("nan")), torch.zeros(4))):
            try:
                _xsa_compare(actual, reference, 0.01, 0.01)
            except AssertionError:
                pass
            else:
                raise AssertionError("Parity gate accepted a corrupt result")
        assert source.index('run_xsa_device_parity(globals()') < source.index('    train_loader = make_stream_dataloader(')
        assert source.index('run_xsa_device_parity(globals()') > source.index('        install_compiled_islands(model)')
        evidence = {"status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                    "scope": "Full B16/H8/T1024/D128 CPU stand-ins test harness orchestration only; no FP8, NKI compiler or device validation.",
                    "checks": ["PM address/roundtrip", "four full-shape gate/norm cases", "actual custom wrapper gradients/tanh and unchanged BF16 projection dispatch",
                               "separate norm regimes", "corrupt/nonfinite results rejected", "global training RNG unchanged", "integration before first real optimizer boundary"],
                    "cases": report["cases"]}
        Path(__file__).with_name("device-harness-checks.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print("Full-shape XSA device-check harness CPU stand-ins: PASS")


if __name__ == "__main__":
    main()
