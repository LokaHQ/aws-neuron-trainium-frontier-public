"""Test exclusive receipts and MAX failure propagation using disposable CPU state."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import device_check


def main():
    device = SimpleNamespace(type="neuron")
    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") is device:
            kwargs["device"] = "cpu"
        return tensor(*args, **kwargs)

    def passed(*args):
        args[-1]["cases"] = [{"name": "disposable-control"}]

    def failed(*args):
        raise ValueError("Deliberate fixture failure")

    calls = []

    def maximum(flag, op):
        assert op is torch.distributed.ReduceOp.MAX
        calls.append(int(flag[0]))

    ns = dict(synchronize=lambda dev: None)
    with tempfile.TemporaryDirectory(prefix="ag-receipt-protocol-") as folder:
        common = (
            patch.object(torch, "tensor", cpu_tensor),
            patch.object(torch.distributed, "is_initialized", lambda: True),
            patch.object(torch.distributed, "all_reduce", maximum),
        )
        with common[0], common[1], common[2]:
            with patch.object(device_check, "_ag_check_rank0", passed):
                device_check.run_architectural_device_parity(ns, device, 16, folder, 0)
            path = Path(folder) / "architectural-device-parity.json"
            original = path.read_bytes()
            assert json.loads(original)["status"] == "passed"
            try:
                device_check.run_architectural_device_parity(ns, device, 16, folder, 0)
            except RuntimeError:
                pass
            else:
                raise AssertionError(
                    "Repeated fixture should fail without overwriting original"
                )
            assert path.read_bytes() == original
            assert (
                json.loads(
                    path.with_name(
                        "architectural-device-parity-repeat-failed.json"
                    ).read_text()
                )["status"]
                == "failed"
            )
            fresh = Path(folder) / "failed"
            with patch.object(device_check, "_ag_check_rank0", failed):
                try:
                    device_check.run_architectural_device_parity(
                        ns, device, 16, fresh, 0
                    )
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Failure status did not abort")
            assert json.loads((fresh / path.name).read_text())["status"] == "failed"
    assert calls == [0, 1, 1]
    report = dict(
        status="passed",
        MAX_status_values=calls,
        original_receipt_preserved=True,
        limitation="Disposable CPU mocked collectives, not native64-rank execution",
    )
    Path(__file__).with_name("status-protocol-checks.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("Architectural startup receipt/status protocol CPU check: PASS")


if __name__ == "__main__":
    main()
