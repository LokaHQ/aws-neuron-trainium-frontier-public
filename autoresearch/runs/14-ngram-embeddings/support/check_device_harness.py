"""Full-shape CPU orchestration/rounding stand-ins; not native NKI validation."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch

import device_check
from render_candidate import render


class Kernel:
    """Retain the selected kernel's explicit LNC2 indexing in CPU stand-ins."""

    def __init__(self, function):
        self.function = function

    def __getitem__(self, grid):
        assert grid == 2
        return self.function


def main():
    """Use disposable CPU tensors; test full shapes, references, receipts and guards."""
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    results = []
    with tempfile.TemporaryDirectory(prefix="frontier-ngram-harness-") as folder:
        for parent in ("06-norm-restore", "13-narrow-qk"):
            source = render(
                (root / "autoresearch/runs" / parent / "train.py").read_text()
            )
            position = source.index("        run_ngram_device_parity(globals()")
            assert (
                source.index("install_compiled_islands(model)")
                < position
                < source.index("    train_loader = make_stream_dataloader(")
            )
            assert (
                "self.bigram is None\n                and self.smear is not None"
                in source
            )
            assert "e = e + self.ngram(idx).to(e.dtype)" in source
            path = Path(folder) / "train.py"
            path.write_text(source)
            spec = importlib.util.spec_from_file_location(
                "_ngram_harness_" + parent.replace("-", "_"), path
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            module._NKI_AVAILABLE = True
            module.COMPUTE_DTYPE = torch.bfloat16
            module._COMPILED_EMB8_SCALE = module._emb8_scale
            module.synchronize = lambda device: None

            def embedding_backward(indices, gradient, scales, vocab):
                assert (
                    indices.shape == (32768,)
                    and gradient.shape == (32768, 128)
                    and vocab == 8192
                )
                expected = torch.stack(
                    (
                        240 / gradient.float().abs().max().clamp_min(1e-30),
                        gradient.float().abs().max().clamp_min(1e-30) / 240,
                    )
                )
                torch.testing.assert_close(scales, expected, rtol=0, atol=0)
                # Independent kernel stand-in uses torch index_add in FP32, reference FP64.
                quant = (gradient.float() * scales[0]).clamp(-240, 240).to(
                    torch.float8_e4m3fn
                ).float() * scales[1]
                out = torch.zeros(vocab, 128)
                out.index_add_(0, indices.long(), quant)
                return out

            def smear_forward(e, gate, t, return_x):
                assert e.shape == (16384, 1024) and t == 1024 and not return_x
                rstd = (
                    e.float().square().mean(-1, keepdim=True)
                    + torch.finfo(torch.float32).eps
                ).rsqrt()
                normalized = (e.float() * rstd).bfloat16().reshape(16, 1024, 1024)
                prev = torch.cat(
                    (torch.zeros_like(normalized[:, :1]), normalized[:, :-1]), 1
                )
                g = gate.sigmoid()[None, None, :]
                out = (
                    ((1 - g) * normalized.float() + g * prev.float())
                    .bfloat16()
                    .reshape_as(e)
                )
                return out, rstd

            def smear_backward(go, e, rstd, gate, t):
                assert go.shape == e.shape == (16384, 1024) and t == 1024
                x = (e.float() * rstd).bfloat16().reshape(16, 1024, 1024)
                gradient = go.float().reshape_as(x)
                g = gate.sigmoid()[None, None, :]
                next_grad = torch.cat(
                    (gradient[:, 1:], torch.zeros_like(gradient[:, :1])), 1
                )
                dn = ((1 - g) * gradient + g * next_grad).reshape_as(e)
                dot = (dn * e.float()).mean(-1, keepdim=True)
                de = (rstd * (dn - e.float() * rstd.square() * dot)).bfloat16()
                previous = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), 1)
                dg = (
                    ((previous.float() - x.float()) * gradient).sum((0, 1))
                    * gate.sigmoid()
                    * (1 - gate.sigmoid())
                )
                return de, dg

            module.embedding_bwd8 = Kernel(embedding_backward)
            module.norm_smear_fwd = Kernel(smear_forward)
            module.norm_smear_bwd = Kernel(smear_backward)
            rng = torch.random.get_rng_state().clone()
            report = {}
            with patch.object(
                torch, "compile", side_effect=lambda function, **kwargs: function
            ):
                device_check._ng_check_device_rank0(
                    vars(module), torch.device("cpu"), 16, report
                )
            assert torch.equal(rng, torch.random.get_rng_state())
            assert len(report["cases"]) == 3
            results.append(dict(parent=parent, cases=report["cases"]))
        for corrupt in (torch.ones(2, 2), torch.full((2, 2), float("nan"))):
            try:
                device_check._ng_compare(corrupt, torch.zeros(2, 2), 0.01, 0.01)
            except AssertionError:
                pass
            else:
                raise AssertionError("Corruption guard accepted changed output")
        # Exercise the actual receipt/MAX status function using a Neuron descriptor and CPU flag tensors.
        from types import SimpleNamespace

        real_tensor = torch.tensor

        def status_tensor(*args, **kwargs):
            kwargs.pop("device", None)
            return real_tensor(*args, **kwargs)

        device = SimpleNamespace(type="neuron")
        receipts = Path(folder) / "receipts"
        ns = dict(synchronize=lambda device: None)
        with (
            patch.object(
                device_check,
                "_ng_check_device_rank0",
                side_effect=lambda *args: args[-1].update(cases=[]),
            ),
            patch.object(torch, "tensor", side_effect=status_tensor),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "all_reduce") as reduce,
        ):
            device_check.run_ngram_device_parity(ns, device, 16, receipts, 0)
            original = (receipts / "ngram-device-parity.json").read_bytes()
            assert (
                json.loads(original)["status"] == "passed"
                and reduce.call_args.kwargs["op"] == torch.distributed.ReduceOp.MAX
            )
            try:
                device_check.run_ngram_device_parity(ns, device, 16, receipts, 0)
            except RuntimeError:
                pass
            else:
                raise AssertionError(
                    "Repeated fixture should reject overwritten original"
                )
            assert (receipts / "ngram-device-parity.json").read_bytes() == original
            assert (
                json.loads(
                    (receipts / "ngram-device-parity-repeat-failed.json").read_text()
                )["status"]
                == "failed"
            )
            with patch.object(
                device_check,
                "_ng_check_device_rank0",
                side_effect=AssertionError("Injected failure"),
            ):
                try:
                    device_check.run_ngram_device_parity(
                        ns, device, 16, Path(folder) / "failure", 0
                    )
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Failure flag should abort training")
            assert (
                json.loads(
                    (Path(folder) / "failure/ngram-device-parity.json").read_text()
                )["status"]
                == "failed"
            )
    result = dict(
        status="passed",
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        results=results,
        checks=[
            "Full B16/T1024/1024-wide projection and32768-token8192x128 dense embedding wrapper shapes",
            "Independent original-ID hashes/FP64 quantized and unquantized collision sums/BF16 projection derivatives",
            "Actual _EmbeddingNki and _NormSmear custom autograd wrappers with numerical CPU kernel stand-ins",
            "Zero-table live table gradients/zero projection-scale gradients; repeated collision channels and boundaries",
            "RNG/integration ordering/corruption guards/exclusive original-repeat-failed JSON/all-rank MAX failure protocol",
        ],
        limitations="CPU orchestration/numerical stand-ins only; not NKI simulation, native hash/projection/embedding/norm-smear validation, device gradient/rank agreement, peak memory, speed or quality. No16 registration/launch.",
    )
    Path(__file__).with_name("device-harness-checks.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print("Dense ngram full-shape CPU harness: PASS")


if __name__ == "__main__":
    main()
