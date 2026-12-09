"""Test full-shape prefix gate with bounded CPU stand-ins, never native devices."""

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import device_check
from check_draft import load
from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]


class Kernel:
    """CPU launch stand-in that preserves explicit LNC2 indexing."""

    def __init__(self, function):
        self.function = function

    def __getitem__(self, grid):
        assert grid == 2
        return self.function


def kernels():
    """Independent FP32 loss/backward math, chunked to bound host working memory."""

    def forward(logits, targets, auxiliary, valid, weight, cap, mode):
        assert logits.shape == (16384, 32768) and mode == "tanh"
        loss, lse = [], []
        for begin in range(0, logits.shape[0], 128):
            end = begin + 128
            capped = cap * torch.tanh(logits[begin:end].float() / cap)
            logp = F.log_softmax(capped, dim=-1)
            primary = -logp.gather(1, targets[begin:end, None].long()).reshape(-1)
            aux = -logp.gather(1, auxiliary[begin:end, None].long()).reshape(-1)
            loss.append(primary + weight * valid[begin:end] * aux)
            lse.append(capped.logsumexp(-1))
        return torch.cat(loss)[:, None], torch.cat(lse)[:, None]

    def backward(logits, targets, auxiliary, valid, weight, lse, scale, cap):
        result = torch.empty_like(logits)
        for begin in range(0, logits.shape[0], 128):
            end = begin + 128
            t = torch.tanh(logits[begin:end].float() / cap)
            p = torch.exp(cap * t - lse[begin:end])
            gradient = p * (1 + weight * valid[begin:end, None])
            gradient.scatter_add_(
                1, targets[begin:end, None].long(), -torch.ones(128, 1)
            )
            gradient.scatter_add_(
                1,
                auxiliary[begin:end, None].long(),
                (-weight * valid[begin:end, None]).expand(128, 1),
            )
            result[begin:end] = (gradient * (1 - t.square()) * scale).bfloat16()
        return result

    return forward, backward


def main():
    """Validate full shapes, actual wrapper, CPU references, RNG and failure status."""
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT))
    results = []
    with tempfile.TemporaryDirectory(prefix="frontier-prefix-harness-") as directory:
        folder = Path(directory)
        # Both candidate parents share the unchanged CE/head; audit both integrations,
        # execute the expensive full-shape CPU stand-in once.
        for parent in ["06-norm-restore", "14-ngram-embeddings"]:
            candidate = render(
                (ROOT / "autoresearch/runs" / parent / "train.py").read_text()
            )
            position = candidate.index("        run_prefix_device_parity(globals()")
            assert (
                candidate.index("install_compiled_islands(model)")
                < position
                < candidate.index("    train_loader = make_stream_dataloader(")
            )
            assert candidate.index("prefix_digest = hashlib.sha256") < position
            assert (
                "prefix_objective(logits.view(-1, logits.size(-1)), targets.reshape(-1)"
                in candidate
            )
            if parent.startswith("16"):
                assert (
                    candidate.index("        run_ngram_device_parity(globals()")
                    < position
                )
            results.append(dict(parent=parent, integration="passed"))
            if parent.startswith("16"):
                continue
            path = folder / "train.py"
            path.write_text(candidate)
            ns = vars(load("_prefix_fullshape_harness", path))
            ns["_NKI_AVAILABLE"] = True
            ns["synchronize"] = lambda _: None
            forward, backward = kernels()

            def auxiliary_forward(z, a, valid, weight, primary_loss, lse, cap):
                rows = torch.arange(z.shape[0])
                capped = cap * torch.tanh(z[rows, a.long()].float() / cap)
                auxiliary = (lse.reshape(-1) - capped) * valid * weight.reshape(())
                return primary_loss + auxiliary[:, None]

            ns["softcap_prefix_aux_fwd"] = Kernel(auxiliary_forward)
            ns["softcap_prefix_ce_bwd"] = Kernel(backward)
            ns["softcap_ce_fwd"] = Kernel(
                lambda z, y, cap, mode, chunk=4096: forward(
                    z, y, y, torch.zeros_like(y).float(), torch.tensor([0.0]), cap, mode
                )
            )
            ns["softcap_ce_bwd"] = Kernel(
                lambda z, y, lse, g, cap: backward(
                    z,
                    y,
                    y,
                    torch.zeros_like(y).float(),
                    torch.tensor([0.0]),
                    lse,
                    g,
                    cap,
                )
            )
            table = torch.arange(32768).int() // 2
            table[::5] = -1

            def head(x, weight):
                assert x.shape == (16, 1024, 1024) and weight.shape == (32768, 1024)
                assert (
                    torch.count_nonzero(x[..., 8:]) == 0
                    and torch.count_nonzero(weight[:, 8:]) == 0
                )
                # CPU only: the mathematically sparse fixture avoids a huge dense
                # GEMM; native fixture always invokes the real full-shape compiled head.
                return F.linear(ns["norm"](x)[..., :8], weight[:, :8].to(x.dtype))

            model = SimpleNamespace(
                prefix_table=table, compiled_head=head, zero_grad=lambda **_: None
            )
            rng = torch.random.get_rng_state().clone()
            report = {}
            device_check._prefix_check_device_rank0(
                ns, torch.device("cpu"), 16, model, report
            )
            assert (
                torch.equal(rng, torch.random.get_rng_state())
                and len(report["cases"]) == 7
            )
            results[0]["cases"] = report["cases"]
            # Corruption, shape and nonfinite guards are independent of stand-in math.
            for actual, expected in [
                (torch.ones(3), torch.zeros(3)),
                (torch.ones(2), torch.ones(3)),
                (torch.tensor([float("nan")]), torch.ones(1)),
            ]:
                try:
                    check = device_check._PrefixErrors(0.006, 0.012)
                    check.add(actual, expected)
                    check.finish()
                except AssertionError:
                    pass
                else:
                    raise AssertionError("Corrupted fixture accepted")
            device = SimpleNamespace(type="neuron")
            messages = []

            def fake_tensor(data, **_):
                return torch.as_tensor(data, dtype=torch.int32)

            def fake_reduce(flag, op):
                messages.append((flag.clone(), op))

            with (
                patch.object(device_check.torch, "tensor", side_effect=fake_tensor),
                patch.object(
                    device_check.torch.distributed, "is_initialized", return_value=True
                ),
                patch.object(
                    device_check.torch.distributed,
                    "all_reduce",
                    side_effect=fake_reduce,
                ),
                patch.object(
                    device_check,
                    "_prefix_check_device_rank0",
                    side_effect=lambda *args: args[-1].update(cases=["stand-in"]),
                ),
            ):
                device_check.run_prefix_device_parity(
                    ns, device, 16, model, folder / "receipts", 0
                )
                original = (folder / "receipts/prefix-device-parity.json").read_bytes()
                try:
                    device_check.run_prefix_device_parity(
                        ns, device, 16, model, folder / "receipts", 0
                    )
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Repeated original was overwritten")
                assert (
                    original
                    == (folder / "receipts/prefix-device-parity.json").read_bytes()
                )
                device_check.run_prefix_device_parity(
                    ns, device, 16, model, folder / "other-rank", 1
                )
                assert not (folder / "other-rank").exists()
            with (
                patch.object(device_check.torch, "tensor", side_effect=fake_tensor),
                patch.object(
                    device_check.torch.distributed, "is_initialized", return_value=True
                ),
                patch.object(
                    device_check.torch.distributed,
                    "all_reduce",
                    side_effect=fake_reduce,
                ),
                patch.object(
                    device_check,
                    "_prefix_check_device_rank0",
                    side_effect=AssertionError("Injected failure"),
                ),
            ):
                try:
                    device_check.run_prefix_device_parity(
                        ns, device, 16, model, folder / "failed", 0
                    )
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Failure did not abort")
            assert [int(x[0]) for x, _ in messages] == [0, 1, 0, 1]
            assert all(op == torch.distributed.ReduceOp.MAX for _, op in messages)
    result = dict(
        status="passed-CPU-harness-only",
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        results=results,
        checks=[
            "N16384/V32768/C1024 full-shape CPU orchestration and FP64 chunked loss/gradient references; mapped/missing/duplicate/saturated/zero/weight0-.25 cases",
            "Actual custom autograd wrapper and saved-coefficient mutation; CPU sparse head stand-in with original RMS normalization and exact repeated composition",
            "Both-parent embedded source/dispatch/order/RNG checks; corruption/nonfinite/shape guards; exclusive original/repeat-failed JSON; all-rank MAX status",
        ],
        limitations="CPU numerical/orchestration stand-ins only; not native fullshape NKI/compiled-head/device gradient/rank agreement/peakmemory/speed/quality. No canonical registration/launch.",
    )
    Path(__file__).with_name("device-harness-checks.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print("Prefix full-shape CPU harness: PASS")


if __name__ == "__main__":
    main()
