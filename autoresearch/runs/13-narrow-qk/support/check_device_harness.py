"""CPU stand-ins check full-shape device gate orchestration, never native device parity."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import device_check as gate
from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        assert grid == 2
        return self.fn


def load(path):
    spec = importlib.util.spec_from_file_location("_narrow_qk_harness", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def inert_dispatch_check(module):
    """Execute the actual Neuron branch using shape-faithful inert I/O stubs."""
    config = module.GPTConfig(
        sequence_len=1024,
        vocab_size=128,
        n_layer=9,
        n_head=8,
        n_embd=1024,
        value_embeds=1,
        xsa_last_n=3,
    )
    with torch.random.fork_rng(devices=[]):
        attention = module.CausalSelfAttention(config, 8)
    attention.use_nki_merge = True
    attention.use_fp8_qkv = True
    attention.rope_tables = (None, None)
    events = []
    value = torch.zeros((1, 8, 1024, 128))
    saved = {
        name: getattr(module, name, None)
        for name in (
            "_COMPILED_NQ_PACK",
            "_NarrowQkvRopePM",
            "_FastAttentionPM",
            "_XsaMergePM",
        )
    }

    def pack(qk, v):
        assert qk.shape == (1536, 1024) and v.shape == (1024, 1024)
        events.append("independent_weight_pack")
        return None

    def qkv(*args):
        events.append("narrow_pm_qkv")
        return value, value, value

    def attend(*args):
        events.append("parent_pm_attention")
        return value

    def merge(*args):
        events.append("parent_pm_xsa_merge")
        return torch.zeros((1, 1024, 1024))

    def project(y, w):
        events.append("parent_bf16_projection")
        return y

    module._COMPILED_NQ_PACK = pack
    module._NarrowQkvRopePM = SimpleNamespace(apply=qkv)
    module._FastAttentionPM = SimpleNamespace(apply=attend)
    module._XsaMergePM = SimpleNamespace(apply=merge)
    attention.compiled_proj = project
    x = SimpleNamespace(
        shape=(1, 1024, 1024),
        device=SimpleNamespace(type="neuron"),
        reshape=lambda *args: None,
    )
    try:
        assert attention.eager_forward(x, None, None).shape == (1, 1024, 1024)
        assert events == [
            "independent_weight_pack",
            "narrow_pm_qkv",
            "parent_pm_attention",
            "parent_pm_xsa_merge",
            "parent_bf16_projection",
        ]
        module.PROJ8_PM = True
        try:
            attention.eager_forward(x, None, None)
        except AssertionError:
            pass
        else:
            raise AssertionError("Unselected dispatch accepted")
    finally:
        module.PROJ8_PM = False
        for name, value in saved.items():
            setattr(module, name, value)


def install_standins(module):
    """Independent full-shape CPU numerical equations replace native I/O only."""
    module._COMPILED_LIN8_PREP = module._fp8_lin_prep
    module._COMPILED_LIN8_BWD = module._fp8_lin_bwd
    module._COMPILED_NQ_PACK = module._nq_pack_weights
    module._COMPILED_NQ_VE_WGRAD = module._nq_ve_qkv_wgrad
    module.synchronize = lambda device: None

    def forward(x, wb, scales, cos, sin, ve, lam):
        q, k, v, rs = gate._nq_projection_reference(x, wb, scales, cos, sin, ve, lam)
        return gate._nq_pack_pm(q), gate._nq_pack_pm(k), gate._nq_pack_pm(v), rs.float()

    def compact(dq, dk, dv, q, k, cos, sin, rs):
        return gate._nq_compact_gradient_reference(
            [gate._nq_unpack_pm(a) for a in (dq, dk, dv)],
            gate._nq_unpack_pm(q),
            gate._nq_unpack_pm(k),
            rs,
            cos,
            sin,
        )

    def dgrad(g, wb, scales, lam=None):
        grad = g.clone()
        if lam is not None:
            grad[:, 1536:] = (grad[:, 1536:].float() * lam[0]).bfloat16()
        maximum = grad.float().abs().amax(1, keepdim=True).clamp_min(1e-30)
        scaled = (grad.float() * (240 / maximum)).bfloat16()
        return (
            (
                gate._nq_quantize_shared_range(scaled.float())
                @ gate._nq_quantize_shared_range(wb.float() * scales[0])
            )
            * (maximum.double() * scales[1].double() * 7 / 240)
        ).bfloat16()

    module.nq_lin8rope_fwd_pm = Kernel(forward)
    module.nq_ropenorm_bwd_pm = Kernel(compact)
    module.nq_lin8_bwd = Kernel(dgrad)
    module.nq_lin8ve_bwd = Kernel(dgrad)

    def attention(q, k, v, scale):
        values = [gate._nq_unpack_pm(a).double() for a in (q, k, v)]
        output = torch.nn.functional.scaled_dot_product_attention(
            *values, is_causal=True, scale=scale
        )
        return gate._nq_pack_pm(output.bfloat16())

    def merge(y, v):
        yl, vl = gate._nq_unpack_pm(y), gate._nq_unpack_pm(v)
        coefficient = (yl.double() * vl.double()).sum(
            -1, keepdim=True
        ) / vl.double().square().sum(-1, keepdim=True).clamp_min(1e-24)
        return (
            (yl.double() - coefficient * vl.double())
            .bfloat16()
            .transpose(1, 2)
            .reshape(16, 1024, 1024)
        )

    module._FastAttentionPM = SimpleNamespace(apply=attention)
    module._XsaMergePM = SimpleNamespace(apply=merge)

    def selected(a, x, cos, sin, ve):
        weight = module._COMPILED_NQ_PACK(a.c_qk.weight, a.c_v.weight)
        q, k, v = module._NarrowQkvRopePM.apply(
            x.reshape(16384, 1024),
            weight,
            ve.reshape(16384, 1024),
            a.ve_lambdas,
            cos,
            sin,
        )
        y = module._FastAttentionPM.apply(q, k, v, module.QK_SOFTMAX_GAIN / (96**0.5))
        return a.compiled_proj(module._XsaMergePM.apply(y, v), a.c_proj.weight)

    module._nq_dispatch_for_cpu_harness = selected


def main():
    torch.set_num_threads(2)
    parents = []
    with tempfile.TemporaryDirectory(
        prefix="frontier-narrow-qk-device-harness-"
    ) as folder:
        path = Path(folder) / "train.py"
        for parent in ("06-norm-restore", "14-fp8-wgrad-internal"):
            candidate = render(
                (ROOT / "autoresearch/runs" / parent / "train.py").read_text()
            )
            assert (
                candidate.index("install_compiled_islands(model)")
                < candidate.index("        run_narrow_qk_device_parity(globals()")
                < candidate.index("    train_loader = make_stream_dataloader(")
            )
            path.write_text(candidate)
            module = load(path)
            inert_dispatch_check(module)
            parents.append(parent)
        install_standins(module)
        before = torch.random.get_rng_state().clone()
        report = {}
        gate._nq_check_device_rank0(vars(module), torch.device("cpu"), 16, report)
        assert torch.equal(before, torch.random.get_rng_state())
        for corrupt in (torch.ones((2, 2)), torch.full((2, 2), float("nan"))):
            try:
                gate._nq_compare(corrupt, torch.zeros_like(corrupt), 0.005, 0.012)
            except AssertionError:
                pass
            else:
                raise AssertionError("Corruption passed device fixture bounds")
        native_tensor = torch.tensor

        def status_tensor(*args, **kwargs):
            kwargs.pop("device", None)
            return native_tensor(*args, **kwargs)

        collective = []
        with tempfile.TemporaryDirectory(
            prefix="frontier-narrow-qk-status-"
        ) as outputs:
            with (
                patch.object(gate, "_nq_check_device_rank0", lambda *args: None),
                patch.object(torch, "tensor", status_tensor),
                patch.object(torch.distributed, "is_available", return_value=True),
                patch.object(torch.distributed, "is_initialized", return_value=True),
                patch.object(
                    torch.distributed,
                    "all_reduce",
                    lambda status, op: collective.append((int(status[0]), op)),
                ),
            ):
                device = SimpleNamespace(type="neuron")
                gate.run_narrow_qk_device_parity(vars(module), device, 16, outputs, 0)
                receipt = Path(outputs) / "narrow-qk-device-parity.json"
                original = receipt.read_bytes()
                try:
                    gate.run_narrow_qk_device_parity(
                        vars(module), device, 16, outputs, 0
                    )
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Repeated fixture overwrote original evidence")
                assert receipt.read_bytes() == original
                assert (
                    Path(outputs) / "narrow-qk-device-parity-repeat-failed.json"
                ).exists()
                assert collective == [
                    (0, torch.distributed.ReduceOp.MAX),
                    (1, torch.distributed.ReduceOp.MAX),
                ]
        result = dict(
            status="passed",
            verified_at_utc=datetime.now(timezone.utc).isoformat(),
            render_parents=parents,
            full_shape_cpu_standin_report=report,
            checks=[
                "B16/H8/T1024/QK96/V128 CPU stand-ins, real custom wrapper and weight-cat autograd",
                "Random/VE/zero numerical references, padded zero lanes, compact/dgrad/wgrad/VE branches and tail-only gradients",
                "Full-shape PM attention CPU equation output/gradient controls; separate actual attention dispatch with inert Neuron I/O",
                "Selected chain through standalone XSA merge and BF16 projection; nonzero output projection exposes gradients",
                "Global CPU RNG preserved; corruption rejection; original receipt immutable and MAX failure status propagated",
                "Embedding after compiled islands and before loader/first optimizer boundary for both possible parents",
            ],
            limitations="CPU orchestration/numerical stand-ins only. Not full-shape NKI/native framework/device compilation, device gradients,64-rank gradient/hash agreement, peak memory,speed or quality.",
        )
        Path(__file__).with_name("device-harness-checks.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print("Narrow QK full-shape CPU device harness: PASS")


if __name__ == "__main__":
    main()
