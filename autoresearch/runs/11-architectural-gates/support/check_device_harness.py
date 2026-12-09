"""Full-shape CPU arithmetic orchestration; no native execution or claims."""

import ast
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import device_check

RMS_EPS = 2 ** -23
from render_candidate import render


class Mix(torch.autograd.Function):
    """FP32 arithmetic kernel stand-in with the selected BF16 gradient boundaries."""

    @staticmethod
    def forward(ctx, x, x0, skip, scale):
        residual = (scale[0] * (x.float() + skip.float()) + scale[1] * x0.float()).to(
            x.dtype
        )
        inv = torch.rsqrt(residual.float().square().mean(-1, keepdim=True) + RMS_EPS)
        ctx.save_for_backward(x, x0, skip, scale, residual, inv)
        return residual, (residual.float() * inv).to(x.dtype)

    @staticmethod
    def backward(ctx, dr, dh):
        x, x0, skip, scale, residual, inv = ctx.saved_tensors
        rr, dd = residual.float(), dh.float()
        g = dr.float() + inv * dd - rr * inv.pow(3) * (dd * rr).mean(-1, keepdim=True)
        dt = (g * scale[0]).to(x.dtype)
        ACTIVE_PENDING[("x0", x0.data_ptr())] = (g * scale[1]).to(x0.dtype)
        ds = torch.stack(((g * (x + skip).float()).sum(), (g * x0.float()).sum()))
        return dt, None, dt, ds


class Add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, a):
        residual = (r.float() + a.float()).to(r.dtype)
        inv = torch.rsqrt(residual.float().square().mean(-1, keepdim=True) + RMS_EPS)
        ctx.save_for_backward(residual, inv)
        return residual, (residual.float() * inv).to(r.dtype)

    @staticmethod
    def backward(ctx, dr, dh):
        residual, inv = ctx.saved_tensors
        r, d = residual.float(), dh.float()
        g = (dr.float() + inv * d - r * inv.pow(3) * (d * r).mean(-1, keepdim=True)).to(
            residual.dtype
        )
        return g, g


def main():
    global ACTIVE_PENDING
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[4]
    results = []
    for parent in ("06-norm-restore", "15-prefix-prediction"):
        source = render((root / "autoresearch/runs" / parent / "train.py").read_text())
        position = source.index("        run_architectural_device_parity(globals()")
        assert (
            source.index("install_compiled_islands(model)")
            < position
            < source.index("    train_loader = make_stream_dataloader(")
        )
        assert "mix = _GatedMixNorm if skip is not None else _MixNorm" in source
        functions = [
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("architectural_skip_gates", "apply_architectural_skip_gate")
        ]
        eps = [n.value.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RMS_EPS" for t in n.targets)]
        assert eps == [RMS_EPS], eps
        ns = dict(
            RMS_EPS=RMS_EPS,
            torch=torch,
            F=F,
            GRAD_ACC_FUSED=True,
            NORM_BWD_V3=True,
            _GRAD_PENDING={},
            _GatedMixNorm=Mix,
            _AddNorm=Add,
            synchronize=lambda device: None,
        )
        block = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.ClassDef) and n.name == "Block"
        )
        method = next(
            n
            for n in block.body
            if isinstance(n, ast.FunctionDef) and n.name == "forward_glue"
        )
        stub_class = ast.ClassDef(
            name="Block", bases=[], keywords=[], body=[method], decorator_list=[]
        )
        ACTIVE_PENDING = ns["_GRAD_PENDING"]
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(body=[*functions, stub_class], type_ignores=[])
                ),
                "<rendered-gate>",
                "exec",
            ),
            ns,
        )
        small = [torch.randn(2, 3, 8), torch.randn(4, 8), torch.randn(2, 4), torch.randn(2), torch.tensor([0.1])]
        coefficients = ns["architectural_skip_gates"](*small)
        with patch.object(torch, "compile", lambda f, **kw: f):
            trace = device_check._ag_forward_diagnosis(ns, small, [v.double() for v in small], coefficients)
        assert all(trace["operand_roundtrip_exact"])
        assert trace["preactivation"]["relative_l2"] < 2e-6
        assert trace["activation_given_native_preactivation"]["relative_l2"] < 2e-6
        assert trace["projection_given_native_hidden"]["relative_l2"] < 2e-6
        assert trace["diagnostic_vs_original_coefficients"]["absolute_error_norm"] == 0
        corrupt = [v.double().clone() for v in small]
        corrupt[1][0, 0] += 1
        with patch.object(torch, "compile", lambda f, **kw: f):
            trace = device_check._ag_forward_diagnosis(ns, small, corrupt, coefficients)
        assert not trace["operand_roundtrip_exact"][1]
        assert trace["preactivation"]["relative_l2"] > 0
        assert "(gate_fn or architectural_skip_gates)(x.float(), gate.w1" in source
        compiled_input_dtypes = []
        def compiled(f, **kw):
            if f is not ns["architectural_skip_gates"]:
                return f
            def wrapped(*args, **kwargs):
                assert args[0].dtype == torch.float32
                compiled_input_dtypes.append(str(args[0].dtype))
                return f(*args, **kwargs)
            return wrapped
        report = {}
        with patch.object(torch, "compile", compiled):
            device_check._ag_check_rank0(ns, torch.device("cpu"), 16, report)
        assert len(report["cases"]) == len(compiled_input_dtypes) == 4
        results.append(dict(parent=parent, cases=report["cases"]))
    try:
        device_check._ag_compare(torch.tensor([2.0]), torch.tensor([1.0]))
    except AssertionError:
        pass
    else:
        raise AssertionError("Corrupted values did not fail fixed bounds")
    result = dict(
        status="passed",
        variants=results,
        limitation="Full-shape CPU arithmetic stand-ins only. Native selected kernel gradients, compiled graph, distributed failure protocol and real optimizer diagnostics remain separately required.",
    )
    Path(__file__).with_name("device-harness-checks.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print("Centered architectural full-shape CPU harness: PASS")


if __name__ == "__main__":
    main()
