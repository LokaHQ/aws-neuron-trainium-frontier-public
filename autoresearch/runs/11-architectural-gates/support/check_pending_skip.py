"""Exercise actual custom-autograd control flow with disposable kernel I/O."""

import ast
import json
from pathlib import Path

import torch
from render_candidate import render


class Kernel:
    """Keep LNC2 invocation explicit in CPU arithmetic stand-ins."""

    def __init__(self, function):
        self.function = function

    def __getitem__(self, grid):
        assert grid == 2
        return self.function


def main():
    root = Path(__file__).resolve().parents[4]
    original = (root / "autoresearch/runs/11-architectural-gates/out/probe/probe-1800-01/source-records/train.py").read_text()
    repaired = render((root / "autoresearch/runs/06-norm-restore/train.py").read_text())
    results = []
    for source, name in ((original, "_MixNorm"), (repaired, "_GatedMixNorm")):
        node = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.ClassDef) and n.name == name
        )
        pending = {}
        scope = dict(
            torch=torch,
            GRAD_ACC_FUSED=True,
            _GRAD_PENDING=pending,
            mix_norm_fwd=Kernel(
                lambda x, x0, skip, s: (x + skip, x + skip, torch.ones_like(x))
            ),
            mix_norm_bwd4=Kernel(
                lambda dh, dr, *args: (dh + dr, torch.zeros_like(dh), torch.zeros(2))
            ),
        )
        exec(
            compile(
                ast.Module(body=[node], type_ignores=[]), "<actual-mixnorm>", "exec"
            ),
            scope,
        )
        x = torch.ones(2, 4, requires_grad=True)
        x0 = torch.zeros_like(x, requires_grad=True)
        skip = torch.full_like(x, 3, requires_grad=True)
        gate = torch.tensor(1.0, requires_grad=True)
        weighted = skip * gate
        r, h = scope[name].apply(x, x0, weighted, torch.ones(2, requires_grad=True))
        (r.sum() + h.sum()).backward()
        result = dict(
            function=name,
            gate_gradient=None if gate.grad is None else gate.grad.item(),
            weighted_skip_pending=("x", weighted.data_ptr()) in pending,
        )
        if name == "_MixNorm":
            assert gate.grad is None and result["weighted_skip_pending"]
        else:
            assert gate.grad.item() == 48 and not result["weighted_skip_pending"]
        results.append(result)
    report = dict(
        status="passed",
        cases=results,
        established="Frozen12 selected fused accumulator suppresses the weighted-skip autograd edge and retains its pointer entry. New direct return restores this edge.",
        limitation="Actual custom-autograd control flow with CPU kernel I/O; not native gradient validation or proof of the NaN cause. Direct skip accumulation changes learned BF16 rounding versus pending fusion.",
    )
    Path(__file__).with_name("pending-skip-checks.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
