"""Check diagnostic arithmetic against actual parent Adam on disposable CPU updates."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
from render_candidate import render
from training_diagnostics import ArchitecturalTrainingDiagnostics


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory(prefix="architectural-diagnostics-") as folder:
        path = Path(folder) / "candidate.py"
        source = render(
            (root / "autoresearch/runs/06-norm-restore/train.py").read_text()
        )
        before = source.index("            architectural_diagnostics.before(step)")
        after = source.index("            architectural_diagnostics.after(step)")
        assert (
            before
            < source.index("        optimizer.step()", before)
            < after
            < source.index("        record_step_boundary(step)", after)
        )
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("_ag_diagnostics_candidate", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        # Exercise the new native-group core on disposable CPU operands, including
        # actual captured tiny W2 gradients, while keeping acceptance limits fixed.
        gradient_cases = [torch.zeros(4), torch.tensor([1e-20, -1e-12, 1e-9, -1e3]),
                          torch.tensor([-4.547311860392256e-9, 1.0790265569937674e-8, 1e-10, -1e-10])]
        with torch.no_grad():
            for gradient in gradient_cases:
                p = torch.zeros_like(gradient)
                m, v = torch.zeros_like(p), torch.zeros_like(p)
                for event in range(1, 6):
                    before, bm, bv = p.clone(), m.clone(), v.clone()
                    lr, b1, b2, eps, decay = 4e-5, 0.9, 0.99, 1e-10, 0.005
                    scalars = torch.tensor([1-lr*decay, lr/(1-b1**event), 1/(1-b2**event)])
                    module._architectural_adamw_multi([p], [gradient], [m], [v], scalars, 1-b1, 1-b2, eps)
                    em = (bm.double()*b1 + gradient.double()*(1-b1)).float()
                    ev = (bv.double()*b2 + gradient.double().square()*(1-b2)).float()
                    expected = (before.double()*(1-lr*decay) - lr*(em.double()/(1-b1**event))/((ev.double()/(1-b2**event)).sqrt()+eps)).float()
                    module._ag_compare(p, expected, 5e-6, 2e-5)
                    module._ag_compare(m, em, 1e-5, 3e-5)
                    module._ag_compare(v, ev, 1e-5, 3e-5)
        rng = torch.random.get_rng_state().clone()
        gate = module.ArchitecturalSkipGate(1024, 4)
        gate.init_weights()
        model = SimpleNamespace(
            architectural_gate=gate, _ag_last_coefficients=torch.ones(16, 1024, 4)
        )
        groups = [
            dict(
                kind="adamw",
                params=[gate.w1, gate.w2],
                lr=0.0008,
                initial_lr=0.0008,
                betas=(0.9, 0.99),
                eps=1e-10,
                weight_decay=0.005,
            ),
            dict(
                kind="adamw",
                params=[gate.bias, gate.scale],
                lr=0.0008,
                initial_lr=0.0008,
                betas=(0.9, 0.99),
                eps=1e-10,
                weight_decay=0.0,
            ),
        ]
        optimizer = module.AnvilAdamW(groups)
        diagnostics = ArchitecturalTrainingDiagnostics(
            vars(module), model, optimizer, torch.device("cpu"), 0, folder
        )
        generator = torch.Generator().manual_seed(52)
        for step in range(5):
            for p in gate.parameters():
                p.grad = torch.randn(p.shape, generator=generator) * 0.01
            diagnostics.before(step)
            optimizer.step()
            diagnostics.after(step)
        lines = [
            json.loads(s)
            for s in (Path(folder) / "architectural-training-diagnostics.jsonl")
            .read_text()
            .splitlines()
        ]
        assert len(lines) == 11 and all("error" not in line for line in lines)
        gate.w1.grad = None
        try:
            diagnostics.before(5)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Missing gate gradient was not rejected")
        assert (
            len(list(Path(folder).glob("architectural-failure-step5-*-rank0.pt"))) == 1
        )
        diagnostics.before(128)
        diagnostics.after(128)
        assert torch.equal(rng, torch.random.get_rng_state())
        report = dict(
            status="passed",
            actual_parent_Adam_disposable_CPU_updates=5,
            optimizer_parity_records=lines,
            missing_gradient_rejected=True,
            no_global_RNG_advance=True,
            limitation="Disposable CPU updates; no campaign training or native small-Adam/device/multi-rank proof.",
        )
        Path(__file__).with_name("training-diagnostics-checks.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print("Actual parent Adam training diagnostics CPU check: PASS")


if __name__ == "__main__":
    main()
