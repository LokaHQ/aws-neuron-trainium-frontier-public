"""Audit actual trainer progress units/call/dataflow, not just schedule helper."""

import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
DRAFT = Path(__file__).parent


def main():
    parent = (ROOT / "autoresearch/runs/06-norm-restore/train.py").read_text()
    frozen_path = ROOT / "autoresearch/runs/15-prefix-prediction/out/probe/probe-1800-repair-01/source-records/15-prefix-prediction/train.py"
    frozen = frozen_path.read_text()
    candidate = render(parent)
    expected = frozen.replace(
        "prefix_weight(synced_progress, max_train_seconds)",
        "prefix_weight(synced_progress * max_train_seconds, max_train_seconds)",
    )
    expected = expected.replace(
        "f\"epoch {loader_state['epoch']}\"",
        "f\"epoch {loader_state['epoch']} | prefix_weight {float(prefix_host_weight[0]):.6f}\"",
    )
    assert candidate == expected, (
        "Clock repair changed more than call units and host logging"
    )
    tree = ast.parse(candidate)
    function = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "prefix_weight"
    )
    env = {}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            "<actual-prefix-schedule>",
            "exec",
        ),
        env,
    )
    call = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "prefix_host_weight"
        and n.func.attr == "fill_"
    )
    actual_call = compile(
        ast.Expression(body=call.args[0]), "<actual-trainer-call>", "eval"
    )
    old_tree = ast.parse(frozen)
    old_call = next(
        n
        for n in ast.walk(old_tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "prefix_host_weight"
        and n.func.attr == "fill_"
    )
    old_expression = compile(
        ast.Expression(body=old_call.args[0]), "<frozen18-call>", "eval"
    )
    assignments = [
        ast.unparse(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "synced_progress" for t in n.targets
        )
    ]
    assert assignments == ["0.0", "progress / 1000000"], assignments
    assert "elapsed_after_step / max(1.0, max_train_seconds)" in candidate
    assert "model.prefix_weight.copy_(prefix_host_weight)" in candidate
    assert "prefix_weight {float(prefix_host_weight[0]):.6f}" in candidate
    observations = []
    for budget in [1800.0, 14400.0]:
        for progress, weight in [
            (0.0, 0.25),
            (1 / 3, 0.25),
            (0.5, 0.125),
            (2 / 3, 0.0),
            (1.0, 0.0),
        ]:
            context = {**env, "synced_progress": progress, "max_train_seconds": budget}
            value = eval(actual_call, context)
            assert abs(value - weight) < 1e-12
            host = torch.tensor([value], dtype=torch.float32)
            runtime = torch.zeros(1)
            runtime.copy_(host)
            assert abs(float(runtime[0]) - weight) < 1e-7
            original = eval(old_expression, context)
            assert original == 0.25, "Frozen18 constant-weight diagnosis incorrect"
            observations.append(
                dict(
                    budget_seconds=budget,
                    agreed_progress_fraction=progress,
                    repaired_weight=float(runtime[0]),
                    frozen18_weight=original,
                )
            )
    result = dict(
        status="passed-actual-rendered-trainer-schedule-CPU",
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        frozen18_source_sha256=hashlib.sha256(frozen.encode()).hexdigest(),
        rendered_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
        actual_call=ast.unparse(call.args[0]),
        progress_assignments=assignments,
        observations=observations,
        checks=[
            "Exactfrozen18 source exceptelapsedunit conversion andexistinghostsampleweightdiagnostic",
            "Actualtrainer ASTcall evaluated1800/14400 horizons at0/third/half/twothirds/end; runtimeFP32copy",
            "Frozen18 call provedconstant.25 onfractionalprogress; no18 source/support changes",
        ],
        limitations="CPUdataflow check only; no corrected-clock training/quality/native64rank agreement/memory/speed claim",
    )
    (DRAFT / "schedule-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Actual prefix trainer progress/call units and both horizons: PASS")


if __name__ == "__main__":
    main()
