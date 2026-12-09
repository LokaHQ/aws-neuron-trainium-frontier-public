"""Selected-tier full-shape parity gate; embedded into the candidate at render time."""

import torch


def _xsa_pack_pm(tensor):
    b, h, t, d = tensor.shape
    assert t % 128 == 0
    return tensor.reshape(b, h, t // 128, 128, d).permute(0, 1, 3, 2, 4).contiguous().reshape(b, h, t, d)


def _xsa_unpack_pm(tensor):
    b, h, t, d = tensor.shape
    return tensor.reshape(b, h, 128, t // 128, d).permute(0, 1, 3, 2, 4).contiguous().reshape(b, h, t, d)


def _xsa_reference(y, v, dm, alpha):
    """FP64 logical XSA and derivatives using BF16 merged-layout upstream gradients."""
    y, v, dm = y.double(), v.double(), dm.double()
    norm = v.square().sum(-1, keepdim=True)
    denominator = norm.clamp_min(1e-24)
    a = (y * v).sum(-1, keepdim=True) / denominator
    b = (dm * v).sum(-1, keepdim=True) / denominator
    gate = alpha.double().view(1, -1, 1, 1)
    merged = (y - gate * a * v).to(torch.bfloat16)
    dy = dm - gate * b * v
    dv = gate * (-a * dm - b * y + 2 * a * b * v * (norm >= 1e-24))
    da = (-a * (dm * v).sum(-1, keepdim=True)).squeeze(-1).permute(0, 2, 1).contiguous()
    return merged, dy, dv, da


def _xsa_compare(actual, reference, relative_l2, scaled_max):
    """Reject nonfinite outputs and report scale-aware errors, including zeros."""
    actual, reference = actual.detach().cpu().double(), reference.detach().cpu().double()
    assert actual.shape == reference.shape
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    error = actual - reference
    norm = float(reference.norm())
    maximum = float(reference.abs().max())
    l2_error = float(error.norm()) / max(norm, 1e-30)
    max_error = float(error.abs().max()) / max(maximum, 1e-30)
    assert l2_error <= relative_l2 and max_error <= scaled_max, (l2_error, max_error)
    return {"relative_l2": l2_error, "scaled_max": max_error}


def _xsa_check_device_rank0(ns, device, batch, report):
    """Exercise LNC2 kernels and the real wrapper without optimizer updates."""
    import time

    assert batch == 16 and ns["N_EMBD"] == 1024 and ns["SEQ_LEN"] == 1024
    shape = (batch, 8, 1024, 128)
    generator = torch.Generator(device="cpu").manual_seed(42)
    y_cpu = torch.randn(shape, generator=generator).to(torch.bfloat16)
    base_v = torch.randn(shape, generator=generator).to(torch.bfloat16)
    assert ns["ATTN_PM"] and not ns["PROJ8_PM"] and ns["QKV_FP8"] and ns["QKV_ROPE_FUSED"]
    g_cpu = torch.randn((batch, 1024, 1024), generator=generator).to(torch.bfloat16)
    y = _xsa_pack_pm(y_cpu).to(device)
    g = g_cpu.to(device)
    dm = g_cpu.reshape(batch, 1024, 8, 128).permute(0, 2, 1, 3).contiguous()
    raw_cpu = torch.linspace(-0.8, 0.8, 8)
    cases = [("zero", torch.zeros(8)), ("unit", torch.ones(8)),
             ("mixed", raw_cpu.tanh()), ("clamped", raw_cpu.tanh())]
    report["cases"] = []
    for name, alpha_cpu in cases:
        started = time.monotonic()
        v_cpu = base_v.clone()
        if name == "clamped":
            v_cpu[:, 0, :128] = 0
            v_cpu[:, 1, :128] *= 1e-14
        v = _xsa_pack_pm(v_cpu).to(device)
        alpha = alpha_cpu.to(device)
        merged = ns["gated_xsa_merge_fwd_pm"][2](y, v, alpha)
        dy, dv, da = ns["gated_xsa_merge_bwd_pm"][2](g, y, v, alpha)
        ns["synchronize"](device)
        m_ref, dy_ref, dv_ref, da_ref = _xsa_reference(y_cpu, v_cpu, dm, alpha_cpu)
        merged_cpu = merged.detach().cpu()
        logical_merged = m_ref.permute(0, 2, 1, 3).reshape(batch, 1024, 1024)
        errors = {"merged": _xsa_compare(merged_cpu, logical_merged, 0.006, 0.012)}
        if name in ("zero", "unit"):
            endpoint = ns["merge_fwd_pm"][2](y) if name == "zero" else ns["xsa_merge_fwd_pm"][2](y, v)
            errors["endpoint_merge"] = _xsa_compare(merged, endpoint, 0, 0)
        dy_cpu, dv_cpu = _xsa_unpack_pm(dy.detach().cpu()), _xsa_unpack_pm(dv.detach().cpu())
        # Check exceptional norm rows separately; huge clamped derivatives must
        # not mask errors on ordinary rows in a global maximum or L2 statistic.
        norms = v_cpu.float().square().sum(-1)
        for regime, mask in (("ordinary", norms >= 1e-24), ("zero", norms == 0),
                             ("clamped", (norms > 0) & (norms < 1e-24))):
            if mask.any():
                errors["dy_" + regime] = _xsa_compare(dy_cpu[mask], dy_ref[mask], 0.015, 0.025)
                errors["dv_" + regime] = _xsa_compare(dv_cpu[mask], dv_ref[mask], 0.015, 0.025)
                gate_mask = mask.permute(0, 2, 1)
                errors["da_" + regime] = _xsa_compare(da.detach().cpu()[gate_mask], da_ref[gate_mask], 0.015, 0.025)
        if name == "mixed":
            # Actual standalone custom autograd, B/T gate reduction and outer tanh.
            yw, vw = y.detach().requires_grad_(), v.detach().requires_grad_()
            raw = raw_cpu.to(device).requires_grad_()
            wrapped = ns["_GatedXsaMergePM"].apply(yw, vw, raw.tanh())
            wrapped.backward(g)
            expected_raw = da.sum(dim=(0, 1)) * (1 - raw.detach().tanh().square())
            ns["synchronize"](device)
            for label, actual, reference in (("wrapper_out", wrapped, merged), ("wrapper_dy", yw.grad, dy),
                                              ("wrapper_dv", vw.grad, dv), ("wrapper_raw_chain", raw.grad, expected_raw)):
                errors[label] = _xsa_compare(actual, reference, 1e-5, 1e-5)
            # Compare reduced gate gradient to the analytic reference with a
            # cancellation-aware absolute scale fixed before execution.
            summed = da.detach().cpu().double().sum((0, 1))
            target = da_ref.sum((0, 1))
            scale = da_ref.abs().sum((0, 1)) / (batch * 1024) ** 0.5
            residual = (summed - target).abs()
            assert torch.all(residual <= 0.03 * target.abs() + 0.02 * scale + 1e-7)
            errors["analytic_gate_sum_max_absolute_error"] = float(residual.max())
        report["cases"].append({"name": name, "errors": errors, "wall_seconds": time.monotonic() - started})
        del v, alpha, merged, dy, dv, da, m_ref, dy_ref, dv_ref, da_ref


def run_xsa_device_parity(ns, device, batch, out_dir, rank):
    """Run once within real training startup; publish failure before aborting all ranks.

    Args:
        ns: Rendered trainer globals containing the actual kernels and wrapper.
        device: Initialized Neuron rank device; LNC2 kernel grid remains two.
        batch: Selected per-rank batch size, asserted to be sixteen.
        out_dir: Attempt-specific output directory, retained by normal handoff.
        rank: Initialized distributed rank; only rank zero executes the fixture.
    """
    import json
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    if device.type != "neuron":
        return
    assert ns["ATTN_PM"] and not ns["PROJ8_PM"] and ns["QKV_FP8"] and ns["QKV_ROPE_FUSED"], "Selected PM merge/BF16 projection required before device fixture"
    started = time.monotonic()
    report = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "shape_bhtd": [16, 8, 1024, 128], "kernel_grid": 2, "fixture_rank": 0,
              "optimizer_updates": 0, "timing_scope": "process startup before first optimizer boundary; existing startup cap applies",
              "limitations": "Rank-zero fixture only, not full64-rank gradient agreement or memory/speed evidence. Standalone PM merge/BF16 upstream gradient; unchanged separate BF16 output projection. No64-rank agreement claim."}
    failed = False
    created = False
    if rank == 0:
        path = Path(out_dir) / "xsa-device-parity.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Existing receipt/evidence must never be overwritten by a repeated check.
            with path.open("x") as handle:
                handle.write(json.dumps(report, indent=2) + "\n")
            created = True
            with torch.enable_grad():
                _xsa_check_device_rank0(ns, device, batch, report)
            report["status"] = "passed"
        except Exception as exc:
            report["status"], report["error"] = "failed", repr(exc)
            failed = True
        report["wall_seconds"] = time.monotonic() - started
        # If the path already existed, preserve it and write this failure separately.
        destination = path if created else path.with_name("xsa-device-parity-repeat-failed.json")
        with destination.open("w" if destination == path else "x") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
        print("xsa_device_parity=" + json.dumps(report), flush=True)
    status = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
    ns["synchronize"](device)
    if int(status.cpu()[0]):
        raise RuntimeError("XSA device parity failed; retained xsa-device-parity.json and driver evidence")
