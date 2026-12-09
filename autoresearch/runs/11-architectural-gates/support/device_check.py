"""Full-shape centered-gate checks; native execution belongs to startup only."""


def _ag_compare(actual, expected, relative=0.006, scaled=0.012):
    import torch

    a, b = actual.detach().cpu().double(), expected.detach().cpu().double()
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = a - b
    l2 = float(delta.norm() / b.norm().clamp_min(1e-30))
    maximum = float(delta.abs().max() / b.abs().max().clamp_min(1e-30))
    assert l2 <= relative and maximum <= scaled, (l2, maximum, relative, scaled)
    return dict(relative_l2=l2, scaled_max=maximum)


def _ag_reference(x, w1, w2, bias, scale):
    """Independent FP64 exact-GELU formula; no generated candidate helper."""
    import math
    import torch

    z = x @ w1.T
    hidden = z * (1 + torch.erf(z / math.sqrt(2))) / 2
    return 1 + (hidden @ w2.T + bias) * scale


def _ag_forward_diagnosis(ns, native, reference, coefficients, destination=None):
    """Locate operand/linear/activation errors without changing acceptance bounds."""
    import math
    import torch

    def stages(*values):
        return ns["architectural_skip_gates"](*values, return_stages=True)

    stage_fn = torch.compile(stages, backend="neuron", dynamic=False)
    with torch.no_grad():
        z, h, p, c = [v.detach().cpu().double() for v in stage_fn(native[0].float(), *native[1:])]
    cpu = [v.detach().cpu() for v in native]
    xr, w1r, w2r, br, sr = [v.detach().double() for v in reference]
    zr = xr @ w1r.T
    hr = zr * (1 + torch.erf(zr / math.sqrt(2))) / 2
    pr = hr @ w2r.T + br
    h_from_z = z * (1 + torch.erf(z / math.sqrt(2))) / 2
    p_from_h = h @ w2r.T + br

    def errors(a, b):
        delta = a - b
        return dict(relative_l2=float(delta.norm() / b.norm().clamp_min(1e-30)),
                    scaled_max=float(delta.abs().max() / b.abs().max().clamp_min(1e-30)),
                    absolute_error_norm=float(delta.norm()))

    result = dict(
        operand_roundtrip_exact=[torch.equal(v, r.detach().to(v.dtype)) for v, r in zip(cpu, reference)],
        preactivation=errors(z, zr), hidden=errors(h, hr),
        activation_given_native_preactivation=errors(h, h_from_z),
        projection=errors(p, pr), projection_given_native_hidden=errors(p, p_from_h),
        diagnostic_vs_original_coefficients=errors(c, coefficients.detach().cpu().double()),
        note="Diagnostic compilation returns intermediates and can change fusion; comparison to original coefficients records that limitation.",
    )
    if destination is not None:
        from pathlib import Path
        path = Path(destination)
        with path.open("xb") as stream:
            torch.save(dict(native_operands=cpu, preactivation=z, hidden=h, projection=p,
                            diagnostic_coefficients=c, original_coefficients=coefficients.detach().cpu(),
                            reference_preactivation=zr, reference_hidden=hr, reference_projection=pr), stream)
        result["tensor_snapshot"] = path.name
    return result


def _ag_check_rank0(ns, device, batch, report):
    import torch
    from types import SimpleNamespace

    assert batch == 16 and ns["GRAD_ACC_FUSED"] and ns["NORM_BWD_V3"]
    epsilon = ns["RMS_EPS"]
    assert epsilon == torch.finfo(torch.float32).eps == 2 ** -23
    report["reference_rms_epsilon"] = epsilon
    rng = torch.random.get_rng_state().clone()
    generator = torch.Generator().manual_seed(20261011)
    gate_fn = torch.compile(
        ns["architectural_skip_gates"], backend="neuron", dynamic=False
    )
    apply_fn = torch.compile(
        ns["apply_architectural_skip_gate"], backend="neuron", dynamic=False
    )
    report["cases"] = []
    for case in ("initial", "learned", "zero", "large_residual"):
        x = torch.randn(16, 1024, 1024, generator=generator).bfloat16()
        w1 = torch.randn(64, 1024, generator=generator) / 32
        w2 = torch.randn(4, 64, generator=generator) * 0.03
        bias, scale = torch.randn(4, generator=generator) * 0.02, torch.tensor([0.1])
        if case == "initial":
            w2.zero_()
            bias.zero_()
        if case == "zero":
            x.zero_()
        if case == "large_residual":
            x.mul_(32)
        native = [
            v.detach().clone().to(device).requires_grad_()
            for v in (x, w1, w2, bias, scale)
        ]
        reference = [
            v.detach().double().requires_grad_() for v in (x, w1, w2, bias, scale)
        ]
        coefficients = gate_fn(native[0].float(), *native[1:])
        expected = _ag_reference(*reference)
        coefficients.retain_grad()
        expected.retain_grad()
        errors = dict(coefficients=_ag_compare(coefficients, expected))
        case_record = dict(name=case, errors=errors)
        report["cases"].append(case_record)
        outputs, refs, skips = [], [], []
        for lane in range(4):
            skip = torch.randn(x.shape, generator=generator).bfloat16()
            upstream = torch.randn(x.shape, generator=generator).bfloat16()
            sk = skip.detach().clone().to(device).requires_grad_()
            sr = skip.detach().double().requires_grad_()
            output = apply_fn(sk, coefficients[..., lane : lane + 1])
            ref = (sr * expected[..., lane : lane + 1]).bfloat16()
            errors[f"weighted_skip_{lane}"] = _ag_compare(output, ref)
            outputs.append((output * upstream.to(device)).float().sum())
            refs.append((ref.double() * upstream.double()).sum())
            skips.append((sk, sr))
        sum(outputs).backward()
        sum(refs).backward()
        for label, actual, expected_parameter in zip(
            ("input", "w1", "w2", "bias", "scale"), native, reference
        ):
            try:
                errors[label + "_gradient"] = _ag_compare(
                    actual.grad, expected_parameter.grad, 0.02, 0.04
                )
            except AssertionError:
                aa, bb = actual.grad.detach().cpu().double(), expected_parameter.grad.detach().cpu().double()
                dg = coefficients.grad.detach().cpu().double()
                er = (expected.detach() - 1) / reference[-1].detach()
                nr = (coefficients.detach().cpu().double() - 1) / reference[-1].detach()
                case_record["failed_parameter"] = label
                case_record["gradient_diagnostics"] = dict(
                    actual_norm=float(aa.norm()), expected_norm=float(bb.norm()),
                    absolute_error_norm=float((aa-bb).norm()),
                    actual_scalar=float(aa) if aa.numel()==1 else None,
                    expected_scalar=float(bb) if bb.numel()==1 else None,
                    coefficient_upstream=_ag_compare(coefficients.grad, expected.grad, 0.02, 0.04),
                    independent_scale_from_native_coefficients=float((dg*nr).sum()),
                    independent_scale_from_reference_projection=float((dg*er).sum()),
                    scale_sum_absolute_terms=float((dg*er).abs().sum()),
                    projected_value_error_norm=float((nr-er).norm()),
                )
                try:
                    case_record["forward_stages"] = _ag_forward_diagnosis(
                        ns, native, reference, coefficients, report.get("diagnostic_tensor_path")
                    )
                except Exception as diagnostic_error:
                    # Preserve the original numerical failure if diagnostic compilation fails.
                    case_record["forward_diagnostic_error"] = repr(diagnostic_error)
                raise AssertionError((case, label, case_record["gradient_diagnostics"]))

        for lane, (actual, expected_parameter) in enumerate(skips):
            errors[f"skip_gradient_{lane}"] = _ag_compare(
                actual.grad, expected_parameter.grad, 0.006, 0.012
            )
        if case == "initial":
            assert torch.equal(coefficients.detach().cpu(), torch.ones(16, 1024, 4))
            assert float(native[-1].grad.cpu()) == 0
        # Exercise the selected fused backward with a genuine weighted-skip edge.
        # Other residual pending entries are intentionally drained after this isolated call.
        ns["_GRAD_PENDING"].clear()
        gx = x.detach().clone().to(device).requires_grad_()
        gx0 = (x * 0.2).to(device).requires_grad_()
        gskip = x.detach().clone().to(device).requires_grad_()
        lane = torch.ones(16, 1024, 1, device=device, requires_grad=True)
        weighted = apply_fn(gskip, lane)
        weighted.retain_grad()
        block = SimpleNamespace(
            attn=lambda h, cos, sin, ve: h * 0.07,
            mlp=SimpleNamespace(
                use_fp8=False, compiled_residual=lambda h, r: r + h * 0.05
            ),
        )
        scales = torch.tensor([1.0, 0.1], device=device, requires_grad=True)
        output = ns["Block"].forward_glue(block, gx, gx0, weighted, scales, None, None)
        glue_upstream = torch.randn(x.shape, generator=generator).bfloat16()
        output.backward(glue_upstream.to(device))
        # Independent analytic fused-kernel contract: round residuals before RMS;
        # round returned activation gradients before gate reduction. Scale gradients
        # intentionally use the unrounded norm gradient and BF16(x + skip).
        xx, xx0, ss, upstream = [
            v.detach().cpu().double() for v in (gx, gx0, gskip, glue_upstream)
        ]

        def rounded(v):
            return v.bfloat16().double()

        rr = rounded(xx + ss + 0.1 * xx0)
        inv1 = torch.rsqrt(rr.square().mean(-1, keepdim=True) + epsilon)
        rh = rounded(rr * inv1)
        rr2 = rounded(rr + rounded(rh * 0.07))
        inv2 = torch.rsqrt(rr2.square().mean(-1, keepdim=True) + epsilon)
        rh2 = rounded(rr2 * inv2)
        reference_output = rounded(rr2 + rounded(rh2 * 0.05))

        def norm_back(r, inv, dh):
            return inv * dh - r * inv.pow(3) * (dh * r).mean(-1, keepdim=True)

        g2 = rounded(upstream + norm_back(rr2, inv2, rounded(upstream * 0.05)))
        g1 = g2 + norm_back(rr, inv1, rounded(g2 * 0.07))
        dt = rounded(g1)
        ds = torch.stack(((g1 * rounded(xx + ss)).sum(), (g1 * xx0).sum()))
        errors["real_glue_output"] = _ag_compare(output, reference_output, 0.015, 0.03)
        for label, actual, expected_gradient in (
            ("x", gx.grad, dt),
            ("skip", gskip.grad, dt),
            ("lane", lane.grad, (dt * ss).sum(-1, keepdim=True)),
            ("scale", scales.grad, ds),
        ):
            try:
                errors["real_glue_" + label + "_gradient"] = _ag_compare(
                    actual, expected_gradient, 0.025, 0.05
                )
            except AssertionError as exc:
                raise AssertionError((case, label, str(exc))) from exc
        pending_x0 = ns["_GRAD_PENDING"].get(("x0", gx0.data_ptr()))
        assert pending_x0 is not None, "Selected pending x0 route was not exercised"
        errors["real_glue_x0_pending_gradient"] = _ag_compare(
            pending_x0.reshape_as(xx0), rounded(g1 * 0.1), 0.025, 0.05
        )
        assert lane.grad is not None and torch.isfinite(lane.grad).all()
        assert weighted.grad is not None and torch.isfinite(weighted.grad).all()
        assert ("x", weighted.data_ptr()) not in ns["_GRAD_PENDING"]
        errors["selected_glue_gate_edge"] = (
            "finite gradient returned; no weighted-skip pending entry"
        )
        ns["_GRAD_PENDING"].clear()
        ns["synchronize"](device)

    assert torch.equal(rng, torch.random.get_rng_state()), "Global CPU RNG changed"


def run_architectural_device_parity(ns, device, batch, out_dir, rank):
    """Check rankzero before the loader; all ranks join the MAX failure status."""
    import json
    import time
    import traceback
    from datetime import datetime, timezone
    from pathlib import Path
    import torch

    if device.type != "neuron":
        return
    started = time.monotonic()
    report = dict(
        status="running",
        started_at_utc=datetime.now(timezone.utc).isoformat(),
        shape=[16, 1024, 1024, 64, 4],
        fixture_rank=0,
        optimizer_updates=0,
        limitations="Rankzero only; not rank agreement, peak memory, speed, quality or NaN root-cause proof",
        fixed_bounds=dict(
            output=[0.006, 0.012],
            generator_gradients=[0.02, 0.04],
            skip_gradients=[0.006, 0.012],
            glue_output=[0.015, 0.03],
            glue_gradients=[0.025, 0.05],
        ),
        glue_scope="Actual Block.forward_glue and selected native MixNorm/AddNorm; deterministic arithmetic attention and MLP stand-ins",
        timing_scope="All compilation, FP64 references and synchronization inside unchanged startup cap/excess",
    )
    failed, created = False, False
    if rank == 0:
        path = Path(out_dir) / "architectural-device-parity.json"
        report["diagnostic_tensor_path"] = str(Path(out_dir) / "architectural-forward-diagnostic.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
            created = True
            with torch.enable_grad():
                _ag_check_rank0(ns, device, batch, report)
            report["status"] = "passed"
        except Exception as exc:
            report.update(
                status="failed", error=repr(exc), traceback=traceback.format_exc()
            )
            failed = True
        report["wall_seconds"] = time.monotonic() - started
        destination = (
            path
            if created
            else path.with_name("architectural-device-parity-repeat-failed.json")
        )
        with destination.open("w" if created else "x") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
        print("architectural_device_parity=" + json.dumps(report), flush=True)
    status = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
    ns["synchronize"](device)
    if int(status.cpu()[0]):
        raise RuntimeError(
            "Architectural device parity failed; preserve original JSON and driver"
        )
