"""Selected-tier full-shape QK96 parity gate, embedded before the first update."""

import torch


def _nq_compare(actual, expected, relative_l2, scaled_max):
    """Reject nonfinite values; compare full tensors with fixed scale-aware bounds."""
    actual, expected = actual.detach().cpu().double(), expected.detach().cpu().double()
    assert (
        actual.shape == expected.shape
        and torch.isfinite(actual).all()
        and torch.isfinite(expected).all()
    )
    difference = actual - expected
    l2 = float(difference.norm()) / max(float(expected.norm()), 1e-30)
    maximum = float(difference.abs().max()) / max(float(expected.abs().max()), 1e-30)
    assert l2 <= relative_l2 and maximum <= scaled_max, (
        l2,
        maximum,
        relative_l2,
        scaled_max,
    )
    return dict(relative_l2=l2, scaled_max=maximum)


def _nq_pack_pm(tensor):
    b, h, t, d = tensor.shape
    return (
        tensor.reshape(b, h, t // 128, 128, d)
        .transpose(2, 3)
        .contiguous()
        .reshape(b, h, t, d)
    )


def _nq_unpack_pm(tensor):
    b, h, t, d = tensor.shape
    return (
        tensor.reshape(b, h, 128, t // 128, d)
        .transpose(2, 3)
        .contiguous()
        .reshape(b, h, t, d)
    )


def _nq_quantize_shared_range(tensor):
    """Legacy E4M3 and OCP share values through240; use CPU values, never a device FP8 return."""
    assert tensor.device.type == "cpu"
    return tensor.clamp(-240, 240).to(torch.float8_e4m3fn).double()


def _nq_projection_reference(x, wb, scales, cos, sin, ve, lam):
    """Independent CPU FP64 quantized projection with explicit BF16 rotary policy."""
    b, t, h, d = 16, 1024, 8, 96
    projected = (
        _nq_quantize_shared_range(x.float() * 7)
        @ _nq_quantize_shared_range(wb.float() * scales[0]).T
    ) * scales[1].double()
    compact = projected.bfloat16()
    if ve is not None:
        compact[:, 1536:] = (
            (projected[:, 1536:] * lam[0].double()).bfloat16()
            + (ve.double() * lam[1].double()).bfloat16()
        ).bfloat16()
    qk = compact[:, :1536].reshape(b, t, 2 * h, d)
    swapped = torch.cat((qk[..., 48:], qk[..., :48]), -1)
    rotated = (
        (qk.double() * cos.double()[None, :, None, :]).bfloat16()
        + (swapped.double() * sin.double()[None, :, None, :]).bfloat16()
    ).bfloat16()
    rstd = (rotated.double().square().mean(-1) + torch.finfo(torch.float32).eps).rsqrt()
    padded = torch.nn.functional.pad(
        (rotated.double() * rstd[..., None]).bfloat16(), (0, 32)
    ).transpose(1, 2)
    return (
        *padded.chunk(2, 1),
        compact[:, 1536:].reshape(b, t, h, 128).transpose(1, 2),
        rstd.reshape(b * t, 2 * h),
    )


def _nq_compact_gradient_reference(gradients, q, k, rstd, cos, sin):
    """FP64 equations using actual rounded forward controls; padding has no derivative."""
    qk = torch.cat((q[..., :96], k[..., :96]), 1).double()
    gradient = torch.cat((gradients[0][..., :96], gradients[1][..., :96]), 1).double()
    dot = (gradient * qk).sum(-1, keepdim=True)
    normalized = (
        (gradient - qk * dot / 96)
        * rstd.reshape(16, 1024, 16).transpose(1, 2)[..., None].double()
    ).bfloat16()
    normalized = normalized.transpose(1, 2)
    swapped = torch.cat((normalized[..., 48:], normalized[..., :48]), -1)
    rotated = (
        (
            (normalized.double() * cos.double()[None, :, None, :]).bfloat16()
            - (swapped.double() * sin.double()[None, :, None, :]).bfloat16()
        )
        .bfloat16()
        .reshape(16384, 1536)
    )
    return torch.cat((rotated, gradients[2].transpose(1, 2).reshape(16384, 1024)), 1)


def _nq_linear_gradient_reference(gradient, x, wb, scales, ve, lam):
    """Quantized dgrad and BF16 wgrad references preserve the parent's different precision paths."""
    g = gradient.clone()
    if ve is not None:
        g[:, 1536:] = (g[:, 1536:].float() * lam[0]).bfloat16()
    maximum = g.float().abs().amax(1, keepdim=True).clamp_min(1e-30)
    scaled = (g.float() * (240 / maximum)).bfloat16()
    dx = (
        (
            _nq_quantize_shared_range(scaled.float())
            @ _nq_quantize_shared_range(wb.float() * scales[0])
        )
        * (maximum.double() * scales[1].double() * 7 / 240)
    ).bfloat16()
    dw = (gradient.double().T @ x.double()).bfloat16().float()
    if ve is None:
        return dx, dw, None, None
    dv = (gradient[:, 1536:] * lam[1].bfloat16()).bfloat16()
    dlam = torch.stack(
        (
            (dw[1536:].double() * wb[1536:].double()).sum(),
            (gradient[:, 1536:].double() * ve.double()).sum(),
        )
    ).float()
    dw[1536:] *= lam[0]
    return dx, dw, dv, dlam


def _nq_attention_reference_check(ns, q, k, v, device, generator):
    """Actual full-shape PM attention output/gradients versus independent CPU FP64 SDPA."""
    scale = ns["QK_SOFTMAX_GAIN"] / (96**0.5)
    inputs = [value.detach().requires_grad_() for value in (q, k, v)]
    output = ns["_FastAttentionPM"].apply(*inputs, scale)
    upstream = torch.randn((16, 8, 1024, 128), generator=generator).bfloat16()
    torch.autograd.backward(output, _nq_pack_pm(upstream).to(device))
    ns["synchronize"](device)
    reference = [
        _nq_unpack_pm(value.detach().cpu()).double().requires_grad_()
        for value in inputs
    ]
    expected = torch.nn.functional.scaled_dot_product_attention(
        *reference, is_causal=True, scale=scale
    )
    expected.backward(upstream.double())
    errors = {
        "attention": _nq_compare(
            _nq_unpack_pm(output.detach().cpu()), expected, 0.015, 0.03
        )
    }
    for label, actual, target in zip(("dq", "dk", "dv"), inputs, reference):
        errors[label] = _nq_compare(
            _nq_unpack_pm(actual.grad.detach().cpu()), target.grad, 0.025, 0.05
        )
    return errors


def _nq_check_device_rank0(ns, device, batch, report):
    """Exercise selected full shapes without optimizer steps or global RNG advancement."""
    import time

    assert batch == 16 and ns["SEQ_LEN"] == 1024 and ns["N_EMBD"] == 1024
    assert (
        ns["ATTN_PM"] and not ns["PROJ8_PM"] and ns["QKV_FP8"] and ns["QKV_ROPE_FUSED"]
    )
    generator = torch.Generator(device="cpu").manual_seed(42)
    x_cpu = torch.randn((16384, 1024), generator=generator).bfloat16()
    w_cpu = (torch.randn((2560, 1024), generator=generator) * 0.03).float()
    ve_cpu = torch.randn(x_cpu.shape, generator=generator).bfloat16()
    lam_cpu = torch.tensor([0.5, 0.5])
    angles = torch.arange(1024)[:, None] * torch.pow(
        100000.0, -torch.arange(0, 96, 2) / 96.0
    )
    cos_cpu = torch.cat((angles.cos(), angles.cos()), -1).bfloat16()
    sin_cpu = torch.cat((angles.sin(), -angles.sin()), -1).bfloat16()
    cos, sin = cos_cpu.to(device), sin_cpu.to(device)
    report["cases"] = []
    for name, has_ve, zero in (
        ("random", False, False),
        ("random_ve", True, False),
        ("zero_ve", True, True),
    ):
        started = time.monotonic()
        xc = torch.zeros_like(x_cpu) if zero else x_cpu
        vc = torch.zeros_like(ve_cpu) if zero else ve_cpu
        x = xc.to(device)
        ve = vc.to(device) if has_ve else None
        weight = w_cpu.to(device)
        lam = lam_cpu.to(device) if has_ve else None
        wb, scales = ns["_COMPILED_LIN8_PREP"](weight)
        q, k, v, rstd = ns["nq_lin8rope_fwd_pm"][2](x, wb, scales, cos, sin, ve, lam)
        ns["synchronize"](device)
        qc, kc, vc_out = [_nq_unpack_pm(a.detach().cpu()) for a in (q, k, v)]
        assert (
            torch.count_nonzero(qc[..., 96:]) == 0
            and torch.count_nonzero(kc[..., 96:]) == 0
        )
        expected = _nq_projection_reference(
            xc,
            wb.detach().cpu(),
            scales.detach().cpu(),
            cos_cpu,
            sin_cpu,
            vc if has_ve else None,
            lam_cpu if has_ve else None,
        )
        errors = {
            label: _nq_compare(actual, target, 0.006, 0.012)
            for label, actual, target in zip(
                ("q", "k", "v", "rstd"), (qc, kc, vc_out, rstd), expected
            )
        }
        gradients = [
            torch.randn(qc.shape, generator=generator).bfloat16() for _ in range(3)
        ]
        gradient_device = [_nq_pack_pm(a).to(device) for a in gradients]
        compact = ns["nq_ropenorm_bwd_pm"][2](*gradient_device, q, k, cos, sin, rstd)
        compact_cpu = compact.detach().cpu()
        ref_compact = _nq_compact_gradient_reference(
            gradients, qc, kc, rstd.detach().cpu(), cos_cpu, sin_cpu
        )
        errors["compact_gradient"] = _nq_compare(compact_cpu, ref_compact, 0.015, 0.03)
        # Actual rounded compact gradient drives independent quantized dgrad/BF16 wgrad controls.
        if has_ve:
            dx = ns["nq_lin8ve_bwd"][2](compact, wb, scales, lam)
            dw, dve, dlam = ns["_COMPILED_NQ_VE_WGRAD"](compact, x, ve, lam, wb)
        else:
            dx = ns["nq_lin8_bwd"][2](compact, wb, scales)
            dw = ns["_COMPILED_LIN8_BWD"](compact, x)
            dve = dlam = None
        ref_dx, ref_dw, ref_dve, ref_dlam = _nq_linear_gradient_reference(
            compact_cpu,
            xc,
            wb.detach().cpu(),
            scales.detach().cpu(),
            vc if has_ve else None,
            lam_cpu if has_ve else None,
        )
        errors["dx"] = _nq_compare(dx, ref_dx, 0.005, 0.012)
        errors["dw"] = _nq_compare(dw, ref_dw, 0.006, 0.012)
        if has_ve:
            errors["dve"] = _nq_compare(dve, ref_dve, 0, 0)
            errors["dlam"] = _nq_compare(dlam, ref_dlam, 0.005, 0.012)
        # Exercise the real autograd and weight-cat chain with both VE branches.
        xw = x.detach().requires_grad_()
        qkw = weight[:1536].detach().requires_grad_()
        vw = weight[1536:].detach().requires_grad_()
        vew = ve.detach().requires_grad_() if has_ve else None
        lw = lam.detach().requires_grad_() if has_ve else None
        packed = ns["_COMPILED_NQ_PACK"](qkw, vw)
        output = ns["_NarrowQkvRopePM"].apply(xw, packed, vew, lw, cos, sin)
        torch.autograd.backward(output, gradient_device)
        for label, actual, target in (
            ("wrapper_dx", xw.grad, dx),
            ("wrapper_dqkw", qkw.grad, dw[:1536]),
            ("wrapper_dvw", vw.grad, dw[1536:]),
        ):
            errors[label] = _nq_compare(actual, target, 0, 0)
        if has_ve:
            errors["wrapper_dve"] = _nq_compare(vew.grad, dve, 0, 0)
            errors["wrapper_dlam"] = _nq_compare(lw.grad, dlam, 0, 0)
        if name == "random":
            errors["selected_attention"] = _nq_attention_reference_check(
                ns, q, k, v, device, generator
            )
        if name == "random_ve":
            # Full selected dispatch, with nonzero output projection to expose all gradients.
            with torch.random.fork_rng(devices=[]):
                attention = ns["CausalSelfAttention"](
                    ns["GPTConfig"](
                        sequence_len=1024,
                        vocab_size=128,
                        n_layer=9,
                        n_head=8,
                        n_embd=1024,
                        value_embeds=1,
                        xsa_last_n=3,
                    ),
                    8,
                ).to(device)
            attention.use_nki_merge = True
            attention.use_fp8_qkv = True
            attention.rope_tables = (cos, sin)
            attention.compiled_proj = (
                torch.compile(ns["_qkv_gemm"], backend="neuron", dynamic=False)
                if device.type == "neuron"
                else ns["_qkv_gemm"]
            )
            proj_cpu = (torch.randn((1024, 1024), generator=generator) * 0.01).float()
            with torch.no_grad():
                attention.c_qk.weight.copy_(weight[:1536])
                attention.c_v.weight.copy_(weight[1536:])
                attention.c_proj.weight.copy_(proj_cpu.to(device))
                attention.ve_lambdas.copy_(lam)
            xd = x.detach().reshape(16, 1024, 1024).requires_grad_()
            ved = ve.detach().reshape_as(xd).requires_grad_()
            # Native dispatch must be executed; the CPU harness calls a selected-path stand-in.
            dispatch = ns.get(
                "_nq_dispatch_for_cpu_harness",
                lambda a, xx, cc, ss, vv: a.eager_forward(xx, cc, ss, vv),
            )
            actual = dispatch(attention, xd, cos, sin, ved)
            upstream = (
                torch.randn(actual.shape, generator=generator).bfloat16().to(device)
            )
            actual.backward(upstream)
            xm = x.detach().requires_grad_()
            wm = weight.detach().requires_grad_()
            vm = ve.detach().requires_grad_()
            lm = lam.detach().requires_grad_()
            pm = proj_cpu.to(device).requires_grad_()
            mq, mk, mv = ns["_NarrowQkvRopePM"].apply(xm, wm, vm, lm, cos, sin)
            my = ns["_FastAttentionPM"].apply(
                mq, mk, mv, ns["QK_SOFTMAX_GAIN"] / (96**0.5)
            )
            merged = ns["_XsaMergePM"].apply(my, mv)
            target = attention.compiled_proj(merged, pm)
            target.backward(upstream)
            for label, a, b in (
                ("dispatch_out", actual, target),
                ("dispatch_dx", xd.grad.reshape_as(xm), xm.grad),
                ("dispatch_qkw", attention.c_qk.weight.grad, wm.grad[:1536]),
                ("dispatch_vw", attention.c_v.weight.grad, wm.grad[1536:]),
                ("dispatch_projw", attention.c_proj.weight.grad, pm.grad),
                ("dispatch_ve", ved.grad.reshape_as(vm), vm.grad),
                ("dispatch_lam", attention.ve_lambdas.grad, lm.grad),
            ):
                errors[label] = _nq_compare(a, b, 1e-5, 1e-5)
            ns["synchronize"](device)
        report["cases"].append(
            dict(name=name, errors=errors, wall_seconds=time.monotonic() - started)
        )
    # Deliberate tail-only dgrad catches silently omitted final four128-row projection tiles.
    tail = torch.zeros((16384, 2560), dtype=torch.bfloat16)
    tail[:, -512:] = torch.randn((16384, 512), generator=generator).bfloat16()
    dx = ns["nq_lin8_bwd"][2](tail.to(device), wb, scales)
    target = _nq_linear_gradient_reference(
        tail, x_cpu, wb.detach().cpu(), scales.detach().cpu(), None, None
    )[0]
    assert float(target.float().norm()) > 0
    report["tail_only_dgrad"] = _nq_compare(dx, target, 0.005, 0.012)


def run_narrow_qk_device_parity(ns, device, batch, out_dir, rank):
    """Join all ranks in failure status; rankzero executes once under startup accounting."""
    import json
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    if device.type != "neuron":
        return
    started = time.monotonic()
    report = dict(
        status="running",
        started_at_utc=datetime.now(timezone.utc).isoformat(),
        shape_bht_qk_v=[16, 8, 1024, 96, 128],
        kernel_grid=2,
        fixture_rank=0,
        optimizer_updates=0,
        timing_scope="Before data loader/first optimizer boundary; unchanged startup cap/excess applies",
        limitations="Rank-zero device fixture only; not64-rank gradient/hash agreement, peak memory, speed or quality",
    )
    failed = False
    created = False
    if rank == 0:
        path = Path(out_dir) / "narrow-qk-device-parity.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
            created = True
            with torch.enable_grad():
                _nq_check_device_rank0(ns, device, batch, report)
            report["status"] = "passed"
        except Exception as exc:
            import traceback

            report.update(
                status="failed", error=repr(exc), traceback=traceback.format_exc()
            )
            failed = True
        report["wall_seconds"] = time.monotonic() - started
        destination = (
            path
            if created
            else path.with_name("narrow-qk-device-parity-repeat-failed.json")
        )
        with destination.open("w" if created else "x") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
        print("narrow_qk_device_parity=" + json.dumps(report), flush=True)
    status = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
    ns["synchronize"](device)
    if int(status.cpu()[0]):
        raise RuntimeError(
            "Narrow QK device fixture failed; original JSON and driver retained"
        )
