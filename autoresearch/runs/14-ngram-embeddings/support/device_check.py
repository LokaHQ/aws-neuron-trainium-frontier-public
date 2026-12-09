"""Accounted full-shape native ngram parity gate before the first optimizer update."""

import torch


def _ng_compare(actual, expected, relative_l2, scaled_max):
    """Use predeclared full-tensor bounds, rejecting shape changes and nonfinites."""
    actual, expected = actual.detach().cpu().double(), expected.detach().cpu().double()
    assert (
        actual.shape == expected.shape
        and torch.isfinite(actual).all()
        and torch.isfinite(expected).all()
    )
    delta = actual - expected
    l2 = float(delta.norm()) / max(float(expected.norm()), 1e-30)
    maximum = float(delta.abs().max()) / max(float(expected.abs().max()), 1e-30)
    assert l2 <= relative_l2 and maximum <= scaled_max, (
        l2,
        maximum,
        relative_l2,
        scaled_max,
    )
    return dict(relative_l2=l2, scaled_max=maximum)


def _ng_hash_reference(ids):
    """Independent Python int32 arithmetic on original tokens; no output mutation."""

    def mul(value, coefficient):
        return (int(value) * coefficient + 2**31) % 2**32 - 2**31

    output = []
    for row in ids.tolist():
        result = []
        for index, value in enumerate(row):
            result.append(
                4095
                if index < 1
                else (mul(value, 36313) ^ mul(row[index - 1], 27191)) % 4095
            )
            result.append(
                4096
                + (
                    4095
                    if index < 2
                    else (
                        mul(value, 17351)
                        ^ mul(row[index - 1], 60961)
                        ^ mul(row[index - 2], 45259)
                    )
                    % 4095
                )
            )
        output.append(result)
    return torch.tensor(output, dtype=torch.int64)


def _ng_table_gradient_reference(indices, gradient, quantized):
    """FP64 dense collision sums, optionally on the exact legacy shared FP8 range."""
    gradient = gradient.detach().cpu().float().reshape(-1, 128)
    if quantized:
        scale = 240 / gradient.abs().max().clamp_min(1e-30)
        # Legacy E4M3/OCP share values through240. No device FP8 return or dtype recast.
        gradient = (gradient * scale).clamp(-240, 240).to(
            torch.float8_e4m3fn
        ).double() / scale.double()
    else:
        gradient = gradient.double()
    result = torch.zeros(8192, 128, dtype=torch.float64)
    result.index_add_(0, indices.reshape(-1), gradient)
    return result


def _ng_projection_reference(features, weight, scale, upstream):
    """Independent FP64 matmuls with the explicit BF16 intermediate/gradient rounding."""
    h, w, s, g = [
        x.detach().cpu().bfloat16() for x in (features, weight, scale, upstream)
    ]
    projected = (h.double() @ w.double().T).bfloat16()
    out = (projected.double() * s.double()).bfloat16()
    dp = (g.double() * s.double()).bfloat16()
    dh = (dp.double() @ w.double()).bfloat16()
    dw = (
        (dp.reshape(-1, 1024).double().T @ h.reshape(-1, 256).double())
        .bfloat16()
        .float()
    )
    ds = (
        (g.double() * projected.double())
        .bfloat16()
        .double()
        .sum()
        .bfloat16()
        .float()
        .reshape(1)
    )
    return out, dh, dw, ds


def _ng_smear_reference(embeddings, gate, upstream):
    """FP64 RMS/sigmoid and causal per-row blend for fused input integration."""
    e, raw = [x.detach().cpu().double().requires_grad_() for x in (embeddings, gate)]
    normalized = (
        e / (e.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps).sqrt()
    )
    previous = torch.cat((torch.zeros_like(normalized[:, :1]), normalized[:, :-1]), 1)
    g = raw.sigmoid()[None, None, :]
    out = (1 - g) * normalized + g * previous
    de, dgate = torch.autograd.grad(out, (e, raw), upstream.detach().cpu().double())
    return out, de, dgate


def _ng_check_device_rank0(ns, device, batch, report):
    """Exercise B16/T1024,32768 embedding-gradient tokens and both hash channels."""
    import time

    assert batch == 16 and ns["EMB_BWD_FP8"] and ns["_NKI_AVAILABLE"]
    rng = torch.random.get_rng_state().clone()
    generator = torch.Generator().manual_seed(117)
    module = ns["DenseNgramEmbedding"](8192, 128, 1024).to(device)
    module.use_nki_glue = True
    module.compiled_hashes = torch.compile(
        lambda ids: ns["ngram_hashes"](ids, 4096), backend="neuron", dynamic=False
    )
    module.compiled_project = torch.compile(
        ns["ngram_project"], backend="neuron", dynamic=False
    )
    tokens = torch.randint(0, 32768, (16, 1024), generator=generator)
    table = torch.randn((8192, 128), generator=generator) * 0.05
    weight = torch.randn((1024, 256), generator=generator) * 0.03
    with torch.no_grad():
        module.proj.weight.copy_(weight.to(device))
        module.scale.fill_(0.05)
    report["cases"] = []
    for name in ("random", "repeated-collisions", "zero-table"):
        started = time.monotonic()
        ids = tokens.clone()
        if name == "repeated-collisions":
            ids[:] = torch.arange(1024).remainder(7)
        native_ids = ids.to(device)
        expected_indices = _ng_hash_reference(ids)
        indices = module.compiled_hashes(native_ids)
        assert torch.equal(indices.detach().cpu(), expected_indices)
        assert torch.equal(
            indices[:, 0::2] < 4096, torch.ones_like(indices[:, 0::2], dtype=torch.bool)
        )
        with torch.no_grad():
            module.embed.weight.copy_(
                (torch.zeros_like(table) if name == "zero-table" else table).to(device)
            )
        module.zero_grad(set_to_none=True)
        h = ns["_EmbeddingNki"].apply(indices, module.embed.weight)
        h.retain_grad()
        features = h.reshape(16, 1024, 256)
        projected = module.compiled_project(features, module.proj.weight, module.scale)
        upstream = (
            torch.randn((16, 1024, 1024), generator=generator) * 0.02
            + projected.detach().cpu().float()
        ).bfloat16()
        projected.backward(upstream.to(device))
        gradients = [
            p.grad.detach().clone()
            for p in (module.embed.weight, module.proj.weight, module.scale)
        ]
        reference = _ng_projection_reference(features, weight, module.scale, upstream)
        errors = {
            "lookup": _ng_compare(
                features,
                module.embed.weight.detach()
                .cpu()[expected_indices]
                .bfloat16()
                .reshape(16, 1024, 256),
                0,
                0,
            ),
            "projection": _ng_compare(projected, reference[0], 0.006, 0.012),
            "feature_gradient": _ng_compare(
                h.grad.reshape(16, 1024, 256), reference[1], 0.006, 0.012
            ),
            "projection_weight_gradient": _ng_compare(
                gradients[1], reference[2], 0.006, 0.012
            ),
            "scale_gradient": _ng_compare(gradients[2], reference[3], 0.012, 0.025),
            "table_gradient_quantized": _ng_compare(
                gradients[0],
                _ng_table_gradient_reference(expected_indices, h.grad, True),
                0.005,
                0.012,
            ),
            "table_gradient_unquantized": _ng_compare(
                gradients[0],
                _ng_table_gradient_reference(expected_indices, h.grad, False),
                0.08,
                0.15,
            ),
        }
        # Actual selected feature method must reproduce the manually controlled chain.
        module.zero_grad(set_to_none=True)
        actual = module.native_forward(native_ids)
        actual.backward(upstream.to(device))
        errors["native_feature_out"] = _ng_compare(actual, projected, 0, 0)
        for label, parameter, expected in zip(
            ("table", "projection", "scale"),
            (module.embed.weight, module.proj.weight, module.scale),
            gradients,
        ):
            errors["native_feature_" + label] = _ng_compare(
                parameter.grad, expected, 0, 0
            )
        if device.type == "neuron":
            module.zero_grad(set_to_none=True)
            dispatched = module(native_ids)
            dispatched.backward(upstream.to(device))
            errors["module_dispatch_out"] = _ng_compare(dispatched, projected, 0, 0)
            for label, parameter, expected in zip(
                ("table", "projection", "scale"),
                (module.embed.weight, module.proj.weight, module.scale),
                gradients,
            ):
                errors["module_dispatch_" + label] = _ng_compare(
                    parameter.grad, expected, 0, 0
                )
        if name == "zero-table":
            assert torch.count_nonzero(projected.detach().cpu()) == 0
            assert (
                torch.count_nonzero(gradients[1].cpu()) == 0
                and torch.count_nonzero(gradients[2].cpu()) == 0
            )
            assert float(gradients[0].cpu().abs().sum()) > 0
        # The selected norm-smear receives base embedding PLUS ngram feature before RMS.
        base = (
            torch.randn((16, 1024, 1024), generator=generator)
            .bfloat16()
            .to(device)
            .requires_grad_()
        )
        gate = torch.linspace(-0.4, 0.6, 1024).to(device).requires_grad_()
        module.zero_grad(set_to_none=True)
        composed_feature = (
            module(native_ids)
            if device.type == "neuron"
            else module.native_forward(native_ids)
        )
        e = base + composed_feature
        e.retain_grad()
        output = (
            ns["_NormSmear"]
            .apply(e.reshape(16384, 1024), gate, 1024)
            .reshape(16, 1024, 1024)
        )
        go = torch.randn(output.shape, generator=generator).bfloat16()
        output.backward(go.to(device))
        composed_gradients = [
            p.grad.detach().clone()
            for p in (module.embed.weight, module.proj.weight, module.scale)
        ]
        composed_base_gradient, composed_gate_gradient = (
            base.grad.detach().clone(),
            gate.grad.detach().clone(),
        )
        smear = _ng_smear_reference(e, gate, go)
        errors["norm_smear_out"] = _ng_compare(output, smear[0], 0.015, 0.03)
        errors["norm_smear_de"] = _ng_compare(e.grad, smear[1], 0.025, 0.05)
        errors["norm_smear_dgate"] = _ng_compare(gate.grad, smear[2], 0.02, 0.05)
        # Independent manual composition retains the actual rounded intermediate controls.
        module.zero_grad(set_to_none=True)
        base2, gate2 = [x.detach().clone().requires_grad_() for x in (base, gate)]
        h2 = ns["_EmbeddingNki"].apply(indices, module.embed.weight)
        h2.retain_grad()
        feature2 = module.compiled_project(
            h2.reshape(16, 1024, 256), module.proj.weight, module.scale
        )
        manual = (
            ns["_NormSmear"]
            .apply((base2 + feature2).reshape(16384, 1024), gate2, 1024)
            .reshape(16, 1024, 1024)
        )
        manual.backward(go.to(device))
        errors["composed_out"] = _ng_compare(output, manual, 0, 0)
        errors["composed_base_gradient"] = _ng_compare(
            composed_base_gradient, base2.grad, 0, 0
        )
        errors["composed_gate_gradient"] = _ng_compare(
            composed_gate_gradient, gate2.grad, 0, 0
        )
        for label, parameter, expected in zip(
            ("table", "projection", "scale"),
            (module.embed.weight, module.proj.weight, module.scale),
            composed_gradients,
        ):
            errors["composed_" + label + "_gradient"] = _ng_compare(
                parameter.grad, expected, 0, 0
            )
        errors["composed_table_quantized"] = _ng_compare(
            composed_gradients[0],
            _ng_table_gradient_reference(expected_indices, h2.grad, True),
            0.005,
            0.012,
        )
        ns["synchronize"](device)
        report["cases"].append(
            dict(name=name, errors=errors, wall_seconds=time.monotonic() - started)
        )
    assert torch.equal(rng, torch.random.get_rng_state()), (
        "Fixture advanced global CPU RNG"
    )


def run_ngram_device_parity(ns, device, batch, out_dir, rank):
    """Rankzero checks once; all ranks join failure status under existing startup cap."""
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
        shape_btc_table=[16, 1024, 1024, 8192, 128],
        kernel_grid=2,
        fixture_rank=0,
        optimizer_updates=0,
        timing_scope="Before loader/first optimizer boundary; all compilation/hostreference/sync under unchanged startup cap/excess",
        limitations="Rankzero device evidence only; not64-rank gradient/hash agreement, peakmemory, speed or quality",
    )
    failed = False
    created = False
    if rank == 0:
        path = Path(out_dir) / "ngram-device-parity.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
            created = True
            with torch.enable_grad():
                _ng_check_device_rank0(ns, device, batch, report)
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
            else path.with_name("ngram-device-parity-repeat-failed.json")
        )
        with destination.open("w" if created else "x") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
        print("ngram_device_parity=" + json.dumps(report), flush=True)
    status = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
    ns["synchronize"](device)
    if int(status.cpu()[0]):
        raise RuntimeError(
            "Ngram device parity failed; preserve original JSON and driver"
        )
