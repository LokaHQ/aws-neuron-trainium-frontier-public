"""Full-shape selected-tier FP8 wgrad gate, embedded before training data loading."""

import torch


def _wgrad_compare(actual, reference, relative_l2, scaled_max):
    """Check finite values and fixed scale-aware tolerances, including exact zeros."""
    actual, reference = actual.detach().cpu().double(), reference.detach().cpu().double()
    assert actual.shape == reference.shape
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    delta = actual - reference
    l2 = float(delta.norm()) / max(float(reference.norm()), 1e-30)
    maximum = float(delta.abs().max()) / max(float(reference.abs().max()), 1e-30)
    assert l2 <= relative_l2 and maximum <= scaled_max, (l2, maximum)
    return {"relative_l2": l2, "scaled_max": maximum}


def _wgrad_cpu_quantize(value, multiplier):
    """Independent shared finite-range oracle; legacy E4M3 and OCP agree below 240."""
    scaled = value.float() * multiplier.float()
    assert torch.isfinite(scaled).all() and float(scaled.abs().max()) <= 240.001
    return scaled.clamp(-240, 240).to(torch.float8_e4m3fn).float()


def _wgrad_decode_bytes(bits):
    """Independent legacy E4M3 byte decoding; never reinterpret through Torch FP8."""
    assert bits.dtype == torch.uint8
    magnitude = (bits & 127).to(torch.int32)
    assert bool((magnitude < 120).all()), 'Nonfinite legacy encoding'
    exponent, mantissa = magnitude // 8, magnitude % 8
    value = torch.where(exponent == 0, mantissa.double() * 2.0**-9,
                        (1 + mantissa.double() / 8) * torch.pow(2.0, exponent.double() - 7))
    return torch.where((bits & 128) != 0, -value, value).float()


def _wgrad_check_operands(ns, device, x, dy, r, dh):
    """Exercise native quantizer-to-matmul handoff without any dtype recast."""
    post, scales = ns["_COMPILED_FP8_BWD"](dy, x, r, dh)
    ns["synchronize"](device)
    operands = (x, dy, post, dh)
    cpu = [value.detach().cpu() for value in operands]
    expected_scales = torch.stack([240.0 / value.float().abs().amax().clamp_min(1e-12) for value in cpu])
    scales_cpu = scales.detach().cpu()
    errors = {"scales": _wgrad_compare(scales_cpu[:4], expected_scales, 1e-5, 1e-5),
              "post": _wgrad_compare(cpu[2], (r.detach().cpu() * r.detach().cpu()), 0, 0)}
    q = [ns["fp8_wgrad_quantize"][2](value, scales, index) for index, value in enumerate(operands)]
    # Do not cast these device byte tensors: the native framework handoff is part
    # of the test. CPU decoding below is only observation/reference construction.
    assert all(value.dtype == torch.uint8 for value in q), "Native byte return rejected or changed dtype"
    actual = [ns["fp8_wgrad_matmul"][2](q[3], q[0], scales, 0),
              ns["fp8_wgrad_matmul"][2](q[1], q[2], scales, 1)]
    ns["synchronize"](device)
    q_cpu = [_wgrad_cpu_quantize(value, scales_cpu[index]) for index, value in enumerate(cpu)]
    for index in range(4):
        errors[f"quantized_operand_{index}"] = _wgrad_compare(_wgrad_decode_bytes(q[index].detach().cpu()), q_cpu[index], 0.005, 0.012)
    for index, (left, right) in enumerate(((3, 0), (1, 2))):
        # FP64 contraction is independent of NKI accumulation order. Compare the
        # declared BF16-rounded result, then report precision loss separately.
        reference = ((q_cpu[left].double().T @ q_cpu[right].double()) * scales_cpu[4 + index].double()).bfloat16().float()
        unquantized = cpu[left].double().T @ cpu[right].double()
        errors[f"dw{index + 1}_quantized"] = _wgrad_compare(actual[index], reference, 0.005, 0.012)
        errors[f"dw{index + 1}_unquantized"] = _wgrad_compare(actual[index], unquantized, 0.08, 0.15)
    return actual, errors


def _wgrad_check_device_rank0(ns, device, batch, report):
    """Check full native shapes and the actual unchanged-forward/dgrad wrapper."""
    import time

    assert batch == 16 and ns["N_EMBD"] == 1024 and ns["SEQ_LEN"] == 1024
    assert ns["MLP_FP8"] and ns["_NKI_AVAILABLE"]
    generator = torch.Generator(device="cpu").manual_seed(42)
    n, c, h = 16384, 1024, 3072
    report["cases"] = []
    # Exercise every finite legacy byte, including signed zero and subnormals.
    # These are exactly representable BF16 inputs at unit scale: byte equality
    # tests storage transport separately from approximate matmul numerics.
    bits = torch.arange(n * c, dtype=torch.int64).remainder(240)
    bits = torch.where(bits < 120, bits, bits + 8).to(torch.uint8).reshape(n, c)
    values = _wgrad_decode_bytes(bits).bfloat16().to(device)
    unit_scales = torch.ones(6, dtype=torch.float32, device=device)
    transported = ns["fp8_wgrad_quantize"][2](values, unit_scales, 0)
    ns["synchronize"](device)
    assert transported.dtype == torch.uint8
    observed_bytes = transported.detach().cpu()
    mismatch = observed_bytes != bits
    # Failure evidence only; exact equality and all numeric bounds stay unchanged.
    if bool(mismatch.any()):
        pairs = torch.stack((bits[mismatch].long(), observed_bytes[mismatch].long()), dim=1)
        unique, counts = torch.unique(pairs, dim=0, return_counts=True)
        report["byte_mismatch"] = {
            "count": int(mismatch.sum()),
            "pairs": [{"expected": int(pair[0]), "actual": int(pair[1]), "count": int(count)}
                      for pair, count in zip(unique, counts, strict=True)],
            "input_signbits_preserved": bool(torch.equal(torch.signbit(values.detach().cpu()), (bits & 128) != 0)),
        }
    assert torch.equal(observed_bytes, bits), "Legacy byte transport changed encoding"
    report["finite_byte_roundtrip"] = {"encodings": 240, "exact": True,
                                      "signed_zero_subnormals_extremes": True}
    del bits, values, unit_scales, transported
    for name in ("random", "zero", "structured"):
        started = time.monotonic()
        if name == "random":
            cpu = [torch.randn(n, width, generator=generator).bfloat16() for width in (c, c, h, h)]
            cpu[2].abs_()
        elif name == "zero":
            cpu = [torch.zeros(n, width, dtype=torch.bfloat16) for width in (c, c, h, h)]
        else:
            # Distinct feature/token patterns catch swapped operands and packing.
            cpu = [(((torch.arange(n).view(-1, 1) % 7 - 3) *
                     (torch.arange(width).view(1, -1) % 5 - 2)).float() / 8).bfloat16()
                   for width in (c, c, h, h)]
            cpu[2].abs_()
        values = [value.to(device) for value in cpu]
        actual, errors = _wgrad_check_operands(ns, device, *values)
        report["cases"].append({"name": name, "errors": errors, "wall_seconds": time.monotonic() - started})
        del values, actual, cpu
    # Actual _Fp8Mlp autograd, with the parent's real FP8 forward and dgrad.
    # Repeated controls use identical operands; they do not perform optimizer work.
    x_cpu = (torch.randn(n, c, generator=generator) * 0.2).bfloat16()
    resid_cpu = (torch.randn(n, c, generator=generator) * 0.2).bfloat16()
    w1_cpu = torch.randn(h, c, generator=generator) * 0.01
    w2_cpu = torch.randn(c, h, generator=generator) * 0.01
    g = torch.randn(n, c, generator=generator).bfloat16().to(device)
    x, resid, w1, w2 = [value.to(device).requires_grad_() for value in (x_cpu, resid_cpu, w1_cpu, w2_cpu)]
    w1b, w2b, weight_scales = ns["_COMPILED_FP8_PREP"](w1.detach(), w2.detach())
    expected_y, r = ns["mlp8_fwd"][2](x.detach(), resid.detach(), w1b, w2b, weight_scales)
    expected_dx, dh = ns["mlp8_bwd"][2](g, r, w1b, w2b, weight_scales)
    expected_dw, errors = _wgrad_check_operands(ns, device, x.detach(), g, r, dh)
    wrapped = ns["_Fp8Mlp"].apply(x, resid, w1, w2)
    wrapped.backward(g)
    ns["synchronize"](device)
    for name, value, expected in (("forward", wrapped, expected_y), ("dx", x.grad, expected_dx),
                                  ("residual", resid.grad, g), ("dw1", w1.grad, expected_dw[0]),
                                  ("dw2", w2.grad, expected_dw[1])):
        errors["wrapper_" + name] = _wgrad_compare(value, expected, 0, 0)
    report["wrapper"] = errors


def run_fp8_wgrad_device_parity(ns, device, batch, out_dir, rank):
    """Run once during startup and propagate any fixture failure to all ranks.

    Args:
        ns: Actual rendered trainer namespace with selected compiled islands.
        device: Initialized rank device.
        batch: Selected per-rank batch, required to be sixteen.
        out_dir: Attempt output directory, retained during normal handoff.
        rank: Distributed rank; rank zero performs the full-shape fixture.
    """
    import json
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    if device.type != "neuron":
        return
    started = time.monotonic()
    failed = False
    report = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "shape_nch": [16384, 1024, 3072], "kernel_grid": 2, "fixture_rank": 0, "transport": "uint8 storage view, legacy FP8 consumer view",
              "optimizer_updates": 0, "timing_scope": "Before first optimizer boundary; existing startup cap and excess charging apply",
              "limitations": "Rank-zero device fixture, not64-rank gradient/hash agreement, peak memory or speed evidence"}
    if rank == 0:
        path = Path(out_dir) / "fp8-wgrad-device-parity.json"
        created = False
        rng_before = torch.random.get_rng_state().clone()
        try:
            with path.open("x") as handle:
                handle.write(json.dumps(report, indent=2) + "\n")
            created = True
            with torch.enable_grad():
                _wgrad_check_device_rank0(ns, device, batch, report)
            assert torch.equal(torch.random.get_rng_state(), rng_before), "Fixture advanced global CPU RNG"
            report["status"] = "passed"
        except Exception as exc:
            report["status"], report["error"] = "failed", repr(exc)
            failed = True
        report["wall_seconds"] = time.monotonic() - started
        destination = path if created else path.with_name("fp8-wgrad-device-parity-repeat-failed.json")
        with destination.open("w" if created else "x") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
        print("fp8_wgrad_device_parity=" + json.dumps(report), flush=True)
    status = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
    ns["synchronize"](device)
    if int(status.cpu()[0]):
        raise RuntimeError("FP8 wgrad device parity failed; retained fixture and driver evidence")
