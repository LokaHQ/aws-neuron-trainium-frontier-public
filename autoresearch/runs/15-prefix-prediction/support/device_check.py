"""Accounted full-shape prefix CE gate, before loader and first optimizer update."""

import torch


class _PrefixErrors:
    """Accumulate fixed full-tensor FP64 error statistics in bounded row chunks."""

    def __init__(self, relative_l2, scaled_max):
        self.bounds = relative_l2, scaled_max
        self.squared_error = self.squared_reference = 0.0
        self.maximum_error = self.maximum_reference = 0.0

    def add(self, actual, expected):
        actual, expected = (
            actual.detach().cpu().double(),
            expected.detach().cpu().double(),
        )
        assert (
            actual.shape == expected.shape
            and torch.isfinite(actual).all()
            and torch.isfinite(expected).all()
        )
        delta = actual - expected
        self.squared_error += float(delta.square().sum())
        self.squared_reference += float(expected.square().sum())
        self.maximum_error = max(self.maximum_error, float(delta.abs().max()))
        self.maximum_reference = max(
            self.maximum_reference, float(expected.abs().max())
        )

    def finish(self):
        l2 = (self.squared_error / max(self.squared_reference, 1e-60)) ** 0.5
        maximum = self.maximum_error / max(self.maximum_reference, 1e-30)
        assert l2 <= self.bounds[0] and maximum <= self.bounds[1], (
            l2,
            maximum,
            self.bounds,
        )
        return dict(relative_l2=l2, scaled_max=maximum)


def _prefix_reference_rows(logits, primary, auxiliary, valid, coefficient, cap):
    """Independent FP64 shared-normalizer CE and derivative on actual BF16 inputs."""
    raw = logits.detach().cpu().double()
    targets, aux, mask = (
        primary.cpu().long(),
        auxiliary.cpu().long(),
        valid.cpu().double(),
    )
    tanh = torch.tanh(raw / cap)
    capped = cap * tanh
    lse = capped.logsumexp(-1)
    loss = lse - capped.gather(1, targets[:, None]).reshape(-1)
    loss += coefficient * mask * (lse - capped.gather(1, aux[:, None]).reshape(-1))
    derivative = capped.softmax(-1) * (1 + coefficient * mask[:, None])
    derivative.scatter_add_(
        1, targets[:, None], -torch.ones_like(targets[:, None], dtype=torch.float64)
    )
    derivative.scatter_add_(1, aux[:, None], (-coefficient * mask)[:, None])
    derivative *= 1 - tanh.square()
    return loss, lse, derivative


def _prefix_check_device_rank0(ns, device, batch, model, report):
    """Exercise N16384/V32768 raw BF16 loss, gradients and actual head/wrapper."""
    import time

    assert batch == 16 and ns["_NKI_AVAILABLE"] and ns["LOGIT_SOFTCAP"] == 10.0
    assert model.prefix_table.shape == (32768,) and model.compiled_head is not None
    rows, columns, width, cap = 16384, 32768, 1024, ns["LOGIT_SOFTCAP"]
    rng = torch.random.get_rng_state().clone()
    generator = torch.Generator().manual_seed(157)
    # Generate BF16 directly to avoid a temporary full FP32 logits matrix.
    logits_cpu = torch.randn(rows, columns, generator=generator, dtype=torch.bfloat16)
    logits_cpu.mul_(4.0)
    primary_cpu = torch.randint(
        columns, (rows,), generator=generator, dtype=torch.int32
    )
    table_cpu = model.prefix_table.detach().cpu()
    auxiliary_cpu = table_cpu[primary_cpu.long()].clamp_min(0).int()
    valid_cpu = (table_cpu[primary_cpu.long()] >= 0).float()
    report["cases"] = []
    for case in ["mapped-random", "duplicate-saturated", "all-missing-zero"]:
        started = time.monotonic()
        raw = (
            logits_cpu
            if case == "mapped-random"
            else logits_cpu * 8
            if case == "duplicate-saturated"
            else torch.zeros_like(logits_cpu)
        )
        aux = primary_cpu.clone() if case == "duplicate-saturated" else auxiliary_cpu
        valid = torch.zeros_like(valid_cpu) if case == "all-missing-zero" else valid_cpu
        native = raw.to(device)
        y, a, mask = [x.to(device) for x in (primary_cpu, aux, valid)]
        for coefficient in [0.0, 0.25]:
            weight = torch.tensor([coefficient], dtype=torch.float32, device=device)
            loss, lse = ns["softcap_prefix_ce_fwd"](
                native, y, a, mask, weight, cap, mode="tanh"
            )
            dz = ns["softcap_prefix_ce_bwd"][2](
                native,
                y,
                a,
                mask,
                weight,
                lse,
                torch.tensor([1 / rows], device=device),
                cap,
            )
            ns["synchronize"](device)
            loss_cpu, lse_cpu, dz_cpu = [x.detach().cpu() for x in (loss, lse, dz)]
            errors = dict(
                loss=_PrefixErrors(2e-5, 5e-5),
                lse=_PrefixErrors(2e-5, 5e-5),
                gradient=_PrefixErrors(0.006, 0.012),
            )
            for begin in range(0, rows, 128):
                end = begin + 128
                reference = _prefix_reference_rows(
                    raw[begin:end],
                    primary_cpu[begin:end],
                    aux[begin:end],
                    valid[begin:end],
                    coefficient,
                    cap,
                )
                errors["loss"].add(loss_cpu[begin:end].reshape(-1), reference[0])
                errors["lse"].add(lse_cpu[begin:end].reshape(-1), reference[1])
                errors["gradient"].add(
                    dz_cpu[begin:end], (reference[2] / rows).bfloat16()
                )
            measured = {name: error.finish() for name, error in errors.items()}
            if coefficient == 0:
                control_loss, control_lse = ns["softcap_ce_fwd"][2](
                    native, y, cap, mode="tanh"
                )
                control_gradient = ns["softcap_ce_bwd"][2](
                    native, y, control_lse, torch.tensor([1 / rows], device=device), cap
                )
                parent_loss, parent_gradient = (
                    _PrefixErrors(0.0, 0.0),
                    _PrefixErrors(0.006, 0.012),
                )
                parent_loss.add(loss_cpu, control_loss)
                # Bound CPU temporary size when comparing full gradient matrices.
                for begin in range(0, rows, 128):
                    parent_gradient.add(
                        dz_cpu[begin : begin + 128],
                        control_gradient[begin : begin + 128],
                    )
                measured["weight_zero_parent_loss"] = parent_loss.finish()
                measured["weight_zero_parent_gradient"] = parent_gradient.finish()
                del control_gradient, control_loss, control_lse
            report["cases"].append(
                dict(
                    name=case,
                    coefficient=coefficient,
                    errors=measured,
                    wall_seconds=time.monotonic() - started,
                )
            )
            del dz, dz_cpu, loss, lse, loss_cpu, lse_cpu
        del native
    del logits_cpu, raw
    # Exercise the same compiled BF16 head and custom autograd path as actual training.
    # Sparse host fixture operands make the independent control inexpensive; native
    # compiled GEMM still has full N16384/C1024/V32768 shape and work.
    x_cpu = torch.zeros(rows, width, dtype=torch.bfloat16)
    x_cpu[:, :8] = torch.randn(rows, 8, generator=generator).bfloat16()
    head_cpu = torch.zeros(columns, width, dtype=torch.float32)
    head_cpu[:, :8] = (torch.randn(columns, 8, generator=generator) * 0.1).bfloat16()
    x = x_cpu.to(device).requires_grad_()
    head = head_cpu.to(device).requires_grad_()
    projected = model.compiled_head(x.reshape(16, 1024, width), head).reshape(
        rows, columns
    )
    projected.retain_grad()
    coefficient = torch.tensor([0.25], device=device)
    actual = ns["prefix_objective"](
        projected, primary_cpu.to(device), model.prefix_table, coefficient, native=True
    )
    coefficient.zero_()  # The saved coefficient must remain .25 for this backward.
    actual.backward()
    observed_loss = float(actual.detach().cpu())
    gradient = projected.grad.detach().cpu()
    row_losses = []
    error = _PrefixErrors(0.006, 0.012)
    for begin in range(0, rows, 128):
        end = begin + 128
        raw = projected[begin:end].detach().cpu()
        loss, _, dz = _prefix_reference_rows(
            raw,
            primary_cpu[begin:end],
            auxiliary_cpu[begin:end],
            valid_cpu[begin:end],
            0.25,
            cap,
        )
        row_losses.append(loss.sum())
        error.add(gradient[begin:end], (dz / rows).bfloat16())
    expected_loss = float(torch.stack(row_losses).sum() / rows)
    assert abs(observed_loss - expected_loss) <= 5e-5 * max(abs(expected_loss), 1e-30)
    assert torch.isfinite(x.grad).all() and torch.isfinite(head.grad).all()
    # Repeat through the same head, with the explicitly launched kernel derivative.
    xx = x_cpu.to(device).requires_grad_()
    ww = head_cpu.to(device).requires_grad_()
    repeated = model.compiled_head(xx.reshape(16, 1024, width), ww).reshape(
        rows, columns
    )
    _, lse = ns["softcap_prefix_ce_fwd"](
        repeated.detach(),
        primary_cpu.to(device),
        auxiliary_cpu.to(device),
        valid_cpu.to(device),
        torch.tensor([0.25], device=device),
        cap,
        mode="tanh",
    )
    manual_gradient = ns["softcap_prefix_ce_bwd"][2](
        repeated.detach(),
        primary_cpu.to(device),
        auxiliary_cpu.to(device),
        valid_cpu.to(device),
        torch.tensor([0.25], device=device),
        lse,
        torch.tensor([1 / rows], device=device),
        cap,
    )
    repeated.backward(manual_gradient)
    exact = {}
    for name, first, second in [
        ("head_logits", projected, repeated),
        ("head_input_gradient", x.grad, xx.grad),
        ("head_weight_gradient", head.grad, ww.grad),
        ("wrapper_gradient", projected.grad, manual_gradient),
    ]:
        comparison = _PrefixErrors(0.0, 0.0)
        for begin in range(0, first.shape[0], 128):
            comparison.add(first[begin : begin + 128], second[begin : begin + 128])
        exact[name] = comparison.finish()
    report["cases"].append(
        dict(
            name="actual-compiled-head-and-wrapper",
            loss_scaled_error=abs(observed_loss - expected_loss)
            / max(abs(expected_loss), 1e-30),
            gradient=error.finish(),
            exact_composition=exact,
        )
    )
    assert torch.equal(rng, torch.random.get_rng_state()), (
        "Fixture advanced global CPU RNG"
    )
    model.zero_grad(set_to_none=True)
    ns["synchronize"](device)


def run_prefix_device_parity(ns, device, batch, model, out_dir, rank):
    """All ranks join one rankzero gate under the unchanged startup cap/excess."""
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
        shape_nvc=[16384, 32768, 1024],
        kernel_grid=2,
        fixture_rank=0,
        optimizer_updates=0,
        timing_scope="Before loader/first optimizer boundary; compilation/FP64 hostreference/synchronization included unchanged startup cap/excess",
        limitations="Rankzero evidence only; not64rank gradient/hash agreement, peakmemory, speed or quality",
    )
    failed = created = False
    if rank == 0:
        path = Path(out_dir) / "prefix-device-parity.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
            created = True
            with torch.enable_grad():
                _prefix_check_device_rank0(ns, device, batch, model, report)
            report["status"] = "passed"
        except Exception as exc:
            import traceback

            failed = True
            report.update(
                status="failed", error=repr(exc), traceback=traceback.format_exc()
            )
        report["wall_seconds"] = time.monotonic() - started
        destination = (
            path
            if created
            else path.with_name("prefix-device-parity-repeat-failed.json")
        )
        with destination.open("w" if created else "x") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
        print("prefix_device_parity=" + json.dumps(report), flush=True)
    flag = torch.tensor([int(failed)], dtype=torch.int32, device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    ns["synchronize"](device)
    if int(flag.cpu()[0]):
        raise RuntimeError(
            "Prefix device parity failed; preserve original JSON and driver"
        )
