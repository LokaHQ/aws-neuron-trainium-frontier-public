"""Inspect real updates only; no synthetic optimizer work or RNG use."""


class ArchitecturalTrainingDiagnostics:
    """Check early real gradients, native Adam moments and finite gate state."""

    def __init__(self, ns, model, optimizer, device, rank, out_dir):
        from pathlib import Path

        self.ns, self.model, self.optimizer = ns, model, optimizer
        self.device, self.rank = device, rank
        self.path = Path(out_dir) / "architectural-training-diagnostics.jsonl"
        self.before_state = None
        if rank == 0:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("x") as stream:
                stream.write(
                    '{"event":"initialized","real_update_limit":128,"Adam_reference_updates":5,"extra_optimizer_updates":0}\n'
                )

    def _status(self, step, phase, callback):
        import json
        import traceback
        import torch

        failed, report = False, dict(step=step, phase=phase, rank=self.rank)
        try:
            callback(report)
        except Exception as exc:
            failed = True
            report.update(error=repr(exc), traceback=traceback.format_exc())
            # Preserve the small state needed to diagnose the original missing evidence.
            snapshot = dict(
                step=step,
                phase=phase,
                rank=self.rank,
                parameters={
                    n: p.detach().cpu()
                    for n, p in self.model.architectural_gate.named_parameters()
                },
                gradients={
                    n: None if p.grad is None else p.grad.detach().cpu()
                    for n, p in self.model.architectural_gate.named_parameters()
                },
                optimizer_entries=[
                    dict(name=n, moment1=m.detach().cpu(), moment2=v.detach().cpu(), step=group["_state"]["step"])
                    for group in self.optimizer._adamw_groups if group.get("architectural_gate_precision")
                    for p, m, v in group.get("_state", {}).get("entries", [])
                    for n, q in self.model.architectural_gate.named_parameters() if p is q
                ],
                before_state=[dict(parameter=before, gradient=grad, moment1=m, moment2=v,
                                   lr=lr, betas=betas, eps=eps, decay=decay, event=event)
                              for p, before, grad, m, v, lr, betas, eps, decay, event in (self.before_state or [])],
                coefficients=getattr(
                    self.model, "_ag_last_coefficients", torch.empty(0)
                )
                .detach()
                .cpu(),
            )
            with self.path.with_name(
                f"architectural-failure-step{step}-{phase}-rank{self.rank}.pt"
            ).open("xb") as stream:
                torch.save(snapshot, stream)
        if self.rank == 0 or failed:
            destination = (
                self.path
                if self.rank == 0
                else self.path.with_name(
                    f"architectural-training-diagnostics-rank{self.rank}.jsonl"
                )
            )
            with destination.open("a") as stream:
                stream.write(json.dumps(report) + "\n")
        flag = torch.tensor([int(failed)], dtype=torch.int32, device=self.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        self.ns["synchronize"](self.device)
        if int(flag.cpu()[0]):
            raise RuntimeError(
                f"Architectural real-training diagnostics failed at step{step}/{phase}"
            )

    def before(self, step):
        """Capture synchronized real gradients and previous real optimizer state."""
        import torch

        if step >= 128:
            return

        def check(report):
            gate = self.model.architectural_gate
            values = {}
            for name, parameter in gate.named_parameters():
                assert parameter.grad is not None, f"Missing gate gradient: {name}"
                gradient = parameter.grad.detach().cpu().float()
                assert torch.isfinite(gradient).all(), (
                    f"Nonfinite gate gradient: {name}"
                )
                values[name] = dict(
                    gradient_l2=float(gradient.norm()),
                    gradient_max=float(gradient.abs().max()),
                )
            coefficients = self.model._ag_last_coefficients.detach().cpu().float()
            assert torch.isfinite(coefficients).all(), "Nonfinite skip coefficients"
            report.update(
                parameters=values,
                gate_min=float(coefficients.min()),
                gate_max=float(coefficients.max()),
                gate_mean=float(coefficients.mean()),
            )
            if self.rank == 0 and step < 5:
                states = []
                ids = {id(p) for p in gate.parameters()}
                for group in self.optimizer._adamw_groups:
                    if not any(id(p) in ids for p in group["params"]):
                        continue
                    state = group.get("_state")
                    entries = (
                        state["entries"]
                        if state
                        else [
                            (p, torch.zeros_like(p), torch.zeros_like(p))
                            for p in group["params"]
                        ]
                    )
                    for p, m, v in entries:
                        states.append(
                            (
                                p,
                                *[
                                    t.detach().cpu().float().clone()
                                    for t in (p, p.grad, m, v)
                                ],
                                group["lr"],
                                group["betas"],
                                group["eps"],
                                group["weight_decay"],
                                (state["step"] if state else 0) + 1,
                            )
                        )
                assert len(states) == 4, "Every new parameter must appear exactly once"
                self.before_state = states

        self._status(step, "before_real_optimizer", check)

    def after(self, step):
        """Compare actual first-five native updates; monitor finite parameters through128."""
        import torch

        if step >= 128:
            return

        def check(report):
            for name, p in self.model.architectural_gate.named_parameters():
                assert torch.isfinite(p.detach().cpu()).all(), (
                    f"Nonfinite gate parameter: {name}"
                )
            if self.rank == 0 and step < 5:
                errors = []
                for (
                    p,
                    before,
                    grad,
                    m,
                    v,
                    lr,
                    betas,
                    eps,
                    decay,
                    event,
                ) in self.before_state:
                    b1, b2 = betas
                    # Independent FP64 arithmetic over actual pre-update FP32 states.
                    em = (m.double() * b1 + grad.double() * (1 - b1)).float()
                    ev = (v.double() * b2 + grad.double().square() * (1 - b2)).float()
                    expected = (
                        before.double() * (1 - lr * decay)
                        - lr
                        * (em.double() / (1 - b1**event))
                        / ((ev.double() / (1 - b2**event)).sqrt() + eps)
                    ).float()
                    group = next(
                        g
                        for g in self.optimizer._adamw_groups
                        if any(q is p for q in g["params"])
                    )
                    _, am, av = next(e for e in group["_state"]["entries"] if e[0] is p)
                    errors.append(
                        dict(
                            parameter=self.ns["_ag_compare"](p, expected, 5e-6, 2e-5),
                            moment1=self.ns["_ag_compare"](am, em, 1e-5, 3e-5),
                            moment2=self.ns["_ag_compare"](av, ev, 1e-5, 3e-5),
                        )
                    )
                report["actual_Adam_reference_errors"] = errors
                self.before_state = None

        self._status(step, "after_real_optimizer", check)
