"""Diagnostic capture: run this experiment's trainer for a few updates with top-level constants overridden.

Usage (under torchrun, repository root):
    torchrun --standalone --nproc_per_node=64 autoresearch/runs/43-width1536-hostmem/support/flag_bisect.py \\
        autoresearch/runs/43-width1536-hostmem/train.py HOSTMEM_CHUNK=1024 -- <trainer arguments>
Each NAME=VALUE replaces the single top-level `NAME = ...` line of the trainer source before it is
executed; `save_checkpoint` becomes a no-op, so no checkpoint is produced. The trainer still logs
its usual step lines (and, for 40, its hostmem lines). Unscored and diagnostic only; copied from
26-depth16-fast for the 40-hostmem device smoke. There, probe-1800-01 diverged from 25-depth16 from
update 5, and the logged loss at updates 10 and 20 shows which implementation path is responsible.
With BISECT_TRACE=<file.json>, rank 0 also records, for the first BISECT_TRACE_STEPS optimizer steps
(default 6), every parameter's norm before the step, 32 sampled values before the step and the norm
of its update, keyed by parameter group and position, so two captures can be compared parameter by
parameter.
With BISECT_PATCH=contiguous_grads, PackedAnvilAdamW.sync_gradients makes every Muon gradient
contiguous eagerly before the compiled `_pack_chunks`, and rank 0 prints the original gradient
strides at the first sync. With BISECT_PATCH=check_rs, the first sync also all-reduces the same
packed Muon and table inputs and every rank prints how far its reduce-scattered shard is from
the matching slice of that all-reduce. With BISECT_PATCH=sync_publish, the device is
synchronized before every training-loop fetch, so the loader's in-place copies of the next batch
into the shared input/target/compact-id buffers cannot overtake queued kernels of the step.
With BISECT_DUMP=<file.pt> plus BISECT_DUMP_RANK and BISECT_DUMP_STEP, that rank saves the exact
inputs of its packed owner update at that optimizer step (gradient chunk, master, both momentum
rails, second moments, schedule tensor) and the resulting chunk, for an offline replay.
With BISECT_PATCH=fp32_grad_rs, the packed Muon gradients are reduce-scattered in fp32 instead of
COMM_DTYPE (the weight all-gather stays COMM_DTYPE), matching the unpacked optimizer's gradient precision.
"""
import json
import os
import re
import sys
import types
from pathlib import Path

train_py = Path(sys.argv[1])
separator = sys.argv.index("--")
overrides = sys.argv[2:separator]
source = train_py.read_text()
for item in overrides:
    name, value = item.split("=", 1)
    pattern = re.compile(rf"^{re.escape(name)} = .*$", re.M)
    assert len(pattern.findall(source)) == 1, f"{name} must match exactly one top-level line"
    source = pattern.sub(f"{name} = {value}", source)
module = types.ModuleType("flag_bisect_trainer")
module.__file__ = str(train_py)
sys.modules[module.__name__] = module
sys.argv = [str(train_py), *sys.argv[separator + 1:]]
exec(compile(source, str(train_py), "exec"), module.__dict__)
module.save_checkpoint = lambda *args, **kwargs: None
trace_path = os.environ.get("BISECT_TRACE")
if trace_path and int(os.environ.get("RANK", "0")) == 0:
    trace_steps = int(os.environ.get("BISECT_TRACE_STEPS", "6"))
    records: list = []

    def traced(original):
        def step(self, *args, **kwargs):
            index = len(records)
            if index >= trace_steps:
                return original(self, *args, **kwargs)
            params = [(gi, pi, p) for gi, g in enumerate(self.param_groups) for pi, p in enumerate(g["params"])]
            before = [p.detach().float().clone() for _, _, p in params]
            out = original(self, *args, **kwargs)
            rows = []
            for (gi, pi, p), b in zip(params, before):
                after = p.detach().float()
                flat = b.reshape(-1)
                picks = flat[::max(1, flat.numel() // 32)][:32]
                rows.append({"group": gi, "kind": self.param_groups[gi]["kind"], "index": pi, "shape": list(p.shape),
                             "norm_before": b.norm().item(), "update_norm": (after - b).norm().item(),
                             "sample_before": [round(v, 7) for v in picks.cpu().tolist()]})
            records.append(rows)
            with open(trace_path, "w") as handle:
                json.dump(records, handle)
            return out
        return step

    for cls in (module.AnvilAdamW, module.PackedAnvilAdamW):
        cls.step = traced(cls.step)
if os.environ.get("BISECT_PATCH") == "contiguous_grads":
    original_sync = module.PackedAnvilAdamW.sync_gradients
    logged = []

    def sync_contiguous(self):
        mu = self._muon
        if mu is not None:
            if not logged and int(os.environ.get("RANK", "0")) == 0:
                strides = sorted({(tuple(p.shape), tuple(p.grad.stride()), p.grad.is_contiguous())
                                  for p in mu["order"] if p.grad is not None})
                print(f"flag_bisect muon grad layouts: {strides}", flush=True)
            logged.append(True)
            for p in mu["order"]:
                if p.grad is not None and not p.grad.is_contiguous():
                    p.grad = p.grad.contiguous()
        return original_sync(self)

    module.PackedAnvilAdamW.sync_gradients = sync_contiguous
if os.environ.get("BISECT_PATCH") == "check_rs":
    import torch.distributed as dist

    original_sync_rs = module.PackedAnvilAdamW.sync_gradients
    checked = []

    check_step = int(os.environ.get("BISECT_CHECK_STEP", "0"))

    def sync_checked(self):
        checked.append(True)
        if len(checked) - 1 != check_step:
            return original_sync_rs(self)
        world, rank = self.world, self.rank
        mu, tab = self._muon, self._tables
        refs = {}
        if mu is not None:
            grads = [p.grad if p.grad is not None else module.torch.zeros_like(p) for p in mu["order"]]
            ref = module._pack_chunks(grads, mu["tail_pad"], (world - mu["count"]) * mu["chunk"]).float()
            dist.all_reduce(ref, op=dist.ReduceOp.AVG)
            refs["muon"] = ref[rank * mu["chunk"]:(rank + 1) * mu["chunk"]]
        if tab is not None:
            grads = [p.grad if p.grad is not None else module.torch.zeros_like(p) for p in tab["params"]]
            ref = module._pack_tables(grads, world).float()
            dist.all_reduce(ref, op=dist.ReduceOp.AVG)
            refs["tables"] = ref.view(world, -1)[rank]
        out = original_sync_rs(self)
        module.torch.neuron.synchronize()
        report = {"rank": rank}
        if mu is not None:
            got = mu["grad"].float()
            report["muon_max_diff"] = (got - refs["muon"]).abs().max().item()
            report["muon_ref_max"] = refs["muon"].abs().max().item()
        if tab is not None:
            got = tab["grad"].float().reshape(-1)
            report["table_max_diff"] = (got - refs["tables"]).abs().max().item()
            report["table_ref_max"] = refs["tables"].abs().max().item()
        print("flag_bisect rs_check " + json.dumps(report), flush=True)
        return out

    module.PackedAnvilAdamW.sync_gradients = sync_checked
    original_step_ag = module.PackedAnvilAdamW.step
    stepped = []

    def step_checked(self):
        stepped.append(True)
        out = original_step_ag(self)
        if len(stepped) - 1 != check_step:
            return out
        module.torch.neuron.synchronize()
        mu = self._muon
        src = mu["master"].reshape(-1) if "master" in mu else module.torch.zeros(
            mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
        full = module.torch.empty(self.world * mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
        dist.all_gather_into_tensor(full, src)
        module.torch.neuron.synchronize()
        expected = full[:mu["count"] * mu["chunk"]].to(module.COMM_DTYPE).float().view(mu["count"], -1)
        live = mu["live"].float().view(mu["count"], -1)
        diff = (live - expected).abs().amax(dim=1)
        scale = expected.abs().amax(dim=1).clamp_min(1e-30)
        bad = [c for c in range(mu["count"]) if (diff[c] / scale[c]).item() > 1e-3]
        print("flag_bisect ag_check " + json.dumps({"rank": self.rank, "step": check_step, "bad_chunks": bad,
                                                    "max_rel": (diff / scale).max().item()}), flush=True)
        return out

    module.PackedAnvilAdamW.step = step_checked
if os.environ.get("BISECT_PATCH") == "sync_publish":
    original_make = module.make_stream_dataloader

    def make_synced(*args, **kwargs):
        source = original_make(*args, **kwargs)

        def fetch():
            yield next(source)
            while True:
                module.torch.neuron.synchronize()
                yield next(source)
        return fetch()

    module.make_stream_dataloader = make_synced
if os.environ.get("BISECT_PATCH") == "fp32_grad_rs":
    def pack_fp32(grads, pad, tail):
        parts = [g.reshape(-1).float() for g in grads]
        if pad:
            parts.append(module.torch.zeros(pad, dtype=module.torch.float32, device=grads[0].device))
        parts.append(module.torch.zeros(tail, dtype=module.torch.float32, device=grads[0].device))
        return module.torch.cat(parts)

    module._pack_chunks = pack_fp32
    original_setup_muon = module.PackedAnvilAdamW._setup_muon

    def setup_muon_fp32(self):
        original_setup_muon(self)
        if self._muon is not None:
            self._muon["grad"] = module.torch.zeros(self._muon["chunk"], dtype=module.torch.float32,
                                                    device=self._muon["live"].device)

    module.PackedAnvilAdamW._setup_muon = setup_muon_fp32
dump_path = os.environ.get("BISECT_DUMP")
if dump_path and int(os.environ.get("RANK", "0")) == int(os.environ.get("BISECT_DUMP_RANK", "0")):
    dump_step = int(os.environ.get("BISECT_DUMP_STEP", "0"))
    original_core = module.torch.compile(module._anvil_owner_core, backend="neuron", dynamic=False)
    calls = []

    def dumping_core(g, w, velocity, second, lr, rails):
        if len(calls) == dump_step:
            torch_ = module.torch
            saved = {"g": g.detach().cpu().clone(), "w": w.detach().float().cpu().clone(),
                     "velocity": velocity.detach().float().cpu().clone(), "second": second.detach().float().cpu().clone(),
                     "lr": lr.detach().float().cpu().clone(), "rails": rails.detach().float().cpu().clone()}
            out = original_core(g, w, velocity, second, lr, rails)
            saved["out"] = out.detach().float().cpu().clone()
            saved["w_after"] = w.detach().float().cpu().clone()
            torch_.save(saved, dump_path)
            print(f"flag_bisect dumped owner update inputs to {dump_path}", flush=True)
        else:
            out = original_core(g, w, velocity, second, lr, rails)
        calls.append(True)
        return out

    module._anvil_owner_core = dumping_core
    module._COMPILED_FNS["anvil_owner"] = dumping_core
print(f"flag_bisect overrides: {overrides or ['none']} patch: {os.environ.get('BISECT_PATCH', 'none')}", flush=True)
module.main()
