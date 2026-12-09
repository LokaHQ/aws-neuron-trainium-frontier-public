"""Single-core device check of 41-width1536's training path against 33's, calibrated on 33's known-good shapes.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/41-width1536/support/device_check_width.py RECEIPT.json [--batch 4]
The batch must give each of the two LNC2 programs a multiple of 2,048 rows (head_ce_fwd's row block): batch 2
leaves the fused head loss at zero (devcheck-01's control result). Batch 4 is the smallest valid size.

Unscored diagnostic: no training update, checkpoint or scorer.
  model  The full training forward and backward (NKI glue, FP8 QKV/MLP, compiled islands, fused head) runs
         once on the device for 33 (16 x 1024) and 41 (20 x 1536) on the same tokens. Each is compared with its
         own CPU fp32 eager forward and backward. Zero-initialized output projections and n-gram tables get
         small random weights first, so every gradient path carries signal. The loss must agree with CPU, and
         every parameter family's worst relative L2 gradient error at 41 must stay within twice 33's, plus 0.01.
         33 is the calibration: its kernels trained 33's 4-hour run.
  graphs The two depth/width-dependent compiled graphs, `_fp8_prep_all` and `_pack_chunks` (26-depth16-fast found
         bugs in both), are compared with their eager results at 41's shapes, including the padded last owner chunk.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
WORLD = 64
FAMILIES = ("attn.c_qkv", "attn.c_proj", "mlp.c_fc", "mlp.c_proj", "wte", "lm_head", "value_embeds", "ngram_embeds")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def family(name: str) -> str:
    return next((f for f in FAMILIES if f in name), "scalars")


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    den = b.norm().item()
    return (a - b).norm().item() / den if den > 0 else (0.0 if a.norm().item() == 0 else float("inf"))


def build(t, gen_seed: int):
    t.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(42)
    model = t.GPT(t.build_config())
    model.init_weights()
    g = torch.Generator().manual_seed(gen_seed)
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0.0, 0.02, generator=g)
            block.mlp.c_proj.weight.normal_(0.0, 0.02, generator=g)
        for ng in model.ngram_embeds:
            ng.weight.normal_(0.0, 0.1, generator=g)
    return model


def model_case(t, dev, x, y, bf16_floor: bool = False) -> dict:
    cpu = build(t, 5)
    devm = copy.deepcopy(cpu)
    cpu.float().train()
    t0 = time.time()
    loss_cpu = cpu(x, y)
    loss_cpu.backward()
    cpu_s = time.time() - t0
    t.COMPUTE_DTYPE = torch.bfloat16
    devm.to(dev).train()
    t.install_compiled_islands(devm)
    t0 = time.time()
    loss_dev = devm(x.to(dev), y.to(dev))
    loss_dev.backward()
    t.synchronize(dev)
    dev_s = time.time() - t0
    worst: dict[str, float] = {}
    missing = []
    scalars: dict[str, float] = {}
    for (name, p), (_, q) in zip(devm.named_parameters(), cpu.named_parameters()):
        if q.grad is None:
            continue
        if p.grad is None:
            missing.append(name)
            continue
        f = family(name)
        e = rel_l2(p.grad, q.grad)
        worst[f] = max(worst.get(f, 0.0), e)
        if f == "scalars":
            scalars[name] = e
    t.remove_compiled_islands(devm)
    out = {"loss_cpu_fp32": loss_cpu.item(), "loss_device": loss_dev.item(),
           "loss_abs_diff": abs(loss_cpu.item() - loss_dev.item()), "grad_rel_l2_worst_by_family": worst,
           "scalar_params_rel_l2": scalars, "params_missing_device_grad": missing,
           "cpu_seconds": cpu_s, "device_first_call_seconds": dev_s}
    if bf16_floor:
        # The same forward/backward on CPU with the whole model in bf16 (no kernels): a rounding floor for
        # each scalar gradient. Stricter than the device, which keeps fp32 parameters.
        try:
            ref = build(t, 5)
            t.COMPUTE_DTYPE = torch.bfloat16
            ref.to(torch.bfloat16).train()
            ref(x, y).backward()
            out["scalar_params_cpu_bf16_rel_l2"] = {
                n: rel_l2(p.grad, q.grad) for (n, p), (_, q) in zip(ref.named_parameters(), cpu.named_parameters())
                if n in scalars}
        except Exception as exc:  # noqa: BLE001  diagnostic only; keep the device results
            out["scalar_params_cpu_bf16_error"] = repr(exc)[:500]
        finally:
            t.COMPUTE_DTYPE = torch.float32
    return out


def compare(eager, compiled) -> dict:
    a = [v.detach().cpu().float() for v in tree_flatten(eager)[0]]
    b = [v.detach().cpu().float() for v in tree_flatten(compiled)[0]]
    assert len(a) == len(b), (len(a), len(b))
    worst = max(((u - v).abs().max().item() / (u.abs().max().item() or 1.0)) for u, v in zip(a, b))
    return {"outputs": len(a), "max_rel": worst, "bitwise_equal": all(torch.equal(u, v) for u, v in zip(a, b))}


def graphs_case(t, dev) -> dict:
    gen = torch.Generator().manual_seed(0)
    depth, c = t.DEPTH, t.N_EMBD

    def mats(shape):
        return [(torch.randn(*shape, generator=gen) * 0.02 * (1 + i)).to(dev) for i in range(depth)]
    qkv, fc, proj, attn = mats((3 * c, c)), mats((3 * c, c)), mats((c, 3 * c)), mats((c, c))
    eager = t._fp8_prep_all(qkv, fc, proj, attn)
    compiled = torch.compile(t._fp8_prep_all, backend="neuron", dynamic=False)(qkv, fc, proj, attn)
    out = {"fp8_prep_all": compare(eager, compiled)}
    t.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(42)
    model = t.GPT(t.build_config())
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        mu = model.setup_optimizer()._muon
    finally:
        t._dp_world_rank = real
    shapes = [tuple(p.shape) for p in mu["order"]]
    tail = (WORLD - mu["count"]) * mu["chunk"]
    grads = [(torch.randn(*s, generator=gen) * 1e-3).to(dev) for s in shapes]
    eager = t._pack_chunks(grads, mu["tail_pad"], tail)
    compiled = torch.compile(t._pack_chunks, backend="neuron", dynamic=False)(grads, mu["tail_pad"], tail)
    out["pack_chunks"] = compare(eager, compiled)
    out["pack_chunks"].update(chunks=mu["count"], chunk=mu["chunk"], tail_pad=mu["tail_pad"], tensors=len(shapes))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("receipt")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--bf16-floor", action="store_true",
                    help="also measure each scalar gradient's CPU bf16-compute error (no kernels)")
    args = ap.parse_args()
    import torch_neuronx  # noqa: F401  (registers the neuron device and compile backend)
    dev = torch.device("neuron")
    torch.set_num_threads(min(32, torch.get_num_threads()))
    t = load("candidate41", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    gen = torch.Generator().manual_seed(1)
    x = torch.randint(0, 32768, (args.batch, 1024), generator=gen, dtype=torch.int32)
    y = torch.randint(0, 32768, (args.batch, 1024), generator=gen, dtype=torch.int32)
    receipt = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "batch": args.batch,
               "train_sha256": digest(RUN / "train.py"), "control_train_sha256": digest(CONTROL / "train.py")}
    receipt["control33"] = model_case(c, dev, x, y, args.bf16_floor)
    print("DEVCHECK-WIDTH control33 " + json.dumps(receipt["control33"]), flush=True)
    receipt["candidate41"] = model_case(t, dev, x, y, args.bf16_floor)
    print("DEVCHECK-WIDTH candidate41 " + json.dumps(receipt["candidate41"]), flush=True)
    receipt["graphs41"] = graphs_case(t, dev)
    print("DEVCHECK-WIDTH graphs41 " + json.dumps(receipt["graphs41"]), flush=True)
    ref, cand = receipt["control33"], receipt["candidate41"]
    bound = {f: 2 * ref["grad_rel_l2_worst_by_family"].get(f, 0.0) + 0.01 for f in cand["grad_rel_l2_worst_by_family"]}
    failures = [f for f, v in cand["grad_rel_l2_worst_by_family"].items() if not v <= bound[f]]
    if cand["params_missing_device_grad"]:
        failures.append("missing device gradients")
    if not cand["loss_abs_diff"] <= 2 * ref["loss_abs_diff"] + 0.02:
        failures.append("loss")
    g = receipt["graphs41"]
    if not (g["pack_chunks"]["bitwise_equal"] and g["fp8_prep_all"]["max_rel"] <= 1e-2):
        failures.append("compiled graphs")
    receipt.update(bounds=bound, failures=failures, passed=not failures,
                   finished_at_utc=datetime.now(timezone.utc).isoformat())
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"DEVCHECK-WIDTH {'PASS' if not failures else 'FAIL ' + ', '.join(failures)}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
