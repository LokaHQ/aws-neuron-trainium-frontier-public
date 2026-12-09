"""CPU checks for 110-moe-steptime-104 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0).

source:    train.py is exactly run 104's source (669ee78e...) with support/port110.py's anchored edits; inference.py is 104's.
registry:  run 104's own optimizer check (support/check_optimizer104.py: direct-gradient banks, interior padding, the
           reduce-scatter of identical replicas) passes on this source; its fixture has single-unit matrices only, so its
           expert packing (14 chunks, 2 padded) is unchanged.
spanning:  (C1) a shared bank with 3-unit matrices (QKV-like) next to 1-unit ones packs into one-unit chunks: each 3-unit
           matrix's live data and gradient view cover three consecutive chunks, every chunk's owner has the bank's group,
           no padding, and every rank owning a chunk holds exactly that unit's master; the same bank on run 104's source
           packs into 3-unit chunks.
per-unit:  (C1) _anvil_tensor_core on a batch of three units equals three one-unit calls bitwise (fp32 on the CPU), for
           tall, square and wide units: an owner of one unit computes what the owner of all three did.
head prep: (C2) the chunked head's per-chunk norm and once-per-update transposed bf16 weight equal _head_prep's
           outputs bitwise on the CPU (the device chunk kernels are unchanged and see the same values).
plan:      allocation-only production plans on meta for this source and run 104's: the shared DP64 bank's chunk count, chunk
           size and gradient/live buffers shrink as expected; the expert DP16 bank is identical.
Writes artifacts/local-checks.json only when every check passes.
Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/110-moe-steptime-104/support/check_110.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/110-moe-steptime-104"
PARENT = ROOT / "autoresearch/runs/104-moe-ep4-92"
PARENT_SHA = "669ee78ed4f6d4a0"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check_source() -> str:
    assert sha(PARENT / "train.py").startswith(PARENT_SHA), "run 104's source changed"
    port = load(RUN / "support/port110.py", "port110")
    out = (PARENT / "train.py").read_text()
    for i, (old, new) in enumerate(port.EDITS):
        assert out.count(old) == 1, f"edit {i}: anchor not unique"
        out = out.replace(old, new)
    assert out == (RUN / "train.py").read_text(), "train.py is not run 104's source plus port110.py's edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 104's"
    return f"PASS: run 104's source plus exactly port110.py's {len(port.EDITS)} anchored edits; inference.py identical"


def check_registry() -> str:
    out = subprocess.run([sys.executable, str(RUN / "support/check_optimizer104.py")], capture_output=True, text=True,
                         cwd=ROOT)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    result = json.loads(out.stdout)
    assert result["cpu_direct_registry_and_padding"] == "pass"
    return "PASS: run 104's check_optimizer104.py (direct-gradient banks, interior padding, replica reduce-scatter) on this source"


def bank(torch, shapes_splits, unit):
    params = [torch.nn.Parameter(torch.randn(shape, generator=torch.Generator().manual_seed(1100 + i)))
              for i, (shape, _) in enumerate(shapes_splits)]
    return [dict(kind="anvil", params=params, splits=[s for _, s in shapes_splits], unit_shape=unit, lr=0.01,
                 initial_lr=0.01, momentum=0.95)]


def packed(model, torch, rank, shapes_splits, unit, world=64):
    with patch.object(model.dist, "is_initialized", return_value=True), \
            patch.object(model.dist, "get_world_size", return_value=world), \
            patch.object(model.dist, "get_rank", return_value=rank), redirect_stdout(io.StringIO()):
        return model.PackedAnvilAdamW(bank(torch, shapes_splits, unit), gradient_divisor=world)


def check_spanning() -> str:
    import torch
    m, p = load(RUN / "train.py", "t110s"), load(PARENT / "train.py", "t104s")
    u = (4, 4)
    spec = [((12, 4), 3)] * 5 + [((4, 4), 1)] * 5   # five QKV-like 3-unit matrices, five 1-unit ones
    new = packed(m, torch, 0, spec, u)
    mu = new._muon
    assert mu["chunk"] == 16 and mu["count"] == 20 and mu["padding"] == [], (mu["chunk"], mu["count"], mu["padding"])
    live, views = mu["live"], dict((id(a), v) for a, v in mu["grad_views"])
    offsets = {}
    for prm in new._anvil_groups[0]["params"]:
        off = (prm.data_ptr() - live.data_ptr()) // live.element_size()
        offsets[id(prm)] = off
        assert prm.is_contiguous() and off % mu["chunk"] == 0
        view = views[id(prm)]
        assert (view.data_ptr() - mu["grads_buf"].data_ptr()) // mu["grads_buf"].element_size() == off
    spans = sorted((offsets[id(q)] // mu["chunk"], q.numel() // mu["chunk"]) for q in new._anvil_groups[0]["params"])
    covered = [c for start, n in spans for c in range(start, start + n)]
    assert covered == list(range(20)), spans
    # every owning rank holds its own unit of the packed order as master, with the bank's group
    for rank in (0, 1, 2, 7, 19):
        o = packed(m, torch, rank, spec, u)
        om = o._muon
        assert om["own_k"] == 1 and om["group"] is o._anvil_groups[0]
        assert torch.equal(om["master"].reshape(-1), om["live"][rank * 16:(rank + 1) * 16])
    assert "master" not in packed(m, torch, 20, spec, u)._muon   # ranks past the chunk count own nothing
    old = packed(p, torch, 0, spec, u)._muon
    assert old["chunk"] == 48 and old["count"] == 7, (old["chunk"], old["count"])
    return (f"PASS: five 3-unit and five 1-unit (4, 4)-unit matrices pack into {mu['count']} one-unit chunks "
            f"({mu['chunk']} elements, no padding; run 104's source: {old['count']} chunks of {old['chunk']}); each "
            f"matrix's live data and gradient view start at a chunk boundary and the 3-unit ones cover three consecutive "
            f"chunks; owners of chunks 0, 1, 2, 7, 19 hold one unit (their own slice of the live buffer) with the bank's "
            f"group; rank 20 owns nothing")


def check_per_unit() -> str:
    import torch
    m = load(RUN / "train.py", "t110u")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)   # one thread: a CPU GEMM's blocking then cannot depend on the batch size
    gen = torch.Generator().manual_seed(1101)
    results = []
    for unit in ((96, 48), (64, 64), (48, 96)):
        k = 3
        g = torch.randn((k, *unit), generator=gen) * 1e-3
        w = torch.randn((k, *unit), generator=gen) * 0.02
        vel = torch.randn((2, k, *unit), generator=gen) * 1e-3
        cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])
        second = torch.rand((k, *cols), generator=gen) * 1e-4
        lr = torch.tensor(0.01)
        rails = torch.tensor([0.95, 0.9, 0.5])
        wb, vb, sb = w.clone(), vel.clone(), second.clone()
        m._anvil_tensor_core(g.clone(), wb, vb, sb, lr, rails)
        for j in range(k):
            wj, vj, sj = w[j:j + 1].clone(), vel[:, j:j + 1].clone(), second[j:j + 1].clone()
            m._anvil_tensor_core(g[j:j + 1].clone(), wj, vj, sj, lr, rails)
            assert torch.equal(wj, wb[j:j + 1]) and torch.equal(vj, vb[:, j:j + 1]) and torch.equal(sj, sb[j:j + 1]), unit
        results.append(unit)
    torch.set_num_threads(threads)
    return (f"PASS: _anvil_tensor_core on a batch of 3 units equals 3 one-unit calls bitwise (weights, both velocity "
            f"rails, second moments) for units {results}")


def plan_of(model, torch):
    replica_group = object()
    model._MOE_CTX.update(expert_id=0, replica_rank=0, world_size=64, replica_world=16, replica_group=replica_group)
    model._MOE_TRAINING = True
    model.HOSTMEM_EXTERNAL = True
    with patch.object(model.dist, "is_initialized", return_value=True), \
            patch.object(model.dist, "get_world_size", side_effect=lambda group=None: 16 if group is replica_group else 64), \
            patch.object(model.dist, "get_rank", return_value=0), redirect_stdout(io.StringIO()):
        config = model.build_config()
        with torch.device("meta"):
            network = model.GPT(config)
        optimizer = network.setup_optimizer()
    out = {}
    for name, child in (("shared_dp64", optimizer.shared), ("expert_dp16", optimizer.experts[0])):
        mu = child._muon
        out[name] = {"chunks": mu["count"], "chunk_elements": mu["chunk"], "padding_ranges": len(mu["padding"]),
                     "grads_buf_bytes": mu["grads_buf"].untyped_storage().nbytes(),
                     "live_bytes": mu["live"].untyped_storage().nbytes(),
                     "owner_units": mu["own_k"] if "own_k" in mu else 0,
                     "table_gather_bytes": (child._tables["gathered"].numel() * child._tables["gathered"].element_size()
                                            if child._tables else 0),
                     "table_gather_aliases_grads_buf": bool(child._tables) and
                     child._tables["gathered"].untyped_storage()._cdata == mu["grads_buf"].untyped_storage()._cdata}
    return out


def check_plan() -> tuple[str, dict]:
    import torch
    new = plan_of(load(RUN / "train.py", "t110p"), torch)
    old = plan_of(load(PARENT / "train.py", "t104p"), torch)
    assert new["expert_dp16"] == old["expert_dp16"], (new["expert_dp16"], old["expert_dp16"])
    s, o = new["shared_dp64"], old["shared_dp64"]
    assert s["chunk_elements"] == 1536 * 1536 and s["chunks"] <= 64 and s["padding_ranges"] == 0, s
    assert s["grads_buf_bytes"] * 3 == o["grads_buf_bytes"], (s, o)
    summary = (f"PASS: shared DP64 bank {o['chunks']} chunks of {o['chunk_elements']} elements -> {s['chunks']} chunks of "
               f"{s['chunk_elements']} (one 1536 x 1536 unit), padded ranges {o['padding_ranges']} -> {s['padding_ranges']}; "
               f"gradient buffer {o['grads_buf_bytes'] / 1e9:.2f} -> {s['grads_buf_bytes'] / 1e9:.2f} GB (the reduce-scatter "
               f"input and the all-gather output), live buffer {o['live_bytes'] / 1e9:.3f} -> {s['live_bytes'] / 1e9:.3f} GB; "
               f"the table all-gather {'shares' if s['table_gather_aliases_grads_buf'] else 'no longer shares'} the gradient "
               f"buffer ({s['table_gather_bytes'] / 1e9:.3f} GB); expert DP16 bank identical ({new['expert_dp16']['chunks']} "
               f"chunks)")
    return summary, {"run110": new, "run104": old}


def check_head_prep() -> str:
    """(C2) The chunked head's per-chunk norm and its once-per-update transposed weight equal _head_prep's outputs."""
    import torch
    m = load(RUN / "train.py", "t110c2")
    gen = torch.Generator().manual_seed(1102)
    x = (torch.randn((4096, 192), generator=gen) * 3.0).to(torch.bfloat16)
    w = torch.randn((1024, 192), generator=gen) * 0.02
    xn_ref, wt_ref = m._head_prep(x, w)
    wt = w.to(x.dtype).t().contiguous()
    rows = x.shape[0] // m.HEAD_CHUNKS
    same = all(torch.equal(m._head_norm(x[i * rows:(i + 1) * rows]), m._head_prep(x[i * rows:(i + 1) * rows], w)[0])
               for i in range(m.HEAD_CHUNKS))
    assert same and torch.equal(m._head_norm(x), xn_ref) and torch.equal(wt, wt_ref) and wt.is_contiguous()
    assert torch.equal(wt.t(), w.to(torch.bfloat16)), "the transposed weight is not the bf16 weight"
    return (f"PASS: per chunk ({m.HEAD_CHUNKS} chunks of {rows} rows) _head_norm equals _head_prep's normed tokens and the "
            f"once-per-update weight.to(bf16).t().contiguous() equals its transposed weight, bitwise on the CPU")


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_110.py"),
                          str(RUN / "support/port110.py")], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    plan_summary, plans = check_plan()
    checks = {"source": check_source(), "check_optimizer104.py on this source": check_registry(),
              "check_110.py spanning (CPU)": check_spanning(), "check_110.py per-unit (CPU)": check_per_unit(),
              "check_110.py head prep (CPU)": check_head_prep(),
              "check_110.py plan (meta)": plan_summary, "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "plans": plans,
              "not_checked": "No device check. The compiled owner graph has a new shape (one unit instead of three), the "
                             "collectives are a third the size, and whether the device arithmetic stays bitwise is measured "
                             "by an identical loss trajectory against run 104's probe-1800-03 up to its cooldown."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
