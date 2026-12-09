"""CPU invariants and allocation-only meta plans for run104's packed optimizer."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2]))
SPEC = importlib.util.spec_from_file_location("run104_optimizer_checks", RUN / "train.py")
MODEL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODEL
SPEC.loader.exec_module(MODEL)


def groups(shapes, count=19, device="cpu"):
    return [dict(kind="anvil", params=[torch.nn.Parameter(torch.ones(shape, device=device))
                                      for _ in range(count)],
                 splits=[1] * count, unit_shape=shape, lr=0.01, initial_lr=0.01,
                 momentum=0.95) for shape in shapes]


def check_direct_registry_and_padding():
    """Verify separate direct-gradient banks and every interior padded slot."""
    model = MODEL
    replica_group = object()
    model._MOE_CTX.update(world_size=64, replica_world=16, replica_group=replica_group)

    def world(group=None):
        return 16 if group is replica_group else 64

    def scatter(output, source, op, group=None):
        assert op == model.dist.ReduceOp.SUM
        # Identical source gradients on all replicas, rank zero owns chunk zero.
        output.copy_(source[:output.numel()] * world(group))

    with patch.object(model.dist, "is_initialized", return_value=True), \
            patch.object(model.dist, "get_world_size", side_effect=world), \
            patch.object(model.dist, "get_rank", return_value=0), \
            patch.object(model.dist, "reduce_scatter_tensor", side_effect=scatter):
        optimizer = model.MoEPackedAnvilAdamW(groups([(4, 4)]), groups([(12, 4), (4, 12)]))
        optimizer.direct_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        for child in optimizer.children:
            child._muon["grads_buf"].fill_(float("nan"))
        optimizer.zero_grad()
        assert set(model._DIRECT_GRAD) == optimizer.direct_ids
        assert not model._DIRECT_WRITTEN
        expert = optimizer.experts[0]._muon
        assert expert["count"] == 14 and len(expert["padding"]) == 2
        for child in optimizer.children:
            muon = child._muon
            for start, end in muon["padding"]:
                assert torch.equal(muon["grads_buf"][start:end], torch.zeros(end - start))
            for parameter, view in muon["grad_views"]:
                assert model._DIRECT_GRAD[id(parameter)] is view
                view.fill_(1)
        model._DIRECT_WRITTEN.update(optimizer.direct_ids)
        optimizer.sync_gradients()
        assert not model._DIRECT_GRAD
        assert torch.equal(optimizer.shared._muon["grad"],
                           torch.ones_like(optimizer.shared._muon["grad"]))
        assert torch.equal(expert["grad"], torch.full_like(expert["grad"], 0.25))
        optimizer.zero_grad()
        assert not model._DIRECT_WRITTEN
        assert set(model._DIRECT_GRAD) == optimizer.direct_ids
        model._DIRECT_GRAD.clear()


def meta_storage_bytes(value):
    """Count unique meta storage allocations, including views exactly once."""
    storages, visited = {}, set()

    def walk(item):
        if id(item) in visited:
            return
        visited.add(id(item))
        if isinstance(item, torch.Tensor) and item.device.type == "meta":
            storage = item.untyped_storage()
            storages[storage._cdata] = storage.nbytes()
        elif isinstance(item, dict):
            for entry in item.values():
                walk(entry)
        elif isinstance(item, (list, tuple)):
            for entry in item:
                walk(entry)

    walk(value)
    return sum(storages.values())


def describe(child):
    muon = child._muon
    # Small Adam moments are created at the first update; all other persistent
    # optimizer tensors, parameters and aliasing are represented by this plan.
    small_bytes = sum(2 * p.numel() * p.element_size()
                      for _, parameters in child._small_groups for p in parameters)
    small_bytes += 4 * len(child._small_groups)
    table = child._tables
    return {
        "world": child.world,
        "muon_chunks": muon["count"], "muon_chunk_elements": muon["chunk"],
        "muon_padding_ranges": muon["padding"],
        "muon_gradient_buffer_bytes": muon["grads_buf"].untyped_storage().nbytes(),
        "muon_live_buffer_bytes": muon["live"].untyped_storage().nbytes(),
        "muon_owned_master_bytes": muon["master"].numel() * muon["master"].element_size(),
        "muon_velocity_bytes": muon["velocity"].numel() * muon["velocity"].element_size(),
        "muon_second_bytes": muon["second"].numel() * muon["second"].element_size(),
        "zero_table_count": 0 if table is None else len(table["params"]),
        "persistent_model_and_optimizer_bytes": meta_storage_bytes(child.__dict__) + small_bytes,
        "first_step_small_adam_state_bytes": small_bytes,
    }


def production_plan():
    """Construct production shapes on meta; this allocates no model device memory."""
    model = MODEL
    replica_group = object()
    model._MOE_CTX.update(expert_id=0, replica_rank=0, world_size=64,
                          replica_world=16, replica_group=replica_group)
    model._MOE_TRAINING = True
    model.HOSTMEM_EXTERNAL = True
    with patch.object(model.dist, "is_initialized", return_value=True), \
            patch.object(model.dist, "get_world_size", side_effect=lambda group=None: 16 if group is replica_group else 64), \
            patch.object(model.dist, "get_rank", return_value=0):
        config = model.build_config()
        with torch.device("meta"):
            network = model.GPT(config)
        optimizer = network.setup_optimizer()
        shared, expert = describe(optimizer.shared), describe(optimizer.experts[0])
        # The comparison keeps the same one-expert parameter bank and moves only
        # its optimizer ownership to DP64; it is not a full dense-model estimate.
        comparison = model.PackedAnvilAdamW(groups(
            [(config.moe_hidden_dim, config.n_embd), (config.n_embd, config.moe_hidden_dim)],
            count=config.n_layer, device="meta"), gradient_divisor=64)
        dp64 = describe(comparison)
    assert config.n_embd == 1536 and config.moe_hidden_dim == 2048 and config.n_layer == 15
    assert expert["muon_chunks"] == 16
    return {
        "shape": {"width": config.n_embd, "expert_hidden": config.moe_hidden_dim, "layers": config.n_layer},
        "shared_dp64": shared, "expert_dp16": expert, "same_expert_bank_dp64_comparison": dp64,
        "local_persistent_model_and_optimizer_bytes":
            shared["persistent_model_and_optimizer_bytes"] + expert["persistent_model_and_optimizer_bytes"],
        "excludes": ["activations", "FP8 caches", "temporary compiler/runtime workspaces", "late EMA shards",
                     "host-memory system", "post-step publication temporaries", "model rotary buffers"],
    }


if __name__ == "__main__":
    with redirect_stdout(io.StringIO()):
        check_direct_registry_and_padding()
        plan = production_plan()
    print(json.dumps({"cpu_direct_registry_and_padding": "pass", "meta_plan": plan}, indent=2))
