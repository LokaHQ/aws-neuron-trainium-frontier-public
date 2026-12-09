"""Check the isolated sparse mixer on disposable CPU models and checkpoints."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(name, path):
    """Import a training source under its own dataclass-compatible module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker(rank, world, init_file, train_path, paired):
    """Exercise the new Adam group with real two-rank synchronization."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=world)
    original_reduce = dist.all_reduce

    def average(tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        original_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(world)

    dist.all_reduce = average  # Gloo AVG adapter; no Neuron claim.
    try:
        source = load("_mudd_distributed", Path(train_path))
        torch.manual_seed(42)
        model = source.SparseResidualMixer(32)
        model.init_weights()
        with torch.no_grad():
            model.w2.normal_(0, 0.01)
        params = list(model.parameters())
        group = dict(kind="adamw", params=params, lr=0.0019,
                     betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
        optimizer = source.AnvilAdamW([group])
        references = [torch.nn.Parameter(p.detach().clone()) for p in params]
        reference = torch.optim.AdamW(references, lr=0.0019, betas=(0.9, 0.95),
                                     eps=1e-10, weight_decay=0.0, foreach=False)
        sync = source.make_gradient_sync(model, optimizer)
        for step in range(4):
            active = not paired or step % 2 == 1
            if paired:
                optimizer.zero_grad(set_to_none=True, accumulate_adam=active)
            else:
                optimizer.zero_grad(set_to_none=True)
            x = torch.randn(2, 5, 32) * (rank + 1)
            model(x, x * 0.5, x * -0.5, step % 2).square().mean().backward()
            expected = [p.grad.detach().clone() for p in params]
            if active:
                for gradient in expected:
                    original_reduce(gradient, op=dist.ReduceOp.SUM)
                    gradient.div_(world)
            if paired:
                sync(do_adam=active)
                optimizer.step(do_adam=active)
            else:
                sync()
                optimizer.step()
            if active:
                for parameter, gradient in zip(references, expected):
                    parameter.grad = gradient
                reference.step()
            for actual, expected_parameter in zip(params, references):
                torch.testing.assert_close(actual, expected_parameter, rtol=2e-6, atol=2e-6)
    finally:
        dist.all_reduce = original_reduce
        dist.destroy_process_group()


def main():
    """Check both possible parents without running training or touching real data."""
    draft = Path(__file__).resolve().parent
    root = ROOT
    sys.path.insert(0, str(root))
    torch.set_num_threads(2)
    results = []
    with tempfile.TemporaryDirectory(prefix="frontier-sparse-mudd-") as folder:
        temp = Path(folder)
        for parent_id in ("06-norm-restore", "07-adam-cadence"):
            parent_path = root / "autoresearch/runs" / parent_id / "train.py"
            candidate_path = temp / "train.py"
            candidate_path.write_text(render(parent_path.read_text()))
            mp.spawn(worker, args=(2, str(temp / (parent_id + "-gloo")),
                                   str(candidate_path), parent_id.startswith("07")), nprocs=2, join=True)
            parent = load("_mudd_parent_" + parent_id.replace("-", "_"), parent_path)
            candidate = load("_mudd_candidate_" + parent_id.replace("-", "_"), candidate_path)
            config = dict(sequence_len=1024, vocab_size=128, n_layer=9, n_head=2,
                          n_embd=32, use_bigram_hash=False, xsa_last_n=1,
                          use_smear=True, use_ortho_init=False, value_embeds=1)
            models, states = [], []
            for source in (parent, candidate):
                torch.manual_seed(42)
                model = source.GPT(source.GPTConfig(**config))
                model.init_weights()
                models.append(model)
                states.append(torch.random.get_rng_state())
            base, mixed = models
            assert torch.equal(states[0], states[1]), "Parent RNG stream changed"
            for key, value in base.state_dict().items():
                assert torch.equal(value, mixed.state_dict()[key]), key
            tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [8, 9, 10, 11, 12, 13]])
            target = (tokens + 1) % 128
            assert torch.equal(base(tokens), mixed(tokens)), "Initial logits changed"
            base(tokens, target).backward()
            mixed(tokens, target).backward()
            for (name, parameter) in base.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(mixed.named_parameters())[name].grad,
                                           rtol=2e-6, atol=2e-6)
            assert mixed.sparse_mixer.w2.grad.abs().sum() > 0
            assert torch.count_nonzero(mixed.sparse_mixer.w1.grad) == 0
            low_precision = torch.randn(2, 5, 32).bfloat16()
            assert torch.equal(mixed.sparse_mixer(low_precision, low_precision * 2,
                                                 low_precision * -1, 0), low_precision)
            optimizer = mixed.setup_optimizer()
            flattened = [p for group in optimizer.param_groups for p in group["params"]]
            assert len(flattened) == len({id(p) for p in flattened}) == len(list(mixed.parameters()))
            group = next(g for g in optimizer.param_groups
                         if any(p is mixed.sparse_mixer.w1 for p in g["params"]))
            assert group["kind"] == "adamw" and group["lr"] == 0.0019
            # Exercise learned routing, rather than checking only a neutral router.
            with torch.no_grad():
                mixed.sparse_mixer.w2.normal_(0, 0.01)
                mixed.sparse_mixer.bias[:, 0].fill_(0.05)
            mixed.zero_grad()
            mixed(tokens, target).backward()
            assert mixed.sparse_mixer.w1.grad.abs().sum() > 0
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in mixed.parameters())
            with torch.no_grad():
                changed = tokens.clone()
                changed[:, 4:] += 2
                torch.testing.assert_close(mixed(tokens)[:, :4], mixed(changed)[:, :4], rtol=0, atol=0)
                torch.testing.assert_close(mixed(tokens[:1]), mixed(tokens)[:1], rtol=2e-6, atol=2e-6)
            checkpoint = temp / "tiny.pt"
            torch.save({"model_state": mixed.state_dict(), "model_config": candidate.asdict(mixed.config)}, checkpoint)
            restored = candidate.load_for_eval(str(checkpoint), torch.device("cpu"))
            assert torch.equal(mixed(tokens), restored(tokens)), "Checkpoint logits changed"
            results.append(parent_id)
            (temp / "inference.py").write_bytes(parent_path.with_name("inference.py").read_bytes())
            probe = load("_sparse_mudd_adapter", root / "autoresearch/runs/00-baseline/support/check_phase2.py")
            probe.TRAIN_PATH, probe.INFERENCE_PATH = candidate_path, temp / "inference.py"
            probe.main()
    evidence = {"status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                "parents": results,
                "checks": ["Shared initialization and post-init RNG preserved exactly",
                           "Identity logits exact; common gradients within 2e-6",
                           "Router second projection learns immediately; first learns after nonzero second projection",
                           "All parameters assigned exactly once; dedicated Adam group",
                           "Actual two-rank Gloo new-group synchronization and reference Adam updates at either parent cadence",
                           "Exact BF16 identity router; official CPU causal/stateless adapter checks",
                           "Learned routing finite gradients, causal and batch-invariant logits",
                           "Exact learned-router CPU checkpoint round-trip"],
                "limitations": "Gloo AVG uses a SUM/world adapter. No device compilation, device gradients/rank hashes, peak memory, speed or quality measured. Canonical checks on the registered source still required before launch."}
    (draft / "local-checks.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Sparse MUDD draft CPU checks: PASS")


if __name__ == "__main__":
    main()
