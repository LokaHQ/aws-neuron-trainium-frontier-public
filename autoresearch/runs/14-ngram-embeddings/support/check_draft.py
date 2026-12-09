"""Check causal hashes, dense gradients, distributed updates and CPU checkpoints."""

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
    """Import a disposable self-contained trainer with dataclass registration."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def hash_reference(ids, rows):
    """Independent signed-int32 arithmetic on original IDs, without mutation."""

    def mul(a, b):
        return (int(a) * b + 2**31) % 2**32 - 2**31

    result = []
    mod = rows - 1
    for batch in ids.tolist():
        lane = []
        for t, current in enumerate(batch):
            lane.append(
                mod if t < 1 else (mul(current, 36313) ^ mul(batch[t - 1], 27191)) % mod
            )
            lane.append(
                rows
                + (
                    mod
                    if t < 2
                    else (
                        mul(current, 17351)
                        ^ mul(batch[t - 1], 60961)
                        ^ mul(batch[t - 2], 45259)
                    )
                    % mod
                )
            )
        result.append(lane)
    return torch.tensor(result, dtype=torch.int64)


def hash_check(source):
    """Cover int32 overflow, short contexts, disjoint channels and row isolation."""
    tokens = torch.tensor([[0, 32767, 2147483647, 8, 8, 0], [7, 7, 7, 7, 7, 7]])
    for length in (1, 2, 3, 6):
        ids = tokens[:, :length].clone()
        actual = source.ngram_hashes(ids, 4096)
        assert torch.equal(actual, hash_reference(ids, 4096))
        assert torch.equal(ids, tokens[:, :length])
        assert ((actual[:, 0::2] >= 0) & (actual[:, 0::2] < 4096)).all()
        assert ((actual[:, 1::2] >= 4096) & (actual[:, 1::2] < 8192)).all()
        assert torch.equal(actual[:1], source.ngram_hashes(ids[:1], 4096))
    # Same ID collisions accumulate in dense gradients; reserved rows are learnable.
    assert (
        source.ngram_hashes(tokens, 4096)[1, 4]
        == source.ngram_hashes(tokens, 4096)[1, 6]
    )
    altered = tokens.clone()
    altered[:, 4:] = 99
    assert torch.equal(
        source.ngram_hashes(tokens, 4096)[:, :8],
        source.ngram_hashes(altered, 4096)[:, :8],
    )


def analytic_check(source):
    """Compare table/projection/scale gradients to an independent FP64 lookup."""
    source.COMPUTE_DTYPE = torch.float32
    module = source.DenseNgramEmbedding(512, 128, 32)
    generator = torch.Generator().manual_seed(93)
    with torch.no_grad():
        module.embed.weight.copy_(
            torch.randn(module.embed.weight.shape, generator=generator) * 0.1
        )
        module.proj.weight.copy_(
            torch.randn(module.proj.weight.shape, generator=generator) * 0.03
        )
    tokens = torch.tensor([[4, 5, 4, 5, 4, 5], [8, 8, 8, 8, 8, 8]])
    output = module(tokens)
    table, weight, scale = [
        p.detach().double().requires_grad_()
        for p in (module.embed.weight, module.proj.weight, module.scale)
    ]
    indices = hash_reference(tokens, 256).reshape(2, 6, 2)
    h = torch.cat((table[indices[..., 0]], table[indices[..., 1]]), dim=-1)
    reference = (h @ weight.T) * scale
    upstream = torch.randn(output.shape, generator=generator)
    output.backward(upstream)
    reference.backward(upstream.double())
    torch.testing.assert_close(output.double(), reference, rtol=2e-6, atol=2e-6)
    for actual, expected in [
        (module.embed.weight.grad, table.grad),
        (module.proj.weight.grad, weight.grad),
        (module.scale.grad, scale.grad),
    ]:
        torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-6)
        assert torch.isfinite(actual).all() and actual.abs().sum() > 0


def worker(rank, init_file, path):
    """Run actual two-rank dense synchronization, Adam and ANVIL gathers."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2
    )
    original_reduce = dist.all_reduce

    def average(tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        original_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(2)

    dist.all_reduce = average
    try:
        source = load("_ngram_distributed", Path(path))
        source.COMPUTE_DTYPE = torch.float32
        torch.manual_seed(42)
        module = source.DenseNgramEmbedding(512, 128, 32)
        module.embed.weight.data.zero_()
        table, projection, scale = module.embed.weight, module.proj.weight, module.scale
        groups = [
            dict(
                kind="adamw",
                params=[table],
                lr=0.5625,
                betas=(0.8, 0.995),
                eps=1e-10,
                weight_decay=0.000299,
            ),
            dict(
                kind="adamw",
                params=[scale],
                lr=0.0625,
                betas=(0.9, 0.95),
                eps=1e-10,
                weight_decay=0.0,
            ),
            dict(
                kind="anvil",
                params=[projection],
                splits=[1],
                unit_shape=(32, 256),
                lr=0.04375,
                momentum=0.95,
            ),
        ]
        optimizer = source.AnvilAdamW(groups)
        sync = source.make_gradient_sync(module, optimizer)
        refs = [torch.nn.Parameter(p.detach().clone()) for p in (table, scale)]
        reference_adam = torch.optim.AdamW(
            [
                dict(
                    params=[refs[0]],
                    lr=0.5625,
                    betas=(0.8, 0.995),
                    eps=1e-10,
                    weight_decay=0.000299,
                ),
                dict(
                    params=[refs[1]],
                    lr=0.0625,
                    betas=(0.9, 0.95),
                    eps=1e-10,
                    weight_decay=0.0,
                ),
            ],
            foreach=False,
        )
        reference_projection = projection.detach().clone()
        velocity = torch.zeros(2, 1, 32, 256)
        second = torch.zeros(1, 1, 256)
        generator = torch.Generator().manual_seed(17 + rank)
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            ids = torch.randint(0, 128, (2, 7), generator=generator)
            out = module(ids)
            out.backward(torch.randn(out.shape, generator=generator))
            gradients = []
            for p in (table, scale, projection):
                g = p.grad.detach().clone()
                original_reduce(g, op=dist.ReduceOp.SUM)
                g.div_(2)
                gradients.append(g)
            sync()
            for ref, g in zip(refs, gradients):
                ref.grad = g
            reference_adam.step()
            source._anvil_tensor_core(
                gradients[2].view(1, 32, 256),
                reference_projection.view(1, 32, 256),
                velocity,
                second,
                torch.tensor(0.04375),
                torch.tensor([0.95, 0.95, 1.0]),
            )
            optimizer.step()
            for actual, expected in zip(
                (table, scale, projection), (*refs, reference_projection)
            ):
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
            for group, ref in zip(groups[:2], refs):
                for index, key in [(1, "exp_avg"), (2, "exp_avg_sq")]:
                    torch.testing.assert_close(
                        group["_state"]["entries"][0][index],
                        reference_adam.state[ref][key],
                        rtol=2e-6,
                        atol=2e-6,
                    )
    finally:
        dist.all_reduce = original_reduce
        dist.destroy_process_group()


def main():
    """Use disposable CPU fixtures only, with no training/evaluation data access."""
    torch.set_num_threads(2)
    draft = Path(__file__).resolve().parent
    checked = []
    with tempfile.TemporaryDirectory(prefix="frontier-ngram-") as folder:
        temporary = Path(folder)
        for parent_id in ("06-norm-restore", "13-narrow-qk"):
            parent_path = ROOT / "autoresearch/runs" / parent_id / "train.py"
            candidate_path = temporary / "train.py"
            candidate_path.write_text(render(parent_path.read_text()))
            parent = load("_ngram_parent_" + parent_id.replace("-", "_"), parent_path)
            source = load(
                "_ngram_candidate_" + parent_id.replace("-", "_"), candidate_path
            )
            hash_check(source)
            analytic_check(source)
            mp.spawn(
                worker,
                args=(str(temporary / (parent_id + "-gloo")), str(candidate_path)),
                nprocs=2,
                join=True,
            )
            config = dict(
                sequence_len=1024,
                vocab_size=128,
                n_layer=9,
                n_head=2,
                n_embd=32,
                use_bigram_hash=False,
                xsa_last_n=3,
                use_smear=True,
                use_ortho_init=True,
                value_embeds=1,
            )
            for dtype in (torch.float32, torch.bfloat16):
                models = []
                states = []
                for module in (parent, source):
                    module.COMPUTE_DTYPE = dtype
                    torch.manual_seed(42)
                    model = module.GPT(module.GPTConfig(**config))
                    model.init_weights()
                    models.append(model)
                    states.append(torch.random.get_rng_state())
                base, candidate = models
                assert torch.equal(states[0], states[1])
                for key, value in base.state_dict().items():
                    assert torch.equal(value, candidate.state_dict()[key]), key
                tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
                target = (tokens + 1) % 128
                assert torch.equal(base(tokens), candidate(tokens))
                base(tokens, target).backward()
                candidate(tokens, target).backward()
                for key, p in base.named_parameters():
                    torch.testing.assert_close(
                        p.grad,
                        dict(candidate.named_parameters())[key].grad,
                        rtol=2e-6,
                        atol=2e-6,
                    )
                assert candidate.ngram.embed.weight.grad.abs().sum() > 0
                assert candidate.ngram.proj.weight.grad.count_nonzero() == 0
                assert candidate.ngram.scale.grad == 0
            source.COMPUTE_DTYPE = torch.float32
            torch.manual_seed(42)
            candidate = source.GPT(source.GPTConfig(**config))
            candidate.init_weights()
            optimizer = candidate.setup_optimizer()
            assigned = [id(p) for g in optimizer.param_groups for p in g["params"]]
            assert (
                len(assigned) == len(set(assigned)) == len(list(candidate.parameters()))
            )
            owner = {id(p): g for g in optimizer.param_groups for p in g["params"]}
            assert owner[id(candidate.ngram.embed.weight)]["kind"] == "adamw"
            assert owner[id(candidate.ngram.embed.weight)]["betas"] == (0.8, 0.995)
            assert owner[id(candidate.ngram.scale)]["lr"] == 0.0625
            assert owner[id(candidate.ngram.proj.weight)]["kind"] == "anvil"
            with torch.no_grad():
                candidate.ngram.embed.weight.normal_(0, 0.05)
            candidate(tokens, target).backward()
            assert all(
                p.grad is not None
                and torch.isfinite(p.grad).all()
                and p.grad.abs().sum() > 0
                for p in candidate.ngram.parameters()
            )
            checkpoint = temporary / "learned.pt"
            torch.save(
                dict(
                    model_state=candidate.state_dict(),
                    model_config=source.asdict(candidate.config),
                ),
                checkpoint,
            )
            restored = source.load_for_eval(str(checkpoint), torch.device("cpu"))
            assert torch.equal(candidate(tokens), restored(tokens))
            changed = tokens.clone()
            changed[:, 4:] += 2
            torch.testing.assert_close(
                candidate(tokens)[:, :4], candidate(changed)[:, :4], rtol=0, atol=0
            )
            torch.testing.assert_close(
                candidate(tokens[:1]), candidate(tokens)[:1], rtol=2e-6, atol=2e-6
            )
            (temporary / "inference.py").write_bytes(
                parent_path.with_name("inference.py").read_bytes()
            )
            adapter = load(
                "_ngram_adapter",
                ROOT / "autoresearch/runs/00-baseline/support/check_phase2.py",
            )
            adapter.TRAIN_PATH, adapter.INFERENCE_PATH = (
                candidate_path,
                temporary / "inference.py",
            )
            adapter.main()
            checked.append(parent_id)
    result = dict(
        status="passed",
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        parents=checked,
        checks=[
            "Int32 overflow/original-ID bigram-trigram hashes/short contexts/reserved rows/collisions/batch isolation/causal prefix",
            "Table/projection/scale FP64 forward+gradients2e-6 including repeated rows",
            "Exact initial FP32/BF16 shared weights/RNG/logits and common gradients2e-6; zero-table learns immediately",
            "Actual two-rank Gloo SUM/world dense sync/referenceAdam weights+moments/ANVIL matrix gathers",
            "Unique optimizer ownership; learned-model gradients/exact checkpoint/official causal-batch-stateless adapter",
        ],
        limitations="CPU only. No native hash/projection compilation/new-shape embedding backward/norm-smear integration/device gradients/rank hashes/peak memory/speed/quality. Full-shape device gate is prepared and CPU-harness checked separately; native execution remains pending before canonical16. No registration or launch.",
    )
    (draft / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Dense ngram draft CPU checks: PASS")


if __name__ == "__main__":
    main()
