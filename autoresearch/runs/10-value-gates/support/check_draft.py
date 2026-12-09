"""Check value gates using disposable CPU models, gradients and checkpoints."""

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
    """Import a standalone trainer under a dataclass-compatible identity."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class GateFixture(torch.nn.Module):
    """Expose only the new group for an independent distributed Adam comparison."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, 12))


def worker(rank, world, init_file, train_path):
    """Compare real two-rank synchronization and Adam moments with PyTorch."""
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + init_file, rank=rank, world_size=world)
    original_reduce = dist.all_reduce

    def average(tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        original_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(world)

    dist.all_reduce = average  # CPU Gloo SUM/world adapter; no device claim.
    try:
        source = load('_ve_gate_distributed', Path(train_path))
        model = GateFixture()
        optimizer = source.AnvilAdamW([dict(kind='adamw', params=list(model.parameters()),
                                          lr=0.0019, betas=(0.9, 0.99), eps=1e-10, weight_decay=0.0)])
        expected = torch.nn.Parameter(model.weight.detach().clone())
        reference = torch.optim.AdamW([expected], lr=0.0019, betas=(0.9, 0.99),
                                     eps=1e-10, weight_decay=0.0, foreach=False)
        sync = source.make_gradient_sync(model, optimizer)
        generator = torch.Generator().manual_seed(42 + rank)
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            x, ve = [torch.randn(2, 5, 32, generator=generator) for _ in range(2)]
            source.token_value_gate(x, ve, model.weight).square().mean().backward()
            gradient = model.weight.grad.detach().clone()
            original_reduce(gradient, op=dist.ReduceOp.SUM)
            gradient.div_(world)
            sync()
            optimizer.step()
            expected.grad = gradient
            reference.step()
            torch.testing.assert_close(model.weight, expected, rtol=2e-6, atol=2e-6)
            for index, key in [(1, 'exp_avg'), (2, 'exp_avg_sq')]:
                torch.testing.assert_close(optimizer.param_groups[0]['_state']['entries'][0][index],
                                           reference.state[expected][key], rtol=2e-6, atol=2e-6)
    finally:
        dist.all_reduce = original_reduce
        dist.destroy_process_group()


def analytic_check(source):
    """Check gate, VE and normalized-input derivatives against FP64 autograd."""
    generator = torch.Generator().manual_seed(42)
    values = [torch.randn(2, 5, 32, generator=generator),
              torch.randn(2, 5, 32, generator=generator),
              torch.randn(2, 12, generator=generator) * 0.1]
    actual = [x.clone().requires_grad_() for x in values]
    reference = [x.double().requires_grad_() for x in values]
    output = source.token_value_gate(*actual)
    x, ve, weight = reference
    gates = 2 * torch.sigmoid(torch.einsum('btk,hk->bth', x[..., :12], weight))
    expected = (ve.reshape(2, 5, 2, 16) * gates[..., None]).reshape(2, 5, 32)
    gradient = torch.randn(output.shape, generator=generator)
    output.backward(gradient)
    expected.backward(gradient.double())
    torch.testing.assert_close(output.double(), expected, rtol=2e-6, atol=2e-6)
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a.grad.double(), b.grad, rtol=2e-6, atol=2e-6)
        assert torch.isfinite(a.grad).all()
    assert actual[2].grad.abs().sum() > 0
    for dtype in (torch.float32, torch.bfloat16):
        ve = values[1].to(dtype)
        assert torch.equal(source.token_value_gate(values[0].to(dtype), ve, torch.zeros(2, 12)), ve)


def main():
    """Test both possible selected parents; never access training or eval data."""
    torch.set_num_threads(2)
    draft = Path(__file__).resolve().parent
    checked = []
    with tempfile.TemporaryDirectory(prefix='frontier-value-gates-') as folder:
        temporary = Path(folder)
        for parent_id in ('06-norm-restore', '09-xsa-strength'):
            parent_path = ROOT / 'autoresearch/runs' / parent_id / 'train.py'
            candidate_path = temporary / 'train.py'
            candidate_path.write_text(render(parent_path.read_text()))
            parent = load('_ve_gate_parent_' + parent_id.replace('-', '_'), parent_path)
            source = load('_ve_gate_candidate_' + parent_id.replace('-', '_'), candidate_path)
            analytic_check(source)
            mp.spawn(worker, args=(2, str(temporary / (parent_id + '-gloo')), str(candidate_path)),
                     nprocs=2, join=True)
            config = dict(sequence_len=1024, vocab_size=128, n_layer=9, n_head=2,
                          n_embd=32, use_bigram_hash=False, xsa_last_n=3,
                          use_smear=True, use_ortho_init=False, value_embeds=1)
            models, states = [], []
            for module in (parent, source):
                module.COMPUTE_DTYPE = module.compute_dtype_for(torch.device("cpu"))
                torch.manual_seed(42)
                model = module.GPT(module.GPTConfig(**config))
                model.init_weights()
                models.append(model)
                states.append(torch.random.get_rng_state())
            base, candidate = models
            assert torch.equal(states[0], states[1])
            for key, value in base.state_dict().items():
                assert torch.equal(value, candidate.state_dict()[key]), key
            gate_sites = [i for i, block in enumerate(candidate.blocks) if block.attn.ve_gate is not None]
            assert gate_sites == [0, 8]
            tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [8, 9, 10, 11, 12, 13]])
            target = (tokens + 1) % 128
            assert torch.equal(base(tokens), candidate(tokens))
            base(tokens, target).backward()
            candidate(tokens, target).backward()
            for name, parameter in base.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(candidate.named_parameters())[name].grad,
                                           rtol=2e-6, atol=2e-6)
            optimizer = candidate.setup_optimizer()
            flattened = [p for group in optimizer.param_groups for p in group['params']]
            assert len(flattened) == len({id(p) for p in flattened}) == len(list(candidate.parameters()))
            gate_group = next(g for g in optimizer.param_groups if any(p is candidate.blocks[0].attn.ve_gate for p in g['params']))
            assert gate_group['kind'] == 'adamw' and gate_group['lr'] == 0.0019
            assert gate_group['betas'] == (0.9, 0.99) and gate_group['weight_decay'] == 0
            # Nonzero projections exercise the gate gradient, including when a
            # parent's initial zero attention output projection masks it.
            with torch.no_grad():
                for index in gate_sites:
                    candidate.blocks[index].attn.c_proj.weight.normal_(0, 0.01)
                    candidate.blocks[index].attn.ve_gate.normal_(0, 0.05)
            candidate.zero_grad()
            candidate(tokens, target).backward()
            assert all(candidate.blocks[i].attn.ve_gate.grad.abs().sum() > 0 for i in gate_sites)
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in candidate.parameters())
            checkpoint = temporary / 'tiny.pt'
            torch.save({'model_state': candidate.state_dict(), 'model_config': source.asdict(candidate.config)}, checkpoint)
            restored = source.load_for_eval(str(checkpoint), torch.device('cpu'))
            assert torch.equal(candidate(tokens), restored(tokens))
            changed = tokens.clone()
            changed[:, 4:] += 2
            torch.testing.assert_close(candidate(tokens)[:, :4], candidate(changed)[:, :4], rtol=0, atol=0)
            torch.testing.assert_close(candidate(tokens[:1]), candidate(tokens)[:1], rtol=2e-6, atol=2e-6)
            (temporary / 'inference.py').write_bytes(parent_path.with_name('inference.py').read_bytes())
            adapter = load('_ve_gate_adapter', ROOT / 'autoresearch/runs/00-baseline/support/check_phase2.py')
            adapter.TRAIN_PATH, adapter.INFERENCE_PATH = candidate_path, temporary / 'inference.py'
            adapter.main()
            checked.append(parent_id)
    result = {'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'parents': checked,
              'checks': ['Gate outputs and normalized-input/VE/weight gradients versus FP64 within2e-6',
                         'Exact FP32/BF16 identity at zero weight; shared initialization/RNG/logits preserved',
                         'Common gradients within2e-6; existing VE sites0/8 and old optimizer groups retained',
                         'Every parameter assigned once; dedicated Adam0.0019/betas0.9,0.99/WD0',
                         'Actual two-rank Gloo/referenceAdam weights and moments at every-batch parent cadence',
                         'Nonzero gate gradients after nonzero projection; finite learned-model gradients',
                         'Exact learned CPU checkpoint; causal/batch-invariant/stateless adapter checks'],
              'limitations': 'CPU only. Gloo AVG uses SUM/world. Neuron compilation, fused VE backward integration, device gradients/rank hashes, peak memory, speed and quality remain unmeasured. No11registration or launch; wait10both scorers/checksumUI handoff and declared selection.'}
    (draft / 'local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Token-dependent value-gate draft CPU checks: PASS')


if __name__ == '__main__':
    main()
