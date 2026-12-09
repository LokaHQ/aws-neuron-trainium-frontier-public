"""Check generated U-skip coefficients on disposable CPU fixtures only."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as functional

from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(name, path):
    """Import a standalone trainer or renderer under a unique identity."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker(rank, world, init_file, train_path):
    """Compare actual two-rank synchronization and Adam state with PyTorch."""
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + init_file, rank=rank, world_size=world)
    original_reduce = dist.all_reduce

    def average(tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        original_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(world)

    dist.all_reduce = average  # Gloo SUM/world adapter; no device evidence.
    try:
        source = load('_architectural_gate_distributed', Path(train_path))
        torch.manual_seed(42)
        model = source.ArchitecturalSkipGate(16, 4)
        model.init_weights()
        groups = [dict(kind='adamw', params=params, lr=0.0008, betas=(0.9, 0.99),
                       eps=1e-10, weight_decay=decay)
                  for params, decay in (([model.w1, model.w2], 0.005), ([model.bias, model.scale], 0.0))]
        optimizer = source.AnvilAdamW(groups)
        expected = [torch.nn.Parameter(p.detach().clone()) for p in model.parameters()]
        reference = torch.optim.AdamW([dict(params=expected[:2], weight_decay=0.005),
                                       dict(params=expected[2:], weight_decay=0.0)],
                                      lr=0.0008, betas=(0.9, 0.99), eps=1e-10, foreach=False)
        sync = source.make_gradient_sync(model, optimizer)
        generator = torch.Generator().manual_seed(42 + rank)
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(2, 5, 16, generator=generator)
            skips = [torch.randn(x.shape, generator=generator) for _ in range(4)]
            gates = model(x)
            loss = sum(source.apply_architectural_skip_gate(skip, gates[..., i:i + 1]).square().mean()
                       for i, skip in enumerate(skips))
            loss.backward()
            gradients = [p.grad.detach().clone() for p in model.parameters()]
            for gradient in gradients:
                original_reduce(gradient, op=dist.ReduceOp.SUM)
                gradient.div_(world)
            sync()
            optimizer.step()
            for parameter, gradient in zip(expected, gradients):
                parameter.grad = gradient
            reference.step()
            for actual, target in zip(model.parameters(), expected):
                torch.testing.assert_close(actual, target, rtol=2e-6, atol=2e-6)
            states = [entry for group in optimizer.param_groups for entry in group['_state']['entries']]
            for entry, target in zip(states, expected):
                for index, key in ((1, 'exp_avg'), (2, 'exp_avg_sq')):
                    torch.testing.assert_close(entry[index], reference.state[target][key], rtol=2e-6, atol=2e-6)
    finally:
        dist.all_reduce = original_reduce
        dist.destroy_process_group()


def analytic_check(source):
    """Compare all generator and skip derivatives with independent FP64 equations."""
    generator = torch.Generator().manual_seed(42)
    values = [torch.randn(2, 5, 16, generator=generator),
              torch.randn(64, 16, generator=generator) * 0.1,
              torch.randn(4, 64, generator=generator) * 0.1,
              torch.randn(4, generator=generator), torch.tensor(0.1),
              torch.randn(2, 5, 16, generator=generator)]
    actual = [v.clone().requires_grad_() for v in values]
    reference = [v.double().requires_grad_() for v in values]
    gate = source.architectural_skip_gates(*actual[:5])
    output = source.apply_architectural_skip_gate(actual[5], gate[..., 2:3])
    x, w1, w2, bias, scale, skip = reference
    hidden = functional.gelu(torch.einsum('btc,hc->bth', x, w1))
    coefficients = 1.0 + (torch.einsum('bth,lh->btl', hidden, w2) + bias) * scale
    expected = skip * coefficients[..., 2:3]
    gradient = torch.randn(output.shape, generator=generator)
    output.backward(gradient)
    expected.backward(gradient.double())
    torch.testing.assert_close(output.double(), expected, rtol=2e-6, atol=2e-6)
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a.grad.double(), b.grad, rtol=2e-6, atol=2e-6)
        assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    model = source.ArchitecturalSkipGate(16, 4)
    model.init_weights()
    for dtype in (torch.float32, torch.bfloat16):
        x = values[0].to(dtype)
        gates = model(x)
        assert torch.equal(gates, torch.ones_like(gates))
        for i in range(4):
            assert torch.equal(source.apply_architectural_skip_gate(x, gates[..., i:i + 1]), x)


def glue_contract_check(source, model):
    """Exercise the real block glue method with CPU arithmetic I/O stand-ins."""
    class MixNorm:
        @staticmethod
        def apply(x, x0, skip, scale):
            residual = scale[0] * (x + skip) + scale[1] * x0
            return residual, source.norm(residual)

    class AddNorm:
        @staticmethod
        def apply(residual, attention):
            output = residual + attention
            return output, source.norm(output)

    original_mix, original_add = source._MixNorm, source._AddNorm
    original_gated = source._GatedMixNorm
    source._GatedMixNorm = MixNorm
    source._MixNorm, source._AddNorm = MixNorm, AddNorm
    try:
        generator = torch.Generator().manual_seed(77)
        values = [torch.randn(2, 6, 32, generator=generator) for _ in range(4)]
        block = model.blocks[5]
        gate = model.architectural_gate
        with torch.no_grad():
            block.attn.c_proj.weight.normal_(0, 0.01)
            block.mlp.c_proj.weight.normal_(0, 0.01)
        results = []
        for use_glue in (False, True):
            x, x0, skip, gate_input = [v.clone().requires_grad_() for v in values]
            coefficients = gate(gate_input)
            weighted_skip = source.apply_architectural_skip_gate(skip, coefficients[..., :1])
            args = (model.block_scales[5], model.cos[:, :6], model.sin[:, :6])
            output = (block.forward_glue(x, x0, weighted_skip, *args) if use_glue
                      else block(x + weighted_skip, x0, *args))
            gradients = torch.autograd.grad(output.square().sum(),
                                            (x, x0, skip, gate_input, *gate.parameters()))
            results.append((output, gradients))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=2e-6, atol=2e-6)
        for actual, expected in zip(results[0][1], results[1][1]):
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    finally:
        source._MixNorm, source._AddNorm = original_mix, original_add
        source._GatedMixNorm = original_gated


def main():
    """Check both current parents for the current prefix-clock candidate without stacking failed value gates."""
    torch.set_num_threads(2)
    draft = Path(__file__).resolve().parent
    value_renderer = load('_architectural_value_renderer', ROOT / 'autoresearch/runs/10-value-gates/support/render_candidate.py')
    checked = []
    with tempfile.TemporaryDirectory(prefix='frontier-architectural-gates-') as folder:
        temporary = Path(folder)
        for parent_id in ('06-norm-restore', '15-prefix-prediction'):
            parent_path = ROOT / 'autoresearch/runs' / parent_id / 'train.py'
            for with_values in (False,):
                identity = parent_id + ('-value-draft' if with_values else '')
                parent_source = parent_path.read_text()
                if with_values:
                    parent_source = value_renderer.render(parent_source)
                parent_file = temporary / 'parent.py'
                candidate_file = temporary / 'train.py'
                parent_file.write_text(parent_source)
                candidate_file.write_text(render(parent_source))
                parent = load('_architectural_parent_' + identity.replace('-', '_'), parent_file)
                source = load('_architectural_candidate_' + identity.replace('-', '_'), candidate_file)
                analytic_check(source)
                mp.spawn(worker, args=(2, str(temporary / (identity + '-gloo')), str(candidate_file)),
                         nprocs=2, join=True)
                config = dict(sequence_len=1024, vocab_size=128, n_layer=9, n_head=2, n_embd=32,
                              use_bigram_hash=False, xsa_last_n=3, use_smear=True,
                              use_ortho_init=False, value_embeds=1)
                models, states = [], []
                for module in (parent, source):
                    module.COMPUTE_DTYPE = module.compute_dtype_for(torch.device('cpu'))
                    torch.manual_seed(42)
                    model = module.GPT(module.GPTConfig(**config))
                    model.init_weights()
                    models.append(model)
                    states.append(torch.random.get_rng_state())
                base, candidate = models
                assert torch.equal(states[0], states[1])
                for name, tensor in base.state_dict().items():
                    assert torch.equal(tensor, candidate.state_dict()[name]), name
                tokens = torch.tensor([[1, 2, 3, 4, 5, 6], [8, 9, 10, 11, 12, 13]])
                targets = (tokens + 1) % 128
                assert torch.equal(base(tokens), candidate(tokens))
                base(tokens, targets).backward()
                candidate(tokens, targets).backward()
                for name, parameter in base.named_parameters():
                    torch.testing.assert_close(parameter.grad, dict(candidate.named_parameters())[name].grad,
                                               rtol=2e-6, atol=2e-6)
                optimizer = candidate.setup_optimizer()
                flattened = [p for group in optimizer.param_groups for p in group['params']]
                assert len(flattened) == len({id(p) for p in flattened}) == len(list(candidate.parameters()))
                gate = candidate.architectural_gate
                assert gate.w2.shape == (4, 64)
                assert gate.scale.shape == (1,)
                groups = [g for g in optimizer.param_groups if any(p is gate.w1 or p is gate.bias for p in g['params'])]
                assert len(groups) == 2 and {g['weight_decay'] for g in groups} == {0.0, 0.005}
                assert all(g['lr'] == 0.0008 and g['betas'] == (0.9, 0.99) for g in groups)
                with torch.no_grad():
                    gate.w2.normal_(0, 0.05)
                glue_contract_check(source, candidate)
                candidate.zero_grad()
                candidate(tokens, targets).backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                           for p in gate.parameters())
                checkpoint = temporary / 'tiny.pt'
                torch.save({'model_state': candidate.state_dict(), 'model_config': source.asdict(candidate.config)}, checkpoint)
                restored = source.load_for_eval(str(checkpoint), torch.device('cpu'))
                assert torch.equal(candidate(tokens), restored(tokens))
                from core_eval.evaluator import _tensor_digest
                assert restored.architectural_gate.scale.shape == (1,)
                for name, tensor in restored.state_dict().items():
                    assert len(_tensor_digest(tensor)) == 64, name
                changed = tokens.clone()
                changed[:, 4:] += 2
                torch.testing.assert_close(candidate(tokens)[:, :4], candidate(changed)[:, :4], rtol=0, atol=0)
                torch.testing.assert_close(candidate(tokens[:1]), candidate(tokens)[:1], rtol=2e-6, atol=2e-6)
                (temporary / 'inference.py').write_bytes(parent_path.with_name('inference.py').read_bytes())
                adapter = load('_architectural_adapter', ROOT / 'autoresearch/runs/00-baseline/support/check_phase2.py')
                adapter.TRAIN_PATH, adapter.INFERENCE_PATH = candidate_file, temporary / 'inference.py'
                adapter.main()
                checked.append(identity)
    result = {'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'parents': checked,
              'checks': ['FP32 output/input/skip/W1/W2/bias/scale gradients versus independent FP64 within2e-6',
                         'Exact FP32/BF16 identity; shared initialization/RNG/logits/common gradients preserved',
                         'Four existing U-skips only; all parameters assigned once; separate generator Adam decay groups',
                         'Actual two-rank Gloo/referenceAdam weights and moments over four events',
                         'Real block.forward_glue CPU arithmetic stand-ins preserve gated skip/input/generator gradients',
                         'Learned generator finite/nonzero gradients; exact learned checkpoint roundtrip',
                         'Trusted CORE tensor digest succeeds for every learned nine-block state tensor; one-element scale',
                         'Causal/batch-invariant/stateless official adapter checks'],
              'limitations': 'CPU only. Gloo AVG uses SUM/world adapter. Neuron compiled gate/glue integration, device gradients/rank hashes, peak memory, speed/quality remain unmeasured. No20registration or launch; wait19verifiedhandoff/selection and native-harness preparation.'}
    (draft / 'local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Architectural U-skip gate draft CPU checks: PASS')


if __name__ == '__main__':
    main()
