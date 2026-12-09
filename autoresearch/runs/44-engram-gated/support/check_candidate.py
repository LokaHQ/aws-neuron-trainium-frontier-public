"""Validate gated memory on disposable CPU models; no data download or device access."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / 'autoresearch/runs/40-hostmem'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_check():
    text = (PARENT / 'train.py').read_text()
    changes = json.loads((RUN / 'support/changes.json').read_text())
    for old, new in changes:
        assert text.count(old) == 1, old[:80]
        text = text.replace(old, new)
    assert text == (RUN / 'train.py').read_text()
    assert (PARENT / 'inference.py').read_bytes() == (RUN / 'inference.py').read_bytes()
    plan = json.loads((RUN / 'artifacts/experiment-plan.json').read_text())
    assert digest(PARENT / 'train.py') == plan['control']['source_sha256']
    assert digest(RUN / 'train.py') == plan['source_sha256']
    return {'passed': True, 'replacements': len(changes), 'source_sha256': digest(RUN / 'train.py')}


def build(t, gated=True, external=False):
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_EXTERNAL = external
    kw = dict(sequence_len=16, vocab_size=32768, n_layer=4, n_head=1, n_embd=128,
              value_embeds=3, ngram_tables=2, hostmem_heads=8, hostmem_rows=64,
              hostmem_dim=8, hostmem_prime=61, hostmem_spec=tuple(t.HOSTMEM_HEADS))
    if 'engram_layers' in t.GPTConfig.__dataclass_fields__:
        kw['engram_layers'] = (2,) if gated else ()
    torch.manual_seed(42)
    model = t.GPT(t.GPTConfig(**kw))
    model.init_weights()
    t.HOSTMEM_EXTERNAL = False
    return model


def main():
    torch.set_num_threads(2)
    results = {'source': source_check(), 'scope': 'Disposable CPU models; architecture checks, not device evidence'}
    t = load('candidate45_check', RUN / 'train.py')
    c = load('parent40_check', PARENT / 'train.py')
    model, parent = build(t), build(c)
    shared = dict(parent.named_parameters())
    assert all(torch.equal(p, shared[n]) for n, p in model.named_parameters() if n in shared)
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, 32768, (2, 16), generator=g, dtype=torch.int32)
    y = torch.randint(0, 32768, (2, 16), generator=g, dtype=torch.int32)
    with torch.no_grad():
        zero = model(x)
        assert torch.equal(zero, parent(x)), 'Zero-memory logits must equal the exact control'
        for table in model.hostmem:
            table.weight.copy_(0.1 * torch.randn(table.weight.shape, generator=g))
        logits = model(x)
        assert (logits - zero).abs().max().item() > 1e-6
        assert torch.allclose(logits[:1], model(x[:1]), rtol=0, atol=1e-6)
        future = x.clone(); future[:, 8:] = torch.randint(0, 32768, (2, 8), generator=g, dtype=torch.int32)
        assert torch.allclose(logits[:, :8], model(future)[:, :8], rtol=0, atol=1e-6)
        # Repeated forward must preserve parameters and buffers, including the learned memories.
        state = {n: v.clone() for n, v in model.state_dict().items()}
        assert torch.equal(logits, model(x))
        assert all(torch.equal(v, state[n]) for n, v in model.state_dict().items())
    training = build(t, external=True)
    training.load_state_dict({n: v for n, v in model.state_dict().items() if not n.startswith('hostmem.')})
    memory = model.hostmem_lookup(x).detach().clone().requires_grad_()
    assert torch.equal(model(x), training(x, mem=memory))
    loss = training(x, y, mem=memory); loss.backward()
    assert memory.grad is not None and torch.isfinite(memory.grad).all() and memory.grad.abs().max() > 0
    for n, p in training.engram.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, n
    opt = training.setup_optimizer()
    params = [p for group in opt.param_groups for p in group['params']]
    assert len(params) == len({id(p) for p in params})
    assert {id(p) for p in training.parameters()} == {id(p) for p in params}
    with tempfile.TemporaryDirectory(prefix='gated45-check-') as temp:
        checkpoint = Path(temp) / 'final.pt'
        t.save_checkpoint(checkpoint, model, {'test': True})
        restored = t.load_for_eval(str(checkpoint), torch.device('cpu'))
        assert torch.equal(logits, restored(x))
        payload = torch.load(checkpoint, weights_only=True)
        assert set(payload) == {'model_state', 'model_config', 'meta'}
        assert payload['model_config'] == asdict(model.config)
    h = torch.randn(2, 16, 128, generator=g, requires_grad=True)
    m = torch.zeros(2, 16, 64, requires_grad=True)
    gate = t.EngramGate(64, 128)
    out = gate(h, m); out.sum().backward()
    assert torch.equal(out, torch.zeros_like(out))
    assert all(torch.isfinite(p.grad).all() for p in [h, m, *gate.parameters()])
    assert m.grad.abs().max() > 0, 'Zero tables must have a live gradient path'
    assert t.build_config().hostmem_rows == 4194304 and t.build_config().hostmem_dim == 64
    assert t.build_config().engram_layers == (2,)
    results['model'] = {'passed': True, 'shared_initial_weights_bitwise': True,
                        'zero_memory_initial_logits_bitwise': True, 'training_scoring_bitwise': True,
                        'causal': True, 'batch_independent': True, 'state_preserving': True,
                        'checkpoint_roundtrip_bitwise': True, 'projection_and_memory_gradients_live': True,
                        'optimizer_parameter_coverage': True, 'zero_memory_gradients_finite': True,
                        'small_model_loss': loss.item(), 'production_table_shape_preserved': True}
    (RUN / 'artifacts/local-checks.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
