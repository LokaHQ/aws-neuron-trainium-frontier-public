"""Validate fixed memory keys, sparse learning and checkpoint behavior on disposable CPU fixtures."""
from __future__ import annotations

import ast
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import torch

from render_candidate import CASE_HEADS, PARENT, REPO, RUN, expected_source, vocabulary_map

sys.path.insert(0, str(REPO))


def load(name, path):
    """Import a participant source with its dataclass registration intact."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def config(module, *, rows=131, prime=127, case=True):
    """Build a small memory fixture with the real number and order of heads."""
    return module.GPTConfig(sequence_len=16, vocab_size=32768, n_layer=3, n_head=2, n_embd=64,
                            xsa_last_n=1, value_embeds=1, ngram_tables=1,
                            hostmem_heads=8, hostmem_rows=rows, hostmem_dim=4,
                            hostmem_prime=prime, hostmem_spec=((3, 5),) * 4 + ((7, 11, 13),) * 4,
                            **({'hostmem_case_heads': CASE_HEADS if case else ()}
                               if hasattr(module.GPTConfig, 'hostmem_case_heads') else {}))


def check_vocabulary(module):
    """Check every vocabulary equivalence class without reading corpus text."""
    mapping, enc, special = vocabulary_map()
    assert module._HOSTMEM_CASE_IDS.tolist() == mapping
    assert all(mapping[j] == j for j in special)
    groups = {}
    for token, representative in enumerate(mapping):
        raw = enc.decode_single_token_bytes(token)
        assert mapping[representative] == representative
        if raw.isascii() and token not in special:
            assert raw.lower() == enc.decode_single_token_bytes(representative).lower()
        else:
            assert token == representative
        groups.setdefault(representative, []).append(token)
    assert len(groups) == 27005
    # Case shares, but leading spaces and punctuation never disappear.
    for left, right in [(b'A', b'a'), (b' The', b' the')]:
        a, b = enc.encode_single_token(left), enc.encode_single_token(right)
        assert mapping[a] == mapping[b]
    assert mapping[enc.encode_single_token(b'the')] != mapping[enc.encode_single_token(b' the')]
    return {'vocabulary': len(mapping), 'canonical_keys': len(groups), 'merged_tokens': len(mapping)-len(groups),
            'policy': 'exact ASCII bytes modulo A-Z/a-z; whitespace/punctuation/digits/boundaries preserved; non-ASCII and special IDs identity',
            'map_buffer_bytes': module._HOSTMEM_CASE_IDS.numel()*module._HOSTMEM_CASE_IDS.element_size(),
            'case_heads': CASE_HEADS}


def case_tokens(module):
    """Return actual case-variant IDs from this fixed vocabulary, not assumed byte IDs."""
    mapping = module._HOSTMEM_CASE_IDS.long()
    aliases = (mapping != torch.arange(mapping.numel())).nonzero().flatten()[:4]
    row = torch.stack((aliases, mapping[aliases]), dim=1).flatten()
    return torch.stack((row, row.flip(0)))


def check_hashes(module, parent):
    """Compare full and prefix keys with a scalar reference and unchanged raw heads."""
    c = config(module)
    tokens = case_tokens(module)
    mapping = module._HOSTMEM_CASE_IDS
    got = module.hostmem_rows(tokens,c.hostmem_spec,c.hostmem_prime,c.hostmem_rows,CASE_HEADS,mapping)
    raw = parent.hostmem_rows(tokens,c.hostmem_spec,c.hostmem_prime,c.hostmem_rows)
    for k, mults in enumerate(c.hostmem_spec):
        for b in range(2):
            for p in range(tokens.shape[1]):
                expected = c.hostmem_rows-1-p if p < len(mults)-1 else sum(
                    int(mults[j]) * int(mapping[tokens[b,p-j]] if k in CASE_HEADS else tokens[b,p-j])
                    for j in range(len(mults))) % c.hostmem_prime
                assert got[b,p,k].item() == expected
        if k not in CASE_HEADS:
            assert torch.equal(got[:,:,k],raw[:,:,k])
    for end in range(1,9):
        prefix = module.hostmem_rows(tokens[:,:end],c.hostmem_spec,c.hostmem_prime,c.hostmem_rows,CASE_HEADS,mapping)
        assert torch.equal(prefix,got[:,:end])
    changed = tokens.clone(); changed[:,4:] = changed[:,4:].flip(1)
    assert torch.equal(got[:,:4],module.hostmem_rows(changed,c.hostmem_spec,c.hostmem_prime,c.hostmem_rows,CASE_HEADS,mapping)[:,:4])
    assert (got!=raw).any(), 'Fixture must exercise changed keys'
    canonical_tokens = mapping[tokens].long()
    normalized = module.hostmem_rows(canonical_tokens,c.hostmem_spec,c.hostmem_prime,c.hostmem_rows,CASE_HEADS,mapping)
    assert all(torch.equal(got[:,:,k],normalized[:,:,k]) for k in CASE_HEADS)
    return {'brute_force_exact':True,'raw_heads_bitwise_parent':True,'all_prefixes_causal':True,
            'changed_entries_on_case_fixture':int((got!=raw).sum()),'fixture_only_not_corpus_pooling':True}


def check_dense_initialization(module, parent):
    """Check identical dense initialization, parameter inventory and input selection."""
    module.COMPUTE_DTYPE = parent.COMPUTE_DTYPE = torch.float32
    module.HOSTMEM_EXTERNAL = parent.HOSTMEM_EXTERNAL = True
    models=[]
    for m in (module,parent):
        torch.manual_seed(42)
        model=m.GPT(config(m)); model.init_weights(); models.append(model)
    params=[dict(m.named_parameters()) for m in models]
    assert params[0].keys()==params[1].keys()
    assert all(torch.equal(v,params[1][k]) for k,v in params[0].items())
    a,b=asdict(module.build_config()),asdict(parent.build_config())
    assert a.pop('hostmem_case_heads')==CASE_HEADS and a==b
    # Compare every unedited top-level function/class including all device kernels and selection.
    before={n.name:ast.dump(n) for n in ast.parse((PARENT/'train.py').read_text()).body
            if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    after={n.name:ast.dump(n) for n in ast.parse((RUN/'train.py').read_text()).body
           if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    changed={n for n in before if before[n]!=after[n]}
    assert changed=={'GPTConfig','hostmem_rows','HostMemory','GPT','build_config'},changed
    assert all(before[n]==after[n] for n in ('main','_select_documents','_stream_rows','make_stream_dataloader'))
    assert ast.dump(next(n for n in ast.parse((PARENT/'train.py').read_text()).body
                         if isinstance(n,ast.ClassDef) and n.name=='HostMemory').body[-1])==ast.dump(
        next(n for n in ast.parse((RUN/'train.py').read_text()).body
             if isinstance(n,ast.ClassDef) and n.name=='HostMemory').body[-1])
    return {'all_dense_parameters_bitwise':True,'parameter_names_unchanged':True,
            'main_data_selection_packer_device_kernels_and_sparse_adam_unchanged':True}


def adam_reference(weights, m, v, gradient, step, lr, beta1, beta2, eps):
    """Independent dense formula with the parent's intentionally BF16-stored moments."""
    active = gradient.abs().sum(-1) > 0
    next_m = beta1*m[active].float() + (1-beta1)*gradient[active]
    next_v = beta2*v[active].float() + (1-beta2)*gradient[active].square()
    weights[active] -= lr*(next_m/(1-beta1**step))/(torch.sqrt(next_v/(1-beta2**step))+eps)
    m[active] = next_m.to(torch.bfloat16)
    v[active] = next_v.to(torch.bfloat16)


def check_actual_pipeline(module):
    """Exercise actual asynchronous gathers, autograd, duplicate-row Adam and drain."""
    c=config(module); old_root=os.environ.get('HOSTMEM_SHM_ROOT')
    with tempfile.TemporaryDirectory(prefix='case-memory-cpu-') as folder:
        os.environ['HOSTMEM_SHM_ROOT']=folder
        memory=module.HostMemory(c,1,8,torch.device('cpu'))
        try:
            tokens=[case_tokens(module)[:1].roll(i,1) for i in range(5)]
            refs=[]; grads=[]
            def differentiated(mem,step):
                coefficient=(torch.arange(mem.numel()).reshape_as(mem)%7-3).float()*(step+1)/32
                (mem.float()*coefficient).sum().backward()
                return coefficient.to(torch.bfloat16).reshape(-1,c.hostmem_dim).float()
            leaves=[memory.gather(tokens[0]),memory.gather(tokens[1])]
            grad=differentiated(leaves[0],0); memory.push(0,1.0); grads.append(grad)
            for step in (1,2):
                grad=differentiated(leaves[step%2],step)
                leaves[(step+1)%2]=memory.gather(tokens[step+1])
                memory.push(step,1.0); grads.append(grad)
            memory.drain()
            weights=torch.zeros((c.hostmem_heads*c.hostmem_rows,c.hostmem_dim))
            m=torch.zeros_like(weights,dtype=torch.bfloat16); v=m.clone()
            offsets=torch.arange(c.hostmem_heads)*c.hostmem_rows
            for step,grad in enumerate(grads,1):
                keys=module.hostmem_rows(tokens[step-1],c.hostmem_spec,c.hostmem_prime,c.hostmem_rows,
                                        CASE_HEADS,module._HOSTMEM_CASE_IDS).add_(offsets).reshape(-1)
                # Autograd's dense embedding reduction is independent of the custom owner aggregator.
                leaf=weights.detach().clone().requires_grad_()
                (torch.nn.functional.embedding(keys,leaf)*grad).sum().backward()
                adam_reference(weights,m,v,leaf.grad,step,memory.lr0,*module.HOSTMEM_BETAS,module.HOSTMEM_EPS)
            actual=memory._state[:,:c.hostmem_dim].contiguous().view(torch.float32)
            error=float((actual-weights).abs().max())
            assert error<2e-6,error
            exported=memory.export()
            assert set(exported)=={f'hostmem.{k}.weight' for k in range(8)}
            assert memory.updates==3
            return {'actual_three_update_async_pipeline':True,'two_step_staleness_order_guards':True,
                    'duplicate_row_gradient_dense_reference':True,'max_master_error':error,
                    'export_contains_only_learned_tables':True,'scope':'single-process CPU; no native collectives'}
        finally:
            memory.drain(); memory.close()
            if old_root is None:os.environ.pop('HOSTMEM_SHM_ROOT',None)
            else:os.environ['HOSTMEM_SHM_ROOT']=old_root


def check_simulated_ranks(module):
    """Run the real owner update for64 simulated ranks; no distributed/device claim."""
    c=config(module); old_root=os.environ.get('HOSTMEM_SHM_ROOT')
    with tempfile.TemporaryDirectory(prefix='case-memory-ranks-') as folder:
        os.environ['HOSTMEM_SHM_ROOT']=folder
        memory=module.HostMemory(c,1,8,torch.device('cpu'))
        memory.drain()
        try:
            world=64; e=memory.entries; d=c.hostmem_dim; r=c.hostmem_rows
            tokens=case_tokens(module)[:1].repeat(world,1)
            offsets=torch.arange(8)*r
            keys=module.hostmem_rows(tokens,c.hostmem_spec,c.hostmem_prime,r,CASE_HEADS,module._HOSTMEM_CASE_IDS).add_(offsets).reshape(world,e)
            grad=((torch.arange(world*e*d).reshape(world,e,d)%19)-9).float().div(64).to(torch.bfloat16)
            memory.world=world; memory._barrier=lambda:None; memory._final=True
            memory._grads=torch.zeros((module.HOSTMEM_SLOTS,world,e,d),dtype=torch.bfloat16)
            memory._grads[0].copy_(grad)
            memory._offsets=torch.zeros((module.HOSTMEM_SLOTS,world,world+1),dtype=torch.int64)
            memory._keys=torch.zeros((module.HOSTMEM_SLOTS,world,e),dtype=torch.int64)
            memory._pos=torch.zeros_like(memory._keys)
            for rank in range(world):
                owner=(keys[rank]%r)*world//r
                order=torch.argsort(owner,stable=True)
                memory._offsets[0,rank,1:]=torch.cumsum(torch.bincount(owner,minlength=world),0)
                memory._keys[0,rank]=keys[rank,order]
                memory._pos[0,rank]=order+rank*e
            for rank in range(world):
                memory.rank=rank; memory.updates=0
                memory._update(0,keys[rank],1.0)
            weights=torch.zeros((8*r,d),requires_grad=True)
            (torch.nn.functional.embedding(keys.reshape(-1),weights)*grad.float().reshape(-1,d)).sum().div(world).backward()
            expected=torch.zeros_like(weights); moments=torch.zeros_like(weights,dtype=torch.bfloat16)
            adam_reference(expected,moments,moments.clone(),weights.grad,1,memory.lr0,*module.HOSTMEM_BETAS,module.HOSTMEM_EPS)
            actual=memory._state[:,:d].contiguous().view(torch.float32)
            error=float((actual-expected).abs().max()); assert error<2e-6,error
            return {'simulated_rank_count':64,'actual_owner_aggregate_and_adam':True,'max_master_error':error,
                    'scope':'CPU shared-array simulation with barriers disabled; no real64-rank communication or Trainium evidence'}
        finally:
            memory.rank=0; memory.close()
            if old_root is None:os.environ.pop('HOSTMEM_SHM_ROOT',None)
            else:os.environ['HOSTMEM_SHM_ROOT']=old_root


def main():
    """Write a new immutable CPU-check receipt for the canonical candidate."""
    torch.set_num_threads(4)
    assert (RUN/'train.py').read_text()==expected_source()
    candidate=load('case_'+RUN.name.replace('-','_'),RUN/'train.py')
    parent=load('case_parent62',PARENT/'train.py')
    result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),
            'source_sha256':hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest(),
            'scope':'disposable CPU fixtures only; no training corpus scan or device execution',
            'vocabulary':check_vocabulary(candidate),'hashing':check_hashes(candidate,parent),
            'parent_isolation':check_dense_initialization(candidate,parent),
            'actual_pipeline':check_actual_pipeline(candidate),'simulated_ranks':check_simulated_ranks(candidate)}
    path=RUN/'artifacts/local-checks-20261017-02.json'
    assert not path.exists(),'Preserve prior check evidence; choose a new output identity'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
