"""CPU model, exact retrieval and disposable4-rank column-memory exchange checks."""
from __future__ import annotations
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

RUN=Path(__file__).resolve().parents[1]
REPO=RUN.parents[2]
sys.path.insert(0,str(REPO))


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    t=importlib.util.module_from_spec(spec);sys.modules[name]=t;spec.loader.exec_module(t);return t


def exchange_worker():
    import torch.distributed as dist
    torch.set_num_threads(1);dist.init_process_group('gloo');rank=dist.get_rank();world=dist.get_world_size()
    t=load('pkm_exchange_worker',RUN/'train.py')
    rows,width,n,k=128,64,8,4
    full=torch.linspace(-0.5,0.5,rows*width).reshape(rows,width).to(torch.bfloat16).float()
    shard=full[:,rank*(width//world):(rank+1)*(width//world)].clone().requires_grad_()
    def inputs(r):
        gen=torch.Generator().manual_seed(100+r)
        ids=((torch.arange(n*k).reshape(n,k)*7+r)%rows).to(torch.int32)
        scores=torch.softmax(torch.randn(n,k,generator=gen),dim=-1)
        dy=torch.randn(n,width,generator=gen)
        return ids,scores,dy
    ids,scores,dy=inputs(rank);scores.requires_grad_()
    actual=t._ColumnMemoryLookup.apply(ids,scores,shard,world);(actual*dy).sum().backward()
    rs=scores.detach().clone().requires_grad_();rv=full.clone().requires_grad_()
    expected=(torch.nn.functional.embedding(ids,rv)*rs[:,:,None]).sum(1)
    (expected*dy).sum().backward()
    assert torch.allclose(actual,expected,rtol=0,atol=1e-6)
    assert torch.allclose(scores.grad,rs.grad,rtol=1e-5,atol=1e-6)
    global_ref=full.clone().requires_grad_();loss=0
    for r in range(world):
        ri,sc,d=inputs(r);out=(torch.nn.functional.embedding(ri,global_ref)*sc[:,:,None]).sum(1);loss=loss+(out*d).sum()
    loss.backward();expected_grad=global_ref.grad[:,rank*(width//world):(rank+1)*(width//world)]
    assert torch.allclose(shard.grad,expected_grad,rtol=1e-5,atol=1e-6)
    Path(sys.argv[2],f'rank-{rank}.json').write_text(json.dumps({'passed':True,'rank':rank,'world':world,
        'output_max_abs':(actual-expected).abs().max().item(),'score_grad_max_abs':(scores.grad-rs.grad).abs().max().item(),
        'value_grad_max_abs':(shard.grad-expected_grad).abs().max().item()}))
    dist.destroy_process_group()


def build(t, memory):
    t.COMPUTE_DTYPE=torch.float32
    kw=dict(sequence_len=16,vocab_size=32768,n_layer=4,n_head=1,n_embd=128,value_embeds=3,ngram_tables=2)
    if 'memory_layer' in t.GPTConfig.__dataclass_fields__:
        kw.update(memory_layer=2 if memory else -1,memory_keys_a=8,memory_keys_b=16,memory_heads=2,
                  memory_half=8,memory_top_k=4,memory_value_width=128)
    torch.manual_seed(42);m=t.GPT(t.GPTConfig(**kw));m.init_weights();return m


def main():
    torch.set_num_threads(2)
    render=load('render_pkm46',RUN/'support/render_candidate.py')
    assert render.expected_source()==(RUN/'train.py').read_text()
    t=load('candidate46_cpu',RUN/'train.py');c=load('control33_cpu46',REPO/'autoresearch/runs/33-bigram-ve/train.py')
    # Independent Cartesian search verifies product-key selection on a disposable bank.
    h=torch.randn(7,16);q=torch.randn(16,16);ka=torch.randn(2,8,4);kb=torch.randn(2,16,4)
    ids,scores=t._memory_select(h,q,ka,kb,4)
    tiled_ids,tiled_scores=t._memory_select_tiled(h,q,ka,kb,4,t._memory_select,chunk_size=3)
    assert torch.equal(ids,tiled_ids) and torch.allclose(scores,tiled_scores,atol=1e-6,rtol=0)
    query=torch.nn.functional.linear(torch.nn.functional.rms_norm(h.double(),(16,),eps=1e-6),q.double()).reshape(7,2,2,4)
    for head in range(2):
        full=(query[:,head,0] @ ka[head].double().t())[:,:,None]+(query[:,head,1] @ kb[head].double().t())[:,None,:]
        vals,chosen=full.reshape(7,-1).topk(4,dim=-1)
        assert torch.equal(ids[:,head*4:(head+1)*4].long(),chosen)
        assert torch.allclose(scores[:,head*4:(head+1)*4],vals.float().softmax(-1),atol=1e-6,rtol=0)
    # Check local column AdamW against PyTorch, including one global averaging and schedule changes.
    core=torch.nn.Parameter(torch.ones(8));values=torch.nn.Parameter(torch.randn(32776,16));reference=torch.nn.Parameter(values.detach().clone())
    group=dict(kind="adamw",params=[core],lr=.001,initial_lr=.001,betas=(.9,.95),eps=1e-10,weight_decay=0.)
    local=t.ColumnMemoryOptimizer([group],values);local.world=4
    independent=torch.optim.AdamW([reference],lr=.001,betas=(.8,.995),eps=1e-10,weight_decay=0.)
    for rate in (.05,.5,1.,.2):
        raw=torch.randn_like(values);values.grad=raw.clone();core.grad=torch.ones_like(core)
        reference.grad=raw/4;local.set_schedule(rate,.95);independent.param_groups[0]['lr']=.001*rate
        local.step();independent.step();assert torch.allclose(values,reference,atol=1e-6,rtol=1e-6)
        local.zero_grad();assert values.grad is None and core.grad is None
    model,parent=build(t,True),build(c,False)
    own=dict(model.named_parameters());assert all(torch.equal(p,own[n]) for n,p in parent.named_parameters())
    gen=torch.Generator().manual_seed(7);x=torch.randint(0,32768,(2,16),generator=gen,dtype=torch.int32)
    y=torch.randint(0,32768,(2,16),generator=gen,dtype=torch.int32)
    with torch.no_grad():
        assert torch.equal(model(x),parent(x))
        model.memory.values.normal_(0,0.1,generator=gen)
        initial=model(x);future=x.clone();future[:,8:]=torch.randint(0,32768,(2,8),generator=gen,dtype=torch.int32)
        assert torch.allclose(initial[:,:8],model(future)[:,:8],rtol=0,atol=1e-6)
        assert torch.allclose(initial[:1],model(x[:1]),rtol=0,atol=1e-6)
        state={n:v.clone() for n,v in model.state_dict().items()};assert torch.equal(initial,model(x))
        assert all(torch.equal(v,state[n]) for n,v in model.state_dict().items())
    loss=model(x,y);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.memory.parameters())
    opt=model.setup_optimizer();params=[p for g in opt.param_groups for p in g['params']]
    assert len(params)==len({id(p) for p in params}) and {id(p) for p in params}=={id(p) for p in model.parameters()}
    with tempfile.TemporaryDirectory(prefix='pkm46-check-') as temp:
        checkpoint=Path(temp)/'final.pt';t.save_checkpoint(checkpoint,model,{},memory_values=model.memory.values.detach().to(torch.bfloat16))
        restored=t.load_for_eval(str(checkpoint),torch.device('cpu'));assert torch.equal(initial,restored(x))
        # Disposable local CPU/Gloo only; no real corpus, checkpoint or Neuron device is used.
        env=dict(os.environ,OMP_NUM_THREADS='1',PYTHONPATH=str(REPO)+os.pathsep+os.environ.get('PYTHONPATH',''))
        p=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=4',
                          str(Path(__file__)), '--exchange-worker',temp],env=env,capture_output=True,text=True,timeout=120)
        assert p.returncode==0,p.stdout[-2000:]+p.stderr[-5000:]
        exchange=[json.loads((Path(temp)/f'rank-{i}.json').read_text()) for i in range(4)]
    out={'passed':True,'source_matches_renderer':True,'shared_initial_weights_bitwise':True,
         'zero_memory_initial_logits_bitwise':True,'causal':True,'batch_independent':True,'state_preserving':True,
         'checkpoint_roundtrip_bitwise':True,'optimizer_coverage':True,'memory_gradients_finite':True,'cartesian_retrieval_exact':True,'tiled_routing_matches_full':True,'column_optimizer_matches_torch':True,
         'column_exchange':exchange,'scope':'Disposable CPU models and4 local Gloo ranks, not device proof'}
    (RUN/'artifacts/local-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':
    exchange_worker() if '--exchange-worker' in sys.argv else main()
