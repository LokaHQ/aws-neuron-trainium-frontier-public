"""CPU numerical, routing, serialization and cross-owner growth checks for run 60."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
sys.path.insert(0, str(REPO))
from render_candidate import render


def load():
    spec = importlib.util.spec_from_file_location('run60_check_source', RUN / 'train.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.COMPUTE_DTYPE = torch.float32
    return module


def distributed_check():
    """Check the real packed master's copy protocol across four disposable gloo ranks."""
    dist.init_process_group('gloo')
    torch.set_num_threads(1)
    t = load()
    t.MUON_CHUNK_MAX_MULTIPLE = 4
    torch.manual_seed(42)
    # Twelve matrices split across four owners: matrix 0 and matrix 9 have
    # different owners. No training data, host table, Neuron runtime or large tensor.
    ps = [torch.nn.Parameter(torch.full((4, 4), 0.01 * (i + 1))) for i in range(12)]
    scales = torch.nn.Parameter(torch.ones(22, 2))
    groups = [dict(kind='anvil', params=ps, splits=[1]*12, unit_shape=(4, 4),
                   lr=.01, initial_lr=.01, momentum=.9),
              dict(kind='adamw', params=[scales], lr=.01, initial_lr=.01,
                   betas=(.9, .95), eps=1e-10, weight_decay=0.)]
    opt = t.PackedAnvilAdamW(groups)
    opt.zero_grad()
    for i, p in enumerate(ps):
        p.grad.copy_(torch.randn_like(p) * .001 if i < 9 else torch.zeros_like(p))
    scales.grad = torch.ones_like(scales)
    opt.sync_gradients()
    opt.set_schedule(1., .9)
    opt.step()
    assert all(torch.isfinite(p).all() for p in ps), 'CPU optimizer produced non-finite state before growth'
    mu = opt._muon
    master = mu['master'].clone()
    velocity = mu['velocity'].clone()
    second = mu['second'].clone()
    before = [p.clone() for p in ps]
    base = mu['live'].data_ptr()
    copied = opt.copy_growth_parameters([(ps[0], ps[9])])
    assert copied[0][0] // mu['chunk'] != copied[0][1] // mu['chunk']
    for i in range(9):
        torch.testing.assert_close(ps[i], before[i], rtol=0, atol=0)
    torch.testing.assert_close(ps[9], before[0], rtol=0, atol=0)
    destination = (ps[9].data_ptr() - base) // ps[9].element_size()
    start = dist.get_rank() * mu['chunk']
    if start <= destination < start + mu['chunk']:
        offset = destination - start
        assert torch.count_nonzero(mu['velocity'].reshape(2, -1)[:, offset:offset+16]) == 0
        assert torch.count_nonzero(mu['second'][offset//16:(offset//16)+1]) == 0
    else:
        torch.testing.assert_close(mu['master'], master, rtol=0, atol=0)
        torch.testing.assert_close(mu['velocity'], velocity, rtol=0, atol=0)
        torch.testing.assert_close(mu['second'], second, rtol=0, atol=0)
    full = torch.empty(dist.get_world_size() * mu['chunk'])
    dist.all_gather_into_tensor(full, mu['master'].reshape(-1))
    source = copied[0][0]
    torch.testing.assert_close(full[source:source+16], full[destination:destination+16], rtol=0, atol=0)
    opt.reset_growth_scale_moments(scales, 19)
    scalar_state = next(iter(opt._small_state.values()))
    assert torch.count_nonzero(scalar_state['exp_avg'][0][19:]) == 0
    assert torch.count_nonzero(scalar_state['exp_avg'][0][:19]) > 0
    dist.barrier()
    if dist.get_rank() == 0:
        print('Distributed CPU master/state growth check: PASS', flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distributed', action='store_true')
    args = parser.parse_args()
    if args.distributed:
        distributed_check()
        return
    torch.set_num_threads(2)
    torch.manual_seed(42)
    assert (RUN/'train.py').read_text() == render()
    t = load()
    x = torch.randn(8, 16, requires_grad=True)
    w1 = torch.randn(32, 16, requires_grad=True) * .1
    w2 = torch.randn(16, 16, requires_grad=True) * .1
    gu = x @ w1.t()
    dy = torch.randn(8, 16)
    y = t._swiglu_hidden(gu) @ w2.t()
    refs = torch.autograd.grad(y, (x, w1, w2), dy)
    dgu = t._swiglu_grad(dy, gu, w2)
    dw1, dw2 = t._swiglu_wgrad(dy, x, gu, dgu)
    for got, ref in zip((dgu @ w1, dw1, dw2), refs):
        torch.testing.assert_close(got, ref, atol=2e-6, rtol=2e-5)

    # Compare fused transitions with the previous explicit residual arithmetic,
    # including the two-output gradient and bf16 input-gradient rounding.
    for dtype in (torch.float32, torch.bfloat16):
        x=torch.randn(2,16,32,dtype=dtype,requires_grad=True)
        x0=torch.randn(2,16,32,dtype=torch.bfloat16,requires_grad=True)
        scale=torch.tensor([.9,.1],requires_grad=True)
        dr=torch.randn_like(x,dtype=torch.float32)
        dh=torch.randn_like(x,dtype=torch.bfloat16)
        ref_r=scale[0].float()*x.float()+scale[1].float()*x0.float()
        ref_h=t.norm(ref_r).to(torch.bfloat16)
        ref_grads=torch.autograd.grad((ref_r,ref_h),(x,x0,scale),(dr,dh))
        got_r,got_h=t._mix_norm32(x,x0,scale)
        got_grads=torch.autograd.grad((got_r,got_h),(x,x0,scale),(dr,dh))
        for got,ref in zip((got_r,got_h,*got_grads),(ref_r,ref_h,*ref_grads)):
            torch.testing.assert_close(got,ref,rtol=0,atol=0)
    r=torch.randn(2,16,32,requires_grad=True)
    branch=torch.randn(2,16,32,dtype=torch.bfloat16,requires_grad=True)
    ref_r=r+.75*branch.float()
    ref_h=t.norm(ref_r).to(torch.bfloat16)
    ref_grads=torch.autograd.grad((ref_r,ref_h),(r,branch),(dr,dh))
    got_r,got_h=t._add_norm32(r,branch,.75)
    got_grads=torch.autograd.grad((got_r,got_h),(r,branch),(dr,dh))
    for got,ref in zip((got_r,got_h,*got_grads),(ref_r,ref_h,*ref_grads)):
        torch.testing.assert_close(got,ref,rtol=0,atol=0)
    got=t._residual_add32(r,branch,.75)
    ref=r+.75*branch.float()
    for a,b in zip(torch.autograd.grad(got,(r,branch),dr),
                   torch.autograd.grad(ref,(r,branch),dr)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    cfg = t.GPTConfig(sequence_len=32, vocab_size=128, n_layer=22, n_head=4, n_embd=32,
                      value_embeds=3, ngram_tables=0, use_smear=True)
    model = t.GPT(cfg)
    model.init_weights()
    # Check replay on a nonzero late XSA/value-embedding branch, including all
    # input, value-table and parameter gradients. No runtime/data resources.
    attn=model.blocks[16].attn
    torch.nn.init.normal_(attn.c_proj.weight,std=.02)
    h=torch.randn(2,16,32,requires_grad=True)
    ve=torch.randn_like(h,requires_grad=True)
    cos,sin=model.cos[:,:16],model.sin[:,:16]
    inputs=(h,ve,*attn.parameters())
    dy=torch.randn_like(h)
    ref=attn(h,cos,sin,ve)
    ref_grads=torch.autograd.grad(ref,inputs,dy)
    got=t.recompute_attention(attn,h,cos,sin,ve)
    got_grads=torch.autograd.grad(got,inputs,dy)
    torch.testing.assert_close(got,ref,rtol=0,atol=0)
    for a,b in zip(got_grads,ref_grads):torch.testing.assert_close(a,b,rtol=0,atol=0)
    # Replay the learned mix and branch norm as well as nonzero XSA/value
    # attention, preserving gradients through both returned outputs.
    for dtype in (torch.float32, torch.bfloat16):
        mx=torch.randn_like(h,dtype=dtype,requires_grad=True)
        mx0=torch.randn_like(h,dtype=torch.bfloat16,requires_grad=True)
        ms=torch.tensor([.9,.1],requires_grad=True)
        mv=ve.detach().to(torch.bfloat16).requires_grad_()
        mc,mt=cos.to(torch.bfloat16),sin.to(torch.bfloat16)
        ins=(mx,mx0,ms,mv,*attn.parameters())
        ref=t._mixed_attention(attn,mx,mx0,ms,mc,mt,mv)
        dys=(torch.randn_like(ref[0]),torch.randn_like(ref[1]))
        ref_grads=torch.autograd.grad(ref,ins,dys)
        got=t.recompute_mixed_attention(attn,mx,mx0,ms,mc,mt,mv)
        got_grads=torch.autograd.grad(got,ins,dys)
        for a,b in zip((*got,*got_grads),(*ref,*ref_grads)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert model.application_indices() == list(range(19))
    assert [b.attn.ve_index for b in model.blocks[:19]] == [0,1,2]+[None]*13+[0,1,2]
    assert [i for i,b in enumerate(model.blocks) if b.attn.use_xsa] == [16,17,18]
    assert all(b.attn.ve_index is None for b in model.blocks[19:])
    tokens = torch.randint(0, 128, (2, 16))
    loss = model(tokens, tokens)
    loss.backward()
    assert all(p.grad is None for b in model.blocks[19:] for p in b.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    optimizer.step()
    snapshot = {name: p.detach().clone() for name, p in model.named_parameters()
                if not name.startswith(('transformer.h.19.', 'transformer.h.20.', 'transformer.h.21.'))}
    model.activate_growth(optimizer, 7)
    assert model.application_indices() == list(range(9))+[19,20,21]+list(range(9,19))
    for offset in range(3):
        for old,new in zip(model.blocks[6+offset].parameters(),model.blocks[19+offset].parameters()):
            torch.testing.assert_close(old,new,rtol=0,atol=0)
            assert old.data_ptr() != new.data_ptr()
    for name,p in model.named_parameters():
        if name in snapshot and name != 'block_scales':
            torch.testing.assert_close(p,snapshot[name],rtol=0,atol=0)
    optimizer.zero_grad()
    model(tokens,tokens).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for b in model.blocks[19:] for p in b.parameters())
    model.eval()
    with torch.no_grad():
        ref = model(tokens)
        future = tokens.clone();future[:,10:] = (future[:,10:]+1)%128
        torch.testing.assert_close(model(future)[:,:10],ref[:,:10],rtol=0,atol=0)
        torch.testing.assert_close(model(tokens[:1]),ref[:1],rtol=2e-5,atol=2e-6)
    with tempfile.TemporaryDirectory(prefix='frontier60-cpu-') as tmp:
        path = Path(tmp)/'checkpoint.pt'
        t.save_checkpoint(path,model,{'step':7})
        restored = t.load_for_eval(str(path),torch.device('cpu'))
        assert restored.config.growth_active
        with torch.no_grad():torch.testing.assert_close(restored(tokens),ref,rtol=0,atol=0)

    # Real production tensor shapes on meta: validate pack sizes without allocating
    # the backbone or 344 GB host tables on the local machine.
    t.HOSTMEM_EXTERNAL = True
    t._dp_world_rank = lambda: (64,0)
    t.print0 = lambda *a,**kw:None
    with torch.device('meta'):
        full = t.GPT(t.build_config())
        opt = full.setup_optimizer()
    pack = opt._muon
    count = sum(p.numel() for p in full.parameters())
    evidence = {'scope':'CPU only; no device or training data',
                'source_sha256':hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest(),
                'manual_swiglu_gradients':'PASS','routing_and_dormant_gradients':'PASS',
                'fused_fp32_residual_transitions_forward_all_gradients_exact_cpu':'PASS',
                'checkpoint_attention_xsa_ve_forward_all_gradients_exact_cpu':'PASS',
                'checkpoint_mixed_residual_attention_two_outputs_all_gradients_exact_cpu':'PASS',
                'copy_storage_existing_weights_and_new_gradients':'PASS',
                'causality_and_batch_independence':'PASS','grown_checkpoint_roundtrip':'PASS',
                'fp32_inference_constant':str(t.EVAL_COMPUTE_DTYPE),
                'allocated_backbone_parameters':count,
                'host_parameters':8*67108864*64,
                'packed_owner_chunks':pack['count'],
                'packed_gradient_bytes':pack['grads_buf'].numel()*4}
    env=dict(os.environ,OMP_NUM_THREADS='1')
    result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=4',
                           str(Path(__file__).resolve()),'--distributed'],cwd=REPO,env=env,
                          text=True,capture_output=True,timeout=120)
    index = 1 + len(list((RUN/'artifacts').glob('cpu-distributed-check*.log')))
    (RUN/f'artifacts/cpu-distributed-check-{index:02d}.log').write_text(result.stdout+'\n'+result.stderr)
    if result.returncode:raise RuntimeError(result.stdout+'\n'+result.stderr)
    evidence['four_rank_cpu_cross_owner_master_and_state_copy']='PASS'
    (RUN/'artifacts/local-checks.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence,indent=2))


if __name__ == '__main__':
    main()
