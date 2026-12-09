"""Production-shape SwiGLU numerical checks on the authorized full 64-rank allocation."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2]))
spec = importlib.util.spec_from_file_location('native60', RUN/'train.py')
t = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = t
spec.loader.exec_module(t)


def main():
    """Compare full-shape forward and backward with bf16 PyTorch reference."""
    _,rank,_,world,device=t.init_runtime('neuron')
    if world!=64:raise RuntimeError('Native check requires all 64 ranks')
    t.COMPUTE_DTYPE=torch.bfloat16
    t._COMPILED_LIN8_PREP=torch.compile(t._fp8_lin_prep,backend='neuron',dynamic=False)
    torch.manual_seed(42)
    m,d,h=16*1024,1536,3072
    x=F.rms_norm(torch.randn(m,d,dtype=torch.bfloat16),(d,)).to(device).detach().requires_grad_()
    w1=(torch.randn(2*h,d)/math.sqrt(d)).to(device).requires_grad_()
    w2=(torch.randn(d,h)/math.sqrt(h)).to(device).requires_grad_()
    dy=(torch.randn(m,d,dtype=torch.bfloat16)/math.sqrt(m)).to(device)
    y=t._SwiGLUMlp.apply(x,w1,w2)
    grads=torch.autograd.grad(y,(x,w1,w2),dy)
    gu=F.linear(x,w1.to(torch.bfloat16))
    gate,up=gu.chunk(2,-1)
    hidden=(F.silu(gate.float())*up.float()).to(torch.bfloat16)
    reference=F.linear(hidden,w2.to(torch.bfloat16))
    refs=torch.autograd.grad(reference,(x,w1,w2),dy)
    residual=torch.randn(16,1024,d).to(device).detach().requires_grad_()
    norm_dy=dy.view(16,1024,d)
    norm_y=t.branch_norm32(residual,torch.bfloat16)
    norm_dx=torch.autograd.grad(norm_y,residual,norm_dy)[0]
    norm_ref=F.rms_norm(residual,(d,)).to(torch.bfloat16)
    norm_ref_dx=torch.autograd.grad(norm_ref,residual,norm_dy)[0]
    bounds={'forward':.08,'dx':.10,'dw1':.12,'dw2':.08,
            'branch_norm_forward':.004,'branch_norm_dx':.0001}
    rows={}

    def compare(name,got,ref,bound):
        gf,rf=got.float(),ref.float()
        error=torch.sqrt((gf-rf).square().mean())/torch.sqrt(rf.square().mean()).clamp_min(1e-12)
        finite=torch.isfinite(gf).all().to(torch.float32)
        values=torch.stack((error,1-finite))
        dist.all_reduce(values,op=dist.ReduceOp.MAX)
        e,bad=values.cpu().tolist()
        rows[name]={'relative_rms_error_worst_rank':e,'bound':bound,'finite':bad==0}
        if bad or e>bound:raise RuntimeError(f'Fixed native numerical bound failed: {name}: {rows[name]}')

    for name,got,ref in zip(bounds,(y,*grads,norm_y,norm_dx),(reference,*refs,norm_ref,norm_ref_dx)):
        compare(name,got,ref,bounds[name])

    # Both the first-block bf16 input and later fp32 residual inputs execute in
    # production. Test the exact production two-output path at full shape.
    x0=torch.randn(16,1024,d,dtype=torch.bfloat16).to(device).detach().requires_grad_()
    scale=torch.tensor([.9,.1],device=device,requires_grad=True)
    dr=norm_dy.float()
    for dtype in (torch.float32,torch.bfloat16):
        inp=residual.detach().to(dtype).requires_grad_()
        got=t._mix_norm32(inp,x0,scale)
        g=torch.autograd.grad(got,(inp,x0,scale),(dr,norm_dy))
        rr=scale[0].float()*inp.float()+scale[1].float()*x0.float()
        ref=(rr,F.rms_norm(rr,(d,)).to(torch.bfloat16))
        rg=torch.autograd.grad(ref,(inp,x0,scale),(dr,norm_dy))
        tag='mix_fp32' if dtype==torch.float32 else 'mix_bf16'
        for suffix,a,b,bound in zip(('residual','branch','dx','dx0','dscale'),
                (*got,*g),(*ref,*rg),(1e-6,.004,.0001 if dtype==torch.float32 else .004,.004,.0001)):
            compare(tag+'_'+suffix,a,b,bound)
    got=t._compiled('add_norm32',t._add_norm32)(residual,x0,.75)
    g=torch.autograd.grad(got,(residual,x0),(dr,norm_dy))
    rr=residual+.75*x0.float()
    ref=(rr,F.rms_norm(rr,(d,)).to(torch.bfloat16))
    rg=torch.autograd.grad(ref,(residual,x0),(dr,norm_dy))
    for suffix,a,b,bound in zip(('residual','branch','dr','da'),(*got,*g),(*ref,*rg),(1e-6,.004,.0001,.004)):
        compare('add_norm_'+suffix,a,b,bound)
    got=t._compiled('residual_add32',t._residual_add32)(residual,x0,.75)
    ref=residual+.75*x0.float()
    g=torch.autograd.grad(got,(residual,x0),dr)
    rg=torch.autograd.grad(ref,(residual,x0),dr)
    for suffix,a,b,bound in zip(('residual','dr','da'),(got,*g),(ref,*rg),(1e-6,.0001,.004)):
        compare('residual_add_'+suffix,a,b,bound)
    if rank==0:
        output=Path(sys.argv[1]);output.write_text(json.dumps({'world':world,'shape':[m,d,h],
            'arithmetic':'FP8 gate/up input projection, bf16 output GEMM, fp32 nonlinear intermediates',
            'checks':rows,'status':'PASS'},indent=2)+'\n')
        print(json.dumps(rows),flush=True)
    t.synchronize(device)
    t.cleanup_runtime()


if __name__=='__main__':main()
