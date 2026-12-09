import torch
import math
import json
import torch.nn.functional as F
torch.set_num_threads(2);g=torch.Generator().manual_seed(20261011)
results=[]
for case in ('initial','learned','zero','large_residual'):
 x=torch.randn(16,1024,1024,generator=g).bfloat16();w1=torch.randn(64,1024,generator=g)/32;w2=torch.randn(4,64,generator=g)*.03;b=torch.randn(4,generator=g)*.02;s=torch.tensor([.1])
 if case=='initial':w2.zero_();b.zero_()
 if case=='zero':x.zero_()
 if case=='large_residual':x.mul_(32)
 a=[v.clone().requires_grad_() for v in (x,w1.bfloat16().float(),w2.bfloat16().float(),b,s)];r=[v.double().requires_grad_() for v in (x,w1,w2,b,s)]
 gate=1+F.linear(F.gelu(F.linear(a[0].float(),a[1])),a[2],a[3])*a[4]
 z=r[0]@r[1].T;ref=1+((z*(1+torch.erf(z/math.sqrt(2)))/2)@r[2].T+r[3])*r[4]
 outputs=[];refs=[]
 for lane in range(4):
  sk=torch.randn(x.shape,generator=g).bfloat16();up=torch.randn(x.shape,generator=g).bfloat16();outputs.append((((sk.float()*gate[...,lane:lane+1]).bfloat16()*up).float()).sum());refs.append(((sk.double()*ref[...,lane:lane+1]).bfloat16().double()*up.double()).sum())
 sum(outputs).backward();sum(refs).backward()
 results.append(dict(case=case,fp32_scale=float(a[-1].grad),fp64_scale=float(r[-1].grad),scale_relative=abs(float(a[-1].grad/r[-1].grad)-1) if float(r[-1].grad) else 0))
 # Match glue RNG draw from actual fixture.
 torch.randn(x.shape,generator=g)
print(json.dumps(results,indent=2))
