import torch
import json
torch.set_num_threads(8)
s=torch.load('autoresearch/runs/11-architectural-gates/out/probe/probe-1800-repair-05/architectural-forward-diagnostic.pt',weights_only=True)
x,w1,w2,b,scale=s['native_operands']; z=s['preactivation']; reference=s['reference_preactivation']; results={}
for name,a,b in [('fp64',x.double(),w1.double()),('fp32',x.float(),w1.float()),('bf16w',x.double(),w1.bfloat16().double()),('tf32w',x.double(),(w1.view(torch.int32)&-8192).view(torch.float32).double()),('bf16dot',x.bfloat16(),w1.bfloat16())]:
 p=(a@b.T).double(); results[name]={'native_relative_l2':float((p-z).norm()/z.norm()),'reference_relative_l2':float((p-reference).norm()/reference.norm()),'native_maxabs':float((p-z).abs().max())}
xh=x.float().bfloat16().float();wh=w1.bfloat16().float();xl=x.float()-xh;wl=w1-wh
p=((xh@wh.T+xh@wl.T)+(xl@wh.T+xl@wl.T)).double();results['split']={'native_relative_l2':float((p-z).norm()/z.norm()),'reference_relative_l2':float((p-reference).norm()/reference.norm())}
print(json.dumps(results,indent=2))
