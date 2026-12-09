import torch
import json
torch.set_num_threads(4)
s=torch.load('autoresearch/runs/11-architectural-gates/out/probe/probe-1800-repair-06/architectural-failure-step0-after_real_optimizer-rank0.pt',weights_only=True)
# First-event new W2/bias are zero, scale is0.1; first warmup LR=0.0008/20.
results={}
for name,initial in [('w2',0.),('bias',0.),('scale',.1)]:
 actual=s['parameters'][name].double();g=s['gradients'][name].double();lr=.0008/20;b1=.9;b2=.99;decay=.005 if name=='w2' else 0
 em=(g*(1-b1)).float().double();ev=(g.square()*(1-b2)).float().double()
 expected=initial*(1-lr*decay)-lr*(em/(1-b1))/((ev/(1-b2)).sqrt()+1e-10)
 err=actual-expected
 results[name]={'actual_norm':float(actual.norm()),'expected_norm':float(expected.norm()),'relative_l2':float(err.norm()/expected.norm().clamp_min(1e-30)),'scaled_max':float(err.abs().max()/expected.abs().max().clamp_min(1e-30)),'max_abs_error':float(err.abs().max()),'actual_min':float(actual.min()),'actual_max':float(actual.max()),'grad_min':float(g.min()),'grad_max':float(g.max())}
print(json.dumps(results,indent=2))
