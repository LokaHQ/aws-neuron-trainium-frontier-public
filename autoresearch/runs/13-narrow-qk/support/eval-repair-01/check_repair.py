import ast
import importlib.util
import sys
import types
import json
import hashlib
from pathlib import Path
import torch
root=Path.cwd();run=root/'autoresearch/runs/13-narrow-qk'
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
old=load(run/'train.py','eval_repair_old');new=load(run/'support/eval-repair-01/train.py','eval_repair_new')
before=(run/'train.py').read_text();after=(run/'support/eval-repair-01/train.py').read_text()
expected=before.replace('if x.device.type == "neuron":\n            assert self.use_nki_merge and self.use_fp8_qkv and QKV_ROPE_FUSED','if x.device.type == "neuron" and self.use_nki_merge:\n            assert self.use_fp8_qkv and QKV_ROPE_FUSED').replace('if __name__ == "__main__":','if __name__ == "__main__":\n    raise RuntimeError("Evaluation-only repair; training is frozen in ../../train.py")')
assert after==expected
assert ast.dump(ast.parse(after))==ast.dump(ast.parse(expected))
# Actual Attention forward, with only its device tag replaced: old dispatch incorrectly asserts.
config=new.GPTConfig(sequence_len=8,vocab_size=32,n_layer=1,n_head=2,n_embd=32,value_embeds=0,xsa_last_n=0)
a=new.CausalSelfAttention(config,0);b=old.CausalSelfAttention(old.GPTConfig(**vars(config)),0);b.load_state_dict(a.state_dict())
q=torch.randn(1,2,8,16);k=torch.randn_like(q);v=torch.randn_like(q)
a.eager_preamble=lambda *args:(q,k,v);b.eager_preamble=lambda *args:(q,k,v)
x=types.SimpleNamespace(shape=(1,8,32),device=types.SimpleNamespace(type='neuron'))
try:b.eager_forward(x,None,None)
except AssertionError:pass
else:raise AssertionError('Original Neuron evaluation assertion was not reproduced')
result=a.eager_forward(x,None,None);ref=a.c_proj(torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True,scale=new.QK_SOFTMAX_GAIN/(12**.5)).transpose(1,2).contiguous().view(1,8,32));assert torch.equal(result,ref)
# Real model CPU path/checkpoint semantics, two dtype configurations.
checks=[]
for dtype in [torch.float32,torch.bfloat16]:
 old.COMPUTE_DTYPE=dtype;new.COMPUTE_DTYPE=dtype
 kwargs=dict(sequence_len=32,vocab_size=64,n_layer=3,n_head=2,n_embd=32,value_embeds=1,xsa_last_n=1,use_bigram_hash=False)
 torch.manual_seed(42);m1=old.GPT(old.GPTConfig(**kwargs));m1.init_weights()
 torch.manual_seed(42);m2=new.GPT(new.GPTConfig(**kwargs));m2.init_weights();m2.load_state_dict(m1.state_dict())
 ids=torch.randint(0,64,(2,16));z1=m1(ids);z2=m2(ids);assert torch.equal(z1,z2);z1.float().square().sum().backward();z2.float().square().sum().backward()
 for (n,p1),(n2,p2) in zip(m1.named_parameters(),m2.named_parameters()):
  assert n==n2
  if p1.grad is not None:assert torch.equal(p1.grad,p2.grad),n
 checks.append(str(dtype))
report={'status':'passed','scope':'CPU exact branch/AST/logits/gradients; no native device proof yet','dtype_checks':checks,'original_Neuron_false_flag_failure_reproduced':True,'repaired_false_flag_dispatch_exact':True,'training_source_unchanged':hashlib.sha256((run/'train.py').read_bytes()).hexdigest()}
(run/'artifacts/eval-repair-01-cpu-checks.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
