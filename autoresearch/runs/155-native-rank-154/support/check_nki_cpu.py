"""Run the signed CE kernel in NKI's CPU simulator; never open a device."""
import importlib.util
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
import nki
import torch

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0,str(ROOT))
spec = importlib.util.spec_from_file_location('_rank155_nki_cpu',RUN/'train.py')
train = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = train
spec.loader.exec_module(train)


@nki.jit
def simulate_signed(logits,targets,lse,scales):
    train.softcap_ce_bwd155(logits,targets,lse,scales,10.0,chunk=2048,group=1)
    return logits


@nki.jit
def simulate_parent(logits,targets,lse,scale):
    train.softcap_ce_bwd3_ip_k150(logits,targets,lse,scale,10.0,chunk=2048,group=1)
    return logits


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    report = []
    for dtype in (torch.float32,torch.bfloat16):
        logits = torch.randn(512,2048,dtype=dtype)
        targets = torch.arange(512,dtype=torch.int32)%2048
        lse = torch.logsumexp(10*torch.tanh(logits.float()/10),dim=1,keepdim=True)
        signs = torch.tensor(([1.0,0.0,-1.0]*171)[:512],dtype=torch.float32)
        scalar = torch.full((1,),1e-3,dtype=torch.float32)
        constant = scalar.expand(512).clone()
        parent = nki.simulate(simulate_parent[2])(logits.clone(),targets,lse,scalar)
        same = nki.simulate(simulate_signed[2])(logits.clone(),targets,lse,constant)
        signed = nki.simulate(simulate_signed[2])(logits.clone(),targets,lse,constant*signs)
        expected = parent*signs[:,None].to(dtype)
        assert torch.equal(parent,same),'all-ones simulator mismatch'
        assert torch.equal(expected,signed),'signed simulator mismatch'
        report.append({'dtype':str(dtype),'shape':[512,2048],
            'all_ones_bitwise':True,'signed_bitwise':True,
            'max_error':float((expected.float()-signed.float()).abs().max())})
    result = {'status':'PASS','execution':'nki.simulate, LNC2 grid, CPU only',
        'train_sha256':hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest(),
        'cases':report,'limitations':'Simulator does not validate native compilation, HBM, runtime scheduling or speed.'}
    (RUN/f"artifacts/nki-cpu-validation-{result['train_sha256'][:12]}.json").write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
