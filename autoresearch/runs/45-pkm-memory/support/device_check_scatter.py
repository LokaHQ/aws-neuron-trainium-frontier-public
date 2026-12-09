"""Native tests of duplicate-safefp32 sparse gradients, including cross-tile repeats."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import torch

RUN=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('receipt',type=Path);args=parser.parse_args()
    assert not args.receipt.exists()
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('memory_scatter46',RUN/'support/memory_scatter_nki.py')
    kernel=importlib.util.module_from_spec(spec);sys.modules[spec.name]=kernel;spec.loader.exec_module(kernel)
    device=torch.device('neuron');gen=torch.Generator().manual_seed(42)
    bounds=json.loads((RUN/'artifacts/experiment-plan.json').read_text())['numerical_bounds']
    result={'passed':False,'cases':[],'scope':'Native scatter kernel only; no training checkpoint'};begin=time.monotonic()
    try:
        for rows,requests,mode in [(256,256,'all-same'),(256,512,'many-repeats'),(8388608,8192,'mixed')]:
            if mode=='all-same':ids=torch.full((requests,),7,dtype=torch.int32)
            elif mode=='many-repeats':ids=(torch.arange(requests,dtype=torch.int32)*7)%31
            else:
                ids=torch.randint(0,rows,(requests,),dtype=torch.int32,generator=gen)
                ids[1::3]=ids[0::3][:len(ids[1::3])];ids[128:256]=ids[:128]
            source=torch.randn(requests,16,generator=gen)*.1
            expected=torch.zeros(rows,16);expected.index_add_(0,ids.long(),source)
            dsource,dids=source.to(device),ids.to(device)
            start=time.monotonic();storage=kernel.memory_gradient_zero[1](dsource,rows)
            actual=kernel.memory_gradient_scatter[2](storage,dids,dsource)
            torch.neuron.synchronize();actual=actual[:rows].cpu()
            a,b=actual.double(),expected.double();relative=(a-b).norm().item()/max(b.norm().item(),1e-30)
            maximum=(actual-expected).abs().max().item();finite=torch.isfinite(actual).all().item()
            passed=finite and relative<=bounds['device_gradient_relative_l2_lte']
            case={'rows':rows,'requests':requests,'mode':mode,'relative_l2':relative,'max_abs':maximum,'passed':passed,'seconds':time.monotonic()-start}
            result['cases'].append(case);print(json.dumps(case),flush=True);assert passed,case
        result['passed']=True
    except Exception as error:
        result['error']=repr(error);raise
    finally:
        result['wall_seconds']=time.monotonic()-begin;args.receipt.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
