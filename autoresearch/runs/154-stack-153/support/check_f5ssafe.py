"""Review the exact f5s-safe upload on disposable local CPU fixtures."""
import ast
import builtins
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
PACKAGE = RUN/'artifacts/submission-f5ssafe-20261104-01'
sys.path.insert(0,str(ROOT))


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    try:
        import nki  # noqa:F401
    except ImportError:
        builtins.nki = SimpleNamespace(jit=lambda f:f)
    data = (PACKAGE/'train.py').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='aa41568067c7c7185c28245999d62025a1a94d84fff4c1076159f116f485045f'
    ast.parse(data.decode(),feature_version=(3,11))
    assert len(data)+(PACKAGE/'inference.py').stat().st_size<=1048576
    train = load('_f5ssafe_cpu',PACKAGE/'train.py')
    assert train.COMPUTE_DTYPE==torch.bfloat16 and train.EVAL_COMPUTE_DTYPE==torch.float32
    assert train.HOSTMEM_ROWS==201326592 and len(train.HOSTMEM_HEADS)==16
    assert train.HOSTMEM_STALENESS==2 and train.R154_ROLL_FREEZE
    assert train.R154_GENTLE_STOP and train.R154_END_MARGIN==400 and train.R154_SAFETY==2.5
    assert train.R154_CASE_LATE==.75 and train.R151_LATE_FROM==.75
    assert train._r154_roll_want(1,16,200,100,0,0,0,10)==11
    assert train._r154_roll_want(1,16,100,100,50,50,10,0)==1
    assert train._r154_roll_want(1,16,100,100,2000,50,10,0)==16
    assert train._r154_roll_end(100,50,[100,100],[0,140],10)==150

    # Actual overlay must replace only frozen heads, using saved FP8 bytes.
    rows,dim,width,tokens = 32,8,2,3
    values = (torch.arange(rows*width*dim).float()%32/8).to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows*width,dim)
    outputs = [torch.full((tokens*width,dim),77,dtype=torch.uint8) for _ in range(2)]
    host = SimpleNamespace(width=width,dim=dim,_wq=values.view(torch.int8),_codes150=outputs,
                           roll_fail154=None,rank=0)
    keys = torch.tensor([1,rows+2,3,rows+4,5,rows+6],dtype=torch.int64)
    train.HostMemory._gather_roll154(host,keys,0,torch.tensor([0]))
    torch.testing.assert_close(outputs[0].view(tokens,width,dim)[:,0],values[[1,3,5]],rtol=0,atol=0)
    assert bool((outputs[0].view(tokens,width,dim)[:,1]==77).all()) and host.roll_fail154 is None

    plan_rows = []
    original_probe = train._r154_probe
    for speed in (.10,.25,.5,1.5):
        with tempfile.TemporaryDirectory(prefix='f5ssafe-plan-') as temporary:
            train._r154_probe = lambda *args,_speed=speed:_speed
            tail = SimpleNamespace(numel=lambda:1140000000,element_size=lambda:4)
            model = SimpleNamespace(named_parameters=lambda:[('weight',tail)],named_buffers=lambda:[])
            host = SimpleNamespace(int8=True,n_hashed=16,rows=201326592,dim=64,world=1,group=None,native=object())
            reserve = train.CHECKPOINT_RESERVE_SECONDS+train.HOSTMEM_RESERVE_SECONDS+train.NGRAM_RESERVE_SECONDS
            stream = train.Stream154(Path(temporary),model,host,reserve,14400,0)
            assert stream.disabled is None and stream.roll154
            assert 0 < stream.freeze_at < 14400-stream.reserve < 14400-400
            anchor = train._r154_starts((14400-stream.reserve)/14400,14400,.9,.83,.8)
            assert anchor['ema_start']<(14400-stream.reserve)/14400
            assert anchor['build_at']<(14400-stream.reserve)/14400
            slot = train.R154_SAFETY*stream.table_bytes/1e9/stream.v_plan/16
            assert stream.freeze_at+15*slot < 14400-stream.reserve
            plan_rows.append({'probe_gb_s':speed,'planned_gb_s':stream.v_plan,'reserve_seconds':stream.reserve,
                              'first_freeze_seconds':stream.freeze_at,'last_freeze_seconds':stream.freeze_at+15*slot,'ema_start':anchor['ema_start']})
    train._r154_probe = original_probe

    config = train.GPTConfig(sequence_len=1024,vocab_size=32768,n_layer=2,n_head=1,n_embd=16,
        use_bigram_hash=False,xsa_last_n=1,use_smear=True,use_ortho_init=False,value_embeds=1,
        hostmem_heads=1,hostmem_rows=32,hostmem_dim=8,hostmem_prime=31,
        hostmem_spec=((3,5),),hostmem_table_fp8=True,ngram_orders=(2,),ngram_buckets=64,
        ngram_topm=1,ngram_format='v2+prev')
    model = train.GPT(config)
    model.init_weights()
    with tempfile.TemporaryDirectory(prefix='f5ssafe-inference-') as temporary:
        checkpoint = Path(temporary)/'fixture.pt'
        train.save_checkpoint(checkpoint,model,{'cpu_fixture_only':True})
        inference = load('_f5ssafe_inference',PACKAGE/'inference.py')
        wrapped = inference.load_for_eval(str(checkpoint),torch.device('cpu'))
        from core_eval import evaluator
        before = evaluator.snapshot_model_state(wrapped)
        evaluator.validate_inference_behavior(wrapped,torch.device('cpu'),32768,batch_sizes=(2,))
        evaluator.assert_model_state_unchanged(wrapped,before)
        with torch.no_grad():
            output = wrapped(torch.arange(8).reshape(1,8))
        assert output.dtype==torch.float32 and output.shape==(1,8,32768)
    result = {'status':'PASS','train_sha256':hashlib.sha256(data).hexdigest(),'torch_version':torch.__version__,
        'package':'exact source/size/Python3.11 syntax; no uploaded source changes',
        'rolling_helpers':'schedule arithmetic and frozen-head overlay exact; live heads preserved',
        'serialization':'actual streaming self-test with each controlled disk plan passed',
        'schedule_plans':plan_rows,'inference':'FP32 full vocabulary, causal, batch-independent, state-preserving',
        'limitations':['No exact-package64-rank native/rolling-freeze/gentle-stop proof','No exact-package checkpoint or BPB/CORE',
                       'Gentle-stop assumes idle write speed from startup probe; it cannot guarantee completion on an arbitrarily slow disk',
                       'Rolling fallback may skip updates or zero a frozen-head batch on errors; this is logged but quality can regress']}
    (PACKAGE/'checks/local-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
