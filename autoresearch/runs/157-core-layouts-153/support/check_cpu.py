"""Validate run157 using disposable CPU fixtures; never launch training."""
import ast
import builtins
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
import torch
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0,str(ROOT))


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    tested_sha = hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest()
    try:
        import nki  # noqa: F401
    except ImportError:
        builtins.nki = SimpleNamespace(jit=lambda function:function)
    train = load('_run157_cpu_check',RUN/'train.py')
    from prepare import Tokenizer
    from core_eval.evaluator import batch_sequences_mc
    tokenizer = Tokenizer.from_directory()
    assert train.COMPUTE_DTYPE == torch.bfloat16 and train.EVAL_COMPUTE_DTYPE == torch.float32
    assert train.R154_END_MARGIN == 400 and train.R154_ROLL_FREEZE and train.R154_GENTLE_STOP
    assert not train.R154_EMA_FALLBACK
    try:
        train.LateGroupEMA.blended_shards(SimpleNamespace(samples=0))
    except RuntimeError as exc:
        assert 'No tail EMA' in str(exc)
    else:
        raise AssertionError('Actual zero-sample EMA branch must refuse')
    base = ROOT/'autoresearch/runs/154-stack-153/artifacts/submission-f5ssafe2-20261104-01/train.py'
    assert hashlib.sha256(base.read_bytes()).hexdigest() == '85c8f2ef36a81111050bb3e5d273524eb4fb144437bc408519398fca118193fd'
    assert (RUN/'train.py').stat().st_size+(RUN/'inference.py').stat().st_size <= 1048576
    trees = [ast.parse(p.read_text()) for p in [base,RUN/'train.py']]
    def node(tree,name):
        return next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
    preserved = ['GPT','GPTConfig','HostMemory','PackedAnvilAdamW','Stream154','softcap_ce_bwd3_ip_k150']
    for name in preserved:
        assert ast.dump(node(trees[0],name),include_attributes=False) == ast.dump(node(trees[1],name),include_attributes=False),name
    old = ast.parse((ROOT/'autoresearch/runs/155-native-rank-154/train.py').read_text())
    kernels = [node(old,'softcap_ce_bwd155'),node(trees[1],'softcap_ce_bwd157')]
    for k in kernels:
        k.name = 'same_signed_kernel'
    assert ast.dump(kernels[0],include_attributes=False) == ast.dump(kernels[1],include_attributes=False)

    # Authored fixtures are used only in this checker, never by the trainer.
    question = 'Which material is used to make this sample item?'
    options = list(zip('ABCDE',['wooden boards','stone blocks','metal sheets','glass panels','plastic pieces']))
    document = question+'\n'+'\n'.join(f'{label}. {text}' for label,text in options)+'\nAnswer: C\n'
    native = [payload for kind,payload in train.mc_items(document) if kind=='aux157']
    assert len(native) == 1
    mc = train.NativePool157('mc')
    mc.add(native[0])
    mc.add(native[0])
    assert len(mc.records)==1 and mc.stats['duplicate']==1
    info = mc.snapshot(tokenizer)
    peer = train.NativePool157('mc')
    peer.add(native[0]); other = peer.snapshot(tokenizer)
    owners = mc.assign([info,other],0)
    peer.assign([info,other],1)
    assert len(owners)==1 and not peer.pending
    first,second = mc.take(tokenizer),mc.take(tokenizer)
    assert first[3]=='text' and second[3]=='letter' and mc.take(tokenizer) is None
    assert max(mc.used.values())==2
    dual = train.NativePool157('mc')
    dual.add(native[0]); dual.add(train._r157_native_mc(question+' Explain the selected choice.',options,'C')[1])
    di = dual.snapshot(tokenizer); dual.assign([di],0)
    one,two,three = dual.take(tokenizer),dual.take(tokenizer),dual.take(tokenizer)
    assert one[0]==two[0] and one[3]=='text' and two[3]=='letter' and three[0]!=one[0]
    conflict = train.NativePool157('mc')
    conflict.add(native[0])
    conflict.add(train._r157_native_mc(question,options,'A')[1])
    assert not conflict.records and conflict.conflicts
    cross_a,cross_b = train.NativePool157('mc'),train.NativePool157('mc')
    cross_a.add(native[0]); cross_b.add(train._r157_native_mc(question,options,'A')[1])
    ai,bi = cross_a.snapshot(tokenizer),cross_b.snapshot(tokenizer)
    assert not cross_a.assign([ai,bi],0)

    passage = ('A workshop contains red cupboards beside a long entrance corridor. '
               'The workers keep labelled boxes and written records on the shelves. '
               'Visitors follow the marked walkway and return their equipment after use. ')
    source = passage+'\nQuestion: Where are the written records stored?\nAnswer: on the shelves beside the marked entrance corridor\nQuestion: What must visitors return after use?\nAnswer: their equipment\nQuestion: What stands beside the corridor?\nAnswer: the red cupboards\n'
    entries = [json.loads(payload) for _,payload in train._r157_native_entries(source)]
    qa = [r for r in entries if r['kind']=='qa']
    assert len(qa)==2 and qa[1]['answer']=='the red cupboards'
    assert qa[1]['prefix']+qa[1]['answer'] in source
    assert 'on the shelves beside the marked entrance corridor' in qa[1]['prefix']
    assert not train._r157_native_entries('ground truth answers dataset\n'+source)
    pools = {kind:train.NativePool157(kind) for kind in ('mc','qa','word')}
    pools['mc'].add(native[0])
    for r in qa:
        pools['qa'].add(json.dumps(r))
    pools['word'].add(json.dumps({'kind':'word','prefix':'The shipping note records the package number as','answer':' 123'}))
    for pool in pools.values():
        local = pool.snapshot(tokenizer)
        pool.assign([local],0)
    train._R157.update(pools=pools,initialized=True,sealed=True,tokenizer=tokenizer,bounds=(.1,.2,.5,.7))
    train._SELECT_STATE['progress'] = .4
    x = torch.arange(16*1024,dtype=torch.int32).reshape(16,1024)%32000
    y = (x+1)%32000
    for ordinal,kind in ((0,'mc'),(2,'qa'),(6,'word'),(1,'none')):
        nx,ny,meta = train._r157_pack(x,y,ordinal)
        assert meta['kind']==kind and nx.shape==ny.shape==(16,1024)
        torch.testing.assert_close(nx[:14],x[:14],rtol=0,atol=0)
        torch.testing.assert_close(ny[:14],y[:14],rtol=0,atol=0)
        assert meta['metadata'].shape==(4,16*1024)
        if kind=='mc':
            torch.testing.assert_close(meta['metadata'][1:3].sum(-1),torch.ones(2))
            record = next(iter(pools['mc'].records.values()))
            body,answers,_ = pools['mc'].mc_body(record)
            tokens,starts,ends = batch_sequences_mc(tokenizer,[body+a for a in answers],context_prompt=body)
            for answer,ts,si,ei in zip(answers,tokens,starts,ends):
                encoded = train._r157_boundary(tokenizer,body,answer)
                assert encoded[0]==ts and encoded[1]==si and len(ts)==ei
        elif kind!='none':
            torch.testing.assert_close(meta['metadata'][3].sum(),torch.tensor(1.))
            if kind=='word':
                # Entry weighting includes a standalone leading space AND the
                # first real digit token, not only whitespace.
                assert int((meta['metadata'][3]>0).sum())>=2
    for pool in pools.values():
        assert max(pool.used.values(),default=0)<=2 and max(pool.demo_used.values(),default=0)<=6

    # Actual nonlinear objective and full-model parameter/host-row gradients.
    torch.manual_seed(42)
    parameter = torch.nn.Parameter(torch.randn(19,17,dtype=torch.float64))
    memory = torch.nn.Parameter(torch.zeros(7,17,dtype=torch.float64))
    features = torch.randn(24,19,dtype=torch.float64)
    targets = torch.arange(24)%17
    metadata = torch.zeros((4,24),dtype=torch.float64)
    metadata[0].fill_(1); metadata[0,8:12]=0
    metadata[1,4:7]=1/3; metadata[2,9:11]=.5; metadata[3,15:17]=.5
    maximum = 0.
    for a,r,e,bias_correct in ((.2,.2,0,False),(.2,.2,0,True),(0,0,.2,False),(.06,.06,0,False),(0,0,0,False)):
        raw = features@parameter+memory[torch.arange(24)%7]
        bias = torch.zeros_like(raw)
        for i in (range(4,7) if bias_correct else range(9,11)):
            bias[i,targets[i]] = 30
        ce = F.cross_entropy(10*torch.tanh((raw+bias)/10),targets,reduction='none')
        coefficients = torch.tensor([(1-a-r-e)/metadata[0].sum(),a,r/2,1,e],dtype=torch.float64)
        value,scales = train._r157_loss_values(ce,metadata,coefficients)
        expected = (1-a-r-e)*ce[metadata[0].bool()].mean()+a*ce[4:7].mean()+r/2*F.relu(.1+ce[4:7].mean()-ce[9:11].mean())+e*ce[15:17].mean()
        torch.testing.assert_close(value,expected,rtol=1e-12,atol=1e-12)
        reference = torch.autograd.grad(expected,(parameter,memory),retain_graph=True)
        actual = torch.autograd.grad((scales.detach()*ce).sum(),(parameter,memory),retain_graph=True)
        for left,right in zip(reference,actual):
            maximum = max(maximum,float((left-right).abs().max()))
            torch.testing.assert_close(left,right,rtol=1e-12,atol=1e-12)
        assert float(reference[1].norm())>0
        partial = []
        for begin,end in ((0,12),(12,24)):
            local = coefficients.clone(); local[[0,1,2,4]]*=2; local[3]=float(begin==0)
            part,_ = train._r157_loss_values(ce[begin:end],metadata[:,begin:end],local)
            partial.append(torch.autograd.grad(part,(parameter,memory),retain_graph=True))
        for index,left in enumerate(reference):
            torch.testing.assert_close(left,(partial[0][index]+partial[1][index])/2,rtol=1e-12,atol=1e-12)
    stream = SimpleNamespace(reserve=532.,freeze_at=220.,roll154=True,disabled=None,
                             table_bytes=206158430208,v_plan=.5,n_tab=16)
    plan = train._r157_plan(stream,1800)
    assert plan['bounds'][0]<plan['bounds'][1]<plan['bounds'][2]<plan['bounds'][3]<plan['stop']
    assert plan['last_planned_freeze_seconds']>plan['first_freeze_seconds']
    try:
        train._r157_plan(stream,14400)
    except ValueError:
        pass
    else:
        raise AssertionError('run157 preparation must not silently enable full mode')
    train._R157['device_meta']=train._R157['device_coeff']=None
    config = train.GPTConfig(sequence_len=1024,vocab_size=32768,n_layer=2,n_head=1,n_embd=16,
        use_bigram_hash=False,xsa_last_n=1,use_smear=True,use_ortho_init=False,value_embeds=1,
        hostmem_heads=1,hostmem_rows=32,hostmem_dim=8,hostmem_prime=31,hostmem_spec=((3,5),),
        hostmem_table_fp8=True,ngram_orders=(2,),ngram_buckets=64,ngram_topm=1,ngram_format='v2+prev')
    model = train.GPT(config); model.init_weights()
    with tempfile.TemporaryDirectory(prefix='run157-cpu-') as temporary:
        checkpoint = Path(temporary)/'tiny.pt'
        train.save_checkpoint(checkpoint,model,{'cpu_fixture_only':True})
        inference = load('_run157_inference',RUN/'inference.py')
        wrapped = inference.load_for_eval(str(checkpoint),torch.device('cpu'))
        from core_eval import evaluator
        before = evaluator.snapshot_model_state(wrapped)
        evaluator.validate_inference_behavior(wrapped,torch.device('cpu'),32768,batch_sizes=(2,))
        evaluator.assert_model_state_unchanged(wrapped,before)
        with torch.no_grad():
            logits = wrapped(torch.arange(8).reshape(1,8))
        assert logits.dtype==torch.float32 and logits.shape==(1,8,32768)
    assert hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest()==tested_sha,'source changed during CPU validation'
    result = {'status':'PASS','execution':'disposable CPU fixtures, no training/device work',
              'train_sha256':tested_sha,
              'inference_sha256':hashlib.sha256((RUN/'inference.py').read_bytes()).hexdigest(),
              'parent_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),
              'preserved_AST':preserved,'signed_kernel':'AST-identical to run155',
              'parser_packing':'native MC text/letter views, conflicts/ownership/caps, contiguous QA, official answer boundaries, numeric whitespace/content entry',
              'max_full_model_gradient_error':maximum,'distributed_gradient_normalization':'PASS, unequal local LM counts',
              'finalization_plan':plan,'zero_sample_ema':'refuses actual branch',
              'inference':'FP32,32768logits,causal,batch-independent,state-preserving',
              'unmeasured':['native device compilation/parity','global native supply','HBM/speed','both full scorer results']}
    (RUN/f'artifacts/cpu-validation-{result["train_sha256"][:12]}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
