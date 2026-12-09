"""Validate run155 on disposable CPU fixtures, without training or device work."""
import builtins
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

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
    try:
        import nki  # noqa: F401
    except ImportError:
        builtins.nki = SimpleNamespace(jit=lambda function:function)
    train = load('_run155_cpu_check',RUN/'train.py')
    from prepare import Tokenizer
    from core_eval.evaluator import batch_sequences_mc
    tokenizer = Tokenizer.from_directory()
    assert train._R155['enabled']
    assert train.R151_LATE_FROM == 1
    assert train.R153_QAMC == 0
    assert train.COMPUTE_DTYPE == torch.bfloat16
    assert train.EVAL_COMPUTE_DTYPE == torch.float32
    assert train.R154_END_MARGIN == 400
    assert not train.R154_EMA_FALLBACK
    try:
        train.LateGroupEMA.blended_shards(SimpleNamespace(samples=0))
    except RuntimeError as exc:
        assert 'No tail EMA samples' in str(exc)
    else:
        raise AssertionError('run155 must reject a zero-sample EMA, including in frozen source')
    assert (RUN/'train.py').stat().st_size+(RUN/'inference.py').stat().st_size <= 1048576

    # Authored unit fixture only; this text is never loaded by the trainer.
    question = 'Which material is used to make this fixture item?'
    options = list(zip('ABCDE',['wooden boards','stone blocks','metal sheets','glass panels','plastic pieces']))
    document = question+'\n'+'\n'.join(f'{label}. {text}' for label,text in options)+'\nAnswer: C\n'
    parsed = [text for kind,text in train.mc_items(document) if kind=='rankmc']
    assert len(parsed)==1
    assert 'rankmc' in train.TASKMIX_KINDS
    intake = train.NativeRankPool155()
    train._R155['pool'] = intake
    train.taskmix_documents([document],{})
    assert len(intake.records)==1
    pool = train.NativeRankPool155()
    pool.add('rankmc',parsed[0])
    assert len(pool.records)==1
    key = next(iter(pool.records))
    assert len(pool.records[key]['options'])==5
    pool.add('qamc',parsed[0])
    assert len(pool.records)==1
    rotated = options[2:]+options[:2]
    rotated = list(zip('ABCDE',[value for _,value in rotated]))
    pool.add(*train._r155_native_item(question,rotated,'A'))
    assert len(pool.records)==1 and pool.stats['duplicate']==1
    local = pool.snapshot(tokenizer,384)
    other = train.NativeRankPool155()
    other.add('rankmc',parsed[0])
    other_info = other.snapshot(tokenizer,384)
    owners = pool.assign([local,other_info],0)
    other.assign([local,other_info],1)
    assert len(owners)==1 and not other.pending
    first,second = pool.take(),pool.take()
    assert first[0]==second[0]==key and pool.take() is None
    assert max(pool.used.values())==2
    conflict = train.NativeRankPool155()
    conflict.add('rankmc',parsed[0])
    conflict.add(*train._r155_native_item(question,options,'A'))
    assert not conflict.records and len(conflict.conflicts)==1

    # Independent cross-rank conflicting labels must exclude every copy.
    peer = train.NativeRankPool155()
    peer.add(*train._r155_native_item(question,options,'A'))
    peer_info = peer.snapshot(tokenizer,384)
    another = train.NativeRankPool155()
    another.add('rankmc',parsed[0])
    another_info = another.snapshot(tokenizer,384)
    assert not another.assign([another_info,peer_info],0)

    packing = train.NativeRankPool155()
    packing.add('rankmc',parsed[0])
    pinfo = packing.snapshot(tokenizer,384)
    packing.assign([pinfo],0)
    train._R155.update(pool=packing,initialized=True,sealed=True,tokenizer=tokenizer,bounds=(.6,.65,.9,.92))
    train._SELECT_STATE['progress'] = .7
    x = torch.arange(16*1024,dtype=torch.int32).reshape(16,1024)%32000
    y = (x+1)%32000
    nx,ny,info = train._r155_pack(x,y,0)
    assert info['pair'] and nx.shape==ny.shape==(16,1024)
    torch.testing.assert_close(nx[:14],x[:14],rtol=0,atol=0)
    torch.testing.assert_close(ny[:14],y[:14],rtol=0,atol=0)
    assert info['metadata'].shape==(3,16*1024)
    torch.testing.assert_close(info['metadata'][1:].sum(-1),torch.ones(2))
    record = packing.records[key]
    prompts = [record['body']+'\nAnswer: '+text for text in record['options']]
    tokens,starts,ends = batch_sequences_mc(tokenizer,prompts,context_prompt=record['body']+'\nAnswer:')
    for (encoded,start),reference,si,ei in zip(record['encoded'],tokens,starts,ends):
        assert encoded==reference and start==si and len(encoded)==ei
    positive_tokens,_ = record['encoded'][record['index']]
    assert nx[14,:len(positive_tokens)].tolist()==positive_tokens
    assert nx[14,len(positive_tokens)]==tokenizer.get_bos_token_id()
    assert not train._r155_pack(x,y,1)[2]['pair']

    # The actual embedded loss, both signs, nonlinear forward and global denominators.
    torch.manual_seed(42)
    parameter = torch.nn.Parameter(torch.randn(19,17,dtype=torch.float64))
    memory = torch.nn.Parameter(torch.zeros(7,17,dtype=torch.float64))
    features = torch.randn(24,19,dtype=torch.float64)
    row_ids = torch.arange(24)%7
    targets = torch.arange(24)%17
    metadata = torch.zeros((3,24),dtype=torch.float64)
    metadata[0].fill_(1)
    metadata[1,4:7] = 1/3
    metadata[2,9:11] = .5
    metadata[0,8:12] = 0
    max_error = 0.0
    memory_norms = []
    for active,phase in ((True,1.0),(False,1.0),(True,.3),(True,0.0)):
        logits = features@parameter+memory[row_ids]
        bias = torch.zeros_like(logits)
        indices = range(9,11) if active else range(4,7)
        for i in indices:
            bias[i,targets[i]] = 30
        ce = F.cross_entropy(10*torch.tanh((logits+bias)/10),targets,reduction='none')
        a = r = .2*phase
        coefficients = torch.tensor([(1-a-r)/float(metadata[0].sum()),a,r/2,1],dtype=torch.float64)
        loss,scales = train._r155_loss_values(ce,metadata,coefficients)
        correct = ce[4:7].mean()
        wrong = ce[9:11].mean()
        reference = (1-a-r)*ce[metadata[0].bool()].mean()+a*correct+r/2*F.relu(.1+correct-wrong)
        torch.testing.assert_close(loss,reference,rtol=1e-12,atol=1e-12)
        expected = torch.autograd.grad(reference,(parameter,memory),retain_graph=True)
        actual = torch.autograd.grad((scales.detach()*ce).sum(),(parameter,memory),retain_graph=True)
        for left,right in zip(expected,actual):
            error = float((left-right).abs().max())
            assert error<1e-12 and torch.isfinite(right).all()
            max_error = max(max_error,error)
        memory_norms.append(float(expected[1].norm()))
        # Simulate averaging two ranks whose valid LM counts differ.
        partial = []
        for begin,end in ((0,12),(12,24)):
            local_coeff = coefficients.clone()
            local_coeff[:3] *= 2
            local_coeff[3] = float(begin==0)
            local,_ = train._r155_loss_values(ce[begin:end],metadata[:,begin:end],local_coeff)
            partial.append(torch.autograd.grad(local,(parameter,memory),retain_graph=True))
        for index,left in enumerate(expected):
            mean = (partial[0][index]+partial[1][index])/2
            assert float((left-mean).abs().max())<1e-12
    assert all(value>0 for value in memory_norms)
    raw = torch.randn(24,17,dtype=torch.float32)
    normalizer = torch.logsumexp(train._softcap(raw),dim=1,keepdim=True)
    head_value,head_scales = train._r155_head_loss(raw,normalizer,targets,metadata.float(),coefficients.float())
    head_reference,reference_scales = train._r155_loss_values(
        F.cross_entropy(train._softcap(raw),targets,reduction='none'),metadata.float(),coefficients.float())
    torch.testing.assert_close(head_value,head_reference)
    torch.testing.assert_close(head_scales,reference_scales)
    for budget,freeze in ((14400,13287),(1800,672)):
        with tempfile.TemporaryDirectory(prefix='rank155-phase-') as temporary:
            stream = SimpleNamespace(reserve=532,freeze_at=freeze)
            train._r155_setup(temporary,stream,budget,tokenizer,0,1,None,torch.device('cpu'))
            start,peak,hold,end = train._R155['bounds']
            assert train._r155_phase(start)==0 and train._r155_phase(end)==0
            assert train._r155_phase((peak+hold)/2)==1

    # No training metadata is active during checkpoint inference.
    train._R155['device_meta'] = train._R155['device_coeff'] = None
    config = train.GPTConfig(sequence_len=1024,vocab_size=32768,n_layer=2,n_head=1,n_embd=16,
        use_bigram_hash=False,xsa_last_n=1,use_smear=True,use_ortho_init=False,value_embeds=1,
        hostmem_heads=1,hostmem_rows=32,hostmem_dim=8,hostmem_prime=31,
        hostmem_spec=((3,5),),hostmem_table_fp8=True,ngram_orders=(2,),ngram_buckets=64,
        ngram_topm=1,ngram_format='v2+prev')
    torch.manual_seed(42)
    model = train.GPT(config)
    model.init_weights()
    with tempfile.TemporaryDirectory(prefix='rank155-checkpoint-') as temporary:
        checkpoint = Path(temporary)/'tiny.pt'
        train.save_checkpoint(checkpoint,model,{'cpu_fixture_only':True})
        inference = load('_run155_inference',RUN/'inference.py')
        wrapped = inference.load_for_eval(str(checkpoint),torch.device('cpu'))
        from core_eval import evaluator
        before = evaluator.snapshot_model_state(wrapped)
        evaluator.validate_inference_behavior(wrapped,torch.device('cpu'),32768,batch_sizes=(2,))
        evaluator.assert_model_state_unchanged(wrapped,before)
        with torch.no_grad():
            out = wrapped(torch.arange(8).reshape(1,8))
        assert out.dtype==torch.float32 and out.shape==(1,8,32768)
    report = {'status':'PASS','train_sha256':hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest(),
        'inference_sha256':hashlib.sha256((RUN/'inference.py').read_bytes()).hexdigest(),
        'native_source_parser':'original five options preserved; QAMC excluded',
        'deduplication':'rotations, within-rank and cross-rank conflicting keys, single-rank ownership, max two presentations',
        'packing':'16x1024; raw rows preserved; exact official-tokenizer answer boundaries; BOS-separated filler',
        'max_parameter_gradient_error':max_error,'memory_gradients':'nonzero and matching',
        'global_normalization':'two-rank mean with unequal LM counts matches global reference',
        'phase_plans':'full and probe fit inherited 400s-margin finalization schedules',
        'zero_sample_ema':'Actual frozen blended_shards branch refuses unaveraged weights',
        'inference':'FP32, full vocabulary, causal, batch-independent, state-preserving',
        'limitations':'CPU fixtures only; no real all-rank bank census, NKI device compile/parity, timing or quality evidence'}
    output = RUN/f"artifacts/cpu-validation-{report['train_sha256'][:12]}.json"
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
