"""Disposable local CPU fixtures for run156. Never starts a server experiment."""
import argparse
import builtins
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0,str(ROOT))


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def seal(train,archive,extra=None):
    tables = {f'hostmem.{k}.weight':v.view(torch.float8_e4m3fn) for k,v in enumerate(archive.views)}
    state = {**tables,**(extra or {})}
    proxy = train._Tail154(archive.writer,{f'data/{k}':(t.untyped_storage().data_ptr(),t.untyped_storage().nbytes())
                                           for k,t in enumerate(tables.values())})
    import pickle
    torch.serialization._save({'model_state':state,'model_config':{},'meta':{}},proxy,pickle,torch.serialization.DEFAULT_PROTOCOL,False)
    proxy.finish()
    archive.writer.write_end_of_file()
    archive.writer = None
    archive.sync()
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',action='store_true',help='Compile/reuse inherited CPU C++ extension locally, then compare actual quantization')
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        import nki  # noqa:F401
    except ImportError:
        builtins.nki = SimpleNamespace(jit=lambda f:f)
    train = load('_run156_cpu',RUN/'train.py')
    assert train.HOSTMEM_ROWS==402653184 and train.HOSTMEM_DIM==64
    assert len(train.HOSTMEM_HEADS)==16
    assert train._FROZEN_ENV['R119_HOSTMEM_ROWS_MULT']=='6'
    assert train.R154_END_MARGIN==400
    assert train.COMPUTE_DTYPE==torch.bfloat16 and train.EVAL_COMPUTE_DTYPE==torch.float32
    assert hashlib.sha256((RUN/'inference.py').read_bytes()).hexdigest()=='8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3'
    report = {'status':'PASS','execution':'local CPU disposable fixtures only',
              'torch_version':torch.__version__,
              'train_sha256':hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest(),
              'tables':{'heads':16,'rows':402653184,'dim':64,'bytes':16*402653184*64}}
    with tempfile.TemporaryDirectory(prefix='disk156-cpu-') as temporary:
        root = Path(temporary)
        archive = train.DiskArchive156(root/'fixture.partial',[(32,64),(48,64)])
        expected = [torch.randint(0,256,shape,dtype=torch.uint8) for shape in archive.shapes]
        # Interleave writes to disjoint rows through separately mapped owners.
        peer = train._np156.memmap(archive.path,dtype=train._np156.uint8,mode='r+',offset=archive.offsets[0],shape=(32,64))
        archive.views[0][::2].copy_(expected[0][::2])
        torch.from_numpy(peer)[1::2].copy_(expected[0][1::2])
        archive.views[1].copy_(expected[1])
        seal(train,archive,{'gain':torch.tensor([1.25])})
        for mmap in (False,True):
            state = torch.load(archive.path,weights_only=True,mmap=mmap)['model_state']
            for k,value in enumerate(expected):
                torch.testing.assert_close(state[f'hostmem.{k}.weight'].view(torch.uint8),value,rtol=0,atol=0)
        meta = torch.load(archive.path,weights_only=True,map_location='meta')['model_state']
        assert [meta[f'hostmem.{k}.weight'].untyped_storage()._checkpoint_offset for k in range(2)]==archive.offsets
        archive.close()
        report['small_archive']='PASS: offsets, multiple writable mappings, mixed shapes, eager and mmap byte equality, tail records'
        original = archive.path.read_bytes()
        try:
            train.DiskArchive156(archive.path,[(8,64)],background=False)
        except RuntimeError as exc:
            assert 'FileExistsError' in str(exc)
        else:
            raise AssertionError('Existing checkpoint was overwritten')
        assert archive.path.read_bytes()==original
        report['overwrite_guard']='PASS: existing archive refused and bytes preserved'

        # Real production records exceed ZIP32. Sparse reservation exercises
        # ZIP64 without allocating or reading a multi-gigabyte CPU fixture.
        huge = (1 << 32)+4096
        large = train.DiskArchive156(root/'zip64.partial',[(huge//64,64)],preallocate=False,background=False)
        large.views[0][-1].fill_(37)
        seal(train,large)
        loaded = torch.load(large.path,weights_only=True,mmap=True)['model_state']['hostmem.0.weight'].view(torch.uint8)
        assert loaded.numel()==huge and bool((loaded[-1]==37).all()) and bool((loaded[0]==0).all())
        large.close()
        report['zip64']='PASS: sparse >4GiB record, offset and first/last row loads'

    # Static admission arithmetic uses the complete model-tail estimate from
    # the F5S review, with no credit for unmeasured background writeback.
    tail = 4.56e9
    reserve = train.CHECKPOINT_RESERVE_SECONDS+train.NGRAM_RESERVE_SECONDS+train.R154_FIXED+train.R154_END_MARGIN
    reserve += train.R154_SAFETY*(report['tables']['bytes']+tail)/1e9/.5
    assert 0 < reserve < 1800-120
    parameter = SimpleNamespace(numel=lambda:1140000000,element_size=lambda:4)
    dummy_model = SimpleNamespace(named_parameters=lambda:[('weight',parameter)],named_buffers=lambda:[])
    dummy_host = SimpleNamespace(_disk156=object(),n_hashed=16,rows=402653184,dim=64,world=1)
    previous_probe = train._r154_probe
    train._r154_probe = lambda *args:.5
    try:
        actual_plan = train.Stream156(Path('/unused-cpu-plan'),dummy_model,dummy_host,
            train.CHECKPOINT_RESERVE_SECONDS+train.NGRAM_RESERVE_SECONDS+train.HOSTMEM_RESERVE_SECONDS,1800,0)
        assert abs(actual_plan.reserve-reserve)<1e-9 and not actual_plan.due(99999,.99)
        try:
            train.Stream156(Path('/unused-cpu-plan'),dummy_model,dummy_host,
                train.CHECKPOINT_RESERVE_SECONDS+train.NGRAM_RESERVE_SECONDS+train.HOSTMEM_RESERVE_SECONDS,600,0)
        except RuntimeError as exc:
            assert 'leaves <120s' in str(exc)
        else:
            raise AssertionError('Insufficient timing budget was accepted')
    finally:
        train._r154_probe = previous_probe
    report['conservative_plan']={'reserve_seconds':reserve,'probe_training_seconds':1800-reserve,
                                'full_training_seconds':14400-reserve,'throughput_gb_s':.5,'tail_bytes_assumed':tail}

    if args.native:
        os.environ.setdefault('MAX_JOBS','2')
        train.HOSTMEM_NATIVE_BUILD_ROOT = str(RUN/'artifacts/native-cpu')
        native = train._native_ext()
        torch.manual_seed(42)
        rows,dim,heads = 64,64,2
        fake = SimpleNamespace(rows=rows,dim=dim,n_hashed=heads,rank=0,world=1,group=None,
                               native=native,fp8_exp=train.HOSTMEM_FP8_EXP,updates=0)
        n = heads*rows
        fake._wq = torch.zeros((n,dim),dtype=torch.int8)
        fake._ws = torch.zeros(n,dtype=torch.float32)
        b = torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
        fake._lut16_150 = (b*2.0**(-fake.fp8_exp)).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        m8 = torch.zeros_like(fake._wq)
        ms = torch.zeros(n)
        v8 = torch.zeros((n,dim),dtype=torch.uint8)
        vs = torch.zeros(n)
        with tempfile.TemporaryDirectory(prefix='disk156-native-') as temporary:
            mirror = train.DiskMirror156(fake,temporary)
            for step in range(1,9):
                keys = torch.unique(torch.randint(0,n,(70,))).contiguous()
                gradients = torch.randn(keys.numel(),dim).float()
                native.update_mom8_fast(keys,gradients,fake._wq,fake._ws,m8,ms,v8,vs,
                    torch.full((keys.numel(),),.03),step,0.9,0.995,.5,1e-10,1e-8,100.0)
                before = (fake._wq.clone(),fake._ws.clone(),m8.clone(),ms.clone(),v8.clone(),vs.clone())
                mirror.publish(keys)
                for left,right in zip(before,(fake._wq,fake._ws,m8,ms,v8,vs)):
                    assert torch.equal(left,right),'publishing changed training weights or optimizer state'
                fake.updates += 1
            mirror.verify()
            # Independent inherited full in-place export, not the publishing
            # code path, must match every row of the disposable mirror.
            reference = fake._wq.clone()
            native.encode_e4m3_rows(reference,fake._ws,0,n,2.0**(-fake.fp8_exp))
            actual = torch.cat(mirror.archive.views)
            assert torch.equal(actual,reference.view(torch.uint8))
            # Exercise the actual Stream156 finalization and unchanged inference.
            config = train.GPTConfig(sequence_len=1024,vocab_size=32768,n_layer=1,n_head=1,n_embd=128,
                use_bigram_hash=False,xsa_last_n=0,use_smear=True,use_ortho_init=False,value_embeds=1,
                hostmem_heads=heads,hostmem_rows=rows,hostmem_dim=dim,hostmem_prime=61,
                hostmem_spec=((3,5),(7,11,13)),hostmem_table_fp8=True,hostmem_fp8_exp=fake.fp8_exp,
                ngram_orders=(2,),ngram_buckets=64,ngram_topm=1,ngram_format='v2+prev')
            train.HOSTMEM_EXTERNAL = True
            model = train.GPT(config)
            model.init_weights()
            stream = train.Stream156.__new__(train.Stream156)
            stream.rank,stream.mirror,stream.reserve,stream.table_bytes = 0,mirror,reserve,n*dim
            stream.save(Path(temporary)/'final.pt',model,{'cpu_fixture_only':True},extra_state=mirror.tables())
            checkpoint = Path(temporary)/'final.pt'
            assert checkpoint.is_file() and not (Path(temporary)/'final.pt.partial').exists()
            train.HOSTMEM_EXTERNAL = False
            infer = load('_run156_cpu_inference',RUN/'inference.py')
            wrapped = infer.load_for_eval(str(checkpoint),torch.device('cpu'))
            from core_eval import evaluator
            state = evaluator.snapshot_model_state(wrapped)
            evaluator.validate_inference_behavior(wrapped,torch.device('cpu'),32768,batch_sizes=(2,))
            evaluator.assert_model_state_unchanged(wrapped,state)
            mirror.archive.close()
        report['native_cpu']='PASS: inherited optimizer/FP8 kernels; exact all-row export parity after8updates; publishing leaves master weights and optimizer state unchanged'
        report['inference']='PASS: actual Stream156 finalization, unchanged adapter, full-vocabulary FP32 causal/batch-independent/state-preserving checks'
    else:
        report['native_cpu']='NOT RUN: use --native for the inherited local C++ extension'
        report['inference']='NOT RUN in non-native mode'
    report['limitations']='CPU fixture evidence only. Native64-rank integration, real table footprint, file-cache behavior, timing, all numerical device gates and both pinned scores remain unmeasured. No server experiment launched.'
    path = RUN/f"artifacts/cpu-validation-{report['train_sha256'][:12]}.json"
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
