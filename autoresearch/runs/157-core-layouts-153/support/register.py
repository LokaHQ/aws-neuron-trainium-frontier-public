"""Register only the prepared run157 record, preserving other ledger bytes."""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]


def main():
    sha = hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest()
    inf = hashlib.sha256((RUN/'inference.py').read_bytes()).hexdigest()
    created = '2026-11-04T22:48:17.310000+00:00'
    plan = {'run':RUN.name,'created_at':created,'status':'prepared-not-launched',
        'authority':'the user: prepare/stage1800s probe157 using f5ssafe2; explicitly DO NOT LAUNCH, even with server free. No device check, queue, timer, full run, push or submission.',
        'parent':{'run':'154-stack-153','package':'submission-f5ssafe2-20261104-01',
          'sha256':'85c8f2ef36a81111050bb3e5d273524eb4fb144437bc408519398fca118193fd',
          'selection':'Latest explicit user instruction; exact parent quality unmeasured here.'},
        'quality_reference':{'run':'153-qapack-152','attempt':'full-14400-f5-20261103-01-01','core':0.3617537294587642,'val_bpb':0.6962517893345644},
        'source_sha256':sha,'inference_sha256':inf,'budget_seconds':1800,
        'topology':{'ranks':64,'lnc':2,'device_batch':16,'sequence_length':1024,'global_batch_tokens':1048576,'seed':42,'fresh_initialization':True,'training_shards':6500},
        'objective':{'cadence':'MC/LM/entry/LM','mc':'0.6LM+0.2positiveCE+0.2*0.5relu(.10+positiveCE-negativeCE)',
          'entry':'0.8LM+0.2entryCE; alternate native QA and word prefix completion','mean_peak':[.85,.05,.05,.05],
          'normalization':'global valid LM positions and global valid native record counts; averaged DDP gradients'},
        'schedule':{'start':.20,'peak':.25,'hold_max':.50,'end':'min(last planned rolling-head freeze/budget, planned stop progress-.03)',
          'parent_finalization':'f5ssafe2 rolling save,400s margin,EMA/ngram anchors retained; actual zero-EMA fallback replaced by refusal'},
        'source_gates':{'min_global_unique_per_kind':512,'target_presentation_cap':2,'mc_demo_cap':6,'min_contributing_ranks':32,
          'min_updates':{'mc':32,'qa':16,'word':16},'native_text':'original permitted-shard records only; no CORE data, computed answers or external teacher'},
        'native_gate':'all64 rank signed/all-ones CE bitwise proof at first update; inherited numerical gates',
        'decision':{'probe':'complete both pinned scorers,charged<=1800s,all source/parity/coverage gates,HBM<=21.98GiB,checkpoint checksum; local handoff pending actual run',
          'future_target':'four-hour CORE0.385–0.390 at compatible BPB,not a probe score forecast; no full run authorized'},
        'compliance':{'parameter_changes':'none; parent independently initialized parameters/output-loss gradients',
          'new_checkpoint_tensors':'none','scratch':'native pools/hash ownership/masks/caps discarded from checkpoint',
          'stored_data':'inherited1GiB cap; actual checkpoint accounting still required','fitting':'inside timed run only; first14 raw rows for existing ngram fit',
          'inference':'unchanged,FP32,32768logits,causal,stateless,batch-independent'},
        'unmeasured':['native compile/parity','actual global banks','HBM/speed','save timing','BPB/CORE']}
    (RUN/'artifacts/experiment-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    record = {'type':'run','id':RUN.name,'role':'experiment','status':'planned','measurement_campaign':'phase2',
       'target_hardware':'trn2.48xlarge','source':f'runs/{RUN.name}/train.py','inference':f'runs/{RUN.name}/inference.py',
       'report':f'runs/{RUN.name}/report.md','baseline':'AGENTS.md#current-baseline','seed':42,
       'source_sha256':sha,'inference_sha256':inf,'title':'Native answers and entry loss on f5ssafe2',
       'summary':'Prepared only:1800s,f5ssafe2,dual-view native ranking,intact QA and prefix entry. No launch or queue.',
       'decision':'pending','parent_ids':['154-stack-153'],'control':'153-qapack-152','categories':['training'],
       'parallelism':'64-rank data parallelism,LNC2,shared learned host rows,full trn2.48xlarge',
       'settings':{'target_lnc':2,'target_ranks':64,'device_batch_size':16,'sequence_length':1024,'global_batch_tokens':1048576,
          'depth':22,'width':1536,'budget_seconds':1800,'native_ranking':True,'entry_loss':True,'stream_save':True,
          'base_sha256':plan['parent']['sha256'],'authority':'PREPARE ONLY; no launch/queue'},
       'created_at':created,'analysis_stage':'none','evidence':[],
       'budget_results':{'600':None,'1800':None,'14400':None}}
    (RUN/'artifacts/ledger-entry.json').write_text(json.dumps(record,indent=2)+'\n')
    path = ROOT/'autoresearch/runs.jsonl'
    with path.open('r+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        lines = handle.read().splitlines(keepends=True)
        matches = [i for i,line in enumerate(lines) if json.loads(line).get('id')==RUN.name]
        assert len(matches)<=1
        if matches:
            old = json.loads(lines[matches[0]])
            assert old['status']=='planned' and not any(old['budget_results'].values())
            lines[matches[0]]=json.dumps(record,separators=(',',':'))+'\n'
        else:
            lines.append(json.dumps(record,separators=(',',':'))+'\n')
        handle.seek(0);handle.write(''.join(lines));handle.truncate()
    print(json.dumps({'run':RUN.name,'source_sha256':sha,'status':'planned','launched':False,
                      'registered_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}))


if __name__=='__main__':
    main()
