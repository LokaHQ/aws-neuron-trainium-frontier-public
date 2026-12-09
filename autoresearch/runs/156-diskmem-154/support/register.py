"""Register the prepared156 source; preserve all other ledger rows verbatim."""
import fcntl
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]


def main():
    sha = lambda name:hashlib.sha256((RUN/name).read_bytes()).hexdigest()
    plan = {
        'run':RUN.name,'created_at':'2026-11-04T16:26:51.402013+00:00',
        'authority':'CREATION ONLY. the user explicitly revoked the earlier probe request. Do not start155 or156, a probe, a full run, a queue, push or submission.',
        'status':'prepared_not_started','parent':'154-stack-153',
        'parent_package':'submission-f5s-20261104-01',
        'parent_train_sha256':'c4b3b11c804d9e448449fa8c473efc7e688b5adfde1209c7ff2991e320c01fbb',
        'train_sha256':sha('train.py'),'inference_sha256':sha('inference.py'),
        'hypothesis':'Twice the learned hash-table capacity can reduce collisions; publishing inference-ready FP8 rows directly into the checkpoint may remove early host-table freezing and an additional full-table copy. Extra I/O can outweigh both gains.',
        'joint_changes':['R119_HOSTMEM_ROWS_MULT3->6','FP8 row mirrors in reserved ZIP64 checkpoint records','Background writeback and final fdatasync','No early table freeze; conservative complete-store flush reserve'],
        'unchanged':'Exact F5S backbone, task mix, data semantics, optimizer, per-row numerical rules, BF16 training/FP32 inference, EMA anchor/fallback behavior,400s margin, full seed42/6500 permitted shards/64ranks/LNC2. No155 ranking changes.',
        'tables':{'heads':16,'rows_per_head':402653184,'dimensions':64,'fp8_bytes':412316860416,'capacity_vs_f5s':2.0},
        'storage':{'training':'Int8 training masters/scales and optimizer states remain in RAM; FP8 mirror is memory-mapped on NVMe with reclaimable OS page cache.',
            'inference':'Unchanged loader maps the finalized consolidated final.pt; no required sidecar.',
            'disk_copies':1,'live_master_and_optimizer_bytes_estimate':1314259992576,
            'background':'64MiB sync_file_range WRITE requests, nominal256MiB/s sweep; this is not a durability guarantee.',
            'finalization':'Drain owner-disjoint updates; sampled bitwise parity; stop writeback; fdatasync; append tail and ZIP metadata; fdatasync; atomic rename and fsync directory.',
            'crc':'Reserved tensor records useCRC0, supported by torch loading; final integrity requires SHA256 and actual checkpoint/scorer checks.'},
        'prospective_probe':{'authorized':False,'budget_seconds':1800,'ranks':64,'lnc':2,'device_batch':16,'sequence_length':1024,'global_batch_tokens':1048576,'seed':42,
            'purpose':'Native integration, disk/cache cost, full stored-parameter serialization and both scorers; limited training makes it unsuitable as a four-hour quality forecast.',
            'timing_at_0_5GB_s_and_4_56GB_tail':{'reserve_seconds':1603.8798370816,'training_seconds':196.1201629184},
            'hypothetical_full_training_seconds':12796.1201629184,
            'preflight_minimums':{'disk_free_gib':450,'shm_free_gib':800,'mem_available_gib':1700},
            'execution':'No launcher, session, scheduler or queue created. A new explicit order and an agreed free device window are required.'},
        'success_criteria':['All inherited numerical bounds unchanged;64-rank native completion','Complete final.pt inside1800s charged budget including400s safety margin','All-rank mirror parity and consistent checkpoint offsets','Both pinned BPB and22-task CORE plus checksum-verified handoff','Measure total updates, mirror time, major page faults/cache pressure, final sync time and end-to-end throughput before promotion'],
        'compliance':{'trained_parameters':'Zero initialized, updated through inherited whole-model output-loss gradients; FP8 mirrors are serialized representations of those parameters, not independently fitted tables.',
            'stored_data':'No raw corpus retrieval, token datastore, saved counts or retrieval index is added. The inherited n-gram store and all overhead still share1GiB.',
            'timing':'Construction, row publishing, writeback, finalization and fitting stay inside the existing official timing/startup contract.',
            'inference':'Unchanged, causal, stateless, batch-independent FP32 full32768 logits. No training corpus or live scratch needed.',
            'source':'Only training shards00000-06499; no CORE derivatives, external teacher or generated training text.'},
        'evidence':'Local CPU fixtures only; server Torch2.11 serialization and native64-rank integration remain untested.',
        'attribution':'Capacity, publishing and table-training schedule change jointly; neither isolated gain nor leaderboard improvement is established.'}
    (RUN/'artifacts/experiment-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    record = {'type':'run','id':RUN.name,'role':'experiment','status':'planned',
        'measurement_campaign':'phase2','target_hardware':'trn2.48xlarge','baseline':'AGENTS.md#current-baseline',
        'source':f'runs/{RUN.name}/train.py','inference':f'runs/{RUN.name}/inference.py','report':f'runs/{RUN.name}/report.md',
        'source_sha256':plan['train_sha256'],'inference_sha256':plan['inference_sha256'],'seed':42,
        'title':'F5S with2x learned tables and a live disk checkpoint mirror',
        'summary':'Created only:2x F5S learned table capacity; owner updates publish FP8 rows into final checkpoint records. Local CPU checks; no server run or queue.',
        'decision':'pending','parent_ids':['154-stack-153'],'control':'154-stack-153','categories':['memory','training'],
        'parallelism':'64-rank data parallelism, LNC2; shared learned host tables; full trn2.48xlarge',
        'created_at':plan['created_at'],'analysis_stage':'none','evidence':[],
        'settings':{'target_lnc':2,'target_ranks':64,'device_batch_size':16,'sequence_length':1024,
            'global_batch_tokens':1048576,'depth':22,'width':1536,'hostmem_heads':16,'hostmem_rows':402653184,
            'hostmem_dim':64,'live_disk_mirror':True,'table_freeze':False,'end_margin_seconds':400,
            'authority':'CREATION ONLY; no probe/full/queue authorized','f5s_source_sha256':plan['parent_train_sha256']},
        'budget_results':{'600':None,'1800':None,'14400':None}}
    (RUN/'artifacts/ledger-entry.json').write_text(json.dumps(record,indent=2)+'\n')
    with (ROOT/'autoresearch/runs.jsonl').open('r+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        lines = handle.read().splitlines(keepends=True)
        matches = [i for i,line in enumerate(lines) if json.loads(line).get('id')==RUN.name]
        if len(matches)>1:
            raise RuntimeError('Duplicate156 ledger rows')
        encoded = json.dumps(record,separators=(',',':'))+'\n'
        if matches:
            old = json.loads(lines[matches[0]])
            if old['status']!='planned' or any(old['budget_results'].values()):
                raise RuntimeError('Cannot replace launched/measured156')
            lines[matches[0]] = encoded
        else:
            lines.append(encoded)
        handle.seek(0);handle.write(''.join(lines));handle.truncate()
    print(json.dumps({'run':RUN.name,'source_sha256':plan['train_sha256'],'status':'planned','execution_authorized':False}))


if __name__=='__main__':
    main()
