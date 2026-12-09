"""Register only run155, preserving unrelated ledger entries byte for byte."""
import fcntl
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
RUN_ID = RUN.name


def main():
    train_sha = hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest()
    inference_sha = hashlib.sha256((RUN/'inference.py').read_bytes()).hexdigest()
    plan = {
        'run':RUN_ID,'created_at':'2026-11-04T15:31:45.287191+00:00',
        'authority':'the user requested creation on the server; preparation/CPU checks only. No launch, queue, full run, push or submission authorized.',
        'base':{'run':'154-stack-153','selected_package':'submission-f5s-20261104-01',
            'source_sha256':'c4b3b11c804d9e448449fa8c473efc7e688b5adfde1209c7ff2991e320c01fbb',
            'measured_quality_reference':{'run':'153-qapack-152','attempt':'full-14400-f5-20261103-01-01',
                'val_bpb':0.6962517893345644,'core':0.3617537294587642},
            'limitation':'Exact four-hour F5S local quality is unmeasured.'},
        'source_sha256':train_sha,'inference_sha256':inference_sha,
        'hypothesis':'Explicit correct-versus-incorrect full-continuation margins plus normalized correct-answer loss can improve broad choice discrimination beyond positive-only replay while the LM anchor preserves BPB.',
        'topology':{'hardware':'trn2.48xlarge','ranks':64,'lnc':2,'device_batch':16,
            'sequence_length':1024,'global_batch_tokens':1048576,'seed':42,
            'depth':22,'width':1536,'heads':12,'training_dtype':'bfloat16','inference_dtype':'float32'},
        'objective':{'paired':'0.6*LM+0.2*mean_correct_CE+0.2*0.5*mean(relu(0.10+correct_mean_CE-incorrect_mean_CE))',
            'unpaired':'LM','cadence':'every other update','peak_mean_coefficients':{'lm':0.8,'answer':0.1,'ranking':0.1},
            'normalization':'Global valid LM positions and valid pairs; DDP gradients are averaged; inactive hinges stay in denominator.'},
        'full_schedule':{'budget_seconds':14400,'start':0.60,'peak':0.65,'hold_to':0.90,
            'end':'actual host-freeze fraction, capped at planned stop minus0.02',
            'end_margin_seconds':400,'require_ema_samples':True},
        'probe_schedule':{'budget_seconds':1800,'start':0.10,'peak':0.15,'hold_to':0.25,
            'end':'actual host-freeze fraction, capped at planned stop minus0.02',
            'purpose':'Signed-path, native parity, stability, HBM, serialization and both scorer checks; not a four-hour quality forecast.'},
        'source_gate':{'allowed_shards':'00000-06499','training_shards':6500,
            'native_options':'All original3-5 options and native key, before legacy reduction; QAMC excluded.',
            'global_unique_full_minimum':90000,'global_unique_probe_minimum':512,
            'max_presentations_per_question':2,'ownership':'Globally deduplicated; one rank per question; conflicting keys excluded.',
            'minimum_valid_ranks_for_auxiliary_round':'at least half the ranks',
            'minimum_paired_updates':{'1800':32,'14400':1000}},
        'engineering_gate':{'native_ce':'All-ones and signed bitwise parity against inherited CE on all64 ranks, inside update0.',
            'numerical_bounds':'All inherited checks unchanged; no live-weight EMA fallback.',
            'steady_state_slowdown_max_fraction':0.05,'extra_peak_hbm_max_gib':0.5,
            'absolute_reserved_hbm_max_gib':21.98,
            'comparison':'Matched native control required to establish incremental overhead; CPU/simulator checks do not establish it.'},
        'decision':{'promotion':'Both pinned full scores, complete timing/export evidence and checksum/UI handoff; joint score must improve the selected incumbent.',
            'campaign_target':'Composite <=0.02599862199626698 on the saved Nov4 board normalization; re-evaluate current board.',
            'counterfactual':'At unchanged F5 BPB, CORE>=0.388284629; +0.032 raw accuracy across11 choice/schema tasks adds0.026979 CORE if other scores hold. Not a prediction.',
            'probe':'Implementation/stability evidence only. Full launch and submission require separate user orders.'},
        'compliance':{'parameters':'No new parameters/buffers; inherited random/constant initialization and whole-model-output gradients only.',
            'loss':'Signed full-vocabulary output-loss gradients reach backbone, head and learned host rows; no separate predictor.',
            'training_text':'Original source questions/options/keys with fixed labels. No authored questions, computed answers, external teacher or CORE content.',
            'timing':'Pool/tokenization/global dedup built during timed training. First-update parity is inside startup accounting.',
            'scratch':'Question records, hashes, ownership, masks and presentation counts are never exported in final.pt.',
            'stored_data':'No new saved tensors; inherited1GiB allowance still checked by trainer and checkpoint checks.',
            'ngram':'Original corpus counter unchanged; fitting excludes the two candidate rows.',
            'inference':'Unchanged source, FP32, full vocabulary, causal/stateless/batch-independent; no ranking metadata.'},
        'unmeasured':['Native compile/parity','Actual all-rank eligible bank','Device memory and throughput','Exact checkpoint/export timing','Both scores']}
    (RUN/'artifacts/experiment-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    record = {'type':'run','id':RUN_ID,'role':'experiment','status':'planned',
        'measurement_campaign':'phase2','target_hardware':'trn2.48xlarge',
        'source':f'runs/{RUN_ID}/train.py','inference':f'runs/{RUN_ID}/inference.py',
        'report':f'runs/{RUN_ID}/report.md','baseline':'AGENTS.md#current-baseline','seed':42,
        'source_sha256':train_sha,'inference_sha256':inference_sha,
        'title':'Native continuation ranking with an LM anchor',
        'summary':'Prepared on server: alternate native answer/ranking updates, peak mean80/10/10 objective. CPU only; no training or queue.',
        'decision':'pending','parent_ids':['154-stack-153'],'control':'153-qapack-152',
        'categories':['training'],'parallelism':'64-rank data parallelism, LNC2; shared host rows; full trn2.48xlarge',
        'settings':{'target_lnc':2,'target_ranks':64,'device_batch_size':16,'sequence_length':1024,
            'global_batch_tokens':1048576,'depth':22,'width':1536,'native_ranking':True,
            'pair_cadence':2,'max_question_presentations':2,'stream_save':True,'end_margin_seconds':400,
            'authority':'creation and CPU checks only; no launch/queue',
            'f5s_source_sha256':plan['base']['source_sha256']},
        'created_at':plan['created_at'],'analysis_stage':'none','evidence':[],
        'budget_results':{'600':None,'1800':None,'14400':None}}
    (RUN/'artifacts/ledger-entry.json').write_text(json.dumps(record,indent=2)+'\n')
    path = ROOT/'autoresearch/runs.jsonl'
    with path.open('r+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        lines = handle.read().splitlines(keepends=True)
        matches = [i for i,line in enumerate(lines) if json.loads(line).get('id')==RUN_ID]
        if len(matches)>1:
            raise RuntimeError('duplicate155 ledger rows')
        encoded = json.dumps(record,separators=(',',':'))+'\n'
        if matches:
            old = json.loads(lines[matches[0]])
            if old['status']!='planned' or any(old['budget_results'].values()):
                raise RuntimeError('Cannot replace a launched/measured run record')
            lines[matches[0]] = encoded
        else:
            lines.append(encoded)
        handle.seek(0)
        handle.write(''.join(lines))
        handle.truncate()
    print(json.dumps({'run':RUN_ID,'status':'planned','train_sha256':train_sha,'training_started':False}))


if __name__=='__main__':
    main()
