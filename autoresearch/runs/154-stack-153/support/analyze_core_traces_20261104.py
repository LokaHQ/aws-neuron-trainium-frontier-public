"""Aggregate existing CORE diagnostics locally; never emit training examples."""
import csv
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAW = RUN/'out/core-review-20261104-01'
OUT = RUN/'artifacts/core-review-20261104-01'


def load(label,manifest):
    records = defaultdict(dict)
    assert len(manifest['files'])==64
    for item in manifest['files']:
        path = RAW/label/item['path']
        data = path.read_bytes()
        assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],path
        for line in data.splitlines():
            row = json.loads(line)
            assert row['idx'] not in records[row['task']]
            if 'losses' in row:
                assert all(math.isfinite(x) for x in row['losses'])
                assert row['choice']==min(range(len(row['losses'])),key=lambda k:row['losses'][k])
                assert row['correct']==(row['choice']==row['gold'])
            records[row['task']][row['idx']] = row
    assert len(records)==22
    for task,rows in records.items():
        actual = sum(r['correct'] for r in rows.values())/len(rows)
        assert abs(actual-manifest['core']['results'][task])<1e-12,(task,actual)
    return records


def main():
    manifest = json.loads((OUT/'transfer-manifest.json').read_text())
    models = {label:load(label,metadata) for label,metadata in manifest['models'].items()}
    f5,f5e = models['f5'],models['f5e']
    summaries,diagnostics = [],{}
    for task in sorted(f5):
        a,b = f5[task],f5e[task]
        assert a.keys()==b.keys()
        assert all(a[k]['gold']==b[k]['gold'] for k in a)
        n = len(a)
        sa = sum(r['correct'] for r in a.values())/n
        sb = sum(r['correct'] for r in b.values())/n
        centered = manifest['models']['f5e']['core']['centered_results'][task]
        baseline = (sb-centered)/(1-centered) if centered!=1 else 0
        # Both scores must use the same inferred baseline and22-task average.
        ca = (sa-baseline)/(1-baseline)
        assert abs(ca-manifest['models']['f5']['core']['centered_results'][task])<1e-12
        old_only = sum(a[k]['correct'] and not b[k]['correct'] for k in a)
        new_only = sum(b[k]['correct'] and not a[k]['correct'] for k in a)
        row = {'task':task,'n':n,'baseline':baseline,'f5_accuracy':sa,'f5e_accuracy':sb,
               'core_delta':(sb-sa)/(1-baseline)/22,'f5_only_correct':old_only,'f5e_only_correct':new_only,
               'union_oracle_core_gain':old_only/n/(1-baseline)/22,
               'both_wrong':sum(not a[k]['correct'] and not b[k]['correct'] for k in a)}
        summaries.append(row)
        wrong = [r for r in b.values() if not r['correct']]
        if 'losses' in next(iter(b.values())):
            margin = lambda r:r['losses'][r['gold']]-min(x for k,x in enumerate(r['losses']) if k!=r['gold'])
            close = {str(t):sum(0<=margin(r)<=t for r in wrong) for t in [.05,.1,.25,.5]}
            d={'kind':'choice','errors':len(wrong),'near_miss_errors':close,
               'second_rank_errors':sum(sorted(range(len(r['losses'])),key=lambda k:r['losses'][k]).index(r['gold'])==1 for r in wrong),
               'predicted_positions':dict(Counter(r['choice'] for r in b.values())),
               'gold_positions':dict(Counter(r['gold'] for r in b.values())),
               'accuracy_at_context_cap':sum(r['correct'] for r in b.values() if r['context_tokens']>=1024)/max(1,sum(r['context_tokens']>=1024 for r in b.values())),
               'context_cap_n':sum(r['context_tokens']>=1024 for r in b.values())}
            d['near_miss_core_ceiling']={t:count/n/(1-baseline)/22 for t,count in close.items()}
        else:
            # These strings are teacher-forced prediction traces, not free
            # generation. Equality transforms are diagnostic ceilings only.
            d={'kind':'exact_match','errors':len(wrong),
               'first_token_errors':sum(r.get('first_wrong')==0 for r in wrong),
               'case_only_errors':sum(r['pred'].casefold()==r['gold'].casefold() for r in wrong),
               'whitespace_only_errors':sum(r['pred'].strip()==r['gold'].strip() for r in wrong),
               'case_and_whitespace_errors':sum(r['pred'].strip().casefold()==r['gold'].strip().casefold() for r in wrong),
               'gold_tokens_mean':sum(r['gold_tokens'] for r in b.values())/n,
               'first_error_histogram':dict(Counter(str(r.get('first_wrong')) for r in wrong))}
            d['case_only_core_ceiling']=d['case_only_errors']/n/(1-baseline)/22
        diagnostics[task]=d
    original = {label:data['core']['core_metric'] for label,data in manifest['models'].items()}
    reconstructed = {label:sum(data['core']['centered_results'].values())/22 for label,data in manifest['models'].items()}
    for label in original: assert abs(original[label]-reconstructed[label])<1e-12
    assert abs(sum(r['core_delta'] for r in summaries)-(original['f5e']-original['f5']))<1e-12
    choice = [r for r in summaries if diagnostics[r['task']]['kind']=='choice']
    choice_slope = sum(1/(1-r['baseline'])/22 for r in choice)
    result={'validation':'PASS: all128 rank-file SHA256/size checks, unique task/idx, identical golds, all22 task accuracies and both CORE totals',
        'core':original,'target':.38,'gap_from_f5e':.38-original['f5e'],
        'choice_tasks':len(choice),'core_gain_per_raw_choice_accuracy_point':choice_slope/100,
        'counterfactual_raw_choice_gain_needed':(.38-original['f5e'])/choice_slope,
        'union_oracle_core':original['f5e']+sum(r['union_oracle_core_gain'] for r in summaries),
        'diagnostics':diagnostics,'task_summary':summaries,
        'limits':['Trace comparisons are same examples, not independent-seed evidence','Oracle and normalization ceilings are not implementable forecasts',
                  'No benchmark strings may enter training, selectors, templates, calibration or inference rules',
                  'No tasks were rescored or device jobs launched']}
    with (OUT/'task-comparison.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in {'diagnostics','task_summary'}},indent=2))
    print('TASK_DELTAS')
    for row in sorted(summaries,key=lambda r:r['core_delta']):
        print(row['task'],row['n'],round(row['f5_accuracy'],5),round(row['f5e_accuracy'],5),round(row['core_delta'],6),json.dumps(diagnostics[row['task']]))


if __name__=='__main__':
    main()
