"""Reconcile verified results-only receipts into the ledger without executing jobs."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUNS = REPO / 'autoresearch/runs'
TAG = '20261101-01'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def public_result(text):
    result = None
    for match in re.finditer(r'^\s*\{', text, re.M):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[match.start():].lstrip())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and 'val_bpb' in value:
            result = value
    return result


def analyze(run, receipt):
    groups = {}
    for row in receipt['files']:
        parts = Path(row['path']).parts
        if len(parts) >= 7 and parts[3] == 'out' and parts[4] in {'full', 'probe'}:
            groups.setdefault((parts[4], parts[5]), {})['/'.join(parts[6:])] = row
    attempts = []
    for (stage, attempt), files in sorted(groups.items()):
        def read(name):
            row = files.get(name)
            return (REPO / row['local_path']).read_text(errors='replace') if row else ''
        def js(name):
            raw = read(name)
            return json.loads(raw) if raw else None
        status = js('status.json')
        if status is None and 'train.log' not in files:
            continue
        train, preflight = read('train.log'), read('preflight.log')
        public = public_result(read('eval-public.log'))
        core, provenance, core_status = js('core.json'), js('core-provenance.json'), js('core-status.json')
        match = re.search(r'^([a-f0-9]{64})\s+.*?/train\.py$', preflight, re.M)
        source_sha = match[1] if match else None
        boundaries = read('steps.log').splitlines()
        contiguous = bool(boundaries) and all(line.strip() == str(i) for i, line in enumerate(boundaries))
        summary = dict(re.findall(r'^([a-z][a-z_0-9]*):\s+([^\n]+)$', train, re.M))
        expected = {'core_eval/score.py': digest(REPO/'core_eval/score.py'),
                    'core_eval/evaluator.py': digest(REPO/'core_eval/evaluator.py')}
        valid = bool(provenance and provenance.get('bundle_sha256') == json.loads((REPO/'autoresearch/core-bundle.json').read_text())['sha256']
                     and all(provenance.get('sources', {}).get(k) == v for k, v in expected.items())
                     and provenance.get('world_size') == 64 and provenance.get('lnc') == 2
                     and core and len(core.get('results', {})) == 22 and core.get('world_size') == 64
                     and core.get('eval_seconds', 1e10) <= 3600
                     and core_status and core_status.get('exit_code') == 0
                     and status and status.get('exit_code') == 0 and public
                     and digest(REPO/'prepare.py') in preflight
                     and contiguous and source_sha and 'seed43' not in attempt)
        value = {'attempt_id': attempt, 'stage': stage, 'status': status,
                 'source_sha256': source_sha, 'step_boundaries': len(boundaries),
                 'training_started_at_utc': read('training-started.txt').strip() or None,
                 'training_finished_at_utc': read('training-finished.txt').strip() or None,
                 'results': {'val_bpb': public.get('val_bpb') if public else None,
                             'core': core.get('core_metric') if core else None},
                 'validation': {'both_pinned_scorers_verified': valid,
                                'step_boundaries_contiguous': contiguous,
                                'checkpoint_excluded_by_user': True},
                 'trainer_summary': summary,
                 'raw_evidence': [{k: row[k] for k in ('path','local_path','bytes','sha256')} for name,row in files.items()
                                  if name in {'status.json','core.json','core-status.json','core-provenance.json','eval-public.log','preflight.log','train.log','steps.log','executed-control.sh'}]}
        attempts.append(value)
    return attempts


def normalize_new_report(run, record, original):
    (run/'artifacts'/f'server-report-{TAG}.md').write_text(original)
    # Retain the complete original narrative under the standard Changes section.
    body = re.sub(r'^## ', '### ', original, flags=re.M)
    receipts = sorted((run/'artifacts').glob('official-submission-*.json'))
    evidence_links = '\n'.join(f'- [{p.name}](artifacts/{p.name})' for p in receipts)
    report = f'''# Run {run.name}: {record['title']}

## Idea

Import the server-prepared experiment and preserve its source, packages and reported results. Parent: [{record['parent_ids'][0]}](../{record['parent_ids'][0]}/report.md).

## Hypothesis

The original hypothesis, declared criteria, compliance and CPU evidence are retained below. This handoff authorizes no execution or submission.

## Changes

{body}

## Results

No completed local device attempt was recovered for this experiment. Official results, if present in the receipts below, are shown separately by the graph. Reported portal observations retain their original provenance; this handoff did not access the portal.

{evidence_links or 'No official submission receipt exists; this is preparation only.'}

## Analysis

[Verified transfer](artifacts/source-transfer-{TAG}.json), [immutable source/evidence archive](artifacts/server-snapshot-{TAG}.tar.gz), [import analysis](artifacts/import-analysis-{TAG}.json), [original server report](artifacts/server-report-{TAG}.md). Sources and packages were preserved byte-for-byte. Checkpoints remain on the server by the user’s order. Imported CPU receipts describe prior checks, not newly performed device verification.

## Conclusion

Results-only handoff. No local KEEP, baseline promotion or queued job is implied.

## Next Ideas

Use the retained declared criteria and measured results for the next decision. New training or submissions require their own authority.
'''
    (run/'report.md').write_text(report)


def main():
    records = [json.loads(line) for line in (REPO/'autoresearch/runs.jsonl').read_text().splitlines()]
    by_id = {r['id']:r for r in records if r.get('type') == 'run'}
    parents = {137:119,138:137,139:138,140:119,141:119,142:119,143:140,144:140,145:138,146:119}
    names = {int(p.name.split('-')[0]):p.name for p in RUNS.iterdir() if p.is_dir() and p.name.split('-')[0].isdigit()}
    added = []
    for n in range(137,147):
        run = RUNS/names[n]
        if run.name in by_id:
            continue
        base = copy.deepcopy(by_id[names[parents[n]]])
        original = (run/'report.md').read_text()
        base.update({'id':run.name, 'role':'experiment', 'title':original.splitlines()[0].lstrip('# ')[:120],
                     'created_at':'2026-11-01T01:00:00Z', 'created_at_source':'Import fallback; original declaration times retained in source receipts.',
                     'source':f'runs/{run.name}/train.py','source_sha256':digest(run/'train.py'),
                     'inference':f'runs/{run.name}/inference.py','inference_sha256':digest(run/'inference.py'),
                     'report':f'runs/{run.name}/report.md','parent_ids':[names[parents[n]]], 'control':names[parents[n]],
                     'status':'inconclusive','decision':'pending','analysis_stage':'smoke',
                     'summary':'Imported server preparation and official submission receipts; no completed local device measurements.',
                     'budget_results':{'600':None,'1800':None,'14400':None},'attempt_history':[],
                     'evidence':[f'runs/{run.name}/artifacts/import-analysis-{TAG}.json']})
        base['settings']['configuration_state'] = 'Server source/package preparation; official and local results kept separate.'
        base['settings']['variant'] = base['title'][:240]
        base['settings'].pop('measured_configuration', None)
        normalize_new_report(run, base, original)
        records.append(base); by_id[run.name] = base; added.append(run.name)
    updated=[]
    for run in sorted(RUNS.iterdir()):
        receipt_path=run/'artifacts'/f'source-transfer-{TAG}.json'
        if not receipt_path.exists() or run.name not in by_id:
            continue
        receipt=json.loads(receipt_path.read_text())
        attempts=analyze(run, receipt)
        analysis={'run_id':run.name,'imported_at_utc':receipt['verified_at_utc'],
                  'checkpoint_policy':receipt['checkpoint_policy'], 'attempts':attempts,
                  'canonical_source_sha256':digest(run/'train.py'),
                  'selection_rule':'Latest finished complete paired pinned-scorer attempt per budget; incomplete and seed43 attempts are retained without selection.',
                  'execution':'No training or evaluation was launched during this handoff.'}
        write(run/'artifacts'/f'import-analysis-{TAG}.json',analysis)
        rec=by_id[run.name]
        history={(x.get('stage'),x['attempt_id']):x for x in rec.get('attempt_history',[]) if x.get('attempt_id')}
        history.update({(x['stage'],x['attempt_id']):x for x in attempts})
        if attempts:
            rec['attempt_history']=list(history.values())
        selected={}
        for a in attempts:
            if not a['validation']['both_pinned_scorers_verified']:
                continue
            budget='14400' if a['stage']=='full' else '1800' if '1800' in a['attempt_id'] else '600' if '600' in a['attempt_id'] else None
            if budget:
                old=selected.get(budget)
                if not old or a['status'].get('finished_at_utc','')>old['status'].get('finished_at_utc',''):
                    selected[budget]=a
        changed=False
        for budget,a in selected.items():
            old=rec['budget_results'][budget]
            if old is None or old['attempt_id']!=a['attempt_id']:
                ev=f'runs/{run.name}/artifacts/import-analysis-{TAG}.json'
                rec['budget_results'][budget]={'attempt_id':a['attempt_id'],'schedule_kind':'standalone',
                    'results':{key:{'value':v,'unit':'bits/byte' if key=='val_bpb' else 'score',
                                    'stage':a['stage'],'evaluator':'prepare.py eval-public' if key=='val_bpb' else 'pinned CORE22; 90a7c19e28ee7a52',
                                    'budget_seconds':int(budget)} for key,v in a['results'].items()},'evidence':[ev]}
                if ev not in rec['evidence']:rec['evidence'].append(ev)
                if budget=='14400':rec['analysis_stage']='full'
                elif rec['analysis_stage'] in {'none','smoke'}:rec['analysis_stage']='probe'
                if rec['status'] in {'planned','running','interrupted','failed'}:rec['status']='inconclusive'
                changed=True
        if changed:
            updated.append(run.name)
        if (attempts or run.name in added) and f'runs/{run.name}/artifacts/import-analysis-{TAG}.json' not in rec['evidence']:
            rec['evidence'].append(f'runs/{run.name}/artifacts/import-analysis-{TAG}.json')
        if attempts:
            if rec['analysis_stage']=='none':rec['analysis_stage']='probe'
            if rec['status']=='planned':rec['status']='inconclusive'
            text=(run/'report.md').read_text()
            marker='### Verified server handoff, November 1, 2026\n'
            if marker not in text:
                text += f'\n{marker}\n[Transfer receipt](artifacts/source-transfer-{TAG}.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-{TAG}.json) preserve {len(attempts)} attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.\n'
                (run/'report.md').write_text(text)
    (REPO/'autoresearch/runs.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records))
    board_path = REPO/'autoresearch/graph/leaderboard.json'
    board = json.loads(board_path.read_text())
    for run in sorted(RUNS.iterdir()):
        if run.name not in by_id:
            continue
        receipt_path=run/'artifacts'/f'source-transfer-{TAG}.json'
        if not receipt_path.exists():
            continue
        receipt=json.loads(receipt_path.read_text())
        for row in receipt['files']:
            parts=Path(row['path']).parts
            if len(parts)!=5 or parts[3]!='artifacts' or not parts[4].startswith('official-') or not parts[4].endswith('.json'):
                continue
            raw=REPO/row['local_path']
            data=json.loads(raw.read_text())
            sub=data.get('submission_id')
            if not sub:
                continue
            evidence=Path(row['path'])
            if row['disposition']=='server-conflict-preserved':
                evidence=run.relative_to(REPO)/'artifacts'/('server-'+parts[4])
                (REPO/evidence).write_bytes(raw.read_bytes())
            relative=str(evidence.relative_to('autoresearch'))
            target=board['submissions'].setdefault(sub, {'run':run.name,'budget':14400})
            target.setdefault('mapping_evidence',relative)
            target.setdefault('mapping_provenance',data.get('provenance','Imported original server receipt; portal not independently accessed.'))
            target.setdefault('prepared_source_sha256',data.get('source_sha256'))
            result=data.get('official_result') or {}
            bpb=result.get('val_bpb'); core=result.get('core')
            status=data.get('status')
            if status=='SCORED' and isinstance(bpb,(int,float)) and isinstance(core,(int,float)):
                target.update({'status':'SCORED','val_bpb':bpb,'core':core,'status_evidence':relative,
                               'observed_at':result.get('recorded_at_utc',data.get('reported_at_utc')),
                               'status_provenance':result.get('reported_by',data.get('provenance'))})
            elif target.get('status')!='SCORED':
                target.update({'status':status or target.get('status','SUBMITTED'),'status_evidence':relative})
    write(board_path,board)
    print(json.dumps({'added':added,'budget_updates':updated},indent=2))


if __name__=='__main__':
    main()
