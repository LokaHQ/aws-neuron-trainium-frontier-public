"""Verify a metadata-only stopped-run handoff and record run 61's local scores.

The checkpoint is verified on the server by the export manifest, not loaded or
claimed as transferred. Re-run against the immutable received snapshot tree.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import yaml

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
sys.path.insert(0, str(REPO / 'autoresearch/runs/00-baseline/support'))
from analyze_control import analyze
from export_attempt import sha256


def record(snapshot: Path, receipt_path: Path, bundle: Path) -> dict:
    """Validate immutable evidence and emit metrics without promoting a parent."""
    receipt = json.loads(receipt_path.read_text())
    assert receipt['run_id'] == RUN.name
    files = {item['path']: item for item in receipt['files']}
    for item in files.values():
        path = REPO / item['local_path']
        assert item['verified'] and path.stat().st_size == item['bytes']
        assert sha256(path) == item['sha256'], path
    out = snapshot / 'out/full/full-14400-01'
    for name in ['status.json', 'core-status.json']:
        status = json.loads((out / name).read_text())
        assert status['phase'] == 'complete' and status['exit_code'] == 0
    analysis = analyze(snapshot, 'full-14400-01', 'full')
    for item in analysis['raw_inputs']:
        key = f'autoresearch/runs/{RUN.name}/{item["path"]}'
        item['local_path'] = files[key]['local_path']
    summary = analysis['trainer_summary']
    updates = int(summary['num_steps'])
    steps = [int(s) for s in (out / 'steps.log').read_text().splitlines()]
    assert steps == list(range(updates))
    assert summary['over_budget'] == 'False'
    assert float(summary['charged_seconds_est']) <= 14400
    assert int(summary['world_size']) == 64 and int(summary['lnc']) == 2
    assert int(summary['seq_len']) == 1024 and analysis['global_batch_tokens'] == 1048576
    assert sha256(out / 'train.py') == sha256(RUN / 'train.py')
    bpb = analysis['public_bpb']
    assert bpb['num_tokens'] == 2097152 and not bpb['eval_over_timeout']
    assert bpb['eval_seconds'] <= 1200 and bpb['checkpoint_size']['within_cap']
    checkpoint = next(item for item in receipt['excluded_checkpoints']
                      if item['path'].endswith('/full-14400-01/final.pt'))
    assert checkpoint['bytes'] == bpb['checkpoint_size']['checkpoint_bytes']
    core = json.loads((out / 'core.json').read_text())
    provenance = json.loads((out / 'core-provenance.json').read_text())
    pin = json.loads((REPO / 'autoresearch/core-bundle.json').read_text())
    assert provenance['bundle_sha256'] == pin['sha256'] == sha256(bundle.with_suffix('.zip'))
    for name, digest in provenance['sources'].items():
        assert sha256(REPO / name) == digest, name
    tasks = yaml.safe_load((bundle / 'core.yaml').read_text())['icl_tasks']
    with (bundle / 'eval_meta_data.csv').open() as stream:
        baselines = {r['Eval Task']: float(r['Random baseline']) / 100
                     for r in csv.DictReader(stream)}
    assert len(tasks) == 22 and {t['label'] for t in tasks} == set(core['results']) == set(core['centered_results'])
    for label, value in core['results'].items():
        assert math.isfinite(value) and 0 <= value <= 1
        assert math.isclose((value - baselines[label]) / (1 - baselines[label]),
                            core['centered_results'][label], abs_tol=1e-12)
    assert math.isclose(core['core_metric'], sum(core['centered_results'].values()) / 22, abs_tol=1e-12)
    assert core['eval_seconds'] <= 3600 and core['compile_seconds'] <= 3600
    assert core['worker_count'] == core['world_size'] == 64
    prepare_hash = sha256(REPO / 'prepare.py')
    protocol = dict(sources=provenance['sources'], prepare_sha256=prepare_hash,
                    bundle_sha256=pin['sha256'], sequence_length=1024, world_size=64,
                    max_per_task=-1, timeout_seconds=3600, setup_timeout_seconds=3600)
    identity = {**protocol, 'sources': {
        ('autoresearch/runs/baseline/inference.py' if name.endswith('/inference.py') else name): digest
        for name, digest in protocol['sources'].items()}}
    protocol_id = 'core_eval.score:' + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def metric(value, unit, evaluator):
        return dict(value=value, unit=unit, stage='full', budget_seconds=14400, evaluator=evaluator)

    results = {
        'val_bpb': metric(bpb['val_bpb'], 'bits/byte', f'prepare.py@{prepare_hash}; public_val6542; neuron/b1/s1024/t2097152'),
        'core': metric(core['core_metric'], 'decimal', protocol_id),
        'step_ms': metric(analysis['post_startup_sample_median_step_ms'], 'ms', 'baseline train.log median sampled synchronized dt; 0.01s rounding; control readback excluded'),
        'tokens_per_second': metric(analysis['charged_tokens_per_second_est'], 'tok/s', 'baseline trainer charged-clock estimate: (updates-5)*1048576/training_seconds; rounded seconds'),
        'steps': metric(updates, 'updates', 'prepare.record_step_boundary; consecutive zero-based steps.log'),
        'total_tokens': metric(updates * 1048576, 'tokens', 'completed optimizer updates * global token batch; includes first five startup updates'),
    }
    result = dict(run_id=RUN.name, attempt_id='full-14400-01', phase='complete',
                  source_sha256=sha256(out / 'train.py'), inference_sha256=sha256(out / 'inference.py'),
                  budget_seconds=14400, schedule_kind='standalone', results=results,
                  training=summary, public_bpb=bpb, core=core, core_protocol=protocol,
                  checkpoint={**checkpoint, 'locally_transferred': False},
                  transfer_receipt=str(receipt_path.relative_to(RUN)),
                  finished_at_utc=status['finished_at_utc'],
                  limitations=['Checkpoint remains server-only; full local handoff incomplete.',
                               'Local dev BPB and CORE, not official hidden scores.',
                               'Trainer timing estimates are not organizer runner timing.'])
    (RUN / 'artifacts/full-14400-01-analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
    (RUN / 'artifacts/full-14400-01.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, default=RUN / 'artifacts/info-20261016-01-backup.json')
    parser.add_argument('--bundle', type=Path, default=Path.home() / '.cache/neuron_competition_r2/eval_bundle')
    args = parser.parse_args()
    result = record(args.snapshot, args.receipt, args.bundle)
    print(json.dumps({'run': result['run_id'], 'results': result['results'], 'checkpoint': result['checkpoint']}, indent=2))
