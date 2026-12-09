"""Verify a transferred baseline control and select its independent budget slot."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
from pathlib import Path

import yaml

from export_attempt import sha256


def process_wall(path: Path) -> float:
    """Read GNU time's elapsed process wall duration in seconds."""
    matches = re.findall(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)',
                         path.read_text())
    assert len(matches) == 1, f'Expected one process wall measurement in {path}'
    seconds = 0.0
    for part in matches[0].split(':'):
        seconds = seconds * 60 + float(part)
    assert math.isfinite(seconds) and seconds > 0
    return seconds


def preserve_records(repo: Path, out: Path, receipt: dict) -> None:
    """Retain transferred metadata bytes before local analysis changes records."""
    for item in receipt['files']:
        if '/out/' in item['path']:
            continue
        source = repo / item['local_path']
        target = out / 'server-records' / item['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha256(target) == item['sha256'], target
        else:
            shutil.copy2(source, target)
        assert target.stat().st_size == item['bytes'] and sha256(target) == item['sha256']
        item['local_path'] = str(target.relative_to(repo))


def verify_evaluation_retry(repo: Path, run: Path, out: Path, evaluation_attempt: str,
                            attempt: str, stage: str) -> tuple[Path, dict, dict]:
    """Verify separately preserved evaluation sources and the original checkpoint lineage."""
    assert Path(evaluation_attempt).name == evaluation_attempt
    assert evaluation_attempt not in {'.', '..', attempt}
    eval_out = run / 'out' / stage / evaluation_attempt
    plan = json.loads((run / 'artifacts' / f'{evaluation_attempt}-plan.json').read_text())
    assert plan['evaluation_attempt_id'] == evaluation_attempt
    assert plan['training_attempt_id'] == attempt and plan['run_id'] == run.name
    assert plan['tier_seconds'] == 600
    assert sha256(out / 'final.pt') == plan['checkpoint_sha256']
    assert plan['checkpoint'] == str((out / 'final.pt').relative_to(run))
    assert sha256(run / 'train.py') == plan['original_training_source_sha256']
    assert sha256(run / 'inference.py') == plan['original_inference_sha256']
    original_status = json.loads((out / 'status.json').read_text())
    assert original_status['phase'] == 'public-bpb' and original_status['exit_code'] != 0
    assert (out / 'training-finished.txt').is_file()
    assert not (eval_out / 'steps.log').exists(), 'Evaluation retry must not train'
    receipt = json.loads((run / 'artifacts' / f'{evaluation_attempt}-transfer.json').read_text())
    assert receipt['attempt_id'] == evaluation_attempt and receipt['stage'] == stage
    transferred = {item['path']: item for item in receipt['files']}
    for item in receipt['files']:
        path = repo / item['local_path']
        assert item['verified'] and path.stat().st_size == item['bytes']
        assert sha256(path) == item['sha256'], path
    folder = run / 'support' / evaluation_attempt
    for name, digest in {**plan['source_files'], **plan['execution_support_sha256']}.items():
        source = folder / name
        assert sha256(source) == digest
        assert transferred[str(source.relative_to(repo))]['sha256'] == digest
    checks = json.loads((run / 'artifacts' / f'{evaluation_attempt}-cpu-checks.json').read_text())
    assert checks['status'] == 'passed'
    assert checks['full_checkpoint']['sha256'] == plan['checkpoint_sha256']
    assert checks['full_checkpoint']['original_repaired_logits_exact']
    # This repair is deliberately narrower than a general alternate model loader.
    expected = (run / 'train.py').read_text().replace(
        'if x.device.type == "neuron":\n            assert self.use_nki_merge and self.use_fp8_qkv and QKV_ROPE_FUSED',
        'if x.device.type == "neuron" and self.use_nki_merge:\n            assert self.use_fp8_qkv and QKV_ROPE_FUSED').replace(
        'if __name__ == "__main__":',
        'if __name__ == "__main__":\n    raise RuntimeError("Evaluation-only repair; training is frozen in ../../train.py")')
    assert (folder / 'train.py').read_text() == expected
    assert (folder / 'inference.py').read_bytes() == (run / 'inference.py').read_bytes()
    assert process_wall(eval_out / 'evaluation-driver.log') <= 600
    return eval_out, plan, receipt


def _lookup_plan_value(plan: dict, *paths: tuple[str, ...]):
    """Return a declared plan value from one of the accepted explicit paths."""
    for path in paths:
        value = plan
        for key in path:
            if not isinstance(value, dict) or key not in value:
                break
            value = value[key]
        else:
            return value
    raise AssertionError(f'missing required plan declaration: {paths!r}')


def _resolve_declared_path(repo: Path, base: Path, name: str) -> Path:
    """Resolve a relative plan path without allowing traversal or ambiguity."""
    relative = Path(name)
    assert not relative.is_absolute() and '..' not in relative.parts, name
    candidate = base / relative
    if candidate.exists():
        return candidate
    candidate = repo / relative
    assert candidate.exists(), name
    return candidate


def _verify_flat_runtime_sources(repo: Path, run: Path, declared: dict[str, str]) -> None:
    """Verify flat ``support/<file>`` runtime pins for the document adapter."""
    assert declared and all(isinstance(name, str) for name in declared)
    for name, digest in declared.items():
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts, name
        assert len(relative.parts) == 2 and relative.parts[0] == 'support', name
        source = run / relative
        assert source.is_file(), source
        assert sha256(source) == digest, source


def _verify_document_copy_evaluation_retry(
    repo: Path,
    run: Path,
    out: Path,
    evaluation_attempt: str,
    attempt: str,
    stage: str,
) -> tuple[Path, dict, dict]:
    """Verify the flat experiment-17 equivalent-inference retry.

    The 600-second tier applies only to native inference assessment. Public BPB
    and CORE retain their fixed 1200/3600-second scorer limits and are checked
    separately from the native receipt.
    """
    assert Path(evaluation_attempt).name == evaluation_attempt
    assert evaluation_attempt not in {'.', '..', attempt}
    eval_out = run / 'out' / stage / evaluation_attempt
    artifacts = run / 'artifacts'
    plan_path = artifacts / f'{evaluation_attempt}-plan.json'
    plan = json.loads(plan_path.read_text())
    assert plan['kind'] == 'equivalent-document-copy-inference'
    assert plan['run_id'] == run.name
    assert plan['training_attempt_id'] == attempt
    assert plan['evaluation_attempt_id'] == evaluation_attempt
    assert int(plan['tier_seconds']) == 600
    assert int(_lookup_plan_value(
        plan,
        ('native_assessment_timeout_seconds',),
        ('native_assessment', 'timeout_seconds'),
        ('assessment', 'timeout_seconds'),
    )) == 600
    assert int(_lookup_plan_value(
        plan,
        ('public_bpb_timeout_seconds',),
        ('scorer_timeouts', 'public_bpb_seconds'),
        ('scorers', 'public_bpb_timeout_seconds'),
    )) == 1200
    assert int(_lookup_plan_value(
        plan,
        ('core_timeout_seconds',),
        ('scorer_timeouts', 'core_seconds'),
        ('scorers', 'core_timeout_seconds'),
    )) == 3600

    original_status = json.loads((out / 'status.json').read_text())
    original_core_status = json.loads((out / 'core-status.json').read_text())
    assert original_status['phase'] == 'core' and original_status['exit_code'] != 0
    assert original_core_status['phase'] == 'core' and original_core_status['exit_code'] != 0
    assert (out / 'core.log').is_file() and (out / 'core-driver.log').is_file()
    core_log = (out / 'core.log').read_text()
    assert 'CORE scoring exceeded 3600s; terminating rank' in core_log
    assert (out / 'final.pt').is_file() and (out / 'final.pt.document-copy.pt').is_file()

    checkpoint_files = plan['checkpoint_files_sha256']
    assert isinstance(checkpoint_files, dict) and checkpoint_files
    checkpoint_names = {Path(name).name for name in checkpoint_files}
    assert {'final.pt', 'final.pt.document-copy.pt'} <= checkpoint_names
    for name, digest in checkpoint_files.items():
        checkpoint = _resolve_declared_path(repo, out, name)
        assert sha256(checkpoint) == digest, checkpoint
    assert sha256(out / 'final.pt') == plan['checkpoint_sha256']
    assert sha256(out / 'final.pt.document-copy.pt') == plan['sidecar_sha256']
    assert sha256(run / 'train.py') == plan['original_training_source_sha256']
    assert sha256(run / 'inference.py') == plan['original_inference_source_sha256']

    runtime_sources = plan['runtime_sources_sha256']
    trusted_sources = plan['trusted_sources_sha256']
    _verify_flat_runtime_sources(repo, run, runtime_sources)
    assert 'support/doc_cache_reference.py' in runtime_sources
    assert trusted_sources and all(isinstance(name, str) for name in trusted_sources)
    for name, digest in trusted_sources.items():
        source = _resolve_declared_path(repo, repo, name)
        assert sha256(source) == digest, source

    cpu_checks_path = artifacts / f'{evaluation_attempt}-cpu-checks.json'
    cpu_checks = json.loads(cpu_checks_path.read_text())
    assert cpu_checks['status'] == 'passed'
    assert cpu_checks['checkpoint_sha256'] == plan['checkpoint_sha256']
    assert cpu_checks['original_repaired_logits_exact']
    assert cpu_checks['causal_prefix_exact'] and cpu_checks['batch_rows_exact']
    assert cpu_checks['repeat_exact']
    assert float(cpu_checks['normalization_max_abs']) <= 2e-5
    assert cpu_checks['source_sha256']['autoresearch/runs/17-document-copy-cache/train.py'] == plan['original_training_source_sha256']
    assert cpu_checks['source_sha256']['autoresearch/runs/17-document-copy-cache/inference.py'] == plan['original_inference_source_sha256']
    assert cpu_checks['source_sha256']['autoresearch/runs/17-document-copy-cache/support/doc_cache_reference.py'] == runtime_sources['support/doc_cache_reference.py']

    receipt_path = artifacts / f'{evaluation_attempt}-transfer.json'
    receipt = json.loads(receipt_path.read_text())
    assert receipt['attempt_id'] == evaluation_attempt and receipt['stage'] == stage
    for item in receipt['files']:
        local = repo / item['local_path']
        assert item['verified'] and local.is_file()
        assert local.stat().st_size == item['bytes'] and sha256(local) == item['sha256']

    eval_status = json.loads((eval_out / 'status.json').read_text())
    core_status = json.loads((eval_out / 'core-status.json').read_text())
    assert eval_status['phase'] == 'complete' and eval_status['exit_code'] == 0
    assert eval_status['training_attempt_id'] == attempt
    assert eval_status['evaluation_attempt_id'] == evaluation_attempt
    assert eval_status['no_retraining'] is True
    assert core_status['phase'] == 'complete' and core_status['exit_code'] == 0
    assert (eval_out / 'eval-public.log').is_file()
    public_log = (eval_out / 'eval-public.log').read_text()
    public_match = (re.search(r'"val_bpb":\s*([0-9.eE+-]+)', public_log)          # prepare.py eval-public's JSON summary
                    or re.search(r'public_val_bpb:\s*([0-9.eE+-]+)', public_log))  # the trainers' own evaluation line
    assert public_match and math.isfinite(float(public_match.group(1)))
    assert 'eval_timeout:      True' not in public_log
    assert 'eval_over_timeout: True' not in public_log
    core = json.loads((eval_out / 'core.json').read_text())
    assert math.isfinite(float(core['core_metric']))

    runtime_reports = sorted(eval_out.glob('inference-runtime-rank[0-9][0-9].json'))
    assert len(runtime_reports) == 64
    reports = [json.loads(path.read_text()) for path in runtime_reports]
    assert {int(item['rank']) for item in reports} == set(range(64))
    state_digests = set()
    per_rank_ratios = {'1': [], '2': []}
    for item in reports:
        assert item['status'] == 'pass' and item['native_execution']
        assert item['world_size'] == 64 and item['all_rank_max_failure'] == 0
        assert item['optimizer_updates'] == 0 and item['training'] is False
        assert item['state_mutation'] is False and item['cpu_rng_restored'] is True
        assert float(item['wall_seconds_through_final_sync']) <= 600
        assert item['shape'] == {'batches': [1, 2], 'sequence': 1024, 'vocab': 32768}
        assert item['bounds'] == {
            'normalization_absolute_max': 2e-5,
            'inference_relative_l2': 2e-5,
            'inference_scaled_max': 5e-5,
        }
        assert item['checkpoint_sha256'] == plan['checkpoint_sha256']
        assert item['sidecar_sha256'] == plan['sidecar_sha256']
        assert item['source_sha256'] == plan['original_training_source_sha256']
        assert item['support_sha256'] == runtime_sources['support/doc_cache_reference.py']
        state_digests.add(item['state_digest'])
        batches = item['adapter_timing']['batches']
        assert set(batches) == {'batch_1', 'batch_2'}
        for batch_name, batch in batches.items():
            assert len(batch['repetitions']) == 3
            optimized_samples = [float(sample['optimized_seconds']) for sample in batch['repetitions']]
            legacy_samples = [float(sample['legacy_listcat_seconds']) for sample in batch['repetitions']]
            assert all(math.isfinite(value) and value > 0 for value in optimized_samples + legacy_samples)
            optimized_median = statistics.median(optimized_samples)
            legacy_median = statistics.median(legacy_samples)
            ratio = optimized_median / legacy_median
            assert math.isclose(float(batch['optimized_median_seconds']), optimized_median, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(float(batch['legacy_listcat_median_seconds']), legacy_median, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(float(batch['optimized_over_legacy_median']), ratio, rel_tol=1e-12, abs_tol=1e-12)
            per_rank_ratios[batch_name.removeprefix('batch_')].append(ratio)
    assert len(state_digests) == 1

    summary_path = eval_out / 'inference-speed-summary.json'
    summary = json.loads(summary_path.read_text())
    ratios = summary['median_rank_optimized_over_legacy_by_batch']
    assert set(ratios) == {'1', '2'}
    aggregate_ratios = {batch: statistics.median(values) for batch, values in per_rank_ratios.items()}
    assert all(math.isfinite(value) and value > 0 for value in aggregate_ratios.values())
    assert all(math.isclose(float(ratios[batch]), aggregate_ratios[batch], rel_tol=1e-12, abs_tol=1e-12)
               for batch in ('1', '2'))
    assert all(value < 1.0 for value in aggregate_ratios.values())
    speed_acceptance = _lookup_plan_value(plan, ('native_gate', 'speed_acceptance'))
    if isinstance(speed_acceptance, dict):
        assert speed_acceptance.get('aggregation') == 'median'
        assert int(speed_acceptance.get('rank_count')) == 64
        assert set(speed_acceptance.get('batches', [])) == {'B1', 'B2'}
    else:
        declaration = str(speed_acceptance).lower()
        assert 'median' in declaration and '64' in declaration and 'b1' in declaration and 'b2' in declaration

    provenance = json.loads((eval_out / 'core-provenance.json').read_text())
    model_sources = provenance['evaluation_model_sources']
    runtime_provenance = provenance['evaluation_runtime_sources']

    def normalize_source_map(values: dict[str, str]) -> dict[str, str]:
        normalized = {}
        for name, digest in values.items():
            path = Path(name)
            resolved = (repo / path).resolve() if not path.is_absolute() else path.resolve()
            normalized[str(resolved)] = digest
        return normalized

    expected_model = {str((run / 'train.py').resolve()): plan['original_training_source_sha256']}
    assert normalize_source_map(model_sources) == expected_model
    expected_runtime = {
        str((run / name).resolve()): digest for name, digest in runtime_sources.items()
    }
    assert normalize_source_map(runtime_provenance) == expected_runtime
    return eval_out, plan, receipt


def record(repo: Path, attempt: str, stage: str, budget: int, bundle: Path,
           run_id: str = '00-baseline', plan_name: str = 'full-corpus-controls-01.json',
           evaluation_attempt: str | None = None) -> dict:
    """Check raw evidence, preserve the old selection and record measured results."""
    assert Path(run_id).name == run_id and run_id not in {'.', '..'}
    assert Path(plan_name).name == plan_name
    run = repo / 'autoresearch/runs' / run_id
    out = run / 'out' / stage / attempt
    artifacts = run / 'artifacts'
    evidence_path = artifacts / f'{attempt}.json'
    assert not evidence_path.exists(), 'Preserve existing attempt evidence'
    assert stage == ('full' if budget == 14400 else 'probe')
    analysis = json.loads((artifacts / f'{attempt}-analysis.json').read_text())
    assert analysis.get('evaluation_attempt_id') == evaluation_attempt
    receipt = json.loads((artifacts / f'{attempt}-transfer.json').read_text())
    assert receipt['attempt_id'] == attempt and receipt['stage'] == stage
    assert all(item['verified'] for item in receipt['files'])
    transferred = {item['path']: item for item in receipt['files']}
    for item in receipt['files']:
        path = repo / item['local_path']
        assert path.stat().st_size == item['bytes'] and sha256(path) == item['sha256'], path
    eval_out, repair_plan, repair_receipt = out, None, None
    document_copy_evaluation = False
    if evaluation_attempt:
        retry_plan_path = artifacts / f'{evaluation_attempt}-plan.json'
        retry_plan = json.loads(retry_plan_path.read_text())
        if retry_plan.get('kind') == 'equivalent-document-copy-inference':
            document_copy_evaluation = True
            eval_out, repair_plan, repair_receipt = _verify_document_copy_evaluation_retry(
                repo, run, out, evaluation_attempt, attempt, stage)
        else:
            eval_out, repair_plan, repair_receipt = verify_evaluation_retry(
                repo, run, out, evaluation_attempt, attempt, stage)
    for name in ['status.json', 'core-status.json']:
        status = json.loads((eval_out / name).read_text())
        assert status['phase'] == 'complete' and status['exit_code'] == 0
    plan = json.loads((artifacts / plan_name).read_text())
    for name, field in [('train.py', 'source_sha256'), ('inference.py', 'inference_sha256')]:
        assert sha256(run / name) == plan[field]
        assert transferred[str((run / name).relative_to(repo))]['sha256'] == plan[field]
    inventory = json.loads((out / 'data-inventory.json').read_text())
    assert inventory['training_shard_count'] == 6500
    assert inventory['public_validation_shards'] == [6542]
    assert len(inventory['files']) == 6501
    assert {item['name'] for item in inventory['files']} == {
        f'shard_{index:05d}.parquet' for index in [*range(6500), 6542]}
    assert hashlib.sha256(json.dumps(inventory['files'], sort_keys=True).encode()).hexdigest() == inventory['inventory_metadata_sha256']
    assert inventory['prepare_sha256'] == plan['prepare_sha256'] == sha256(repo / 'prepare.py')
    summary = analysis['trainer_summary']
    tokens_per_update = plan['global_batch_tokens']
    assert analysis.get('global_batch_tokens', 2097152) == tokens_per_update
    updates = int(summary['num_steps'])
    assert updates >= 5 and int(summary['max_train_seconds']) == budget
    assert int(summary['world_size']) == 64 and int(summary['lnc']) == 2
    assert [int(line) for line in (out / 'steps.log').read_text().splitlines()] == list(range(updates))
    assert float(summary['charged_seconds_est']) <= budget
    bpb = analysis['public_bpb']
    assert math.isfinite(bpb['val_bpb']) and not bpb['eval_over_timeout']
    assert bpb['num_tokens'] == 2097152 and bpb['eval_seconds'] <= bpb['eval_timeout']
    checkpoint = out / 'final.pt'
    size = bpb['checkpoint_size']
    assert size['within_cap'] and checkpoint.stat().st_size == size['checkpoint_bytes']
    assert size['checkpoint_bytes'] <= size['param_bytes'] + size['allowance_bytes']
    core = json.loads((eval_out / 'core.json').read_text())
    provenance = json.loads((eval_out / 'core-provenance.json').read_text())
    if repair_plan and not document_copy_evaluation:
        assert provenance['evaluation_attempt_id'] == evaluation_attempt
        assert provenance['training_attempt_id'] == attempt
        assert provenance['checkpoint_lineage'] == repair_plan['checkpoint_sha256']
        expected_source = str((run / 'support' / evaluation_attempt / 'train.py').relative_to(repo))
        assert provenance['evaluation_model_sources'] == {
            expected_source: repair_plan['evaluation_source_sha256']}
        expected_adapter = str((run / 'support' / evaluation_attempt / 'inference.py').relative_to(repo))
        assert provenance['sources'][expected_adapter] == repair_plan['evaluation_inference_sha256']
    pin = json.loads((repo / 'autoresearch/core-bundle.json').read_text())
    assert provenance['bundle_sha256'] == pin['sha256']
    assert sha256(bundle.with_suffix('.zip')) == pin['sha256']
    for source, digest in provenance['sources'].items():
        assert sha256(repo / source) == digest
    for source, digest in provenance.get('evaluation_model_sources', {}).items():
        assert sha256(repo / source) == digest
    tasks = yaml.safe_load((bundle / 'core.yaml').read_text())['icl_tasks']
    with (bundle / 'eval_meta_data.csv').open() as stream:
        random_baselines = {row['Eval Task']: float(row['Random baseline']) / 100
                            for row in csv.DictReader(stream)}
    labels = {task['label'] for task in tasks}
    assert len(labels) == 22 and labels == set(core['results']) == set(core['centered_results'])
    examples = 0
    for task in tasks:
        label = task['label']
        raw = core['results'][label]
        assert math.isfinite(raw) and 0 <= raw <= 1
        expected = (raw - random_baselines[label]) / (1 - random_baselines[label])
        assert math.isclose(core['centered_results'][label], expected, abs_tol=1e-12)
        with (bundle / 'eval_data' / task['dataset_uri']).open() as stream:
            examples += sum(bool(line.strip()) for line in stream)
    assert examples == 91037
    assert math.isclose(core['core_metric'], sum(core['centered_results'].values()) / 22,
                        abs_tol=1e-12)
    assert core['eval_seconds'] <= 3600 and core['compile_seconds'] <= 3600
    assert core['worker_count'] == core['world_size'] == 64
    protocol = {'sources': provenance['sources'], 'prepare_sha256': plan['prepare_sha256'],
                'bundle_sha256': pin['sha256'], 'sequence_length': 1024,
                'world_size': 64, 'max_per_task': -1, 'timeout_seconds': 3600,
                'setup_timeout_seconds': 3600}
    # Keep the established baseline protocol identity when an identical adapter
    # moves to a sibling run. Actual source paths/hashes remain in provenance.
    identity = {**protocol, 'sources': {
        ('autoresearch/runs/baseline/inference.py' if source.endswith('/inference.py') else source): digest
        for source, digest in protocol['sources'].items()}}
    protocol_id = 'core_eval.score:' + hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def metric(value, unit, evaluator):
        assert math.isfinite(value)
        return dict(value=value, unit=unit, stage=stage, budget_seconds=budget, evaluator=evaluator)

    last = analysis['sampled_steps'][-1]
    results = {
        'val_bpb': metric(bpb['val_bpb'], 'bits/byte',
                          f'prepare.py@{plan["prepare_sha256"]}; public_val6542; neuron/b1/s1024/t2097152'),
        'core': metric(core['core_metric'], 'decimal', protocol_id),
        'step_ms': metric(analysis['post_startup_sample_median_step_ms'], 'ms',
                          'baseline train.log median sampled synchronized dt; 0.01s rounding; control readback excluded'),
        'tokens_per_second': metric(analysis['charged_tokens_per_second_est'], 'tok/s',
                                    f'baseline trainer charged-clock estimate: (updates-5)*{tokens_per_update}/training_seconds; rounded seconds'),
        'loss': metric(last['logged_ema_loss'], 'nats/token',
                       f'baseline rank0 bias-corrected EMA; last logged sample at step{last["step"]}, not final raw loss'),
        'steps': metric(updates, 'updates', 'prepare.record_step_boundary; consecutive zero-based steps.log'),
        'total_tokens': metric(updates * tokens_per_update, 'tokens',
                               'completed optimizer updates * global token batch; includes first five startup updates'),
    }
    ledger_path = repo / 'autoresearch/runs.jsonl'
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
    entry = next(item for item in ledger if item.get('id') == run_id)
    preserve_records(repo, out, receipt)
    (artifacts / f'{attempt}-transfer.json').write_text(json.dumps(receipt, indent=2) + '\n')
    previous = entry['budget_results'][str(budget)]
    if previous is not None:
        old_path = artifacts / f'{previous["attempt_id"]}.json'
        old = json.loads(old_path.read_text())
        assert old['results'] == previous['results'], 'Old complete metrics must already be preserved'
        old['archived_selected_budget_slot'] = previous
        old_path.write_text(json.dumps(old, indent=2) + '\n')
    evidence = [f'runs/{run_id}/artifacts/{attempt}{suffix}'
                for suffix in ['.json', '-analysis.json', '-transfer.json']]
    if evaluation_attempt:
        evidence += [f'runs/{run_id}/artifacts/{evaluation_attempt}{suffix}'
                     for suffix in ['-plan.json', '-cpu-checks.json', '-transfer.json']]
        if not document_copy_evaluation:
            evidence.append(f'runs/{run_id}/artifacts/{attempt}-evaluation-failure.json')
    result = {'run_id': run_id, 'attempt_id': attempt, 'phase': 'complete',
              'budget_seconds': budget, 'schedule_kind': 'standalone', 'seed': 42,
              'source_sha256': plan['source_sha256'], 'inference_sha256': plan['inference_sha256'],
              'prepare_sha256': plan['prepare_sha256'], 'results': results,
              'predeclared_plan': f'artifacts/{plan_name}',
              'executed_configuration': next(a for a in plan['attempts'] if a['attempt_id'] == attempt),
              'checkpoint': {'path': str(checkpoint.relative_to(repo)), 'bytes': checkpoint.stat().st_size,
                             'sha256': sha256(checkpoint), 'official_size_check': size},
              'training': summary, 'public_bpb': bpb, 'core': core, 'core_protocol': protocol,
              'training_started_at_utc': (out / 'training-started.txt').read_text().strip(),
              'training_finished_at_utc': (out / 'training-finished.txt').read_text().strip(),
              'timing_seconds': {
                  'startup_allowance_trainer_est': float(summary['startup_allowance_est']),
                  'training_before_checkpoint_trainer_est': float(summary['training_seconds']),
                  'charged_including_checkpoint_trainer_est': float(summary['charged_seconds_est']),
                  'checkpoint_and_barrier_est': round(float(summary['charged_seconds_est']) - float(summary['training_seconds']), 3),
                  'training_launcher_wall': process_wall(out / 'train.log'),
                  'public_bpb_scoring': bpb['eval_seconds'],
                  'public_bpb_process_wall': process_wall(eval_out / 'eval-public.log'),
                  'core_scoring': core['eval_seconds'], 'core_compilation': core['compile_seconds'],
                  'core_scorer_wall': core['wall_seconds'],
                  'core_process_wall': process_wall(eval_out / 'core.log'),
              },
              'core_protocol_id': protocol_id, 'core_examples': examples,
              'execution_support_sha256': {name: transferred[str((run / 'support' / name).relative_to(repo))]['sha256']
                                           for name in ['run_control.sh', 'evaluate_core.sh', 'verify_corpus.py']},
              'inventory_metadata_sha256': inventory['inventory_metadata_sha256'],
              'verification': 'Transferred sizes/SHA256, sources, consecutive boundaries, timing, size cap and all 22 CORE task scores verified locally.',
              'local_handoff': 'checksums verified; UI review pending',
              'limitations': ['Seed42 standalone schedule; no official hidden evaluation or normalized score.',
                             'Metadata fingerprint is not a corpus content checksum.',
                             'Peak device memory, finite-gradient audit and rank parameter hash parity unmeasured.',
                             'Trainer timing estimates are not organizer runner timing; sampled dt omits control readback.',
                             'Bundle SHA256 is a local pin; independently published competition digest unverified.']}
    if evaluation_attempt and not document_copy_evaluation:
        result['evaluation_retry'] = {
            'attempt_id': evaluation_attempt,
            'source_directory': str((run / 'support' / evaluation_attempt).relative_to(repo)),
            'source_sha256': repair_plan['evaluation_source_sha256'],
            'original_failed_status': json.loads((out / 'status.json').read_text()),
            'actual_provenance': provenance,
            'assessment_wall_seconds': process_wall(eval_out / 'evaluation-driver.log'),
            'original_failed_bpb_process_wall_seconds': process_wall(out / 'eval-public.log'),
            'no_retraining': True,
        }
        preserve_records(repo, eval_out, repair_receipt)
        (artifacts / f'{evaluation_attempt}-transfer.json').write_text(
            json.dumps(repair_receipt, indent=2) + '\n')
        result['limitations'].append('Original BPB dispatch failed; scores use a separately pinned evaluation-only eager dispatch repair on the original checkpoint.')
    elif document_copy_evaluation:
        result['evaluation_retry'] = {
            'kind': repair_plan['kind'],
            'attempt_id': evaluation_attempt,
            'training_attempt_id': attempt,
            'tier_seconds': repair_plan['tier_seconds'],
            'checkpoint_sha256': repair_plan['checkpoint_sha256'],
            'sidecar_sha256': repair_plan['sidecar_sha256'],
            'native_assessment_wall_seconds_max': max(
                json.loads(path.read_text())['wall_seconds_through_final_sync']
                for path in sorted(eval_out.glob('inference-runtime-rank[0-9][0-9].json'))
            ),
            'no_retraining': True,
            'evaluation_model_sources': json.loads((eval_out / 'core-provenance.json').read_text())['evaluation_model_sources'],
            'evaluation_runtime_sources': json.loads((eval_out / 'core-provenance.json').read_text())['evaluation_runtime_sources'],
        }
        preserve_records(repo, eval_out, repair_receipt)
        (artifacts / f'{evaluation_attempt}-transfer.json').write_text(
            json.dumps(repair_receipt, indent=2) + '\n')
    evidence_path.write_text(json.dumps(result, indent=2) + '\n')
    entry['budget_results'][str(budget)] = dict(attempt_id=attempt, schedule_kind='standalone',
                                              results=results, evidence=evidence)
    entry['evidence'] = list(dict.fromkeys(entry['evidence'] + evidence))
    ledger_path.write_text(''.join(json.dumps(item, separators=(',', ':')) + '\n' for item in ledger))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--stage', choices=['probe', 'full'], required=True)
    parser.add_argument('--budget', type=int, choices=[600, 1800, 14400], required=True)
    parser.add_argument('--run-id', default='00-baseline')
    parser.add_argument('--plan-name', default='full-corpus-controls-01.json')
    parser.add_argument('--evaluation-attempt', help='Verified evaluation-only retry; preserve original training attempt')
    parser.add_argument('--bundle', type=Path, default=Path.home() / '.cache/neuron_competition_r2/eval_bundle')
    args = parser.parse_args()
    result = record(args.repo, args.attempt, args.stage, args.budget, args.bundle, args.run_id,
                    args.plan_name, args.evaluation_attempt)
    print(json.dumps({'attempt': args.attempt, 'bpb': result['public_bpb']['val_bpb'],
                      'core': result['core']['core_metric'], 'checkpoint': result['checkpoint']}, indent=2))
