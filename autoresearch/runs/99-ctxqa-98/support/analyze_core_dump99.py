"""CPU-only CORE diagnostics. Evaluation content in outputs must NEVER train a model.

Usage (run from the repository):
  uv run --offline --no-sync python SCRIPT DUMP_DIR --out SCRATCH/analysis99
  uv run --offline --no-sync python SCRIPT --audit --out SCRATCH/bundle-audit
  uv run --offline --no-sync python SCRIPT --self-test

No model loading, network, device, fitting, or trusted-source modification. Outputs
are restricted to this script's scratch directory. Dump indices refer to the full
seed-1337-shuffled data, even when the scorer uses --max-per-task. Missing examples
are reported explicitly; duplicates and incompatible records are rejected.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[4]
SCRATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from core_eval import evaluator as ev  # noqa: E402
from core_eval.score import load_tasks  # noqa: E402
import prepare  # noqa: E402


class CachedTokenizer:
    """Use the unchanged tokenizer, caching exact encoded strings for CPU speed."""

    def __init__(self, tokenizer):
        self.base = tokenizer

    @lru_cache(maxsize=4096)
    def _encode(self, text):
        return tuple(self.base.encode(text))

    def __call__(self, texts, prepend=None):
        prefix = [] if prepend is None else [prepend]
        return [prefix + list(self._encode(text)) for text in texts]

    def get_bos_token_id(self):
        return self.base.get_bos_token_id()

    def decode(self, tokens):
        return self.base.decode(tokens)


def write_json(path, value):
    """Write an analysis artifact strictly inside SCRATCH."""
    path = Path(path).resolve()
    if not path.is_relative_to(SCRATCH):
        raise ValueError(f'output outside SCRATCH: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def describe(values):
    if not values:
        return {'n': 0}
    return {'n': len(values), 'mean': float(np.mean(values)),
            **{name: float(np.quantile(values, q)) for name, q in
               [('min', 0), ('p10', .1), ('p25', .25), ('p50', .5),
                ('p75', .75), ('p90', .9), ('p99', .99), ('max', 1)]}}


def frequencies(values, limit=None):
    counts = Counter(values)
    total = sum(counts.values())
    rows = counts.most_common(limit)
    return {'total': total, 'unique': len(counts),
            'values': {str(k): {'n': n, 'fraction': n / total} for k, n in rows},
            'omitted': total - sum(n for _, n in rows)}


def metadata(task):
    return {'task_type': task['icl_task_type'], 'dataset_uri': task['dataset_uri'],
            'num_fewshot': task['num_fewshot'][0],
            'continuation_delimiter': task.get('continuation_delimiter', ' ')}


def load_data(bundle, task):
    path = bundle / 'eval_data' / task['dataset_uri']
    try:
        data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except Exception as exc:
        raise RuntimeError(f'failed to load task {task["label"]} from {path}') from exc
    random.Random(1337).shuffle(data)
    return data


def prepare_record(idx, tokenizer, data, meta, max_tokens):
    """Render through the evaluator, then apply its exact left-crop arithmetic."""
    raw, starts, ends, gold = ev.prepare_example(idx, tokenizer, data, meta, None)
    crops = [max(0, len(row) - max_tokens) for row in raw]
    tokens = [row[c:] for row, c in zip(raw, crops)]
    starts = [s - c for s, c in zip(starts, crops)]
    ends = [e - c for e, c in zip(ends, crops)]
    if any(s < 1 or s >= e for s, e in zip(starts, ends)):
        raise ValueError(f'{meta["dataset_uri"]}:{idx}: unsupported or empty answer span')
    return tokens, starts, ends, gold, [len(r) for r in raw], crops


def audit_task(task, baseline, tokenizer, data, max_tokens):
    meta = metadata(task)
    lengths, gold_lengths, raw_lengths, crop_sizes = [], [], [], []
    cropped, cropped_gold, cropped_current = 0, 0, 0
    choices, golds, gold_text, continuations = [], [], [], []
    subtype = Counter()
    for idx, item in enumerate(data):
        tokens, starts, ends, gold, lens, crops = prepare_record(
            idx, tokenizer, data, meta, max_tokens)
        spans = [e - s for s, e in zip(starts, ends)]
        lengths.extend(spans)
        raw_lengths.append(max(lens))
        crop_sizes.append(max(crops))
        cropped += any(crops)
        if gold is not None:
            golds.append(gold)
            choices.append(len(spans))
            gold_lengths.append(spans[gold])
            cropped_gold += crops[gold] > 0
            if meta['task_type'] == 'multiple_choice':
                gold_text.append(item['choices'][gold])
        else:
            gold_lengths.append(spans[0])
            continuations.append(item['continuation'])
        if any(crops):
            current, _, _, _ = ev.prepare_example(
                idx, tokenizer, data, {**meta, 'num_fewshot': 0}, None)
            # If the current item alone is over the limit its prefix is lost.
            cropped_current += any(len(row) > max_tokens for row in current)
        if task['label'] == 'bigbench_cs_algorithms':
            subtype['validity' if item['continuation'].strip() in {'Valid', 'Invalid'}
                    else 'lcs_or_other'] += 1
    n = len(data)
    return {'label': task['label'], 'dataset_uri': task['dataset_uri'],
            'n': n, 'meta': meta, 'pinned_random_baseline': baseline / 100,
            'uniform_choice_baseline': float(np.mean([1 / k for k in choices])) if choices else None,
            'gold_index_prior': frequencies(golds), 'gold_choice_text_prior': frequencies(gold_text, 20),
            'continuation_prior_top20': frequencies(continuations, 20),
            'choice_count': frequencies(choices), 'answer_tokens_all_candidates': describe(lengths),
            'answer_tokens_gold': describe(gold_lengths),
            'answer_length_histogram': dict(Counter(gold_lengths)),
            'max_uncropped_sequence_tokens': describe(raw_lengths),
            'max_crop_tokens': describe(crop_sizes),
            'crop_any_candidate': {'n': cropped, 'fraction': cropped / n},
            'crop_gold_candidate_n': cropped_gold if golds else None,
            'current_item_alone_over_limit': {'n': cropped_current, 'fraction': cropped_current / n},
            'subtype_counts': dict(subtype)}


def read_dump(directory, tasks=None):
    paths = sorted(directory.glob('rank*.jsonl'))
    if not paths:
        raise ValueError(f'no rank*.jsonl under {directory}')
    groups = defaultdict(list)
    seen = set()
    labels_by_uri = defaultdict(list)
    for task in tasks or []:
        labels_by_uri[task['dataset_uri']].append(task['label'])
    for path in paths:
        occurrences = Counter()
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                uri, idx = record['task'], record['idx']
                # HellaSwag zero-shot and ten-shot share dataset_uri AND idx.
                # score.py visits tasks in core.yaml order, appending to each
                # rank's file. The occurrence ordinal identifies the label.
                if tasks is not None:
                    candidates = labels_by_uri[uri]
                    occurrence = occurrences[uri, idx]
                    if occurrence >= len(candidates):
                        raise ValueError(f'too many occurrences of {uri}:{idx}')
                    label = candidates[occurrence]
                    occurrences[uri, idx] += 1
                else:
                    label = uri
                key = label, idx
                if key in seen:
                    raise ValueError(f'duplicate task/index {key}; appended or mixed attempts?')
                if type(record['idx']) is not int or record['idx'] < 0:
                    raise ValueError('idx must be a nonnegative integer')
                seen.add(key)
                record['_source'] = f'{path.name}:{line_no}'
                groups[label].append(record)
            except Exception as exc:
                raise RuntimeError(f'invalid dump at {path}:{line_no}') from exc
    return groups, paths


def analyze_task(task, records, baseline, tokenizer, data, max_tokens, error_count):
    meta = metadata(task)
    is_lm = meta['task_type'] == 'language_modeling'
    margins, gaps = defaultdict(list), defaultdict(list)
    buckets = defaultdict(lambda: [0, 0])
    crop_stats = defaultdict(lambda: [0, 0])
    by_gold, by_prediction, confusion, label_accuracy = [], [], Counter(), defaultdict(lambda: [0, 0])
    first_mismatch, first_from_end = Counter(), Counter()
    answer_lengths, last_only, error_total = Counter(), 0, 0
    multi_token_errors, multi_token_last_only = 0, 0
    nll_by_pos, nll_by_end = defaultdict(list), defaultdict(list)
    accuracy_by_length = defaultdict(lambda: [0, 0])
    subtype = defaultdict(lambda: [0, 0])
    gold_text, pred_text = [], []
    errors = []
    correct_total, exact_limit_flags = 0, 0
    dump_discrepancies = Counter()
    for rec in sorted(records, key=lambda r: r['idx']):
        idx = rec['idx']
        if idx >= len(data):
            raise ValueError(f'{rec["_source"]}: idx outside task dataset')
        item = data[idx]
        if rec.get('type', meta['task_type']) != meta['task_type']:
            raise ValueError(f'{rec["_source"]}: task type mismatch')
        tokens, starts, ends, gold, raw_lengths, crops = prepare_record(
            idx, tokenizer, data, meta, max_tokens)
        spans = [e - s for s, e in zip(starts, ends)]
        if rec.get('seq_len', ends) != ends:
            raise ValueError(f'{rec["_source"]}: token lengths disagree; bundle/tokenizer/max_tokens mismatch')
        if rec.get('gold') != gold:
            raise ValueError(f'{rec["_source"]}: gold label disagrees with reconstructed bundle')
        # The dumper uses len>=1024, so exact-limit sequences are falsely flagged.
        if rec.get('cropped') != [bool(c) for c in crops]:
            exact_limit_flags += 1
        decoded_gold = tokenizer.decode(tokens[0][starts[0]:ends[0]]) if is_lm else None
        if is_lm:
            actual = tokens[0][starts[0]:ends[0]]
            if rec['actual'] != actual or rec['start'] != starts[0] or rec['end'] != ends[0]:
                raise ValueError(f'{rec["_source"]}: LM span/actual tokens disagree')
            if len(rec['pred']) != len(actual) or len(rec['nll']) != len(actual):
                raise ValueError(f'{rec["_source"]}: LM array length mismatch')
            if any(type(p) is not int or not 0 <= p < prepare.TOKENIZER_VOCAB_SIZE for p in rec['pred']):
                raise ValueError(f'{rec["_source"]}: invalid predicted token IDs')
            mismatches = [p for p, (a, b) in enumerate(zip(actual, rec['pred'])) if a != b]
            correct = not mismatches
            if mismatches:
                first_mismatch[mismatches[0]] += 1
                first_from_end[len(actual) - 1 - mismatches[0]] += 1
                last_only += mismatches == [len(actual) - 1]
                if len(actual) > 1:
                    multi_token_errors += 1
                    multi_token_last_only += mismatches == [len(actual) - 1]
            gold_text.append(decoded_gold)
            pred_text.append(tokenizer.decode(rec['pred']))
            for p, value in enumerate(rec['nll']):
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f'{rec["_source"]}: invalid NLL')
                nll_by_pos[p].append(value)
                nll_by_end[len(actual) - 1 - p].append(value)
            length = len(actual)
            subtype_key = (item['continuation'].strip() if item['continuation'].strip()
                           in {'Valid', 'Invalid'} else 'lcs_or_other') if task['label'] == 'bigbench_cs_algorithms' else None
        else:
            losses = rec['mean_loss']
            if len(losses) != len(spans) or rec['span'] != spans or len(rec['sum_loss']) != len(spans):
                raise ValueError(f'{rec["_source"]}: MC array/span mismatch')
            if any(not math.isfinite(x) or x < 0 for x in losses):
                raise ValueError(f'{rec["_source"]}: invalid losses')
            if any(not math.isclose(a * n, b, rel_tol=2e-5, abs_tol=2e-5)
                   for a, n, b in zip(losses, spans, rec['sum_loss'])):
                raise ValueError(f'{rec["_source"]}: sum and mean losses disagree')
            pred = min(range(len(losses)), key=losses.__getitem__)
            if rec['pred'] != pred:
                raise ValueError(f'{rec["_source"]}: pred disagrees with trusted mean-loss rule')
            correct = pred == gold
            margin = min(v for j, v in enumerate(losses) if j != gold) - losses[gold]
            gap = sorted(losses)[1] - sorted(losses)[0]
            margins['all'].append(margin)
            margins['correct' if correct else 'error'].append(margin)
            gaps['correct' if correct else 'error'].append(gap)
            bucket = 'near_tie_<0.1' if gap < .1 else ('strong_>=1' if gap >= 1 else 'intermediate')
            buckets[bucket][0] += int(correct)
            buckets[bucket][1] += 1
            by_gold.append(gold)
            by_prediction.append(pred)
            confusion[f'{gold}->{pred}'] += 1
            label_accuracy[gold][0] += int(correct)
            label_accuracy[gold][1] += 1
            length = spans[gold]
            subtype_key = None
        if bool(rec['correct']) != correct:
            raise ValueError(f'{rec["_source"]}: recorded correctness disagrees')
        correct_total += int(correct)
        error_total += not correct
        answer_lengths[length] += 1
        accuracy_by_length[length][0] += int(correct)
        accuracy_by_length[length][1] += 1
        for name, flag in [('cropped_any', any(crops)), ('cropped_gold', bool(crops[0 if is_lm else gold]))]:
            crop_stats[f'{name}={flag}'][0] += int(correct)
            crop_stats[f'{name}={flag}'][1] += 1
        dropped = max(crops)
        drop_bucket = ('0' if dropped == 0 else '1-256' if dropped <= 256 else
                       '257-512' if dropped <= 512 else '513-1024' if dropped <= 1024 else '>1024')
        crop_stats['max_dropped_tokens=' + drop_bucket][0] += int(correct)
        crop_stats['max_dropped_tokens=' + drop_bucket][1] += 1
        if any(crops):
            current, _, _, _ = ev.prepare_example(idx, tokenizer, data, {**meta, 'num_fewshot': 0}, None)
            current_cropped = any(len(row) > max_tokens for row in current)
        else:
            current_cropped = False
        crop_stats[f'current_item_prefix_cropped={current_cropped}'][0] += int(correct)
        crop_stats[f'current_item_prefix_cropped={current_cropped}'][1] += 1
        if subtype_key is not None:
            subtype[subtype_key][0] += int(correct)
            subtype[subtype_key][1] += 1
        if not correct:
            errors.append((rec, crops, raw_lengths, margin if not is_lm else None))
    # Sample errors with a stable task-specific seed; retain complete decoded prompts.
    random.Random(20261025 + int(hashlib.sha256(task['label'].encode()).hexdigest()[:8], 16)).shuffle(errors)
    cases = []
    for rec, crops, raw_lengths, margin in errors[:error_count]:
        tokens, starts, ends, gold, _, _ = prepare_record(
            rec['idx'], tokenizer, data, meta, max_tokens)
        case = {'idx': rec['idx'], 'source': rec['_source'], 'raw_lengths': raw_lengths,
                'crop_tokens': crops, 'gold': gold, 'pred': rec['pred'],
                'signed_gold_margin_nats_per_token': margin,
                'decoded_rows': [{'prompt': tokenizer.decode(t[:s]),
                                  'scored_text': tokenizer.decode(t[s:e]),
                                  'start': s, 'end': e} for t, s, e in zip(tokens, starts, ends)]}
        if is_lm:
            case.update(actual_ids=rec['actual'], actual=tokenizer.decode(rec['actual']),
                        teacher_forced_prediction=tokenizer.decode(rec['pred']), gold_nll=rec['nll'],
                        mismatched_positions=[i for i, (a, b) in enumerate(zip(rec['actual'], rec['pred'])) if a != b])
        else:
            case.update(mean_loss=rec['mean_loss'], sum_loss=rec['sum_loss'], span=rec['span'])
        cases.append(case)
    n = len(records)
    def table(mapping):
        return {str(k): {'correct': c, 'n': n, 'accuracy': c / n} for k, (c, n) in mapping.items()}
    result = {'label': task['label'], 'dataset_uri': task['dataset_uri'], 'meta': meta,
              'n': n, 'dataset_n': len(data), 'missing_n': len(data) - n,
              'missing_indices': sorted(set(range(len(data))) - {r['idx'] for r in records}),
              'correct': correct_total, 'accuracy': correct_total / n,
              'centered': (correct_total / n - baseline / 100) / (1 - baseline / 100),
              'pinned_baseline': baseline / 100, 'crop_accuracy': table(crop_stats),
              'answer_length_histogram': dict(answer_lengths), 'accuracy_by_answer_length': table(accuracy_by_length),
              'dump_crop_flag_disagreements': exact_limit_flags, 'subtype_accuracy': table(subtype),
              'validation_discrepancies': dict(dump_discrepancies),
              'error_sample_n': len(cases), 'error_sample_seed': '20261025 + SHA256(task)[:8]',
              'error_cases_file': task['label'] + '-errors.json'}
    if is_lm:
        result.update(
            first_mismatch_position_zero_based=dict(first_mismatch),
            first_mismatch_distance_from_last=dict(first_from_end),
            only_last_wrong={'n': last_only, 'fraction_of_all': last_only / n,
                             'fraction_of_errors': last_only / error_total if error_total else None},
            multi_token_only_last_wrong={'n': multi_token_last_only,
                                         'multi_token_errors': multi_token_errors,
                                         'fraction_of_multi_token_errors': multi_token_last_only / multi_token_errors if multi_token_errors else None},
            gold_nll_by_position={str(k): describe(v) for k, v in sorted(nll_by_pos.items())},
            gold_nll_by_distance_from_last={str(k): describe(v) for k, v in sorted(nll_by_end.items())},
            gold_text_prior_top20=frequencies(gold_text, 20),
            teacher_forced_prediction_text_top20=frequencies(pred_text, 20))
    else:
        result.update(gold_index_prior=frequencies(by_gold), prediction_index_prior=frequencies(by_prediction),
                      per_label_accuracy=table(label_accuracy), confusion_matrix=dict(confusion),
                      signed_gold_margin={k: describe(v) for k, v in margins.items()},
                      decision_gap={k: describe(v) for k, v in gaps.items()},
                      decision_gap_buckets=table(buckets),
                      margin_definition='min(non_gold_mean_loss) - gold_mean_loss; positive favors gold',
                      gap_note='second-best minus best mean NLL; diagnostic thresholds are not calibrated confidence')
        if meta['task_type'] == 'multiple_choice':
            result['choice_text_gold_prior_top20'] = frequencies([data[r['idx']]['choices'][r['gold']] for r in records], 20)
            result['choice_text_prediction_prior_top20'] = frequencies([data[r['idx']]['choices'][r['pred']] for r in records], 20)
    return result, cases


def analyze(directory, bundle, tokenizer, out, max_tokens=1024, errors=20):
    tasks, baselines = load_tasks(bundle)
    groups, paths = read_dump(directory, tasks)
    by_label = {t['label']: t for t in tasks}
    unknown = set(groups) - set(by_label)
    if unknown:
        raise ValueError(f'unknown task URIs: {unknown}')
    result = {'warning': 'EVALUATION ONLY. Never feed these files or derivatives to training.',
              'dump_dir': str(directory.resolve()), 'bundle': str(bundle.resolve()),
              'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'trusted_source_sha256': {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in [REPO / 'core_eval/evaluator.py', REPO / 'core_eval/score.py', REPO / 'prepare.py']},
              'bundle_metadata_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in [bundle / 'core.yaml', bundle / 'eval_meta_data.csv']},
              'tokenizer_sha256': hashlib.sha256((prepare.TOKENIZER_DIR / 'tokenizer.pkl').read_bytes()).hexdigest(),
              'max_tokens': max_tokens, 'tasks': {},
              'task_identity_note': 'Repeated dataset_uri/idx (HellaSwag) resolved by per-rank occurrence in core.yaml order; validate full rank files, not task-filtered concatenations.',
              'absent_tasks': [t['label'] for t in tasks if t['label'] not in groups]}
    for label, records in groups.items():
        task = by_label[label]
        uri = task['dataset_uri']
        result.setdefault('task_data_sha256', {})[uri] = hashlib.sha256((bundle / 'eval_data' / uri).read_bytes()).hexdigest()
        summary, cases = analyze_task(task, records, baselines[task['label']], tokenizer,
                                      load_data(bundle, task), max_tokens, errors)
        result['tasks'][task['label']] = summary
        write_json(out / (task['label'] + '-errors.json'), cases)
        print(f'{task["label"]}: {summary["correct"]}/{summary["n"]}; missing={summary["missing_n"]}', flush=True)
    complete = not result['absent_tasks'] and all(t['missing_n'] == 0 for t in result['tasks'].values())
    result['complete_bundle'] = complete
    result['core_metric'] = (sum(t['centered'] for t in result['tasks'].values()) / len(tasks)) if complete else None
    write_json(out / 'summary.json', result)
    return result


def self_test(tokenizer):
    """Exercise the real renderer/tokenizer on a generated analysis-only bundle."""
    root = SCRATCH / 'analyzer-selftest'
    bundle = root / 'bundle'
    tasks = [
        {'label': 'test_mc', 'dataset_uri': 'mc.jsonl', 'num_fewshot': [1], 'icl_task_type': 'multiple_choice'},
        {'label': 'test_schema', 'dataset_uri': 'schema.jsonl', 'num_fewshot': [0], 'icl_task_type': 'schema'},
        {'label': 'test_lm', 'dataset_uri': 'lm.jsonl', 'num_fewshot': [0], 'icl_task_type': 'language_modeling'},
        {'label': 'test_mc_shared_uri', 'dataset_uri': 'mc.jsonl', 'num_fewshot': [0], 'icl_task_type': 'multiple_choice'},
    ]
    items = [
        [{'query': 'prefix ' * 1200 + 'Choose:', 'choices': [' alpha', ' beta'], 'gold': i % 2} for i in range(4)],
        [{'context_options': ['The red vehicle', 'The blue vehicle'], 'continuation': ' moved away.', 'gold': i % 2} for i in range(4)],
        [{'context': 'prefix ' * 1200 + 'Continue:', 'continuation': ' red blue green'} for _ in range(4)],
    ]
    items.append([dict(x) for x in items[0]])
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / 'eval_data').mkdir(exist_ok=True)
    import yaml
    (bundle / 'core.yaml').write_text(yaml.safe_dump({'icl_tasks': tasks}))
    (bundle / 'eval_meta_data.csv').write_text('Eval Task,Random baseline\ntest_mc,50\ntest_schema,50\ntest_lm,0\ntest_mc_shared_uri,50\n')
    dump = root / 'dump'
    dump.mkdir(exist_ok=True)
    records = []
    for task, data in zip(tasks, items):
        (bundle / 'eval_data' / task['dataset_uri']).write_text(''.join(json.dumps(x) + '\n' for x in data))
        random.Random(1337).shuffle(data)
        for idx in range(len(data)):
            tokens, starts, ends, gold, _, crops = prepare_record(idx, tokenizer, data, metadata(task), 1024)
            rec = {'task': task['dataset_uri'], 'type': task['icl_task_type'], 'idx': idx,
                   'gold': gold, 'seq_len': ends, 'cropped': [bool(c) for c in crops]}
            if gold is None:
                actual = tokens[0][starts[0]:ends[0]]
                assert len(actual) >= 3
                pred = actual.copy()
                positions = [[], [len(actual) - 1], [0, len(actual) - 1], [1]][idx]
                for p in positions:
                    pred[p] = (actual[p] + 1) % prepare.TOKENIZER_VOCAB_SIZE
                rec.update(actual=actual, pred=pred, start=starts[0], end=ends[0],
                           nll=[float(p + 1) for p in range(len(actual))], correct=not positions)
            else:
                pred = gold if idx % 2 == 0 else 1 - gold
                gap = .01 if idx < 2 else 2.
                losses = [1. + gap] * 2
                losses[pred] = 1.
                spans = [e - s for s, e in zip(starts, ends)]
                rec.update(pred=pred, mean_loss=losses, span=spans,
                           sum_loss=[a * b for a, b in zip(losses, spans)], correct=pred == gold)
            records.append(rec)
    (dump / 'rank0.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in records))
    result = analyze(dump, bundle, tokenizer, root / 'results')
    assert result['complete_bundle'] and result['tasks']['test_mc']['accuracy'] == .5
    assert result['tasks']['test_schema']['accuracy'] == .5
    assert result['tasks']['test_mc_shared_uri']['n'] == 4
    lm = result['tasks']['test_lm']
    assert lm['accuracy'] == .25
    assert lm['only_last_wrong'] == {'n': 1, 'fraction_of_all': .25, 'fraction_of_errors': 1 / 3}
    lm_length = len(next(r for r in records if r['task'] == 'lm.jsonl')['actual'])
    assert lm['first_mismatch_position_zero_based'] == {lm_length - 1: 1, 0: 1, 1: 1}
    assert lm['gold_nll_by_position']['1']['mean'] == 2.
    assert lm['crop_accuracy']['cropped_any=True']['n'] == 4
    assert result['tasks']['test_mc']['decision_gap_buckets']['near_tie_<0.1']['n'] == 2
    # Multiple rank files interleave indices, but preserve each rank's task order.
    for rank in range(2):
        (dump / f'rank{rank}.jsonl').write_text(''.join(
            json.dumps(r) + '\n' for r in records if r['idx'] % 2 == rank))
    distributed = analyze(dump, bundle, tokenizer, root / 'two-rank-results')
    assert distributed['core_metric'] == result['core_metric']
    assert all(distributed['tasks'][t['label']]['n'] == 4 for t in tasks)
    (dump / 'rank1.jsonl').unlink()
    (dump / 'rank0.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in records))
    # A shape-compatible corrupt LM target must not survive bundle validation.
    lm_task = next(t for t in tasks if t['label'] == 'test_lm')
    damaged = json.loads(json.dumps(next(r for r in records if r['task'] == 'lm.jsonl')))
    damaged['actual'][0] = (damaged['actual'][0] + 1) % prepare.TOKENIZER_VOCAB_SIZE
    damaged['_source'] = 'negative-test'
    try:
        analyze_task(lm_task, [damaged], 0, tokenizer, load_data(bundle, lm_task), 1024, 20)
    except ValueError as exc:
        assert 'LM span/actual tokens disagree' in str(exc)
    else:
        raise AssertionError('corrupt LM target was not rejected')
    # Independently verify our untruncated-then-crop implementation against trusted prep.
    for task, data in zip(tasks, items):
        random.Random(1337).shuffle(data)
        expected = ev.prepare_example(0, tokenizer, data, metadata(task), 1024)
        actual = prepare_record(0, tokenizer, data, metadata(task), 1024)
        assert expected == actual[:4]
    # Duplicate appends must fail rather than silently inflate scores.
    with (dump / 'rank0.jsonl').open('a') as handle:
        handle.write(json.dumps(records[0]) + '\n')
    try:
        read_dump(dump, tasks)
    except RuntimeError:
        pass
    else:
        raise AssertionError('duplicate was not rejected')
    (dump / 'rank0.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in records))
    write_json(root / 'test-result.json', {'passed': True, 'records': len(records),
                                        'checks': ['MC/schema accuracy and gaps', 'LM mismatches/last-only/NLL',
                                                   '1024 crop parity', 'shared-URI task identity', 'two-rank identity',
                                                   'corrupt LM target rejection', 'duplicate rejection', 'decoded errors']})
    print('self-test passed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dump_dir', type=Path, nargs='?')
    parser.add_argument('--bundle', type=Path, default=Path.home() / '.cache/neuron_competition_r2/eval_bundle')
    parser.add_argument('--out', type=Path, default=SCRATCH / 'analysis99')
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--errors', type=int, default=20)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--tasks', nargs='*', help='Labels to audit; default all tasks')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.max_tokens < 2 or args.errors < 0:
        parser.error('max-tokens must be >=2 and errors >=0')
    # Preflight avoids ensure_tokenizer's repair/download fallback, which may mutate caches.
    prepare.verify_tokenizer_cache(prepare.TOKENIZER_DIR)
    tokenizer = CachedTokenizer(prepare.ensure_tokenizer())
    if args.self_test:
        self_test(tokenizer)
    elif args.audit:
        tasks, baselines = load_tasks(args.bundle)
        if args.tasks and set(args.tasks) - {t['label'] for t in tasks}:
            parser.error('unknown --tasks labels')
        output = {}
        for task in tasks:
            if args.tasks and task['label'] not in args.tasks:
                continue
            output[task['label']] = audit_task(task, baselines[task['label']], tokenizer,
                                              load_data(args.bundle, task), args.max_tokens)
            write_json(args.out / (task['label'] + '.json'), output[task['label']])
            print(f'audited {task["label"]}: {output[task["label"]]["n"]}', flush=True)
        write_json(args.out / 'audit.json', output)
    elif args.dump_dir:
        analyze(args.dump_dir, args.bundle, tokenizer, args.out, args.max_tokens, args.errors)
    else:
        parser.error('provide dump_dir, --audit, or --self-test')


if __name__ == '__main__':
    main()
