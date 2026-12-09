"""Apply frozen probe99 rules to complete diagnostic dumps, CPU only.

uv run --offline --no-sync python analyze_probe99.py DUMP_DIR --out SCRATCH/analysis
Input may also be rank0.jsonl for the one-process CPU fixture. No server access,
model forward, threshold fitting or training output. Reject incomplete manifests.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
SCRATCH = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import prepare  # noqa: E402
import core_probe99 as driver  # noqa: E402
from core_eval import evaluator as ev  # noqa: E402
from probe99_stats import View, above, compare, equivalent, feature_summary, holm, mcnemar, supported_change  # noqa: E402

RULES_SHA = 'ea4e252dd231701d38fc54c901a07366e48b4c44500399c078ed7f450ace4038'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def validate_rules():
    path = SCRATCH / 'probe99-decision-rules.md'
    if sha(path) != RULES_SHA:
        raise ValueError('decision rules changed after predeclaration')
    prefix, marker, footer = path.read_bytes().partition(b'Payload-SHA256-before-this-footer: ')
    if not marker or hashlib.sha256(prefix).hexdigest() != footer.decode().strip():
        raise ValueError('embedded rules payload hash mismatch')


def read_inputs(path, manifest_path=None):
    root = path if path.is_dir() else path.parent
    manifest_path = manifest_path or root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    body = dict(manifest)
    claimed = body.pop('manifest_sha256')
    if driver.digest(driver.canonical(body)) != claimed:
        raise ValueError('manifest checksum mismatch')
    files = sorted(root.glob('rank*.jsonl')) if path.is_dir() else [path]
    jobs = {j['i']: j for j in manifest['jobs']}
    expected = {(j['i'], v['name']) for j in jobs.values() for v in j['variants']}
    rows, sources, fixture_flags = {}, {}, set()
    for f in files:
        sources[f.name] = sha(f)
        summary = f.with_name(f.stem + '-summary.json')
        if summary.exists():
            fixture_flags.add(bool(json.loads(summary.read_text()).get('cpu_fixture', False)))
        for line_no, line in enumerate(f.read_text().splitlines(), 1):
            r = json.loads(line)
            if type(r['manifest_i']) is not int:
                raise ValueError('manifest_i must be an integer')
            key = r['manifest_i'], r['variant']
            if key not in expected or key in rows:
                raise ValueError(f'{f}:{line_no}: duplicate/unexpected {key}')
            job = jobs[key[0]]
            v = next(x for x in job['variants'] if x['name'] == key[1])
            if any(r[k] != job[jk] for k, jk in [('task', 'task'), ('idx', 'idx'), ('probe', 'probe'), ('item_key', 'key')]):
                raise ValueError(f'{f}:{line_no}: identity mismatch')
            if r['manifest_sha256'] != claimed or r['variant_definition'] != v:
                raise ValueError('record manifest/variant mismatch')
            if len(r['spans']) != v['expected_batch'] or any(e > 1024 for e in r['ends']):
                raise ValueError('record shape mismatch')
            if any(len(r[name]) != v['expected_batch'] for name in ['starts', 'ends', 'raw_lengths', 'crop_tokens', 'cropped']):
                raise ValueError('inconsistent row metadata lengths')
            if any(e - s != n or s < 1 for s, e, n in zip(r['starts'], r['ends'], r['spans'])):
                raise ValueError('record scoring span mismatch')
            if r['gold'] is not None:
                losses = r['mean_loss']
                if len(losses) != v['expected_batch'] or not all(math.isfinite(x) for x in losses):
                    raise ValueError('invalid MC losses')
                if r['pred'] != min(range(len(losses)), key=losses.__getitem__) or r['correct'] != (r['pred'] == r['gold']):
                    raise ValueError('MC decision disagrees with minimum mean loss')
                if any(not math.isclose(a * n, b, rel_tol=3e-5, abs_tol=3e-5)
                       for a, n, b in zip(losses, r['spans'], r['sum_loss'])):
                    raise ValueError('MC sum/mean mismatch')
            else:
                if len(r['actual']) != len(r['pred']) or len(r['actual']) != r['spans'][0]:
                    raise ValueError('LM token lengths mismatch')
                if r['correct'] != (r['actual'] == r['pred']):
                    raise ValueError('LM correctness mismatch')
                if 'first_token_top10' not in r or any(len(t['ids']) != 10 or len(t['logprobs']) != 10 for t in r['first_token_top10']):
                    raise ValueError('missing LM top10')
                if 'generated_tokens' in r and len(r['pred']) != v['generation_cap']:
                    raise ValueError('generation cap mismatch')
            flattened = r['gold_nll'] if 'generated_tokens' in r else [x for a in r['gold_nll'] for x in a]
            if not all(math.isfinite(x) and x >= 0 for x in flattened):
                raise ValueError('invalid gold NLL')
            if 'generated_tokens' in r:
                if len(r['gold_nll']) != len(r['actual']):
                    raise ValueError('generation NLL length mismatch')
            elif len(r['gold_nll']) != len(r['spans']) or any(len(nll) != n for nll, n in zip(r['gold_nll'], r['spans'])):
                raise ValueError('teacher-forced NLL length mismatch')
            if r['crop_tokens'] != [max(0, n - 1024) for n in r['raw_lengths']] or r['cropped'] != [n > 1024 for n in r['raw_lengths']]:
                raise ValueError('crop metadata mismatch')
            rows[key] = r
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f'incomplete dump: {len(missing)} missing records; first={sorted(missing)[:5]}')
    if len(fixture_flags) > 1:
        raise ValueError('mixed fixture and actual model records')
    return manifest, jobs, rows, sources, fixture_flags == {True}


def cluster(label, item):
    if label == 'boolq':
        text = item['query'].split('\nQuestion:', 1)[0]
    elif label in {'squad', 'coqa'}:
        text = driver.story_parts(label, item['context'])[1]
    elif label == 'agi_eval_lsat_ar':
        text = item['query'].split('\nQ:', 1)[0]
    elif label == 'bigbench_language_identification':
        marks = list(driver.OPTION.finditer(item['query']))
        j = item['gold']
        end = marks[j + 1].start() if j < 3 else item['query'].find('\nAnswer:', marks[j].end())
        text = item['query'][marks[j].end():end if end >= 0 else None].strip()
    else:
        text = item.get('query', item.get('context'))
    return hashlib.sha256(text.encode()).hexdigest()


def visible_boolq(bundle, tokenizer, job, variant, record):
    item, demos, _ = driver.build_structures(bundle, job, variant)
    delim = bundle.meta('boolq')['continuation_delimiter']
    prompts = ev.render_prompts_mc(item, delim, demos)
    gold = item['gold']
    raw = tokenizer.encode(prompts[gold], prepend=tokenizer.get_bos_token_id())
    crop = max(0, len(raw) - 1024)
    cutoff = sum(len(tokenizer.enc.decode_single_token_bytes(t)) for t in raw[:crop])
    bos_bytes = len(tokenizer.enc.decode_single_token_bytes(tokenizer.get_bos_token_id()))
    labels = []
    partial = 0
    for i, d in enumerate(demos):
        before = ev.render_context_mc(d, delim, demos[:i])
        answer = d['choices'][d['gold']]
        if not prompts[gold].startswith(before + answer):
            raise ValueError('cannot locate demonstration answer in unchanged renderer')
        start = bos_bytes + len(before.encode())
        end = start + len(answer.encode())
        if cutoff <= start:
            labels.append(d['gold'])
        elif cutoff < end:
            partial += 1
    return {'fully_visible_demo_labels': labels, 'partial_demo_answers': partial,
            'visible_no': labels.count(0), 'visible_yes': labels.count(1),
            'pred': record['pred'], 'gold': record['gold']}


def variant_summary(view):
    one = np.ones((1, len(view.records)))
    result = {'n': len(view.records), 'metrics': {k: v[0] for k, v in view.metrics(one, detailed=True).items()}}
    if view.mc:
        result['gold_counts'] = dict(Counter(view.gold.tolist()))
        result['pred_counts'] = dict(Counter(view.pred.tolist()))
        result['recall'] = {j: float(np.mean(view.correct[view.gold == j])) for j in range(view.k)}
    return result


def ci_property(stat, point, lower=None, upper=None):
    return (stat.get('estimate') is not None and (point is None or stat['estimate'] >= point)
            and stat.get('ci95') is not None and (lower is None or stat['ci95'][0] > lower)
            and (upper is None or stat['ci95'][1] < upper))


def analyze(args):
    validate_rules()
    manifest, jobs, rows, source_hashes, fixture = read_inputs(args.input, args.manifest)
    bundle = driver.Bundle(args.bundle)
    if bundle.hashes != manifest['bundle_hashes']:
        raise ValueError('bundle differs from frozen manifest')
    prepare.verify_tokenizer_cache(prepare.TOKENIZER_DIR)
    tokenizer = prepare.ensure_tokenizer()
    if sha(prepare.TOKENIZER_DIR / 'tokenizer.pkl') != manifest['tokenizer_pickle_sha256']:
        raise ValueError('tokenizer differs from manifest')
    for (i, name), r in rows.items():
        j = jobs[i]
        v = next(x for x in j['variants'] if x['name'] == name)
        item, demos, demo_ids = driver.build_structures(bundle, j, v)
        if r['gold'] != item.get('gold') or r['demo_indices'] != demo_ids or r['demo_gold'] != [d.get('gold') for d in demos]:
            raise ValueError('record gold or demonstrations disagree with frozen source structures')
        if not fixture and (r['spans'] != v['expected_spans'] or r['raw_lengths'] != v['expected_raw_lengths'] or
                            r['prompt_token_sha256'] != v['expected_prompt_token_sha256']):
            raise ValueError('record tokens/spans disagree with frozen manifest')
    cohorts = defaultdict(list)
    for j in jobs.values():
        cohorts[j['probe'], j['task']].append(j)
    result = {'warning': 'EVALUATION ONLY. Never train from these files or derivatives.',
              'rules_sha256': RULES_SHA, 'manifest_sha256': manifest['manifest_sha256'],
              'input_sha256': source_hashes, 'complete': True, 'records': len(rows),
              'cpu_fixture': fixture, 'bootstrap_replicates': args.bootstrap_reps,
              'cohorts': {}, 'contrasts': [], 'mechanism_tests': {}, 'protocol_issues': []}
    cached_views = {}
    for (probe, label), cohort in sorted(cohorts.items()):
        cohort.sort(key=lambda j: j['idx'])
        groups = [cluster(label, bundle.data[label][j['idx']]) for j in cohort]
        names = [v['name'] for v in cohort[0]['variants']]
        records = {name: [rows[j['i'], name] for j in cohort] for name in names}
        views = {name: View(rs, tokenizer, fixture) for name, rs in records.items()}
        cached_views[probe, label] = (cohort, groups, records, views)
        key = f'p{probe}:{label}'
        result['cohorts'][key] = {name: variant_summary(v) for name, v in views.items()}
        baseline = names[0]
        comparisons = names[1:]
        if probe == 4:
            comparisons = ['greedy_gold_length']
        for name in comparisons:
            extra = None
            if views[baseline].mc:
                extra = {'flip_rate': (views[name].pred != views[baseline].pred).astype(float)}
            if probe == 3:
                shift = records[name][0]['variant_definition']['shift']
                extra.update(literal_agreement=(views[name].pred == views[baseline].pred).astype(float),
                             semantic_agreement=((views[name].pred - shift) % 4 == views[baseline].pred).astype(float))
            c = compare(views[baseline], views[name], groups, label, name, args.bootstrap_reps, extra)
            c.update(probe=probe, baseline=baseline, variant=name)
            if probe == 4:
                c['note'] = 'Greedy versus teacher-forced exact is a protocol invariant, not a treatment gain.'
            result['contrasts'].append(c)
        if probe == 1:
            f = {n: v.correct for n, v in views.items()}
            interaction = f['target_upper_demos_upper'] - f['target_upper_demos_lower'] - f['target_lower_demos_upper'] + f['target_lower_demos_lower']
            result['mechanism_tests'][key] = feature_summary({'accuracy_interaction': interaction}, groups, label,
                                                           'case_interaction', args.bootstrap_reps)
        if probe in {1, 2}:
            visibility = {}
            for name in names:
                buckets = defaultdict(list)
                for job, r in zip(cohort, records[name]):
                    definition = next(v for v in job['variants'] if v['name'] == name)
                    visible = visible_boolq(bundle, tokenizer, job, definition, r)
                    buckets[visible['visible_no']].append(visible)
                visibility[name] = {n: {'n': len(xs), 'p_pred_no': float(np.mean([x['pred'] == 0 for x in xs])),
                                        'p_gold_no': float(np.mean([x['gold'] == 0 for x in xs])),
                                        'mean_visible_yes': float(np.mean([x['visible_yes'] for x in xs])),
                                        'partial_demo_answers': sum(x['partial_demo_answers'] for x in xs)} for n, xs in buckets.items()}
            result['cohorts'][key]['visible_demo_conditionals'] = visibility
        if probe == 3:
            literal, semantic = [], []
            for shift in [1, 2, 3]:
                v = views[f'rotate_{shift}_all']
                literal.append(v.pred == views[baseline].pred)
                semantic.append((v.pred - shift) % 4 == views[baseline].pred)
            result['mechanism_tests'][key] = feature_summary(
                {'mean_literal_agreement': np.mean(literal, axis=0),
                 'mean_semantic_agreement': np.mean(semantic, axis=0)}, groups, label,
                'joint_rotation_agreement', args.bootstrap_reps)
        if probe == 4:
            original, greedy = records[baseline], records['greedy_gold_length']
            for x, y in zip(original, greedy):
                if x['actual'] != y['actual'] or x['pred'][0] != y['pred'][0] or x['correct'] != y['correct']:
                    result['protocol_issues'].append({'item_key': x['item_key'], 'issue': 'greedy/teacher-forced invariant mismatch'})
            eligible = [i for i, r in enumerate(records['teacher_forced_first_letter_case']) if r['answer_case_changed']]
            if eligible:
                g = [groups[i] for i in eligible]
                a = View([original[i] for i in eligible], tokenizer, fixture)
                b = View([records['teacher_forced_first_letter_case'][i] for i in eligible], tokenizer, fixture)
                c = compare(a, b, g, label, 'teacher_forced_first_letter_case', args.bootstrap_reps)
                c.update(probe=probe, baseline=baseline, variant='teacher_forced_first_letter_case',
                         note='Different answer strings, not an official accuracy gain.', coverage_n=len(eligible))
                result['contrasts'].append(c)
            mt = {'case_changeable_n': len(eligible), 'n': len(cohort)}
            if not fixture:
                normalized = views['greedy_gold_length'].features['normalized_exact']
                exact = views['greedy_gold_length'].correct
                mt['normalization_recovery'] = feature_summary({'recovery': normalized - exact}, groups, label,
                                                               'generation_normalization_recovery', args.bootstrap_reps)
                mt['normalization_mcnemar'] = mcnemar(exact, normalized)
                mt['teacher_concat_vs_greedy_normalized_disagreement'] = float(np.mean(
                    views[baseline].features['normalized_exact'] != normalized))
            else:
                mt['normalization_note'] = 'Suppressed: compact CPU fixture token IDs do not decode as original text.'
            result['mechanism_tests'][key] = mt
        if probe == 5:
            result['mechanism_tests'][key] = {'donor_story_token_delta_counts': dict(Counter(
                j['donor']['story_token_delta'] for j in cohort)),
                'max_record_crop_tokens_by_variant': {name: max(max(r['crop_tokens']) for r in rs) for name, rs in records.items()}}
        print(f'analyzed {key}: {len(cohort)} items, {len(names)} variants', flush=True)
    # Accuracy contrast families. P4 uses actual greedy normalization recovery,
    # not correctness against a different case-variant target.
    for probe in [1, 2, 3, 5]:
        cs = [c for c in result['contrasts'] if c['probe'] == probe]
        for c, adjusted in zip(cs, holm([c['mcnemar']['p_exact'] for c in cs])):
            c['mcnemar']['holm_p'] = adjusted
    p4 = [m for key, m in result['mechanism_tests'].items() if key.startswith('p4:') and 'normalization_mcnemar' in m]
    for m, adjusted in zip(p4, holm([m['normalization_mcnemar']['p_exact'] for m in p4])):
        m['normalization_mcnemar']['holm_p'] = adjusted
    result['decisions'] = classify(result)
    if fixture or args.bootstrap_reps != 5000 or result['protocol_issues']:
        result['decision_status'] = 'WITHHELD_CPU_FIXTURE' if fixture else 'WITHHELD_PROTOCOL_OR_NONDECLARED_BOOTSTRAP'
        result['decisions'] = {'scientific_conclusions': 'withheld', 'reason': result['decision_status'],
                               'training_action': 'No training authorization or scientific promotion from this analysis.'}
    else:
        result['decision_status'] = 'COMPLETE_PREDECLARED_ANALYSIS'
    output = args.out.resolve()
    if not output.is_relative_to(SCRATCH):
        raise ValueError('outputs must remain under SCRATCH')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'summary.json').open('x') as handle:
        json.dump(clean(result), handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    return result


def classify(result):
    findings = []
    for c in result['contrasts']:
        probe = c['probe']
        metrics = c['metrics']
        acc, auc = metrics['accuracy'], metrics.get('auc_ratio')
        binary_gate = supported_change(acc, .03) and c['mcnemar'].get('holm_p', 1) < .05
        item = {'probe': probe, 'task': c['task'], 'variant': c['variant']}
        if probe == 1:
            case = binary_gate or supported_change(metrics['pred_1'], .10)
            item.update(case_sensitive=case, primarily_preference=bool(case and equivalent(auc, .03)),
                        ranking_changed=supported_change(auc, .03),
                        native_case_preserving_decision_candidate_up=bool(case and (
                            above(metrics['macro_recall'], .03) or above(auc, .03))))
        elif probe == 2:
            flip = c['paired_properties']['flip_rate']
            strong = (c['variant'] in {'swapped_demo_labels', 'reverse10'} and ci_property(flip, .15, .10)) or supported_change(metrics['pred_1'], .10)
            # All differences are variant minus baseline; benefit of ORIGINAL
            # over swapped labels therefore has a negative sign here.
            semantic = c['variant'] == 'swapped_demo_labels' and auc['estimate'] is not None and auc['estimate'] <= -.03 and auc['ci95'][1] < 0 and acc['estimate'] <= -.03 and binary_gate
            item.update(strong_demo_dependence=bool(strong),
                        mainly_preference=bool(strong and equivalent(auc, .03)),
                        correct_demo_semantic_benefit=bool(semantic),
                        native_parallel_decision_candidate_up=bool(c['variant'] == 'balanced10' and
                            above(metrics['macro_recall'], .03) and not (auc['estimate'] is not None and auc['estimate'] <= -.03 and auc['ci95'][1] < 0)),
                        original_fewshot_hurts=bool(c['variant'] == 'zero' and above(acc, .03) and binary_gate))
        elif probe == 5:
            nll = metrics['mean_nll']
            impairment = -acc['estimate']
            item.update(strong_evidence_use=bool(above(nll, .20) and impairment >= .05 and acc['ci95'][1] < 0 and c['mcnemar'].get('holm_p', 1) < .05),
                        subthreshold_evidence_signal=above(nll, .10),
                        negligible_measured_evidence_effect=bool(equivalent(nll, .10) and equivalent(acc, .03)))
        elif probe == 4:
            if c['variant'] == 'teacher_forced_first_letter_case':
                total = metrics['total_nll']
                item['case_variant_preferred'] = bool(total['estimate'] is not None and total['estimate'] <= -.10 and total['ci95'][1] < 0)
            else:
                item['interpretation'] = 'Protocol invariant, not a learning or accuracy gain.'
        else:
            continue
        findings.append(item)
    for key, m in result['mechanism_tests'].items():
        if key.startswith('p3:'):
            lit, sem = m['metrics']['mean_literal_agreement'], m['metrics']['mean_semantic_agreement']
            task = key.split(':', 1)[1]
            rotations = [c for c in result['contrasts'] if c['probe'] == 3 and c['task'] == task and c['variant'] != 'rotate_1_test_only']
            findings.append({'probe': 3, 'task': task,
                             'strong_letter_attachment': bool(ci_property(lit, .70, .60) and sem['estimate'] <= .50 and sem['ci95'][1] < .60),
                             'semantic_robustness': bool(ci_property(sem, .80, .70) and all(equivalent(c['metrics']['accuracy'], .05) for c in rotations))})
        elif key.startswith('p4:') and 'normalization_recovery' in m:
            recovery = m['normalization_recovery']['metrics']['recovery']
            findings.append({'probe': 4, 'task': key.split(':', 1)[1],
                             'actual_generated_format_opportunity': bool(above(recovery, .03) and m['normalization_mcnemar']['holm_p'] < .05)})
    return {'mechanism_gates': findings,
            'training_action': 'Review convergent mechanisms and permitted-source supply; no automatic run. Interpret ranking using the frozen rules, including negative/inconclusive outcomes.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--bundle', type=Path, default=Path.home() / '.cache/neuron_competition_r2/eval_bundle')
    parser.add_argument('--bootstrap-reps', type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error('at least100 bootstrap replicates required')
    result = analyze(args)
    print(json.dumps({'records': result['records'], 'decision_status': result['decision_status'],
                      'rules_sha256': RULES_SHA, 'protocol_issues': len(result['protocol_issues'])}))


if __name__ == '__main__':
    main()
