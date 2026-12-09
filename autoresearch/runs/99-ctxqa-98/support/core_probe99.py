"""Frozen, EVALUATION-ONLY run99 probes. Never feed outputs/derivatives to training.

Freeze locally, then copy this file AND the manifest to the server:
  uv run --offline --no-sync python core_probe99.py --freeze-manifest \
      --bundle-dir BUNDLE --out-manifest SCRATCH/core_probe99_manifest.json
  uv run --offline --no-sync python core_probe99.py --cpu-test \
      --manifest SCRATCH/core_probe99_manifest.json --test-out SCRATCH/probe99-cpu

Server launch (by the authorized device owner; preserve the usual runtime/env):
  export CORE_PROBE_MANIFEST=/path/to/core_probe99_manifest.json
  export CORE_DUMP_DIR=/path/to/a/NEW/analysis/probe-directory
  # Add the directory holding core_probe99.py to the usual PYTHONPATH.
  torchrun --standalone --nproc_per_node=64 -m core_probe99 \
      --inference-py RUN99/inference.py --checkpoint RUN99/out/.../final.pt \
      --bundle-dir BUNDLE --out "$CORE_DUMP_DIR/DIAGNOSTIC_NOT_CORE.json"

Only score.score_core is replaced. score.main still owns model loading, warmup,
both behavioral gates, state snapshots, deadlines and teardown. NO official task
loop runs. The returned core_metric is a diagnostic STRING, never a numeric score.
The wrapper rejects an output named core.json and refuses existing rank outputs.

No new device arithmetic is added: fixed Bx1024 forward/CE and batch-1 no-loss
forwards are already warmed by the trusted scorer. Top10/logprobs/greedy selection run on CPU after a full
fixed-shape logits copy. This costs substantial D2H traffic (manifest accounts
bytes); it avoids variable-position slices/topk/log_softmax on Neuron. Generation
uses exactly gold-span-length batch-1 no-loss forwards, including the first token.
Only one leader worker per rank is supported, matching run99's 64 replicas.

CPU test uses real prompt rendering, a length-preserving 64-token fixture codec
and a deterministic random-logit causal model; it is NOT a native compiler test.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd()))  # Run from the repository, like the scorer.
import torch  # noqa: E402
from core_eval import evaluator as ev, score  # noqa: E402
import prepare  # noqa: E402

VERSION = 'core-probe99-v1'
SENTINEL = 'DIAGNOSTIC_ONLY_NOT_A_CORE_SCORE'
LABELS = ('boolq', 'commonsense_qa', 'agi_eval_lsat_ar',
          'bigbench_language_identification', 'squad', 'coqa', 'jeopardy')
LETTERS = ['A', 'B', 'C', 'D']
OPTION = re.compile(r'(?m)^[ \t]*([A-D])([.)]+)[ \t]*')
FIXED_LENGTH = 1024


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


class TokenizerCache:
    """Cache exact encodings without changing tokenizer semantics."""

    def __init__(self, base, compact=False):
        self.base = base
        self.compact = compact

    @lru_cache(maxsize=2048)
    def _encode(self, text):
        return tuple(self.base.encode(text))

    def encode(self, text, prepend=None, num_threads=1):
        if isinstance(text, str):
            row = list(self._encode(text))
            if prepend is not None:
                row.insert(0, prepend)
            return [t % 64 for t in row] if self.compact else row
        return [self.encode(t, prepend=prepend) for t in text]

    __call__ = encode

    def decode(self, tokens):
        return self.base.decode(tokens)

    def get_bos_token_id(self):
        token = self.base.get_bos_token_id()
        return token % 64 if self.compact else token

    def get_vocab_size(self):
        return 64 if self.compact else self.base.get_vocab_size()


class Bundle:
    """Load the same complete, seed1337-shuffled task records as score_core."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        tasks, _ = score.load_tasks(self.root)
        self.tasks = {t['label']: t for t in tasks}
        self.data = {}
        self.hashes = {name: file_sha(self.root / name)
                       for name in ['core.yaml', 'eval_meta_data.csv']}
        for label in LABELS:
            task = self.tasks[label]
            uri = task['dataset_uri']
            path = self.root / 'eval_data' / uri
            try:
                records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            except Exception as exc:
                raise RuntimeError(f'cannot load {label} from {path}') from exc
            random.Random(1337).shuffle(records)
            self.data[label] = records
            self.hashes['eval_data/' + uri] = file_sha(path)

    def meta(self, label, shots=None):
        t = self.tasks[label]
        return {'task_type': t['icl_task_type'], 'dataset_uri': t['dataset_uri'],
                'num_fewshot': t['num_fewshot'][0] if shots is None else shots,
                'continuation_delimiter': t.get('continuation_delimiter', ' ')}

    def select(self, label, n):
        return sorted(range(len(self.data[label])), key=lambda i: digest(f'{label}:{i}'))[:n]

    def demos(self, label, idx):
        n = self.tasks[label]['num_fewshot'][0]
        return random.Random(1234 + idx).sample(
            [j for j in range(len(self.data[label])) if j != idx], n)


def permute_item(item, shift):
    """Rotate semantic alternatives; letter tokens stay A/B/C/D at fixed slots."""
    if item['choices'] != LETTERS:
        raise ValueError('letter permutation requires exactly A/B/C/D choice tokens')
    query = item['query']
    marks = list(OPTION.finditer(query))
    if [m.group(1) for m in marks] != LETTERS:
        raise ValueError(f'cannot parse four option markers: {query[:100]!r}')
    answer_pos = query.find('\nAnswer:', marks[-1].end())
    end = len(query) if answer_pos < 0 else answer_pos
    bodies = [query[m.end():marks[j + 1].start() if j < 3 else end]
              for j, m in enumerate(marks)]
    # Keep the separators at their positions, rather than moving a last-option
    # body without a trailing newline into the middle of the option list.
    alternatives = [b.rstrip('\n') for b in bodies]
    separators = [b[len(b.rstrip('\n')):] for b in bodies]
    new_order = [(j - shift) % 4 for j in range(4)]
    new_query = query[:marks[0].start()] + ''.join(
        query[m.start():m.end()] + alternatives[new_order[j]] + separators[j]
        for j, m in enumerate(marks)) + query[end:]
    result = {**item, 'query': new_query, 'choices': list(LETTERS),
              'gold': (item['gold'] + shift) % 4}
    assert alternatives[new_order[result['gold']]] == alternatives[item['gold']]
    return result


def story_parts(label, context):
    """Return exact source-character boundaries; never alter the question tail."""
    if label == 'squad':
        if not context.startswith('Context: '):
            raise ValueError('unexpected SQuAD context header')
        start = len('Context: ')
        end = context.index('\nQuestion:', start)
        return context[:start], context[start:end], context[end:]
    start = context.index('Story: ') + len('Story: ')
    ends = [p for marker in ['\nQuestion:', '\nFinal question:', '\n\nFinal question:']
            if (p := context.find(marker, start)) >= 0]
    if not ends or '\nFinal question:' not in context:
        raise ValueError('unexpected CoQA story/history/final-question structure')
    end = min(ends)
    return context[:start], context[start:end], context[end:]


def first_case_variant(text):
    for i, char in enumerate(text):
        if char.lower() != char.upper():
            return text[:i] + char.swapcase() + text[i + 1:]
    return text


def build_structures(bundle, job, variant):
    label, idx = job['task'], job['idx']
    original = bundle.data[label][idx]
    item = copy.deepcopy(original)
    demo_ids = list(job['demo_indices'])
    if variant['kind'] == 'zero':
        demo_ids = []
    elif variant['kind'] == 'reverse':
        demo_ids.reverse()
    elif variant['kind'] == 'balanced':
        demo_ids = list(job['balanced_demo_indices'])
    demos = [copy.deepcopy(bundle.data[label][j]) for j in demo_ids]
    kind = variant['kind']
    if kind == 'case':
        if variant['target_upper']:
            item['choices'] = [s.capitalize() for s in item['choices']]
        if variant['demos_upper']:
            for d in demos:
                d['choices'] = [s.capitalize() for s in d['choices']]
    elif kind == 'swapped':
        for d in demos:
            d['gold'] = 1 - d['gold']
    elif kind == 'rotate':
        item = permute_item(item, variant['shift'])
        if not variant.get('test_only'):
            demos = [permute_item(d, variant['shift']) for d in demos]
        assert item['gold'] == (original['gold'] + variant['shift']) % 4
        assert permute_item(item, -variant['shift']) == original
        if not variant.get('test_only'):
            for d, source in zip(demos, demo_ids):
                assert permute_item(d, -variant['shift']) == bundle.data[label][source]
    elif kind == 'answer_case':
        item['continuation'] = first_case_variant(item['continuation'])
    elif kind in {'remove_story', 'replace_story', 'remove_history'}:
        before, story, after = story_parts(label, item['context'])
        if kind == 'remove_story':
            item['context'] = before + after
        elif kind == 'replace_story':
            donor = job['donor']
            _, donor_story, _ = story_parts(label, bundle.data[label][donor['idx']]['context'])
            replacement = donor_story[:donor['end_char']]
            assert len(replacement) == donor['end_char'] and replacement != story
            item['context'] = before + replacement + after
        else:
            assert label == 'coqa'
            final = item['context'].rfind('\nFinal question:')
            item['context'] = before + story + item['context'][final:]
        # Final current question and Answer: suffix remain exactly identical.
        if label == 'squad':
            assert item['context'].endswith(original['context'][original['context'].index('\nQuestion:'):])
        else:
            assert item['context'].endswith(original['context'][original['context'].rfind('\nFinal question:'):])
        assert item['continuation'] == original['continuation']
    return item, demos, demo_ids


def prepared(bundle, tokenizer, job, variant):
    """Use prepare_example untouched, arranging explicit demos into its sampler."""
    item, demos, demo_ids = build_structures(bundle, job, variant)
    n = len(demos)
    data = [item] + [None] * n
    sampled = random.Random(1234).sample(list(range(1, n + 1)), n)
    for slot, demo in zip(sampled, demos):
        data[slot] = demo
    meta = bundle.meta(job['task'], n)
    raw, starts, ends, gold = ev.prepare_example(0, tokenizer, data, meta, None)
    tokens, cut_starts, cut_ends, cut_gold = ev.prepare_example(
        0, tokenizer, data, meta, FIXED_LENGTH)
    assert gold == cut_gold
    if any(s < 1 or s >= e for s, e in zip(cut_starts, cut_ends)):
        raise ValueError(f'unsupported answer span for {job["key"]}:{variant["name"]}')
    if any(len(t) > FIXED_LENGTH for t in tokens):
        raise AssertionError('prepared sequence exceeds fixed length')
    info = {'demo_indices': demo_ids, 'demo_gold': [d.get('gold') for d in demos],
            'raw_lengths': [len(t) for t in raw], 'starts': cut_starts, 'ends': cut_ends,
            'spans': [e - s for s, e in zip(cut_starts, cut_ends)],
            'crop_tokens': [max(0, len(t) - FIXED_LENGTH) for t in raw],
            'cropped': [len(t) > FIXED_LENGTH for t in raw], 'gold': gold,
            'prompt_token_sha256': digest(canonical(tokens)),
            'answer_case_changed': item.get('continuation') != bundle.data[job['task']][job['idx']].get('continuation')}
    return tokens, info


def donor_catalog(bundle, tokenizer, label):
    out = []
    for idx, item in enumerate(bundle.data[label]):
        _, story, _ = story_parts(label, item['context'])
        out.append((idx, story, len(tokenizer.encode(story)), set(re.findall(r'\w+', story.casefold()))))
    return out


def choose_donor(bundle, tokenizer, label, idx, catalog):
    source = bundle.data[label][idx]
    _, story, _ = story_parts(label, source['context'])
    target_len = len(tokenizer.encode(story))
    words = set(re.findall(r'\w+', story.casefold()))
    answer = source['continuation'].strip().casefold()
    answer_pattern = re.compile(r'(?<!\w)' + re.escape(answer) + r'(?!\w)')
    candidates = sorted((r for r in catalog if r[0] != idx and r[2] >= target_len - 8),
                        key=lambda r: (abs(r[2] - target_len), digest(f'{label}:{r[0]}')))
    for donor_idx, text, token_len, donor_words in candidates:
        if text.casefold() == story.casefold() or answer_pattern.search(text.casefold()):
            continue
        jac = len(words & donor_words) / max(1, len(words | donor_words))
        if jac > .2:
            continue
        # Copy an exact CHARACTER prefix of donor text, never a decoded broken
        # UTF-8 token prefix. Prefer a word boundary and record the mismatch.
        # A unique longest story may have no
        # equally long donor; permit at most 8 tokens shorter. Full assembled
        # prompt crop is separate and recorded for every variant.
        if token_len <= target_len:
            end = len(text)
        else:
            low, high = 0, len(text)
            while low < high:
                mid = (low + high + 1) // 2
                if len(tokenizer.encode(text[:mid])) <= target_len:
                    low = mid
                else:
                    high = mid - 1
            end = low
            boundary = max(text.rfind(' ', 0, end), text.rfind('\n', 0, end))
            if boundary > 0 and target_len - len(tokenizer.encode(text[:boundary])) <= 4:
                end = boundary
        used = len(tokenizer.encode(text[:end]))
        if not 0 <= target_len - used <= 8:
            continue
        return {'idx': donor_idx, 'end_char': end, 'original_story_tokens': target_len,
                'donor_full_tokens': token_len, 'replacement_tokens': used,
                'story_token_delta': used - target_len, 'word_jaccard': jac,
                'gold_answer_absent_word_bounded_casefold': True}
    raise ValueError(f'no valid unrelated length-matched donor for {label}:{idx}')


def make_manifest(bundle, tokenizer):
    jobs, subsets = [], {}

    def add(probe, label, count, variants, selected=None):
        ids = bundle.select(label, count) if selected is None else selected
        if len(ids) != count:
            raise ValueError(f'insufficient records for {label}')
        subsets[f'p{probe}:{label}'] = ids
        for idx in ids:
            jobs.append({'i': len(jobs), 'probe': probe, 'task': label, 'idx': idx,
                         'key': f'p{probe}:{label}:{idx}', 'demo_indices': bundle.demos(label, idx),
                         'variants': copy.deepcopy(variants)})

    add(1, 'boolq', 512, [{'name': f'target_{t}_demos_{d}', 'kind': 'case',
                         'target_upper': t == 'upper', 'demos_upper': d == 'upper'}
                        for t in ['lower', 'upper'] for d in ['lower', 'upper']])
    add(2, 'boolq', 512, [{'name': name, 'kind': kind} for name, kind in
                        [('original10', 'original'), ('zero', 'zero'), ('reverse10', 'reverse'),
                         ('balanced10', 'balanced'), ('swapped_demo_labels', 'swapped')]])
    for label, count in [('agi_eval_lsat_ar', 230), ('commonsense_qa', 256),
                         ('bigbench_language_identification', 512)]:
        add(3, label, count, [{'name': f'rotate_{s}_all', 'kind': 'rotate', 'shift': s}
                             for s in range(4)] + [{'name': 'rotate_1_test_only', 'kind': 'rotate',
                                                   'shift': 1, 'test_only': True}])
    for label in ['squad', 'coqa', 'jeopardy']:
        add(4, label, 80, [{'name': 'teacher_forced_original', 'kind': 'original'},
                          {'name': 'teacher_forced_first_letter_case', 'kind': 'answer_case'},
                          {'name': 'greedy_gold_length', 'kind': 'greedy'}])
    catalogs = {label: donor_catalog(bundle, tokenizer, label) for label in ['squad', 'coqa']}
    donor_cache, excluded = {}, {}
    for label in ['squad', 'coqa']:
        variants = [{'name': n, 'kind': k} for n, k in
                    [('original', 'original'), ('remove_story', 'remove_story'),
                     ('unrelated_story', 'replace_story')]]
        if label == 'coqa':
            variants.append({'name': 'remove_history', 'kind': 'remove_history'})
        # Eligibility is structural, fixed before outcomes: every selected item
        # must have a genuinely different, length-matched same-task story.
        eligible = []
        excluded[label] = []
        for idx in bundle.select(label, len(bundle.data[label])):
            try:
                donor_cache[label, idx] = choose_donor(bundle, tokenizer, label, idx, catalogs[label])
            except ValueError:
                excluded[label].append(idx)
                continue
            eligible.append(idx)
            if len(eligible) == 256:
                break
        add(5, label, 256, variants, eligible)
    counts = Counter()
    for job in jobs:
        label, idx = job['task'], job['idx']
        if job['probe'] == 2:
            per_class = {c: [j for j, d in enumerate(bundle.data[label]) if j != idx and d['gold'] == c]
                         for c in [0, 1]}
            rng = random.Random(int(digest(f'balanced:{label}:{idx}')[:16], 16))
            ids = rng.sample(per_class[0], 5) + rng.sample(per_class[1], 5)
            rng.shuffle(ids)
            job['balanced_demo_indices'] = ids
        if job['probe'] == 5:
            job['donor'] = donor_cache[label, idx]
        for variant in job['variants']:
            tokens, info = prepared(bundle, tokenizer, job, variant)
            if variant['kind'] == 'greedy':
                assert len(tokens) == 1
                variant['generation_cap'] = info['spans'][0]
                calls = variant['generation_cap']
                rows = calls
            else:
                calls, rows = 1, len(tokens)
            variant['expected_batch'] = len(tokens)
            variant['expected_spans'] = info['spans']
            variant['expected_raw_lengths'] = info['raw_lengths']
            variant['expected_prompt_token_sha256'] = info['prompt_token_sha256']
            counts[f'p{job["probe"]}:{label}:{variant["name"]}'] += 1
            variant['forward_calls'] = calls
            variant['forward_rows'] = rows
            # Validate exact original prompt identity, including fewshot order.
            is_original = variant['kind'] in {'original', 'greedy'} or (
                variant['kind'] == 'rotate' and variant['shift'] == 0) or (
                variant['kind'] == 'case' and not variant['target_upper'] and not variant['demos_upper'])
            if is_original:
                expected = ev.prepare_example(idx, tokenizer, bundle.data[label], bundle.meta(label), FIXED_LENGTH)
                assert tokens == expected[0] and info['starts'] == expected[1] and info['ends'] == expected[2]
        if job['i'] % 256 == 0:
            print(f'freeze validated {job["i"]}/{len(jobs)} items', flush=True)
    manifest = {'version': VERSION, 'warning': 'EVALUATION ONLY. NOT TRAINING DATA OR AN OFFICIAL CORE RESULT.',
                'selection': 'First N idx sorted by SHA256(UTF8(task_label + ":" + decimal_idx)); probe5 additionally requires a valid story donor, skipping structurally ineligible idx before outcomes. No model outcomes used.',
                'probe5_structurally_excluded_indices': excluded,
                'generation_selection_change': '80 hash-selected items per LM task; NOT outcome-stratified failures.',
                'bundle_hashes': bundle.hashes, 'script_sha256': file_sha(__file__),
                'tokenizer_pickle_sha256': file_sha(prepare.TOKENIZER_DIR / 'tokenizer.pkl'),
                'max_tokens': FIXED_LENGTH, 'subsets': subsets, 'variant_record_counts': dict(counts),
                'story_replacement_rule': 'Other same-task item, different story, no original gold answer (word-bounded casefold), word-Jaccard<=0.2; choose nearest token length (at least original-8), ties SHA256(task:idx); exact raw character prefix within 0..8 tokens shorter. Preserve original question/answer tail.',
                'jobs': jobs}
    manifest['cost'] = estimate(manifest)
    manifest['manifest_sha256'] = digest(canonical(manifest))
    return manifest


def estimate(manifest):
    shapes = Counter()
    per_rank = [Counter() for _ in range(64)]
    copied_rows = 0
    gen_calls = 0
    for job in manifest['jobs']:
        for v in job['variants']:
            batch = v['expected_batch']
            calls = v['forward_calls']
            shapes[f'B{batch}_T1024_' + ('no_loss' if v['kind'] == 'greedy' else 'loss')] += calls
            pr = per_rank[job['i'] % 64]
            pr['forwards'] += calls
            pr['rows'] += v['forward_rows']
            if v['kind'] == 'greedy':
                gen_calls += calls
                pr['generation_forwards'] += calls
                copied_rows += calls
                pr['copied_rows'] += calls
            else:
                copied_rows += batch
                pr['copied_rows'] += batch
    bytes_per_row = FIXED_LENGTH * prepare.TOKENIZER_VOCAB_SIZE * 4
    return {'forward_calls_by_shape': dict(shapes), 'total_forward_calls': sum(shapes.values()),
            'generation_forward_calls': gen_calls, 'total_forward_rows': sum(p['rows'] for p in per_rank),
            'planned_records': sum(len(j['variants']) for j in manifest['jobs']), 'manifest_items': len(manifest['jobs']),
            'full_logits_cpu_copy_bytes': copied_rows * bytes_per_row,
            'per_rank_64': [dict(p) for p in per_rank],
            'max_rank_forward_calls': max(p['forwards'] for p in per_rank),
            'max_rank_forward_rows': max(p['rows'] for p in per_rank),
            'max_rank_logits_copy_bytes': max(p['copied_rows'] for p in per_rank) * bytes_per_row,
            'seconds_at_0.55_per_row_max_rank': .55 * max(p['rows'] for p in per_rank),
            'timing_note': '0.55s is a conservative per-ROW planning rate; full dump timing suggests it is per example forward, not per row. D2H/top10 overhead and model load/state checks are not measured by this estimate.'}


def load_manifest(path, bundle):
    manifest = json.loads(Path(path).read_text())
    claimed = manifest.pop('manifest_sha256')
    if claimed != digest(canonical(manifest)):
        raise ValueError('manifest content hash mismatch')
    manifest['manifest_sha256'] = claimed
    if manifest['version'] != VERSION or manifest['bundle_hashes'] != bundle.hashes:
        raise ValueError('manifest version or bundle hashes mismatch')
    if manifest['script_sha256'] != file_sha(__file__):
        raise ValueError('driver differs from frozen source; refreeze explicitly')
    if manifest['tokenizer_pickle_sha256'] != file_sha(prepare.TOKENIZER_DIR / 'tokenizer.pkl'):
        raise ValueError('tokenizer differs from frozen manifest')
    return manifest


def cpu_top10(logits):
    if logits.device.type != 'cpu':
        raise AssertionError('top10 must run on CPU')
    values, ids = torch.log_softmax(logits.float(), dim=-1).topk(10)
    return {'ids': ids.tolist(), 'logprobs': values.tolist()}


def invoke(model, tokenizer, device, tokens, need_losses, deadline, counters):
    ev._check_deadline(deadline)
    batch = len(tokens)
    if batch not in {1, 2, 4} or any(len(t) > FIXED_LENGTH for t in tokens):
        raise ValueError('probe requested an unsupported shape')
    cpu = ev.stack_sequences(tokens, tokenizer.get_bos_token_id(), pad_to=FIXED_LENGTH)
    assert tuple(cpu.shape) == (batch, FIXED_LENGTH)
    dtype = torch.int32 if device.type == 'neuron' else cpu.dtype
    inputs = cpu.to(device=device, dtype=dtype)
    targets = cpu[:, 1:].contiguous().to(device=device, dtype=dtype) if need_losses else None
    losses, outputs = ev.forward_model(model, inputs, tokenizer.get_vocab_size(), target_ids=targets,
                                       need_losses=need_losses, require_outputs=True)
    counters[f'B{batch}_T1024_' + ('loss' if need_losses else 'no_loss')] += 1
    ev._check_deadline(deadline)
    return cpu, losses, outputs


@torch.no_grad()
def evaluate_variant(model, tokenizer, device, bundle, job, variant, deadline, counters, compact=False):
    tokens, info = prepared(bundle, tokenizer, job, variant)
    if not compact:
        assert info['spans'] == variant['expected_spans']
        assert info['raw_lengths'] == variant['expected_raw_lengths']
        assert info['prompt_token_sha256'] == variant['expected_prompt_token_sha256']
    if len(tokens) != variant['expected_batch']:
        raise AssertionError('manifest batch mismatch')
    record = {'probe': job['probe'], 'task': job['task'], 'idx': job['idx'],
              'item_key': job['key'], 'manifest_i': job['i'], 'variant': variant['name'],
              'variant_definition': variant, **info}
    if 'donor' in job:
        record['story_donor'] = job['donor']
    starts, ends = info['starts'], info['ends']
    if variant['kind'] == 'greedy':
        if len(tokens) != 1:
            raise AssertionError('generation requires B1')
        actual = tokens[0][starts[0]:ends[0]]
        cap = variant['generation_cap']
        assert len(actual) == cap
        prefix = tokens[0][:starts[0]]
        generated, top, gold_nll, selected_logprob = [], None, [], []
        for step in range(cap):
            _, _, outputs = invoke(model, tokenizer, device, [prefix + generated], False, deadline, counters)
            # All position selection/argmax/logprobs are CPU operations: neither
            # a dynamic device slice nor a new topk graph is introduced.
            host = outputs.cpu()
            logits = host[0, len(prefix) + len(generated) - 1]
            logprob = torch.log_softmax(logits.float(), dim=-1)
            if step == 0:
                top = cpu_top10(logits)
            token = int(logits.argmax().item())
            gold_nll.append(float(-logprob[actual[step]].item()))
            selected_logprob.append(float(logprob[token].item()))
            generated.append(token)
            del logits, logprob, host, outputs
        record.update(actual=actual, generated_tokens=generated, pred=generated,
                      correct=generated == actual, first_token_top10=[top],
                      gold_nll=gold_nll, gold_nll_conditioning='generated prefix, not gold prefix',
                      generated_token_logprobs=selected_logprob,
                      teacher_forced_gold_nll_reference_variant='teacher_forced_original',
                      generation_forward_calls=cap, generation_cap=cap)
    else:
        cpu, losses, outputs = invoke(model, tokenizer, device, tokens, True, deadline, counters)
        # Full logits go to the host only for LM items (gold is None), which need top10/argmax
        # ids; MC items are decided from the already-transferred losses, as in the trusted scorer.
        host = outputs.cpu() if info['gold'] is None else None
        top = [cpu_top10(host[row, s - 1]) for row, s in enumerate(starts)] if host is not None else None
        nll = [losses[row, s - 1:e - 1].tolist() for row, (s, e) in enumerate(zip(starts, ends))]
        mean = [losses[row, s - 1:e - 1].mean().item() for row, (s, e) in enumerate(zip(starts, ends))]
        sums = [losses[row, s - 1:e - 1].sum().item() for row, (s, e) in enumerate(zip(starts, ends))]
        if not all(math.isfinite(x) for x in mean):
            raise FloatingPointError('non-finite probe mean loss')
        record.update(mean_loss=mean, sum_loss=sums, gold_nll=nll)
        if top is not None:
            record['first_token_top10'] = top
        if info['gold'] is None:
            s, e = starts[0], ends[0]
            preds = host[0].argmax(dim=-1)[s - 1:e - 1].tolist()
            actual = cpu[0, s:e].tolist()
            record.update(actual=actual, pred=preds, correct=preds == actual)
        else:
            pred = mean.index(min(mean))
            record.update(pred=pred, correct=pred == info['gold'])
            if variant['kind'] == 'rotate':
                record['pred_semantic_original_index'] = (pred - variant['shift']) % 4
                record['gold_semantic_original_index'] = bundle.data[job['task']][job['idx']]['gold']
        del host, outputs
    return record


def run_manifest(model, tokenizer, device, bundle_dir, max_per_task, worker, deadline):
    if max_per_task != -1:
        raise ValueError('--max-per-task is inapplicable: manifest owns exact subsets')
    if worker.worker_count != worker.world_size or not worker.is_leader or worker.worker_id != worker.rank:
        raise ValueError('this driver requires one leader worker per rank, matching run99')
    if ev.get_max_tokens(model, device) != FIXED_LENGTH:
        raise ValueError('probe requires fixed 1024 context')
    out = Path(os.environ['CORE_DUMP_DIR'])
    bundle = Bundle(bundle_dir)
    manifest = load_manifest(os.environ['CORE_PROBE_MANIFEST'], bundle)
    compact = os.environ.get('_CORE_PROBE_CPU_FIXTURE') == '1'
    tokenizer = TokenizerCache(tokenizer, compact=compact)
    out.mkdir(parents=True, exist_ok=True)
    if worker.rank == 0:
        write_new(out / 'manifest.json', manifest)
    counters = Counter()
    records = 0
    started = time.monotonic()
    with (out / f'rank{worker.rank}.jsonl').open('x', encoding='utf-8') as sink:
        for job in manifest['jobs']:
            if job['i'] % worker.worker_count != worker.worker_id:
                continue
            for variant in job['variants']:
                result = evaluate_variant(model, tokenizer, device, bundle, job, variant,
                                          deadline, counters, compact)
                result['manifest_sha256'] = manifest['manifest_sha256']
                sink.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                records += 1
            sink.flush()
    elapsed = time.monotonic() - started
    write_new(out / f'rank{worker.rank}-summary.json',
              {'diagnostic_only': True, 'manifest_sha256': manifest['manifest_sha256'],
               'records': records, 'forward_calls_by_shape': dict(counters),
               'probe_seconds': elapsed, 'cpu_fixture': compact})
    return {'results': {}, 'centered_results': {}, 'core_metric': SENTINEL,
            'diagnostic_only': True, 'official_CORE_evaluated': False,
            'manifest_sha256': manifest['manifest_sha256'], 'planned_records': manifest['cost']['planned_records'],
            'rank0_local_records': records if worker.rank == 0 else None}


def configure_main():
    out = Path(os.environ['CORE_DUMP_DIR']).resolve()
    # Do not let the trusted main's generic --out accidentally replace core.json.
    probe_parser = argparse.ArgumentParser(add_help=False)
    probe_parser.add_argument('--out', type=Path)
    probe_args, _ = probe_parser.parse_known_args()
    chosen = probe_args.out or out / 'DIAGNOSTIC_NOT_CORE.json'
    if (chosen.resolve().name.lower() in {'core.json', 'manifest.json'}
            or chosen.name.startswith('rank') or chosen.exists()
            or not chosen.resolve().is_relative_to(out)):
        raise ValueError('diagnostics need a NEW output inside CORE_DUMP_DIR; core/manifest/rank names are reserved')
    if probe_args.out is None:
        sys.argv.extend(['--out', str(chosen)])
    rank = int(os.environ.get('RANK', '0'))
    if (out / f'rank{rank}.jsonl').exists() or (out / f'rank{rank}-summary.json').exists():
        raise FileExistsError('rank output already exists; use a fresh CORE_DUMP_DIR')
    if rank == 0 and (out / 'manifest.json').exists():
        raise FileExistsError('output manifest already exists; use a fresh CORE_DUMP_DIR')
    score.score_core = run_manifest
    score.main()


def cpu_test(args):
    bundle = Bundle(args.bundle_dir)
    manifest = load_manifest(args.manifest, bundle)
    original_tok = prepare.ensure_tokenizer()
    fixture_tok = TokenizerCache(original_tok, compact=True)
    output = args.test_out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    events = Counter()

    class FakeModel(torch.nn.Module):
        max_seq_len = FIXED_LENGTH

        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(81999)
            self.register_buffer('random_logits', torch.randn((64, 64), generator=g))

        def forward(self, inputs):
            events['model_forwards_including_trusted_checks'] += 1
            return self.random_logits[inputs.long()]

    saved = (prepare.ensure_tokenizer, prepare.TOKENIZER_VOCAB_SIZE,
             score.import_inference_module, list(sys.argv), torch.get_num_threads())
    saved_env = {k: os.environ.get(k) for k in ['CORE_DUMP_DIR', 'CORE_PROBE_MANIFEST', '_CORE_PROBE_CPU_FIXTURE']}
    try:
        torch.set_num_threads(1)
        prepare.ensure_tokenizer = lambda **kwargs: fixture_tok
        prepare.TOKENIZER_VOCAB_SIZE = 64
        score.import_inference_module = lambda path: SimpleNamespace(load_for_eval=lambda checkpoint, device: FakeModel())
        os.environ.update(CORE_DUMP_DIR=str(output), CORE_PROBE_MANIFEST=str(args.manifest.resolve()),
                          _CORE_PROBE_CPU_FIXTURE='1')
        sys.argv = ['core_probe99', '--inference-py', 'FAKE', '--checkpoint', 'FAKE',
                    '--bundle-dir', str(args.bundle_dir), '--device', 'cpu', '--timeout-seconds', '3600']
        # This really enters score.main: loading, warm_compile, both behavioral
        # gates, state checks and the entire manifest. No official task loop.
        configure_main()
    finally:
        prepare.ensure_tokenizer, prepare.TOKENIZER_VOCAB_SIZE, score.import_inference_module, sys.argv, threads = saved
        torch.set_num_threads(threads)
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    rows = [json.loads(line) for line in (output / 'rank0.jsonl').read_text().splitlines()]
    assert len(rows) == manifest['cost']['planned_records']
    keys = {(r['item_key'], r['variant']) for r in rows}
    assert len(keys) == len(rows)
    actual_counts = Counter(f'p{r["probe"]}:{r["task"]}:{r["variant"]}' for r in rows)
    assert dict(actual_counts) == manifest['variant_record_counts']
    counter = json.loads((output / 'rank0-summary.json').read_text())['forward_calls_by_shape']
    assert counter == manifest['cost']['forward_calls_by_shape']
    for r in rows:
        if 'generated_tokens' in r:
            assert len(r['generated_tokens']) == r['generation_cap'] == len(r['actual'])
        if r['variant_definition']['kind'] == 'rotate':
            assert r['gold'] == (r['gold_semantic_original_index'] + r['variant_definition']['shift']) % 4
        if r['gold'] is None:  # LM records carry first-token top10; MC records do not
            assert all(len(t['ids']) == len(t['logprobs']) == 10 for t in r['first_token_top10'])
        else:
            assert 'first_token_top10' not in r
        assert all(e <= FIXED_LENGTH for e in r['ends'])
    dummy = json.loads((output / 'DIAGNOSTIC_NOT_CORE.json').read_text())
    assert dummy['core_metric'] == SENTINEL and dummy['official_CORE_evaluated'] is False
    write_new(output / 'TEST_PASSED.json', {'passed': True, 'records': len(rows),
              'full_manifest_executed': True, 'all_variants': True, 'generation': True,
              'permutation_gold_demo_inverse_assertions': True, 'trusted_main_gates': True,
              'forward_counts_match_manifest': True, 'events': dict(events),
              'limitation': '64-vocabulary CPU fixture; not native compilation/performance evidence'})
    print('FULL MANIFEST CPU TEST PASSED', flush=True)


def main():
    if '--freeze-manifest' in sys.argv or '--cpu-test' in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--freeze-manifest', action='store_true')
        parser.add_argument('--cpu-test', action='store_true')
        parser.add_argument('--bundle-dir', type=Path, default=Path.home() / '.cache/neuron_competition_r2/eval_bundle')
        parser.add_argument('--out-manifest', type=Path)
        parser.add_argument('--manifest', type=Path)
        parser.add_argument('--test-out', type=Path)
        args = parser.parse_args()
        if args.freeze_manifest == args.cpu_test:
            parser.error('choose exactly one standalone mode')
        prepare.verify_tokenizer_cache(prepare.TOKENIZER_DIR)
        if args.freeze_manifest:
            if args.out_manifest is None:
                parser.error('--out-manifest required')
            tokenizer = TokenizerCache(prepare.ensure_tokenizer())
            manifest = make_manifest(Bundle(args.bundle_dir), tokenizer)
            write_new(args.out_manifest, manifest)
            print(json.dumps(manifest['cost'], indent=2), flush=True)
        else:
            if args.manifest is None or args.test_out is None:
                parser.error('--manifest and --test-out required')
            cpu_test(args)
    else:
        if not os.environ.get('CORE_DUMP_DIR') or not os.environ.get('CORE_PROBE_MANIFEST'):
            raise ValueError('CORE_DUMP_DIR and CORE_PROBE_MANIFEST are required')
        configure_main()


if __name__ == '__main__':
    main()
