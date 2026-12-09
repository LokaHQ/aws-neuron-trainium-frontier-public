"""Check run 74's cooldown anneal: declared AST changes only, run63 helpers, the switch and stream packing."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
sys.path.insert(0, str(REPO))

MECHANISM_FUNCTIONS = {'_select_documents', '_select_junk', '_select_score'}
MECHANISM_NAMES = {'_SELECT_STOP', '_SELECT_EDU', '_SELECT_COMMERCIAL', 'SELECT_ANNEAL_PROGRESS',
                   'SELECT_ANNEAL_MIN_SCORE', '_SELECT_STATE', 'main'}
PROGRESS_HOOK = '_SELECT_STATE["progress"] = synced_progress'
HELPERS_FROM_63 = ('_select_junk', '_select_score', '_SELECT_STOP', '_SELECT_EDU', '_SELECT_COMMERCIAL')
BASE = ('The river carries sediment through the valley and the particles settle when water slows as gravity acts '
        'on every grain.')
EDU_CUES = ('for example', 'is defined as', 'in other words', 'equation', 'theory')
COMMERCIAL_CUES = ('free shipping', 'click here')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def node_name(node):
    if isinstance(node, ast.FunctionDef):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


def doc_with_score(score: int, salt: int) -> str:
    """A clean 300-word document whose educational-minus-commercial score is exactly `score`."""
    cues = EDU_CUES[:score] if score > 0 else COMMERCIAL_CUES[:-score]
    return ' '.join([BASE] * 14 + [f'Note {cue} applies here.' for cue in cues] + [f'Sample {salt}.'])


def corpus_sample(candidate, parent, donor):
    """Retention and selection time on training shard 0, when the local cache holds it."""
    import prepare
    import pyarrow.parquet as pq

    path = prepare.DATA_DIR / prepare.shard_filename(0)
    if not path.exists():
        return None
    docs = pq.read_table(path).column('text').to_pylist()
    words = sum(len(d.split()) for d in docs)

    def run(module):
        started, kept, repeats = time.perf_counter(), [], 0
        for i in range(0, len(docs), 128):
            selected, edu = module._select_documents(docs[i:i + 128])
            kept += selected
            repeats += len(edu)
        seconds = (time.perf_counter() - started) / (len(docs) / 128)
        kept_words = sum(len(d.split()) for d in kept)
        high = sum(len(d.split()) for d in kept if donor._select_score(d) >= 3 and not donor._select_junk(d, d.split()))
        return {'documents_kept_fraction': len(kept) / len(docs), 'word_share_kept': kept_words / words,
                'score3_share_of_kept_words': high / kept_words, 'textbook_repeats': repeats,
                'seconds_per_128_documents': seconds}

    candidate._SELECT_STATE['progress'] = 0.0
    stable = run(candidate)
    candidate._SELECT_STATE['progress'] = 1.0
    cooldown = run(candidate)
    candidate._SELECT_STATE['progress'] = 0.0
    return {'shard': prepare.shard_filename(0), 'documents': len(docs), 'run74_before_cooldown': stable,
            'run74_cooldown': cooldown, 'run62': run(parent),
            'scope': 'Training shard 0 on the local Mac; evaluation shards were not read'}


def main():
    parent_path = RUN.parent / '62-data-select/train.py'
    donor_path = RUN.parent / '63-edu-filter/train.py'
    source = (RUN / 'train.py').read_text()
    parent_tree, tree, donor_tree = (ast.parse(parent_path.read_text()), ast.parse(source),
                                     ast.parse(donor_path.read_text()))
    permitted = MECHANISM_FUNCTIONS | MECHANISM_NAMES
    assert [ast.dump(n) for n in parent_tree.body if node_name(n) not in permitted] == [
        ast.dump(n) for n in tree.body if node_name(n) not in permitted]
    by_name = lambda t: {node_name(n): ast.dump(n) for n in t.body if node_name(n)}
    ours, donors = by_name(tree), by_name(donor_tree)
    assert all(ours[name] == donors[name] for name in HELPERS_FROM_63)
    assert (RUN / 'inference.py').read_bytes() == (parent_path.parent / 'inference.py').read_bytes()

    # main differs from 62's only by the one statement that publishes the agreed progress to the loader.
    main_of = lambda tr: next(n for n in tr.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    hooks = [n for n in ast.walk(main_of(tree)) if isinstance(n, ast.Assign) and ast.unparse(n) == ast.unparse(ast.parse(PROGRESS_HOOK))]
    assert len(hooks) == 1
    stripped = ast.parse(source.replace('        ' + PROGRESS_HOOK + '   # 74: switches the loader to the cooldown selection\n', ''))
    assert ast.dump(main_of(stripped)) == ast.dump(main_of(parent_tree))

    parent = load('_selection_parent62', parent_path)
    donor = load('_selection_donor63', donor_path)
    candidate = load('_selection_candidate74', RUN / 'train.py')
    assert candidate.SELECT_MIN_WORDS == 100 and candidate.SELECT_HALF_BELOW == 250
    assert candidate.SELECT_ANNEAL_PROGRESS == 0.5 and candidate.SELECT_ANNEAL_MIN_SCORE == 3

    # Before the cooldown the selection is 62's exactly; from progress 0.5 only junk-free score >= 3 documents remain.
    rates = {}
    for score in (-2, 0, 1, 2, 3, 5):
        docs = [doc_with_score(score, i) for i in range(400)] + [' '.join([BASE] * 8 + [f'Short {i}.']) for i in range(50)]
        assert all(candidate._select_score(d) == score for d in docs[:400])
        for progress in (0.0, 0.25, 0.4999):
            candidate._SELECT_STATE['progress'] = progress
            assert candidate._select_documents(docs) == parent._select_documents(docs)
        candidate._SELECT_STATE['progress'] = 0.5
        kept, _ = candidate._select_documents(docs[:400])
        rates[score] = len(kept) / 400
        assert rates[score] == (1.0 if score >= 3 else 0.0), (score, rates[score])
        candidate._SELECT_STATE['progress'] = 0.0

    clean = doc_with_score(3, 0)
    textbook = 'Chapter 2\n' + clean
    bad = {
        'short': 'the river and the valley',
        'duplicate_lines': '\n'.join([BASE] * 40),
        'symbol_words': clean + ' !!!' * 400,
        'no_stopwords': ' '.join(['water', 'flows', 'downstream', 'carrying', 'sediment'] * 70),
    }
    candidate._SELECT_STATE['progress'] = 1.0
    assert candidate._select_documents([clean, textbook]) == ([clean, textbook], [textbook])
    for name, doc in bad.items():
        assert candidate._select_documents([doc]) == ([], []), name
    docs = [clean, textbook, *bad.values()]
    assert candidate._select_documents(list(docs)) == candidate._select_documents(docs)

    class Tokenizer:
        def get_bos_token_id(self):
            return 1

        def encode(self, texts, prepend, num_threads):
            return [[prepend] + list(range(2, len(doc.split()) + 2)) for doc in texts]

    # The packer is unchanged: with the cooldown cut on, rejected batches are skipped and rows stay contiguous.
    for module in (parent, candidate):
        module.get_dist_info = lambda: (False, 0, 0, 64)
        module.EMB_COMPACT_VOCAB = 0
        module.NGRAM_COMPACT = False
    parent._document_batches = lambda *args: itertools.cycle([([clean], 0)])
    candidate._document_batches = lambda *args: itertools.chain(
        [([bad['short']], 0), ([bad['duplicate_lines']], 0)], itertools.cycle([([clean], 0)]))
    left = parent._stream_rows(Tokenizer(), 2, 16, 1, 128)
    right = candidate._stream_rows(Tokenizer(), 2, 16, 1, 128)
    for _ in range(24):
        a, b = next(left), next(right)
        assert a[0].equal(b[0]) and a[1].equal(b[1]) and a[2:] == b[2:]
        assert b[0][:, 1:].equal(b[1][:, :-1])
    candidate._SELECT_STATE['progress'] = 0.0

    result = {'scope': 'CPU checks on the local Mac; synthetic fixtures plus an optional training-shard sample; '
                       'no device training',
              'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'parent_source_sha256': hashlib.sha256(parent_path.read_bytes()).hexdigest(),
              'ast_only_declared_changes': sorted(permitted),
              'run63_helpers_identical': list(HELPERS_FROM_63),
              'inference_byte_identical_to_run62': True,
              'main_changed_only_by_progress_hook': True,
              'identical_to_run62_before_progress_0_5': True,
              'cooldown_keep_rates_by_score': {str(k): v for k, v in rates.items()},
              'rejection_cases': list(bad),
              'textbook_repeat_preserved': True,
              'rejected_batches_and_contiguous_stream_alignment': True,
              'corpus_sample': corpus_sample(candidate, parent, donor),
              'device_throughput': None}
    (RUN / 'artifacts/local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
