"""Check selector boundaries, parent isolation and stream packing on synthetic CPU text."""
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


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    """Verify only declared selection code changes and exercise the unchanged packer."""
    parent_path = RUN.parent / '62-data-select/train.py'
    source = (RUN / 'train.py').read_text()
    parent_tree, tree = ast.parse(parent_path.read_text()), ast.parse(source)
    permitted = {'_select_documents', '_select_junk'}

    def is_mechanism(node):
        return (isinstance(node, ast.FunctionDef) and node.name in permitted
                or isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == '_SELECT_STOP' for t in node.targets))

    assert [ast.dump(n) for n in parent_tree.body if not is_mechanism(n)] == [
        ast.dump(n) for n in tree.body if not is_mechanism(n)]
    # Structural gate is exactly the CPU-exercised run63 helper, with run62's min length.
    donor_tree = ast.parse((RUN.parent / '63-edu-filter/train.py').read_text())
    helper = lambda t: next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == '_select_junk')
    assert ast.dump(helper(tree)) == ast.dump(helper(donor_tree))
    assert (RUN / 'inference.py').read_bytes() == (parent_path.parent / 'inference.py').read_bytes()
    parent = load('_selection_parent62', parent_path)
    candidate = load('_selection_candidate72', RUN / 'train.py')
    sentence = 'The river carries sediment through the valley and the particles settle when water slows because gravity acts on every grain.'
    clean = ' '.join([sentence] * 16)
    textbook = 'Chapter 2\n' + clean
    bad = {
        'short': 'the river and the valley',
        'duplicate_lines': '\n'.join([sentence] * 16),
        'ellipsis_lines': '\n'.join(f'{sentence} {i} ...' for i in range(16)),
        'symbol_words': clean + ' !!!' * 400,
        'long_words': 'the and ' + ' '.join(['abcdefghijklmnopqrstuvwxyz'] * 300),
        'no_stopwords': ' '.join(['water', 'flows', 'downstream', 'carrying', 'sediment'] * 70),
    }
    assert candidate._select_documents([clean, textbook]) == ([clean, textbook], [textbook])
    for name, doc in bad.items():
        assert candidate._select_documents([doc]) == ([], []), name
    docs = [clean, textbook, *bad.values()]
    expected = candidate._select_documents(docs)
    assert candidate._select_documents(list(docs)) == expected
    for doc in expected[0]:
        assert doc in parent._select_documents(docs)[0]
    # Test hashed intermediate-length documents at both sides of the existing boundary.
    intermediate = ' '.join([sentence] * 6)
    hashes = set()
    for i in range(40):
        doc = intermediate + f' Example {i}.'
        byte = hashlib.blake2b(doc.encode(), digest_size=1).digest()[0]
        hashes.add(byte < 128)
        assert candidate._select_documents([doc]) == parent._select_documents([doc])
    assert hashes == {False, True}

    class Tokenizer:
        def get_bos_token_id(self):
            return 1

        def encode(self, texts, prepend, num_threads):
            return [[prepend] + list(range(2, len(doc.split()) + 2)) for doc in texts]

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
    started = time.perf_counter()
    for _ in range(20):
        candidate._select_documents([clean] * 128)
    elapsed = (time.perf_counter() - started) / 20
    result = {'scope': 'Synthetic CPU fixtures on local Mac; no ClimbMix scan, tokenizer benchmark or device training',
              'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'ast_only_declared_selector_changes': True, 'run63_structural_helper_identical': True,
              'inference_byte_identical_to_run62': True, 'rejection_cases': list(bad),
              'clean_text_and_textbook_repeat_preserved': True, 'deterministic_hash_boundary': True,
              'rejected_batches_and_contiguous_stream_alignment': True,
              'synthetic_seconds_per_128_documents': elapsed,
              'real_corpus_retention': None, 'device_throughput': None}
    (RUN / 'artifacts/local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
