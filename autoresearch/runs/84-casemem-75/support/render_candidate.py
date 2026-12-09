"""Render run 78's memory-key edits on the exact submitted run 75 package; never edit the tokenizer.

The parent bytes are the package train.py of official sub-b34e061a-rq1 (runs/75-hostmem-4gram/artifacts/
submission-20261017-01.zip), kept as runs/83-control-75/train.py with the same pinned hash.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import pickle
import struct
import sys
import textwrap
import zipfile
import zlib

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / 'autoresearch/runs/83-control-75'
PARENT_SHA256 = 'b68fea87f8a4d0a7ac4ac0950da4be0cfb64810f9c851a565f44355c3bab0648'
CASE_HEADS = (0, 1, 2, 3, 4, 5, 6, 7)


def vocabulary_map():
    """Return exact-ASCII-case equivalence IDs from the integrity-pinned vocabulary."""
    sys.path.insert(0, str(REPO))
    import prepare
    with zipfile.ZipFile(REPO / 'artifacts/tokenizer_32768.zip') as archive:
        blob = archive.read('tokenizer.pkl')
    if hashlib.sha256(blob).hexdigest() != prepare.TOKENIZER_PKL_SHA256:
        raise ValueError('Fixed tokenizer SHA256 mismatch; refusing to deserialize')
    encoding = pickle.loads(blob)
    special = set(encoding._special_tokens.values())
    representative, mapping = {}, []
    for token_id in range(encoding.n_vocab):
        raw = encoding.decode_single_token_bytes(token_id)
        key = ('ascii', raw.lower()) if token_id not in special and raw.isascii() else ('identity', token_id)
        mapping.append(representative.setdefault(key, token_id))
    return mapping, encoding, special


def source_edits():
    """Return the only authorized edits, including an embedded fixed 64KiB map."""
    mapping, _, _ = vocabulary_map()
    raw_map = struct.pack('<32768H', *mapping)
    encoded = base64.b64encode(zlib.compress(raw_map, level=9)).decode('ascii')
    lines = '\n'.join('    '+repr(part) for part in textwrap.wrap(encoded, 100))
    block = (
        '# Memory lookup keys only: ASCII byte case is shared in the selected heads.\n'
        '# The tokenizer, input IDs, targets, whitespace and non-ASCII bytes are unchanged.\n'
        f'HOSTMEM_CASE_HEADS = {CASE_HEADS!r}\n'
        f'HOSTMEM_CASE_MAP_SHA256 = {hashlib.sha256(raw_map).hexdigest()!r}\n'
        '# Generated from the SHA-verified fixed tokenizer by support/render_candidate.py.\n'
        '_HOSTMEM_CASE_MAP_B64 = (\n'+lines+'\n)\n'
        '_hostmem_case_map_bytes = zlib.decompress(base64.b64decode(_HOSTMEM_CASE_MAP_B64))\n'
        'if hashlib.sha256(_hostmem_case_map_bytes).hexdigest() != HOSTMEM_CASE_MAP_SHA256:\n'
        '    raise ValueError("Embedded memory key map checksum mismatch")\n'
        '_HOSTMEM_CASE_IDS = torch.tensor(struct.unpack("<32768H", _hostmem_case_map_bytes), dtype=torch.int32)\n'
        'del _hostmem_case_map_bytes\n\n')
    return [
        ('import atexit\n', 'import atexit\nimport base64\n'),
        ('import signal\n', 'import signal\nimport struct\n'),
        ('import time\n', 'import time\nimport zlib\n'),
        ('HOSTMEM_ROWS = 67_108_864\n',block+'HOSTMEM_ROWS = 67_108_864\n'),
        ('    hostmem_spec: tuple = ()\n', '    hostmem_spec: tuple = ()\n    hostmem_case_heads: tuple = ()\n'),
        ('def hostmem_rows(idx: torch.Tensor, spec, prime: int, rows: int) -> torch.Tensor:\n',
         'def hostmem_rows(idx: torch.Tensor, spec, prime: int, rows: int,\n'
         '                 case_heads: tuple = (), case_ids: torch.Tensor | None = None) -> torch.Tensor:\n'),
        ('    b, t = x.shape\n    out = torch.empty((b, t, len(spec)), dtype=torch.int64)\n',
         '    if any(k < 0 or k >= len(spec) for k in case_heads):\n'
         '        raise ValueError("Case-sharing head outside memory specification")\n'
         '    if case_heads and case_ids is None:\n'
         '        raise ValueError("Case-sharing heads require the fixed memory key map")\n'
         '    canonical = case_ids[x].to(torch.int64) if case_heads else None\n'
         '    b, t = x.shape\n    out = torch.empty((b, t, len(spec)), dtype=torch.int64)\n'),
        ('    for k, mults in enumerate(spec):\n        order = len(mults)\n',
         '    for k, mults in enumerate(spec):\n        tokens = canonical if k in case_heads else x\n        order = len(mults)\n'),
        ('            h = mults[0] * x[:, order - 1:]\n', '            h = mults[0] * tokens[:, order - 1:]\n'),
        ('                h = h + mults[j] * x[:, order - 1 - j:t - j]\n',
         '                h = h + mults[j] * tokens[:, order - 1 - j:t - j]\n'),
        ('class HostEmbedding(nn.Embedding):\n',
         'class HostKeyMap(nn.Module):\n'
         '    """Fixed CPU lookup keys, registered as non-parameter checkpoint data."""\n\n'
         '    def __init__(self):\n'
         '        super().__init__()\n'
         '        self.register_buffer("ids", _HOSTMEM_CASE_IDS.clone(), persistent=True)\n\n'
         '    def _apply(self, fn, recurse=True):\n'
         '        # Host lookups must keep integer keys on CPU, like HostEmbedding below.\n'
         '        return self\n\n\n'
         'class HostEmbedding(nn.Embedding):\n'),
        ('        self.spec = tuple(tuple(int(c) for c in head) for head in config.hostmem_spec)\n',
         '        self.spec = tuple(tuple(int(c) for c in head) for head in config.hostmem_spec)\n'
         '        self.case_heads = tuple(config.hostmem_case_heads)\n'),
        ('        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows).add_(self._head_offsets).view(-1)\n',
         '        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows,\n'
         '                            self.case_heads, _HOSTMEM_CASE_IDS).add_(self._head_offsets).view(-1)\n'),
        ('        self.config = config\n        padded_vocab_size = ',
         '        self.config = config\n'
         '        self.hostmem_keys = HostKeyMap() if config.hostmem_case_heads else None\n'
         '        padded_vocab_size = '),
        ('        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows)\n',
         '        rows = hostmem_rows(idx, c.hostmem_spec, c.hostmem_prime, c.hostmem_rows,\n'
         '                            c.hostmem_case_heads, None if self.hostmem_keys is None else self.hostmem_keys.ids)\n'),
        ('        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),\n',
         '        hostmem_spec=tuple(tuple(int(c) for c in head) for head in HOSTMEM_HEADS),\n'
         '        hostmem_case_heads=HOSTMEM_CASE_HEADS,\n'),
    ]


def expected_source():
    """Return the parent with the declared changes, refusing a changed parent."""
    source = (PARENT / 'train.py').read_text()
    if hashlib.sha256(source.encode()).hexdigest() != PARENT_SHA256:
        raise ValueError('Selected parent source changed')
    for before, after in source_edits():
        if source.count(before) != 1:
            raise ValueError(f'Expected one source-edit match: {before[:100]!r}')
        source = source.replace(before, after)
    return source


if __name__ == '__main__':
    source = expected_source()
    path = RUN / 'train.py'
    if sys.argv[1:] == ['--write']:
        if path.exists():
            raise SystemExit('Preserve existing canonical source; renderer refuses overwrite')
        path.write_text(source)
    elif path.read_text() != source:
        raise SystemExit('Canonical source differs from the declared edits')
    print(json.dumps({'run': RUN.name, 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                      'case_heads': CASE_HEADS, 'fixed_tokenizer_unchanged': True}))
