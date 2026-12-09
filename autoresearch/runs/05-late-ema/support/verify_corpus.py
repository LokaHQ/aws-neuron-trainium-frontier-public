"""Require the complete permitted corpus before any timed training control."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

from prepare import DATA_DIR, PUBLIC_TRAIN_SHARDS, PUBLIC_VAL_SHARDS, shard_filename


def verify() -> dict:
    """Validate complete training coverage and Parquet metadata, excluding holdout."""
    assert PUBLIC_TRAIN_SHARDS == list(range(6500)), 'Unexpected organizer split'
    assert PUBLIC_VAL_SHARDS == [6542], 'Unexpected public evaluation shard'
    required = PUBLIC_TRAIN_SHARDS + PUBLIC_VAL_SHARDS
    expected = {shard_filename(index) for index in required}
    present = {path.name for path in DATA_DIR.glob('shard_*.parquet')}
    missing, extra = expected - present, present - expected
    if missing or extra:
        raise RuntimeError(f'Corpus mismatch: {len(missing)} missing, {len(extra)} extra; '
                           f'missing examples={sorted(missing)[:8]}, extra={sorted(extra)[:8]}')
    assert not list(DATA_DIR.glob('*.tmp')), 'Incomplete data downloads remain'
    files = []
    for index in required:
        path = DATA_DIR / shard_filename(index)
        metadata = pq.ParquetFile(path).metadata
        assert metadata.num_rows > 0 and metadata.num_row_groups > 0, path
        files.append({'name': path.name, 'bytes': path.stat().st_size,
                      'rows': metadata.num_rows, 'row_groups': metadata.num_row_groups,
                      'split': 'train' if index < 6500 else 'public_validation'})
    inventory_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {'cache': str(DATA_DIR), 'training_shard_count': 6500,
            'public_validation_shards': PUBLIC_VAL_SHARDS, 'files': files,
            'inventory_metadata_sha256': inventory_id,
            'verification': 'Exact filenames, sizes and readable Parquet metadata; '
                            'metadata fingerprint is not a content checksum.',
            'source': 'Unchanged official prepare.py setup downloader; HTTPS ClimbMix',
            'prepare_sha256': hashlib.sha256(Path('prepare.py').read_bytes()).hexdigest(),
            'cache_environment': os.environ.get('NEURON_COMPETITION_R2_CACHE_DIR')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Complete permitted corpus verified: {result["training_shard_count"]} training shards')
