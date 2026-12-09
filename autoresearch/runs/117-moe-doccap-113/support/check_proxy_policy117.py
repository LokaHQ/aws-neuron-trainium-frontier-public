"""Compare the117 source cap to every input token of the completed V5 proxy.

This optional CPU-only research check reads the existing local study cache. It
never supplies fitted data to the competition trainer or creates a checkpoint.
"""
import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from data_policy117 import _r117_units

RUN = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    sys.path.insert(0, str(study))
    from autodata_joint import tagged_batches
    reference = study / 'experiments/exposure-cap-s42-128m/source/exposure_cap.py'
    spec = importlib.util.spec_from_file_location('immutable_v5_policy', reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    control = module.ExposureCapStream(42)
    candidate = copy.deepcopy(control)

    def adapted(owner, kind, doc):
        return [(owner, kind, np.asarray(unit, dtype=doc.dtype))
                for unit, _ in _r117_units(doc.tolist(), candidate.rng)]
    candidate._source_units = adapted
    hashes = []
    for stream in [control, candidate]:
        digest = hashlib.sha256()
        for x, y, _ in itertools.islice(tagged_batches(stream, 8, 1024), 15625):
            assert x.shape == y.shape == (8, 1024)
            digest.update(x.numpy().tobytes())
        hashes.append(digest.hexdigest())
    expected = json.loads((study / 'format-cap-preflight.json').read_text())['v5_reference_input_sha256_full128M']
    assert hashes[0] == hashes[1] == expected
    a, b = control.record(), candidate.record()
    for key in a.keys() & b.keys():
        if key.startswith('exposure_capped_'):
            continue  # Instrumentation belongs to the original V5 policy only.
        assert a[key] == b[key], key
    result = {'status': 'passed', 'cpu_only': True, 'checkpoint_created': False,
              'input_tokens': 128000000, 'context': 1024, 'batch': 8,
              'reference_input_sha256': hashes[0], 'run117_policy_input_sha256': hashes[1],
              'policy_sha256': hashlib.sha256((RUN / 'support/data_policy117.py').read_bytes()).hexdigest(),
              'reference_policy_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
              'study_path': str(study), 'counters': b,
              'scope': 'Cap algorithm parity inside the original proxy sampler and RNG. Production117 uses parent113 sampling and independent rank-local RNG, not proxy sampling or fitted arrays.'}
    path = RUN / 'artifacts/proxy-policy-parity-01.json'
    assert not path.exists()
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
