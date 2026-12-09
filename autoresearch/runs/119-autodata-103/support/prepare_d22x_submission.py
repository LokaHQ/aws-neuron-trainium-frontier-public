"""Prepare d22x source with explicit probe settings and the authorized mcspan exclusion."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

REPO = Path(__file__).resolve().parents[4]
SNAPSHOT = REPO / 'autoresearch/runs/119-autodata-103/artifacts/submission-d22x-20261031-01'


def main() -> None:
    """Validate submission syntax, run the disposable CPU contract check, and package source."""
    manifest = json.loads((SNAPSHOT / 'manifest.json').read_text())
    for name, metadata in manifest.items():
        data = (SNAPSHOT / name).read_bytes()
        assert len(data) == metadata['bytes']
        assert hashlib.sha256(data).hexdigest() == metadata['sha256']
    records = json.loads((SNAPSHOT / 'probe-environment.json').read_text())
    switches = records[0]['env'].copy()
    assert records and all(row['env'] == switches for row in records)
    kinds = switches['R119_TASKMIX_KINDS'].split(',')
    assert kinds.count('mcspan') == 1
    switches['R119_TASKMIX_KINDS'] = ','.join(k for k in kinds if k != 'mcspan')
    switches['R119_LANE_CAPS'] = ','.join('mcspan:0' if value.startswith('mcspan:') else value
                                       for value in switches['R119_LANE_CAPS'].split(','))
    assert switches['R119_MASK'] == '' and switches['R119_DEPTH'] == '22'
    source = (SNAPSHOT / 'train.py').read_bytes()
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func) == 'os.environ.get' and node.args
                and isinstance(node.args[0], ast.Constant)
                and str(node.args[0].value).startswith('R119_')):
            key = node.args[0].value
            replacement = repr(switches[key]) if key in switches else (ast.get_source_segment(source.decode(), node.args[1]) if len(node.args) > 1 else 'None')
        elif (isinstance(node, ast.Subscript) and ast.unparse(node.value) == 'os.environ'
              and isinstance(node.slice, ast.Constant) and str(node.slice.value).startswith('R119_')
              and isinstance(node.ctx, ast.Load)):
            key = node.slice.value
            replacement = repr(switches[key])
        else:
            continue
        edits.append((offsets[node.lineno - 1] + node.col_offset,
                      offsets[node.end_lineno - 1] + node.end_col_offset, replacement.encode()))
    for start, end, replacement in sorted(edits, reverse=True):
        source = source[:start] + replacement + source[end:]
    compile(source, 'train.py', 'exec')
    upload = Path(tempfile.mkdtemp(prefix='frontier119-d22x-nomcspan-'))
    (upload / 'train.py').write_bytes(source)
    (upload / 'inference.py').write_bytes((SNAPSHOT / 'inference.py').read_bytes())
    launch = 'NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py'
    launch += ' --device-type neuron --expected-world-size 64 --device-batch-size 16'
    launch += ' --global-batch-tokens 1048576 --max-train-seconds 14400 --num-steps 1000000 --no-eval-public'
    sys.path.insert(0, str(REPO / 'autoresearch/runs/00-baseline/support'))
    from submission_check_static_2026_10_25 import lifted
    warnings = lifted(str(REPO / 'prepare.py'))['check_submission'](
        str(upload / 'train.py'), launch, inference_py_path=str(upload / 'inference.py'))
    assert not warnings, warnings
    os.environ.update(switches)
    spec = importlib.util.spec_from_file_location('_d22x_contract', REPO / 'autoresearch/runs/00-baseline/support/check_phase2.py')
    assert spec and spec.loader
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    checker.TRAIN_PATH = upload / 'train.py'
    checker.INFERENCE_PATH = upload / 'inference.py'
    checker.main()
    train = sys.modules['_phase2_cpu_probe_train']
    assert train.DEPTH == 22 and 'mcspan' not in train.TASKMIX_KINDS
    assert train.LANE_CAPS['mcspan'] == 0 and train.SELECT_MASK == ''
    assert train.E4_HASH == 'xor' and train.E4_SPAN == (7,) and train.E4_SPAN_PREV == (7,)
    (SNAPSHOT / 'launch-command.txt').write_text(launch + '\n')
    (SNAPSHOT / 'submission-environment.json').write_text(json.dumps(switches, indent=2) + '\n')
    receipt = {
        'run_id': '119-autodata-103', 'probe': 'probe-1800-d22x-04-01', 'attempt_label': 'd22x_04',
        'status': 'prepared_not_submitted', 'budget_seconds': 14400, 'launch_command': launch,
        'files': {name: {'bytes': (upload / name).stat().st_size, 'sha256': hashlib.sha256((upload / name).read_bytes()).hexdigest()} for name in ('train.py', 'inference.py')},
        'original_files': {name: manifest[name] for name in ('train.py', 'inference.py')},
        'upload_directory': str(upload), 'frozen_environment_reads': len(edits),
        'change': 'the user authorized disabling mcspan: removed from R119_TASKMIX_KINDS and capped at zero; All R119 environment reads frozen to captured values or original defaults; inference.py unchanged.',
        'checks': ['SHA256/size verified against server snapshot', 'prepare.check_submission passed',
                   'disposable tiny CPU checkpoint, causality, batch independence and trusted state checks passed',
                   'depth 22, xor hashing, span heads, empty selection mask, mcspan absent and cap zero verified'],
        'limitations': ['Original probe was still training at source capture; no BPB/CORE available.',
                        'This mcspan-disabled configuration has no device result or four-hour checkpoint.',
                        'CPU contract check uses a tiny model; full model memory, scorer time and stored-data bytes remain unmeasured.'],
        'authorization': 'the user requested leaderboard submission and explicitly selected Disable mcspan for submission on October 31, 2026.',
    }
    (SNAPSHOT / 'submission-manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
    archive = SNAPSHOT.with_name('submission-d22x-nomcspan-20261031-01.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as package:
        for name in ('train.py', 'inference.py', 'launch-command.txt', 'submission-manifest.json'):
            package.write((upload if name in ('train.py', 'inference.py') else SNAPSHOT) / name, name)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
    (SNAPSHOT / 'train-submission.py').write_bytes(source)
    print('Upload:', upload)
    print('Prepared:', archive)
    print('Launch characters:', len(launch))


if __name__ == '__main__':
    main()
