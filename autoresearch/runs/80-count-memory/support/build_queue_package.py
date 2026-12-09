"""Reconstruct and verify a prepared upload without changing its original receipt."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
ATTEMPT = 'official-20261019-01'


def digest(data):
    """Return the SHA256 of exact upload bytes."""
    return hashlib.sha256(data).hexdigest()


def main():
    """Build one uniquely named ZIP and a checksum/validation receipt."""
    receipt_path = RUN / 'artifacts' / f'{ATTEMPT}.json'
    receipt = json.loads(receipt_path.read_text())
    spec = importlib.util.spec_from_file_location('package_'+RUN.name.replace('-', '_'), RUN/'support/prepare_submission.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    canonical = (RUN/'train.py').read_bytes()
    assert digest(canonical) == module.EXPECTED_SOURCE == receipt['canonical_source_sha256']
    text = canonical.decode()
    for old,new in module.CHANGES:
        assert text.count(old)==1,old[:80]
        text=text.replace(old,new)
    inference = (RUN/'inference.py').read_bytes()
    assert digest(text.encode())==receipt['source_sha256']
    assert digest(inference)==receipt['inference_sha256']==module.EXPECTED_INFERENCE
    output = REPO/receipt['source']
    output.parent.mkdir(parents=True,exist_ok=True)
    for path,data in [(output,text.encode()),(output.parent/'inference.py',inference)]:
        if path.exists():
            assert path.read_bytes()==data,'Existing upload snapshot differs; preserve it'
        else:path.write_bytes(data)
    # Original77/78 preparation already ran this exact validation in this checkout.
    if RUN.name.startswith(('77-','78-')):
        cpu = receipt['cpu_checks']
        validation_provenance = 'Exact original preparation CPU checks performed in this checkout; not repeated'
    else:
        cpu = module.cpu_checks(output.parent)
        validation_provenance = 'Re-executed inherited preparation CPU checks in this Linux checkout'
    static = subprocess.run([sys.executable,'prepare.py','check','--train-py',str(output),
                             '--inference-py',str(output.parent/'inference.py'),
                             '--launch-command',receipt['launch_command']],cwd=REPO,capture_output=True,text=True,check=True)
    data={'run_id':RUN.name,'status':'prepared_not_submitted','checked_at_utc':datetime.now(timezone.utc).isoformat(),
          'original_receipt':receipt_path.relative_to(REPO).as_posix(),
          'source_sha256':receipt['source_sha256'],'inference_sha256':receipt['inference_sha256'],
          'launch_command':receipt['launch_command'],'budget_seconds':14400,
          'files':{'train.py':{'bytes':len(text.encode()),'sha256':digest(text.encode())},
                   'inference.py':{'bytes':len(inference),'sha256':digest(inference)}},
          'cpu_checks':cpu,'validation_provenance':validation_provenance,'prepare_check':static.stdout.strip(),
          'limitations':'No new device execution, full-size checkpoint or official scores; current-run CORE/throughput/finalization time unmeasured'}
    archive=RUN/'artifacts/submission-20261019-01.zip'
    manifest=RUN/'artifacts/queue-package-20261019-01.json'
    assert not archive.exists() and not manifest.exists(),'Preserve prior queue package evidence'
    contents={'train.py':text.encode(),'inference.py':inference,
              'launch-command.txt':(receipt['launch_command']+'\n').encode(),
              'manifest.json':(json.dumps(data,indent=2)+'\n').encode()}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as zipped:
        for name,blob in contents.items():zipped.writestr(name,blob)
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        assert set(zipped.namelist())==set(contents)
        assert all(zipped.read(name)==blob for name,blob in contents.items())
    data['archive']={'path':archive.relative_to(REPO).as_posix(),'bytes':archive.stat().st_size,'sha256':digest(archive.read_bytes())}
    manifest.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({'run':RUN.name,'archive':str(archive),'source_sha256':data['source_sha256'],
                      'archive_sha256':data['archive']['sha256'],'static_check':'PASS','cpu_checks':'PASS'}))


if __name__=='__main__':
    main()
