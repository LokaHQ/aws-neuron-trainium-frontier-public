"""Package verified sources/logs/results for Git; keep bulky profiling data local.

Each repository package is split below the repository's 1 MiB file-size limit.
Its JSON manifest records the concatenated archive and every part's SHA256.
Concatenate parts in listed order, verify archive SHA256, then extract the gzip tar.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
PART_BYTES = 1_000_000


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def package(receipt_path):
    """Retain original snapshots locally and publish compact, verified evidence parts."""
    receipt = json.loads(receipt_path.read_text())
    run = receipt_path.parent.parent
    tag = receipt_path.stem.removeprefix('source-transfer-')
    output = run/'artifacts'/f'repository-evidence-{tag}.json'
    if output.exists():
        return
    archive = REPO/receipt['archive']['path']
    local = run/f'out/import-{tag}/server-snapshot-{tag}.tar.gz'
    local.parent.mkdir(parents=True, exist_ok=True)
    if archive != local:
        assert not local.exists()
        archive.rename(local)
    assert sha(local) == receipt['archive']['sha256']
    receipt['archive']['path'] = str(local.relative_to(REPO))
    receipt['archive']['storage'] = 'Local ignored output; complete source snapshot including large historical profiles.'
    allowed=[]; omitted=[]
    for row in receipt['files']:
        parts=Path(row['path']).parts
        if ('out' in parts and any(p in {'profile','profiles'} for p in parts)) or row['bytes']>20_000_000 or Path(row['path']).suffix in {'.neff','.ntff','.so','.o','.a'}:
            omitted.append(row)
        else:
            allowed.append(row)
    manifest={'run_id':run.name,'files':[{k:r[k] for k in ('path','bytes','sha256')} for r in allowed],
              'local_only_profiling_files':[{k:r[k] for k in ('path','bytes','sha256')} for r in omitted],
              'checkpoint_policy':receipt['checkpoint_policy']}
    expected={r['path']:r for r in allowed}
    compact=run/f'out/import-{tag}/repository-evidence.tar.gz'
    assert not compact.exists()
    with tarfile.open(local,'r:gz') as source,tarfile.open(compact,'w:gz',compresslevel=9) as target:
        b=json.dumps(manifest).encode();info=tarfile.TarInfo('_repository-manifest.json');info.size=len(b)
        target.addfile(info,io.BytesIO(b))
        for member in source:
            if member.name in expected:
                row=expected[member.name]
                assert member.isfile() and member.size==row['bytes']
                data=source.extractfile(member).read()
                assert hashlib.sha256(data).hexdigest()==row['sha256']
                target.addfile(member,io.BytesIO(data))
    package_hash=sha(compact)
    parts=[]
    with compact.open('rb') as source:
        index=0
        while block:=source.read(PART_BYTES):
            name=f'repository-evidence-{tag}.tar.gz.part-{index:03}'
            path=run/'artifacts'/name
            with path.open('xb') as target:
                target.write(block)
            parts.append({'name':name,'bytes':len(block),'sha256':hashlib.sha256(block).hexdigest()})
            index+=1
    result={**manifest,'archive':{'bytes':compact.stat().st_size,'sha256':package_hash},'parts':parts,
            'restore':'Concatenate parts in listed order, verify the concatenated SHA256, extract gzip tar, then verify each file against _repository-manifest.json.',
            'raw_snapshot':receipt['archive']}
    output.write_text(json.dumps(result,indent=2)+'\n')
    receipt['repository_evidence']=str(output.relative_to(REPO))
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    report=run/'report.md'
    if report.exists():
        text=report.read_text().replace(f'artifacts/server-snapshot-{tag}.tar.gz',f'artifacts/repository-evidence-{tag}.json')
        report.write_text(text)
    print(run.name,tag,len(allowed),'published files',len(parts),'parts',len(omitted),'large profile files local',flush=True)


def main():
    """Package all completed November 1 handoff receipts in canonical run folders."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if args.verify_only:
        count=0
        for p in REPO.glob('autoresearch/runs/*/artifacts/repository-evidence-20261101-*.json'):
            d=json.loads(p.read_text()); h=hashlib.sha256(); size=0
            for part in d['parts']:
                path=p.parent/part['name']
                assert path.stat().st_size==part['bytes'] and sha(path)==part['sha256']
                h.update(path.read_bytes());size+=part['bytes']
            assert h.hexdigest()==d['archive']['sha256'] and size==d['archive']['bytes']
            count+=1
        print('Verified repository evidence packages:',count)
        return
    for receipt in sorted(REPO.glob('autoresearch/runs/*/artifacts/source-transfer-20261101-*.json')):
        package(receipt)


if __name__=='__main__':
    main()
