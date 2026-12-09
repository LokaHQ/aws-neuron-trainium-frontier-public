"""Require complete measured probe evidence; never promote a partial result."""
import hashlib
import json
import re
import sys
from pathlib import Path


def main():
    folder = Path(sys.argv[1])
    source = hashlib.sha256((folder/'source/train.py').read_bytes()).hexdigest()
    parity = [json.loads(path.read_text()) for path in folder.glob('rank157-native-parity-*.json')]
    assert len(parity)==64 and {p['rank'] for p in parity}==set(range(64))
    assert all(p['status']=='PASS' and p['all_ones_bitwise'] and p['signed_bitwise'] and p['train_sha256']==source for p in parity)
    usage = [json.loads(path.read_text()) for path in folder.glob('rank157-usage-*.json')]
    assert len(usage)==64 and {p['rank'] for p in usage}==set(range(64))
    for rank in usage:
        assert rank['objective']['mc_updates']>=32 and rank['objective']['qa_updates']>=16 and rank['objective']['word_updates']>=16
        for pool in rank['pools'].values():
            assert max(pool['target_presentations'].values(),default=0)<=2
            assert max(pool['demo_presentations'].values(),default=0)<=6
    core = json.loads((folder/'core.json').read_text())
    assert len(core['results'])==len(core['centered_results'])==22 and core['world_size']==64
    assert core['eval_seconds']<=3600
    log = (folder/'train.log').read_text()
    charged = re.findall(r'charged_seconds_est:\s*([0-9.]+)',log)
    assert charged and float(charged[-1])<=1800
    hbm = re.findall(r'reserved peak ([0-9.]+) GiB',log)
    assert hbm and max(map(float,hbm))<=21.98
    bpb = (folder/'eval-public.log').read_text()
    assert re.search(r"val_bpb[\"']?\s*[:=]\s*[0-9.]+",bpb)
    assert (folder/'rank157-census.json').is_file() and (folder/'final-pt-sha256.txt').is_file()
    print(json.dumps({'status':'PASS','train_sha256':source,'core':core['core_metric'],
                      'charged_seconds_est':float(charged[-1]),'checkpoint_local_handoff':'still required'}))


if __name__=='__main__':
    main()
