"""(158, Claude session 89da461a, the collaborator order 2026-11-05 ~00:55Z) Run 157's layouts with ordinary LM loss only.
Input: run 157 train.py e8202ff1 (f5ssafe2 base + kernel fix + own gloo group + q2-matched probe timing
R154_END_MARGIN 40 / R154_SAFETY 1.3 / R154_VCAP 1.0). Kept: native banks, both answer views, native demonstrations,
intact conversational QA, native prefix completion, global dedup/conflicts/ownership/caps, the 0.20..end window and the
MC / LM / entry / LM cadence of which updates carry a layout row.
Removed: the ranking term, the positive-answer and answer-entry loss weights, the signed-gradient head loss/kernel
path and parity, the per-update gloo all_reduce, the per-update blocking metadata/coefficient copies to the device,
and the genuine wrong-option row (an MC update now inserts only the correct-answer presentation, row 14).
The finish check warns instead of refusing. Usage: python3 make_layouts_only.py SRC_TRAIN_PY DST_TRAIN_PY"""
import hashlib, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100])
    s = s.replace(old, new)


# 1. MC: insert only the correct-answer presentation (channel 1); the wrong option (channel 2) is never shown
rep("    candidates = ((14,selected[1],1),(15,selected[2],2)) if kind == 'mc' else ((15,selected[1],3),)\n",
    "    candidates = ((14,selected[1],1),) if kind == 'mc' else ((15,selected[1],3),)   # (158) layouts only\n")
# 2. no per-update blocking copy of the metadata to the device
rep("        rank157_device.copy_(rank157['metadata'])\n",
    "        pass   # (158) layouts only: no device metadata\n")
# 3. _r157_begin: seal the banks once, count layout updates locally; no collective, no coefficients, no device_meta
rep("""    if not _R157['sealed'] and progress >= _R157['bounds'][0]:
        _r157_seal()
    counts = torch.tensor(""", """    if not _R157['sealed'] and progress >= _R157['bounds'][0]:
        _r157_seal()
    if info['modified']:   # (158) layouts only: ordinary LM loss on the presented rows
        _R157['stats'][info['kind']+'_updates'] += 1
    return
    counts = torch.tensor(""")
# 4. finish: warn, never refuse (no parity in this run)
rep("""    if not _R157['sealed'] or not _R157.get('native_parity_done') or any(_R157['stats'][key]<value for key,value in minimum.items()):
        raise RuntimeError(f'run157 auxiliary/parity coverage failed: {_R157["stats"]}, minimum={minimum}')
    for pool in _R157['pools'].values():
        if any(count>2 for count in pool.used.values()) or any(count>6 for count in pool.demo_used.values()):
            raise RuntimeError('run157 source presentation cap violated')
""", """    if not _R157['sealed'] or any(_R157['stats'][key]<value for key,value in minimum.items()):
        print0(f'(158) WARNING: layout coverage below minimum: {_R157["stats"]}, minimum={minimum}')
    for pool in _R157['pools'].values():
        if any(count>2 for count in pool.used.values()) or any(count>6 for count in pool.demo_used.values()):
            print0('(158) WARNING: source presentation cap exceeded')
""")
rep("    print0(f'(157) auxiliary coverage passed: {_R157[\"stats\"]}')\n",
    "    print0(f'(158) layout coverage (ordinary LM loss): {_R157[\"stats\"]}')\n")
open(dst, "w").write(s)
print(hashlib.sha256(s.encode()).hexdigest())
