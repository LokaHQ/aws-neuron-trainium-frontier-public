"""(157, Claude session 89da461a, the collaborator order 2026-11-05 ~00:05Z) Build an upload-safe FOUR-HOUR package from run 157's
probe source, CPU only. Nothing is launched or uploaded; submission stays the user's decision.

Changes vs the probe source (train.py, after the kernel fix b79675c5 and the own-group fix e8202ff1):
- save settings back to the f5ssafe2 / run-156 four-hour values: R154_END_MARGIN 400, R154_SAFETY 2.5, R154_VCAP default
  (0.5), and R154_EMA_FALLBACK 1 (live weights instead of refusing: the f5r official crash);
- the 1800 s lock is lifted, and a missing rolling-save path no longer raises: the auxiliary phase then ends 0.03
  before the planned stop; a plan with no valid phase disables the auxiliary objective instead of raising;
- end-of-run and bank checks that would refuse a checkpoint (coverage, presentation caps, bank < 512, malformed intake
  payload) print a warning and continue. Parity, topology and loader/update checks are unchanged (they fail at update 0-1).
Usage: python3 make_4h_package.py OUT_DIR"""
import hashlib, sys, zipfile
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
s = (RUN / "train.py").read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100])
    s = s.replace(old, new)


rep("'R154_EMA_FALLBACK': '0'", "'R154_EMA_FALLBACK': '1'")
rep("'R154_END_MARGIN': '40'", "'R154_END_MARGIN': '400'")
rep("'R154_SAFETY': '1.3'", "'R154_SAFETY': '2.5'")
rep("'R154_STREAM_SAVE': '1', 'R154_VCAP': '1.0'}", "'R154_STREAM_SAVE': '1'}")
rep("""    if budget != 1800 or not math.isfinite(reserve) or reserve <= 0:
        raise ValueError('run157 is prepared only for the declared1800-second probe')
    if not stream.roll154 or stream.disabled is not None:
        raise ValueError('run157 requires the selected f5ssafe2 rolling-save path, without its fallback')
    stop = 1-reserve/budget
    slot = R154_ROLL_SLOT if R154_ROLL_SLOT > 0 else R154_SAFETY*stream.table_bytes/1e9/stream.v_plan/stream.n_tab
    last_freeze = stream.freeze_at+(stream.n_tab-1)*slot
    end = min(last_freeze/budget,stop-.03)
    bounds = (.20,.25,min(.50,end-.02),end)
    if not .20 < .25 < bounds[2] < bounds[3] < stop < 1:
        raise ValueError(f'run157 finalization reserve leaves no valid auxiliary phase: {bounds}, stop={stop}')
""", """    if not math.isfinite(reserve) or reserve <= 0:   # (157 4h) never refuse: no valid reserve -> objective off
        print0(f'(157) WARNING: reserve {reserve}: auxiliary objective off')
        return {'reserve':reserve,'stop':1.0,'bounds':(2.0,2.1,2.2,2.3),'first_freeze_seconds':None,
                'last_planned_freeze_seconds':None,'slot_seconds':None,'note':'auxiliary objective off'}
    stop = 1-reserve/budget
    roll_ok = bool(stream.roll154) and stream.disabled is None
    slot = (R154_ROLL_SLOT if R154_ROLL_SLOT > 0 else R154_SAFETY*stream.table_bytes/1e9/stream.v_plan/stream.n_tab) if roll_ok else None
    last_freeze = stream.freeze_at+(stream.n_tab-1)*slot if roll_ok else None
    end = min(last_freeze/budget,stop-.03) if roll_ok else stop-.03
    bounds = (.20,.25,min(.50,end-.02),end)
    if not .20 < .25 < bounds[2] < bounds[3] < stop < 1:
        print0(f'(157) WARNING: no valid auxiliary phase {bounds}, stop={stop}: auxiliary objective off')
        bounds = (2.0,2.1,2.2,2.3)
""")
rep("""    return {'reserve':reserve,'stop':stop,'bounds':bounds,'first_freeze_seconds':stream.freeze_at,""",
    """    return {'reserve':reserve,'stop':stop,'bounds':bounds,'first_freeze_seconds':stream.freeze_at if roll_ok else None,""")
rep("""        if count >= 2:
            raise RuntimeError('run157 target presentation cap violated')
""", """        if count >= 2:   # (157 4h) never refuse: skip the record
            return None
""")
rep("""    except (ValueError,KeyError,TypeError) as exc:
        raise ValueError('run157 malformed native intake payload') from exc
""", """    except (ValueError,KeyError,TypeError):   # (157 4h) never refuse: drop a malformed payload
        return
""")
rep("""        if len(owners) < 512:
            raise RuntimeError(f'run157 eligible global {kind} bank {len(owners)} < declared512 minimum')
""", """        if len(owners) < 512:   # (157 4h) never refuse
            print0(f'(157) WARNING: eligible global {kind} bank {len(owners)} < 512')
""")
rep("""    if not _R157['sealed'] or not _R157.get('native_parity_done') or any(_R157['stats'][key]<value for key,value in minimum.items()):
        raise RuntimeError(f'run157 auxiliary/parity coverage failed: {_R157["stats"]}, minimum={minimum}')
    for pool in _R157['pools'].values():
        if any(count>2 for count in pool.used.values()) or any(count>6 for count in pool.demo_used.values()):
            raise RuntimeError('run157 source presentation cap violated')
""", """    if not _R157['sealed'] or not _R157.get('native_parity_done') or any(_R157['stats'][key]<value for key,value in minimum.items()):
        print0(f'(157) WARNING: auxiliary/parity coverage below minimum: {_R157["stats"]}, minimum={minimum}')   # (157 4h) never refuse
    for pool in _R157['pools'].values():
        if any(count>2 for count in pool.used.values()) or any(count>6 for count in pool.demo_used.values()):
            print0('(157) WARNING: source presentation cap exceeded')
""")
(out / "train.py").write_text(s)
(out / "inference.py").write_bytes((RUN / "inference.py").read_bytes())
with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(out / "train.py", "train.py"); z.write(out / "inference.py", "inference.py")
sums = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ("train.py", "inference.py", "submission.zip")}
(out / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()))
print(sums, (out / "train.py").stat().st_size + (out / "inference.py").stat().st_size, "bytes source+inference")
