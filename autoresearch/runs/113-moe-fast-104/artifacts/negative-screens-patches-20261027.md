# Two step-time edits that did not help (run 113, )

Both were applied to the validated probe source (`4626ac02b772...`) one at a time, screened for 300 updates on 64 LNC2 ranks against `c11-01`, and removed. The sources that ran are kept on the server under `/mnt/frontier-data/frontier-attempts/113-moe-fast-104/short/<attempt>/train.py`; the exact patches are below.

| Attempt | Source hash | Median update | Mean update | Loss difference vs c11-01 |
| --- | --- | --- | --- | --- |
| c11-01 (reference) | 4e1af8f3 + C11 switches | 0.785 s | 0.7861 s | 0 |
| gil113-01 (GIL switch interval 0.5 ms) | 4c2752ce... | 0.790 s | 0.7907 s | 0.0000 |
| memo113-01 (NKI dispatch memoization) | 77ccf133... | 0.790 s | 0.7911 s | 0.0000 |

## GIL switch interval (from run 98; run 101's source has it)

`sys.setswitchinterval(500e-6)` at the start of `main()`, behind `R113_GIL_SWITCH_US` (default 500). Hypothesis: the training thread waits up to Python's 5 ms interval for the loader and host-memory threads, which would explain the 36 ms of forward idle in `prof113-01`. Result: no change. The idle is not GIL timeslicing.

## NKI dispatch memoization

`Kernel.__getitem__` (a new frozen dataclass per `kernel[2]`) and `nki.framework.kernel.wrap_nki_to_torch_hop` (`inspect.signature`, registration and a new caller per call) cached per kernel object, with the library path kept while `torch.compiler.is_compiling()`. Basis: `pyprof113-01` put about 30% of the NKI launch path in `wrap_nki_to_torch_hop`. Result: identical losses and no step-time change, so the stalls before each block's QKV kernel are not Python launch overhead either. The patch (anchored edits applied by `port113.py` at the time):

```python

edit("NKI dispatch memoization (definition)",
     'HEAD_CHUNKS = int(os.environ.get("R110_HEAD_CHUNKS", "1"))   # (113) c11-01 setting as the default: the official launch has no environment\n',
     'HEAD_CHUNKS = int(os.environ.get("R110_HEAD_CHUNKS", "1"))   # (113) c11-01 setting as the default: the official launch has no environment\n'
     + """# (113) NKI_MEMO (R113_NKI_MEMO; 0 keeps the library's per-call work). prof113-01 showed the device idling 36 ms per forward and
# 23 ms per backward while the training thread launched ~220 NKI kernels per update; pyprof113-01 put ~30% of the launch path in
# `wrap_nki_to_torch_hop` (inspect.signature, kernel registration and a new caller object on every call) and a further share in
# `Kernel.__getitem__` (a new frozen dataclass for every `kernel[2]`). Both results depend only on the (immutable) kernel and the
# frontend class, so they are computed once per kernel object. Host scheduling only: the same graphs and arguments reach the device.
NKI_MEMO = int(os.environ.get("R113_NKI_MEMO", "1"))


def _memoize_nki_dispatch() -> None:
    try:
        import nki.framework.kernel as nki_kernel
    except ImportError:   # CPU fixtures without the NKI framework launch no kernels; nothing to memoize
        return
    if getattr(nki_kernel, "_r113_memoized", False):
        return
    original_getitem, original_wrap = nki_kernel.Kernel.__getitem__, nki_kernel.wrap_nki_to_torch_hop
    getitem_cache: dict = {}
    wrap_cache: dict = {}

    def getitem(self, lnc):
        if torch.compiler.is_compiling():   # tracing keeps the library's own path, so compiled graphs are unchanged
            return original_getitem(self, lnc)
        hit = getitem_cache.get((id(self), lnc))
        if hit is None:
            hit = getitem_cache[(id(self), lnc)] = (self, original_getitem(self, lnc))   # keeps `self` alive: ids stay unique
        return hit[1]

    def wrap(kernel, **kwargs):
        if torch.compiler.is_compiling():
            return original_wrap(kernel, **kwargs)
        key = (id(kernel), tuple(sorted(kwargs.items())))
        hit = wrap_cache.get(key)
        if hit is None:
            hit = wrap_cache[key] = (kernel, original_wrap(kernel, **kwargs))
        return hit[1]

    nki_kernel.Kernel.__getitem__ = getitem
    nki_kernel.wrap_nki_to_torch_hop = wrap
    nki_kernel._r113_memoized = True


""")

edit("NKI dispatch memoization (call at the start of main)",
     'def main() -> None:\n    parser = argparse.ArgumentParser(description="Phase 2 baseline")\n',
     'def main() -> None:\n    if NKI_MEMO:\n        _memoize_nki_dispatch()   # (113) see NKI_MEMO\n    parser = argparse.ArgumentParser(description="Phase 2 baseline")\n')
```
