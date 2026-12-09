# (150) CPU main() runner used for package-vs-source checks (copied from session a0d9c400 scratchpad pkgmain/runner.py, 2026-11-02).
# Env: XB_SRC=train file, XB_DEPTH, XB_EMBD, XB_HOSTMEM=1 (all heads, 8192-row tables), XB_PIN=1. Args: OUT_DIR STEPS

import importlib.util
import os
import sys
import torch
src, out, steps = os.environ["XB_SRC"], sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("trainmod", src)
m = importlib.util.module_from_spec(spec); sys.modules["trainmod"] = m; spec.loader.exec_module(m)
orig = m.build_config
m.build_config = lambda depth=None, n_embd=None: orig(depth=int(os.environ.get("XB_DEPTH", "2")), n_embd=int(os.environ.get("XB_EMBD", "128")))
if os.environ.get("XB_HOSTMEM") == "1":   # 2 small hashed heads (bigram, trigram) of 8192 rows
    m.HOSTMEM_ROWS = 8192; m.HOSTMEM_PRIME = 8179   # (150 pkg test) all configured heads, tiny tables
else:
    m.HOSTMEM_HEADS = ()
if os.environ.get("XB_HOSTMEM") == "1":   # the host tables after the last update, before close (pin vs unpinned)
    import hashlib
    _drain = m.HostMemory.drain
    def _drain_and_hash(self):
        _drain(self)
        h, nz = hashlib.sha256(), 0
        for t in (self._state, self._shadow, self._mirror, self._wq, self._ws):   # every table tensor of this mode
            if t is not None:
                f = t.contiguous().view(-1).view(torch.uint8)
                h.update(f.numpy().tobytes())
                nz += int((f != 0).sum())
        print(f"HMSTATE {h.hexdigest()} nonzero {nz} pinned {self._stage is not None}", flush=True)
    m.HostMemory.drain = _drain_and_hash
    _init = m.GPT.init_weights
    def _init_gain(self):   # zero-initialised gains give the rows no gradient: start them at 0.5 so the tables train
        _init(self)
        with torch.no_grad():
            for blk in self.transformer.h:
                if blk.attn.mem_gain is not None:
                    blk.attn.mem_gain.fill_(0.5)
    m.GPT.init_weights = _init_gain
if os.environ.get("XB_PIN") == "1":   # CPU stand-ins for the pinned buffers (the parity / staging logic is the same)
    m.PIN149 = "1"
    m._pin149_buffers = lambda e_, d_, device: ([torch.zeros((e_, d_), dtype=torch.bfloat16) for _ in range(2)],
                                                [torch.zeros((e_, d_), dtype=torch.bfloat16) for _ in range(m.HOSTMEM_SLOTS)])
sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", "1", "--device-batch-size", "2",
            "--global-batch-tokens", str(2 * m.SEQ_LEN), "--num-steps", steps, "--max-train-seconds", "3000", "--out-dir", out]
m.main()
