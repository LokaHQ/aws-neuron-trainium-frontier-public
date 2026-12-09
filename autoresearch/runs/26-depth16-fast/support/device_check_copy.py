"""Single-core device check of the packed optimizer's per-step live refresh copy at 9 and 16 blocks.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/26-depth16-fast/support/device_check_copy.py
After the Muon all-gather, PackedAnvilAdamW refreshes every live weight with one eager
`live.copy_(gathered[:count * chunk])` (bf16 -> fp32): 94M elements at 9 blocks and 170M at
16 blocks. This repeats that copy on the device with known values, plus the one-time setup
copies into the live buffer, and reports which chunks differ from the host reference.
Diagnostic only: no training, checkpoint or scorer.
"""
from __future__ import annotations

import json

import torch
import torch_neuronx  # noqa: F401  (registers the neuron device)

CHUNK = 3_145_728
WORLD = 64


def case(count: int, dev) -> dict:
    gen = torch.Generator().manual_seed(count)
    host = torch.randn(WORLD * CHUNK, generator=gen).to(torch.bfloat16)
    gathered = host.to(dev)
    live = torch.zeros(count * CHUNK, dtype=torch.float32, device=dev)
    live.copy_(gathered[:count * CHUNK])
    got = live.cpu()
    want = host[:count * CHUNK].float()
    bad = [c for c in range(count) if not torch.equal(got[c * CHUNK:(c + 1) * CHUNK], want[c * CHUNK:(c + 1) * CHUNK])]
    # The setup path: per-parameter copies into a zeroed live buffer, then a full read back.
    live2 = torch.zeros(count * CHUNK, dtype=torch.float32, device=dev)
    src = torch.randn(count * CHUNK, generator=gen)
    for c in range(count):
        live2[c * CHUNK:(c + 1) * CHUNK].copy_(src[c * CHUNK:(c + 1) * CHUNK].to(dev))
    bad_setup = [c for c in range(count) if not torch.equal(live2.cpu()[c * CHUNK:(c + 1) * CHUNK],
                                                            src[c * CHUNK:(c + 1) * CHUNK])]
    return {"chunks": count, "live_bytes": count * CHUNK * 4, "refresh_bad_chunks": bad,
            "setup_bad_chunks": bad_setup}


def main() -> None:
    dev = torch.device("neuron")
    result = {f"chunks{count}": case(count, dev) for count in (30, 54)}
    print("COPYCHECK " + json.dumps(result))


if __name__ == "__main__":
    main()
