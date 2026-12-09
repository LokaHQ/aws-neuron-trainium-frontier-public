"""Run 113: anchored edits to run 110's source (run 104 + C1/C2/C4 + C11 switches).

Usage: python3 -I port113.py SRC DST   (fails unless every anchor matches exactly once)
"""
import hashlib
import sys

EDITS = []


def edit(name, old, new):
    EDITS.append((name, old, new))


edit("publish_masters reuses the dead gradient buffer",
     '''            full = torch.empty(world * mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
            self._all_gather(full, src)
            mu["live"].copy_(full[:mu["count"] * mu["chunk"]])
''',
     '''            # (113) Gather into the dead gradient buffer instead of allocating a fresh world * chunk tensor: that
            # allocation is what failed at the end of run 104's official four-hour run (sub-b1958898, "Failed to
            # allocate nrt tensor") and was retried 108 times at the end of probe-1800-03. Training is over, so the
            # buffer holds nothing needed; the gathered values are unchanged.
            gbuf = mu.get("grads_buf")
            if gbuf is not None and gbuf.dtype == mu["live"].dtype and gbuf.numel() == world * mu["chunk"]:
                full = gbuf
            else:
                full = torch.empty(world * mu["chunk"], dtype=mu["live"].dtype, device=mu["live"].device)
            self._all_gather(full, src)
            mu["live"].copy_(full[:mu["count"] * mu["chunk"]])
''')

edit("free cached blocks before the finalization gathers",
     '''    # Final sample, blend and gathers all remain inside the charged training clock.
    late_ema.update(step - 1, synced_progress, force=True)
''',
     '''    if device.type == "neuron":
        # (113) Return the allocator's free blocks to the runtime before the finalization gathers: the runtime, not
        # the cache, hits the HBM limit, and sub-b1958898 failed an allocation here. Outside the training step.
        torch.neuron.synchronize()
        torch.neuron.empty_cache()
    # Final sample, blend and gathers all remain inside the charged training clock.
    late_ema.update(step - 1, synced_progress, force=True)
''')

edit("C11 defaults baked in (the official launch passes no environment)",
     'HEAD_CHUNKS = int(os.environ.get("R110_HEAD_CHUNKS", "4"))',
     'HEAD_CHUNKS = int(os.environ.get("R110_HEAD_CHUNKS", "1"))   # (113) c11-01 setting as the default: the official launch has no environment')

edit("C11 saved-hidden default",
     'MOE_SAVE_HIDDEN_LAYERS = int(os.environ.get("R110_SAVE_HIDDEN", "4"))',
     'MOE_SAVE_HIDDEN_LAYERS = int(os.environ.get("R110_SAVE_HIDDEN", "11"))')


def main(src, dst):
    text = open(src, encoding="utf-8").read()
    for name, old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"anchor for {name!r} matched {text.count(old)} times")
        text = text.replace(old, new)
    open(dst, "w", encoding="utf-8").write(text)
    print("source", hashlib.sha256(open(src, "rb").read()).hexdigest()[:16], "->", hashlib.sha256(text.encode()).hexdigest()[:16],
          f"({len(EDITS)} edits)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
