"""Snapshot Neuron sysfs device-memory counters (read-only) for all devices/cores into a JSON file.

Usage: python3 autoresearch/runs/25-depth16/support/memory_snapshot.py <output.json>
Taken during training at 2026-10-12T06:18:03Z (about 60 s before the end of probe-1800-01) as
artifacts/probe-1800-01-device-memory.json; this copy only reflows the imports for lint.
"""
import json
import sys
import time
from pathlib import Path

root = Path('/sys/devices/virtual/neuron_device')
out = {"utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), "cores": {}}
for dev in sorted(root.glob('neuron[0-9]*'), key=lambda p: int(p.name[6:])):
    for core in sorted(dev.glob('neuron_core[0-9]*'), key=lambda p: int(p.name[11:])):
        mem = core / 'stats/memory_usage/device_mem'
        rec = {}
        for item in sorted(mem.iterdir()):
            if item.is_file():
                rec[item.name] = int(item.read_text().split()[0])
            else:
                rec[item.name] = {f.name: int(f.read_text().split()[0]) for f in sorted(item.iterdir()) if f.is_file()}
        out["cores"][f"{dev.name}/{core.name}"] = rec
peaks = [v.get("peak", 0) for v in out["cores"].values()]
out["max_peak_bytes"] = max(peaks)
out["max_peak_gib"] = round(max(peaks) / 2**30, 3)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
print(out["utc"], "max peak GiB", out["max_peak_gib"], "cores", len(peaks))
print(json.dumps(out["cores"]["neuron0/neuron_core4"])[:600])
