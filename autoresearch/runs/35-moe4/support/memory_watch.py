"""Sample the Neuron driver's per-core device-memory counters while a run is active (read-only sysfs).

Usage: python3 autoresearch/runs/35-moe4/support/memory_watch.py OUT.json [--interval 3]   (stop with SIGTERM/SIGINT)
Writes OUT.json on exit: the maximum over time of the largest per-core `total` (current allocation) and of the
sticky `peak`, plus the sample count. The driver's `peak` survives earlier processes, so only a `total` maximum
is attributable to the run being watched; it is a sampled lower bound of the true transient peak.
"""
import json
import signal
import sys
import time
from pathlib import Path

root = Path('/sys/devices/virtual/neuron_device')
cores = [c / 'stats/memory_usage/device_mem' for d in sorted(root.glob('neuron[0-9]*'))
         for c in sorted(d.glob('neuron_core[0-9]*'))]
interval = float(sys.argv[sys.argv.index('--interval') + 1]) if '--interval' in sys.argv else 3.0
out = Path(sys.argv[1])
state = {"samples": 0, "max_total_bytes": 0, "max_peak_bytes": 0, "max_total_gib": 0.0, "first_utc": None}
stop = []
signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
signal.signal(signal.SIGINT, lambda *a: stop.append(1))


def read(path: Path) -> int:
    try:
        return int(path.read_text().split()[0])
    except (OSError, ValueError):
        return 0


while not stop:
    totals = [read(c / 'total') for c in cores]
    peaks = [read(c / 'peak') for c in cores]
    state["samples"] += 1
    state["max_total_bytes"] = max(state["max_total_bytes"], max(totals))
    state["max_peak_bytes"] = max(state["max_peak_bytes"], max(peaks))
    state["first_utc"] = state["first_utc"] or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    time.sleep(interval)
state["max_total_gib"] = round(state["max_total_bytes"] / 2**30, 3)
state["max_peak_gib"] = round(state["max_peak_bytes"] / 2**30, 3)
state["last_utc"] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
out.write_text(json.dumps(state, indent=1) + "\n")
print(json.dumps(state))
