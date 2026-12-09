#!/usr/bin/env bash
# Retired in run 146 (2026-11-01 handoff, "Required repairs" 5): every produced checkpoint is scored by both pinned scorers,
# so the BPB-only copy of run 119's runner must not launch anything. Use run_probe.sh (or run_full.sh).
echo "run_probe_nocore.sh is retired in run 146: use support/run_probe.sh (both scorers)" >&2
exit 2
