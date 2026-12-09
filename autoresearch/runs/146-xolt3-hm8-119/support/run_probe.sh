#!/usr/bin/env bash
# Run 146 fresh 1,800 s XOLT v3 integration probe, attempt probe-1800-xolt3r-NN: support/run_attempt.sh in probe mode
# (environment only from support/xolt3r.env, frozen source snapshot, launch guards, both pinned scorers).
# Predeclared in artifacts/experiment-plan.json. Usage: run_probe.sh [NN]   (NN defaults to 01 and must be unused)
set -euo pipefail
exec bash "$(dirname "$(readlink -f "$0")")/run_attempt.sh" probe "$@"
