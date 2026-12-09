#!/usr/bin/env bash
# Run 146 fresh 14,400 s XOLT v3 run, attempt full-14400-xolt3r-NN: support/run_attempt.sh in full mode. Refuses without
# artifacts/ORDER-146-FULL-20261101T024450Z.md (the user’s conditional order for ONE four-hour run) and the written
# go/no-go artifacts/go-nogo-full-14400-xolt3r-NN.md ("DECISION: GO" with the exact train.py and xolt3r.env sha256), and
# after any earlier full-14400-xolt3r attempt that started training. Same environment file, guards and both scorers as the
# probe. Predeclared in artifacts/experiment-plan.json. Usage: run_full.sh [NN]   (NN defaults to 01 and must be unused)
set -euo pipefail
exec bash "$(dirname "$(readlink -f "$0")")/run_attempt.sh" full "$@"
