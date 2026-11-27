#!/bin/bash
# Nightly rug-factory model for aiden-live (RUG_MODEL=1), run by pm2 as aiden-rug at 18:47 server time (CST), after
# aiden-f1 (it waits for F1's model of LAST). Installs models-live/rug_seen.bin, rug.txt, rug.json (hot-reloaded).
set -euo pipefail
cd /root/aiden-bot
export OMP_NUM_THREADS=4
exec /root/skadoosh-pump/.venv/bin/python learner/rug_daily.py --install "$@"
