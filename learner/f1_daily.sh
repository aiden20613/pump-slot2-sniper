#!/bin/bash
# Nightly F1 learner for the LIVE bot aiden-live (LIVE_MODEL=f1), run by pm2 as aiden-f1 at 18:42 server time (CST)
# inside `systemd-run --scope -p CPUQuota=400% -p MemoryMax=8G nice -n 19` (see ecosystem.config.js), separate from
# aiden-export / learner/daily.py (the paper pipeline is untouched). Waits for the paper export of LAST, trains F1
# (fp's 81 inputs + 16 fast rug-memory inputs) and installs models-live/f1.txt + f1.json (aiden-live hot-reloads them).
# Nothing to do when models-live/ already holds LAST's model (pm2 also runs it once when started).
set -euo pipefail
cd /root/aiden-bot
export OMP_NUM_THREADS=4
exec /root/skadoosh-pump/.venv/bin/python learner/f1_daily.py --install "$@"
