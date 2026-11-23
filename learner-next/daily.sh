#!/bin/bash
# Daily learner for aiden-paper (PAPER ONLY), run by pm2 as aiden-export at 18:40 server time (CST) = 00:40 UTC,
# inside `systemd-run --scope -p CPUQuota=400% -p MemoryMax=8G nice -n 19` (see ecosystem.config.js).
# Replays pump-feed's relay recordings with our own engine (resuming from yesterday's saved state), writes the launch
# table, trains base / template / shape / copy / fp + ens (5 seeds, busy launches, top 1%) on days < LAST, takes the cutoffs from LAST, writes models-next/ and
# installs it into models/ (the bot hot-reloads meta.json). No skadoosh data or code: skadoosh's venv python is only
# used for its libraries (pandas, pyarrow, lightgbm). See learner/daily.py and README.md.
set -euo pipefail
cd /root/aiden-bot
export OMP_NUM_THREADS=4
exec /root/skadoosh-pump/.venv/bin/python learner/daily.py --install "$@"
