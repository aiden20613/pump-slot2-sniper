#!/bin/bash
# Nightly F1FIX ('V1F', research/f1fix) model for aiden-live (F1FIX_MODEL), meant for pm2 app aiden-f1fix (NOT started yet,
# see research/f1fix/DEPLOY.md) at 18:58 server time (CST), after aiden-fac (18:52): it waits until models-live/fac.json holds
# LAST's factory model (the cache pipeline-fac/cache it reads is then complete), trains V1F (seed 1, ~2-3 min, ~4 GB) and
# installs models-live/f1fix.txt + f1fix.json (hot-reloaded by aiden-live; only logged while F1FIX_MODEL=0).
# Nothing to do when models-live/ already holds LAST's model (pm2 also runs it once when started).
set -euo pipefail
cd /root/aiden-bot
export OMP_NUM_THREADS=1
exec /root/skadoosh-pump/.venv/bin/python learner/f1fix_daily.py --install "$@"
