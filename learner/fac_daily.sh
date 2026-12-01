#!/bin/bash
# Nightly factory detector for aiden-live (FAC_MODEL), run by pm2 as aiden-fac at 18:52 server time (CST), after aiden-f1
# (18:42) and aiden-rug (18:47); it waits for F1's model of LAST. Incremental relay extraction into pipeline-fac/cache,
# then installs models-live/fac_state.bin, fac.txt, fac.json (hot-reloaded by aiden-live; ignored with FAC_MODEL=0 except
# for the fac_p shadow log).
set -euo pipefail
cd /root/aiden-bot
export OMP_NUM_THREADS=4
exec /root/skadoosh-pump/.venv/bin/python learner/fac_daily.py --install "$@"
