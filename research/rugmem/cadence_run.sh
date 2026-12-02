#!/bin/sh
# two capped jobs: (A) 24/12/6 h x seeds 1,2 from Oct 30; (B) 3 h x seeds 1,2 from Oct 30, then 1 h x seed 1 from Nov 17
cd /root/aiden-bot/research/rugmem
PY=/root/skadoosh-pump/.venv/bin/python
CAP="systemd-run --scope -q -p CPUQuota=200% -p MemoryMax=6G nice -n 19"
( for k in 24 12 6; do $CAP $PY cadence.py $k 1 2; done > cad_A.log 2>&1 ) &
( $CAP $PY cadence.py 3 1 2 > cad_B.log 2>&1; $CAP $PY cadence.py 1 1 --from 2026-11-17 >> cad_B.log 2>&1 ) &
wait
echo all done
