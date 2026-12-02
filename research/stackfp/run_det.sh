#!/bin/bash
# detector seeds in 2 capped scopes (seeds "1 2" and "3 4"), then the live-check day (30 Nov, seed 1)
cd /root/aiden-bot/research/stackfp
PY=/root/skadoosh-pump/.venv/bin/python
systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=4G nice -n 19 env NT=1 OMP_NUM_THREADS=1 $PY det.py 1 2 >> logs/det_12.log 2>&1 &
systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=4G nice -n 19 env NT=1 OMP_NUM_THREADS=1 $PY det.py 3 4 >> logs/det_34.log 2>&1 &
wait
systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=4G nice -n 19 env NT=1 OMP_NUM_THREADS=1 LIVE=1 $PY det.py 1 >> logs/det_live.log 2>&1
echo det all done
