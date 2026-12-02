#!/bin/bash
# two capped jobs: REFERENCE pooled-C retrain (2 threads, 200%/4.5G) + per-group models (2 threads, 200%/3.5G) = 400% / 8G total
cd /root/aiden-bot/research/nonsol-pergroup
PY=/root/skadoosh-pump/.venv/bin/python
(NTHREADS=2 systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=4500M nice -n 19 /usr/bin/time -f "%e s wall, peak RSS %M KB" $PY ref.py 11,22 > logs/ref.log 2>&1; echo done > logs/ref.done) &
(for s in 11 22; do NTHREADS=2 systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=3500M nice -n 19 /usr/bin/time -f "%e s wall, peak RSS %M KB" $PY groups.py G1,G2,G3 $s PUMP,xStocks,SPCX,TTWO,other > logs/groups_s$s.log 2>&1; done; echo done > logs/groups.done) &
wait
