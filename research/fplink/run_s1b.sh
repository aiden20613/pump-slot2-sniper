#!/bin/bash
cd /root/aiden-bot/research/fplink
PY=/root/skadoosh-pump/.venv/bin/python
for w in 1 2; do LINKTAG=dummy NT=2 OMP_NUM_THREADS=2 systemd-run --scope --quiet -p CPUQuota=400% -p MemoryMax=5G nice -n 19 $PY wf.py fp$w logs/tasks_fp1.txt > logs/wf_fp$w.log 2>&1 & done
for N in 10 100 1000000; do systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=5G nice -n 19 $PY link.py $N > logs/link_$N.log 2>&1; done
wait
