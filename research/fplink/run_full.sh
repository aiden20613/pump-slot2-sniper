#!/bin/bash
cd /root/aiden-bot/research/fplink
for w in 1 2 3 4; do LINKTAG=best NT=2 OMP_NUM_THREADS=2 systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=3500M nice -n 19 /root/skadoosh-pump/.venv/bin/python wf.py f$w logs/tasks_full.txt > logs/wf_f$w.log 2>&1 & done
wait
echo ALLDONE > logs/full_done.txt
