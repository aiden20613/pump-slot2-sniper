#!/bin/bash
# paper-model workers: each in its own 200%/3G scope (NT=2). usage: run_paper.sh N_START N_END
cd /root/aiden-bot/research/link_all
for w in $(seq $1 $2); do NT=2 OMP_NUM_THREADS=2 systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=3G nice -n 19 /root/skadoosh-pump/.venv/bin/python wf_paper.py tasks_paper.txt $w > logs/wf_p$w.log 2>&1 & sleep 5; done
wait
