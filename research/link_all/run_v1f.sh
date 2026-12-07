#!/bin/bash
# V1F workers: each in its own 200%/3.5G scope (NT=2 like facgate). usage: run_v1f.sh N_START N_END
cd /root/aiden-bot/research/link_all
for w in $(seq $1 $2); do NT=2 OMP_NUM_THREADS=2 systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=3500M nice -n 19 /root/skadoosh-pump/.venv/bin/python wf_v1f.py tasks_v1f.txt $w > logs/wf_v$w.log 2>&1 & sleep 20; done
wait
