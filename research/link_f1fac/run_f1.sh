#!/bin/bash
# F1 workers, each own scope 200%/3G. usage: run_f1.sh N_START N_END
cd /root/aiden-bot/research/link_f1fac
for w in $(seq $1 $2); do NT=2 OMP_NUM_THREADS=2 systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=3G nice -n 19 /root/skadoosh-pump/.venv/bin/python wf_f1.py tasks_f1.txt $w > logs/wf_f$w.log 2>&1 & sleep 5; done
wait
