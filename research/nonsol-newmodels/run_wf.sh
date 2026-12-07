#!/bin/bash
# N workers (1 LightGBM thread each), each in its own capped scope (100% CPU, 2.9G); tasks.txt priority order
cd /root/aiden-bot/research/nonsol-newmodels
W0=$1; N=$2
for w in $(seq $W0 $((W0+N-1))); do
  systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=3300M nice -n 19 env NT=1 /root/skadoosh-pump/.venv/bin/python wf.py tasks.txt $w >> logs/wf_w$w.log 2>&1 &
  sleep 5
done
wait
