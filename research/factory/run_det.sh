#!/bin/bash
# run det.py jobs capped: one scope per job (an OOM kills only that job). usage: run_det.sh "POP VAR SEEDS..." ...
cd /root/aiden-bot/research/factory
L=/root/.hermes/cache/scratch/factory/logs; mkdir -p $L
for j in "$@"; do
  n=$(echo $j | tr ' ' '_')
  systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=5G nice -n 19 env NT=2 /root/skadoosh-pump/.venv/bin/python det.py $j > $L/det_$n.log 2>&1 &
done
wait
echo all done
