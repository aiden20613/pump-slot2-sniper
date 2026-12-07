#!/bin/bash
# 6 workers x 1 LightGBM thread under one 600%/10G scope (sched-free shared queue in wf.py)
cd /root/aiden-bot/research/paper1
for w in 1 2 3 4 5 6; do
  NT=1 OMP_NUM_THREADS=1 /root/skadoosh-pump/.venv/bin/python wf.py $w > logs/wf_$w.log 2>&1 &
done
wait
echo ALLDONE > logs/wf_done.txt
