#!/bin/bash
cd /root/aiden-bot/research/diversify
PY=/root/skadoosh-pump/.venv/bin/python
for w in 0 1 2 3; do NT=1 OMP_NUM_THREADS=1 $PY wf_ext.py $w 4 > logs/ext_$w.log 2>&1 & done
wait
echo ALLDONE >> logs/ext_done.txt
