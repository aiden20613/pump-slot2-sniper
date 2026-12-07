#!/bin/bash
cd /root/aiden-bot/research/fplink
PY=/root/skadoosh-pump/.venv/bin/python
for N in 10 30 100 1000000; do $PY link.py $N > logs/link_$N.log 2>&1 & done
for w in 1 2 3; do LINKTAG=dummy NT=1 OMP_NUM_THREADS=1 $PY wf.py fp$w logs/tasks_fp1.txt > logs/wf_fp$w.log 2>&1 & done
wait
