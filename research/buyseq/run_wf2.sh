#!/bin/bash
cd /root/aiden-bot/research/buyseq
N=${1:-8}
for i in $(seq 1 $N); do NT=1 nice -n 19 /root/skadoosh-pump/.venv/bin/python wf2.py ${TASKS:-tasks2.txt} $i > logs/wf2_$i.log 2>&1 & sleep 8; done
wait
