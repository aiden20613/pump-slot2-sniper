#!/bin/bash
# N workers of wf_bs.py in ONE named scope (buyseq-wf); resize with systemctl set-property --runtime buyseq-wf.scope
cd /root/aiden-bot/research/buyseq
N=${1:-2}
for i in $(seq 1 $N); do NT=${NT:-1} nice -n 19 /root/skadoosh-pump/.venv/bin/python wf_bs.py ${TASKS:-tasks.txt} $i > logs/wf_$i.log 2>&1 & done
wait
