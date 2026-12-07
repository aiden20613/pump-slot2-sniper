#!/bin/bash
# usage: run_wf.sh FIRST_WID N   (workers poll tasks.txt until cache/STOP)
cd /root/aiden-bot/research/facspec
for w in $(seq $1 $(($1+$2-1))); do NT=${NT:-2} /root/skadoosh-pump/.venv/bin/python wf.py tasks.txt $w > logs/wf_$w.log 2>&1 & sleep 10; done
wait
