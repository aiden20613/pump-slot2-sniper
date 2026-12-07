#!/bin/bash
# 4 workers x 2 threads under one 600%/10G scope (unit facgate-wf); workers keep polling tasks.txt until cache/STOP exists
cd /root/aiden-bot/research/facgate
for w in 1 2 3 4; do NT=2 /root/skadoosh-pump/.venv/bin/python wf.py tasks.txt $w > logs/wf_$w.log 2>&1 & sleep 15; done
wait
