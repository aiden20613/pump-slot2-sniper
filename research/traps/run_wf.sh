#!/bin/bash
cd /root/aiden-bot/research/traps
for w in 1 2 3; do NT=2 /root/skadoosh-pump/.venv/bin/python wf_b.py tasks.txt > logs/wf_$w.log 2>&1 & sleep 20; done
wait
