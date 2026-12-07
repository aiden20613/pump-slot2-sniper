#!/bin/bash
cd /root/aiden-bot/research/traps
PY=/root/skadoosh-pump/.venv/bin/python
NT=2 $PY wf_1204.py V1F:2 B:2 > logs/wf1204_2.log 2>&1 &
NT=2 $PY wf_1204.py V1F:3 B:3 > logs/wf1204_3.log 2>&1 &
NT=2 $PY wf_1204.py V1F:4 B:4 > logs/wf1204_4.log 2>&1 &
wait
