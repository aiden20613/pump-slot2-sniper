#!/bin/bash
# FULL stage: 6 nightly workers (task queue tasks.txt, NT=1) + 2 hourly jobs (V2, V3 seed 1, 29 Nov warm-up -> 2 Dec 13:00)
cd /root/aiden-bot/research/f1fix
PY=/root/skadoosh-pump/.venv/bin/python
H0=1795910400 NT=1 $PY hourly.py V2 1 > logs/hr_V2_1.log 2>&1 &
sleep 30
H0=1795910400 NT=1 $PY hourly.py V3 1 > logs/hr_V3_1.log 2>&1 &
sleep 30
cat tasks.txt | xargs -P 6 -L 1 bash -c 'sleep $((RANDOM % 40)); NT=1 DAYS=$2 '$PY' wf.py $0 $1 >> logs/wf_$0_$1.log 2>&1'
wait; echo FULL_DONE
