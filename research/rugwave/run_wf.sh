#!/bin/sh
# 2 workers x 2 LightGBM threads (inside one 400% / 8G scope). Seeds 1,2 first, then 3,4.
cd /root/aiden-bot/research/rugwave
PY=/root/skadoosh-pump/.venv/bin/python
( for s in 1 3; do $PY wf.py F1 $s >> wf_a.log 2>&1; $PY wf.py F1M $s >> wf_a.log 2>&1; done ) &
( for s in 2 4; do $PY wf.py F1 $s >> wf_b.log 2>&1; $PY wf.py F1M $s >> wf_b.log 2>&1; done ) &
wait
echo finished > wf_done.txt
