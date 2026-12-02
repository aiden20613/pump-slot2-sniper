#!/bin/sh
cd /root/aiden-bot/research/window
PY=/root/skadoosh-pump/.venv/bin/python
( for t in w7 w14 w21; do $PY wf_win.py $t 1 2 3 4 >> wf_a.log 2>&1; done ) &
( for t in h7 h14; do $PY wf_win.py $t 1 2 3 4 >> wf_b.log 2>&1; done ) &
( $PY wf_win.py w10 1 2 3 4 >> wf_c.log 2>&1 ) &
wait
echo finished > wf_done.txt
