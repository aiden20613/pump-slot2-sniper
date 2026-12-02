#!/bin/sh
cd /root/aiden-bot/research/exits3
cat jobs.txt | NT=2 xargs -P 3 -L 1 sh -c '/root/skadoosh-pump/.venv/bin/python wf3.py $0 $1 >> cache/wf_$0_$1.log 2>&1'
echo finished > cache/wf_done.txt
