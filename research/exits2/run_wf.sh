#!/bin/sh
# 3 workers x 2 LightGBM threads inside one capped scope; A and D first (Aiden's idea, 5-min near-winner), then B, C.
cd /root/aiden-bot/research/exits2
printf 'A 1\nD 1\nA 2\nD 2\nB 1\nC 1\nB 2\nC 2\n' | xargs -P 3 -L 1 sh -c '/root/skadoosh-pump/.venv/bin/python wf2.py $0 $1 >> /root/.hermes/cache/scratch/exits2/wf_$0_$1.log 2>&1'
echo finished > /root/.hermes/cache/scratch/exits2/wf_done.txt
