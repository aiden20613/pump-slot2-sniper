#!/bin/sh
# seeds 3,4 for the 4 retrained rules (D first: closest to BASE)
cd /root/aiden-bot/research/exits2
printf 'D 3\nD 4\nA 3\nA 4\nC 3\nC 4\nB 3\nB 4\n' | xargs -P 3 -L 1 sh -c '/root/skadoosh-pump/.venv/bin/python wf2.py $0 $1 >> /root/.hermes/cache/scratch/exits2/wf_$0_$1.log 2>&1'
echo finished > /root/.hermes/cache/scratch/exits2/wf34_done.txt
