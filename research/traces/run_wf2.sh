#!/bin/bash
# second queue: starts when the A seed-1 job (own scope) has finished
cd /root/aiden-bot/research/traces
while pgrep -f "[w]f.py A 1" > /dev/null; do sleep 20; done
systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=3500M nice -n 19 xargs -P 1 -L 1 ./job.sh < jobs2.txt
echo ALLDONE2 >> /root/.hermes/cache/scratch/traces/logs/run.log
