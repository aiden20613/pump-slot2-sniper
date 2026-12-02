#!/bin/bash
cd /root/aiden-bot/research/traces
while [ $(ls /root/.hermes/cache/scratch/traces/scores/ | grep -c "^A_s[1234]_") -lt 116 ]; do sleep 20; done
systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=3G nice -n 19 ./job.sh NT=2 rc.py A 1 2 3 4
echo RCA_DONE >> /root/.hermes/cache/scratch/traces/logs/run.log
