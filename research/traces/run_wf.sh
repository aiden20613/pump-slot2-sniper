#!/bin/bash
cd /root/aiden-bot/research/traces; mkdir -p /root/.hermes/cache/scratch/traces/logs
systemd-run --scope --quiet -p CPUQuota=300% -p MemoryMax=7G nice -n 19 xargs -P 2 -L 1 ./job.sh < ${1:-jobs.txt}
echo ALLDONE >> /root/.hermes/cache/scratch/traces/logs/run.log
