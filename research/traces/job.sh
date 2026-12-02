#!/bin/bash
# run one job line from jobs.txt: [DAYS=...] script args...
cd /root/aiden-bot/research/traces
line="$*"; envs=""; set -- $line
while [[ "$1" == *=* ]]; do envs="$envs $1"; shift; done
log=/root/.hermes/cache/scratch/traces/logs/$(echo "$*" | tr ' .' '__').log
env NT=1 $envs /root/skadoosh-pump/.venv/bin/python "$@" >> $log 2>&1
echo "$(date -u +%H:%M:%S) finished: $line (exit $?)" >> /root/.hermes/cache/scratch/traces/logs/run.log
