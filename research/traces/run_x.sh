#!/bin/bash
cd /root/aiden-bot/research/traces
systemd-run --scope --quiet -p CPUQuota=500% -p MemoryMax=10G nice -n 19 env NP=5 /root/skadoosh-pump/.venv/bin/python tx.py extract $(cat files.txt) > /root/.hermes/cache/scratch/traces/x.log 2>&1
echo done >> /root/.hermes/cache/scratch/traces/x.log
