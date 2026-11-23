#!/bin/bash
cd /root/.hermes/cache/scratch/pf
exec systemd-run --scope --quiet -p CPUQuota=400% -p MemoryMax=8G nice -n 19 /usr/bin/time -v /root/aiden-bot/target-research/release/aiden-paper --cold --no-models --research --out raw --stop-after-us 1795046700000000 --replay $(cat files.txt)
