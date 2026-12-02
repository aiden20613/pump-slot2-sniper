#!/bin/bash
cd /root/aiden-bot/research/bundles
for d in 2026-11-10 2026-11-16 2026-11-17 2026-11-18; do
  systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=3G nice -n 19 /root/skadoosh-pump/.venv/bin/python bundle_extract.py $d > log-$d.txt 2>&1 &
done
wait
grep -vih warn log-*.txt
