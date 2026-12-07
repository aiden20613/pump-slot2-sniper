#!/bin/bash
cd /root/aiden-bot/research/fastrug
PY=/root/skadoosh-pump/.venv/bin/python
H=""
for s in 1 2; do for v in OLD:H:none MACH:H:none GEN:H:none GEN:H:hl24 GEN:H:hl6 GEN:H:w3d; do H="$H,$v:$s"; done; done
NT=1 NPROC=5 PER=2026-11-20..2026-12-02 systemd-run --scope --quiet -p CPUQuota=500% -p MemoryMax=10G nice -n 19 $PY hourly.py ${H:1} > logs/w1_hourly.log 2>&1 &
N=""
for s in 1 2 3 4; do for v in OLD:N:none MACH:N:none GEN:N:none OLD:D0:none GEN:D0:none; do N="$N,$v:$s"; done; done
NT=1 NPROC=1 ROUNDS=300 PER=2026-11-20..2026-12-02 systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=3G nice -n 19 $PY hourly.py ${N:1} > logs/w1_nightly.log 2>&1 &
wait
echo W1_DONE
