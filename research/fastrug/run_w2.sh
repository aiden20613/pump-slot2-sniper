#!/bin/bash
cd /root/aiden-bot/research/fastrug
PY=/root/skadoosh-pump/.venv/bin/python
for per in 2026-11-26..2026-11-28 2026-11-29..2026-12-02; do
  NT=1 NPROC=4 PER=$per systemd-run --scope --quiet -p CPUQuota=400% -p MemoryMax=6G nice -n 19 $PY hourly.py OLD:H:none:1,GEN:H:hl24:1,OLD:H:none:2,GEN:H:hl24:2 > logs/w2_$per.log 2>&1 &
done
NT=1 NPROC=1 ROUNDS=300 PER=2026-11-26..2026-12-02 systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=3G nice -n 19 $PY hourly.py OLD:N:none:2 > logs/w2_nightly.log 2>&1 &
wait; echo W2_DONE
