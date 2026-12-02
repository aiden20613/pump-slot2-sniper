#!/bin/sh
# Waits for tonight's export (pipeline/launches/2026-11-23.parquet, ~00:40 UTC), then scores Nov 23 for base/F1/F2
# (4 seeds; existing days are skipped), re-runs the grid and the live-window comparison for today's losing period.
set -e
cd /root/aiden-bot/research/rugmem
for i in $(seq 1 180); do [ -f /root/aiden-bot/pipeline/launches/2026-11-23.parquet ] && break; sleep 20; done
sleep 60
PY=/root/skadoosh-pump/.venv/bin/python
CAP="systemd-run --scope -q -p CPUQuota=200% -p MemoryMax=6G nice -n 19"
$CAP $PY build.py > build_nov23.log 2>&1
for v in base F1; do $CAP $PY wf.py $v 1 2 3 4 > wf_${v}_nov23.log 2>&1; done
VARS=base,F1 $CAP $PY eval.py > eval_nov23.log 2>&1 || true
$CAP /root/.hermes/venvs/img/bin/python today_drop_bt.py > today_drop_bt.log 2>&1
echo finished
