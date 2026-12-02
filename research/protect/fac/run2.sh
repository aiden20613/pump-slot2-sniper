#!/bin/bash
# scratch/factory was pruned mid-run: re-extract x/ for all relay files, then traces, feats2, F1 scores 26-29 Nov, detector 28-29 Nov
cd /root/aiden-bot/research/protect/fac
PY=/root/skadoosh-pump/.venv/bin/python; L=/root/.hermes/cache/scratch/protect/fac/logs
CAP="systemd-run --scope --quiet -p CPUQuota=400% -p MemoryMax=8G nice -n 19"
date -u; $CAP env NP=4 $PY xr.py tx $(cat /root/aiden-bot/research/factory/files.txt) > $L/tx_all.log 2>&1
date -u
$CAP $PY traces.py > $L/traces.log 2>&1 &
$CAP $PY feats2.py > $L/feats2.log 2>&1 &
$CAP env NT=2 DAYS=2026-11-26,2026-11-27,2026-11-28,2026-11-29 $PY wf.py F1 1 > $L/wf1.log 2>&1 &
wait; date -u
$CAP env NT=2 PRED=2026-11-28,2026-11-29 $PY det.py busy full 1 > $L/det1.log 2>&1 &
$CAP env NT=2 DAYS=2026-11-26,2026-11-27,2026-11-28,2026-11-29 $PY wf.py F1 2 3 4 > $L/wf234.log 2>&1 &
wait; date -u; echo SEED1DONE
$CAP env NT=2 PRED=2026-11-28,2026-11-29 $PY det.py busy full 2 3 4 > $L/det234.log 2>&1
date -u; echo ALLDONE
