#!/bin/bash
# extend the factory detector to 29 Nov (copies of research/factory pipeline, outputs in scratch/protect/fac)
cd /root/aiden-bot/research/protect/fac
PY=/root/skadoosh-pump/.venv/bin/python; L=/root/.hermes/cache/scratch/protect/fac/logs
CAP="systemd-run --scope --quiet -p CPUQuota=400% -p MemoryMax=8G nice -n 19"
FILES="$(ls /root/pump-feed/data/frames/2026-11-29/relay-??.ndjson.gz) /root/pump-feed/data/frames/2026-11-30/relay-00.ndjson.gz"
date -u; $CAP $PY xr.py targets > $L/targets.log 2>&1 || exit 1
date -u; $CAP env NP=4 $PY xr.py rugs $FILES > $L/rugs.log 2>&1
date -u; $CAP env NP=4 $PY xr.py tx $FILES > $L/tx.log 2>&1
date -u
$CAP $PY labels.py > $L/labels.log 2>&1 &
$CAP $PY traces.py > $L/traces.log 2>&1 &
$CAP $PY build_f1.py > $L/build_f1.log 2>&1 &
wait; date -u
$CAP $PY feats2.py > $L/feats2.log 2>&1 &
$CAP env NT=2 DAYS=2026-11-29 $PY wf.py F1 1 2 3 4 > $L/wf.log 2>&1 &
wait; date -u
$CAP env NT=2 PRED=2026-11-29 $PY det.py busy full 1 2 3 4 > $L/det.log 2>&1
date -u; echo ALLDONE
