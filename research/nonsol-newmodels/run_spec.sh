#!/bin/bash
# specialist chain + first predictions (after run_build.sh)
cd /root/aiden-bot/research/nonsol-newmodels
PY=/root/skadoosh-pump/.venv/bin/python
t() { echo "[$(date -u +%H:%M:%S)] $*"; }
t specfeat; $PY spec.py feat > logs/spec_feat.log 2>&1
for s in S_SPEC N_SPEC P_SPEC; do t $s; NT=1 $PY spec.py train $s 1 > logs/spec_${s}_1.log 2>&1; done
t pred; for s in N_ALL; do $PY pred.py $s 1 >> logs/pred.log 2>&1; done
t done
