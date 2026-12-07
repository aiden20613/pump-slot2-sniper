#!/bin/bash
# feature build chain after xd.py (one capped scope, run sequentially)
set -e
cd /root/aiden-bot/research/nonsol-newmodels
PY=/root/skadoosh-pump/.venv/bin/python
t() { echo "[$(date -u +%H:%M:%S)] $*"; }
: 
: 
t build; $PY build_feats.py new hist rw xa > logs/build_feats.log 2>&1
t gfeat; $PY gfeat.py > logs/gfeat.log 2>&1
t det; NT=3 $PY det.py S_DET > logs/det_S.log 2>&1
NT=3 $PY det.py N_DET > logs/det_N.log 2>&1
NT=3 $PY det.py P_DET > logs/det_P.log 2>&1
t prevalence; $PY prevalence.py > logs/prevalence.log 2>&1
t done
