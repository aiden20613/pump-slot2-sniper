#!/bin/bash
# PARITY: our pipeline in SOL-only mode (cache_sol, launch tables <= 11-20) -> new inputs vs the SOL research matrix on 11-20
cd /root/aiden-bot/research/nonsol-newmodels
PY=/root/skadoosh-pump/.venv/bin/python
t() { echo "[$(date -u +%H:%M:%S)] $*"; }
: 
export FAC_CACHE=/root/aiden-bot/research/nonsol-newmodels/cache_sol FAC_LDIR=/root/aiden-bot/research/nonsol-newmodels/launches_sol FAC_LAST=2026-11-20
: 
: 
t new; $PY -c "
import sys, glob, os; sys.path.insert(0, '/root/aiden-bot/learner'); import f1fix_daily as L, pandas as pd
CS = os.environ['FAC_CACHE']; LF = sorted(f for f in glob.glob(os.environ['FAC_LDIR'] + '/*.parquet') if os.path.basename(f)[:10] <= '2026-11-20')
L.build_new(CS, LF).to_parquet(CS + '/newf.parquet')" > logs/par_new.log 2>&1
t cmp; $PY par_sol.py cmp 2026-11-20 > logs/par_cmp.log 2>&1
t done
