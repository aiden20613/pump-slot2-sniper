#!/bin/bash
# factory-detector feature cache incl. 2 Dec (partial): learner/fac pipeline copy (fastrug/fac) on fastrug/cache
# (older relay extractions symlinked read-only from pipeline-fac/cache, 2 Dec hours extracted here)
set -e
cd /root/aiden-bot/research/fastrug/fac
PY=/root/skadoosh-pump/.venv/bin/python
export FAC_CACHE=/root/aiden-bot/research/fastrug/cache NT=2 OMP_NUM_THREADS=2 NP=4
H=$1
F=""
for h in $(seq -w 0 $H); do F="$F /root/pump-feed/data/frames/2026-12-02/relay-$h.ndjson.gz"; done
$PY xr.py targets
$PY - <<'P'
import pandas as pd, numpy as np
a = pd.read_parquet('/root/aiden-bot/pipeline-fac/cache/targets.parquet', columns=['mid', 'mint'])
b = pd.read_parquet('/root/aiden-bot/research/fastrug/cache/targets.parquet', columns=['mid', 'mint'])
n = len(a); assert (a.mint.to_numpy() == b.mint.iloc[:n].to_numpy()).all(); print('mid order same as pipeline-fac for', n, 'rows; new', len(b) - n)
P
$PY xr.py tx $F
$PY xr.py rugs $F
for s in labels.py traces.py build_f1.py feats2.py; do echo "== $s"; $PY $s; done
echo PREP_DONE
