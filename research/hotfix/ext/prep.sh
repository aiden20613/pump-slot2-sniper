#!/bin/bash
# factory/F1 feature cache incl. 2 Dec 00..$1 h (copy of research/fastrug/prep2dec.sh on f1fix/cache; older relay extractions
# symlinked read-only from pipeline-fac/cache, 2 Dec hours extracted here)
set -e
cd /root/aiden-bot/research/hotfix/ext/fac
PY=/root/skadoosh-pump/.venv/bin/python
export FAC_CACHE=/root/aiden-bot/research/hotfix/ext/cache NT=2 OMP_NUM_THREADS=2 NP=2
H=$1
F=""
for h in $(seq -w 0 $H); do if [ $h = 17 ]; then F="$F /root/aiden-bot/research/hotfix/ext/frames/2026-12-02/relay-17.ndjson.gz"; else F="$F /root/pump-feed/data/frames/2026-12-02/relay-$h.ndjson.gz"; fi; done
$PY xr.py targets
$PY - <<'P'
import pandas as pd
a = pd.read_parquet('/root/aiden-bot/pipeline-fac/cache/targets.parquet', columns=['mid', 'mint', 'day'])
a = a[a.day <= '2026-12-01']
b = pd.read_parquet('/root/aiden-bot/research/hotfix/ext/cache/targets.parquet', columns=['mid', 'mint'])
n = len(a); assert (a.mint.to_numpy() == b.mint.iloc[:n].to_numpy()).all(); print('mid order same as pipeline-fac for', n, 'rows; new', len(b) - n)
P
$PY xr.py tx $F
$PY xr.py rugs $F
for s in labels.py traces.py build_f1.py feats2.py; do echo "== $s"; $PY $s; done
echo PREP_DONE
