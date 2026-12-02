#!/bin/sh
# Wait for the 26 Nov export, then: F1 feats -> F1 scores for 26 Nov (4 seeds) -> slot 0-1 decode 26 Nov -> rug-model inputs.
cd /root/aiden-bot/research/rugmodel
S=/root/.hermes/cache/scratch/rugmodel
PY=/root/skadoosh-pump/.venv/bin/python
while [ ! -f /root/aiden-bot/pipeline/launches/2026-11-26.parquet ] || pgrep -f "[l]earner/export" > /dev/null; do sleep 20; done
sleep 30
echo "export there $(date -u)"
$PY build_f1.py > $S/build_f1.log 2>&1 || { echo build_f1 failed; exit 1; }
echo "feats done $(date -u)"
( FIRST_OOS=2026-11-26 $PY wf_f1.py F1 1 3 > $S/wf_a.log 2>&1 ) &
( FIRST_OOS=2026-11-26 $PY wf_f1.py F1 2 4 > $S/wf_b.log 2>&1 ) &
$PY targets.py 2026-11-26 2026-11-26 $S/targets_c.parquet
FORCE_2026_11_26_00=1 $PY ebx.py $S/targets_c.parquet $S/eb /root/pump-feed/data/frames/2026-11-26/relay-[0-9][0-9].ndjson.gz /root/pump-feed/data/frames/2026-11-27/relay-00.ndjson.gz > $S/ebx_c.log 2>&1
wait
echo "wf + ebx done $(date -u)"
$PY build_rm.py > $S/build_rm.log 2>&1 || { echo build_rm failed; exit 1; }
echo "all done $(date -u)"
