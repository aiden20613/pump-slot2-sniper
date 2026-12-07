#!/bin/bash
# prep X through 1 Dec, then F1 (29 Nov parity + 30 Nov, 1 Dec) and fp 'base' (30 Nov, 1 Dec), seeds 1-4, 4 procs x 1 thread
cd /root/aiden-bot/research/fac2
PY=/root/skadoosh-pump/.venv/bin/python
$PY prep.py > logs/prep.log 2>&1 || exit 1
for s in 1 2 3 4; do
  ( NT=1 DAYS=2026-11-29..2026-12-01 $PY wf.py F1 $s > logs/wf_F1_$s.log 2>&1; NT=1 DAYS=2026-11-30..2026-12-01 $PY wf.py base $s > logs/wf_base_$s.log 2>&1 ) &
done
wait
echo done > logs/wf.done
