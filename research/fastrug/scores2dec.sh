#!/bin/bash
# machine labels incl. 2 Dec, X matrix to 2 Dec, F1 (1 Dec parity seed 1 + 2 Dec seeds 1-4) and fp base (2 Dec) walk-forward scores
set -e
cd /root/aiden-bot/research/fastrug
PY=/root/skadoosh-pump/.venv/bin/python
mkdir -p cache/cache_m cache/scores
$PY labels2.py > logs/labels2.log 2>&1 &
$PY prep_x.py > logs/prep_x.log 2>&1
wait
( NT=1 DAYS=2026-12-01..2026-12-02 $PY wf.py F1 1 > logs/wf_F1_1.log 2>&1; NT=1 DAYS=2026-12-02..2026-12-02 $PY wf.py base 1 > logs/wf_base_1.log 2>&1 ) &
for s in 2 3 4; do ( NT=1 DAYS=2026-12-02..2026-12-02 $PY wf.py F1 $s > logs/wf_F1_$s.log 2>&1; NT=1 DAYS=2026-12-02..2026-12-02 $PY wf.py base $s > logs/wf_base_$s.log 2>&1 ) & done
wait
echo WF_DONE
