#!/bin/bash
# QUICK stage: seed 1, 26 Nov -> 2 Dec 13h: V0 parity (NT=2) + 2 Dec, base 2 Dec, V1 / V1F / V4t / V4w nightly
cd /root/aiden-bot/research/f1fix
PY=/root/skadoosh-pump/.venv/bin/python
( NT=2 DAYS=2026-12-01..2026-12-02 $PY wf.py V0 1 > logs/wf_V0_1.log 2>&1; NT=2 DAYS=2026-11-27..2026-11-27 $PY wf.py V0 1 >> logs/wf_V0_1.log 2>&1 ) &
sleep 20
( NT=2 DAYS=2026-12-02..2026-12-02 $PY wf.py base 1 > logs/wf_base_1.log 2>&1 ) &
for v in V1 V4t V4w V1F; do sleep 20; ( NT=1 DAYS=2026-11-26..2026-12-02 REV=1 $PY wf.py $v 1 > logs/wf_${v}_1.log 2>&1 ) & done
wait; echo QUICK_DONE
