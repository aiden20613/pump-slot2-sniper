#!/bin/bash
# convert -> build_fast -> f1 parity -> walk-forward (seed 22 first for all variants, then 11/33/44, then shuffles) -> eval
set -e
cd /root/aiden-bot/research/nonsol-live
PY=/root/skadoosh-pump/.venv/bin/python
T() { /usr/bin/time -f "%e s wall, peak RSS %M KB: $*" "$@"; }
[ -f launches/2026-11-24.parquet ] || T $PY convert.py > convert.log 2>&1
[ -f table.parquet ] && [ -f sol_fast.parquet ] || T $PY build_fast.py > build_fast.log 2>&1
[ -f val/f1_parity.txt ] || T $PY f1_parity.py > f1_parity.log 2>&1
T $PY wf.py A,B,C 22 > wf_s22.log 2>&1
T $PY eval.py > eval_s22.log 2>&1 || true
T $PY wf.py Ash,Bsh,Csh 22 > wf_shuffle.log 2>&1
T $PY wf.py A,B,C 11 33 44 > wf_s113344.log 2>&1
T $PY eval.py > eval.log 2>&1
echo ALL DONE
