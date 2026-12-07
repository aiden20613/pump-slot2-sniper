#!/bin/bash
# score non-SOL rows for every finished walk-forward series (31 models) not scored yet; loops until STOP_PRED exists
cd /root/aiden-bot/research/nonsol-newmodels
PY=/root/skadoosh-pump/.venv/bin/python
while [ ! -f STOP_PRED ]; do
  for ser in S_ALL S_TRB S_RWD N_ALL N_TRB N_RWD P_ALL P_TRB P_RWD S_SHUF N_SHUF P_SHUF; do
    for k in 1 2; do
      n=$(ls cache/models/${ser}_s${k}_*.txt 2>/dev/null | wc -l)
      if [ "$n" -ge 31 ] && [ ! -f cache/scores/${ser}_s${k}.parquet ]; then $PY pred.py $ser $k >> logs/pred.log 2>&1; fi
    done
  done
  sleep 60
done
