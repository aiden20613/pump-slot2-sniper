#!/bin/bash
# Retrain the walk-forward on each exit's own ret: 5 exits2 rules (now = BASE) + the 3 non-SOL exits picked on TUNE
# (retrain3.json). 2 workers x 2 LightGBM threads inside one capped scope (each wf.py ~3.3 GB peak).
# usage: run_retrain.sh SEED [SEED..]   (jobs per (variant, seed); C first: slowest)
cd /root/aiden-bot/research/nonsol-exits
PY=/root/skadoosh-pump/.venv/bin/python
RULES=tp30_sl20_300,tp50_sl30_300,tp100_sl60_120,tp100_sl60_300,$($PY -c "import json; print(','.join(json.load(open('retrain3.json'))['retrain3']))")
TAG=$(echo "$@" | tr ' ' '_')
JOBS=""
for s in "$@"; do JOBS="$JOBS C:$s B:$s"; done
[ -n "$SHUFFLE" ] && JOBS="$JOBS $SHUFFLE"
echo "rules $RULES jobs $JOBS start $(date -u)"
echo $JOBS | tr ' ' '\n' | xargs -P 2 -I{} sh -c 'j={}; v=${j%%:*}; s=${j#*:}; r='"$RULES"'; case $v in *sh) r=${SHRULE};; esac; NTHREADS=2 /usr/bin/time -f "%e s wall, peak RSS %M KB" '"$PY"' wf.py $r $v $s > logs/wf_${v}_${s}.log 2>&1'
echo "end $(date -u)"
echo done > retrain_$TAG.done
