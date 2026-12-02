#!/bin/bash
# F1FIX parity: target-f1fix f1-replay on trading day D with --f1fix-dir (every decision's f1fix score + 18 new + 61 factory inputs)
# usage: run_replay.sh D F1DIR FACDIR FIXDIR FPMODELS OUT
set -e
D=$1; F1=$2; FAC=$3; FIX=$4; FPM=$5; OUT=$6
P=$(date -u -d "$D - 1 day" +%F)
FR=/root/pump-feed/data/frames
FILES="$(ls $FR/$P/relay-1[7-9].ndjson.gz $FR/$P/relay-2[0-3].ndjson.gz) $(ls $FR/$D/relay-??.ndjson.gz)"
ST=/root/aiden-bot/pipeline/states/state-$P.bin
cd /root/aiden-bot
/usr/bin/time -f "%e s, peak RSS %M KB" target-f1fix/release/aiden-live f1-replay --out $OUT --state $ST --models $FPM \
  --f1-dir $F1 --fac-dir $FAC --f1fix-dir $FIX $FILES 2>&1 | grep -vE "history lines" | tail -6
