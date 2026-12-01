#!/bin/bash
# f1-replay with the factory detector on trading day D (parity): engine state of D-1, F1 model of D, factory model dir M
# usage: run_replay.sh D FACDIR OUT
set -e
D=$1; M=$2; OUT=$3
P=$(date -u -d "$D - 1 day" +%F); N=$(date -u -d "$D + 1 day" +%F)
FR=/root/pump-feed/data/frames
FILES="$(ls $FR/$P/relay-1[7-9].ndjson.gz $FR/$P/relay-2[0-3].ndjson.gz) $(ls $FR/$D/relay-??.ndjson.gz)"
[ -f $FR/$N/relay-00.ndjson.gz ] && FILES="$FILES $FR/$N/relay-00.ndjson.gz"
cd /root/aiden-bot
/usr/bin/time -v target-fac/release/aiden-live f1-replay --out $OUT --state pipeline-fac/parity/states/state-$P.bin --models models \
  --f1-dir pipeline-fac/parity/f1-$D --fac-dir $M $FILES
