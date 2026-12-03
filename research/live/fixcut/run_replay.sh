#!/bin/bash
# F1FIX_FIXED_CUT parity: target-fixcut f1-replay of trading day D with --f1fix-dir (every decision's V1F score) and
# --f1fix-cut CUT (0 = the model's dynamic q98). Writes OUT (one JSON line per decision; f1fix.{s, line, fixed, pick, mult}).
# usage: run_replay.sh D MODELDIR CUT OUT [HOURS_GLOB]   (MODELDIR holds f1/fac/f1fix files + fp/ = the paper fp models)
set -e
D=$1; M=$2; CUT=$3; OUT=$4; H=${5:-??}
P=$(date -u -d "$D - 1 day" +%F)
FR=/root/pump-feed/data/frames
FILES="$(ls $FR/$P/relay-1[7-9].ndjson.gz $FR/$P/relay-2[0-3].ndjson.gz) $(ls $FR/$D/relay-$H.ndjson.gz)"
ST=/root/aiden-bot/pipeline/states/state-$P.bin
cd /root/aiden-bot
systemd-run --scope --quiet -p CPUQuota=200% -p MemoryMax=8G nice -n 19 /usr/bin/time -f "%e s, peak RSS %M KB" \
  target-fixcut/release/aiden-live f1-replay --out $OUT --state $ST --models $M/fp --f1-dir $M --fac-dir $M --f1fix-dir $M \
  --f1fix-cut $CUT $FILES 2>&1 | grep -vE "history lines" | tail -6
