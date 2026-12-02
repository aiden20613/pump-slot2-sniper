#!/bin/bash
# STACK_FP parity: f1-replay (target-stack) on trading day D with that night's paper fp (models/fp-<D-1>), F1 (pipeline-fac
# parity f1-D or models/f1-D) and factory model (pipeline-fac/parity/mD, else models-live = an estimate).
# usage: run_replay.sh D [BIN] [OUT]
set -e
D=$1; BIN=${2:-/root/aiden-bot/target-stack/release/aiden-live}
P=$(date -u -d "$D - 1 day" +%F); N=$(date -u -d "$D + 1 day" +%F)
R=/root/aiden-bot/research/stackfp/parity; PF=/root/aiden-bot/pipeline-fac/parity
OUT=${3:-$R/replay-$D.jsonl}
FR=/root/pump-feed/data/frames
FILES="$(ls $FR/$P/relay-1[7-9].ndjson.gz $FR/$P/relay-2[0-3].ndjson.gz) $(ls $FR/$D/relay-??.ndjson.gz)"
[ -f $FR/$N/relay-00.ndjson.gz ] && FILES="$FILES $FR/$N/relay-00.ndjson.gz"
F1=$PF/f1-$D; [ -d $F1 ] || F1=$R/models/f1-$D
FAC=$PF/m$D; [ -d $FAC ] || FAC=/root/aiden-bot/models-live
echo "D=$D state=$PF/states/state-$P.bin models=$R/models/fp-$P f1=$F1 fac=$FAC bin=$BIN"
cd /root/aiden-bot
/usr/bin/time -f "%e s, peak RSS %M KB" $BIN f1-replay --out $OUT --state $PF/states/state-$P.bin --models $R/models/fp-$P \
  --f1-dir $F1 --fac-dir $FAC $FILES 2>&1 | grep -vE "^relay|history lines" | tail -4
