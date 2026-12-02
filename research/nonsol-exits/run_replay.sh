#!/bin/bash
# Cold replay 2026-10-09..2026-11-29 (+ 2026-11-30 relay-00 up to 00:20 UTC so 11-29's launches get 610 s of path),
# --scope all, research export, exactly as research/nonsol-live/run_replay.sh, plus --paths (non-SOL per-trade paths).
# Engine = research/nonsol-exits/engine (copy of research/nonsol-live/engine + the --paths side table; nothing else changed).
set -e
R=/root/aiden-bot/research/nonsol-exits
BIN=/root/aiden-bot/target-research/nonsol-live/release/aiden-paper
OUT=$R/replay_all
mkdir -p $OUT
FILES=""
d=2026-10-09
while [[ "$d" < "2026-11-30" ]]; do
  FILES="$FILES $(ls /root/pump-feed/data/frames/$d/relay-[0-9][0-9].ndjson.gz 2>/dev/null)"
  d=$(date -u -d "$d + 1 day" +%F)
done
NXT=/root/pump-feed/data/frames/2026-11-30/relay-00.ndjson.gz
STOP=$(( ($(date -u -d 2026-11-29 +%s) + 86400 + 1200) * 1000000 ))
echo "files: $(echo $FILES | wc -w) + $NXT, stop $STOP"
echo "start $(date -u)"
/usr/bin/time -v $BIN --no-models --research --cold --scope all --out $OUT --paths $OUT/paths.csv.gz --stop-after-us $STOP --replay $FILES $NXT > $OUT/replay.log 2>&1
echo "end $(date -u)"
