#!/bin/bash
# Validation replays of 2026-11-22 from pipeline/states/state-2026-11-21.bin (read-only), like learner/daily.py does:
#   live  = target/release/aiden-paper (the live engine, read-only)
#   sol   = research/nonsol-live engine, default scope
#   all   = research/nonsol-live engine, --scope all
set -e
V=/root/aiden-bot/research/nonsol-live/val
NEW=/root/aiden-bot/target-research/nonsol-live/release/aiden-paper
LIVE=/root/aiden-bot/target/release/aiden-paper
ST=/root/aiden-bot/pipeline/states/state-2026-11-21.bin
D=2026-11-22
FILES=$(ls /root/pump-feed/data/frames/$D/relay-[0-9][0-9].ndjson.gz)
NXT=/root/pump-feed/data/frames/2026-11-23/relay-00.ndjson.gz
STOP=$(( ($(date -u -d "$D" +%s) + 86400 + 600) * 1000000 ))
mkdir -p $V/live $V/sol $V/all
/usr/bin/time -v $LIVE --no-models --research --out $V/live --stop-after-us $STOP --state $ST --replay $FILES $NXT > $V/live/replay.log 2>&1 &
/usr/bin/time -v $NEW --no-models --research --out $V/sol --stop-after-us $STOP --state $ST --replay $FILES $NXT > $V/sol/replay.log 2>&1 &
/usr/bin/time -v $NEW --no-models --research --scope all --out $V/all --stop-after-us $STOP --state $ST --replay $FILES $NXT > $V/all/replay.log 2>&1 &
wait
echo done
