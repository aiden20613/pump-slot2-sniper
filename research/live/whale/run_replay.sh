#!/bin/bash
# run_replay.sh OUTDIR: aiden-live whale-replay per day 30 Nov - 4 Dec (each with the previous day's 22-23 h for the 60-min
# warm-up and the next day's 00 h), 5 jobs in parallel under one capped scope. Then: parity.py OUTDIR/*.jsonl
set -e
OUT=$1; mkdir -p $OUT; F=/root/pump-feed/data/frames; B=/root/aiden-bot/target-whale/release/aiden-live
prev() { date -u -d "$1 -1 day" +%F; }; next() { date -u -d "$1 +1 day" +%F; }
for D in 2026-11-30 2026-12-01 2026-12-02 2026-12-03 2026-12-04; do
  P=$(prev $D); N=$(next $D)
  $B whale-replay --out $OUT/$D.jsonl $F/$P/relay-22.ndjson.gz $F/$P/relay-23.ndjson.gz $(ls $F/$D/relay-??.ndjson.gz) $F/$N/relay-00.ndjson.gz > $OUT/$D.log 2>&1 &
done
wait
