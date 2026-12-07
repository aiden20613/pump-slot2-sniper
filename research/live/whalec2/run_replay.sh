#!/bin/bash
# run_replay.sh OUTDIR [LINKFILE]: target-whalec2 whale-replay per day 30 Nov - 6 Dec (each with the previous day's
# 22-23 h for the 60-min warm-up and the next day's 00 h if recorded), <= 6 jobs under one capped scope.
# Without LINKFILE: decisions + participants + whales (the sidecar's ingest data); with it: + the c2 verdicts.
set -e
OUT=$1; LINKS=$2; mkdir -p $OUT; F=/root/pump-feed/data/frames; B=/root/aiden-bot/target-whalec2/release/aiden-live
prev() { date -u -d "$1 -1 day" +%F; }; next() { date -u -d "$1 +1 day" +%F; }
job() {
  D=$1; P=$(prev $D); N=$(next $D); X=""; [ -f $F/$N/relay-00.ndjson.gz ] && X=$F/$N/relay-00.ndjson.gz
  $B whale-replay ${LINKS:+--links $LINKS} --out $OUT/$D.jsonl $F/$P/relay-22.ndjson.gz $F/$P/relay-23.ndjson.gz $(ls $F/$D/relay-??.ndjson.gz) $X > $OUT/$D.log 2>&1
}
export -f job prev next; export OUT LINKS F B
printf '%s\n' 2026-11-30 2026-12-01 2026-12-02 2026-12-03 2026-12-04 2026-12-05 2026-12-06 | \
  systemd-run --scope --quiet -p CPUQuota=600% -p MemoryMax=10G nice -n 19 xargs -P 6 -I{} bash -c 'job {}'
