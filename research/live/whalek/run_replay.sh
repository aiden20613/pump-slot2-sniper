#!/bin/bash
# run_replay.sh OUTDIR [K]: trusted-whale parity replay with target-whalek: whale-replay --min-prior-buys K (default 3) per
# day 30 Nov - 7 Dec (prev day 22-23 h warm-up + next day 00 h if recorded; 7 Dec = frames 00-14 h as whaleexit/rp), each
# seeded with OUTDIR/seed_<D>.jsonl (= the backtest's whale rows with ets before the replay's first hour, made by
# parity.py --seeds OUTDIR), <= 6 jobs under one capped scope. Then: parity.py OUTDIR
set -e
OUT=$1; K=${2:-3}; mkdir -p $OUT; F=/root/pump-feed/data/frames; B=/root/aiden-bot/target-whalek/release/aiden-live
prev() { date -u -d "$1 -1 day" +%F; }; next() { date -u -d "$1 +1 day" +%F; }
job() {
  D=$1; P=$(prev $D); N=$(next $D); X=""
  if [ $D = 2026-12-07 ]; then FS=$(ls $F/$D/relay-{00,01,02,03,04,05,06,07,08,09,10,11,12,13,14}.ndjson.gz)
  else FS=$(ls $F/$D/relay-??.ndjson.gz); [ -f $F/$N/relay-00.ndjson.gz ] && X=$F/$N/relay-00.ndjson.gz; fi
  $B whale-replay --min-prior-buys $K --whale-history $OUT/seed_$D.jsonl --out $OUT/$D.jsonl $F/$P/relay-22.ndjson.gz $F/$P/relay-23.ndjson.gz $FS $X > $OUT/$D.log 2>&1
}
export -f job prev next; export OUT K F B
printf '%s\n' 2026-11-30 2026-12-01 2026-12-02 2026-12-03 2026-12-04 2026-12-05 2026-12-06 2026-12-07 | \
  systemd-run --scope --quiet -p CPUQuota=600% -p MemoryMax=10G nice -n 19 xargs -P 6 -I{} bash -c 'job {}'
