#!/usr/bin/env python3
"""paper_day.py DAY OUT.jsonl: aiden-paper's fp flags of every decision of DAY (UTC) from data/decisions.jsonl
(read from the end backwards until the day's start: the file is > 500 MB). Fields: mint, ts, model_day, score, cut,
buy, buy_raw, crash30, n, paused."""
import json, os, sys, datetime
day, out = sys.argv[1], sys.argv[2]
t0 = int(datetime.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc).timestamp())
t1 = t0 + 86400
path = "/root/aiden-bot/data/decisions.jsonl"
size = os.path.getsize(path)
# find a byte offset before the day's start (binary search on line timestamps)
f = open(path, "rb")
def ts_at(off):
    f.seek(off); f.readline(); l = f.readline()
    return json.loads(l)["ts"] if l else 1 << 62
lo, hi = 0, size
while hi - lo > 1 << 20:
    mid = (lo + hi) // 2
    if ts_at(mid) < t0 - 600: lo = mid
    else: hi = mid
f.seek(lo); f.readline()
rows = []
for l in f:
    d = json.loads(l)
    if d["ts"] < t0 or d["ts"] >= t1: continue
    w = d["weather"]
    rows.append({"mint": d["mint"], "ts": d["ts"], "model_day": d["model_day"], "score": d["score"]["fp"], "cut": d["cutoff"]["fp"],
                 "buy": d["buy"]["fp"], "buy_raw": d["buy_raw"]["fp"], "crash30": w["crash30"], "n": w["n"], "paused": w["paused"]})
with open(out, "w") as o:
    for r in rows: o.write(json.dumps(r) + "\n")
print(len(rows), "decisions;", sum(r["buy_raw"] for r in rows), "buy_raw;", sum(r["buy"] for r in rows), "buy;",
      sum(r["paused"] for r in rows), "paused decisions; last ts", rows[-1]["ts"] if rows else None)
