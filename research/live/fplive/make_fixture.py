#!/usr/bin/env python3
"""make_fixture.py: src/live/testdata/fp_paper_1203.jsonl = paper fp decisions of 3 Dec for the cargo test
(every buy_raw row, the 150 rows with crash30 closest to theta 0.054 on both sides, rows with crash30 null, 100 others)."""
import json, random
rows = [json.loads(l) for l in open("/root/aiden-bot/research/live/fplive/paper_1203.jsonl")]
keep = {i for i, r in enumerate(rows) if r["buy_raw"]}
wx = sorted((i for i, r in enumerate(rows) if r["crash30"] is not None), key=lambda i: abs(rows[i]["crash30"] - 0.054))
keep |= set(wx[:150])
keep |= {i for i, r in enumerate(rows) if r["crash30"] is None}
random.seed(1); keep |= set(random.sample(range(len(rows)), 100))
with open("/root/aiden-bot/src/live/testdata/fp_paper_1203.jsonl", "w") as o:
    for i in sorted(keep):
        r = rows[i]
        o.write(json.dumps({k: r[k] for k in ("mint", "score", "cut", "crash30", "n", "paused", "buy", "buy_raw")}) + "\n")
k = [rows[i] for i in keep]
print(len(k), "rows:", sum(r["buy_raw"] for r in k), "buy_raw,", sum(r["buy"] for r in k), "buy,", sum(r["paused"] for r in k), "paused,",
      sum(r["crash30"] is None for r in k), "crash30 null; crash30 nearest theta:", sorted({rows[i]["crash30"] for i in wx[:6]}))
