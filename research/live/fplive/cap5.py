#!/usr/bin/env python3
"""cap5.py: how often would MAX_OPEN_POSITIONS=5 bind on aiden-paper's fp trades (data/trades.jsonl model fp, the paper
rule WITH the weather pause, no cap)? A buy is skipped when 5 positions are open at its decision time (decided_recv_us);
a position is open from its decision to ts + 2 + secs (entry at slot 2, exit after `secs`). Per UTC day and total."""
import json, collections, datetime
rows = []
for l in open("/root/aiden-bot/data/trades.jsonl"):
    if '"model":"fp"' not in l: continue
    d = json.loads(l)
    rows.append((d["decided_recv_us"] / 1e6, d["ts"] + 2 + d["secs"], d["ret"], d["ts"]))
rows.sort()
first = datetime.datetime.utcfromtimestamp(rows[0][3]).date()
open_ = []; per = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
maxo = 0
for dec, ex, ret, ts in rows:
    open_ = [e for e in open_ if e > dec]
    day = datetime.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
    p = per[day]; p[0] += 1
    if len(open_) >= 5:
        p[1] += 1; p[3] += 0.05 * (ret + 0.006) - 0.0006
    else:
        open_.append(ex); p[2] += 0.05 * (ret + 0.006) - 0.0006
    maxo = max(maxo, len(open_))
tot = [sum(p[i] for p in per.values()) for i in range(4)]
print(f"paper fp trades {first}..: {tot[0]} buys; cap 5 would skip {tot[1]} ({100*tot[1]/tot[0]:.2f}%), their would-be P&L at 0.05 {tot[3]:+.3f} SOL")
print("day         buys skipped  net@0.05 kept  skipped net")
for d in sorted(per):
    p = per[d]; print(f"{d}  {p[0]:5} {p[1]:6}   {p[2]:+8.3f}   {p[3]:+8.3f}")
