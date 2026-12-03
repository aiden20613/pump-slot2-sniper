#!/usr/bin/env python3
"""smoke_vs_paper.py DIR START_UTC SECS PAPER_DAY.jsonl: dry (non-probe) buys of a smoke run vs aiden-paper's fp buys in
the same window (decision ts in [START+60, START+SECS-130]), and each coin's dry ret vs the paper trade's ret."""
import json, sys, datetime
d, start, secs, pfile = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
st = datetime.datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
P = {}
for l in open(pfile):
    r = json.loads(l); P[r["mint"]] = r
w = [p for p in P.values() if st + 60 <= p["ts"] <= st + secs - 130]
T = {}
for l in open(f"{d}/trades.jsonl"):
    r = json.loads(l); T[r["id"]] = r
dry = [r for r in T.values() if not r.get("probe") and st + 60 <= r.get("t0", 0) <= st + secs - 130]
pb = {p["mint"] for p in w if p["buy"]}
dm = {r["mint"] for r in dry}
print(f"window {st+60:.0f}..{st+secs-130:.0f}: paper fp picks {sum(p['buy_raw'] for p in w)}, paper buys {len(pb)}; dry buys {len(dm)}; "
      f"both {len(dm & pb)}; only dry {sorted(m[:8] for m in dm - pb)}; only paper {sorted(m[:8] for m in pb - dm)}")
o = {}
for l in open("/root/aiden-bot/data/trades.jsonl"):
    if '"model":"fp"' in l:
        r = json.loads(l)
        if r["mint"] in dm: o[r["mint"]] = r["ret"]
for r in sorted(dry, key=lambda x: x.get("t0", 0)):
    pr = o.get(r["mint"])
    print(f"  {(r.get('name') or '')[:18]:18} {r['mint'][:8]} size {r.get('size_sol')} dry ret {r.get('ret') if r.get('ret') is None else round(r['ret'], 4)} "
          f"paper ret {pr if pr is None else round(pr, 4)} exit {(r.get('sale') or {}).get('reason')}")
