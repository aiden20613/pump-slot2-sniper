#!/usr/bin/env python3
"""smoke_check.py DIR START_UTC: an aiden-live-fp dry smoke (DIR = its DATA_DIR) vs the running paper bot.
Decisions after START (catch-up rows excluded): want vs this process's engine flag (paper_buy) and vs aiden-paper's own
data/decisions.jsonl row of the same mint (buy.fp / buy_raw.fp / weather.paused); dry trades (non-probe): count, size,
exits; simulations by verdict; alerts; FOREIGN / sent markers."""
import json, sys, os, collections, datetime
d, start = sys.argv[1], sys.argv[2]
t0 = datetime.datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
dec = [json.loads(l) for l in open(f"{d}/decisions.jsonl")] if os.path.exists(f"{d}/decisions.jsonl") else []
dec_live = [r for r in dec if r["at"] >= t0 + 60]
mints = {r["mint"] for r in dec_live}
P = {}
with open("/root/aiden-bot/data/decisions.jsonl", "rb") as f:
    f.seek(max(0, os.path.getsize("/root/aiden-bot/data/decisions.jsonl") - 60_000_000)); f.readline()
    for l in f:
        if any(m.encode() in l[:60] for m in mints):
            r = json.loads(l)
            if r["mint"] in mints: P[r["mint"]] = r
c = collections.Counter()
for r in dec_live:
    c["rows"] += 1; c["want"] += r["want"]; c["raw_paused"] += r["paused"] and r["score"] is not None and r["score"] >= r["cut"]
    c["want==engine"] += r["want"] == r.get("paper_buy")
    p = P.get(r["mint"])
    if p:
        c["in_paper"] += 1
        c["want==paper"] += r["want"] == p["buy"]["fp"]
        c["raw==paper"] += (r["score"] is not None and r["score"] >= r["cut"]) == p["buy_raw"]["fp"]
        c["paused==paper"] += r["paused"] == p["weather"]["paused"]
        c["score==paper"] += r["score"] == p["score"]["fp"]
print(f"decisions logged after start+60s: {c['rows']} (picks or q98 rows), wanted {c['want']}, pause-blocked picks {c['raw_paused']}")
print(f"  want == this engine's paper flag: {c['want==engine']}/{c['rows']}; found in aiden-paper's decisions: {c['in_paper']}")
print(f"  vs aiden-paper: want==buy {c['want==paper']}, pick==buy_raw {c['raw==paper']}, paused {c['paused==paper']}, score exact {c['score==paper']} (of {c['in_paper']})")
why = collections.Counter(r["action"] + (": " + r["why"].split(":")[0] if r.get("why") else "") for r in dec_live)
print("  actions:", dict(why))
tr = {}
if os.path.exists(f"{d}/trades.jsonl"):
    for l in open(f"{d}/trades.jsonl"):
        r = json.loads(l); tr[r["id"]] = r
real = [r for r in tr.values() if not r.get("probe")]
probes = [r for r in tr.values() if r.get("probe")]
print(f"dry trades (non-probe): {len(real)}  sizes {sorted({r.get('size_sol') for r in real})}  dry flags {sorted({r.get('dry') for r in real})}  "
      f"exits {dict(collections.Counter((r.get('sale') or {}).get('reason', r.get('state')) for r in real))}; probes {len(probes)}")
for r in real:
    print(f"   {r.get('name','')[:18]:18} {r['mint'][:8]} size {r.get('size_sol')} state {r.get('state')} ret {r.get('ret')} model {r.get('model')} stack {r.get('stack')}")
sims = [json.loads(l) for l in open(f"{d}/sims.jsonl")] if os.path.exists(f"{d}/sims.jsonl") else []
print("simulations:", dict(collections.Counter((s.get("role"), s.get("verdict") or s.get("ok")) for s in sims)))
al = [json.loads(l) for l in open(f"{d}/alerts.jsonl")] if os.path.exists(f"{d}/alerts.jsonl") else []
print("alerts:", len(al), [a.get("msg", "")[:100] for a in al[:5]])
