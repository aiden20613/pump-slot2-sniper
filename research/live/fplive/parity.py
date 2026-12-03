#!/usr/bin/env python3
"""parity.py PAPER.jsonl REPLAY.jsonl: aiden-paper's fp flags (paper_day.py) vs aiden-live-fp's rule on the same
launches (aiden-live fp-replay --env .env.fp): per decision score, cut, crash30, n, pause, raw pick (buy_raw) and buy.
Split by the paper's model_day (decisions before the nightly reload ~00:43 UTC used the previous night's models)."""
import json, sys, collections
P = {}
for l in open(sys.argv[1]):
    r = json.loads(l); P[r["mint"]] = r
R = {}
for l in open(sys.argv[2]):
    r = json.loads(l); R[r["mint"]] = r
both = [m for m in P if m in R]
last_p = max(P[m]["ts"] for m in P)
only_p = [m for m in P if m not in R]
only_r = [m for m in R if m not in P and R[m]["t0"] <= last_p - 5]
print(f"paper decisions {len(P)}, replay {len(R)}, both {len(both)}, only paper {len(only_p)}, only replay (to the paper's last ts) {len(only_r)}")
def eq(a, b): return (a is None and b is None) or (a is not None and b is not None and a == b)
for md in sorted({P[m]["model_day"] for m in both}):
    ms = [m for m in both if P[m]["model_day"] == md]
    c = collections.Counter()
    for m in ms:
        p, r = P[m], R[m]
        c["score"] += eq(p["score"], r["score"]); c["cut"] += eq(p["cut"], r["cut"]); c["crash30"] += eq(p["crash30"], r["crash30"])
        c["n"] += p["n"] == r["wx_n"]; c["paused"] += p["paused"] == r["paused"]
        c["buy_raw"] += p["buy_raw"] == r["raw"]; c["buy"] += p["buy"] == r["want"]
        c["p_raw"] += p["buy_raw"]; c["r_raw"] += r["raw"]; c["p_buy"] += p["buy"]; c["r_buy"] += r["want"]
        c["both_buy"] += p["buy"] and r["want"]; c["p_paused_raw"] += p["buy_raw"] and p["paused"]; c["r_paused_raw"] += r["raw"] and r["paused"]
        c["r_engine"] += r["want"] == r["paper_buy"] and r["raw"] == r["paper_buy_raw"]
    n = len(ms)
    print(f"\npaper model_day {md}: {n} decisions")
    for k in ("score", "cut", "crash30", "n", "paused", "buy_raw", "buy", "r_engine"):
        print(f"  {k:9} same {c[k]:6} / {n}" + ("   (replay's rule == its engine's paper flags)" if k == "r_engine" else ""))
    print(f"  picks (buy_raw): paper {c['p_raw']} replay {c['r_raw']}; paused picks: paper {c['p_paused_raw']} replay {c['r_paused_raw']}; "
          f"buys: paper {c['p_buy']} replay {c['r_buy']} both {c['both_buy']}")
    bad = [m for m in ms if P[m]["buy"] != R[m]["want"] or P[m]["buy_raw"] != R[m]["raw"] or P[m]["paused"] != R[m]["paused"]]
    for m in bad[:10]:
        p, r = P[m], R[m]
        print(f"   diff {m[:8]} ts {p['ts']} paper s {p['score']:.6f} cut {p['cut']:.6f} wx {p['crash30']} {p['paused']} raw {p['buy_raw']} buy {p['buy']} | "
              f"replay s {r['score']:.6f} cut {r['cut']:.6f} wx {r['crash30']} {r['paused']} raw {r['raw']} want {r['want']}")
for m in only_p[:5]: print("only paper", m, P[m]["ts"], P[m]["buy"])
for m in only_r[:5]: print("only replay", m, R[m]["t0"], R[m]["want"])
