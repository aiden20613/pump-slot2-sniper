#!/usr/bin/env python3
"""Daily live-vs-paper report, per coin (works in the dry run too).

  python3 live_report.py [--day YYYY-MM-DD (UTC, default today)] [--out FILE] [--all]

Reads aiden-live's data-live/{decisions,trades,sims}.jsonl and aiden-paper's data/{decisions,trades}.jsonl (read only).
For the live model and rule (fp, q99 by default) it lists every coin either side wanted that day:
  * decision match: the live trader's `want` vs the paper engine's decision under the same rule (score >= the live
    cutoff and no weather pause);
  * live action (bought / dry buy / skipped and why), the fill (slot after launch, price) vs the paper's entry
    (end of slot 2), the exit (reason, ratio) and the net SOL, live vs paper;
  * in the dry run: the would-be fills and exits, and the simulation verdicts of each transaction.
Probes (dry-run coverage buys the rule skipped) are listed separately with --all.
"""
import argparse
import collections
import datetime as dt
import json
import os

ROOT = "/root/aiden-bot"


def env_paths():
    d = {"DATA_DIR": f"{ROOT}/data-live"}
    try:
        for l in open(f"{ROOT}/.env"):
            l = l.strip()
            if l and not l.startswith("#") and "=" in l:
                k, v = l.split("=", 1)
                if k.endswith(("_LOG", "_DIR")) or k in ("LIVE_MODEL", "LIVE_RULE"):
                    d[k] = v.strip().strip('"')
    except PermissionError:
        pass
    data = d["DATA_DIR"]
    return {
        "decisions": d.get("DECISIONS_LOG", f"{data}/decisions.jsonl"),
        "trades": d.get("TRADES_LOG", f"{data}/trades.jsonl"),
        "sims": d.get("SIMS_LOG", f"{data}/sims.jsonl"),
        "model": d.get("LIVE_MODEL", "fp"),
    }


def jl(path):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def day_of(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--out")
    ap.add_argument("--all", action="store_true", help="also list the dry-run probes")
    ap.add_argument("--since", type=float, help="unix time: only coins launched after it (default: aiden-live's last start, from its log)")
    a = ap.parse_args()
    P = env_paths()
    model = P["model"]
    since = a.since
    if since is None:
        since = 0.0
        try:
            for l in open(f"{ROOT}/logs/aiden-live.log", errors="replace"):
                if "aiden-live started" in l:
                    t = dt.datetime.strptime(l[:19], "%Y-%m-%dT%H:%M:%S").astimezone(dt.timezone.utc).timestamp()
                    since = t + 15  # the catch-up
        except OSError:
            pass
    meta = json.load(open(f"{ROOT}/models/meta.json"))
    q99_now = meta["models"].get(model, {}).get("cutoff_q99")

    live_dec = {}
    for r in jl(P["decisions"]):
        if r.get("model") == model and day_of(r["t0"]) == a.day and r["t0"] >= since:
            live_dec[r["mint"]] = r
    pos = {}
    last = {}  # a position may be written twice (the estimate at the close, then the chain's P&L): keep the last per id
    for r in jl(P["trades"]):
        last[r.get("id") or id(r)] = r
    for r in last.values():
        if r.get("t0") and day_of(r["t0"]) == a.day:
            pos.setdefault(r["mint"], []).append(r)
    sims = collections.defaultdict(list)
    for r in jl(P["sims"]):
        sims[r["pid"]].append(r)

    paper_dec = {}
    for r in jl(f"{ROOT}/data/decisions.jsonl"):
        if day_of(r["ts"]) != a.day or r["ts"] < since:
            continue
        s = (r.get("score") or {}).get(model)
        if s is None:
            continue
        paper_dec[r["mint"]] = {"score": s, "paused": (r.get("weather") or {}).get("paused", False),
                                "cut98": (r.get("cutoff") or {}).get(model), "model_day": r.get("model_day")}
    paper_tr = {}
    for r in jl(f"{ROOT}/data/trades.jsonl"):
        if r.get("model") == model and day_of(r["ts"]) == a.day and r["ts"] >= since:
            paper_tr[r["mint"]] = r

    def cut_for(m):
        return live_dec[m]["cut"] if m in live_dec else q99_now

    paper_want = {m for m, d in paper_dec.items() if cut_for(m) is not None and d["score"] >= cut_for(m) and not d["paused"]}
    live_want = {m for m, d in live_dec.items() if d.get("want")}
    probes = {m for m, d in live_dec.items() if d.get("action") == "probe"}
    coins = sorted(paper_want | live_want, key=lambda m: (live_dec.get(m) or {}).get("t0") or 0)

    lines = [f"(coins launched since {dt.datetime.fromtimestamp(since, dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC: aiden-live's run)",
             f"live-vs-paper {a.day} (UTC), model {model}, rule {live_dec[next(iter(live_dec))]['rule'] if live_dec else 'q99'}",
             f"decisions: paper wanted {len(paper_want)}, live wanted {len(live_want)}, both {len(paper_want & live_want)}, "
             f"paper only {len(paper_want - live_want)}, live only {len(live_want - paper_want)} "
             f"(live decisions logged {len(live_dec)}, paper decisions {len(paper_dec)})", ""]
    hdr = f"{'mint':10} {'score':>8} {'want P/L':>8} {'live action':24} {'fill slot':>9} {'entry L/P':>9} {'exit L':>12} {'exit P':>12} {'net L':>8} {'net P':>8} sims"
    tot = {"l": 0.0, "p": 0.0, "n": 0, "diff": []}

    def row(m):
        d = live_dec.get(m, {})
        pd = paper_dec.get(m, {})
        pt = paper_tr.get(m)
        ps = [p for p in pos.get(m, []) if not p.get("probe")] or pos.get(m, [])
        p = ps[0] if ps else None
        act = d.get("action", "-") if d else "not decided live"
        if d.get("why"):
            act = f"skip: {d['why'][:18]}"
        fill = p.get("fill") if p else None
        fslot = fill.get("slots_after_launch") if fill else None
        e_live = fill.get("price") if fill else None
        e_pap = (pt["entry"]["vsr"] / pt["entry"]["vtr"]) if pt else None
        ent = f"{e_live / e_pap:.4f}" if e_live and e_pap else "-"
        sale = (p or {}).get("sale") or {}
        xl = f"{(sale.get('reason') or (p or {}).get('state') or '-')[:6]} {sale.get('trigger_x') or 0:.2f}" if p else "-"
        xp = f"{pt['why'][:6]} {pt['ret']:+.2f}" if pt else "-"
        nl = (p or {}).get("net_sol")
        npap = pt.get("net_sol") if pt and m in paper_want else None
        if nl is not None and npap is not None:
            tot["diff"].append(nl - npap)
        if nl is not None:
            tot["l"] += nl
        if npap is not None:
            tot["p"] += npap
        sv = collections.Counter(f"{s['role']}:{s['verdict']}" for x in ps for s in sims.get(x["id"], []))
        wants = f"{'Y' if m in paper_want else 'n'}/{'Y' if m in live_want else 'n'}"
        score = d.get("score", pd.get("score"))
        return (f"{m[:10]} {score if score is not None else float('nan'):8.4f} {wants:>8} {act[:24]:24} {fslot if fslot is not None else '-':>9} "
                f"{ent:>9} {xl:>12} {xp:>12} {nl if nl is not None else float('nan'):+8.4f} {npap if npap is not None else float('nan'):+8.4f} "
                f"{' '.join(f'{k}={v}' for k, v in sorted(sv.items()))}")

    lines.append(hdr)
    for m in coins:
        lines.append(row(m))
    lines.append("")
    d = tot["diff"]
    lines.append(f"net SOL: live {tot['l']:+.4f}, paper (same coins, paper-wanted) {tot['p']:+.4f}; "
                 f"per matched trade live-paper mean {sum(d) / len(d) if d else float('nan'):+.5f} SOL over {len(d)}")
    if a.all and probes:
        lines += ["", f"dry-run probes ({len(probes)}: the rule skipped them; simulated for coverage, never counted):", hdr]
        for m in sorted(probes, key=lambda m: live_dec[m]["t0"]):
            lines.append(row(m))
    allsims = collections.Counter((s["role"], s["verdict"]) for v in sims.values() for s in v
                                  if s.get("at") and day_of(s["at"]) == a.day)
    if allsims:
        lines += ["", "simulations this day (role, verdict): " + ", ".join(f"{r}/{v}={n}" for (r, v), n in sorted(allsims.items()))]
    text = "\n".join(lines)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
