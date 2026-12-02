"""Veto 0.3 P&L chart: (top) walk-forward backtest, hourly cumulative 4-seed mean from research/traces/curves.parquet;
(bottom) real live trades since the live rug model existed (27 Nov 02:49 UTC): actual vs with veto 0.3 (logged rug_p;
coins the veto skipped while it was ON are valued from data/outcomes.jsonl at their tier size)."""
import json, subprocess, numpy as np, pandas as pd
C = pd.read_parquet('/root/aiden-bot/research/traces/curves.parquet')
S = 1795747762
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if d.get('t0', 0) >= S and d.get('want'): D[d['mint']] = d
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= S: O[o['mint']] = o
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
mult = [.5, 1, 1, 1, 2]; edges = [0.0065, 0.0155, 0.0292, 0.0549]
size = lambda d: 0.0425 * mult[sum(1 for e in edges if d['score'] - d['cut'] > e)]
rows = []
for t in T.values():
    if t['state'] not in ('closed', 'failed', 'stranded'): continue
    p = (D.get(t['mint']) or {}).get('rug_p')
    rows.append(dict(ts=t['opened_at'], actual=t.get('net_sol') or 0, veto=(t.get('net_sol') or 0) if (p or 0) < 0.3 else 0.0))
for d in D.values():   # skipped live by the ON veto: actual 'without' = would-be, veto = 0
    if 'rug model' in str(d.get('why')) and d['mint'] in O:
        rows.append(dict(ts=d['t0'], actual=size(d) * (O[d['mint']]['ret'] + 0.006) - 0.0006, veto=0.0))
L = pd.DataFrame(rows).sort_values('ts')
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
print(f"LIVE since 27 Nov 02:49: {len(L)} picks; without veto {L.actual.sum():+.3f} (DD {dd(L.actual):+.3f}); veto 0.3 {L.veto.sum():+.3f} (DD {dd(L.veto):+.3f})")
L['d'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%m-%d'); print(L.groupby('d')[['actual', 'veto']].sum().round(3).to_string())
b = C[['F1 (live)', 'F1 + rug(no traces) VETO 0.3', 'F1 + rug VETO 0.3']]
for k in b.columns: print(f"backtest {k}: end {b[k].iloc[-1]:+.2f}")
L.to_parquet('/root/.hermes/cache/scratch/veto_live.parquet'); b.to_parquet('/root/.hermes/cache/scratch/veto_bt.parquet')
subprocess.run(['/root/.hermes/venvs/img/bin/python', '-c', '''
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = pd.read_parquet("/root/.hermes/cache/scratch/veto_bt.parquet"); L = pd.read_parquet("/root/.hermes/cache/scratch/veto_live.parquet")
fig, (a, c) = plt.subplots(2, 1, figsize=(11, 8.5))
t = pd.to_datetime(B.index, unit="s")
a.plot(t, B["F1 (live)"], c="k", lw=2.2, label="F1 now (no veto)")
a.plot(t, B["F1 + rug(no traces) VETO 0.3"], c="tab:red", lw=1.8, label="F1 + rug veto 0.3 (= the live rug model type)")
a.plot(t, B["F1 + rug VETO 0.3"], c="tab:orange", lw=1, ls="--", label="F1 + rug veto 0.3 with the new traces")
a.axvline(pd.Timestamp("2026-11-17"), ls="--", c="gray"); a.text(pd.Timestamp("2026-11-17"), a.get_ylim()[1]*0.92, " TEST", color="gray")
a.axvline(pd.Timestamp("2026-11-26"), ls=":", c="gray"); a.text(pd.Timestamp("2026-11-26"), a.get_ylim()[1]*0.80, " new days", color="gray")
a.set_title("BACKTEST (simulated, walk-forward, 4-seed mean, live sizing)"); a.set_ylabel("cumulative SOL"); a.grid(alpha=.3); a.legend(fontsize=8)
u = pd.to_datetime(L.ts, unit="s")
c.plot(u, L.actual.cumsum(), c="k", lw=2.2, label="without veto (actual / would-be)")
c.plot(u, L.veto.cumsum(), c="tab:red", lw=1.8, label="with veto 0.3")
c.axvspan(pd.Timestamp("2026-11-27 02:49"), pd.Timestamp("2026-11-27 16:30"), color="tab:red", alpha=.08, label="veto was ON live")
c.set_title("REAL live trades since 27 Nov 02:49 UTC"); c.set_ylabel("cumulative SOL"); c.grid(alpha=.3); c.legend(fontsize=8)
fig.tight_layout(); fig.savefig("/root/.hermes/cache/scratch/clf/pnl_veto03.png", dpi=110)
'''], check=True)
print('chart /root/.hermes/cache/scratch/clf/pnl_veto03.png')
