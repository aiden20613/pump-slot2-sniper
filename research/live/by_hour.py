"""P&L by hour of day (UTC): REAL live trades since 24 Nov, and SIMULATED V1F (dynamic line, no purple/factory, 4 seeds, base 0.0425)."""
import json, numpy as np, pandas as pd
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= 1795478400: T[t['id']] = t
X = pd.DataFrame([dict(h=pd.Timestamp(t['opened_at'], unit='s').hour, sol=t.get('chain_net_sol', t.get('net_sol')) or 0, ret=t['ret'], size=t['size_sol']) for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')])
X['pct'] = X.sol / X['size']
C = '/root/aiden-bot/research/f1fix/cache'
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'ts', 'ret']).drop_duplicates('mint').set_index('mint')
E = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MU = np.array([.5, 1, 1, 1, 2])
S = []
for s in (1, 2, 3, 4):
    x = pd.concat([pd.read_parquet(f'{C}/scores/V1F_s{s}_{d}.parquet') for d in pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d')]).set_index('mint').join(M, how='inner').dropna(subset=['ret'])
    k = x[x.s >= x.cut].copy(); k['sol'] = 0.0425 * MU[np.searchsorted(E, (k.s - k.cut).to_numpy(), 'left')] * (k.ret + 0.006) - 0.0006
    k['h'] = pd.to_datetime(k.ts, unit='s').dt.hour; k['seed'] = s; S.append(k)
S = pd.concat(S); nd = 34
print('hour UTC (US Eastern) | REAL live since 24 Nov: trades  SOL   avg/buy  rugs | SIM V1F 30Oct-2Dec per day: buys  SOL/day  avg  rugs')
for h in range(24):
    r = X[X.h == h]; s = S[S.h == h]
    print(f'{h:02d} ({(h-5)%24:02d} ET)  | {len(r):4d} {r.sol.sum():+6.2f} {r.pct.mean()*100:+5.1f}% {np.mean(r.ret<-.4)*100:3.0f}% | {len(s)/4/nd:5.1f} {s.sol.sum()/4/nd:+.3f} {s.ret.mean()*100:+5.1f}% {np.mean(s.ret<-.4)*100:3.0f}%')
for lab, hs in (('US day 13-21 UTC (8am-4pm ET)', range(13, 22)), ('US evening 22-03 UTC', [22, 23, 0, 1, 2, 3]), ('Asia/EU 04-12 UTC', range(4, 13))):
    r = X[X.h.isin(hs)]; s = S[S.h.isin(hs)]
    print(f'{lab:32s} REAL {len(r):4d} trades {r.sol.sum():+.2f} SOL avg {r.pct.mean()*100:+.1f}% rugs {np.mean(r.ret<-.4)*100:.0f}% | SIM {s.sol.sum()/4/nd:+.3f}/day avg {s.ret.mean()*100:+.1f}% rugs {np.mean(s.ret<-.4)*100:.0f}%')
