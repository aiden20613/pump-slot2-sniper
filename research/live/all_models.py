"""Paper models (data/trades.jsonl, as the paper bot shows them) at the live base size 0.0425 flat: per model, all together
(stacked: every model buys its own copy) and deduped (one buy per coin), vs live F1. Daily + max DD + overlap."""
import json, collections, numpy as np, pandas as pd
S = 1795478400   # 24 Nov 00:00 UTC (live F1 period)
P = pd.DataFrame([json.loads(l) for l in open('/root/aiden-bot/data/trades.jsonl')])
P = P[(P.ts >= S) & (P.gap != True)].sort_values('ts')
s = 0.0425; P['sol'] = s * (P.ret + 0.006) - 0.0006
P['day'] = pd.to_datetime(P.ts, unit='s').dt.strftime('%m-%d')
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
L = pd.DataFrame([dict(ts=t['opened_at'], mint=t['mint'], sol=t.get('chain_net_sol', t.get('net_sol')) or 0, ret=t['ret']) for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('ts')
L['day'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%m-%d')
days = sorted(set(P.day))
print(f"window {days[0]}..{days[-1]} ({len(days)} days), size 0.0425 flat for paper models")
print(f"{'model':16s} buys/day  per buy   rugs   net SOL   max DD   SOL/day per |DD|")
rows = {}
for m, g in P.groupby('model'):
    rows[m] = g; print(f"{m:16s} {len(g)/len(days):7.0f}  {g.ret.mean()*100:+6.1f}%  {(g.ret<-.4).mean()*100:4.0f}%  {g.sol.sum():+7.2f}  {dd(g.sol.to_numpy()):+6.2f}   {g.sol.sum()/len(days)/abs(dd(g.sol.to_numpy())):.2f}")
st = P.sort_values('ts'); dp = st.drop_duplicates('mint')
print(f"{'ALL stacked':16s} {len(st)/len(days):7.0f}  {st.ret.mean()*100:+6.1f}%  {(st.ret<-.4).mean()*100:4.0f}%  {st.sol.sum():+7.2f}  {dd(st.sol.to_numpy()):+6.2f}   {st.sol.sum()/len(days)/abs(dd(st.sol.to_numpy())):.2f}")
print(f"{'ALL one-per-coin':16s} {len(dp)/len(days):7.0f}  {dp.ret.mean()*100:+6.1f}%  {(dp.ret<-.4).mean()*100:4.0f}%  {dp.sol.sum():+7.2f}  {dd(dp.sol.to_numpy()):+6.2f}   {dp.sol.sum()/len(days)/abs(dd(dp.sol.to_numpy())):.2f}")
print(f"{'LIVE F1 (real)':16s} {len(L)/len(days):7.0f}  {L.ret.mean()*100:+6.1f}%  {(L.ret<-.4).mean()*100:4.0f}%  {L.sol.sum():+7.2f}  {dd(L.sol.to_numpy()):+6.2f}   {L.sol.sum()/len(days)/abs(dd(L.sol.to_numpy())):.2f}")
cnt = st.groupby('mint').model.nunique()
print(f"overlap: coins bought by 1 model {(cnt==1).mean()*100:.0f}%, by 2+ {(cnt>=2).mean()*100:.0f}%, by 4+ {(cnt>=4).mean()*100:.0f}%; same coins as live F1: {st.mint.isin(L.mint).mean()*100:.0f}% of paper buys")
dd_day = pd.DataFrame({m: g.groupby('day').sol.sum() for m, g in rows.items()}).fillna(0)
dd_day['ALL stacked'] = st.groupby('day').sol.sum(); dd_day['LIVE F1'] = L.groupby('day').sol.sum()
print(dd_day.round(2).to_string())
print('daily correlation with live F1:', dd_day.corr()['LIVE F1'].round(2).to_dict())
