"""REAL live check: each rule replayed on Aiden's real F1 trades, 24 Nov 03:46 UTC -> newest (data-live/trades.jsonl, dry=false,
probe=false, last row per id, model f1). Real P&L = chain_net_sol. Only coins live actually bought are valued (rules can only REMOVE
live trades or ADD a 2nd buy on them; coins a rule would add can't be valued with real fills and are left out).
fp agrees = live's own fp score at the decision >= fp_cut_q98 (decisions.jsonl, logged since 24 Nov 01:46); cross-check with the
paper bot's fp picks (data/trades.jsonl + data/paused.jsonl). ens agrees = paper 'ens' picks. 2+ models = >= 2 of the 6 paper models.
2nd buy: valued with the live trade's own gross price result (proceeds/cost - 1) through the curve maths of eval.py, using the
REAL entry state (buy.curve.vsr before our buy) and the live first-buy size; its fixed cost = the trade's own (proceeds - cost - net).
Failed live buys: a 2nd buy costs the same failed-tx fee again. Factory veto: live P (fac_p) from 1 Dec 16:26 (FAC_MODEL live, already
vetoed); before that the research detector's P (busy_full, seed 1, cache/det/busy_full_s1 + busy_full_s1_live for 30 Nov); trades on
1 Dec before 16:26 have no P (kept). Max 5 open with real open/close times (2nd buys need a free slot).
"""
import json, heapq, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from eval import impact
R = '/root/aiden-bot/research/stackfp'
T0 = 1795478400 + 3 * 3600 + 46 * 60
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= T0 and t.get('model') == 'f1': T[t['id']] = t
rows = []
for t in T.values():
    if t['state'] not in ('closed', 'failed', 'stranded'): continue
    cost = (t.get('fill') or {}).get('cost_sol'); proc = (t.get('sale') or {}).get('proceeds_sol')
    cur = (t.get('buy') or {}).get('curve') or {}
    net = t.get('chain_net_sol', t.get('net_sol')) or 0.0
    ok = t['state'] == 'closed' and cost and proc is not None
    rows.append(dict(id=t['id'], mint=t['mint'], ts=t['opened_at'], te=t.get('closed_at') or t['opened_at'] + 120, size=t['size_sol'],
                     sol=net, ok=bool(ok), g=(proc / cost - 1) if ok else np.nan, fixed=(proc - cost - net) if ok else np.nan,
                     V=cur.get('vsr', np.nan) / 1e9 if cur.get('vsr') else np.nan, ret=t.get('ret')))
L = pd.DataFrame(rows).sort_values('ts').reset_index(drop=True)
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if d.get('model') == 'f1' and d.get('action') == 'buy sent': D[d['mint']] = d
L['fp_live'] = [(D[m].get('fp_score') or -9) >= (D[m].get('fp_cut_q98') or 9) if m in D and D[m].get('fp_score') is not None else np.nan for m in L.mint]
L['fp_m'] = [D[m]['fp_score'] - D[m]['fp_cut_q98'] if m in D and D[m].get('fp_score') is not None else np.nan for m in L.mint]
L['fac_live'] = [D[m].get('fac_p') if m in D else None for m in L.mint]
A = pd.concat([pd.DataFrame([json.loads(l) for l in open(f'/root/aiden-bot/data/{f}.jsonl')]) for f in ('trades', 'paused')], ignore_index=True)
A = A[(A.ts >= T0 - 3600) & (A.gap != True)]
pm = {m: set(A[A.model == m].mint) for m in ['fp', 'copy', 'ens', 'template', 'base', 'shape']}
L['fp_paper'] = L.mint.isin(pm['fp']); L['ens'] = L.mint.isin(pm['ens'])
L['nmod'] = sum(L.mint.isin(s).astype(int) for s in pm.values())
fpl = L.fp_live.astype(object)
L['fp'] = np.where(pd.isna(L.fp_live), L.fp_paper, fpl).astype(bool)
P = {}
for f in (f'{R}/cache/det/busy_full_s1.parquet', f'{R}/cache/det/busy_full_s1_live.parquet'):
    if os.path.exists(f): P.update(pd.read_parquet(f).drop_duplicates('mint').set_index('mint').p.to_dict())
L['p'] = [fl if pd.notna(fl) else P.get(m, np.nan) for m, fl in zip(L.mint, L.fac_live)]
L['p_src'] = np.where(L.fac_live.notna(), 'live', np.where(L.p.notna(), 'research', 'none'))
st = json.load(open(next(f for f in (f'{R}/stats_final.json', f'{R}/stats_2seeds.json', f'{R}/stats_pre.json') if os.path.exists(f))))
EDGES = np.array(st[0]['fp_edges']); MULT = np.array([.5, 1, 1, 1, 2])

def dd(v):
    c = np.cumsum(v); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0

def run(filt, second, fac):
    K = L.copy()
    if filt == 'fp': K = K[K.fp]
    elif filt == 'fpens': K = K[K.fp & K.ens]
    elif filt == 'nmod2': K = K[K.nmod >= 2]
    if fac: K = K[~(K.p >= 0.3)]
    legs = [K.assign(leg=1, ent=0.0, ex=0.0)[['mint', 'ts', 'te', 'sol', 'size', 'leg', 'ret', 'ent', 'ex']]]
    if second:
        Q = K[K.ens] if second == 'ensflat' else K[K.fp]
        s2 = 0.0425 * MULT[np.searchsorted(EDGES, Q.fp_m.fillna(0).to_numpy(), 'left')] if second == 'fptier' else np.full(len(Q), 0.0425)
        V = Q.V.fillna(30 + 8).to_numpy()
        g2, ent, ex = impact(Q.g.fillna(0).to_numpy(), V, Q['size'].to_numpy(), s2)
        # fixed: net = proceeds - cost - fixed  ->  2nd leg net = s2*g2 - fixed (same fixed cost as the trade's own)
        sol2 = np.where(Q.ok, s2 * g2 - Q.fixed.fillna(0).to_numpy(), Q.sol.to_numpy())
        legs.append(pd.DataFrame({'mint': Q.mint, 'ts': Q.ts + 1e-3, 'te': Q.te, 'sol': sol2, 'size': s2, 'leg': 2, 'ret': g2, 'ent': ent, 'ex': ex}))
    G = pd.concat(legs).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    keep = np.ones(len(G), bool); h = []; dropped = set(); lost2 = 0
    for i, (ts, te, m, lg) in enumerate(zip(G.ts, G.te, G.mint, G.leg)):
        while h and h[0] <= ts: heapq.heappop(h)
        if lg == 2 and (len(h) >= 5 or m in dropped): keep[i] = False; lost2 += 1; continue
        if lg == 1: heapq.heappush(h, te)          # live's own buys happened: never dropped by the cap
    G = G[keep]
    return G, lost2

if __name__ == '__main__':
    RULES = [('R0 F1 alone (real)', None, None), ('R1 F1 only if fp agrees', 'fp', None), ('R2a F1 + 2nd buy if fp (flat)', None, 'fpflat'),
             ('R2t F1 + 2nd buy if fp (fp tiers)', None, 'fptier'), ('R3 F1 + 2nd buy if ens (flat)', None, 'ensflat'),
             ('R4 F1 if fp agrees + 2nd buy', 'fp', 'fpflat'), ('R5 F1 only if fp AND ens', 'fpens', None),
             ('R5b F1 only if >=2 paper models', 'nmod2', None)]
    out = []
    days = (L.ts.max() - L.ts.min()) / 86400
    for fac in (False, True):
        for name, f, s in RULES:
            G, lost2 = run(f, s, fac)
            n2 = (G.leg == 2).sum()
            out.append(dict(rule=(name.split(' ', 1)[0] + ('F' if fac else '')) + ' ' + name.split(' ', 1)[1] + (' +FAC' if fac else ''),
                            net=G.sol.sum(), dd=dd(G.sol.to_numpy()), buys=len(G), buys2=n2, lost2=lost2, sol_day=G.sol.sum() / days,
                            work=G['size'].sum(), ent=G[G.leg == 2].ent.mean() if n2 else np.nan, ex=G[G.leg == 2].ex.mean() if n2 else np.nan))
    O = pd.DataFrame(out); O.to_csv(f'{R}/live_check.csv', index=False)
    import datetime as dt
    hdr = (f"REAL live F1 trades {dt.datetime.fromtimestamp(L.ts.min(), dt.UTC):%d %b %H:%M} -> {dt.datetime.fromtimestamp(L.ts.max(), dt.UTC):%d %b %H:%M} UTC "
           f"({days:.2f} days): {len(L)} trades, real net {L.sol.sum():+.3f} SOL. fp agrees on {L.fp.mean()*100:.0f}% (live fp score; paper fp picks "
           f"{L.fp_paper.mean()*100:.0f}%, both sources agree on {(L.fp == L.fp_paper).mean()*100:.0f}%), ens {L.ens.mean()*100:.0f}%. "
           f"Factory P: live {int((L.p_src=='live').sum())}, research {int((L.p_src=='research').sum())}, none {int((L.p_src=='none').sum())}.")
    lines = [hdr, f"{'rule':44s} {'net':>7s} {'maxDD':>6s} {'/day':>6s} {'buys':>5s} {'2nd':>4s} {'cap-lost2nd':>11s} {'SOLwork':>7s} {'2nd entry/exit cost':>19s}"]
    for r in O.sort_values('dd', ascending=False).itertuples():
        lines.append(f"{r.rule:44s} {r.net:+7.3f} {r.dd:+6.3f} {r.sol_day:+6.3f} {r.buys:5d} {r.buys2:4d} {r.lost2:11d} {r.work:7.1f} "
                     + (f"{r.ent*100:8.2f}% /{r.ex*100:6.2f}%" if r.buys2 else ''))
    g = L.groupby('fp'); lines.append('live F1 coins by fp agreement: ' + '; '.join(
        f"fp={k}: {len(v)} buys {v.ret.mean()*100:+.1f}%/buy rugs {(v.ret < -.4).mean()*100:.0f}% net {v.sol.sum():+.3f}" for k, v in g))
    open(f'{R}/live_check.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
