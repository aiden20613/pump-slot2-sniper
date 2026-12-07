"""Whale-ride analysis: per-launch biggest buy / whale flag, waves, point-in-time rule sim, chart, summary.
run: /root/skadoosh-pump/.venv/bin/python analyze.py   (reads scratch/whale/ev + targets.parquet; read-only elsewhere)"""
import glob, json, os, sys, time, unicodedata, collections
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/whale'; OUT = '/root/aiden-bot/research/whale'
GB, EN = 'Gb2bkWYcWMmpBtmJf5VZCh6ZX5U9QHxNUSxnLbVukRtr', 'ENa7CSPKY3WTKhg8CqBkuDBtJb7tGpfktz6LdPYR12Xd'
CONF = {'а': 'a', 'в': 'b', 'е': 'e', 'ё': 'e', 'к': 'k', 'м': 'm', 'н': 'h', 'о': 'o', 'р': 'p', 'с': 'c', 'т': 't', 'у': 'y',
    'х': 'x', 'ѕ': 's', 'і': 'i', 'ї': 'i', 'ј': 'j', 'ԁ': 'd', 'ԛ': 'q', 'ԝ': 'w', 'ү': 'y', 'һ': 'h', 'ɡ': 'g', 'ӏ': 'l',
    'α': 'a', 'β': 'b', 'ε': 'e', 'η': 'n', 'ι': 'i', 'κ': 'k', 'ν': 'v', 'ο': 'o', 'ρ': 'p', 'τ': 't', 'υ': 'u', 'χ': 'x',
    'γ': 'y', 'μ': 'u', 'ω': 'w', 'ѵ': 'v', 'ɑ': 'a', 'ı': 'i', 'ȷ': 'j', 'ʀ': 'r', 'ᴀ': 'a', 'ʙ': 'b', 'ᴄ': 'c', 'ᴅ': 'd',
    'ᴇ': 'e', 'ɢ': 'g', 'ʜ': 'h', 'ɪ': 'i', 'ᴊ': 'j', 'ᴋ': 'k', 'ʟ': 'l', 'ᴍ': 'm', 'ɴ': 'n', 'ᴏ': 'o', 'ᴘ': 'p', 'ꜱ': 's',
    'ᴛ': 't', 'ᴜ': 'u', 'ᴠ': 'v', 'ᴡ': 'w', 'ʏ': 'y', 'ᴢ': 'z', 'ø': 'o', 'ł': 'l', 'đ': 'd', 'ð': 'd', 'þ': 'p', 'ß': 'ss',
    'æ': 'ae', 'œ': 'oe', '０': '0'}
def fold(s):  # learner/f1_daily.py fold (verbatim)
    if s is None: return ''
    s = unicodedata.normalize('NFKC', str(s)).lower(); s = ''.join(CONF.get(c, c) for c in s)
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)); s = ''.join(CONF.get(c, c) for c in s)
    return ''.join(c for c in s if c.isalnum())
def wl(w): return {GB: 'Gb2b*', EN: 'ENa7*'}.get(w, w[:6])
def hm(t): return time.strftime('%m-%d %H:%M', time.gmtime(t))

T = pd.read_parquet(f'{S}/targets.parquet')
T['fold'] = T.name.map(fold); T['dev4'] = T.dev_sol.round(4)
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/ev/2026-*.parquet'))], ignore_index=True)
W_all = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/ev/W_*.parquet'))], ignore_index=True).drop_duplicates(['mint', 'slot', 'ets', 'sol', 'user'])
E = E.astype(dict(mid='int64', slot='int64', ets='int64', isb='int64', sol='float64', vsr='float64', vtr='float64'))
E = E.drop_duplicates(['mid', 'slot', 'ets', 'isb', 'sol', 'vsr', 'user']).sort_values(['mid', 'slot', 'vsr'], kind='stable')
E['t0'] = T.ts.values[E.mid.values]; E['dt'] = E.ets - E.t0
E = E[(E.dt >= 0) & (E.dt <= 180)]
# ---- step 1: per launch ----
B = E[E.isb == 1]
ix = B.groupby('mid').sol.idxmax()
mb = B.loc[ix, ['mid', 'sol', 'user', 'dt', 'vsr']].set_index('mid')
T['mx_sol'] = mb.sol.reindex(T.mid).values; T['mx_user'] = mb.user.reindex(T.mid).values
T['mx_dt'] = mb.dt.reindex(T.mid).values; T['mx_vsr_pre'] = (mb.vsr - mb.sol * 0.99).reindex(T.mid).values
T['vsr_max'] = E.groupby('mid').vsr.max().reindex(T.mid).values
T['n_ev'] = E.groupby('mid').size().reindex(T.mid).fillna(0).values
T['whale'] = T.mx_sol >= 15
T['grad180'] = T.vsr_max >= 113
# first whale buy (>=15) per launch (time of first, not biggest). WHALE = buy >= 15 SOL AFTER our slot-2 decision slot,
# by a wallet that is not the creator (creator / bundle buys in the create slots are not a ride-able whale)
B = B.assign(trig=T.trig_slot.values[B.mid.values], cr=T.creator.values[B.mid.values])
T['early_big'] = T.mid.isin(B[(B.sol >= 15) & (B.slot <= B.trig)].mid.unique())
WB = B[(B.sol >= 15) & (B.slot > B.trig) & (B.user != B.cr)].sort_values(['mid', 'slot'])
fw = WB.groupby('mid').first()
T['w_ets'] = fw.ets.reindex(T.mid).values; T['w_user'] = fw.user.reindex(T.mid).values; T['w_dt'] = fw.dt.reindex(T.mid).values
T['w_sol'] = fw.sol.reindex(T.mid).values; T['w_vsr_pre'] = (fw.vsr - fw.sol * 0.99).reindex(T.mid).values
T['whale'] = T.w_sol.notna()
T['rug'] = T.ret < -0.4
T.to_parquet(f'{S}/launch_whale.parquet')
cov = T.n_ev.gt(0).groupby(T.day).mean()

lines = []; P = lambda *a: lines.append(' '.join(str(x) for x in a))
P('=== STEP 1: whale prevalence per day (launch table 30 Nov - 4 Dec, recordings first 180 s) ===')
d1 = T.groupby('day').agg(launches=('mid', 'size'), seen=('n_ev', lambda x: int((x > 0).sum())), early_big=('early_big', 'sum'), whale=('whale', 'sum'),
                          grad180=('grad180', 'sum'), gb2b=('w_user', lambda x: int((x == GB).sum())), ena7=('w_user', lambda x: int((x == EN).sum())))
d1['whale_%'] = (100 * d1.whale / d1.launches).round(2)
w = T[T.whale]
d1['whale_ret'] = w.groupby('day').ret.mean().round(3); d1['whale_rug%'] = (100 * w.groupby('day').rug.mean()).round(0)
d1['all_ret'] = T.groupby('day').ret.mean().round(3)
P('```'); P(d1.to_string()); P('```')
P(f'whale launches total {int(T.whale.sum())} of {len(T)}; graduated <=180 s {int(T.grad180.sum())} (of which with whale {int((T.grad180 & T.whale).sum())})')
P(f'whale buy delay after create (s): median {w.w_dt.median():.0f}, p25 {w.w_dt.quantile(.25):.0f}, p75 {w.w_dt.quantile(.75):.0f}; curve before whale buy (vsr SOL): median {w.w_vsr_pre.median():.1f}')
P(f'slot-2 live-exit ret on whale launches: mean {w.ret.mean():+.3f}, win% (ret>0) {100*(w.ret>0).mean():.0f}, TP {100*(w.why=="take profit").mean():.0f}%;   on non-whale: mean {T[~T.whale].ret.mean():+.3f}')

# ---- step 2: waves ----
def waves(key, label):
    g = T[T[key].notna() & (T[key] != '')].groupby(key)
    A = g.agg(copies=('mid', 'size'), whale_copies=('whale', 'sum'), first=('ts', 'min'), last=('ts', 'max'),
              rug_pct=('rug', 'mean'), avg_ret=('ret', 'mean'), med_wdelay=('w_dt', 'median'),
              name=('name', lambda x: x.value_counts().index[0][:22]))
    ww = T[T.whale].groupby(key).w_user.agg(lambda x: ','.join(f'{wl(k)}x{v}' for k, v in collections.Counter(x).most_common(3)))
    A['whales'] = ww; A = A[(A.copies >= 3) & (A.whale_copies >= 1)].sort_values('whale_copies', ascending=False)
    A['rug_pct'] = (100 * A.rug_pct).round(0); A['avg_ret'] = A.avg_ret.round(3)
    A['first'] = A['first'].map(hm); A['last'] = A['last'].map(hm)
    return A
A = waves('fold', 'name')
nw = T.groupby('fold').mid.transform('size') >= 3
P(f'\n=== STEP 2: waves (same folded name, >=3 copies in 30 Nov-4 Dec) ===')
P(f'launches in name-waves >=3 copies: {int(nw.sum())}; whale share inside waves {100*T[nw].whale.mean():.2f}% vs outside {100*T[~nw].whale.mean():.2f}%;'
  f' whale launches that are in a wave: {int((T.whale & nw).sum())}/{int(T.whale.sum())}')
P(f'waves with >=1 whale copy: {len(A)}; top 25 by whale copies:')
P('```'); P(A.head(25).drop(columns=[]).to_string()); P('```')
A.to_csv(f'{OUT}/waves_name.csv')
Ad = waves('dev4', 'dev'); Ad = Ad[Ad.index.map(lambda v: v > 0)]
P('same exact creator buy (dev_sol rounded 1e-4), top 10 by whale copies:')
P('```'); P(Ad.head(10).to_string()); P('```')
wc = T[T.whale].w_user.value_counts()
P('top 10 whale wallets (first >=15 SOL buy within 180 s of a table launch):')
rows = []
for u, n in wc.head(10).items():
    x = T[T.whale & (T.w_user == u)]
    rows.append(dict(wallet=u[:10] + ('  <- Gb2b' if u == GB else '  <- ENa7' if u == EN else ''), launches=n, waves=x.fold.nunique(),
                     med_sol=round(x.w_sol.median(), 2), med_delay_s=x.w_dt.median(), med_curve=round(x.w_vsr_pre.median(), 1),
                     our_ret=round(x.ret.mean(), 3), days=','.join(sorted(set(d[8:] for d in x.day)))))
P('```'); P(pd.DataFrame(rows).to_string(index=False)); P('```')
open(f'{S}/STAGE_1.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines)); sys.stdout.flush()
L1 = list(lines); lines.clear()

# ---- step 3: sim ----
T = T.sort_values('ts', kind='stable').reset_index(drop=True)
# path-based exit for variant "hold until whale buy / -20% / 120 s"
Eg = {m: g for m, g in E.groupby('mid')}
def path_exits(r):
    g = Eg.get(r.mid)
    if g is None: return np.nan, np.nan, np.nan
    pre = g[g.slot <= r.trig_slot]; post = g[g.slot > r.trig_slot]
    if len(pre): p0 = pre.vsr.iloc[-1] / pre.vtr.iloc[-1]
    else: p0 = 30 / 1073000.0
    if not len(post): return 0.0, 0.0, 120
    pr = (post.vsr / post.vtr).values / p0 - 1; dt = post.dt.values; big = (post.isb.values == 1) & (post.sol.values >= 15)
    live = whl = np.nan; wt = 120
    for i in range(len(pr)):
        if dt[i] > 120: break
        if np.isnan(live) and (pr[i] >= 0.3 or pr[i] <= -0.2): live = pr[i]
        if np.isnan(whl) and (big[i] or pr[i] <= -0.2): whl = pr[i]; wt = dt[i]
    last = pr[dt <= 120][-1] if (dt <= 120).any() else 0.0
    return (last if np.isnan(live) else live), (last if np.isnan(whl) else whl), wt

# point-in-time whale-wallet counts (all >=15 SOL buys anywhere in recordings)
Wt = T[T.whale].sort_values('w_ets'); wall_hist = collections.defaultdict(list)
for u, t in zip(Wt.w_user, Wt.w_ets): wall_hist[u].append(t)
def known_at(u, t):  # wallet already made >=2 whale buys (late, non-creator, >=15 SOL) strictly before this one
    h = wall_hist.get(u, []); return np.searchsorted(h, t, side='left') >= 2
def signals(key, N, M, known=False, nowhale=False):
    sel = []; idx = collections.defaultdict(list)
    ts = T.ts.values; keys = T[key].values; wets = T.w_ets.values; wu = T.w_user.values
    for i in range(len(T)):
        k = keys[i]
        if k == '' or (isinstance(k, float) and (np.isnan(k) or k == 0)): continue
        prev = [j for j in idx[k] if ts[j] >= ts[i] - M * 60]
        if len(prev) >= N:
            ok = nowhale
            for j in ([] if nowhale else prev):
                if wets[j] == wets[j] and wets[j] <= ts[i] and (not known or known_at(wu[j], wets[j])): ok = True; break
            if ok: sel.append(i)
        idx[k].append(i)
    return sel
def run(sel, size, rets, hold):
    ts = T.ts.values; open_ = []; taken = []
    for i in sel:
        open_ = [e for e in open_ if e > ts[i]]
        if len(open_) >= 5: continue
        open_.append(ts[i] + hold[i]); taken.append(i)
    D = T.loc[taken, ['ts', 'day', 'mid', 'mint', 'name', 'fold', 'ret', 'why']].copy(); D['r'] = rets[taken]
    D['pnl'] = size * (D.r + 0.006) - 0.0006
    return D
def dd(x):
    c = np.cumsum(x); return float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(c) else 0.0
ours = {}
for bot, f in (('V1F', '/root/aiden-bot/data-live/trades.jsonl'), ('fp', '/root/aiden-bot/data-live-fp/trades.jsonl')):
    for l in open(f):
        t = json.loads(l)
        if t.get('dry') or t.get('probe') or t.get('state') != 'closed': continue
        ns = t.get('chain_net_sol') if t.get('chain_net_sol') is not None else t.get('net_sol')
        if ns is None: continue
        o = ours.setdefault(t['mint'], dict(n=0, net=0.0, bots=set())); o['n'] += 1; o['net'] += ns; o['bots'].add(bot)
retL = T.ret.values.astype(float); holdL = T.secs.fillna(120).values
cands = set()
specs = []
for key in ('fold', 'dev4'):
    for N in (1, 2, 3):
        for M in (30, 60, 180):
            for known in (False, True):
                if key == 'dev4' and known: continue
                s = signals(key, N, M, known); specs.append((f"{'name' if key=='fold' else 'dev'} N{N} M{M}{' known' if known else ''}", s)); cands.update(s)
CONTROL = []
for key in ('fold', 'dev4'):
    for N, M in ((1, 60), (3, 60)):
        s = signals(key, N, M, nowhale=True); CONTROL.append((f"CONTROL {'name' if key=='fold' else 'dev'} N{N} M{M} no-whale-cond", s))
cands = sorted(cands)
PX = {i: path_exits(T.loc[i]) for i in cands}
retP = np.full(len(T), np.nan); retW = np.full(len(T), np.nan); holdW = np.full(len(T), 120.0)
for i, (a, b, c) in PX.items(): retP[i], retW[i], holdW[i] = a, b, c
ok = ~np.isnan(retP[cands]) & ~np.isnan(retL[cands])
cc = np.corrcoef(retP[cands][ok], retL[cands][ok])[0, 1] if ok.sum() > 2 else np.nan
off = np.nanmedian(retL[cands][ok] - retP[cands][ok]) if ok.sum() else 0
retW_adj = retW + off; retW_adj[np.isnan(retW_adj)] = retL[np.isnan(retW_adj)]
res = []; store = {}
for name, s in specs + CONTROL:
    for ex, rr, hh in ((('live', retL, holdL),) if name.startswith('CONTROL') else (('live', retL, holdL), ('whale-exit', retW_adj, holdW))):
        for size in (0.05, 0.1):
            D = run(s, size, rr, hh); store[(name, ex, size)] = D
            res.append(dict(rule=name, exit=ex, size=size, signals=len(s), buys=len(D), wins=int((D.r > 0).sum()), rugs=int((D.ret < -0.4).sum()),
                            pnl=round(D.pnl.sum(), 3), per_buy=round(D.pnl.mean(), 4) if len(D) else 0, maxdd=round(dd(D.pnl.values), 3),
                            days_pos=int((D.groupby('day').pnl.sum() > 0).sum()), whale_hit_pct=round(100 * T.whale.values[D.index.values].mean(), 1) if len(D) else 0))
R = pd.DataFrame(res)
P('=== STEP 3: strategy sim, point-in-time (whale buy ets <= launch t0), buy at slot 2, max 5 open ===')
P(f'path model check: recordings-based +30/-20/120 ret vs stored slot-2 ret on {int(ok.sum())} candidate buys: corr {cc:.2f}, median offset {off:+.3f} (added to whale-exit ret)')
P('all variants, size 0.05 SOL (P&L/buy = size*(ret+0.006)-0.0006):')
P('```'); P(R[R['size'] == 0.05].sort_values('pnl', ascending=False).drop(columns=['size']).to_string(index=False)); P('```')
R.to_csv(f'{OUT}/variants.csv', index=False)
base = R[(R['size'] == 0.05)]
bb = base[(base.buys >= 10) & ~base.rule.str.startswith('CONTROL')].sort_values('pnl', ascending=False)
fam = bb.rule.map(lambda r: 'dev' if r.startswith('dev') else 'known' if 'known' in r else 'name')
best = bb.groupby(fam.values, sort=False).head(1).head(3)
P('per day, best 3 variants (0.05 and 0.1 SOL):')
for _, b in best.iterrows():
    for size in (0.05, 0.1):
        D = store[(b.rule, b.exit, size)]
        g = D.groupby('day').agg(buys=('r', 'size'), wins=('r', lambda x: int((x > 0).sum())), rugs=('ret', lambda x: int((x < -0.4).sum())),
                                 pnl=('pnl', 'sum'), maxdd=('pnl', lambda x: dd(x.values)))
        g.loc['TOTAL'] = [len(D), int((D.r > 0).sum()), int((D.ret < -0.4).sum()), D.pnl.sum(), dd(D.pnl.values)]
        g['pnl'] = g.pnl.round(3); g['maxdd'] = g.maxdd.round(3)
        on = [ours[m] for m in D.mint if m in ours]
        P(f'-- {b.rule} | exit {b.exit} | {size} SOL;  our live bots traded {len(on)}/{len(D)} of these coins, real net {sum(o["net"] for o in on):+.3f} SOL')
        P('```'); P(g.to_string()); P('```')
# our bots on whale launches overall
wm = T[T.whale]; on = [ours[m] for m in wm.mint if m in ours]
nwm = T[~T.whale & T.mint.isin(list(ours))]
P(f'our live bots (V1F+fp, closed, chain net) on whale launches 30 Nov-4 Dec: {len(on)} coins, net {sum(o["net"] for o in on):+.3f} SOL'
  f' (all their coins in window: {sum(1 for m in T.mint if m in ours)}, net {sum(ours[m]["net"] for m in T.mint if m in ours):+.3f} SOL)')
# chart
import subprocess
CH = {}
for _, b in best.iterrows():
    D = store[(b.rule, b.exit, 0.05)]; CH[f'{b.rule} / {b.exit}'] = list(zip(D.ts.tolist(), D.pnl.cumsum().round(5).tolist()))
json.dump(CH, open(f'{S}/chart.json', 'w'))
P(f'\nbest variant overall rows saved: {OUT}/variants.csv; buys of best: {S}/best_buys.csv')
store[(best.iloc[0].rule, best.iloc[0].exit, 0.05)].to_csv(f'{S}/best_buys.csv', index=False)
# step 4
P('\n=== STEP 4: wave timing / recent triggers ===')
fw_ = T[T.fold.map(T.fold.value_counts()) >= 3].groupby('fold').apply(lambda g: pd.Series(dict(start=g.ts.min(), copies=len(g),
      first_whale=g.w_ets.min(), n_before=int((g.ts < g.w_ets.min()).sum()) if g.w_ets.notna().any() else np.nan)))
fw_ = fw_[fw_.first_whale.notna()]; lag = (fw_.first_whale - fw_.start) / 60
P(f'waves (>=3 copies) with a whale: {len(fw_)}; minutes from wave start to first whale buy: median {lag.median():.1f}, p25 {lag.quantile(.25):.1f}, p75 {lag.quantile(.75):.1f};'
  f' copies launched before the first whale: median {fw_.n_before.median():.0f}; first whale on copy #1 in {int((fw_.n_before <= 1).sum())} waves')
D = store[(best.iloc[0].rule, best.iloc[0].exit, 0.05)]
for day in ('2026-12-03', '2026-12-04'):
    x = D[D.day == day]
    g = x.groupby('fold').agg(name=('name', 'first'), buys=('r', 'size'), pnl=('pnl', 'sum'), first=('ts', 'min')).sort_values('pnl', ascending=False)
    g['first'] = g['first'].map(hm); g['pnl'] = g.pnl.round(3)
    P(f'{day}: best rule triggered on {len(g)} waves, {len(x)} buys, P&L {x.pnl.sum():+.3f} (top 8 and bottom 5 waves by P&L):'); P('```'); P(pd.concat([g.head(8), g.tail(5)]).to_string()); P('```')
open(f'{S}/STAGE_2.txt', 'w').write('\n'.join(lines) + '\n')
open(f'{S}/report_raw.txt', 'w').write('\n'.join(L1 + lines) + '\n')
print('\n'.join(lines))
