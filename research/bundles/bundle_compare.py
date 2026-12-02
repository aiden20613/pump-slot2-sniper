"""Compare bundles (slot-0 buyers besides the creator) on SOL vs non-SOL vs Mayhem launches."""
import glob, pandas as pd, numpy as np
D = '/root/aiden-bot/research/bundles/out'
T = pd.concat([pd.read_parquet(p).assign(day=p.split('/')[-1][:10]) for p in sorted(glob.glob(f'{D}/*.trades.parquet'))])
days = sorted(T.day.unique())
A = pd.read_parquet('/root/.hermes/cache/scratch/pf/all_creates.parquet', columns=['mint', 'creator', 'quote_mint', 'mayhem', 'day'])
A = A[A.day.isin(days)].copy()
SOLQ = {'11111111111111111111111111111111', 'So11111111111111111111111111111111111111112'}
qm = A.quote_mint.fillna('11111111111111111111111111111111')
NAMES = {'TTWofwAge91oFhZs7kpQdyrVRkmevgM88xijGvQFbKo': 'TTWO', 'pumpCmXqMfrsAkQ5r49WcJnRayYRqmXz6ae8H7H9Dfn': 'PUMP',
         'SPCXxcqXj6e5dJDVNovHN8744zkbhM2bYudU45BimGb': 'SPCX', 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v': 'USDC'}
def grp(m, may):
    if may: return 'Mayhem'
    if m in SOLQ: return 'SOL'
    if m in NAMES: return NAMES[m]
    if m.startswith('Xs'): return 'xStocks'
    if m.endswith('pump') or m.endswith('bonk'): return 'memecoin-quote'
    return 'other'
A['g'] = [grp(m, bool(y)) for m, y in zip(qm, A.mayhem)]
A['ns'] = np.where(A.g == 'Mayhem', 'Mayhem', np.where(A.g == 'SOL', 'SOL', 'non-SOL'))
B = T[T.buy].merge(A[['mint', 'creator']], on='mint')
B['dev'] = B.user == B.creator
s0 = B[B.ds == 0]; o0 = s0[~s0.dev]; o1 = B[(B.ds == 1) & ~B.dev]
per = o0.groupby(['mint', 'sig']).user.nunique()
L = A.set_index('mint')
L['dev_pct'] = s0[s0.dev].groupby('mint').tok.sum() / 1e7
L['b_w'] = o0.groupby('mint').user.nunique()
L['b_pct'] = o0.groupby('mint').tok.sum() / 1e7
L['mtx'] = (per >= 2).groupby('mint').sum()
L['s1_w'] = o1.groupby('mint').user.nunique()
L = L.fillna({'dev_pct': 0, 'b_w': 0, 'b_pct': 0, 'mtx': 0, 's1_w': 0})
L['ins_pct'] = L.dev_pct + L.b_pct
def summ(G):
    return pd.Series({'launches/day': len(G) / len(days), 'dev buys %': (G.dev_pct > 0).mean() * 100,
                      'dev % supply (med, if buys)': G.dev_pct[G.dev_pct > 0].median(),
                      'bundled >=1 %': (G.b_w >= 1).mean() * 100, '>=3 %': (G.b_w >= 3).mean() * 100,
                      '>=5 %': (G.b_w >= 5).mean() * 100, '>=8 %': (G.b_w >= 8).mean() * 100,
                      'wallets (med, bundled)': G.b_w[G.b_w >= 1].median(),
                      'bundle % supply (med, bundled)': G.b_pct[G.b_w >= 1].median(),
                      'bundle % supply (p90, bundled)': G.b_pct[G.b_w >= 1].quantile(.9),
                      'multi-wallet tx %': (G.mtx >= 1).mean() * 100,
                      'insider % (dev+bundle, med)': G.ins_pct.median(),
                      'slot1 buyers (mean)': G.s1_w.mean()})
pd.set_option('display.width', 250)
print('DAYS', days)
print(L.groupby('ns').apply(summ).T.round(1).to_string())
print(L.groupby('g').apply(summ).T.round(1).to_string())
print('\nby day, % launches with >=3 bundle wallets:')
print(L.assign(b3=(L.b_w >= 3) * 100).groupby(['day', 'ns']).b3.mean().unstack().round(1).to_string())
# same operators? wallet overlap between SOL and non-SOL slot-0 bundle wallets
o0 = o0.merge(A[['mint', 'ns']], on='mint')
ws = {k: set(v) for k, v in o0.groupby('ns').user}
wn = ws.get('non-SOL', set()); wsol = ws.get('SOL', set())
nsb = o0[o0.ns == 'non-SOL']
print(f"\nbundle wallets: SOL {len(wsol):,}, non-SOL {len(wn):,}, in both {len(wn & wsol):,} ({len(wn & wsol)/max(len(wn),1)*100:.0f}% of non-SOL wallets)")
print(f"non-SOL bundle buys made by wallets that also bundle SOL: {nsb.user.isin(wsol).mean()*100:.0f}%")
cs = {k: set(v) for k, v in A.groupby('ns').creator}
print(f"creators: non-SOL {len(cs['non-SOL']):,}, also launched SOL coins {len(cs['non-SOL'] & cs['SOL']):,}")
L.reset_index().to_parquet('/root/aiden-bot/research/bundles/launch_bundles.parquet')
