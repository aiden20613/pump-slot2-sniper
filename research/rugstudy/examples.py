"""Example timelines per rug type (relay; prefer coins we bought live). usage: examples.py [N per type] -> examples.txt"""
import pandas as pd, numpy as np, sys
S = '/root/.hermes/cache/scratch/rugstudy'
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
D = pd.read_parquet(f'{S}/feat_relay2.parquet'); ty = pd.read_parquet(f'{S}/types2.parquet').rename(columns={'type2': 'type'})
D = D.merge(ty[['mint', 'type']], on='mint', how='left')
T = pd.read_parquet(f'{S}/trades.parquet')
T['px'] = T.vsr.astype(float) / T.vtr.astype(float)
out = []
def tl(m):
    r = D.set_index('mint').loc[m]; g = T[T.mint == m].sort_values(['slot', 'recv_us', 'ei']).copy()
    cr = r.creator; roles = {}
    for u, ib, rel in zip(g.user, g.is_buy, g.rel):
        if u not in roles: roles[u] = 'DEV' if u == cr else ('unb' if not ib else ('s01' if rel <= 1 else 'late'))
    g['role'] = g.user.map(roles)
    pe = g[g.rel <= 2].px.iloc[-1]
    stop_rel = r.h_stop_rel if r.h_stop_rel == r.h_stop_rel else 10 ** 9
    out.append(f"--- {r['name']} ({r.symbol}) {m}  type={r.type}  ret={r.ret:+.2f} exit {r.secs:.0f}s  F1={r.f1:.3f} (cut {r.f1_cut:.3f})"
               f"  live buys={int(r.live_n) if r.live_n == r.live_n else 0}  dev buy {r.dev_sol:.2f} SOL, creator held {r.c_creator_pre_sol if r.c_creator_pre_sol == r.c_creator_pre_sol else float('nan'):.2f} SOL before")
    out.append(f"    at slot 1: SOL in curve {r.s_rsr_sol:.1f}, buyers {int(r.n_buyers01)}, others' buy {r.c_buy_sol_others01:.1f} SOL, multi-buy-tx share {r.c_multi_te_share if r.c_multi_te_share == r.c_multi_te_share else 0:.2f}, "
               f"buys with no compute-budget (ATA-first) {r.c_ata_first_share if r.c_ata_first_share == r.c_ata_first_share else 0:.2f}, tip/fee transfers in create {int(r.x_n_xfers) if r.x_n_xfers == r.x_n_xfers else -1}, uri host {r.c_uri_host}")
    out.append('    slot  t(s)  buys(SOL)            sells(SOL) by role                 price x entry')
    rows = 0
    for (sl, rel), h in g[g.rel <= stop_rel + 2].groupby(['slot', 'rel']):
        b = h[h.is_buy == 1]; s = h[h.is_buy == 0]
        if rel > 2 and rel < stop_rel - 1 and s.sol.sum() < 0.5 and b.sol.sum() < 1: continue
        sr = s.groupby('role').sol.agg(['size', 'sum'])
        ss = ' '.join(f"{k}:{int(v['size'])}x{v['sum']:.1f}" for k, v in sr.iterrows())
        out.append(f"    {int(rel):>4} {h.t.iloc[0]:>5.0f}  {len(b):>3} ({b.sol.sum():>5.1f})   {ss:<38} {h.px.iloc[-1] / pe:>5.2f}")
        rows += 1
        if rows > 14: out.append('    ...'); break
for t in sorted(D.type.dropna().unique()):
    g = D[D.type == t].copy(); g['k'] = g.live_n.fillna(0) > 0
    pick = pd.concat([g[g.k].sort_values('live_net').head(1), g[~g.k & g.top10].sample(min(N - 1, (~g.k & g.top10).sum()), random_state=3)]).head(N)
    out.append(f'=================== {t}')
    for m in pick.mint: tl(m)
open(f'{S}/examples.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
