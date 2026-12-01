"""online labels / results / multi-buy program (FAC_DEBUG_REVEALS of f1-replay) vs the research tables, per launch.
    python chk_reveals.py REVEALS.jsonl CACHE FAC_JSON DAY"""
import json, sys, datetime as dt, numpy as np, pandas as pd
R = pd.read_json(sys.argv[1], lines=True); R['vis'] = R['vis'].astype(float).fillna(np.inf)
F = sys.argv[2]; prog = json.load(open(sys.argv[3]))['programs']; DAY = sys.argv[4]
id2 = {v[0]: k for k, v in prog.items()}
D0 = int(dt.datetime.fromisoformat(DAY).replace(tzinfo=dt.timezone.utc).timestamp())
R = R[~R['tail'] & (R.ts >= D0 - 6 * 3600) & (R.ts < D0 + 86400)]
L = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'ts', 'vis', 'rug', 'fac', 'type2']).drop_duplicates('mint').set_index('mint')
N = pd.read_parquet(f'{F}/feats2.parquet', columns=['mint', 'mb_outer_id']).set_index('mint')
T = pd.read_parquet(f'{F}/traces.parquet', columns=['mint', 'c_multi_te_share', 'c_no_xfer_create']).set_index('mint')
m = R.set_index('mint').join(L, rsuffix='_r').join(N).join(T)
print(f'{DAY} (+6 h before): live results revealed {len(R)}; in research labels {m.ts_r.notna().sum()}')
r = m[m.ts_r.notna()]
vf = np.isfinite(r.vis_r.astype(float))
print('vis finite both', int((vf & np.isfinite(r.vis)).sum()), 'research inf', int((~vf).sum()))
eqv = np.isclose(r.vis, r.vis_r.astype(float), atol=1e-6) | (~vf & ~np.isfinite(r.vis))
print(f'vis equal {eqv.mean()*100:.3f}%  rug equal {(r.rug == r.rug_r).mean()*100:.3f}%  fac equal {(r.fac == (r.fac_r == 1)).mean()*100:.3f}%')
print('fac live/research', int(r.fac.sum()), int((r.fac_r == 1).sum()), 'both', int((r.fac & (r.fac_r == 1)).sum()))
bad = r[r.fac != (r.fac_r == 1)]
print(bad[['ts', 'vis', 'vis_r', 'rug', 'rug_r', 'fac', 'fac_r', 'type2']].head(10).to_string())
rp = r.mb_outer_id.map(lambda x: id2.get(int(x)) if x == x else None)
lp = r.prog.where(r.prog.notna(), None)
same = (rp.fillna('-') == lp.fillna('-'))
print(f'top multi-buy program equal {same.mean()*100:.3f}% ({int((~same).sum())} differ)')
print(pd.DataFrame({'live': lp[~same], 'research': rp[~same], 'wallets': r.wallets[~same]}).head(10).to_string())
pk = (r.c_multi_te_share >= 0.5) == r.pk; nt = (r.c_no_xfer_create == 1) == r.nt
print(f'pk flag equal {pk.mean()*100:.3f}%  nt flag equal {nt.mean()*100:.3f}%')
print(r[~nt][['c_no_xfer_create', 'nt']].head(5).to_string())
missing = L[(L.ts >= D0) & (L.ts < D0 + 86400) & np.isfinite(L.vis.astype(float))].index.difference(R.mint)
print('research launches of DAY with a visible result that live never revealed:', len(missing), list(missing[:5]))
