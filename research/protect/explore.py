import pandas as pd, numpy as np, json
P = '/root/.hermes/cache/scratch/protect'
R = pd.read_parquet(f'{P}/rec.parquet')
L = pd.read_parquet(f'{P}/fac/labels.parquet', columns=['mint', 'lab', 'type']).drop_duplicates('mint').set_index('mint')
R['lab'] = L.lab.reindex(R.mint).to_numpy()
R['rug'] = R.ret < -0.4
R['frug'] = R.lab == 'factory'
print(R.groupby('day').agg(n=('id', 'size'), rug=('rug', 'mean'), frug=('frug', 'sum'), labcov=('lab', lambda s: s.notna().mean()), net=('net', 'sum')))
def show(col, cond, name):
    c = cond.fillna(False).astype(bool)
    print(f'{name:40s} n={int(c.sum()):4d} ({c.mean()*100:4.1f}%) rug% {R.rug[c].mean()*100:5.1f} vs {R.rug[~c].mean()*100:5.1f}  fac {int((c & R.frug).sum())}  win {int((c & (R.net > 0)).sum())}  net {R.net[c].sum():+.3f}')
for h in (6, 24):
    show('', R[f'img_any{h}'] > 0, f'img any {h}h (all, not causal-filtered)')
    show('', (R[f'img_any{h}'] > 0) & R.img_causal, f'img any {h}h causal')
    show('', R[f'img_rug{h}'] > 0, f'img rug {h}h (all)')
    show('', (R[f'img_rug{h}'] > 0) & R.img_causal, f'img rug {h}h causal')
for k in ('tw', 'web', 'tg'):
    show('', R[f'{k}_set'], f'{k} set')
    show('', R[f'{k}_any'] > 0, f'{k} reused any 24h')
    show('', (R[f'{k}_any'] > 0) & R.json_causal, f'{k} reused any causal')
    show('', R[f'{k}_rug'] > 0, f'{k} reused by rug')
    show('', (R[f'{k}_rug'] > 0) & R.json_causal, f'{k} reused by rug causal')
show('', R.fl_ok, 'funding row exists')
for s in (2, 5, 10): show('', R.fl_s_before <= s, f'funded <= {s}s before')
for x in (1, 5, 10, 20, 30): show('', R.fl_sol >= x, f'fund_sol >= {x}')
show('', R.fl_fcre > 0, 'funder created before (rec idx)')
show('', R.fl_fbusy > 0, 'funder busy-created before')
show('', R.fl_frug > 0, 'funder = earlier rug creator')
show('', R.fl_ffunded > 0, 'funder funded creators before')
for a in (5, 30, 300): show('', R.fl_lastage <= a, f'creator last tx age <= {a}s')
print('funding t_done q', R.fl_t.quantile([.1, .5, .9]).to_dict())
