"""3 Dec (no launch table yet): rows from the paper bot's data/decisions.jsonl (`f` = the 81 inputs, weather) +
data/outcomes.jsonl (ret, secs, gap), read only. Same row rules: first copy of a mint, no gap, ret not NaN.
Scores every (model, seed) with the day-3-Dec boosters saved by wf.py (trained on days < 2 Dec); cut = q98 / q99 of
the same boosters' scores on 2 Dec rows (cache/X.npy) = the walk-forward rule. Parity: seed 1 vs the paper's own score.
-> cache/meta3.parquet, cache/scores3/<m>_s<k>_2026-12-03.parquet"""
import glob, json, os
import numpy as np, pandas as pd
import lightgbm as lgb
P = '/root/aiden-bot/research/paper1'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
T3 = 1796256000
os.makedirs(f'{P}/cache/scores3', exist_ok=True)
if not os.path.exists(f'{P}/cache/meta3_rows.parquet') or os.environ.get('REBUILD'):
    rows = []
    with open('/root/aiden-bot/data/decisions.jsonl') as f:
        for line in f:
            x = json.loads(line)
            if x['ts'] < T3:
                continue
            r = {'mint': x['mint'], 'ts': x['ts'], 'crash30': x['weather'].get('crash30'), 'wx_n': x['weather'].get('n')}
            r.update({f'p_{m}': (x['score'] or {}).get(m) for m in ('base', 'template', 'shape', 'copy', 'ens', 'fp')})
            r.update({c: x['f'].get(c) for c in FP})
            rows.append(r)
    D = pd.DataFrame(rows)
    O = pd.read_json('/root/aiden-bot/data/outcomes.jsonl', lines=True, precise_float=True)
    O = O[O.ts >= T3 - 600].drop_duplicates('mint')[['mint', 'ret', 'secs', 'gap']]
    D = D.drop_duplicates('mint', keep='first').merge(O, on='mint', how='left')
    D.to_parquet(f'{P}/cache/meta3_rows.parquet')
D = pd.read_parquet(f'{P}/cache/meta3_rows.parquet')
ok = D.ret.notna() & ~D.gap.fillna(False).astype(bool)
D = D[ok].reset_index(drop=True)
D['day'] = '2026-12-03'
for c in FP + ['crash30', 'wx_n']:
    D[c] = pd.to_numeric(D[c], errors='coerce').astype(float)
D[['mint', 'day', 'ts', 'ret', 'secs', 'crash30', 'wx_n']].to_parquet(f'{P}/cache/meta3.parquet')
busy = ((D.s_buy_sol + D.dev_sol) >= 0.5).to_numpy()
Xm = np.load(f'{P}/cache/X.npy', mmap_mode='r')
Mk = pd.read_parquet(f'{P}/cache/meta.parquet', columns=['day', 's_buy_sol', 'dev_sol'])
i2 = np.nonzero(Mk.day.to_numpy() == '2026-12-02')[0]; X2 = np.asarray(Xm[i2])
busy2 = ((Mk.s_buy_sol + Mk.dev_sol) >= 0.5).to_numpy()[i2]
X3 = D[FP].to_numpy(np.float64)
print(f'3 Dec rows {len(D)} (ts to {pd.to_datetime(D.ts.max(), unit="s")} UTC), busy {busy.mean():.3f}')
FS = {'base': 27, 'template': 36, 'shape': 49, 'copy': 60, 'fp': 81, 'ens': 60}
for m, nf in FS.items():
    for k in (1, 2, 3, 4):
        seeds = list(range(5 * (k - 1) + 1, 5 * k + 1)) if m == 'ens' else [k]
        files = [f'{P}/cache/models/{m}_s{k}_sd{sd}.txt' for sd in seeds]
        out = f'{P}/cache/scores3/{m}_s{k}_2026-12-03.parquet'
        if not all(os.path.exists(f) for f in files) or os.path.exists(out):
            continue
        bs = [lgb.Booster(model_file=f) for f in files]
        pc = np.mean([b.predict(X2[:, :nf]) for b in bs], axis=0)
        pt = np.mean([b.predict(X3[:, :nf]) for b in bs], axis=0)
        if m == 'ens':
            pc = np.where(busy2, pc, -1e9); pt = np.where(busy, pt, np.nan)
        cut, cut99 = float(np.quantile(pc, 0.98)), float(np.quantile(pc, 0.99))
        pd.DataFrame({'mint': D.mint, 'day': '2026-12-03', 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out)
        msg = ''
        if k == 1:
            ps = D[f'p_{m}'].to_numpy(float); okp = ~np.isnan(ps) & ~np.isnan(pt)
            msg = f' | vs paper score: max|diff| {np.abs(ps[okp] - pt[okp]).max():.2e} on {okp.sum()}'
        print(f'{m} s{k}: cut {cut:.6f} cut99 {cut99:.6f} buys {(pt >= (cut99 if m == "ens" else cut)).sum()}{msg}')
