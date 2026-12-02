"""MANTLE (26 Nov) and NIGGY (27 Nov) episode check: our real live buys + backtest picks, P(rug) of the rug model
(variant full and nowal; seed-1 model = same F1 seed as live, plus the 4-seed mean), and what VETO 0.3 / HALF 0.3 do."""
import pandas as pd, numpy as np, glob
S = '/root/.hermes/cache/scratch/rugmodel'
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
TR = pd.read_parquet(f'{S}/nov27_live_trades.parquet')
TR = TR[(TR.dry == False) & TR['size'].notna() & (TR.state == 'closed')].copy()
TR['utc'] = pd.to_datetime(TR.opened, unit='s', utc=True).dt.strftime('%m-%d %H:%M:%S')
def preds(sfx, day):
    out = {}
    for vn in ('full', 'nowal'):
        fl = sorted(glob.glob(f'{S}/preds{sfx}/{vn}_s*.parquet'))
        Q = pd.concat([pd.read_parquet(f) for f in fl]); Q = Q[Q.day == day]
        out[f'p_{vn}_s1'] = Q[Q.seed == 1].set_index('mint').p
        out[f'p_{vn}_mean'] = Q.groupby('mint').p.mean()
        out[f'n_{vn}'] = Q.groupby('mint').p.size()
    return pd.DataFrame(out)
F = pd.read_parquet(f'{S}/rm_feats27.parquet', columns=['mint', 'nm_c10', 'nm_vrug30', 'nm_vtp30', 'nm_bait', 'fw_nm60', 'fw_nm_sh60', 'eb_n', 'rug'])
for name, day, sfx, key in (('MANTLE', '2026-11-26', '', 'mantle'), ('NIGGY', '2026-11-27', '27', 'niggy')):
    T = TR[TR.name.fillna('').str.lower().str.replace(r'[^a-z0-9]', '', regex=True).str.contains(key)].sort_values('opened')
    P = preds(sfx, day)
    T = T.merge(P, left_on='mint', right_index=True, how='left').merge(F, on='mint', how='left')
    T['margin'] = T.score - T.cutoff
    T['veto_full03'] = T.p_full_s1 >= 0.3; T['veto_nowal03'] = T.p_nowal_s1 >= 0.3
    # live net under the options (real chain net; veto -> 0; half -> net scaled: cost part kept fixed)
    fixed = 0.00022
    T['net_veto'] = np.where(T.veto_full03, 0.0, T.net)
    T['net_half'] = np.where(T.veto_full03, (T.net + fixed) * 0.5 - fixed, T.net)
    print(f'\n===== {name} {day}: our LIVE buys ({len(T)}) =====')
    print(T[['utc', 'name', 'size', 'margin', 'ret', 'net', 'reason', 'p_full_s1', 'p_full_mean', 'p_nowal_s1', 'nm_c10', 'nm_vrug30', 'nm_vtp30', 'fw_nm60', 'eb_n',
             'veto_full03']].round(3).to_string(index=False))
    print(f'live net {T.net.sum():+.4f} SOL; with full VETO 0.3 (seed-1 model): {T.net_veto.sum():+.4f} '
          f'(vetoed {int(T.veto_full03.sum())}/{len(T)}, their net {T.net[T.veto_full03].sum():+.4f}); with full HALF 0.3 (approx): {T.net_half.sum():+.4f}; '
          f'with nowal VETO 0.3: {np.where(T.veto_nowal03, 0, T.net).sum():+.4f} (vetoed {int(T.veto_nowal03.sum())}); '
          f'no P(rug) for {int(T.p_full_s1.isna().sum())} buys')
    T.to_csv(f'{S}/episode_{name}.csv', index=False)
# backtest picks of MANTLE (4 seeds)
TD = pd.read_parquet(f'{S}/trades.parquet')
for o in ('base', 'full VETO 0.3', 'full HALF 0.3', 'nowal VETO 0.3', 'R1 no-double repeat name 1h', 'C10 rug memory'):
    x = TD[(TD.option == o) & (TD.k_nm == 'mantle') & (TD.day == '2026-11-26')]
    print(f'backtest MANTLE 26 Nov, {o:28s}: picks/seed {len(x)/4:.1f}, bought/seed {x.bought.sum()/4:.1f}, '
          f'SOL/seed {x.sol.sum()/4:+.4f} (base {x.base_sol.sum()/4:+.4f})')
