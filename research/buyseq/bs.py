"""BUYSEQ shared helpers: static slot-1 info, feature list, day loading.
static (per launch, slot-1 point-in-time): V1F walk-forward score of the same seed (facgate ALL_s<k>, 23-29 Oct own copy
v1f_early.py) and its margin over that day's live line (q98 of yesterday's scores), factory detector P (facgate det_s1, from
30 Oct; NaN before), factory gate signs from facgate gfeat (bundle share mb, trap early buyer trapT, same-name counts, wallet
overlap, dev buy, ...), gate M3 = DP20 | MB50 | TRAPT (facspec/facgate wide gate)."""
import glob, os, numpy as np, pandas as pd
R = '/root/aiden-bot/research/buyseq'; S = f'{R}/cache'
FG = '/root/aiden-bot/research/facgate/cache'
FEATS = ['k', 'secs', 'since_last', 'n_tr', 'n_buy', 'n_sell', 'buy_sol', 'sell_sol', 'nb_u', 'ns_u', 'ls_buy', 'ls_sell', 'ls_n',
         'nf1', 'nf3', 'nw1', 'nw3', 'nw_all', 'dev_buy', 'dev_sold', 'dev_sell_sol', 'dev_sold_sh', 'dev_sell_age',
         'n_early', 'early_sold_n', 'early_sold_sh', 'early_sold_sol', 'early_tok_sh',
         'trap_n', 'trap_buy', 'trap_sell', 'known_n', 'known_mret', 'b0_sh', 'b0_n', 'p_p1', 'pmax_p1', 'pmin_p1', 'p_pmax',
         'curve', 'maxbuy', 'maxsell', 'ls_maxbuy', 'top_sh', 'sell_sh', 'p_slope3']
GCOLS = ['x_dev_sol', 'x_mb_wallets', 'x_nmf_n60', 'x_s_rsr_sol', 'nm1h', 'nm6h', 'sy1h', 'dev6h', 'ovr1h', 'mb', 'trapT', 'trapL']
STATIC = ['v1f_s', 'v1f_m', 'dp', 'g_m3'] + GCOLS
X_COLS = FEATS + STATIC
LAB = ['ret', 'xsecs', 'pr2', 'why']
DAYS_ALL = pd.date_range('2026-10-23', '2026-12-04').strftime('%Y-%m-%d').tolist()
DAYS = pd.date_range('2026-10-30', '2026-12-04').strftime('%Y-%m-%d').tolist()

def v1f_file(seed, d):
    f = f'{FG}/scores/ALL_s{seed}_{d}.parquet'
    return f if os.path.exists(f) else f'{S}/v1f/ALL_s{seed}_{d}.parquet'

def build_static():
    T = pd.read_parquet(f'{S}/targets.parquet')
    G = pd.read_parquet(f'{FG}/gfeat.parquet', columns=['mint'] + GCOLS).drop_duplicates('mint')
    P = pd.read_parquet(f'{FG}/det_s1.parquet').drop_duplicates('mint')[['mint', 'p']].rename(columns={'p': 'dp'})
    T = T.merge(G, on='mint', how='left').merge(P, on='mint', how='left')
    T['g_m3'] = ((T.dp.fillna(-1) >= 0.2) | (T.mb.fillna(-1) >= 0.5) | (T.trapT.fillna(-1) >= 1)).astype(np.float32)
    for seed in (1, 2, 3, 4):
        ss, cc = [], {}
        for d in DAYS_ALL:
            f = v1f_file(seed, d)
            if not os.path.exists(f): continue
            A = pd.read_parquet(f, columns=['mint', 's', 'which'])
            ss.append(A[A.which == 'D'][['mint', 's']]); cc[d] = float(np.quantile(A[A.which == 'L'].s, 0.98))
        if not ss: continue
        Sx = pd.concat(ss).drop_duplicates('mint').set_index('mint').s
        T[f's{seed}'] = T.mint.map(Sx).astype(np.float32); T[f'cut{seed}'] = T.day.map(cc).astype(np.float32)
        print('seed', seed, 'v1f scores', T[f's{seed}'].notna().sum(), 'of', len(T), 'days', len(cc))
    T.to_parquet(f'{S}/static.parquet'); return T

def load_static(cols=None):
    if cols is None: cols = ['mid', 'g_m3', 'dp'] + GCOLS + [f'{a}{k}' for a in ('s', 'cut') for k in (1, 2, 3, 4)]
    import pyarrow.parquet as pq
    have = set(pq.read_schema(f'{S}/static.parquet').names)
    return pd.read_parquet(f'{S}/static.parquet', columns=[c for c in cols if c in have])

def attach(R, ST, seed):
    """R = day rows (mid, FEATS, LAB); adds STATIC for the given seed (aligned by mid)."""
    st = ST.set_index('mid')
    x = st.reindex(R.mid.to_numpy())
    for c in GCOLS + ['dp', 'g_m3']: R[c] = x[c].to_numpy(np.float32)
    R['v1f_s'] = x[f's{seed}'].to_numpy(np.float32); R['v1f_m'] = (x[f's{seed}'] - x[f'cut{seed}']).to_numpy(np.float32)
    return R

def load_day(d):
    return pd.read_parquet(f'{S}/days/{d}.parquet')

# ---- no-V1F-score variants (Aiden 5 Dec): other slot-1 model scores as static inputs ----
FS2 = '/root/aiden-bot/research/facspec/cache'; RW = '/root/aiden-bot/research/rwfix/cache'
NS_STATIC = ['dp', 'g_m3'] + GCOLS
VSTATIC = {'BS': STATIC, 'NS': NS_STATIC, 'NSC': NS_STATIC + ['cl_s', 'cl_m'], 'NSCS': NS_STATIC + ['cl_s', 'cl_m', 'sp_s', 'sp_m'],
           'NSAC': NS_STATIC + ['ac_s', 'ac_m']}
def xcols(var): return FEATS + VSTATIC[var]

def build_static2():
    """per seed: cl_s/cl_m = clean model C_DP30 score + margin over q98 of yesterday's CLEAN (det P < 0.3) launches (facgate RECUT/CLEAN line);
    sp_s/sp_m = factory specialist (facspec DP20+MB50+TRAPT_FS, gated coins only) + margin over q98 of yesterday's gated spec scores;
    ac_s/ac_m = rwfix A+C score + margin over q98 of yesterday's scores. 30 Oct -> 4 Dec only (NaN before)."""
    T = pd.read_parquet(f'{S}/static.parquet')
    dp = T.set_index('mint').dp
    for seed in (1, 2, 3, 4):
        for name, pat, clean in (('cl', f'{FG}/scores/C_DP30_s{seed}_{{d}}.parquet', True), ('ac', f'{RW}/scores/A+C_s{seed}_{{d}}.parquet', False)):
            ss, cc = [], {}
            for d in DAYS:
                f = pat.format(d=d)
                if not os.path.exists(f): continue
                A = pd.read_parquet(f, columns=['mint', 's', 'which']); L = A[A.which == 'L']
                if clean: L = L[~(L.mint.map(dp).fillna(-1).to_numpy() >= 0.3)]
                ss.append(A[A.which == 'D'][['mint', 's']].assign(day=d)); cc[d] = float(np.quantile(L.s, 0.98))
            if not ss: continue
            X = pd.concat(ss).drop_duplicates('mint').set_index('mint')
            T[f'{name}_s{seed}'] = T.mint.map(X.s).astype(np.float32)
            T[f'{name}_m{seed}'] = (T[f'{name}_s{seed}'] - T.day.map(cc)).astype(np.float32)
            print(name, seed, len(cc), T[f'{name}_s{seed}'].notna().sum())
        f = f'{FS2}/spec/DP20+MB50+TRAPT_FS_s{seed}.parquet'
        if os.path.exists(f):
            A = pd.read_parquet(f)
            cut = A[A.which == 'L'].groupby('tday').s.quantile(0.98)
            Dd = A[A.which == 'D'].drop_duplicates('mint').set_index('mint')
            T[f'sp_s{seed}'] = T.mint.map(Dd.s).astype(np.float32)
            T[f'sp_m{seed}'] = (T[f'sp_s{seed}'] - T.mint.map(Dd.tday).map(cut)).astype(np.float32)
            print('sp', seed, T[f'sp_s{seed}'].notna().sum())
    T.to_parquet(f'{S}/static2.parquet'); return T

def load_static2(cols=None):
    import pyarrow.parquet as pq
    have = pq.read_schema(f'{S}/static2.parquet').names
    return pd.read_parquet(f'{S}/static2.parquet', columns=[c for c in (cols or have) if c in have])

def attach_v(R, ST2, seed, var):
    """ST2 indexed by mid. adds the var's static columns (seed-specific ones from <name>_s<seed>)."""
    x = ST2.reindex(R.mid.to_numpy())
    for c in VSTATIC[var]:
        if c == 'v1f_s': R[c] = x[f's{seed}'].to_numpy(np.float32)
        elif c == 'v1f_m': R[c] = (x[f's{seed}'] - x[f'cut{seed}']).to_numpy(np.float32)
        elif c in ('cl_s', 'cl_m', 'sp_s', 'sp_m', 'ac_s', 'ac_m'): R[c] = x[f'{c}{seed}'].to_numpy(np.float32)
        else: R[c] = x[c].to_numpy(np.float32)
    return R
