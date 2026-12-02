import json, pandas as pd, numpy as np, glob
S = '/root/.hermes/cache/scratch/groups'
C = pd.read_parquet(f'{S}/coins.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet'); hub = set(pd.read_parquet(f'{S}/hubs.parquet').w)
G = json.load(open(f'{S}/groups.json'))
T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
E = pd.read_parquet(f'{S}/all_e01.parquet'); CR = pd.read_parquet(f'{S}/all_cr.parquet')
for lv in ['strict', 'loose']:
    C['g_' + lv] = C.mint.map(G[lv]); sz = C['g_' + lv].map(C['g_' + lv].value_counts())
    C['gs_' + lv] = sz
C['grp'] = np.where(C.cls != 'rug', C.cls, np.where(C.gs_strict >= 3, 'rug_group3+', np.where(C.gs_strict == 2, 'rug_pair', 'rug_single')))
# appearance index: wallet -> sorted launch ts where it was creator or slot0-1 buyer (all market)
A = pd.concat([E[['user', 'ts', 'mint']].rename(columns={'user': 'w'}), CR[['creator', 'ts', 'mint']].rename(columns={'creator': 'w'})])
A = A.sort_values('ts'); AG = A.groupby('w')
first = AG.ts.apply(np.array).to_dict()
def seen(w, t0, win):
    a = first.get(w)
    if a is None: return False
    i = np.searchsorted(a, t0) - 1      # strictly earlier launches
    return i >= 0 and a[i] >= t0 - win and a[i] < t0
rows = []
for c in C.itertuples():
    ww = W[W.mint == c.mint]
    vis = ww[ww.role.isin(['creator', 'early'])]
    vis = vis[~vis.wallet.isin(hub)]
    sel = ww[ww.role.str.startswith('seller')]
    d = dict(mint=c.mint, grp=c.grp)
    for lab, win in [('6h', 6 * 3600), ('7d', 7 * 86400)]:
        s = [seen(w, c.t0 - 1, win) for w in vis.wallet]
        d['vis_seen_' + lab] = np.mean(s) if s else np.nan
        d['cr_seen_' + lab] = seen(c.creator, c.t0 - 1, win)
        sl = [seen(w, c.t0 - 1, win) for w in sel.wallet]
        d['sel_seen_' + lab] = np.mean(sl) if sl else np.nan
    tot = sel.sol.sum()
    d['crash_sol_visible'] = sel[sel.role.isin(['seller:early01', 'seller:creator'])].sol.sum() / tot if tot else np.nan
    d['crash_sol_never_bought'] = sel[sel.role == 'seller:never_bought'].sol.sum() / tot if tot else np.nan
    d['n_vis_nonhub'] = len(vis); d['n_hub_early'] = (ww.role.eq('early') & ww.wallet.isin(hub)).sum()
    rows.append(d)
X = pd.DataFrame(rows).merge(C, on=['mint', 'grp'])
# F1 inputs from pipeline launches (<=26 Nov) and decisions rug_p
L = pd.concat([pd.read_parquet(f, columns=['mint', 's_rsr_sol', 'dev_sol', 's_buy_sol', 'n_buyers01', 'max_buy', 'w_known', 'cr_prev', 'k_full_crash6h', 'cp_n_1h'])
               for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-2[3-6].parquet'))]).drop_duplicates('mint')
X = X.merge(L.rename(columns={'dev_sol': 'p_dev'}), on='mint', how='left')
rp = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    r = json.loads(l)
    if r.get('rug_p') is not None and r.get('mint'): rp[r['mint']] = r['rug_p']
X['rug_p'] = X.mint.map(rp)
FW = pd.read_parquet('/root/.hermes/cache/scratch/rugmodel_live/rm_feats27.parquet', columns=['mint', 'fw_n', 'fw_new_sh', 'fw_w_rug60', 'fw_any_max', 'fw_ov_rug', 'fw_ov_vis', 'fw_idle_sh'])
X = X.merge(FW, on='mint', how='left')
X['margin'] = X.score / X.cutoff
X.to_parquet(f'{S}/why.parquet')
cols = ['vis_seen_6h', 'vis_seen_7d', 'cr_seen_7d', 'sel_seen_7d', 'crash_sol_visible', 'crash_sol_never_bought', 'n_vis_nonhub', 'n_hub_early']
print(X.groupby('grp')[cols].mean().round(3).to_string())
print(X.groupby('grp').size().to_string())
c2 = ['margin', 'score', 'dev_sol', 'early_sol', 'n_early', 's_rsr_sol', 'n_buyers01', 'max_buy', 'w_known', 'cr_prev', 'rug_p', 'fw_n', 'fw_new_sh', 'fw_w_rug60', 'fw_ov_rug', 'fw_any_max']
print(X.groupby('grp')[c2].median().round(3).T.to_string())
print('coverage pipeline', X.s_rsr_sol.notna().mean(), 'rug_p', X.rug_p.notna().mean(), 'fw', X.fw_n.notna().mean())
# rug_p distribution
for g, x in X.groupby('grp'): print(g, 'rug_p>=0.3', (x.rug_p >= 0.3).mean().round(3), 'n', x.rug_p.notna().sum())
