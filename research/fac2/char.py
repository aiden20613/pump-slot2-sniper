"""Stage 1: characterise the low-peak fast-dump rugs (candidate 'factory v2') vs old factory (F1/F2/U) and other rugs.
Reads pipeline-fac/cache (labels, rt, feats2, traces, scores F1_s1) + pipeline/launches (read-only) + research/live/rug_peak.parquet.
Per rug (20 Nov .. 1 Dec): trigger-window sellers + roles, dumper wallet, wallet reuse, slot-0-1 build, names, timing.
-> fac2/char_rugs.parquet, prints tables."""
import glob, numpy as np, pandas as pd
C = '/root/aiden-bot/pipeline-fac/cache'
L = pd.read_parquet(f'{C}/labels.parquet')
L = L[L.day >= '2026-11-10'].copy()
P = pd.read_parquet('/root/aiden-bot/research/live/rug_peak.parquet')[['mid', 'entry_mc', 'peak_mc', 'dump_mc', 't_dump', 'peak_rel']]
lf = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] >= '2026-11-10']
LA = pd.concat([pd.read_parquet(f, columns=['mint', 'name', 'symbol', 'creator', 's_rsr_sol', 'dev_sol', 's_buy_sol', 'n_buyers01',
                                            'max_buy', 'cr_prev', 'name_n_6h', 'cp_n_1h', 'hour', 'tip_lamports', 'cu_price']) for f in lf]).drop_duplicates('mint')
X = L.merge(LA, on='mint', how='left')
F2 = pd.read_parquet(f'{C}/feats2.parquet', columns=['mint', 'mb_wallets', 'mb_ntx', 'mb_sol_share', 'mb_outer_id', 'fw_known', 'fw_frugs', 'fw_frugshare', 'fw_orugshare', 'pr_fac_share', 'x_payer_is_creator'])
TR = pd.read_parquet(f'{C}/traces.parquet', columns=['mint', 'c_multi_te_share', 'c_max_te_tx', 'x_jito_tip', 'c_fee_sol', 'c_creator_pre_sol', 'c_creator_left_sol', 'c_b01_round', 'c_n_b01'])
X = X.merge(F2, on='mint', how='left').merge(TR, on='mint', how='left')
# F1 picks (production walk-forward seed 1)
S = pd.concat([pd.read_parquet(f, columns=['mint', 's', 'cut']) for f in sorted(glob.glob(f'{C}/scores/F1_s1_*.parquet'))]).drop_duplicates('mint')
X = X.merge(S, on='mint', how='left'); X['pick'] = X.s >= X.cut
R = X[X.rug & (X.day >= '2026-11-20')].merge(P, on='mid', how='left')
# ---- sellers from rug trades
files = [f for f in sorted(glob.glob(f'{C}/rt/*.parquet')) if f.split('/')[-1][:10] >= '2026-11-20']
T = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'slot', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'user', 'ets', 'vsr', 'vtr', 'recv_us']) for f in files) if len(d)], ignore_index=True)
T = T.drop_duplicates(['sig', 'ei']); T = T[T.mid.isin(R.mid)]
T = T.merge(R[['mid', 'ts', 'creator']], on='mid'); T['t'] = T.ets - T.ts; T['px'] = T.vsr / T.vtr
T = T.sort_values(['mid', 'slot', 'recv_us', 'ei']).reset_index(drop=True)
rows = []
for mid, g in T.groupby('mid', sort=False):
    u = g.user.to_numpy(object); ib = g.is_buy.to_numpy(); rel = g.rel.to_numpy(); sl = g.slot.to_numpy(); sol = g.sol.to_numpy(); t = g.t.to_numpy(); px = g.px.to_numpy()
    c = g.creator.iloc[0]; role = {}; first = {}
    for ui, b, r in zip(u, ib, rel):
        if ui in role: continue
        role[ui] = 'creator' if ui == c else ('unbought' if not b else ('b0' if r == 0 else 'b1' if r == 1 else ('b2' if r == 2 else 'late')))
    pre = rel <= 2
    if not pre.any(): continue
    pe = px[pre][-1]; post = (rel > 2) & (t <= 120)
    k = np.nonzero(post & (px <= 0.8 * pe))[0]
    if not len(k): continue
    cs = sl[k[0]]; win = (ib == 0) & (sl >= cs - 3) & (sl <= cs)
    tot = sol[win].sum(); ss = pd.Series(sol[win]).groupby(u[win]).sum().sort_values(ascending=False)
    dumper = ss.index[0]
    bought = sol[(ib == 1) & (u == dumper)].sum()
    d = dict(mid=mid, n_sellers=len(ss), top_share=ss.iloc[0] / tot, dumper=dumper, dumper_role=role[dumper], dump_sol=tot,
             dumper_buy_sol=bought, dumper_buy_rel=int(rel[(ib == 1) & (u == dumper)].min()) if bought > 0 else -1,
             trig_rel=int(rel[k[0]]), sells_before=float(sol[(ib == 0) & (sl < cs - 3) & (rel <= 2)].sum()))
    # same wallet buys in one tx with others (multi-wallet buy) at slot 0-1
    b01 = g[(g.is_buy == 1) & (g.rel <= 1) & (g.user != c)]
    nw = b01.groupby('sig').user.nunique()
    d['multi_tx_wallets'] = int(b01[b01.sig.isin(nw[nw >= 2].index)].user.nunique())
    d['dumper_in_multi'] = bool(dumper in set(b01[b01.sig.isin(nw[nw >= 2].index)].user))
    rows.append(d)
B = pd.DataFrame(rows)
R = R.merge(B, on='mid', how='left')
R['new'] = (R.lab == 'other_rug') & (R.peak_mc <= 72) & (R.peak_mc >= 50) & (R.t_dump <= 6)
R['grp'] = np.where(R.lab == 'factory', 'old factory', np.where(R.new, 'NEW low-peak fast', 'other rug'))
R.to_parquet('/root/aiden-bot/research/fac2/char_rugs.parquet')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print('rugs per day by group (all launches)')
print(pd.crosstab(R.day, R.grp))
print('\nbusy (>=8 SOL slot1) rugs per day')
print(pd.crosstab(R[R.s_rsr_sol >= 8].day, R[R.s_rsr_sol >= 8].grp))
print('\nF1 picks (seed 1) rugs per day')
print(pd.crosstab(R[R.pick].day, R[R.pick].grp))
W = R[R.day >= '2026-11-26']
med = lambda s: s.median()
print('\n26 Nov - 1 Dec, medians / shares per group')
agg = W.groupby('grp').agg(n=('mid', 'size'), busy=('s_rsr_sol', lambda s: (s >= 8).mean()), s_rsr=('s_rsr_sol', med), dev=('dev_sol', med),
                           others01=('s_buy_sol', med), nbuy01=('n_buyers01', med), maxbuy=('max_buy', med), entry_mc=('entry_mc', med), peak=('peak_mc', med),
                           t_dump=('t_dump', med), ret=('ret', med), n_sellers=('n_sellers', med), top_share=('top_share', med), dump_sol=('dump_sol', med),
                           mb_w=('mb_wallets', med), mb_any=('mb_wallets', lambda s: (s > 0).mean()), multi_te=('c_multi_te_share', med),
                           jito=('x_jito_tip', lambda s: (s > 0).mean()), cr_left=('c_creator_left_sol', med), fw_frugsh=('fw_frugshare', med),
                           fw_known=('fw_known', med), cr_new=('cr_prev', lambda s: (s == 0).mean()), name_rep=('name_n_6h', lambda s: (s > 0).mean()),
                           pick=('pick', 'mean'))
print(agg.T.round(3).to_string())
print('\ndumper role share per group (26 Nov-1 Dec)')
print(pd.crosstab(W.grp, W.dumper_role, normalize='index').round(3))
print('\ndumper bought at rel (-1 = never bought on curve)')
print(pd.crosstab(W.grp, W.dumper_buy_rel.clip(-1, 5), normalize='index').round(3))
# wallet reuse
for g in ['old factory', 'NEW low-peak fast', 'other rug']:
    s = W[W.grp == g]
    vc = s.dumper.value_counts(); cv = s.creator.value_counts()
    print(f'\n{g}: {len(s)} rugs, distinct dumpers {len(vc)}, coins by dumpers seen >=2x {vc[vc >= 2].sum()} ({vc[vc>=2].sum()/max(len(s),1):.0%}), top dumper {vc.iloc[0] if len(vc) else 0} coins;'
          f' distinct creators {len(cv)}, creators reused {cv[cv >= 2].sum()}')
# dumpers of NEW seen in old factory rugs (any role) ?
facu = set(T[T.mid.isin(R[R.lab == 'factory'].mid)].user)
newd = W[W.grp == 'NEW low-peak fast']
print('\nNEW dumpers that also traded in an old-factory rug (20 Nov-1 Dec):', f"{newd.dumper.isin(facu).mean():.1%}", ' creators:', f"{newd.creator.isin(facu).mean():.1%}")
oth = W[W.grp == 'other rug']; print('other-rug dumpers in old factory rugs:', f"{oth.dumper.isin(facu).mean():.1%}")
print('\nNEW: hour-of-day counts'); print(newd.hour.value_counts().sort_index().to_dict())
print('\nNEW top names'); print(newd.name.str.lower().value_counts().head(15).to_dict())
print('\nNEW t_dump distribution'); print(newd.t_dump.value_counts().sort_index().to_dict())
print('\nNEW busy picks examples'); print(newd[newd.pick][['day', 'name', 'symbol', 's_rsr_sol', 'dev_sol', 'n_buyers01', 'entry_mc', 'peak_mc', 't_dump', 'ret', 'dumper_role', 'n_sellers', 'dump_sol', 'mb_wallets']].head(20).to_string())
