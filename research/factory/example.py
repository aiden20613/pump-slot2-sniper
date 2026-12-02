"""One example: a live-bought factory rug (seed-1 F1 pick) with the busy_full detector P, its inputs and outcome; plus one vetoed winner."""
import json, numpy as np, pandas as pd
F = '/root/.hermes/cache/scratch/factory'; O = '/root/aiden-bot/research/factory'
R = pd.read_parquet(f'{O}/live_rows.parquet'); R = R[R.option == 'FAC-busy_full VETO 0.3']
P = pd.read_parquet(f'{F}/det/busy_full_s1.parquet').set_index('mint')
R = R.join(P[['p', 's', 'cut']], on='mint')
lab = pd.read_parquet(f'{F}/labels.parquet').set_index('mint')
f2 = pd.read_parquet(f'{F}/feats2.parquet').set_index('mint')
tr = pd.read_parquet(f'{F}/traces.parquet').set_index('mint')
L = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-11-28.parquet').set_index('mint')
cols2 = ['mb_wallets', 'mb_ntx', 'fw_known', 'fw_with_frug', 'fw_frugshare', 'pr_npairs', 'pr_seen_share', 'pr_fac_share', 'pr_fac_wal_share', 'mk_fac15', 'mk_fac60', 'nmf_n60', 'mb_outer_fac6h']
def show(m, why):
    r = R[R.mint == m].iloc[0]; l = L.loc[m]; b = lab.loc[m]
    print(f'--- {why}: {r["name"]} ({m[:8]}..), opened {pd.Timestamp(r.opened, unit="s")} UTC, live size {r["size"]} net {r.net:+.4f} SOL, ret {r.ret:+.2f}')
    print(f'    F1 score {r.s:.4f} vs cut {r.cut:.4f}; factory P (busy_full seed 1) = {r.p:.3f} -> {"VETO" if r.p >= 0.3 else "buy"} at t=0.3')
    print(f'    slot 1: SOL in curve {l.s_rsr_sol:.1f}, buyers {l.n_buyers01}, dev buy {l.dev_sol:.2f}, biggest buy {l.max_buy:.2f}; '
          f'multi-wallet txs {tr.loc[m].c_n_buy_tx01} buy txs, max {tr.loc[m].c_max_te_tx} events/tx, packed share {tr.loc[m].c_multi_te_share:.2f}')
    print('    new inputs: ' + ', '.join(f'{c}={f2.loc[m, c]:.3g}' for c in cols2))
    print(f'    early wallets earlier-coin rug share {tr.loc[m].c_w_prev_rugshare:.3f}; outcome: type {b.type}, lab {b.lab}, stop at {b.h_t_stop} s, trigger sellers {b.trig_n_sellers}, unbought sellers {b.h_n_unb_sellers}')
d28 = R[(R.day == '2026-11-28')]
fr = d28[d28.frug & (d28.p >= 0.3)].sort_values('net')
print(len(fr), 'factory rugs vetoed on 28 Nov (seed 1)')
show(fr.mint.iloc[0], 'factory rug vetoed')
w = d28[(d28.net > 0) & (d28.p >= 0.3)].sort_values('net', ascending=False)
if len(w): show(w.mint.iloc[0], 'winner vetoed (cost)')
