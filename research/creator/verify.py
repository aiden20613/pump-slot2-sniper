"""Verify the extracted create-tx balances on today's 27 'factory' coins vs the RPC funding trace."""
import json, pandas as pd
F = json.load(open('/root/.hermes/cache/scratch/factory_funding.json')); W = F['wallets']
X = pd.read_parquet('raw/2026-11-23.parquet').sort_values('recv_us').drop_duplicates('mint')
rows = []
for m, c in F['coins'].items():
    x = X[X.mint == m]; w = W.get(c['creator'], {})
    r = dict(mint=m[:8], name=c['name'][:16], creator=c['creator'][:8], rpc_fund_sol=w.get('fund_sol'),
             fund_lag_s=(c['t0'] - w['fund_t']) if w.get('fund_t') else None, rpc_wallet_ntx=w.get('n_tx'))
    if len(x):
        x = x.iloc[0]
        r.update(found=True, creator_eq=x.creator == c['creator'], user_eq=x.user == c['creator'], user_pre=round(x.us_pre, 4),
                 dev_buy=round(x.us_buy_sol, 3), dev_share=round(x.us_buy_sol / x.us_pre, 3) if x.us_pre else None,
                 user_post=round(x.us_post, 4), tx_buyers=x.tx_n_buyers, signers=x.n_signers, fund_n=x.fund_n)
    else:
        r['found'] = False
    rows.append(r)
R = pd.DataFrame(rows)
R['pre_minus_fund'] = (R.user_pre - R.rpc_fund_sol).round(4)
pd.set_option('display.width', 250)
print(R.to_string())
R.to_csv('verify_factory.csv', index=False)
fr = R[R.fund_lag_s.between(0, 5)]
print(f'\nfound {R.found.sum()}/27; funded <=5 s before create: {len(fr)}; |pre - fund| < 0.01 SOL on those: '
      f'{(fr.pre_minus_fund.abs() < 0.01).sum()}; dev_share median {R.dev_share.median():.2f}')
