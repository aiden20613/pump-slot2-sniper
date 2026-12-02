"""STAGE 3 table: chosen causal features with timing / fake-ease labels + their numbers from sep_all.csv."""
import pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/rugstudy'
A = pd.read_csv(f'{S}/sep_all.csv').drop_duplicates('feat').set_index('feat')
F1IN = set(__import__('json').load(open('/root/aiden-bot/models-live/f1.json'))['features'])
# feat: (plain name, source, ready by, ease to fake, note)
L = [
 ('c_w_prev_rugshare', 'early wallets: rug share of their earlier coins', 'relay+memory', 'slot 1', 'hard', 'needs wallet->outcome memory; window-only history here'),
 ('k_last_gap_s', 'creator last tx before create (s ago)', 'RPC 1 call', 'slot 1', 'medium', 'funded seconds before'),
 ('k_fund_gap_s', 'creator funded N s before create', 'RPC 2 calls', 'slot 1', 'medium', ''),
 ('k_fund_sol', 'creator funding amount (SOL)', 'RPC 2 calls', 'slot 1', 'easy', ''),
 ('k_funder_prev_rug_creator', 'creator funded by an earlier RUG creator', 'RPC + memory', 'slot 1', 'medium', 'burner chain'),
 ('mt_sha_prev_rug', 'same image bytes used by an earlier rug (6 h)', 'metadata+image', 'slot 1-2', 'easy', 'image fetch ~250 ms'),
 ('mt_img_prev_rug', 'same image link used by an earlier rug (6 h)', 'metadata JSON', 'slot 1', 'easy', ''),
 ('mt_tw_prev_n', 'twitter link reused by earlier coins (6 h)', 'metadata JSON', 'slot 1', 'easy', 'news-status links'),
 ('mt_web_prev_n', 'website reused by earlier coins (6 h)', 'metadata JSON', 'slot 1', 'easy', 'only 51% have a site'),
 ('c_fee_sol', 'create tx fee (priority) SOL', 'relay full tx', 'slot 0', 'easy', ''),
 ('x_n_xfers', 'tip/fee transfers inside the create tx (0 = none)', 'relay full tx', 'slot 0', 'easy', '~fp_tip; F1 has tip_lamports'),
 ('mtx_max', 'max buys in one tx at slots 0-1', 'relay logs', 'slot 1', 'medium', 'in launch table, not in F1'),
 ('c_multi_te_share', "share of others' slot0-1 SOL in multi-wallet buy txs", 'relay logs', 'slot 1', 'medium', 'needs splitting into 1 tx/wallet'),
 ('c_b01_round', 'share of slot0-1 buys on exact 0.01 SOL', 'relay logs', 'slot 1', 'trivial', ''),
 ('c_creator_left_sol', 'creator SOL left after the dev buy', 'relay full tx', 'slot 0', 'easy', ''),
 ('cp_n_1h', 'same-name copies in the last hour', 'relay memory', 'slot 0', 'easy', 'already in F1'),
 ('k_full_crash6h', 'launch-template crash share 6 h', 'relay memory', 'slot 1', 'medium', 'already in F1'),
 ('m_xfer_rcpt_s1', 'wallets that got tokens by transfer by slot +1', 'RPC (mint sigs + txs)', 'slot 1 +~0.1 s', 'medium', 'pre-buy fan-out'),
 ('m_xfer_s2', 'token transfers by slot +2 (our buy slot)', 'RPC', 'slot 2 (after decision)', 'medium', ''),
 ('x_cu', 'compute units used by the create tx', 'relay full tx', 'slot 0', 'easy', ''),
 ('c_ata_first_share', 'slot0-1 buy txs with no compute budget (bundle-style)', 'relay logs', 'slot 1', 'easy', ''),
 ('c_b01_top_share', "biggest slot0-1 buyer's share (low = many equal wallets)", 'relay logs', 'slot 1', 'easy', ''),
 ('k_fresh', 'creator wallet has <= 2 earlier txs', 'RPC 1 call', 'slot 1', 'easy', ''),
 ('f_failed_s1', 'failed txs on the mint at slots 0-1 (lost snipes)', 'RPC sigs / frames', 'slot 1 +~0.1 s', 'hard', 'more = real demand = fewer rugs'),
 ('b_veteran_share', 'slot0-1 buyers with >= 50 earlier txs', 'RPC 1 call/wallet', 'slot 1 +~0.1 s', 'medium', 'factory buyers are OLD wallets'),
 ('c_host_risky', 'metadata host = 2 hosts used by factories', 'create event', 'slot 0', 'trivial', 'in-sample pick'),
 ('pf_followers', 'creator pump.fun profile followers', 'pump.fun API', 'slot 1 (150 ms)', 'easy', '15% coverage'),
 ('b_fresh_share', 'slot0-1 buyers that are fresh wallets', 'RPC', 'slot 1 +~0.1 s', '-', 'NO signal (0.51)'),
 ('pf_created_before50', 'coins this creator made before (pump.fun API)', 'pump.fun API', 'slot 1', '-', 'NO signal'),
]
rows = []
for f, nm, src, when, ease, note in L:
    if f not in A.index: continue
    a = A.loc[f]
    dirn = '+' if a.auc_busy >= 0.5 else '-'
    rows.append(dict(feature=f, meaning=nm, source=src, ready=when, auc_busy=max(a.auc_busy, 1 - a.auc_busy), auc_given_f1=max(a.auc_busy_given_f1, 1 - a.auc_busy_given_f1),
                     auc_pick=max(a.auc_pick, 1 - a.auc_pick), dir=dirn, cov=a.cov_busy, risk20_rug=a.pick_risk20_rug, lift=a.pick_lift, risk20_ret=a.pick_risk20_ret,
                     rest_ret=a.pick_rest_ret, fake=ease, inF1='yes' if f in F1IN or f in ('cp_n_1h', 'k_full_crash6h') else 'no', note=note))
T = pd.DataFrame(rows).sort_values('auc_given_f1', ascending=False)
T.to_csv(f'{S}/stage3_table.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_colwidth', 60)
print(T.round(3).to_string(index=False))
