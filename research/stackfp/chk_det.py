"""Stage-1 check: this study's detector veto (seed 1) vs the research/factory picks_s1 (VETO 0.3 kept set) on 30 Oct-28 Nov."""
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/stackfp'
Pk = pd.read_parquet('/root/aiden-bot/research/factory/picks_s1.parquet')
print(Pk.option.unique()[:30])
base = Pk[Pk.option == 'F1 (live)']; ve = Pk[Pk.option == 'FAC-busy_full VETO 0.3']
p = pd.read_parquet(f'{R}/cache/det/busy_full_s1.parquet').drop_duplicates('mint').set_index('mint').p
# research: F1 picks after the cap; vetoed = in base but not in veto set (cap interactions aside)
b = base[base.day <= '2026-11-28']; mine_veto = p.reindex(b.mint).fillna(0).to_numpy() >= 0.3
res_kept = b.mint.isin(set(ve.mint)).to_numpy()
print('F1 picks (after cap) 30 Oct-28 Nov:', len(b), ' research vetoed approx', (~res_kept).sum(), ' mine vetoed', mine_veto.sum())
print('agreement on veto decision:', ((~res_kept) == mine_veto).mean())
print('research-kept but mine vetoed', (res_kept & mine_veto).sum(), ' research-vetoed but mine kept', (~res_kept & ~mine_veto).sum())
