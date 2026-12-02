"""Gain share by input group for each detector (mean over seeds and days) + top 15 inputs. -> importance.txt"""
import glob, sys, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/factory')
from wf import FP, FAST, GROUPS
F = '/root/.hermes/cache/scratch/factory'; O = '/root/aiden-bot/research/factory'
G = {**{f: 'F1 fp inputs' for f in FP}, **{f: 'F1 fast name/symbol rug memory' for f in FAST}, 's': 'F1 score/margin', 'margin': 'F1 score/margin', 'c_w_known': 'trace wallet'}
for g, l in GROUPS.items():
    for f in l: G[f] = f'trace {g}'
def grp(f):
    if f in G: return G[f]
    for p, n in (('fw_', 'NEW factory wallet history'), ('mk_', 'NEW market factory share'), ('nmf_', 'NEW name/symbol factory memory'), ('syf_', 'NEW name/symbol factory memory'),
                 ('mb_', 'NEW multi-buy wallets/program'), ('pr_', 'NEW wallet-pair co-occurrence'), ('x_payer', 'NEW payer==creator')):
        if f.startswith(p): return n
    return 'other'
out = []
for f in sorted(glob.glob(f'{F}/det/imp_*_s1.parquet')):
    nm = f.split('imp_')[1].replace('_s1.parquet', '')
    I = pd.concat([pd.read_parquet(x) for x in glob.glob(f'{F}/det/imp_{nm}_s*.parquet')])
    I['g'] = I.feat.map(grp)
    m = I.groupby(['seed', 'day', 'g']).gain.sum().groupby('g').mean().sort_values(ascending=False)
    out.append(f'== {nm}: gain share by group'); out.append((m * 100).round(1).to_string())
    t = I.groupby('feat').gain.mean().sort_values(ascending=False).head(15)
    out.append('top 15 inputs: ' + ', '.join(f'{k} {v*100:.1f}%' for k, v in t.items()))
txt = '\n'.join(out); print(txt); open(f'{O}/importance.txt', 'w').write(txt + '\n')
