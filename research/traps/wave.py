"""4 Dec 11:00-12:45 UTC waves: V1F seed-1 (= live model) picks and what each defence does there."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traps'); from common import *
TAG = sys.argv[1] if len(sys.argv) > 1 else 's1'; VARS = sys.argv[2].split(',') if len(sys.argv) > 2 else None
a, b = 1796342400 + 11 * 3600, 1796342400 + 12.75 * 3600
nm = {}
for l in open(f'{C}/replay_1204.jsonl'):
    d = json.loads(l); nm[d['mint']] = d.get('k_nm')
L = pd.read_parquet(f'{R}/legs_{TAG}.parquet'); L = L[(L.seed == 1) & (L.ts >= a) & (L.ts < b)].copy()
L['name'] = L.mint.map(nm)
P = pd.read_parquet(f'{C}/pit.parquet', columns=['mint', 'early_sol', 'n_past', 'm_ret', 'lose_sh', 'same_n24'])
FL = trap_flags(P[P.mint.isin(L.mint)])
base = L[L['var'] == 'V1F']
wave = base.name.str.contains('warren|claude|quantum', na=False)
print(f"V1F seed 1 picks 11:00-12:45: {len(base)} buys, {base.sol.sum():+.3f} SOL, rugs {base.rug.sum()}; "
      f"wave names {wave.sum()} buys {base[wave].sol.sum():+.3f} SOL, rugs {base[wave].rug.sum()}")
print(base.assign(trap=base.mint.isin(FL['T10_40']), L60=base.mint.isin(FL['L10_60']))[['name', 'ret', 'size', 'sol', 'trap', 'L60']].round(3).to_string())
rows = []
for v, g in L.groupby('var'):
    if VARS and v not in VARS: continue
    skipped = base[~base.mint.isin(g.mint)]; added = g[~g.mint.isin(base.mint)]
    rows.append(dict(var=v, buys=len(g), sol=g.sol.sum(), rugs=int(g.rug.sum()), skipped=len(skipped), skipped_sol=skipped.sol.sum(),
                     skipped_rugs=int(skipped.rug.sum()), added=len(added), added_sol=added.sol.sum()))
O = pd.DataFrame(rows).sort_values('sol', ascending=False); O.round(3).to_csv(f'{R}/wave_{TAG}.csv', index=False)
pd.set_option('display.width', 200); print(O.round(3).to_string(index=False))
