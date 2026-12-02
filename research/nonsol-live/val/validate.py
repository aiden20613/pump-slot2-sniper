"""Validation of the nonsol-live engine copy on 2026-11-22 (replays from state-2026-11-21, see run_val.sh).
2. default scope vs pipeline/launches/2026-11-22.parquet (the live nightly export): every column equal
3. --scope all: SOL rows vs the live binary's rows: slot-0/1 inputs + outcome equal; history inputs: share differing
"""
import gzip, json, hashlib, sys
import numpy as np, pandas as pd
V = '/root/aiden-bot/research/nonsol-live/val'
out = []
def p(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

def raw(d, f='launches.jsonl.gz'):
    return gzip.open(f'{V}/{d}/{f}').read()
a, b = raw('live'), raw('sol')
p(f'1. launches.jsonl: live {len(a)} bytes sha {hashlib.sha256(a).hexdigest()[:16]}, new default scope {len(b)} bytes sha {hashlib.sha256(b).hexdigest()[:16]}: identical={a == b}')

def load(d):
    return [json.loads(l) for l in gzip.open(f'{V}/{d}/launches.jsonl.gz', 'rt')]
L = load('sol')
P = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-11-22.parquet')
J = pd.DataFrame(L)
J['day'] = pd.to_datetime(J.ts, unit='s', utc=True).dt.strftime('%Y-%m-%d')
J = J[J.day == '2026-11-22'].reset_index(drop=True)
p(f'2. pipeline parquet rows {len(P)}, replay rows of the day {len(J)}')
bad = []
for c in P.columns:
    if c not in J.columns: bad.append((c, 'missing')); continue
    x, y = P[c].to_numpy(), J[c].to_numpy()
    if P[c].dtype.kind == 'f':
        eq = (x == y.astype(float)) | (np.isnan(x) & np.isnan(y.astype(float)))
    else:
        eq = np.array([(u == v) or (u is None and v is None) or (isinstance(u, float) and isinstance(v, float) and np.isnan(u) and np.isnan(v)) for u, v in zip(x, y)])
    if not eq.all(): bad.append((c, int((~eq).sum())))
p(f'   columns compared {len(P.columns)}; columns with any difference: {bad if bad else "none"} (order kept: {(P.mint.values == J.mint.values).all()})')

LA = pd.DataFrame(load('all'))
p(f'3. --scope all rows {len(LA)}: non-SOL {LA.quote_mint.notna().sum()}, SOL {LA.quote_mint.isna().sum()}')
S = LA[LA.quote_mint.isna()].set_index('mint')
R = pd.DataFrame(L).set_index('mint')
com = R.index.intersection(S.index)
p(f'   SOL rows live {len(R)}, all-scope SOL rows {len(S)}, common {len(com)}')
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
S01 = ['full_tx', 'cu_price', 'tip_lamports', 'alt', 's_trades', 's_rsr_sol', 'dev_sol', 's_buy_sol', 's_sell_sol',
       'creator_sold_by_s1', 'n_buyers01', 'n_buyers0', 'max_buy', 'name_len', 'sym_upper', 'hour']
OUTC = ['ret', 'why', 'secs', 'gap', 'hole', 'entry_vsr', 'entry_vtr', 'entry_fee_bps', 'exit_vsr', 'exit_vtr', 'n_trades']
def eqcol(c):
    x = R.loc[com, c]; y = S.loc[com, c]
    if x.dtype.kind == 'f' or y.dtype.kind == 'f':
        x = x.astype(float); y = y.astype(float)
        return ((x == y) | (x.isna() & y.isna())).mean()
    return (x == y).mean()
p('   slot-0/1 inputs equal: ' + ', '.join(f'{c} {eqcol(c)*100:.2f}%' for c in S01))
p('   outcome equal: ' + ', '.join(f'{c} {eqcol(c)*100:.2f}%' for c in OUTC))
hist = [c for c in FP if c not in S01]
rows_all_eq = np.ones(len(com), bool)
for c in hist:
    x = R.loc[com, c].astype(float).to_numpy(); y = S.loc[com, c].astype(float).to_numpy()
    rows_all_eq &= (x == y) | (np.isnan(x) & np.isnan(y))
p(f'   history inputs ({len(hist)}): rows with all of them equal {rows_all_eq.mean()*100:.2f}%')
p('   per history input, % of SOL rows equal: ' + ', '.join(f'{c} {eqcol(c)*100:.1f}' for c in hist))
open(f'{V}/validation_1122.txt', 'w').write('\n'.join(out) + '\n')
