"""Evaluate rug-factory protection methods on REAL live trades.
  (i) recorder window: trades opened from the recorder's first create (28 Nov 06:56 UTC) to now
  (ii) whole live F1 period (24 Nov 03:46 -> now) for methods that need no recorder data (A1, A2)
Each method only removes a trade (skip: net 0) or re-prices it with a sale at the warning time + d slots (sell), live sizes kept.
Writes research/protect/{summary.txt, methods.csv, per_day.csv, names.csv, signals.csv}, scratch/protect/res.parquet"""
import json, gzip, os, sys, re, unicodedata, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/protect')
from curve import load_curves, Pricer, label_types
P = '/root/.hermes/cache/scratch/protect'; O = '/root/aiden-bot/research/protect'
D_SELL = int(os.environ.get('DSELL', 2))
T = pd.read_parquet(f'{P}/trades.parquet')
R = pd.read_parquet(f'{P}/rec.parquet')
REC0 = 1795848983.0
T['inrec'] = T.opened >= REC0
assert T.inrec.sum() == len(R), (T.inrec.sum(), len(R))
# ---------------- labels
Lb = pd.read_parquet(f'{P}/fac/labels.parquet', columns=['mint', 'lab', 'type', 'ret']).drop_duplicates('mint').set_index('mint')
T['lab'] = Lb.lab.reindex(T.mint).to_numpy(); T['type'] = Lb.type.reindex(T.mint).to_numpy()
G = load_curves(); PR = Pricer(G)
# own labels for trades without a launch-table label (30 Nov): paper outcome ret + labels.py rules on our curve rows
OUT = {}
need = set(T.mint[T.lab.isna()]) | set(R.mint[R.day.isin(['2026-11-28', '2026-11-29'])])
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    if '"mint":"' in l:
        r = json.loads(l)
        if r['mint'] in need: OUT[r['mint']] = r
Rw = R.copy()
rug_ret = {m: (OUT[m]['ret'] if m in OUT and not OUT[m].get('gap') else None) for m in Rw.mint}
lt = label_types(G, Rw, dict(zip(Rw.mint, Rw.creator)), dict(zip(Rw.mint, Rw.cts)), rug_ret)
Rw['lab_own'] = Rw.mint.map(lambda m: (lt.get(m) or (None, None))[0]); Rw['type_own'] = Rw.mint.map(lambda m: (lt.get(m) or (None, None))[1])
Rw['lab_tab'] = Lb.lab.reindex(Rw.mint).to_numpy()
par = Rw[Rw.lab_tab.notna() & Rw.lab_own.notna()]
parity = f'label parity (own rules on our relay rows vs labels.parquet, 28-29 Nov window trades): {len(par)} trades, equal {(par.lab_tab == par.lab_own).mean()*100:.1f}%'
own = dict(zip(Rw.mint, Rw.lab_own)); owt = dict(zip(Rw.mint, Rw.type_own))
miss = T.lab.isna()
T.loc[miss, 'lab'] = T.mint[miss].map(own); T.loc[miss, 'type'] = T.mint[miss].map(owt)
T['frug'] = T.lab == 'factory'; T['rug'] = T.ret < -0.4; T['orug'] = T.rug & ~T.frug; T['win'] = T.net > 0
# ---------------- helpers
def dd(x):
    c = np.cumsum(np.nan_to_num(np.asarray(x, float)));
    return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
def fold(s):
    s = unicodedata.normalize('NFKC', str(s or '')).lower()
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))
    return ''.join(c for c in s if c.isalnum())
T['key'] = T.name.map(fold)
# ---------------- A1: generic rug veto (logged rug_p; before the shadow log started (27 Nov ~18h) the research rc seed 1 from live_rows)
LR = pd.read_parquet('/root/aiden-bot/research/factory/live_rows.parquet')
def lr_skip(opt):
    x = LR[LR.option == opt].drop_duplicates('id').set_index('id').skip
    return T.id.map(x)
a1_res = lr_skip('F1 + rug veto 0.3')
T['a1_src'] = np.where(T.rug_p.notna(), 'logged', np.where(a1_res.notna(), 'research', 'none'))
T['A1'] = np.where(T.rug_p.notna(), T.rug_p >= 0.3, a1_res.fillna(False).astype(bool))
# ---------------- A2: factory detector seed 1 (24-28 Nov: research/factory live_rows; 28-29 Nov rebuilt here), 4-seed mean (28-29 Nov rebuilt)
def detp(seed):
    f = f'{P}/fac/det/busy_full_s{seed}_2026-11-28_2026-11-29.parquet'
    if not os.path.exists(f): return None
    d = pd.read_parquet(f).drop_duplicates('mint').set_index('mint').p
    return T.mint.map(d)
p1 = detp(1)
det_note = []
for t in (0.3, 0.1):
    old = lr_skip(f'FAC-busy_full VETO {t}')
    col = f'A2_{t}'
    if p1 is not None:
        new = (p1.fillna(0) >= t) & p1.notna()
        # parity on 28 Nov: rebuilt vs research skip flags
        m28 = (T.day == '2026-11-28') & old.notna() & p1.notna()
        det_note.append(f'detector rebuild parity 28 Nov VETO {t}: {int(m28.sum())} trades, same decision {((old[m28].astype(bool)) == new[m28]).mean()*100:.1f}%')
        T[col] = np.where(T.day <= '2026-11-27', old.fillna(False).astype(bool), new)
        T[col + '_scored'] = np.where(T.day <= '2026-11-27', old.notna(), p1.notna())
    else:
        T[col] = old.fillna(False).astype(bool); T[col + '_scored'] = old.notna()
ps = [detp(s) for s in (1, 2, 3, 4)]
if all(p is not None for p in ps):
    pm = pd.concat(ps, axis=1).mean(axis=1)
    for t in (0.3, 0.1):
        T[f'A2m_{t}'] = (pm.fillna(0) >= t) & pm.notna(); T[f'A2m_{t}_scored'] = pm.notna()
# ---------------- recorder window: B signals with fire times (s after the create reached pump-feed)
W = T[T.inrec].merge(R[[c for c in R.columns if c not in T.columns or c == 'id']], on='id').sort_values('opened').reset_index(drop=True)
ST = {r.id: PR.setup(r) for r in W.itertuples()}
anc = [PR.anchor(r, ST[r.id]) for r in W.itertuples()]; anc = np.array([a for a in anc if a is not None])
anchor = f'anchor: real sale proceeds / curve model before our sale: {len(anc)} trades, median {np.median(anc):.4f}, within 1% {(abs(anc-1) < 0.01).mean()*100:.1f}%'
inf = np.inf
def tnum(v):
    try:
        v = float(v); return v if np.isfinite(v) else inf
    except Exception: return inf
fire = {}
ti = W.img_t.map(tnum).to_numpy(); tj = W.json_t.map(tnum).to_numpy(); tf = W.fl_t.map(tnum).to_numpy() if 'fl_t' in W else np.full(len(W), inf)
tdec = W.t_dec.to_numpy()
def sel(cond_causal, cond_late, t):
    """fire time: t if the condition holds with data known at our buy (causal counts) or later (counts at arrival)"""
    c1 = np.asarray(cond_causal, bool) & (t <= tdec); c2 = np.asarray(cond_late, bool) & ~c1
    return np.where(c1 | c2, t, inf)
for h in (6, 24):
    fire[f'B1 image reused by a rug {h}h'] = sel(W[f'img_rug{h}'].fillna(0) > 0, W[f'img_rug{h}_l'].fillna(0) > 0, ti)
    fire[f'B1 image reused (any launch) {h}h'] = sel(W[f'img_any{h}'].fillna(0) > 0, W[f'img_any{h}_l'].fillna(0) > 0, ti)
for k, nm in (('tw', 'twitter'), ('web', 'website'), ('tg', 'telegram')):
    fire[f'B2 {nm} reused by a rug 24h'] = sel(W[f'{k}_rug'] > 0, W[f'{k}_rug_l'] > 0, tj)
    fire[f'B2 {nm} reused (any) 24h'] = sel(W[f'{k}_any'] > 0, W[f'{k}_any_l'] > 0, tj)
fire['B2 any link reused by a rug'] = np.minimum.reduce([fire[f'B2 {n} reused by a rug 24h'] for n in ('twitter', 'website', 'telegram')])
def ff(cond): return np.where(np.asarray(cond.fillna(False), bool), tf, inf)
fire['B3 funder created a busy coin before'] = ff(W.fl_fbusy > 0)
fire['B3 funder = earlier rug creator'] = ff(W.fl_frug > 0)
fire['B3 creator last tx <= 5 s before create'] = ff(W.fl_lastage <= 5)
for x in (1, 5, 10, 20):
    fire[f'B3 funded <= 5 s before, >= {x} SOL'] = ff((W.fl_s_before <= 5) & (W.fl_sol >= x))
# B4 token fan-out: SPL transfers outside the curve to wallets that had not bought on the curve by then (not us, not the creator)
fan_t = {}
for N in (1, 3, 5, 10):
    out = []
    for r in W.itertuples():
        st = ST[r.id]; xs = json.loads(r.xfers) if isinstance(r.xfers, str) else []
        fb = st['first_buy'] if st else {}; me = st['me'] if st else None
        ts_ = sorted(x['t'] for x in xs if x['dst'] != me and x['dst'] != r.creator and not (x['dst'] in fb and fb[x['dst']] <= x['slot']))
        out.append(ts_[N - 1] if len(ts_) >= N else inf)
    fire[f'B4 fan-out >= {N} transfers to non-buyers'] = np.array(out, float)
# ---------------- apply
def sell_net(fire_t, d=D_SELL, skip_only=False, hind=False):
    net = W.net.to_numpy().copy(); act = np.zeros(len(W), int)  # 1 skip, 2 sold early
    for i, r in enumerate(W.itertuples()):
        f = fire_t[i]
        if not np.isfinite(f): continue
        if f <= tdec[i] or hind: net[i] = 0.0; act[i] = 1; continue
        if skip_only: continue
        if r.closed and r.recv + f >= r.closed: continue
        nw, used = PR.sell_at(r, ST[r.id], r.recv + f, d)
        if used: net[i] = nw; act[i] = 2
    return net, act
res = {}  # name -> (net array over W, act array)
res['ACTUAL (live, no change)'] = (W.net.to_numpy(), np.zeros(len(W), int))
for c, nm in (('A1', 'A1 rug veto P>=0.3'), ('A2_0.3', 'A2 factory detector >=0.3 (s1)'), ('A2_0.1', 'A2 factory detector >=0.1 (s1)'),
              ('A2m_0.3', 'A2 factory detector >=0.3 (4-seed mean)'), ('A2m_0.1', 'A2 factory detector >=0.1 (4-seed mean)')):
    if c in W:
        v = W[c].fillna(False).to_numpy(bool); res[nm] = (np.where(v, 0.0, W.net.to_numpy()), v.astype(int))
for k, f in fire.items():
    res[k + ' | skip only (causal)'] = sell_net(f, skip_only=True)
    res[k + ' | skip, else sell on arrival'] = sell_net(f)
    if k.startswith('B3') or k.startswith('B4'):
        res[k + ' | skip at any time (NOT causal, bound)'] = sell_net(f, hind=True)
# ---------------- B5 combos
def kth(arrs, k):
    a = np.sort(np.vstack(arrs), axis=0); return a[k - 1]
tells = {'img': fire['B1 image reused by a rug 24h'], 'tw': fire['B2 twitter reused by a rug 24h'], 'fund': fire['B3 funder created a busy coin before'],
         'age': fire['B3 creator last tx <= 5 s before create'], 'fan': fire['B4 fan-out >= 3 transfers to non-buyers']}
for k in (1, 2, 3):
    fire[f'B5 tells >= {k} (img/twitter rug, funder, fresh creator, fan-out 3)'] = kth(list(tells.values()), k)
    res[f'B5 tells >= {k} (img/twitter rug, funder, fresh creator, fan-out 3) | skip, else sell on arrival'] = sell_net(fire[f'B5 tells >= {k} (img/twitter rug, funder, fresh creator, fan-out 3)'])
# ---------------- TUNE (28-29 Nov) choice per B group, checked on TEST (30 Nov); rule fixed here: best TUNE net / |max DD| among the
# causal modes ('skip only (causal)', 'skip, else sell on arrival'); then combos with the detector / rug veto
tune = W.day.isin(['2026-11-28', '2026-11-29']).to_numpy()
def ddf(x):
    c = np.cumsum(x); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
choice = {}
for grp in ('B1', 'B2', 'B3', 'B4', 'B5'):
    best = None
    for k, (net, act) in res.items():
        if not k.startswith(grp) or 'NOT causal' in k or ((act > 0).sum() == 0): continue
        n = net[tune].sum(); d = ddf(net[tune]); sc = n / max(abs(d), 1e-3)
        if best is None or sc > best[0]: best = (sc, k)
    if best: choice[grp] = best[1]
bestB = max(choice.values(), key=lambda k: res[k][0][tune].sum() / max(abs(ddf(res[k][0][tune])), 1e-3))
for vc, vn in (('A2_0.3', 'A2 detector >=0.3 (s1)'), ('A1', 'A1 rug veto 0.3')):
    v = W[vc].fillna(False).to_numpy(bool); net, act = res[bestB]
    res[f'{vn} + TUNE-best recorder signal [{bestB.split(" |")[0]}]'] = (np.where(v, 0.0, net), np.where(v, 1, act))
open(f'{P}/choice.txt', 'w').write('\n'.join(f'{g}: {k}' for g, k in choice.items()) + f'\nbest overall (TUNE): {bestB}\n')
print(open(f'{P}/choice.txt').read())
W.to_parquet(f'{P}/W.parquet')
pd.to_pickle(dict(res=res, fire=fire, W=W[['id', 'mint', 'day', 'opened', 'closed', 'net', 'frug', 'orug', 'win', 'rug', 'key', 'name', 'size', 't_dec']]), f'{P}/res.pkl')
T.to_parquet(f'{P}/T_eval.parquet')
open(f'{P}/notes_eval.txt', 'w').write('\n'.join([parity, anchor] + det_note) + '\n')
print(parity); print(anchor); print('\n'.join(det_note)); print('methods', len(res))
