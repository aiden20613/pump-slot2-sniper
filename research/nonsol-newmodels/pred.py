"""Score our NON-SOL rows with the saved walk-forward models: for trading day D, rows of D (which=D) and of LAST = D-1 (which=L,
for the buy line). usage: pred.py SER SEED  -> cache/scores/<SER>_s<SEED>.parquet (mint, tday, which, s)"""
import json, os, sys, numpy as np, pandas as pd, lightgbm as lgb
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'; T = '/root/aiden-bot/research/traps/cache'
ser, k = sys.argv[1], int(sys.argv[2]); var = ser.split('_')[1]
fs = json.load(open(f'{T}/cols_l.json')); TW = json.load(open(f'{T}/cols_tw.json'))
KEEP = [c for c in fs if c not in ('rw_ret_6h', 'rw_crash_6h')]
NAMES = {'ALL': fs, 'SHUF': fs, 'TRB': fs + TW, 'RWD': KEEP + ['rwD_ret_6h', 'rwD_crash_6h']}[var]
ca = json.load(open(f'{C}/cols_a.json')); ia = [ca.index(c) for c in NAMES]
XA = np.load(f'{C}/XA.npy', mmap_mode='r'); M = pd.read_parquet(f'{C}/MA.parquet', columns=['mint', 'day', 'nonsol'])
ns = M.nonsol.to_numpy(bool); day = M.day.to_numpy()
os.makedirs(f'{C}/scores', exist_ok=True); out = []
for D in pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d'):
    f = f'{C}/models/{ser}_s{k}_{D}.txt'
    if not os.path.exists(f): print('missing', f); continue
    m = lgb.Booster(model_file=f); assert m.feature_name() == NAMES
    last = (pd.Timestamp(D) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    for w, dd in (('D', D), ('L', last)):
        i = np.nonzero((day == dd) & ns)[0]
        out.append(pd.DataFrame({'mint': M.mint.to_numpy()[i], 'tday': D, 'which': w, 's': m.predict(np.asarray(XA[i])[:, ia])}))
S = pd.concat(out, ignore_index=True); S.to_parquet(f'{C}/scores/{ser}_s{k}.parquet', index=False)
print(ser, k, 'days', S.tday.nunique(), 'rows', len(S))
