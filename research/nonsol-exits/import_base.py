"""Fixed picks = the CURRENT non-SOL models (rule BASE = y from the stored +30/-20/120 s ret). For 10-30..11-24 they are
the nonsol-live walk-forward scores (read-only): scores/<V>_s<seed>_<D> (s, cut98, cut99) + scores_tight/ (cut995,
cut998, cut999; its s is checked equal to scores/'s). 11-25..11-29 are trained by wf.py BASE (same code path) on this
study's table; wf.py BASE for 11-24 (B, C seed 11) is the parity check against the imported files (val/base_parity.txt).
    python import_base.py            -> scores/BASE/<V>_s<seed>_<D>.parquet (mint, day, s, cut98..cut999)
    python import_base.py parity     -> compare scores/BASE_parity/* with the imported ones
"""
import glob, os, re, sys
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/nonsol-exits'; O = '/root/aiden-bot/research/nonsol-live'
if len(sys.argv) > 1 and sys.argv[1] == 'parity':
    out = []
    for f in sorted(glob.glob(f'{R}/scores/BASE_parity/*.parquet')):
        a = pd.read_parquet(f); b = pd.read_parquet(f'{R}/scores/BASE/{os.path.basename(f)}')
        same_rows = (a.mint.values == b.mint.values).all()
        d = np.abs(a.s.values - b.s.values).max()
        pa_, pb = set(a.mint[a.s >= a.cut98]), set(b.mint[b.s >= b.cut98])
        pa8, pb8 = set(a.mint[a.s >= a.cut998]), set(b.mint[b.s >= b.cut998])
        out.append(f'{os.path.basename(f)}: rows {len(a)} same order {same_rows}; max |s diff| {d:.2e}; cut98 {a.cut98[0]!r} vs {b.cut98[0]!r}; '
                   f'q98 picks {len(pa_)} vs {len(pb)} (common {len(pa_ & pb)}), q99.8 picks {len(pa8)} vs {len(pb8)} (common {len(pa8 & pb8)})')
    txt = '\n'.join(out); print(txt); os.makedirs(f'{R}/val', exist_ok=True); open(f'{R}/val/base_parity.txt', 'w').write(txt + '\n'); sys.exit()
os.makedirs(f'{R}/scores/BASE', exist_ok=True)
n = 0; maxd = 0.0
for f in sorted(glob.glob(f'{O}/scores/[BC]_s*_*.parquet')):
    name = os.path.basename(f)
    a = pd.read_parquet(f); b = pd.read_parquet(f'{O}/scores_tight/{name}')
    assert (a.mint.values == b.mint.values).all()
    maxd = max(maxd, float(np.abs(a.s.values - b.s.values).max()))
    o = pd.DataFrame({'mint': a.mint.values, 'day': a.day.values, 's': a.s.values, 'cut98': a.cut98.values, 'cut99': a.cut99.values,
                      'cut995': b.cut995.values, 'cut998': b.cut998.values, 'cut999': b.cut999.values})
    o.to_parquet(f'{R}/scores/BASE/{name}'); n += 1
print(f'imported {n} files; max |s(scores) - s(scores_tight)| = {maxd:.2e}')
