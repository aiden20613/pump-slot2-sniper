"""Build the I1 target (cache/y3.npy) and the I2 matrix (cache/nc.npy + nc_cols.json) in hotfix/ext/cache/meta row order,
and report how much the late-fill target differs from the live one (target_change.txt).
y3 = stored ret + (sim ret3 - sim ret2) where our sim reproduces the stored slot-2 ret within 5 pt (else stored ret unchanged;
launches with no trades after the create keep their ret: nothing changes one slot later)."""
import glob, json, os, numpy as np, pandas as pd
K = '/root/aiden-bot/research/skidea'; EC = '/root/aiden-bot/research/hotfix/ext/cache'
Mk = pd.read_parquet(f'{EC}/meta.parquet', columns=['mint', 'day', 'ret', 's_rsr_sol'])
T = pd.read_parquet(f'{K}/cache/targets.parquet', columns=['mid', 'mint'])
assert (T.mint.to_numpy() == Mk.mint.to_numpy()).all()
out = []
if 'y3' in os.environ.get('DO', 'y3,nc'):
    S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{K}/cache/sim/*.parquet'))]).set_index('mid').reindex(T.mid)
    ret = Mk.ret.to_numpy(float); r2 = S.ret2.to_numpy(); r3 = S.ret3.to_numpy()
    has = np.isfinite(r2) & np.isfinite(r3); d = np.abs(r2 - ret)
    ok = has & (d < 0.05)
    y3 = np.where(ok, ret + (r3 - r2), ret)
    np.save(f'{K}/cache/y3.npy', y3)
    fin = np.isfinite(ret)
    def stats(m, lab):
        a = np.clip(ret[m & fin], -1, 1); b = np.clip(y3[m & fin], -1, 1)
        tp_a = a >= 0.25; tp_b = b >= 0.25
        return (f'{lab:22s} n={int((m & fin).sum()):7d}  mean ret {a.mean()*100:+6.2f}% -> {b.mean()*100:+6.2f}%  corr {np.corrcoef(a, b)[0,1]:.3f}  '
                f'|diff|>5pt {np.mean(np.abs(a-b) > 0.05)*100:5.1f}%  TP-hit {tp_a.mean()*100:4.1f}% -> {tp_b.mean()*100:4.1f}%  '
                f'win->loss(<-20%) {np.mean(tp_a & (b < -0.2))*100:4.1f}%  rug(<-40%) {np.mean(a < -0.4)*100:4.1f}% -> {np.mean(b < -0.4)*100:4.1f}%')
    srs = Mk.s_rsr_sol.fillna(0).to_numpy()
    out.append('I1 late-fill target (slot 3) vs live target (slot 2), +30/-20/120 s, clipped +-1 as trained:')
    out.append(f'  sim available {has.mean()*100:.1f}% of launches; sim2 == stored within 0.1 pt {np.mean(d[has] < 1e-3)*100:.1f}%, within 5 pt '
               f'{np.mean(d[has] < 0.05)*100:.1f}% -> target changed on {ok.mean()*100:.1f}% of rows, rest unchanged')
    out.append('  ' + stats(np.ones(len(ret), bool), 'all launches'))
    out.append('  ' + stats(srs >= 8, 'busy (>= 8 SOL slot 1)'))
    out.append('  ' + stats(srs >= 20, 'very busy (>= 20 SOL)'))
if 'nc' in os.environ.get('DO', 'y3,nc'):
    N = pd.read_parquet(f'{K}/cache/nc.parquet'); assert (N.mint.to_numpy() == Mk.mint.to_numpy()).all()
    cols = [c for c in N.columns if c != 'mint']
    np.save(f'{K}/cache/nc.npy', N[cols].to_numpy(np.float64)); json.dump(cols, open(f'{K}/cache/nc_cols.json', 'w'))
    out.append(f'I2: {len(cols)} name-copy inputs saved; non-zero/non-NaN share: ' +
               ', '.join(f'{c}={np.mean(np.nan_to_num(N[c].to_numpy()) != 0)*100:.0f}%' for c in cols))
open(f'{K}/target_change.txt', 'a').write('\n'.join(out) + '\n'); print('\n'.join(out))
