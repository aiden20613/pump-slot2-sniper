"""Nightly-list version of the trap flags (simplest live form: a wallet list rebuilt at 00:00 UTC from results known
before midnight; at decision time only 'is a slot 0-1 buyer on the list?'). -> cache/nightly_flags.parquet (mint, N_T10_40, N_L10_60)"""
import glob, numpy as np, pandas as pd
O = '/root/aiden-bot/research/traps/cache'
E = pd.concat([pd.read_parquet(f, columns=['mint', 'wallet', 't0', 'sol_in', 'own_ret', 'known_ts']) for f in sorted(glob.glob(f'{O}/early/*.parquet'))],
              ignore_index=True).drop_duplicates(['mint', 'wallet'])
B = 1_780_000_000; SH = np.int64(1 << 28); NL = 20
wid, _ = pd.factorize(E.wallet); wid = wid.astype(np.int64)
t0 = E.t0.to_numpy(np.int64); qd = (t0 // 86400) * 86400 - B; kt = E.known_ts.to_numpy(np.int64) - B
ok = (E.sol_in.to_numpy() > 0) & np.isfinite(E.own_ret.to_numpy()); r = np.clip(E.own_ret.to_numpy(float), -1, 1)
ev = np.nonzero(ok)[0]; ek = wid[ev] * SH + kt[ev]; o = np.argsort(ek, kind='stable'); ev = ev[o]; ek = ek[o]
cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
Cr = cs(r[ev]); Clo = cs((r[ev] <= -0.4).astype(float))
st = np.searchsorted(ek, wid * SH, 'left'); ix = np.searchsorted(ek, wid * SH + qd, 'left'); n = ix - st
s2 = np.maximum(st, ix - NL); n2 = ix - s2
with np.errstate(invalid='ignore', divide='ignore'):
    m = np.where(n2 > 0, (Cr[ix] - Cr[s2]) / n2, np.nan); ls = np.where(n2 > 0, (Clo[ix] - Clo[s2]) / n2, np.nan)
E['a'] = (n >= 10) & (m <= -0.4); E['b'] = (n >= 10) & (ls >= 0.6)
F = E.groupby('mint').agg(N_T10_40=('a', 'max'), N_L10_60=('b', 'max')).reset_index()
F.to_parquet(f'{O}/nightly_flags.parquet', index=False); print(F[['N_T10_40', 'N_L10_60']].mean())
