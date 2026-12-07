"""Does V1F miss brand-new (first-time name) good coins? 17 Nov -> 1 Dec, V1F seed 1 scores + pipeline launches."""
import pandas as pd, numpy as np
rows = []
for d in pd.date_range('2026-11-17', '2026-12-01').strftime('%Y-%m-%d'):
    L = pd.read_parquet(f'/root/aiden-bot/pipeline/launches/{d}.parquet', columns=['mint', 'ret', 'gap', 'cp_n_1h', 'name_others_1h', 'nm_prev', 's_buy_sol']).drop_duplicates('mint')
    S = pd.read_parquet(f'/root/aiden-bot/research/f1fix/cache/scores/V1F_s1_{d}.parquet')
    x = L.merge(S[['mint', 's', 'cut']], on='mint'); x = x[x.gap != True]; rows.append(x)
X = pd.concat(rows)
X['new'] = X.nm_prev.fillna(0) == 0
X['quiet'] = (X.cp_n_1h.fillna(0) == 0) & (X.name_others_1h.fillna(0) == 0)
X['pick'] = X.s >= X.cut
busy = X[X.s_buy_sol >= 8]
for lab, g in (('ALL launches', X), ('busy (>=8 SOL early)', busy)):
    for nm, h in (('first-time name', g[g.new]), ('copy/seen before', g[~g.new])):
        p = h[h.pick]
        print(f"{lab:21s} {nm:17s} n {len(h):6d} picked {h.pick.mean()*100:4.1f}% | all: avg {h.ret.mean()*100:+5.1f}% hit+30 {np.mean(h.ret > 0.25)*100:4.1f}% rugs {np.mean(h.ret < -.4)*100:4.1f}% | picked: n {len(p):5d} avg {p.ret.mean()*100:+5.1f}% rugs {np.mean(p.ret < -.4)*100:4.1f}%")
nb = busy[busy.new & ~busy.pick]
print(f"missed first-time busy coins: {len(nb)}, hit +30%: {int((nb.ret > 0.25).sum())} ({np.mean(nb.ret > 0.25)*100:.1f}%), avg if all bought {nb.ret.mean()*100:+.1f}%, rugs {np.mean(nb.ret < -.4)*100:.1f}%")
P = X[X.pick]; print(f"share of V1F picks that are first-time names: {P.new.mean()*100:.0f}%")
for nm, h in (('no copies in last 1h', busy[busy.quiet]), ('copies in last 1h', busy[~busy.quiet])):
    p = h[h.pick]
    print(f"busy {nm:22s} n {len(h):6d} picked {h.pick.mean()*100:4.1f}% | all: avg {h.ret.mean()*100:+5.1f}% hit+30 {np.mean(h.ret > 0.25)*100:4.1f}% rugs {np.mean(h.ret < -.4)*100:4.1f}% | picked: avg {p.ret.mean()*100:+5.1f}% rugs {np.mean(p.ret < -.4)*100:4.1f}%")
