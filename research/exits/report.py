"""Tables for the exit grid (grid.csv) + stop-loss gap diagnostic + example coins. Prints plain text."""
import numpy as np, pandas as pd, pickle
S = '/root/.hermes/cache/scratch/exits'; O = '/root/aiden-bot/research/exits'
W = pd.read_csv(f'{O}/grid.csv')
def tab(D, title):
    print('\n' + title)
    print(f"{'option':30s} {'TEST/d':>7s} {'DD':>6s} {'wDD':>6s} {'wDay':>6s} {'win%':>5s} {'aWin%':>6s} {'aLoss%':>6s} {'rug%':>5s} {'hold':>5s} {'grad%':>5s} | {'TUNE/d':>6s} {'DD':>6s} | {'26Nov':>6s}")
    for r in D.itertuples():
        print(f"{r.name:30s} {r.TEST_sol_day:+7.3f} {r.TEST_dd:+6.3f} {r.TEST_dd_worst:+6.3f} {r.TEST_worst_day:+6.3f} {r.TEST_win*100:5.1f} {r.TEST_avg_win*100:+6.1f} {r.TEST_avg_loss*100:+6.1f} "
              f"{r.TEST_rug*100:5.1f} {r.TEST_hold:5.0f} {r.TEST_grad*100:5.1f} | {r.TUNE_sol_day:+6.3f} {r.TUNE_dd:+6.3f} | {r.D26_sol:+6.3f}")
B = W[(W.fill == 'slot') & (~W.cap)].copy()
tab(B.sort_values('TEST_dd', ascending=False).head(25), 'SORTED BY TEST MAX DD (engine fill, no cap) - top 25')
tab(B.sort_values('TEST_sol_day', ascending=False).head(12), 'TOP BY TEST SOL/day')
tab(B[B.name.str.contains('TP\\+30 SL-20 |TP\\+100 SL-60|TP\\+100 SL-20 |TP\\+30 SL-60|TPnone SLnone|TP\\+50 SL-20 |TP\\+200 SL-60|trail', regex=True)].sort_values('TEST_dd', ascending=False), "AIDEN'S ASKS")
tab(B[B.name.str.endswith(' 120s') & ~B.name.str.contains('trail')].sort_values('TEST_dd', ascending=False), 'ALL TP x SL at 120 s')
tune = B.sort_values(['TUNE_dd', 'TUNE_sol_day'], ascending=[False, False]).head(5)
tab(tune, 'TUNE choice (best TUNE DD, then profit) - top 5 on TUNE')
B['tune_ratio'] = B.TUNE_sol_day / B.TUNE_dd.abs()
tab(B.sort_values('tune_ratio', ascending=False).head(5), 'TUNE best SOL/day per |DD|')
# cap + next-trade fill for the key rows
key = list(B.sort_values('TEST_dd', ascending=False).head(6).name) + list(B.sort_values('TEST_sol_day', ascending=False).head(4).name) + \
      ['TP+30 SL-20 120s', 'TP+100 SL-60 120s', 'TP+100 SL-60 300s', 'TP+100 SL-60 600s', 'TP+30 SL-60 120s', 'TP+100 SL-20 120s']
key = list(dict.fromkeys(key))
print('\nCAP (max 5 open) and NEXT-TRADE fill, TEST SOL/day / DD (4-seed mean), lost buys/day to the cap')
print(f"{'option':30s} {'slot':>14s} {'slot+cap':>14s} {'lost/d':>6s} {'next':>14s} {'next+cap':>14s}  TUNE slot+cap")
for k in key:
    g = W[W.name == k].set_index(['fill', 'cap'])
    f = lambda fi, c: f"{g.loc[(fi, c), 'TEST_sol_day']:+.3f}/{g.loc[(fi, c), 'TEST_dd']:+.3f}"
    print(f"{k:30s} {f('slot', False):>14s} {f('slot', True):>14s} {g.loc[('slot', True), 'TEST_lost_day']:6.1f} {f('next', False):>14s} {f('next', True):>14s}  "
          f"{g.loc[('slot', True), 'TUNE_sol_day']:+.3f}/{g.loc[('slot', True), 'TUNE_dd']:+.3f} lost {g.loc[('slot', True), 'TUNE_lost_day']:.1f}/d")
# ---- stop-loss gap diagnostic on unique picks (seeds 1-4, TEST+TUNE) ----
P = pd.read_parquet(f'{O}/picks.parquet'); T = pd.read_parquet(f'{S}/targets.parquet'); P = P.merge(T[['mint', 'mid']], on='mint')
R = pd.read_parquet(f'{S}/res.parquet'); RU = pd.read_csv(f'{S}/rules.csv')
dg = R[R.rule == -1].set_index('mid'); U = P[P.seed > 0].drop_duplicates('mint').copy()
U['fb'] = U.mid.map(dg.ret); U['fb_prev'] = U.mid.map(dg.ret_next); U['fb_t'] = U.mid.map(dg.secs); U['peak'] = U.mid.map(dg.secs_next)
rid = {n: j for j, n in zip(RU.rule, RU.name)}
for nm, col in (('TP+30 SL-20 120s', 'now'), ('TP+100 SL-60 120s', 'w60'), ('TP+100 SL-60 300s', 'w60_300'), ('TP+30 SL-60 120s', 'tp30_60')):
    rr = R[R.rule == rid[nm]].set_index('mid'); U[col] = U.mid.map(rr.ret); U[col + '_why'] = U.mid.map(rr.why); U[col + '_s'] = U.mid.map(rr.secs)
sl = U[U.now_why == 1]
print(f'\nSTOP-LOSS GAP: {len(U)} unique picks, {len(sl)} hit the -20% stop under the current rule; avg booked ret {sl.now.mean()*100:+.1f}%')
bins = [-1.01, -0.6, -0.5, -0.4, -0.3, -0.2001]
lab = ['<-60%', '-60..-50', '-50..-40', '-40..-30', '-30..-20']
sl = sl.assign(b=pd.cut(sl.fb - 1, bins, labels=lab), jump=(sl.fb_prev - 1 > -0.1))
g = sl.groupby('b', observed=False).agg(n=('mint', 'size'), first_px=('fb', 'mean'), booked=('now', 'mean'), from_flat=('jump', 'mean'), secs=('fb_t', 'median'))
g['share'] = g.n / g.n.sum()
print('price at the FIRST trade below -20% (vs our entry):'); print(g.assign(first_px=(g.first_px - 1) * 100, booked=g.booked * 100, from_flat=g.from_flat * 100, share=g.share * 100).round(1).to_string())
print(f"stops whose first trade below -20% was already below -60%: {(sl.fb < 0.4).mean()*100:.1f}%; below -40%: {(sl.fb < 0.6).mean()*100:.1f}%; "
      f"jumped from above -10% in ONE trade: {sl.jump.mean()*100:.1f}%")
# what happens to the stopped trades under SL -60
rug = sl.fb < 0.4; drift = ~rug
for nm, m in (('one-trade gap below -60% (rug)', rug), ('first below -20% at -20..-60% (drift/partial)', drift)):
    x = sl[m]
    print(f"{nm}: n={len(x)}  now {x.now.mean()*100:+.1f}%  SL-60/TP100/120s {x.w60.mean()*100:+.1f}%  (300s {x.w60_300.mean()*100:+.1f}%)  "
          f"recovered >0 under SL-60: {(x.w60 > 0).mean()*100:.1f}%  ended < -60%: {(x.w60 < -0.6).mean()*100:.1f}%")
tp = U[U.now_why == 0]
print(f"TP winners now (+30% hits): n={len(tp)} now {tp.now.mean()*100:+.1f}%  under TP+100/SL-60/120s {tp.w60.mean()*100:+.1f}%  (300s {tp.w60_300.mean()*100:+.1f}%)  "
      f"reach +100%: {(tp.w60_why == 0).mean()*100:.1f}%  end below 0: {(tp.w60 < 0).mean()*100:.1f}%  rug later: {(tp.w60 < -0.4).mean()*100:.1f}%")
U.to_parquet(f'{S}/diag.parquet')
# examples (TEST days)
E = U[U.day >= '2026-11-17']
def show(x, why):
    r = x.iloc[0]
    print(f"  {why}: {r.mint} {r.day}  first<-20% px {(r.fb-1)*100:+.0f}% at {r.fb_t:.0f}s (prev trade {(r.fb_prev-1)*100:+.0f}%), peak10m {(r.peak-1)*100:+.0f}% | "
          f"now {r.now*100:+.1f}% ({['TP','SL','time'][int(r.now_why)] if r.now_why < 3 else 'trail'} {r.now_s:.0f}s) -> SL-60/TP100/120s {r.w60*100:+.1f}% ({['TP','SL','time','trail'][int(r.w60_why)]} {r.w60_s:.0f}s)")
print('\nEXAMPLES')
show(E[(E.now_why == 1) & (E.fb < 0.4) & (E.fb_prev > 0.9)].sort_values('ts'), 'rug')
show(E[(E.now_why == 1) & (E.fb > 0.6) & (E.w60 > 0.05)].sort_values('ts'), 'drift loser that recovered')
show(E[(E.now_why == 1) & (E.fb > 0.6) & (E.w60 < -0.55)].sort_values('ts'), 'drift loser that fell further')
show(E[(E.now_why == 0) & (E.w60_why == 0)].sort_values('ts'), 'winner that ran to +100%')
show(E[(E.now_why == 0) & (E.w60 < -0.4)].sort_values('ts'), 'winner given back (rug after +30%)')
