"""Exit rules per whale group for the whale bot (dev N1 M60), 30 Nov - 7 Dec, 0.03 SOL per buy, max 5 open.
Reads scratch/whaleexit/res.parquet (paths.py). Result per buy = engine outcome ret (data/outcomes.jsonl, +30/-20/120)
+ (variant path ret - live-rule path ret)  [per-trade offset correction, as research/whale/exits_grid.py].
Methods: (1) one exit for all; (2) per-group best exit in HINDSIGHT (optimistic upper bound); (3) FAIR walk-forward per group
(each day: group's exit chosen from its earlier days only, >= 15 earlier trades else live default; new whales = default).
run: img venv python analyze.py [stage]"""
import sys, json, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/whaleexit'; OUT = '/root/aiden-bot/research/whaleexit'
R = pd.read_parquet(f'{S}/res.parquet'); R = R[R.ok == True].sort_values('t0', kind='stable').reset_index(drop=True)
VN = json.load(open(f'{S}/variants.json')); NV = len(VN); LIVE = VN.index('TP +30% / SL -20% / 120s')
SIZE = 0.03; MINT = 15
DAYS = sorted(R.day.unique())
ret_path = R[[f'r{j}' for j in range(NV)]].values; hold = R[[f'h{j}' for j in range(NV)]].values.astype(float)
off = R.out_ret.values - ret_path[:, LIVE]
off = np.where(np.isnan(off), np.nanmedian(off), off)
RET = ret_path + off[:, None]                      # corrected return per buy per variant
PNL = SIZE * (RET + 0.006) - 0.0006
t0 = R.t0.values.astype(float)

def cap(choice, sub=None):
    """max 5 open; choice[i] = variant index for buy i (own hold time); sub = buys the bot may take. returns taken mask"""
    open_, take = [], np.zeros(len(R), bool)
    for i in range(len(R)):
        if sub is not None and not sub[i]: continue
        open_ = [e for e in open_ if e > t0[i]]
        if len(open_) >= 5: continue
        open_.append(t0[i] + hold[i, choice[i]]); take[i] = True
    return take

def dd(x):
    c = np.cumsum(x); return float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(c) else 0.0

def stats(choice, mask=None, sub=None):
    take = cap(choice, sub); m = take if mask is None else take & mask
    p = PNL[np.arange(len(R)), choice]
    byd = pd.Series(p[m]).groupby(R.day.values[m]).sum().reindex(DAYS, fill_value=0.0)
    return dict(n=int(m.sum()), pnl=float(p[m].sum()), dd=dd(p[m]), win=float((RET[np.arange(len(R)), choice][m] > 0).mean()),
                byd=byd, curve=np.cumsum(p[m]), ts=t0[m], take=take, p=p)

def calib():
    lp = ret_path[:, LIVE]; o = R.out_ret.values; d = o - lp
    return (f"path model vs engine outcome for +30/-20/120 on {np.isfinite(d).sum()} buys: median diff {100*np.nanmedian(d):+.1f} pts, "
            f"within 5 pts {100*np.mean(np.abs(d[np.isfinite(d)]) <= .05):.0f}%, within 15 pts {100*np.mean(np.abs(d[np.isfinite(d)]) <= .15):.0f}%, "
            f"correlation {np.corrcoef(lp[np.isfinite(d)], o[np.isfinite(d)])[0,1]:.2f}; P&L sum path {SIZE*np.nansum(lp+0.006)-0.0006*len(lp):+.2f} vs "
            f"engine {SIZE*np.nansum(o+0.006)-0.0006*np.isfinite(o).sum():+.2f} SOL (no cap)")

def grid():
    rows = []
    for j in range(NV):
        s = stats(np.full(len(R), j))
        rows.append(dict(j=j, rule=VN[j], n=s['n'], pnl=s['pnl'], dd=s['dd'], win=s['win'], pos=int((s['byd'] > 0).sum()),
                         worst=s['byd'].min(), **{d[5:]: s['byd'][d] for d in DAYS}))
    return pd.DataFrame(rows).sort_values('pnl', ascending=False)

def fmt_grid(G, top=None):
    G = G if top is None else G.head(top)
    L = [f"{'exit rule':58s} {'buys':>4s} {'P&L':>6s} {'drop':>5s} {'win':>4s} {'+days':>5s} " + ' '.join(f'{d[5:]:>6s}' for d in DAYS)]
    for _, x in G.iterrows():
        L.append(f"{x.rule + ('  <- LIVE' if x.j == LIVE else ''):58s} {x.n:4d} {x.pnl:+6.2f} {x.dd:5.2f} {100*x.win:3.0f}% {x.pos:2d}/{len(DAYS)} "
                 + ' '.join(f'{x[d[5:]]:+6.2f}' for d in DAYS))
    return '\n'.join(L)

def group_table(key, groups, top_rules=6):
    """per group: buys (uncapped), P&L of live and best few rules (uncapped, within group)"""
    L = []
    for g, lab in groups:
        m = (R[key].values == g) if g is not None else ~np.isin(R[key].values, [x for x, _ in groups if x is not None])
        if not m.any(): continue
        tot = PNL[m].sum(0); best = np.argsort(-tot)[:3]
        pk = R.peak180.values[m]; wh = R.whale_dt.notna().values[m]
        L.append(f"{lab}: {m.sum()} buys (no cap), whale buys after ours on {100*wh.mean():.0f}%, median peak 0-180 s {100*np.median(pk):+.0f}%; "
                 f"live exit {tot[LIVE]:+.2f} SOL")
        for b in best: L.append(f"    {VN[b]:58s} {tot[b]:+.2f}  (vs live {tot[b]-tot[LIVE]:+.2f})")
    return '\n'.join(L)

def per_group_choice(key, hindsight, margin=0.0):
    """variant per buy. hindsight: group's best over all days (uncapped P&L). fair: from earlier days only."""
    g = R[key].values; ch = np.full(len(R), LIVE); info = {}
    if hindsight:
        df = pd.DataFrame(PNL); df['g'] = g; tot = df.groupby('g').sum()
        cnt = pd.Series(g).value_counts()
        for gg, row in tot.iterrows():
            ch[g == gg] = int(np.argmax(row.values)); info[gg] = (int(cnt[gg]), int(np.argmax(row.values)))
        return ch, info
    dayv = R.day.values
    for d in DAYS:
        past = dayv < d; today = dayv == d
        df = pd.DataFrame(PNL[past]); df['g'] = g[past]
        cnt = df.g.value_counts(); tot = df.groupby('g').sum()
        for gg in np.unique(g[today]):
            if gg in cnt.index and cnt[gg] >= MINT:
                tv = tot.loc[gg].values; b = int(np.argmax(tv))
                if tv[b] - tv[LIVE] < margin: b = LIVE          # switch only if it beat live by >= margin SOL earlier
                ch[today & (g == gg)] = b; info[(d, gg)] = (int(cnt[gg]), b)
    return ch, info

if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    out = []
    out.append(f"Whale bot (dev N1 M60) exit study, buys {DAYS[0]} -> {DAYS[-1]} ~15h UTC (replay decisions, recordings price paths up to 600 s)")
    out.append(f"{len(R)} buy signals; P&L at 0.03 SOL/buy = 0.03*(ret+0.006)-0.0006; max 5 open using each rule's own hold time")
    out.append(calib())
    G = grid(); G.to_csv(f'{OUT}/grid.csv', index=False)
    out.append('\n(1) ONE EXIT FOR ALL (P&L SOL, worst drop SOL, per-day P&L)\n' + fmt_grid(G))
    R['wgrp'] = np.where(R.w_user.str.startswith('FhQt6N'), 'FhQt6N', np.where(R.w_user.str.startswith('ENa7'), 'ENa7', 'other'))
    out.append('\nGROUP SPLIT (trigger whale), uncapped buys, top 3 exits per group vs live:\n' +
               group_table('wgrp', [('FhQt6N', 'FhQt6N...'), ('ENa7', 'ENa7...'), ('other', 'all other whales')]))
    for lab in ('FhQt6N', 'ENa7', 'other'):
        m = R.wgrp.values == lab
        rows = [(j, stats(np.full(len(R), j), m)) for j in range(NV)]
        lv = rows[LIVE][1]; bj, bs = max(rows, key=lambda r: r[1]['pnl'])
        out.append(f"  capped (5 open, whole bot runs one rule): {lab}: live {lv['n']} buys {lv['pnl']:+.2f} drop {lv['dd']:.2f}; "
                   f"best '{VN[bj]}' {bs['pnl']:+.2f} drop {bs['dd']:.2f}")
    txt = '\n'.join(out); print(txt); open(f'{S}/stage1_full.txt', 'w').write(txt)
    if stage == '1': sys.exit()
    out = []
    cnt = R.w_user.value_counts(); R['wbig'] = np.where(R.w_user.map(cnt).values >= MINT, R.w_user.values, 'small')
    best1 = int(G.iloc[0].j)
    res = {}
    def line(lab, s, base):
        return (f"{lab:62s} {s['n']:4d} {s['pnl']:+6.2f} {s['dd']:5.2f} {s['pnl']-base['pnl']:+6.2f} "
                + ' '.join(f'{s["byd"][d]:+6.2f}' for d in DAYS))
    hdr = f"{'method':62s} {'buys':>4s} {'P&L':>6s} {'drop':>5s} {'vs live':>6s} " + ' '.join(f'{d[5:]:>6s}' for d in DAYS)
    for sublab, sub in (('ALL BUYS', None), ('C2-KEPT BUYS ONLY (c2 flag known 30 Nov -> 7 Dec ~10h)', (R.c2 == True).values)):
        base = stats(np.full(len(R), LIVE), sub=sub); out.append(f'\n{sublab}\n' + hdr); out.append(line('live exit +30/-20/120 (one rule)', base, base))
        b1 = stats(np.full(len(R), best1), sub=sub); out.append(line(f'best single rule in hindsight: {VN[best1]}', b1, base))
        res[(sublab, 'live')] = base; res[(sublab, 'best1')] = b1
        for key, klab in (('wgrp', 'FhQt6N / ENa7 / other'), ('cluster', 'whale cluster (ww union-find)'), ('w_user', 'trigger whale wallet'),
                          ('wbig', 'trigger whale (<15 buys -> other)')):
            ch, info = per_group_choice(key, True); s = stats(ch, sub=sub)
            out.append(line(f'HINDSIGHT per group: {klab}', s, base)); res[(sublab, 'hind', key)] = s
        for key, klab in (('wgrp', 'FhQt6N / ENa7 / other'), ('cluster', 'whale cluster (ww union-find)'), ('w_user', 'trigger whale wallet')):
            ch, info = per_group_choice(key, False); s = stats(ch, sub=sub)
            out.append(line(f'FAIR walk-forward per group: {klab}', s, base)); res[(sublab, 'fair', key)] = (s, info)
        R['one'] = 'all'
        ch, _ = per_group_choice('one', False); s = stats(ch, sub=sub)
        out.append(line('FAIR walk-forward ONE rule for all (from earlier days)', s, base)); res[(sublab, 'fair', 'one')] = s
        for mg in (0.1, 0.25):
            ch, _ = per_group_choice('w_user', False, mg); s = stats(ch, sub=sub)
            out.append(line(f'FAIR per whale wallet, switch only if +{mg} SOL better earlier', s, base)); res[(sublab, 'fair', f'w{mg}')] = s
    # walk-forward picks (all buys, trigger whale wallet)
    ch, info = per_group_choice('w_user', False)
    out.append('\nFAIR walk-forward picks per day (trigger whale wallet; groups with >= 15 earlier buys; others use live):')
    for (d, g), (n, b) in sorted(info.items()):
        m = (R.day.values == d) & (R.w_user.values == g)
        out.append(f"  {d[5:]} {g[:6]} (earlier {n:4d} buys) -> {VN[b]:58s} today {m.sum():3d} buys: rule {PNL[m, b].sum():+.2f} vs live {PNL[m, LIVE].sum():+.2f}")
    ch3, info3 = per_group_choice('wgrp', False)
    out.append('\nFAIR walk-forward picks per day (FhQt6N / ENa7 / other):')
    for (d, g), (n, b) in sorted(info3.items()):
        m = (R.day.values == d) & (R.wgrp.values == g)
        out.append(f"  {d[5:]} {g:6s} (earlier {n:4d}) -> {VN[b]:58s} today {m.sum():3d} buys: rule {PNL[m, b].sum():+.2f} vs live {PNL[m, LIVE].sum():+.2f}")
    chh, infoh = per_group_choice('wbig', True)
    out.append('\nHINDSIGHT best rule per whale (>= 15 buys), uncapped P&L live -> best:')
    for g, (n, b) in sorted(infoh.items(), key=lambda x: -x[1][0]):
        m = R.wbig.values == g
        out.append(f"  {g[:6]:6s} {n:4d} buys  live {PNL[m, LIVE].sum():+.2f} -> {PNL[m, b].sum():+.2f}  {VN[b]}")
    txt2 = '\n'.join(out); print(txt2); open(f'{S}/stage2_full.txt', 'w').write(txt2)
    import pickle; pickle.dump(dict(res={k: (v if not isinstance(v, tuple) else v[0]) for k, v in res.items()}, DAYS=DAYS, best1=VN[best1]),
                               open(f'{S}/curves.pkl', 'wb'))
