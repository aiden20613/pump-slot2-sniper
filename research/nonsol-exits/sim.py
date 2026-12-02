"""Exit simulation per launch from the engine's own per-trade paths (replay_all/paths.csv.gz, written by the engine copy
in ./engine with --paths: every finalized launch, SOL and non-SOL, trades in the engine's execution order, non-SOL amounts
on the SOL-equivalent scale, each trade's own fee bps, ts - t0 <= 610 s).

  sim.py split            paths.csv.gz -> paths/<day>.parquet   (day = UTC day of t0)
  sim.py sim DAY [DAY..]  -> sim/<day>.parquet: per launch ret/why/secs/crash/curve_end under every exit rule (4-process pool)

The rule is a line-by-line port of engine.rs `outcome` with TP / SL / HORIZON as parameters: entry = the curve after the
last trade of slot <= 2 (hole jump if the next trade's pre-reserves are > 0.05 SOL above), trigger = the first trade with
ts - t0 <= H whose price / entry >= TP or <= SL, fill = the curve after the LAST trade of the trigger's slot (engine fill),
no trigger = the last trade with ts - t0 <= H (or the entry). The entry's hole check uses the next trade only if the
engine had it at its 150 s finalize (not `late`), so the entry is the engine's for every rule. 0.1 SOL scale, entry fee / exit fee = the trade's own bps,
ret = (out - 0.1 - 0.0003 - 0.0003) / 0.1.
"""
import glob, os, sys, time
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq, pyarrow.compute as pc
from multiprocessing import Pool
R = '/root/aiden-bot/research/nonsol-exits'
INIT_VSR, INIT_VTR, DEFAULT_FEE, HOLE, SIZE, TX = 30_000_000_000.0, 1_073_000_000_000_000.0, 125.0, 0.05 * 1e9, 0.1, 0.0003
CURVE_END_VTR = 2.7990e14 + 1e9
# name -> (TP, SL, horizon s). exits2's five + non-SOL-specific ones.
RULES = {
    'tp30_sl20_120': (1.3, 0.8, 120),   # now
    'tp30_sl20_300': (1.3, 0.8, 300),
    'tp50_sl30_300': (1.5, 0.7, 300),
    'tp100_sl60_120': (2.0, 0.4, 120),
    'tp100_sl60_300': (2.0, 0.4, 300),
    'tp15_sl10_60': (1.15, 0.9, 60),
    'tp20_sl10_120': (1.2, 0.9, 120),
    'tp20_sl15_120': (1.2, 0.85, 120),
    'tp20_sl20_120': (1.2, 0.8, 120),
    'tp30_sl10_120': (1.3, 0.9, 120),
    'tp30_sl20_60': (1.3, 0.8, 60),
    'tp30_sl20_30': (1.3, 0.8, 30),
    'tp50_sl20_300': (1.5, 0.8, 300),
    'tp50_sl50_300': (1.5, 0.5, 300),
    'tp100_sl30_600': (2.0, 0.7, 600),
}
LABEL = {'tp30_sl20_120': '+30/-20/2m (now)', 'tp30_sl20_300': '+30/-20/5m', 'tp50_sl30_300': '+50/-30/5m',
         'tp100_sl60_120': '+100/-60/2m', 'tp100_sl60_300': '+100/-60/5m', 'tp15_sl10_60': '+15/-10/1m',
         'tp20_sl10_120': '+20/-10/2m', 'tp20_sl15_120': '+20/-15/2m', 'tp20_sl20_120': '+20/-20/2m',
         'tp30_sl10_120': '+30/-10/2m', 'tp30_sl20_60': '+30/-20/1m', 'tp30_sl20_30': '+30/-20/30s',
         'tp50_sl20_300': '+50/-20/5m', 'tp50_sl50_300': '+50/-50/5m', 'tp100_sl30_600': '+100/-30/10m'}
EXITS2 = ['tp30_sl20_120', 'tp30_sl20_300', 'tp50_sl30_300', 'tp100_sl60_120', 'tp100_sl60_300']


def split():
    t0 = time.time()
    os.makedirs(f'{R}/paths', exist_ok=True)
    cols = {'mint': pa.string(), 't0': pa.int64(), 'c_slot': pa.int64(), 'k': pa.int32(), 'rel': pa.int32(), 'rts': pa.int64(),
            'vsr': pa.int64(), 'vtr': pa.int64(), 'fee': pa.float64(), 'is_buy': pa.int8(), 'sol': pa.int64(), 'tokens': pa.int64(),
            'late': pa.int8(), 'ret_eng': pa.float64(), 'why_eng': pa.int8(), 'gap': pa.int8()}
    rd = pcsv.open_csv(f'{R}/replay_all/paths.csv.gz', read_options=pcsv.ReadOptions(block_size=1 << 26),
                       convert_options=pcsv.ConvertOptions(column_types=cols))
    W = {}; n = 0
    for b in rd:
        t = pa.Table.from_batches([b])
        day = pc.strftime(pc.cast(pc.multiply(t['t0'], 1_000_000), pa.timestamp('us', 'UTC')), '%Y-%m-%d')
        t = t.append_column('day', day)
        for d in pc.unique(day).to_pylist():
            s = t.filter(pc.equal(t['day'], d)).drop(['day'])
            if d not in W: W[d] = pq.ParquetWriter(f'{R}/paths/{d}.parquet.tmp', s.schema, compression='zstd')
            W[d].write_table(s)
        n += len(t)
        if n % 20_000_000 < len(t): print(f'[{time.time()-t0:5.0f}s] {n} rows', flush=True)
    for d, w in W.items():
        w.close(); os.replace(f'{R}/paths/{d}.parquet.tmp', f'{R}/paths/{d}.parquet')
    print(f'split: {n} rows, {len(W)} days, {time.time()-t0:.0f}s', flush=True)


def sim_launch(rel, rts, vsr, vtr, fee, isb, sol, tok, late, rules):
    n = len(rel)
    last2 = np.flatnonzero(rel <= 2)
    if len(last2):
        p = last2[-1]; e_vsr, e_vtr, e_fee = float(vsr[p]), float(vtr[p]), float(fee[p]); nxt = p + 1
    else:
        e_vsr, e_vtr, e_fee = INIT_VSR, INIT_VTR, DEFAULT_FEE; nxt = 0
    if nxt < n and late[nxt] == 0:   # the hole check sees only what the engine had at its 150 s finalize
        if isb[nxt] == 1: pre_vsr, pre_vtr = int(vsr[nxt]) - int(sol[nxt]), int(vtr[nxt]) + int(tok[nxt])
        else: pre_vsr, pre_vtr = int(vsr[nxt]) + int(sol[nxt]), int(vtr[nxt]) - int(tok[nxt])
        if float(pre_vsr) > e_vsr + HOLE: e_vsr, e_vtr = float(pre_vsr), float(pre_vtr)
    e_price = e_vsr / e_vtr
    lam = SIZE * 1e9 / (1.0 + e_fee / 1e4)
    tokens = e_vtr - e_vsr * e_vtr / (e_vsr + lam)
    fv = vsr.astype(np.float64); ft = vtr.astype(np.float64)
    px = (fv[nxt:] / ft[nxt:]) / e_price
    rt = rts[nxt:]; rl = rel[nxt:]
    out = {}
    for name, (tp, sl, H) in rules.items():
        cand = rt <= H
        hit = np.flatnonzero(cand & ((px >= tp) | (px <= sl)))
        if len(hit):
            h = hit[0]; why = 0 if px[h] >= tp else 1
            s = nxt + h + np.searchsorted(rl[h:], rl[h], 'right') - 1   # last trade of the trigger slot
            xv, xt, xf = fv[s], ft[s], float(fee[s]); secs = float(min(max(rts[s], 0), H))
        else:
            c = np.flatnonzero(cand); why = 2; secs = float(H)
            if len(c): s = nxt + c[-1]; xv, xt, xf = fv[s], ft[s], float(fee[s])
            else: xv, xt, xf = e_vsr, e_vtr, e_fee
        o = (xv - xv * xt / (xt + tokens)) * (1.0 - xf / 1e4) / 1e9
        out[name] = ((o - SIZE - TX - TX) / SIZE, why, secs, xt <= CURVE_END_VTR)
    return out


def sim_day(day):
    out = f'{R}/sim/{day}.parquet'
    if os.path.exists(out): return day, 'skip'
    t0 = time.time()
    P = pd.read_parquet(f'{R}/paths/{day}.parquet')
    m = P.mint.to_numpy()
    starts = np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1]; ends = np.r_[starts[1:], len(m)]
    k = P.k.to_numpy(); rel = P.rel.to_numpy(np.int64); rts = P.rts.to_numpy(np.int64); vsr = P.vsr.to_numpy(np.int64)
    vtr = P.vtr.to_numpy(np.int64); fee = P.fee.to_numpy(np.float64); isb = P.is_buy.to_numpy(); sol = P.sol.to_numpy(np.int64)
    tok = P.tokens.to_numpy(np.int64); late = P.late.to_numpy()
    reng = P.ret_eng.to_numpy(); weng = P.why_eng.to_numpy(); t0s = P.t0.to_numpy(); gap = P.gap.to_numpy()
    rows = {c: [] for c in ['mint', 't0', 'ntr', 'nlate', 'ret_eng', 'why_eng', 'gap']}
    res = {f'{x}_{r}': [] for r in RULES for x in ('ret', 'why', 'secs', 'ce')}
    for a, b in zip(starts, ends):
        if k[a] < 0:   # no trade at all: the entry is the initial curve for every rule
            o = sim_launch(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64),
                           np.zeros(0), np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), RULES); ntr = 0
        else:
            o = sim_launch(rel[a:b], rts[a:b], vsr[a:b], vtr[a:b], fee[a:b], isb[a:b], sol[a:b], tok[a:b], late[a:b], RULES); ntr = b - a
        rows['mint'].append(m[a]); rows['t0'].append(t0s[a]); rows['ntr'].append(ntr); rows['nlate'].append(int(late[a:b].sum()))
        rows['ret_eng'].append(reng[a]); rows['why_eng'].append(weng[a]); rows['gap'].append(gap[a])
        for r, (v, w, s, ce) in o.items():
            res[f'ret_{r}'].append(v); res[f'why_{r}'].append(w); res[f'secs_{r}'].append(s); res[f'ce_{r}'].append(ce)
    S = pd.DataFrame({**rows, **res})
    S.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return day, len(S), round(time.time() - t0)


if __name__ == '__main__':
    if sys.argv[1] == 'split': split(); sys.exit()
    os.makedirs(f'{R}/sim', exist_ok=True)
    with Pool(int(os.environ.get('NP', 4))) as pool:
        for r in pool.imap_unordered(sim_day, sys.argv[2:]): print(r, flush=True)
