"""Where the replay's fp score differs from the live decision log's (STACK_FP parity detail). Read-only."""
import json, sys, pandas as pd, numpy as np
P = '/root/aiden-bot/research/stackfp/parity'
LD = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if d.get('model') == 'f1' and d.get('fp_score') is not None:
        LD[d['mint']] = d
for day in sys.argv[1:] or ['2026-11-28', '2026-11-29', '2026-11-30', '2026-12-01']:
    t0 = pd.Timestamp(day, tz='UTC').timestamp()
    R = {}
    for l in open(f'{P}/replay-{day}.jsonl'):
        r = json.loads(l)
        if t0 <= r['t0'] < t0 + 86400: R[r['mint']] = r
    rows = []
    for m, d in LD.items():
        if m in R and t0 <= d['t0'] < t0 + 86400:
            r = R[m]
            rows.append(dict(mint=m, t0=d['t0'], dat=d['at'], dfp=d['fp_score'] - r['fp_score'], lfp=d['fp_score'] >= d['fp_cut_q98'], rfp=r['fp_pick'],
                             md=d.get('model_day'), ls=d['score'], rs=r['score']))
    X = pd.DataFrame(rows)
    bad = X[np.abs(X.dfp) > 1e-9]
    print(f'{day}: {len(X)} common F1-logged launches, fp score exact on {len(X) - len(bad)}; differing: {len(bad)}, of them decided before 00:45 UTC '
          f'(previous night\'s paper fp model still loaded) {int(((bad.dat - t0) < 2700).sum())}; F1 score differs on {int((np.abs(X.ls - X.rs) > 1e-9).sum())}')
    for r in bad.itertuples():
        print(f'   {r.mint[:12]}… decided {pd.Timestamp(r.dat, unit="s"):%H:%M:%S} fp diff {r.dfp:+.4f} fp pick live {r.lfp} replay {r.rfp}')
    mm = X[X.lfp != X.rfp]
    for r in mm.itertuples():
        print(f'   fp pick differs: {r.mint[:12]}… decided {pd.Timestamp(r.dat, unit="s"):%H:%M:%S}, fp diff {r.dfp:+.4f}')
