"""Production / parity training of the FACTORY DETECTOR, variant busy_full, exactly as research/factory/det.py
(research/protect/fac/det.py): LightGBM binary 300 rounds, PARAMS below, num_threads NT=2, target factory rug (study types
F1/F2), training rows = BUSY launches (s_rsr_sol >= 8 SOL at slot 1) of days < D-1 for trading day D (det.py: last =
the day before D in the data, rows day < last), inputs FP 81 + FAST 16 + 29 traces + c_w_known + 31 feats2 + s + margin
(walk-forward F1 seed SEED: s, margin = s - cut).

    python det_prod.py --cache DIR --scores DIR --trading-day D --out DIR [--seed 1] [--pred D1,D2 --pred-out FILE]

--out: writes DIR/fac.txt.tmp (the caller renames) and DIR/fac_train.json (features, rows, days).
--pred: also predicts every top10 launch (s >= q90 of its day) of the listed days with that day's own model (trained on
        days < D-1, as det.py) and writes mint, day, p, s, cut, fac, rug + every input (parity checks).
"""
import argparse, glob, json, os, sys, time, gc
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, "/root/aiden-bot/research/hotfix/ext/fac")
from facenv import LFILES  # noqa: E402
from wf import FP, FAST, TRALL  # noqa: E402

PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
ROUNDS = 300
t0 = time.time()


def log(m):
    import resource
    pk = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m} [peak RSS {pk:.2f} GB]', flush=True)


def f1_scores(sdir, seed, days):
    fl = []
    for d in days:
        f = f'{sdir}/F1_s{seed}_{d}.parquet'
        if os.path.exists(f):
            fl.append(pd.read_parquet(f, columns=['mint', 's', 'cut']))
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')


def load(F, var='full'):
    """det.py load() verbatim (F = cache dir)."""
    M = []; parts = []
    for f in LFILES:
        d = pd.read_parquet(f, columns=['mint', 'day', 'gap'] + FP)
        M.append(d[['mint', 'day', 'gap']]); parts.append(d[FP].astype(np.float32))
    M = pd.concat(M, ignore_index=True); A = pd.concat(parts, ignore_index=True); del parts
    dup = M.mint.duplicated(keep='first'); recre = M.mint.duplicated(keep=False) & ~dup
    Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'fac', 'rug']).set_index('mint')
    fac = Lb.fac.reindex(M.mint).to_numpy()
    ok = (~dup & ~recre & ~M.gap.fillna(False).astype(bool)).to_numpy() & np.isfinite(fac)
    M = M[ok].reset_index(drop=True); A = A[ok].reset_index(drop=True); gc.collect()
    idx = pd.Index(M.mint)
    X = pd.read_parquet(f'{F}/feats.parquet', columns=['mint', 'recreated'] + FAST); X = X[~X.recreated].drop(columns='recreated').set_index('mint')
    blocks = [A, X.reindex(idx).reset_index(drop=True).astype(np.float32)]; del X
    Tt = pd.read_parquet(f'{F}/traces.parquet', columns=['mint'] + TRALL + ['c_w_known']).set_index('mint')
    blocks.append(Tt.reindex(idx).reset_index(drop=True).astype(np.float32)); del Tt
    NEW = []
    if var == 'full':
        N2 = pd.read_parquet(f'{F}/feats2.parquet').drop(columns=['mid']).set_index('mint'); NEW = list(N2.columns)
        blocks.append(N2.reindex(idx).reset_index(drop=True).astype(np.float32)); del N2
    fs = FP + FAST + TRALL + ['c_w_known'] + NEW + ['s', 'margin']
    Xm = np.empty((len(M), len(fs)), np.float32); c = 0
    for b in blocks:
        Xm[:, c:c + b.shape[1]] = b.to_numpy(np.float32); c += b.shape[1]
    srs = A.s_rsr_sol.to_numpy()
    del blocks, A; gc.collect()
    M['fac'] = Lb.fac.reindex(idx).to_numpy(); M['rug'] = Lb.rug.reindex(idx).to_numpy()
    return M, Xm, fs, srs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--scores', required=True)
    ap.add_argument('--trading-day', required=True)
    ap.add_argument('--out')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--pred', default='')
    ap.add_argument('--pred-out')
    a = ap.parse_args()
    M, Xm, fs, srs = load(a.cache)
    log(f'busy full: {len(M)} rows, {len(fs)} inputs, factory rate {M.fac.mean():.4f}, matrix {Xm.nbytes/1e9:.2f} GB')
    y = M.fac.to_numpy(); day = M.day.to_numpy(); alld = sorted(set(day))
    days = [d for d in alld if d >= '2026-10-30']
    Sc = f1_scores(a.scores, a.seed, days).reindex(M.mint)
    s = Sc.s.to_numpy(); cut = Sc.cut.to_numpy()
    Xm[:, -2] = s; Xm[:, -1] = s - cut
    popm = srs >= 8

    def train_for(D):
        last = max(x for x in alld if x < D)  # det.py: alld[alld.index(D) - 1] (D itself may not be in the data yet)
        itr = popm & (day < last)
        m = lgb.train({**PARAMS, 'seed': a.seed}, lgb.Dataset(Xm[itr], y[itr], feature_name=fs, free_raw_data=True), num_boost_round=ROUNDS)
        log(f'model for trading day {D}: train {int(itr.sum())} rows (days < {last}), factory {int(y[itr].sum())}')
        return m, itr, last

    if a.out:
        m, itr, last = train_for(a.trading_day)
        assert m.feature_name() == fs
        m.save_model(f'{a.out}/fac.txt.tmp')
        dtr = day[itr]
        json.dump(dict(features=fs, train_rows=int(itr.sum()), train_factory=int(y[itr].sum()), train_days=[str(dtr.min()), str(dtr.max())],
                       train_last_excluded=str(last), params={**PARAMS, 'seed': a.seed, 'num_boost_round': ROUNDS}),
                  open(f'{a.out}/fac_train.json', 'w'), indent=1)
    if a.pred:
        q90 = pd.Series(s).groupby(day).transform(lambda x: x.quantile(0.90)).to_numpy()
        top10 = s >= q90
        R = []
        for D in a.pred.split(','):
            m, _, _ = train_for(D)
            ite = top10 & (day == D)
            T = M.loc[ite, ['mint', 'day', 'fac', 'rug']].copy(); T['s'] = s[ite]; T['cut'] = cut[ite]
            T['p'] = m.predict(Xm[ite])
            T = pd.concat([T.reset_index(drop=True), pd.DataFrame(Xm[ite].astype(np.float64), columns=['x_' + f for f in fs])], axis=1)
            R.append(T)
            if a.out is None:
                m.save_model(f'{os.path.dirname(a.pred_out)}/fac_{D}.txt')
        pd.concat(R).to_parquet(a.pred_out)
        log(f'wrote {a.pred_out}')


if __name__ == '__main__':
    main()
