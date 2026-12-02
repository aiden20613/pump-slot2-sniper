"""Paper fp model as of a past night (learner/daily.py's exact fp training, seed 1), for the STACK_FP parity replay.

    python fp_model_of.py LAST OUTDIR

Writes OUTDIR = a copy of models/ (every other model file + state.bin untouched copies) with fp.txt and meta.json's fp
entry (cutoff = q98 of LAST's scores, cutoff_q99) replaced by the model trained on days < LAST, as aiden-paper's nightly
learner did on LAST's night (its trading day = LAST + 1). Reads pipeline/launches (read-only)."""
import json, os, shutil, sys, time
import numpy as np
sys.path.insert(0, '/root/aiden-bot/learner')
import daily as L
import lightgbm as lgb

last, out = sys.argv[1], sys.argv[2]
t0 = time.time()
os.makedirs(out, exist_ok=True)
for f in os.listdir('/root/aiden-bot/models'):
    if os.path.isfile(f'/root/aiden-bot/models/{f}') and f not in ('fp.txt', 'meta.json'):
        dst = f'{out}/{f}'
        if not os.path.exists(dst):
            os.symlink(f'/root/aiden-bot/models/{f}', dst) if f.endswith('.bin') else shutil.copyfile(f'/root/aiden-bot/models/{f}', dst)
D = L.load_table(last)
D['y'] = D.ret.clip(-1, 1)
ok = ~D.gap & ~D.recreated_later & D.ret.notna()
tr, te = D[ok & (D.day < last)], D[ok & (D.day == last)]
fs = L.MODELS['fp']
m = lgb.train({**L.PARAMS, 'seed': 1}, lgb.Dataset(tr[fs], tr.y), num_boost_round=L.ROUNDS)
s = m.predict(te[fs])
m.save_model(f'{out}/fp.txt')
meta = json.load(open('/root/aiden-bot/models/meta.json'))
meta['last_day'] = last
meta['cutoff_day'] = last
meta['models']['fp'] = dict(meta['models']['fp'], cutoff=float(np.quantile(s, 0.98)), cutoff_q99=float(np.quantile(s, 0.99)),
                            score_mean=float(s.mean()))
meta['note'] = f'STACK_FP parity: only fp is the model of {last} (trained on {len(tr)} rows); the other models are models/ of today'
json.dump(meta, open(f'{out}/meta.json', 'w'), indent=1)
print(f'{last}: fp trained on {len(tr)} rows, cutoff q98 {meta["models"]["fp"]["cutoff"]:.6f} q99 {meta["models"]["fp"]["cutoff_q99"]:.6f} '
      f'({time.time() - t0:.0f} s)', flush=True)
