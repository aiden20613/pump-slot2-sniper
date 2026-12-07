"""V1F score breakdown for coins: rebuild the 146-input vector exactly as aiden-live does (engine 81 ++ FAST 16 ++ NEW 18
++ factory FI 61, mapped by the model's feature names), check the LightGBM score equals the replay/live score, then
SHAP-style contributions (LightGBM pred_contrib: base value + per-input contributions = score)."""
import json, re, sys, numpy as np, lightgbm as lgb
B = '/root/aiden-bot'
def arr(path, name):
    s = open(path).read(); m = re.search(rf'pub const {name}: \[&str; \w+\] = \[(.*?)\];', s, re.S)
    return re.findall(r'"([^"]+)"', m.group(1))
FEAT = arr(f'{B}/src/engine.rs', 'FEATURES'); FAST = arr(f'{B}/src/live/f1.rs', 'FAST')
NEWI = arr(f'{B}/src/live/facmodel.rs', 'NEWI'); FI = arr(f'{B}/src/live/facmodel.rs', 'FI')
assert (len(FEAT), len(FAST), len(NEWI), len(FI)) == (81, 16, 18, 61), (len(FEAT), len(FAST), len(NEWI), len(FI))
J = json.load(open(f'{B}/models-live/f1fix.json')); names = J['features']
bst = lgb.Booster(model_file=f'{B}/models-live/f1fix.txt')
ALL = FEAT + FAST + NEWI + FI
idx = [ALL.index(n) for n in names]
R = {}
for l in open(sys.argv[1]):
    d = json.loads(l); R[d['mint']] = d
out = {}
for m in sys.argv[2:]:
    d = R[m]; f = d['f1fix']
    v = np.array(d['feats'] + d['fast'] + f['new'] + f['fac'], dtype=float)
    v = np.where(v == None, np.nan, v).astype(float) if v.dtype == object else v
    x = v[idx].reshape(1, -1)
    s = float(bst.predict(x)[0]); c = bst.predict(x, pred_contrib=True)[0]
    out[m] = dict(score_live=f['s'], score_py=s, cut=f['cut'], base=float(c[-1]),
                  rows=sorted([(names[i], float(x[0, i]), float(c[i])) for i in range(len(names))], key=lambda r: -abs(r[2])))
json.dump(out, open('/root/.hermes/cache/scratch/qinu/contrib.json', 'w'))
for m, o in out.items():
    print(f"\n### {m}  live score {o['score_live']:.6f}  python {o['score_py']:.6f}  line {o['cut']:.6f}  base {o['base']:+.4f}  sum check {o['base'] + sum(r[2] for r in o['rows']):.6f}")
    for n, val, ct in o['rows'][:14]: print(f'  {n:18s} = {val:12.4f}   {ct:+.4f}')
    rest = sum(r[2] for r in o['rows'][14:]); print(f'  (other {len(o["rows"]) - 14} inputs)        {rest:+.4f}')
