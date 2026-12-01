"""Nightly FACTORY DETECTOR for the LIVE bot aiden-live (FAC_MODEL veto), variant busy_full of research/factory (seed 1).

    python learner/fac_daily.py [--last YYYY-MM-DD] [--out DIR | --install] [--force] [--no-wait] [--np 4]

Pipeline = the research's own scripts, copied into learner/fac/ (paths from FAC_CACHE / FAC_LAST, facenv.py), into the
durable cache pipeline-fac/cache (never scratch):
  1. xr.py targets                    launch order (mid) of every launch table day <= LAST (older mids must not change)
  2. xr.py tx / xr.py rugs FILES      relay extraction, incremental per relay file (cache/manifest.json): slot 0-1 trades +
                                      create-tx facts (x/), every trade <= 150 s of rug launches (rt/). Files of day X are
                                      (re)done when the cache holds them from targets older than X or from a file still
                                      being written; LAST+1/relay-00 is redone every night.
  3. labels.py traces.py build_f1.py feats2.py     (factory labels F1/F2, 29 traces, FAST inputs, the 31 new inputs)
  4. F1 walk-forward scores seed 1 (cache/scores; copied from pipeline-rug/scores, identical to the research's)
  5. det_prod.py: busy_full seed 1 for trading day LAST+1, trained on busy launches of days < LAST (det.py convention)
  6. fac_state.py: the long wallet / wallet-pair histories as of the end of LAST for aiden-live (fac_state.bin)
Installs OUT/fac_state.bin, OUT/fac.txt, then OUT/fac.json (features in order, threshold 0.3, model_day = LAST,
sha256 of both, program ids), each tmp + rename, json last. aiden-live hot-reloads fac.json (sha-checked).
Nightly (pm2 aiden-fac, 18:52 server time): waits until models-live/f1.json holds LAST's F1 (aiden-f1 done).
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import glob
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAC = f'{ROOT}/learner/fac'
CACHE = f'{ROOT}/pipeline-fac/cache'
FRAMES = '/root/pump-feed/data/frames'
FIRST_DAY = '2026-10-09'
PY = sys.executable
SEED = 1
THRESHOLD = 0.3
T0 = time.time()


def log(msg: str) -> None:
    me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    ch = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024 ** 2
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")} {time.time() - T0:5.0f}s] {msg} [peak RSS self {me:.2f} GB, children {ch:.2f} GB]', flush=True)


def day_add(d: str, n: int) -> str:
    return (dt.date.fromisoformat(d) + dt.timedelta(days=n)).isoformat()


def day_ts(d: str) -> int:
    return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def run(args: list, env: dict, name: str) -> str:
    t = time.time()
    p = subprocess.run(args, cwd=FAC, env=env, capture_output=True, text=True)
    out = p.stdout + p.stderr
    with open(f'{CACHE}/logs/{name}.log', 'w') as f:
        f.write(out)
    if p.returncode != 0:
        raise SystemExit(f'{name} failed ({p.returncode}): {out[-2000:]}')
    log(f'{name}: done in {time.time() - t:.0f}s')
    return out


def tag_of(f: str) -> str:
    return f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')


def extract(last: str, env: dict, np_: int) -> None:
    files = [f for f in sorted(glob.glob(f'{FRAMES}/*/relay-??.ndjson.gz')) if FIRST_DAY <= f.split('/')[-2] <= last]
    nxt = f'{FRAMES}/{day_add(last, 1)}/relay-00.ndjson.gz'
    if os.path.exists(nxt):
        files.append(nxt)
    mf = f'{CACHE}/manifest.json'
    man = json.load(open(mf)) if os.path.exists(mf) else {}
    started = time.time()
    for kind in ('x', 'rt'):
        todo = []
        for f in files:
            tag = tag_of(f); d = f.split('/')[-2]
            outs = [f'{CACHE}/x/tr_{tag}.parquet', f'{CACHE}/x/cx_{tag}.parquet'] if kind == 'x' else [f'{CACHE}/rt/{tag}.parquet']
            m = man.get(f'{kind}:{tag}')
            ok = m is not None and all(os.path.exists(o) for o in outs) and m['targets_last'] >= d and m['complete']  # complete + err = a corrupt recording (permanent, as the research read it)
            if not ok:
                for o in outs:
                    if os.path.exists(o):
                        os.remove(o)
                todo.append(f)
        if not todo:
            log(f'{kind}: all {len(files)} relay files cached')
            continue
        log(f'{kind}: extracting {len(todo)} relay files ({todo[0].split("/")[-2]} .. {todo[-1].split("/")[-2]})')
        out = run([PY, 'xr.py', 'tx' if kind == 'x' else 'rugs'] + todo, {**env, 'NP': str(np_)}, f'xr_{kind}')
        errs = {}
        for line in out.splitlines():
            if line.startswith('('):
                try:
                    r = ast.literal_eval(line)
                    errs[r[0]] = r[-1] if len(r) >= 3 and isinstance(r[-1], str) else ''
                except Exception:
                    pass
        for f in todo:
            tag = tag_of(f)
            man[f'{kind}:{tag}'] = dict(targets_last=last, complete=os.path.getmtime(f) < started - 600, err=errs.get(tag, ''))
        json.dump(man, open(mf + '.tmp', 'w'), indent=0)
        os.replace(mf + '.tmp', mf)
        bad = [t for t in errs if errs[t]]
        if bad:
            log(f'{kind}: {len(bad)} files read with errors (corrupt gzip recordings are read up to the error, as the research did; '
                f'files still being written are redone next run): {bad[:5]}')


def ensure_scores(last: str) -> None:
    """F1 walk-forward seed 1 (research wf.py == learner/rug_daily.py ensure_scores: identical files) for 30 Oct .. LAST."""
    os.makedirs(f'{CACHE}/scores', exist_ok=True)
    need = []
    d = '2026-10-30'
    while d <= last:
        f = f'{CACHE}/scores/F1_s{SEED}_{d}.parquet'
        src = f'{ROOT}/pipeline-rug/scores/F1_s{SEED}_{d}.parquet'
        if not os.path.exists(f):
            if os.path.exists(src):
                shutil.copy2(src, f + '.tmp'); os.replace(f + '.tmp', f)
            else:
                need.append(d)
        d = day_add(d, 1)
    if need:
        log(f'computing F1 walk-forward scores for {need}')
        code = ('import sys, json, os, glob, pandas as pd; sys.path.insert(0, %r); import rug_daily, f1_daily; rug_daily.CACHE = %r; '
                'last = %r; files = sorted(f for f in glob.glob(%r) if f1_daily.FIRST_DAY <= os.path.basename(f)[:10] <= last); '
                'fp = json.load(open(%r))["models"]["fp"]["features"]; base = ["mint","ts","slot","name","symbol","creator","dev_sol","ret","secs","why","gap","day"]; '
                'cols = base + [c for c in fp if c not in base]; D = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True); '
                'D["k_nm"] = D.name.map(f1_daily.fold); D["k_sy"] = D.symbol.map(f1_daily.fold); D = pd.concat([D, f1_daily.fast_inputs(D)], axis=1); '
                'rug_daily.ensure_scores(D, fp, last)') % (f'{ROOT}/learner', CACHE, last, f'{ROOT}/pipeline/launches/*.parquet', f'{ROOT}/models/meta.json')
        run([PY, '-c', code], dict(os.environ), 'scores')


def main() -> int:
    global CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument('--last')
    ap.add_argument('--out')
    ap.add_argument('--install', action='store_true', help='write into models-live/ (aiden-live hot-reloads fac.json)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-wait', action='store_true', help="don't wait for aiden-f1's model of LAST")
    ap.add_argument('--wait-hours', type=float, default=5.0)
    ap.add_argument('--np', type=int, default=4)
    ap.add_argument('--cache', default=CACHE)
    ap.add_argument('--prepare-only', action='store_true', help='only the cache (extraction + tables), no model')
    a = ap.parse_args()
    CACHE = a.cache
    os.makedirs(f'{CACHE}/logs', exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    if a.last is None and (now.hour == 23 or (now.hour == 0 and now.minute < 40)):
        wake = (now + dt.timedelta(hours=2)).replace(hour=0, minute=45, second=0, microsecond=0)
        log(f'waiting until {wake.isoformat()} (pump-feed day not complete yet)')
        time.sleep(max(0, (wake - now).total_seconds()))
        now = dt.datetime.now(dt.timezone.utc)
    last = a.last or (now.date() - dt.timedelta(days=1)).isoformat()
    out = a.out or (f'{ROOT}/models-live' if a.install else None)
    if out is None and not a.prepare_only:
        raise SystemExit('--out DIR or --install')
    if out:
        os.makedirs(out, exist_ok=True)
        try:
            cur = json.load(open(f'{out}/fac.json'))
        except Exception:
            cur = {}
        if not a.force and cur.get('model_day') == last:
            log(f'{out} already holds the factory model of {last}: nothing to do')
            return 0
    if not a.no_wait:
        t1 = time.time()
        while True:
            try:
                md = json.load(open(f'{ROOT}/models-live/f1.json')).get('model_day')
            except Exception:
                md = None
            if md == last and os.path.exists(f'{ROOT}/pipeline/launches/{last}.parquet'):
                break
            if time.time() - t1 > a.wait_hours * 3600:
                raise SystemExit(f'no F1 model of {last} within {a.wait_hours} h: no factory model (aiden-live keeps the old one)')
            time.sleep(30)
    if not os.path.exists(f'{ROOT}/pipeline/launches/{last}.parquet'):
        raise SystemExit(f'no launch table of {last}')
    env = {**os.environ, 'FAC_CACHE': CACHE, 'FAC_LAST': last, 'NT': '2', 'OMP_NUM_THREADS': '2'}
    run([PY, 'xr.py', 'targets'], env, 'targets')
    extract(last, env, a.np)
    for s in ('labels.py', 'traces.py', 'build_f1.py', 'feats2.py'):
        run([PY, s], env, s[:-3])
    ensure_scores(last)
    if a.prepare_only:
        log('cache ready (--prepare-only)')
        return 0
    trading = day_add(last, 1)
    until = day_ts(trading)
    run([PY, 'det_prod.py', '--cache', CACHE, '--scores', f'{CACHE}/scores', '--trading-day', trading, '--out', out, '--seed', str(SEED)], env, 'det_prod')
    run([PY, 'fac_state.py', '--cache', CACHE, '--until', str(until), '--out', f'{out}/fac_state.bin.tmp'], env, 'fac_state')
    tr = json.load(open(f'{out}/fac_train.json'))
    progs = json.load(open(f'{CACHE}/feats2_programs.json'))
    sha = sha256(f'{out}/fac.txt.tmp'); ssha = sha256(f'{out}/fac_state.bin.tmp')
    meta = dict(model='fac', variant='busy_full', file='fac.txt', sha256=sha, features=tr['features'], n_features=len(tr['features']),
                threshold=THRESHOLD, model_day=last, trading_day=trading, train_days=tr['train_days'], train_rows=tr['train_rows'],
                train_factory=tr['train_factory'], state_file='fac_state.bin', state_sha256=ssha, state_until=until,
                programs=progs, params=tr['params'],
                research='research/factory det.py busy_full (seed 1), research/protect/fac pipeline; learner/fac_daily.py',
                exported_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    os.replace(f'{out}/fac_state.bin.tmp', f'{out}/fac_state.bin')
    os.replace(f'{out}/fac.txt.tmp', f'{out}/fac.txt')
    os.remove(f'{out}/fac_train.json')
    with open(f'{out}/fac.json.tmp', 'w') as f:
        json.dump(meta, f, indent=1)
    os.replace(f'{out}/fac.json.tmp', f'{out}/fac.json')
    log(f'wrote {out}/fac.txt + fac_state.bin + fac.json: model_day {last} (trading day {trading}), {tr["train_rows"]} rows '
        f'{tr["train_days"]}, factory {tr["train_factory"]}, state until {until}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
