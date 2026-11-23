"""Daily learner for aiden-paper (PAPER ONLY). Data comes ONLY from pump-feed's recordings
(/root/pump-feed/data/frames/<day>/relay-HH.ndjson.gz, never the .fill files) replayed by our own engine; no skadoosh
data or code is used (skadoosh's venv python is only used for its libraries: pandas, pyarrow, lightgbm).

    python learner/daily.py [--last YYYY-MM-DD] [--out DIR] [--install] [--cold] [--bin PATH] [--force]

LAST (default): the newest COMPLETE UTC day = yesterday in UTC (pump-feed's day is complete at 00:00 UTC).
  1. Replay. Resumes from the newest saved state pipeline/states/state-S.bin (the engine's complete state at the end
     of day S, state.bin v2) and replays the relay files of days S+1..LAST, plus the first 10 minutes of LAST+1's
     relay-00 so LAST's last launches get their 150 s outcome. With no usable state (or --cold) it replays everything
     from 2026-10-09 cold. Both give the same history: a state saved at a day's end + the next files = one continuous
     replay (checked byte for byte on the saved states; see README.md).
     The engine runs with --research --no-models: one row per launch with its 60 inputs, the weather and the outcome.
  2. Launch table: pipeline/launches/<day>.parquet (one file per UTC day of the launch timestamp).
  3. Trains base (27 inputs), template (36), shape (49) and copy (shape + 11 copy/theme = 60) LightGBM regressions on
     clip(ret, -1, 1) over days < LAST (gap launches and launches re-created later excluded), 300 rounds, seed 1,
     4 threads (pf_tests.py parameters); scores LAST's launches (same exclusions): cutoff = 98th percentile,
     cutoff_q99 = 99th.
     fp (operator fingerprint, research scratch/fp_extract.py + fp_tail.py): copy's 60 inputs + the 21 group-form inputs
     (k_ix / k_full / k_lay x n6h, n1h, ret6h, crash6h, fast6h, ret1h, known6h; computed by the engine in the replay),
     trained and cut like copy (1 seed, 98th / 99th percentile; it trades the top 2%).
     ens ('copy A+B1', research ab_test.py): copy's 60 inputs, trained on the same rows restricted to BUSY launches
     (s_buy_sol + dev_sol >= 0.5), 5 regressions with seeds 1..5 (otherwise copy's parameters / rounds); score = the
     plain mean of the 5 predictions (np.mean over the stacked predictions), non-busy launches get no score. It trades
     the top 1% only: cutoff = cutoff_q99 = the 99th percentile of LAST's scores over ALL its launches (same
     exclusions), non-busy counting as -inf (-1e9, as the research's rule_picks).
  4. Writes OUT (default models-next/): base.txt template.txt shape.txt copy.txt fp.txt ens_1..5.txt state.bin (the state as of
     the end of LAST) and meta.json (last). weather_theta is kept from the live models/meta.json (default 0.054).
  5. --install: copies OUT into models/ (each file tmp + rename, meta.json last): the bot hot-reloads the models; it
     reads state.bin when it (re)starts, then catches up from the frames after the state's end.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = '/root/pump-feed/data/frames'
PL = os.environ.get('AIDEN_PIPELINE', f'{ROOT}/pipeline')  # states/state-DAY.bin, launches/DAY.parquet
FIRST_DAY = '2026-10-09'
FEATURES = ["hour", "full_tx", "cu_price", "tip_lamports", "alt", "s_trades", "s_rsr_sol", "dev_sol", "s_buy_sol",
            "s_sell_sol", "creator_sold_by_s1", "n_buyers01", "n_buyers0", "max_buy", "name_len", "sym_upper", "cr_prev",
            "cr_prev_ret", "cr_gap_min", "nm_prev", "nm_prev_ret", "w_known", "w_mean", "w_max", "w_min", "w_pos",
            "w_hist_n", "tpl_n_1h", "tpl_n_6h", "tpl_ret_6h", "tpl_crash_6h", "tpl_sold_6h", "tpl_ret_1h",
            "name_others_1h", "name_ret_6h", "name_n_6h", "shp_n_1h", "shp_n_6h", "shp_ret_6h", "shp_crash_6h",
            "shp_ret_1h", "csh_n_1h", "csh_ret_6h", "csh_crash_6h", "rw_max_1h", "rw_max_6h", "rw_n3_1h", "rw_ret_6h",
            "rw_crash_6h", "cp_n_15m", "cp_n_1h", "cp_first_age_m", "cp_best_1h", "cp_ret_1h", "cp_crash_1h", "th_n_1h",
            "th_trend", "th_good_1h", "th_ret_1h", "th_crash_1h"]
GF = [f'{k}_{s}' for k in ('k_ix', 'k_full', 'k_lay') for s in ('n6h', 'n1h', 'ret6h', 'crash6h', 'fast6h', 'ret1h', 'known6h')]
FEATURES = FEATURES + GF  # 81: the engine's FEATURES order
MODELS = {'base': FEATURES[:27], 'template': FEATURES[:36], 'shape': FEATURES[:49], 'copy': FEATURES[:60],
          'fp': FEATURES[:60] + GF}
# state.bin extension section with the fp group windows (states written before the fp model lack it)
STATE_EXT = b'END2FPGF0001'
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4)
ROUNDS = 300
ENS_SEEDS = [1, 2, 3, 4, 5]
BUSY_MIN = 0.5      # ens: busy = s_buy_sol + dev_sol >= 0.5 SOL by slot 1
ENS_Q = 0.99        # ens trades the top 1% only
ENS_FILES = [f'ens_{sd}.txt' for sd in ENS_SEEDS]
THETA_DEFAULT = 0.054
SCHEMA = pa.schema(
    [("mint", pa.string()), ("ts", pa.int64()), ("slot", pa.int64()), ("trig_slot", pa.int64()), ("immediate", pa.bool_()),
     ("create_recv_us", pa.int64()), ("name", pa.string()), ("symbol", pa.string()), ("creator", pa.string())]
    + [(f, pa.float64()) for f in FEATURES]
    + [("crash30", pa.float64()), ("wx_n", pa.int64()), ("ret", pa.float64()), ("why", pa.string()), ("secs", pa.float64()),
       ("gap", pa.bool_()), ("crash", pa.bool_()), ("hole", pa.bool_()), ("n_trades", pa.int64()), ("late01", pa.int64()),
       # the launch's fingerprint / layout fields at finalize (fp_extract.py's names; k_lay's first part = round(x, 2) * 100)
       ("fp_has_tx", pa.bool_()), ("fp_tx_at_decision", pa.bool_()), ("k_ix", pa.string()), ("fp_cu_price", pa.int64()),
       ("fp_tip", pa.int64()), ("fp_n_tip", pa.int64()), ("fp_alt", pa.int64()), ("fp_n_signers", pa.int64()),
       ("payer_not_creator", pa.int64()), ("payer_buy", pa.float64()), ("bw5", pa.int64()), ("mtx_max", pa.int64()),
       ("k_lay", pa.string()), ("gf_moved_ix", pa.bool_()), ("gf_moved_full", pa.bool_()), ("gf_moved_lay", pa.bool_()),
       ("k_lay_dec", pa.string()), ("gf_gen_dec", pa.int64()), ("gf_gen_fin", pa.int64())])


def log(msg: str) -> None:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg} [peak RSS {peak:.2f} GB]', flush=True)


def day_add(d: str, n: int) -> str:
    return (dt.date.fromisoformat(d) + dt.timedelta(days=n)).isoformat()


def day_ts(d: str) -> int:
    return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())


def relay_files(day: str) -> list[str]:
    p = f'{FRAMES}/{day}'
    if not os.path.isdir(p):
        return []
    return [f'{p}/{f}' for f in sorted(os.listdir(p)) if re.fullmatch(r'relay-\d\d\.ndjson\.gz', f)]


def days_between(a: str, b: str) -> list[str]:
    out, d = [], a
    while d <= b:
        out.append(d)
        d = day_add(d, 1)
    return out


def state_path(d: str) -> str:
    return f'{PL}/states/state-{d}.bin'


def table_path(d: str) -> str:
    return f'{PL}/launches/{d}.parquet'


def has_fp(d: str) -> tuple[bool, bool]:
    """(the launch table of d has the fp columns, the state of d has the fp extension section)."""
    t = os.path.exists(table_path(d)) and 'k_lay_known6h' in pq.read_schema(table_path(d)).names
    s = False
    if os.path.exists(state_path(d)):
        with open(state_path(d), 'rb') as f:
            f.seek(0, 2)
            n = f.tell()
            # the extension sits at the end: look for its magic in the last part only (the v2 part is ~75 MB)
            f.seek(max(0, n - (64 << 20)))
            s = STATE_EXT in f.read()
    return t, s


def resume_point(last: str) -> str | None:
    """Newest day S <= LAST with a saved state (with the fp section) and launch tables (with the fp columns) for
    every recorded day FIRST_DAY..S."""
    best = None
    for d in days_between(FIRST_DAY, last):
        if relay_files(d) and not has_fp(d)[0]:
            break
        if os.path.exists(state_path(d)) and has_fp(d)[1]:
            best = d
    return best


def replay(bin_: str, last: str, start: str | None, keep_states: int) -> None:
    """Replays days (start+1 or FIRST_DAY)..LAST (+ 10 min of LAST+1) and writes their launch tables and states."""
    first = FIRST_DAY if start is None else day_add(start, 1)
    days = days_between(first, last)
    files = [f for d in days for f in relay_files(d)]
    nxt = relay_files(day_add(last, 1))[:1]
    if not nxt:
        log(f'WARNING: no {day_add(last, 1)} relay-00 yet: launches of the last 150 s of {last} get no outcome')
    stop_us = (day_ts(last) + 86400 + 600) * 1_000_000
    work = f'{PL}/run-{last}'
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    cmd = [bin_, '--no-models', '--research', '--out', work, '--stop-after-us', str(stop_us)]
    if start is None:
        cmd += ['--cold']
    else:
        cmd += ['--state', state_path(start)]
    for d in days:
        if relay_files(d):
            cmd += ['--save-state', f'{d}={state_path(d)}']
    cmd += ['--replay'] + files + nxt
    log(f'replay {"cold" if start is None else "from state " + start}: days {days[0]}..{days[-1]}, {len(files)} files '
        f'(+{len(nxt)} of {day_add(last, 1)} up to +10 min)')
    t = time.time()
    with open(f'{work}/replay.log', 'w') as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    tail = open(f'{work}/replay.log').read().splitlines()
    for l in tail:
        if l.startswith('state v2') or l.startswith('replay:') or l.startswith('warm state') or l.startswith('error'):
            log('  engine: ' + l[:400])
    if r.returncode != 0:
        raise SystemExit(f'replay failed ({r.returncode}); see {work}/replay.log')
    log(f'replay done in {time.time() - t:.0f}s')
    write_tables(f'{work}/launches.jsonl.gz', days)
    shutil.rmtree(work, ignore_errors=True)
    # keep the newest states only
    sts = sorted(f for f in os.listdir(f'{PL}/states') if re.fullmatch(r'state-\d{4}-\d\d-\d\d\.bin', f))
    for f in sts[:-keep_states]:
        os.remove(f'{PL}/states/{f}')


def write_tables(src: str, days: list[str]) -> None:
    """The engine's launches.jsonl.gz -> pipeline/launches/<day>.parquet for `days` (output order kept: a mint seen
    twice keeps its first row first). A day is written once rows two days later appear (bounded memory)."""
    want = set(days)
    rows: dict[str, list] = {}
    n_other = 0

    def flush(d: str) -> None:
        t_ = pa.Table.from_pylist(rows.pop(d, []), schema=SCHEMA)
        t_ = t_.append_column('day', pa.array([d] * len(t_), pa.string()))
        pq.write_table(t_, table_path(d) + '.tmp', compression='zstd')
        os.replace(table_path(d) + '.tmp', table_path(d))
        want.discard(d)
        log(f'  launch table {d}: {len(t_)} rows')

    with gzip.open(src, 'rt') as f:
        for line in f:
            x = json.loads(line)
            d = dt.datetime.fromtimestamp(x['ts'], dt.timezone.utc).date().isoformat()
            if d in want:
                rows.setdefault(d, []).append(x)
                old = day_add(d, -2)
                for o in sorted(k for k in want if k <= old):
                    if relay_files(o):
                        flush(o)
                    else:
                        want.discard(o)
            else:
                n_other += 1
    for d in sorted(want):
        if relay_files(d):
            flush(d)
    log(f'  rows outside {days[0]}..{days[-1]} (the previous day\'s last launches, already written, or the next day): {n_other}')


def load_table(last: str) -> pd.DataFrame:
    parts = [pd.read_parquet(table_path(d)) for d in days_between(FIRST_DAY, last) if os.path.exists(table_path(d))]
    D = pd.concat(parts, ignore_index=True)
    # a mint finalized twice (its create seen again far out of order): keep the first, flag it, drop the re-create
    dup = D.mint.duplicated(keep='first')
    D['recreated_later'] = D.mint.duplicated(keep=False) & ~dup
    return D[~dup].reset_index(drop=True)


def install(out: str, live: str) -> None:
    for f in ['base.txt', 'template.txt', 'shape.txt', 'copy.txt', 'fp.txt'] + ENS_FILES + ['state.bin', 'meta.json']:
        shutil.copyfile(f'{out}/{f}', f'{live}/{f}.tmp')
        os.replace(f'{live}/{f}.tmp', f'{live}/{f}')
    log(f'installed {out} into {live} (the bot hot-reloads meta.json; state.bin is read at its next start)')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--last')
    ap.add_argument('--out', default=f'{ROOT}/models-next')
    ap.add_argument('--install', action='store_true', help='also copy the result into models/ (the live bot)')
    ap.add_argument('--cold', action='store_true', help='replay everything from 2026-10-09 (ignore saved states)')
    ap.add_argument('--bin', default=f'{ROOT}/target/release/aiden-paper')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--keep-states', type=int, default=4)
    ap.add_argument('--force', action='store_true', help='train even if models/ already holds this LAST')
    a = ap.parse_args()
    import lightgbm as lgb
    t0 = time.time()
    now = dt.datetime.now(dt.timezone.utc)
    if a.last is None and (now.hour == 23 or (now.hour == 0 and now.minute < 35)):
        # the cron is set in server time (CST); under daylight saving it fires an hour early: wait for 00:40 UTC
        wake = (now + dt.timedelta(hours=2)).replace(hour=0, minute=40, second=0, microsecond=0)
        log(f'waiting until {wake.isoformat()} (pump-feed day not complete yet)')
        time.sleep(max(0, (wake - now).total_seconds()))
        now = dt.datetime.now(dt.timezone.utc)
    last = a.last or (now.date() - dt.timedelta(days=1)).isoformat()
    live = f'{ROOT}/models'
    lm = {}
    try:
        lm = json.load(open(f'{live}/meta.json'))
    except Exception:
        pass
    if a.install and not a.force and lm.get('last_day') == last and lm.get('pipeline') == 'pump-feed-v2' \
            and 'fp' in lm.get('models', {}):
        log(f'models/ already holds the pump-feed export for {last}: nothing to do')
        return 0
    os.makedirs(f'{PL}/states', exist_ok=True)
    os.makedirs(f'{PL}/launches', exist_ok=True)
    start = None if a.cold else resume_point(last)
    log(f'LAST {last}; resume point {start or "none (cold)"}; out {a.out}')
    if start != last:
        replay(a.bin, last, start, a.keep_states)
    if not os.path.exists(state_path(last)):
        raise SystemExit(f'no state for {last}')
    D = load_table(last)
    D['y'] = D.ret.clip(-1, 1)
    ok = ~D.gap & ~D.recreated_later & D.ret.notna()
    tr, te = D[ok & (D.day < last)], D[ok & (D.day == last)]
    log(f'table {len(D)} launches {D.day.min()}..{D.day.max()}; train {len(tr)} rows (days < {last}, no gap / re-create), '
        f'cutoff day {last}: {len(te)} rows')
    if len(te) < 1000:
        raise SystemExit(f'too few launches on {last} ({len(te)}): not exporting')
    os.makedirs(a.out, exist_ok=True)
    theta = lm.get('weather_theta', THETA_DEFAULT)
    meta = dict(last_day=last, pipeline='pump-feed-v2', state_end_ts=day_ts(last) + 86400,
                train_days=[str(tr.day.min()), str(tr.day.max())], train_rows=int(len(tr)), cutoff_day=last,
                cutoff_rows=int(len(te)), quantile=0.98, params={**PARAMS, 'seed': a.seed, 'num_boost_round': ROUNDS},
                weather_theta=theta, weather='pause every model while crash30 >= weather_theta: crash30 = share of the '
                'launches revealed (launch + 150 s, gap excluded) in the last 30 min with ret < -0.4, needs >= 20 of them',
                state='state.bin', models={})
    for name, fs in MODELS.items():
        m = lgb.train({**PARAMS, 'seed': a.seed}, lgb.Dataset(tr[fs], tr.y), num_boost_round=ROUNDS)
        s = m.predict(te[fs])
        path = f'{a.out}/{name}.txt'
        m.save_model(path + '.tmp')
        os.replace(path + '.tmp', path)
        meta['models'][name] = dict(file=f'{name}.txt', features=fs, cutoff=float(np.quantile(s, 0.98)),
                                    score_mean=float(s.mean()), cutoff_q99=float(np.quantile(s, 0.99)))
        log(f'{name}: {len(fs)} inputs, trained on {len(tr)} rows, cutoff {meta["models"][name]["cutoff"]:.6f} '
            f'q99 {meta["models"][name]["cutoff_q99"]:.6f} ({time.time() - t0:.0f}s)')
    meta['models']['fp']['research'] = ('copy + operator group form (scratch/fp_extract.py, fp_tail.py): the 21 '
                                        'k_ix / k_full / k_lay group-form inputs from the engine')
    # ens ('copy A+B1'): busy launches only, 5 seeds, mean; top 1% of LAST over all its launches (non-busy = -inf)
    fs = MODELS['copy']
    busy_tr = (tr.s_buy_sol + tr.dev_sol) >= BUSY_MIN
    busy_te = ((te.s_buy_sol + te.dev_sol) >= BUSY_MIN).to_numpy()
    trb = tr[busy_tr]
    preds = []
    for sd, fn in zip(ENS_SEEDS, ENS_FILES):
        m = lgb.train({**PARAMS, 'seed': sd}, lgb.Dataset(trb[fs], trb.y), num_boost_round=ROUNDS)
        preds.append(m.predict(te[fs]))
        m.save_model(f'{a.out}/{fn}.tmp')
        os.replace(f'{a.out}/{fn}.tmp', f'{a.out}/{fn}')
        del m
        log(f'ens seed {sd}: trained on {len(trb)} busy rows ({time.time() - t0:.0f}s)')
    s = np.mean(np.vstack(preds), axis=0)
    s_all = np.where(busy_te, s, -1e9)
    cut = float(np.quantile(s_all, ENS_Q))
    meta['models']['ens'] = dict(files=ENS_FILES, file=ENS_FILES[0], features=fs, seeds=ENS_SEEDS, busy_min=BUSY_MIN,
                                 busy='s_buy_sol + dev_sol >= busy_min (else no score, never bought)',
                                 score='mean of the boosters\' predictions', train_rows=int(len(trb)), quantile=ENS_Q,
                                 cutoff=cut, cutoff_q99=cut, busy_share_cutoff_day=float(busy_te.mean()),
                                 score_mean=float(s[busy_te].mean()))
    log(f'ens: {len(fs)} inputs, {len(ENS_SEEDS)} seeds, trained on {len(trb)} busy rows, {int(busy_te.sum())}/{len(te)} '
        f'busy on {last}, cutoff (q99 over all, non-busy -inf) {cut:.6f} ({time.time() - t0:.0f}s)')
    shutil.copyfile(state_path(last), f'{a.out}/state.bin.tmp')
    os.replace(f'{a.out}/state.bin.tmp', f'{a.out}/state.bin')
    meta['state_bytes'] = os.path.getsize(f'{a.out}/state.bin')
    meta['exported_at'] = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    with open(f'{a.out}/meta.json.tmp', 'w') as f:
        json.dump(meta, f, indent=1)
    os.replace(f'{a.out}/meta.json.tmp', f'{a.out}/meta.json')
    log(f'wrote {a.out}')
    if a.install:
        install(a.out, live)
    log(f'done {time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
