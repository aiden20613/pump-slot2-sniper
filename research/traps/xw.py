"""Trap-wallet study, step 1: per create-DAY worker over pump-feed relay frames (logs + full-tx lines, err null,
deduped by (signature, event payload)). Decodes CreateEvent (mint, slot, ts, user=signer, creator) and every TradeEvent,
then for every EARLY buyer (buy in slot <= create slot + 1, not the create signer/creator) of a launch created on DAY
computes its OWN result on that coin within HORIZON s of t0 (its own buys/sells, unsold tokens marked at the coin's last
curve price inside the horizon) and the time that result is known (last sell if >= 99% of bought tokens sold, else
t0 + HORIZON).  Reads DAY's 24 relay hours + DAY+1 hour 00 (for launches near midnight).
usage: xw.py DAY [DAY...]   (one process per day; resumable: skips days whose output exists)
out: cache/early/<DAY>.parquet, cache/creates/<DAY>.parquet, cache/early/<DAY>.json (lines, errors)"""
import sys, os, gzip, zlib, re, base64, struct, json, datetime as dt
from array import array
import numpy as np, pandas as pd
FR = '/root/pump-feed/data/frames'; OUT = '/root/aiden-bot/research/traps/cache'
HORIZON = 1800
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = ALPH[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: ((?:vdt/007m|G3KpTd7rY3)[A-Za-z0-9+/]*={0,2})')
RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"'); RE_SLOT = re.compile(rb'"slot":(\d+)')
TD = bytes.fromhex('bddb7fd34ee661ee'); CD = bytes.fromhex('1b72a94ddeeb6376')
M63 = (1 << 63) - 1
def k8(b): return int.from_bytes(b[:8], 'little', signed=True)

def files_for(day):
    d1 = (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat()
    fs = [f'{FR}/{day}/relay-{h:02d}.ndjson.gz' for h in range(24)] + [f'{FR}/{d1}/relay-00.ndjson.gz']
    return [f for f in fs if os.path.exists(f)]

def run_day(day):
    out = f'{OUT}/early/{day}.parquet'
    if os.path.exists(out): return day, 'skip'
    T = {k: array('q') for k in ('m', 'u', 'slot', 'ts', 'isb', 'sol', 'tok', 'vsr', 'vtr', 'h')}
    users = {}; mints = {}; C = []; info = dict(files=[], errs=[]); seen_c = set()
    for f in files_for(day):
        nl = 0
        try:
            with gzip.open(f, 'rb') as fh:
                for line in fh:
                    nl += 1
                    if b'"err":null' not in line: continue
                    pds = RE_PD.findall(line)
                    if not pds: continue
                    sig = RE_SIG.search(line).group(1); slot = int(RE_SLOT.search(line).group(1))
                    for p in pds:
                        try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                        except Exception: continue
                        if d[:8] == TD and len(d) >= 129:
                            sol, tok = struct.unpack_from('<QQ', d, 40)
                            ets, vsr, vtr = struct.unpack_from('<qQQ', d, 89)
                            mb = d[8:40]; ub = d[57:89]; mk = k8(mb); uk = k8(ub)
                            if mk not in mints: mints[mk] = mb
                            if uk not in users: users[uk] = ub
                            T['m'].append(mk); T['u'].append(uk); T['slot'].append(slot); T['ts'].append(ets); T['isb'].append(d[56])
                            T['sol'].append(min(sol, M63)); T['tok'].append(min(tok, M63)); T['vsr'].append(min(vsr, M63)); T['vtr'].append(min(vtr, M63))
                            T['h'].append(hash((sig, p)))
                        elif d[:8] == CD:
                            try:
                                o = 8
                                for _ in range(3):
                                    n = struct.unpack_from('<I', d, o)[0]; o += 4 + n
                                mb = d[o:o + 32]; usr = d[o + 64:o + 96]; cre = d[o + 96:o + 128]
                                ets = struct.unpack_from('<q', d, o + 128)[0]
                            except Exception: continue
                            if len(cre) < 32 or mb in seen_c: continue
                            seen_c.add(mb)
                            C.append((b58(mb), k8(mb), slot, ets, b58(usr), k8(usr), b58(cre), k8(cre)))
        except (EOFError, zlib.error, OSError) as e:
            info['errs'].append([f, nl, repr(e)[:80]])
        info['files'].append([f, nl])
    C = pd.DataFrame(C, columns=['mint', 'mk', 'cslot', 't0', 'signer', 'sk', 'creator', 'ck']).drop_duplicates('mk')
    C['cday'] = pd.to_datetime(C.t0, unit='s', utc=True).dt.strftime('%Y-%m-%d')
    C = C[C.cday == day].drop(columns='cday')
    X = pd.DataFrame({k: np.frombuffer(v, np.int64) if len(v) else np.zeros(0, np.int64) for k, v in T.items()})
    del T
    X = X.drop_duplicates('h').drop(columns='h')
    X = X.merge(C[['mk', 'cslot', 't0', 'sk', 'ck']], left_on='m', right_on='mk', how='inner').drop(columns='mk')
    X = X[(X.ts <= X.t0 + HORIZON)]
    X['rel'] = X.slot - X.cslot
    # coin-level last price inside the horizon (by slot, then ts)
    X = X.sort_values(['m', 'slot', 'ts'], kind='stable')
    last = X.groupby('m').agg(lvsr=('vsr', 'last'), lvtr=('vtr', 'last'), lts=('ts', 'last'), ntr=('ts', 'size'))
    eb = X[(X.isb == 1) & (X.rel <= 1) & (X.u != X.sk) & (X.u != X.ck)]
    E = eb.groupby(['m', 'u']).agg(rel=('rel', 'min'), early_sol=('sol', 'sum'), early_tok=('tok', 'sum'), n_early=('sol', 'size'),
                                   t0=('t0', 'first')).reset_index()
    W = X.merge(E[['m', 'u']], on=['m', 'u'], how='inner')
    W['bs'] = np.where(W.isb == 1, W.sol, 0); W['bt'] = np.where(W.isb == 1, W.tok, 0)
    W['ss'] = np.where(W.isb == 0, W.sol, 0); W['st'] = np.where(W.isb == 0, W.tok, 0)
    W['sts'] = np.where(W.isb == 0, W.ts, -1)
    A = W.groupby(['m', 'u']).agg(sol_in=('bs', 'sum'), tok_in=('bt', 'sum'), sol_out=('ss', 'sum'), tok_out=('st', 'sum'),
                                  n_buy=('isb', 'sum'), n_tr=('isb', 'size'), last_sell=('sts', 'max')).reset_index()
    E = E.merge(A, on=['m', 'u'], how='left').merge(last, left_on='m', right_index=True, how='left')
    held = (E.tok_in - E.tok_out).clip(lower=0).astype(float)
    price = E.lvsr.astype(float) / E.lvtr.astype(float).replace(0, np.nan)
    E['mark'] = held * price
    E['own_ret'] = np.where(E.sol_in > 0, (E.sol_out + E.mark) / E.sol_in.replace(0, np.nan) - 1, np.nan)
    E['sold'] = E.tok_out >= 0.99 * E.tok_in
    E['known_ts'] = np.where(E.sold & (E.last_sell > 0), E.last_sell, E.t0 + HORIZON)
    E['grad'] = E.lvsr.astype(float) >= 110e9
    for c in ('early_sol', 'sol_in', 'sol_out', 'mark'): E[c] = E[c].astype(float) / 1e9
    E['mint'] = E.m.map(lambda k: b58(mints[k])); E['wallet'] = E.u.map(lambda k: b58(users[k]))
    E = E[['mint', 'wallet', 't0', 'rel', 'early_sol', 'n_early', 'sol_in', 'sol_out', 'mark', 'n_buy', 'n_tr', 'own_ret', 'sold',
           'last_sell', 'known_ts', 'grad']]
    os.makedirs(f'{OUT}/early', exist_ok=True); os.makedirs(f'{OUT}/creates', exist_ok=True)
    C.drop(columns=['mk', 'sk', 'ck']).to_parquet(f'{OUT}/creates/{day}.parquet')
    E.to_parquet(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    info.update(creates=len(C), early_rows=len(E), trades=len(X))
    json.dump(info, open(f'{OUT}/early/{day}.json', 'w'))
    return day, len(C), len(E), len(info['errs'])

if __name__ == '__main__':
    for d in sys.argv[1:]:
        t = dt.datetime.now(); print(run_day(d), (dt.datetime.now() - t).seconds, 's', flush=True)
