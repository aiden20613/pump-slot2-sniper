"""ONE causal relay pass per create-DAY for SOL + NON-SOL launches (pump-feed recordings only, read-only).
Combines, with non-SOL amounts on the SOL-equivalent scale (x * 30 / vq0, engine to_eq rule; quote tail decoded as
nonsol-exits/engine events.rs quote_tail; unknown tail layout (from ~11-29) -> k = vq0 * vtr0 fallback, as the engine):
  x/tr_<tag>.parquet   = learner/fac/tx.py rows (logsNotification, err null, rel 0..1 trades of target launches)
  x/cx_<tag>.parquet   = create-tx payer (mint, payer) from transactionNotification lines (tx.py's ctx mint rule; for
                         non-SOL the first balance mint that is a target)
  rt/<tag>.parquet     = learner/fac/xr.py rugs rows (every trade 0..150 s of RUG target launches; vsr = SOL-eq quote reserves)
  early/<DAY>.parquet  = research/traps/xw.py early-buyer OWN results within 30 min (all lines err null, all creates of DAY)
Targets = cache/targets.parquet (mid, mint, slot, ts, vq0, rug). Files: DAY's 24 relay hours (skip .fill) + DAY+1 relay-00
(for early); tr/cx/rt written for DAY's own files (+ the next day's relay-00 when DAY is the last table day).
usage: xd.py DAY [DAY...]"""
import sys, os, gzip, zlib, re, base64, struct, json, datetime as dt
from array import array
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/nonsol-newmodels/fac')
from rx import b58enc, RE_TE, RE_SLOT, RE_SIG, RE_RECV, RE_INV1
FR = '/root/pump-feed/data/frames'; NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'
HORIZON = 1800; LASTDAY = '2026-11-29'
VSR0 = 30_000_000_000; VTR0 = 1_073_000_000_000_000
WSOL = base64.b64decode('BpuIV/6rgYT7aH9jRhjANdrEOdwa6ztVmKDwAAAAAAE=')  # So111...112 bytes
Z32 = b'\0' * 32
RE_PD = re.compile(rb'Program data: ((?:vdt/007m|G3KpTd7rY3)[A-Za-z0-9+/]*={0,2})')
TD = bytes.fromhex('bddb7fd34ee661ee'); CD = bytes.fromhex('1b72a94ddeeb6376')
M63 = (1 << 63) - 1
def k8(b): return int.from_bytes(b[:8], 'little', signed=True)
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')

def quote_tail(d):
    """(quote_mint, amt, vq, rq) from a trade event payload d (with 8-byte disc), or None"""
    try:
        o = 217 + 8 + 1 + 8 + 8 + 8 + 8   # (217 = after creator_fee_bps) creator_fee, track_volume, unclaimed, claimed, sol_volume, last_update_ts
        n = struct.unpack_from('<I', d, o)[0]; rest = d[o + 4 + n:]
    except struct.error:
        return None
    L = len(rest)
    off = 37 if L in (117, 125) else (71 if L in (151, 159) else None)
    if off is None: return None
    b = rest[off:off + 56]
    if len(b) < 56: return None
    q = b[:32]; amt, vq, rq = struct.unpack_from('<QQQ', b, 32)
    return q, amt, vq, rq

def to_eq(d, vq0):
    """(sol_lamports_eq, vsr_eq, vtr, tok, is_buy, n_fallback) for a trade payload; SOL trades unchanged"""
    sol, tok = struct.unpack_from('<QQ', d, 40); vsr, vtr = struct.unpack_from('<QQ', d, 97); isb = d[56]
    if sol != 0 or vsr != 0 or vq0 <= 0:
        return sol, vsr, vtr, tok, isb, 0
    qt = quote_tail(d) if len(d) > 262 else None
    fb = 0
    if qt is not None and qt[0] != Z32 and qt[0] != WSOL and qt[2] > 0:
        amt, vq = qt[1], qt[2]
    else:
        fb = 1; k = vq0 * VTR0
        vq = (k + vtr // 2) // max(vtr, 1)
        pre_vtr = vtr + tok if isb else max(vtr - tok, 0)
        pre = (k + pre_vtr // 2) // max(pre_vtr, 1)
        amt = abs(vq - pre)
    sc = lambda x: (x * VSR0 + vq0 // 2) // vq0
    return sc(amt), sc(vq), vtr, tok, isb, fb

def files_for(day):
    d1 = (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat()
    fs = [f'{FR}/{day}/relay-{h:02d}.ndjson.gz' for h in range(24)] + [f'{FR}/{d1}/relay-00.ndjson.gz']
    return [f for f in fs if os.path.exists(f)]

def tag_of(f): return f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')

T = pd.read_parquet(f'{C}/targets.parquet', columns=['mid', 'mint', 'slot', 'ts', 'vq0', 'rug'])
KEYS = {}; MID_OF = {}
KEYS64 = {}; FULL = {}
for i, m in zip(T.mid.to_numpy(), T.mint.to_numpy()):
    b = b58dec(m); KEYS[b] = int(i); KEYS64[base64.b64encode(b[1:25])] = int(i); FULL[int(i)] = b
MID_OF = {m: int(i) for i, m in zip(T.mid.to_numpy(), T.mint.to_numpy())}
CS = T.slot.to_numpy(np.int64); TS = T.ts.to_numpy(np.int64); VQ0 = T.vq0.fillna(0).to_numpy(np.int64); RUG = T.rug.to_numpy(bool)

def run_day(day):
    out = f'{C}/early/{day}.parquet'
    if os.path.exists(out): return day, 'skip'
    TT = {k: array('q') for k in ('m', 'u', 'slot', 'ts', 'isb', 'sol', 'tok', 'vsr', 'vtr', 'h')}
    users = {}; mints = {}; CR = []; info = dict(files=[], errs=[], fallback=0, q_trades=0); seen_c = set()
    cvq = {}   # mint bytes -> vq0 from create events (non-target creates)
    for f in files_for(day):
        own = f.split('/')[-2] == day or (day == LASTDAY)
        tag = tag_of(f); tr = []; rt = []; cx = []; seen_tr = set(); seen_rt = set(); nl = 0
        try:
            with gzip.open(f, 'rb') as fh:
                for line in fh:
                    nl += 1
                    head = line[:300]
                    if own and b'transactionNotification' in head:
                        try:
                            j = json.loads(line)
                            r = j['raw']['params']['result']; tx = r['transaction']; meta = tx['meta'] or {}
                            keys = tx['transaction']['message']['accountKeys']
                            bm = [b.get('mint') for b in meta.get('postTokenBalances') or [] if b.get('mint') != 'So11111111111111111111111111111111111111112']
                            if bm:
                                mm = bm[0]
                                if mm not in MID_OF:
                                    alt = [x for x in bm if x in MID_OF]
                                    if alt: mm = alt[0]
                                cx.append((mm, keys[0]['pubkey']))
                        except Exception:
                            pass
                    if b'"err":null' not in line: continue
                    pds = RE_PD.findall(line)
                    if not pds: continue
                    is_logs = b'logsNotification' in line[:2000]
                    sig_b = RE_SIG.search(line).group(1); slot = int(RE_SLOT.search(line).group(1))
                    if own and is_logs and b'vdt/007m' in line:
                        tes = RE_TE.findall(line); hit = None
                        for ei, p in enumerate(tes):
                            mid = KEYS64.get(p[12:44])
                            if mid is None: continue
                            if hit is None:
                                sig = sig_b.decode(); mr = RE_RECV.search(line[:400]); mr = int(mr.group(1)) if mr else -1
                                inv = RE_INV1.findall(line); outer = inv[0].decode() if inv else None; hit = True
                            rel = slot - CS[mid]
                            try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                            except Exception: continue
                            if len(d) < 129 or d[8:40] != FULL[mid]: continue
                            sol, vsr, vtr, tok, isb, fb = to_eq(d, int(VQ0[mid]))
                            ets = struct.unpack_from('<q', d, 89)[0]
                            if 0 <= rel <= 1 and (sig, ei) not in seen_tr:
                                seen_tr.add((sig, ei))
                                tr.append((mid, slot, int(rel), sig, ei, len(tes), isb, sol / 1e9, b58enc(d[57:89]), mr, outer))
                            if RUG[mid] and not (ets - TS[mid] > 150 or slot < CS[mid]) and (sig, ei) not in seen_rt:
                                seen_rt.add((sig, ei))
                                rt.append((mid, slot, int(rel), sig, ei, len(tes), isb, sol / 1e9, b58enc(d[57:89]), ets, vsr, vtr, mr))
                    for p in pds:
                        try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                        except Exception: continue
                        if d[:8] == TD and len(d) >= 129:
                            mb = d[8:40]
                            if mb not in seen_c: continue   # only coins created on DAY (create seen earlier in the stream)
                            mid = KEYS.get(mb)
                            vq0 = int(VQ0[mid]) if mid is not None else cvq.get(mb, 0)
                            sol, vsr, vtr, tok, isb, fb = to_eq(d, vq0)
                            if vq0 > 0 and struct.unpack_from('<Q', d, 40)[0] == 0:
                                info['q_trades'] += 1; info['fallback'] += fb
                            ub = d[57:89]; mk = k8(mb); uk = k8(ub)
                            ets = struct.unpack_from('<q', d, 89)[0]
                            if mk not in mints: mints[mk] = mb
                            if uk not in users: users[uk] = ub
                            TT['m'].append(mk); TT['u'].append(uk); TT['slot'].append(slot); TT['ts'].append(ets); TT['isb'].append(isb)
                            TT['sol'].append(min(sol, M63)); TT['tok'].append(min(tok, M63)); TT['vsr'].append(min(vsr, M63)); TT['vtr'].append(min(vtr, M63))
                            TT['h'].append(hash((sig_b, p)))
                        elif d[:8] == CD:
                            try:
                                o = 8
                                for _ in range(3):
                                    n = struct.unpack_from('<I', d, o)[0]; o += 4 + n
                                mb = d[o:o + 32]; usr = d[o + 64:o + 96]; cre = d[o + 96:o + 128]
                                ets = struct.unpack_from('<q', d, o + 128)[0]
                            except Exception: continue
                            if len(cre) < 32 or mb in seen_c: continue
                            try:   # vtr vsr rtr supply, token program, mayhem, cashback, quote mint, vqr
                                oq = o + 136 + 32 + 32 + 2
                                qm = d[oq:oq + 32]
                                if len(qm) == 32 and qm != Z32 and qm != WSOL:
                                    cvq[mb] = struct.unpack_from('<Q', d, oq + 32)[0]
                            except Exception: pass
                            seen_c.add(mb)
                            CR.append((b58enc(mb), k8(mb), slot, ets, b58enc(usr), k8(usr), b58enc(cre), k8(cre), cvq.get(mb, 0)))
        except (EOFError, zlib.error, OSError) as e:
            info['errs'].append([f, nl, repr(e)[:80]])
        info['files'].append([f, nl])
        if own:
            pd.DataFrame(cx, columns=['mint', 'payer']).to_parquet(f'{C}/x/cx_{tag}.parquet')
            pd.DataFrame(rt, columns=['mid', 'slot', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'user', 'ets', 'vsr', 'vtr', 'recv_us']).to_parquet(f'{C}/rt/{tag}.parquet')
            pd.DataFrame(tr, columns=['mid', 'slot', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'user', 'recv_us', 'outer']).to_parquet(f'{C}/x/tr_{tag}.tmp')
            os.replace(f'{C}/x/tr_{tag}.tmp', f'{C}/x/tr_{tag}.parquet')
    # ---- early own results (traps/xw.py logic)
    Cd = pd.DataFrame(CR, columns=['mint', 'mk', 'cslot', 't0', 'signer', 'sk', 'creator', 'ck', 'cvq0']).drop_duplicates('mk')
    Cd['cday'] = pd.to_datetime(Cd.t0, unit='s', utc=True).dt.strftime('%Y-%m-%d')
    Cd = Cd[Cd.cday == day].drop(columns='cday')
    X = pd.DataFrame({k: np.frombuffer(v, np.int64) if len(v) else np.zeros(0, np.int64) for k, v in TT.items()})
    del TT
    X = X.drop_duplicates('h').drop(columns='h')
    X = X.merge(Cd[['mk', 'cslot', 't0', 'sk', 'ck']], left_on='m', right_on='mk', how='inner').drop(columns='mk')
    X = X[(X.ts <= X.t0 + HORIZON)]
    X['rel'] = X.slot - X.cslot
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
    E['mint'] = E.m.map(lambda k: b58enc(mints[k])); E['wallet'] = E.u.map(lambda k: b58enc(users[k]))
    E = E[['mint', 'wallet', 't0', 'rel', 'early_sol', 'n_early', 'sol_in', 'sol_out', 'mark', 'n_buy', 'n_tr', 'own_ret', 'sold',
           'last_sell', 'known_ts', 'grad']]
    Cd.drop(columns=['mk', 'sk', 'ck']).to_parquet(f'{C}/creates/{day}.parquet')
    E.to_parquet(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    info.update(creates=len(Cd), early_rows=len(E), trades=len(X))
    json.dump(info, open(f'{C}/early/{day}.json', 'w'))
    return day, len(Cd), len(E), len(info['errs']), info['q_trades'], info['fallback']

if __name__ == '__main__':
    for d in sys.argv[1:]:
        t = dt.datetime.now(); print(run_day(d), (dt.datetime.now() - t).seconds, 's', flush=True)
