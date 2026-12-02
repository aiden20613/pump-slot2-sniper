"""Creator-wallet inputs from each launch's own create transaction (pump-feed relay recordings).

For every transactionNotification that holds a pump.fun Create/CreateV2 (byte prefilter: zcat | grep), decode the
CreateEvent + TradeEvents from the self-CPI copies in meta.innerInstructions (as src/events.rs read_full_tx) and read
pre/post balances. Everything comes from the create tx itself -> known when the full tx arrives (the bot has the full
tx at decision for ~99.98% of launches: fp_tx_at_decision).

Outputs research/creator/raw/<day>.parquet (one row per create signature, earliest recv_us).

    python extract.py DAY [DAY ...]      (2 hour files in parallel per process)
"""
import base64, gzip, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import orjson, base58
import pandas as pd

FR = '/root/pump-feed/data/frames'
OUT = '/root/aiden-bot/research/creator/raw'
os.makedirs(OUT, exist_ok=True)
PUMP = '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P'
D_CREATE = bytes([27, 114, 169, 77, 222, 235, 99, 118])
D_TRADE = bytes([189, 219, 127, 211, 78, 230, 97, 238])
CPI = bytes([228, 69, 165, 46, 81, 203, 154, 29])
TIPS = set("""DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt
96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5 ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49 HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe
Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh 3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT
HWEoBxYs7ssKuudEjzjmpfJVX7Dvi7wescFsVx2L5yoY 95cfoy472fcQHaw4tPGBTKpn6ZQnfEPfBgDQx6gcRmRg 3UQUKjhMKaY2S6bjcQD6yHB7utcZt5bfarRCmctpRtUd
FogxVNs6Mm2w9rnGL1vkARSwJxvLE8mujTv3LK8RnUhF NextbLoCkVtMGcV47JzewQdvBpLqT9TxQFozQkN98pE NexTbLoCkWykbLuB1NkjXgFWkX9oAtcoagQegygXXA2
NeXTBLoCKs9F1y5PJS9CKrFNNLU1keHW71rfh7KgA1X NexTBLockJYZ7QD7p2byrUa6df8ndV2WSd8GkbWqfbb neXtBLock1LeC67jYd1QdAa32kbVeubsfPNTJC1V5At
nEXTBLockYgngeRmRrjDV31mGSekVPqZoMGhQEZtPVG NEXTbLoCkB51HpLBLojQfpyVAMorm3zzKg7w9NFdqid nextBLoCkPMgmG8ZgJtABeScP35qLa2AMCNKntAP7Xc
7toBU3inhmrARGngC7z6SjyP85HgGMmCTEwGNRAcYnEK 6fQaVhYZA4w3MBSXjJ81Vf6W1EDYeUPXpgVQ6UQyU1Av 4HiwLEP2Bzqj3hM2ENxJuzhcPCdsafwiet3oGkMkuQY4
8mR3wB1nh4D6J9RUCugxUpc6ya8w38LPxZ3ZjcBhgzws 6SiVU5WEwqfFapRuYCndomztEwDjvS5xgtEof3PLEGm9 TpdxgNJBWZRL8UXF5mrEsyWxDWx9HQexA9P1eTWQ42p
D8f3WkQu6dCF33cZxuAsrKHrGsqGP2yvAHf8mX6RXnwf GQPFicsy3P3NXxB5piJohoxACqTvWE9fKpLgdsMduoHE Ey2JEr8hDkgN8qKJGrLf2yFjRhW7rab99HVxwi5rcvJE
4iUgjMT8q2hNZnLuhpqZ1QtiV8deFPy2ajvvjEpKKgsS 3Rz8uD83QsU8wKvZbgWAPvCNDU6Fy8TSZTMcPm3RB6zt""".split())
L = 1e9


def b58(b): return base58.b58encode(b).decode()


def string(b, o):
    n = int.from_bytes(b[o:o + 4], 'little'); return b[o + 4:o + 4 + n], o + 4 + n


def dec_create(b):
    _, o = string(b, 0); _, o = string(b, o); _, o = string(b, o)
    mint = b58(b[o:o + 32]); user = b58(b[o + 64:o + 96]); creator = b58(b[o + 96:o + 128])
    return mint, user, creator


def dec_trade(b):
    mint = b58(b[0:32]); sol = int.from_bytes(b[32:40], 'little'); buy = b[48] != 0; user = b58(b[49:81])
    return mint, sol, buy, user


def parse(line):
    d = orjson.loads(line)
    res = d['raw']['params']['result']; tx = res['transaction']; meta = tx.get('meta')
    if not meta or meta.get('err') is not None:
        return None
    msg = tx['transaction']['message']
    keys = [k['pubkey'] if isinstance(k, dict) else k for k in msg['accountKeys']]
    signers = [k['pubkey'] for k in msg['accountKeys'] if isinstance(k, dict) and k.get('signer')]
    keys = keys + meta.get('loadedAddresses', {}).get('writable', []) + meta.get('loadedAddresses', {}).get('readonly', [])
    pre = meta['preBalances']; post = meta['postBalances']
    idx = {k: i for i, k in enumerate(keys) if i < len(pre)}
    creates, trades = [], []
    xfer_n = xfer_sol = 0; xfer_dst = set(); top_xfer_n = top_xfer_sol = 0
    pump_acc = set()   # every account a pump.fun instruction touches (curve, fee vaults, ...): not 'funding'
    for ix in msg['instructions'] + [i for g in meta.get('innerInstructions') or [] for i in g['instructions']]:
        if ix.get('programId') == PUMP:
            pump_acc.update(ix.get('accounts') or [])
    def each(ix, top):
        nonlocal xfer_n, xfer_sol, top_xfer_n, top_xfer_sol
        p = ix.get('parsed')
        if ix.get('program') == 'system' and isinstance(p, dict) and p.get('type') == 'transfer':
            inf = p['info']; dst = inf.get('destination'); src = inf.get('source')
            if dst not in TIPS and src in signers and dst not in signers and dst not in pump_acc:
                lam = inf.get('lamports', 0)
                if top:
                    top_xfer_n += 1; top_xfer_sol += lam
                # transfers to plain wallets (pre balance 0 -> funded in this tx)
                i = idx.get(dst)
                if i is not None and pre[i] == 0 and lam >= 0.01 * L:
                    xfer_n += 1; xfer_sol += lam; xfer_dst.add(dst)
            return
        if ix.get('programId') == PUMP and 'data' in ix and not top:
            try:
                b = base58.b58decode(ix['data'])
            except Exception:
                return
            if len(b) > 16 and b[:8] == CPI:
                if b[8:16] == D_CREATE:
                    try: creates.append(dec_create(b[16:]))
                    except Exception: pass
                elif b[8:16] == D_TRADE and len(b) >= 16 + 81:
                    trades.append(dec_trade(b[16:]))
    for ix in msg['instructions']:
        each(ix, True)
    for g in meta.get('innerInstructions') or []:
        for ix in g['instructions']:
            each(ix, False)
    if not creates:
        return None
    rows = []
    payer = keys[0]
    for mint, user, creator in creates:
        ci = idx.get(creator); ui = idx.get(user); pi = 0
        tb = [t for t in trades if t[0] == mint]
        buys = [t for t in tb if t[2]]
        cr_buy = sum(t[1] for t in buys if t[3] == creator)
        oth = [s for s in signers if s not in (creator, payer, mint)]
        rows.append(dict(
            mint=mint, sig=res.get('signature') or d.get('signature'), slot=d.get('slot'), recv_us=d.get('recv_us'),
            creator=creator, user=user, payer=payer, creator_in_tx=ci is not None, creator_signer=creator in signers,
            n_signers=len(signers), n_keys=len(keys),
            cw_pre=pre[ci] / L if ci is not None else float('nan'), cw_post=post[ci] / L if ci is not None else float('nan'),
            us_pre=pre[ui] / L if ui is not None else float('nan'),
            py_pre=pre[pi] / L, py_post=post[pi] / L,
            oth_sig_pre=sum(pre[idx[s]] for s in oth if s in idx) / L, n_oth_sig=len(oth),
            tx_buy_sol=sum(t[1] for t in buys) / L, tx_n_buys=len(buys), tx_n_buyers=len({t[3] for t in buys}),
            cr_buy_sol=cr_buy / L, us_buy_sol=sum(t[1] for t in buys if t[3] == user) / L, tx_sell_n=len(tb) - len(buys),
            us_post=post[ui] / L if ui is not None else float('nan'),
            fund_n=xfer_n, fund_sol=xfer_sol / L, top_xfer_n=top_xfer_n, top_xfer_sol=top_xfer_sol / L,
            fee=meta.get('fee', 0) / L, n_creates=len(creates)))
    return rows


def one_file(path):
    cmd = f"zcat {path} 2>/dev/null | grep -F '\"method\":\"transactionNotification\"' | grep -E 'Instruction: Create(V2)?\"'"
    p = subprocess.Popen(['bash', '-c', cmd], stdout=subprocess.PIPE, bufsize=1 << 20)
    rows, bad = [], 0
    for line in p.stdout:
        try:
            r = parse(line)
        except Exception:
            bad += 1; continue
        if r: rows.extend(r)
    p.wait()
    return rows, bad


def day(D):
    out = f'{OUT}/{D}.parquet'
    if os.path.exists(out):
        return
    t0 = time.time()
    files = sorted(f'{FR}/{D}/{f}' for f in os.listdir(f'{FR}/{D}') if f.startswith('relay-'))
    rows, bad = [], 0
    with ThreadPoolExecutor(2) as ex:
        for r, b in ex.map(one_file, files):
            rows.extend(r); bad += b
    X = pd.DataFrame(rows)
    n0 = len(X)
    X = X.sort_values('recv_us').drop_duplicates(['sig', 'mint'], keep='first').reset_index(drop=True)
    X['file_day'] = D
    X.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    print(f'{D}: {len(files)} files, {n0} rows -> {len(X)} creates, bad {bad}, {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    for D in sys.argv[1:]:
        day(D)
