#!/root/skadoosh-pump/.venv/bin/python
"""Withdraw SOL from the aiden-live wallet.

  withdraw.py <address> <amount_sol> --preflight   checks + simulation only (never sends, no password)
  withdraw.py <address> <amount_sol>               checks, YES confirmation, hidden password (md5 checked), simulate, send

The password is read with getpass (never echoed) and compared with the md5 in secrets/withdraw.md5.
Every real withdrawal is appended to data-live/transfers.jsonl as {kind: withdrawal, sol: -amount, ...}.
Never prints the wallet key or the Helius key.
"""
import base64, getpass, hashlib, json, sys, time, urllib.request, urllib.error
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.system_program import transfer, TransferParams
from solders.message import MessageV0
from solders.transaction import VersionedTransaction
from solders.hash import Hash

BOT = '/root/aiden-bot'
MIN_LEFT = 0.1          # never leave the bot wallet below this (its MIN_BALANCE_SOL)
FEE = 0.000005

def die(msg):
    print('REFUSED:', msg); sys.exit(2)

args = [a for a in sys.argv[1:] if not a.startswith('--')]
pre = '--preflight' in sys.argv
if len(args) != 2: die('usage: withdraw.py <address> <amount_sol> [--preflight]')
try: DEST = Pubkey.from_string(args[0])
except Exception: die(f'{args[0]!r} is not a Solana address')
try: AMT = float(args[1])
except ValueError: die(f'{args[1]!r} is not a number')
if not (0 < AMT <= 100): die('amount must be > 0 and <= 100 SOL')
if not DEST.is_on_curve(): die('destination is not a normal wallet address (it is a program/PDA address)')

env = dict(l.split('=', 1) for l in open(f'{BOT}/.env').read().splitlines() if '=' in l and not l.lstrip().startswith('#'))
key = env.get('HELIUS_API_KEY', '').strip().strip('"')
RPC = 'https://mainnet.helius-rpc.com/?api-key=' + key if key else 'https://api.mainnet-beta.solana.com'
# Several endpoints: the two free Helius keys first (the live bot keeps the main key busy -> 429s), the main key last.
RPCS = []
for f in (f'{BOT}/secrets/helius_free2.key', f'{BOT}/secrets/helius_free3.key'):
    try:
        k2 = open(f).read().strip()
        if k2: RPCS.append('https://mainnet.helius-rpc.com/?api-key=' + k2)
    except OSError: pass
RPCS.append(RPC)
def rpc(m, p):
    # rotate endpoints; retry rate limits / server errors (re-sending the same signed tx is idempotent: same signature)
    for k in range(12):
        url = RPCS[k % len(RPCS)]
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': m, 'params': p}).encode(), {'content-type': 'application/json'}), timeout=20))
            break
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429, 500, 502, 503, 504) and k < 11:
                time.sleep(0.3 * (k // len(RPCS) + 1)); continue
            die(f'rpc {m}: HTTP {e.code}')
        except (urllib.error.URLError, TimeoutError) as e:
            if k < 11: time.sleep(0.3 * (k // len(RPCS) + 1)); continue
            die(f'rpc {m}: {e}')
    if 'error' in r: die(f"rpc {m}: {r['error']}")
    return r['result']
kp = Keypair.from_bytes(bytes(json.load(open(env.get('WALLET_KEY_FILE', f'{BOT}/secrets/live-wallet.json').strip()))))
W = kp.pubkey()
if str(W) != env.get('WALLET_PUBKEY_EXPECTED', '').strip(): die('wallet key does not match WALLET_PUBKEY_EXPECTED')
if DEST == W: die('destination is the bot wallet itself')

bal = rpc('getBalance', [str(W)])['value'] / 1e9
left = bal - AMT - FEE
try:
    st = json.load(open(f'{BOT}/data-live/state.json'))
    open_pos = len([p for p in (st.get('positions') or st.get('open') or []) if isinstance(p, dict)]) if not isinstance(st.get('open'), int) else st['open']
except Exception:
    open_pos = '?'
info = rpc('getAccountInfo', [str(DEST), {'encoding': 'base64'}])['value']
print(f'from     {W}  (aiden-live)')
print(f'to       {DEST}  ({"new account" if info is None else f"existing, {info["lamports"]/1e9:.6f} SOL"})')
print(f'amount   {AMT} SOL  (+{FEE} network fee)')
print(f'bot wallet {bal:.6f} -> {left:.6f} SOL after; open positions now: {open_pos}')
if left < MIN_LEFT: die(f'would leave {left:.4f} SOL, below the {MIN_LEFT} SOL the bot needs')

lam = round(AMT * 1e9)
bh = Hash.from_string(rpc('getLatestBlockhash', [{'commitment': 'confirmed'}])['value']['blockhash'])
tx = VersionedTransaction(MessageV0.try_compile(W, [transfer(TransferParams(from_pubkey=W, to_pubkey=DEST, lamports=lam))], [], bh), [kp])
raw = base64.b64encode(bytes(tx)).decode()
sim = rpc('simulateTransaction', [raw, {'encoding': 'base64', 'sigVerify': True}])['value']
print('simulation:', 'OK' if sim['err'] is None else f"FAILED {sim['err']}")
if sim['err'] is not None: die('simulation failed, nothing sent')
if pre:
    print('PREFLIGHT ONLY: nothing sent.'); sys.exit(0)

if not sys.stdin.isatty(): die('run this in a terminal: the confirmation and password must be typed by hand')
if input(f'Type YES to send {AMT} SOL of REAL money to {DEST}: ').strip() != 'YES': die('not confirmed')
want = open(f'{BOT}/secrets/withdraw.md5').read().strip().lower()
for i in range(3):
    if hashlib.md5(getpass.getpass('Withdrawal password (hidden): ').encode()).hexdigest() == want: break
    print('wrong password')
else:
    die('3 wrong passwords')

# fresh blockhash after the human wait
bh = Hash.from_string(rpc('getLatestBlockhash', [{'commitment': 'confirmed'}])['value']['blockhash'])
tx = VersionedTransaction(MessageV0.try_compile(W, [transfer(TransferParams(from_pubkey=W, to_pubkey=DEST, lamports=lam))], [], bh), [kp])
raw = base64.b64encode(bytes(tx)).decode()
sig = rpc('sendTransaction', [raw, {'encoding': 'base64', 'maxRetries': 5}])
print('sent', sig)
ok = None
for _ in range(40):
    time.sleep(1.5)
    s = rpc('getSignatureStatuses', [[sig]])['value'][0]
    if s and s.get('confirmationStatus') in ('confirmed', 'finalized'):
        ok = s['err'] is None; print('confirmed', s['confirmationStatus'], 'err', s['err']); break
after = rpc('getBalance', [str(W)])['value'] / 1e9
print(f'bot wallet {bal:.9f} -> {after:.9f} ({after - bal:+.9f})')
if ok:
    rec = dict(at=time.time(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), kind='withdrawal', to=str(DEST), sol=-AMT,
               fee_sol=round(bal - after - AMT, 9), signature=sig, via='tools/withdraw.py')
    with open(f'{BOT}/data-live/transfers.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
    print('recorded in data-live/transfers.jsonl')
    print(f'https://solscan.io/tx/{sig}')
else:
    print('NOT CONFIRMED within 60 s: check https://solscan.io/tx/' + sig)
