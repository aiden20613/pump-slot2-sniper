"""Price-path events for the whale-bot buy list (scratch/whaleexit/mints.txt) from one relay file.
usage: zcat relay.gz | grep -F -f pats.txt | python extract.py OUT.pkl
Each pump trade event of our mints: (mint, slot, ts, is_buy, sol, user, vsr, vtr, sig, recv_us). pats.txt = base64 of mint bytes
9..38 (aligned, so it appears verbatim inside the event's base64 Program data)."""
import sys, re, base64, struct, json, pickle
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = ALPH[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([^"]+)"'); RE_RECV = re.compile(rb'"recv_us":(\d+)')
M = set(open('/root/.hermes/cache/scratch/whaleexit/mints.txt').read().split())
ev = []
for line in sys.stdin.buffer:
    if b'"err":null' not in line: continue
    slot = int(RE_SLOT.search(line).group(1)); sig = RE_SIG.search(line).group(1).decode()
    rc = RE_RECV.search(line); recv = int(rc.group(1)) if rc else 0
    for k, p in enumerate(RE_PD.findall(line)):
        try: raw = base64.b64decode(p + b'=' * (-len(p) % 4))
        except Exception: continue
        if len(raw) < 113: continue
        m = b58(raw[8:40])
        if m not in M: continue
        sol, tok = struct.unpack_from('<QQ', raw, 40); vsr, vtr = struct.unpack_from('<QQ', raw, 97)
        if vsr == 0 or vtr == 0: continue
        ev.append((m, slot, struct.unpack_from('<q', raw, 89)[0], raw[56], sol / 1e9, b58(raw[57:89]), vsr, vtr, sig, k, recv))
pickle.dump(ev, open(sys.argv[1], 'wb'))
