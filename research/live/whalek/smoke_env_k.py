#!/usr/bin/env python3
"""smoke_env_k.py OUTDIR ENVOUT KEYFILE PUBKEY [K]: a dry startup-check copy of .env.whale (mode 600): every data/control
path in OUTDIR, LIVE_SEND=0, a THROWAWAY wallet (`aiden-live keygen --key-file`), public RPC (no HELIUS_API_KEY),
WHALE_MIN_PRIOR_BUYS=K (3), WHALE_EVENTS_FILE=OUTDIR/whale_events.jsonl (put a COPY of the seeded history there).
Prints no values."""
import os, re, sys
outdir, envout, keyfile, pubkey = sys.argv[1:5]
k = sys.argv[5] if len(sys.argv) > 5 else "3"
os.makedirs(outdir, exist_ok=True)
paths = {"DATA_DIR": "", "KILL_FILE": "KILL", "PAUSE_FILE": "PAUSED", "SESSION_FILE": "SESSION", "RELOAD_FILE": "RELOAD",
         "STATE_FILE": "state.json", "POSITIONS_FILE": "positions.json", "TRADES_LOG": "trades.jsonl", "SIMS_LOG": "sims.jsonl",
         "DECISIONS_LOG": "decisions.jsonl", "ALERTS_LOG": "alerts.jsonl", "ENGINE_STATUS_FILE": "engine.json",
         "CONTROL_DIR": "control", "CONTROL_LOG": "control.jsonl", "WHALE_EVENTS_FILE": "whale_events.jsonl"}
drop = set(paths) | {"LIVE_SEND", "HELIUS_API_KEY", "RPC_URL", "WALLET_KEY_FILE", "WALLET_PUBKEY_EXPECTED", "WHALE_MIN_PRIOR_BUYS",
                     "WHALE_LINK", "WHALE_LINK_FILE"}
out = []
for l in open("/root/aiden-bot/.env.whale"):
    m = re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=", l)
    if m and m.group(1) in drop:
        continue
    out.append(l)
out += [f"{key}={os.path.join(outdir, v) if v else outdir}\n" for key, v in paths.items()]
out += ["LIVE_SEND=0\n", "RPC_URL=\n", f"WALLET_KEY_FILE={keyfile}\n", f"WALLET_PUBKEY_EXPECTED={pubkey}\n", f"WHALE_MIN_PRIOR_BUYS={k}\n"]
fd = os.open(envout, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f: f.writelines(out)
print(f"{envout} -> {outdir} (LIVE_SEND=0, throwaway wallet, public RPC, WHALE_MIN_PRIOR_BUYS={k})")
