#!/usr/bin/env python3
"""smoke_env.py TAG OUTDIR ENVOUT [--public]: a dry-smoke copy of .env.whale (mode 600) whose every data/control path is in
OUTDIR, LIVE_SEND=0; --public drops HELIUS_API_KEY (public RPC: aiden-live's Helius budget untouched). Prints no values."""
import os, re, sys
tag, outdir, envout = sys.argv[1:4]
os.makedirs(outdir, exist_ok=True)
paths = {"DATA_DIR": "", "KILL_FILE": "KILL", "PAUSE_FILE": "PAUSED", "SESSION_FILE": "SESSION", "RELOAD_FILE": "RELOAD",
         "STATE_FILE": "state.json", "POSITIONS_FILE": "positions.json", "TRADES_LOG": "trades.jsonl", "SIMS_LOG": "sims.jsonl",
         "DECISIONS_LOG": "decisions.jsonl", "ALERTS_LOG": "alerts.jsonl", "ENGINE_STATUS_FILE": "engine.json",
         "CONTROL_DIR": "control", "CONTROL_LOG": "control.jsonl"}
out = []
for l in open("/root/aiden-bot/.env.whale"):
    m = re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=", l)
    k = m.group(1) if m else None
    if k in paths or k == "LIVE_SEND" or (k in ("HELIUS_API_KEY", "RPC_URL") and "--public" in sys.argv):
        continue
    out.append(l)
out += [f"{k}={os.path.join(outdir, v) if v else outdir}\n" for k, v in paths.items()] + ["LIVE_SEND=0\n"]
if "--public" in sys.argv:
    out.append("RPC_URL=\n")
fd = os.open(envout, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f: f.writelines(out)
print(f"{tag}: {envout} -> {outdir} ({'public RPC' if '--public' in sys.argv else 'Helius as .env.fp'})")
