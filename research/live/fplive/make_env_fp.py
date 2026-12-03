#!/usr/bin/env python3
"""make_env_fp.py: /root/aiden-bot/.env.fp (root, 600) for aiden-live-fp = aiden-live's .env (execution keys: Helius key,
Sender URL, tips, slippage, CU, Jupiter) MINUS its wallet and every path / rule key, PLUS the paper fp rule, the new
wallet and its own data dir. Never prints values. Refuses to overwrite an existing .env.fp."""
import os, re, sys
ROOT = "/root/aiden-bot"
src, dst = f"{ROOT}/.env", f"{ROOT}/.env.fp"
if os.path.exists(dst) and "--force" not in sys.argv:
    sys.exit(f"{dst} exists: not overwritten (--force)")
D = f"{ROOT}/data-live-fp"
pub = open(f"{ROOT}/secrets/live-fp-wallet.pubkey").read().strip()
over = {
    # --- aiden-live-fp: the paper fp rule traded alone (research/live/FPLIVE_DEPLOY.md) ---
    "LIVE_SEND": "0", "LIVE_MODEL": "fp", "LIVE_RULE": "q98", "SIZE_SOL": "0.05", "SIZE_MODE": "flat",
    "TAKE_PROFIT": "1.3", "STOP_LOSS": "0.8", "TIME_LIMIT_S": "120", "WEATHER_PAUSE": "1", "WEATHER_THETA": "",
    "RUG_MEMORY_MIN": "0", "RUG_MODEL": "0", "FAC_MODEL": "0", "STACK_FP": "0", "F1FIX_MODEL": "0",
    "MAX_OPEN_POSITIONS": "5", "MAX_SESSION_LOSS_SOL": "1.0",
    "WALLET_KEY_FILE": f"{ROOT}/secrets/live-fp-wallet.json", "WALLET_PUBKEY_EXPECTED": pub,
    "MODELS_DIR": f"{ROOT}/models", "F1_MODELS_DIR": f"{ROOT}/models-live",
    "DATA_DIR": D, "KILL_FILE": f"{D}/KILL", "PAUSE_FILE": f"{D}/PAUSED", "SESSION_FILE": f"{D}/SESSION",
    "RELOAD_FILE": f"{D}/RELOAD", "STATE_FILE": f"{D}/state.json", "POSITIONS_FILE": f"{D}/positions.json",
    "TRADES_LOG": f"{D}/trades.jsonl", "SIMS_LOG": f"{D}/sims.jsonl", "DECISIONS_LOG": f"{D}/decisions.jsonl",
    "ALERTS_LOG": f"{D}/alerts.jsonl", "ENGINE_STATUS_FILE": f"{D}/engine.json", "CONTROL_DIR": f"{D}/control",
    "CONTROL_LOG": f"{D}/control.jsonl",
}
drop = set(over) | {"SIZE_TIER_EDGES", "SIZE_TIER_MULT", "RUG_MODEL_THRESHOLD", "FAC_MODEL_THRESHOLD", "STACK_FP_SIZE_SOL", "F1FIX_FIXED_CUT"}
kept, dropped = [], []
for l in open(src):
    m = re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=", l)
    if m and m.group(1) in drop:
        dropped.append(m.group(1)); continue
    kept.append(l if l.endswith("\n") else l + "\n")
text = "".join(kept) + "\n# ===== aiden-live-fp (paper fp alone, own wallet): written by research/live/fplive/make_env_fp.py =====\n" \
       + "".join(f"{k}={v}\n" for k, v in over.items())
fd = os.open(dst + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f: f.write(text)
os.chmod(dst + ".tmp", 0o600); os.replace(dst + ".tmp", dst)
print(f"wrote {dst}: kept {sum(1 for l in kept if re.match(r'[A-Z]', l))} key lines from .env, replaced/dropped {len(dropped)}, set {len(over)}")
