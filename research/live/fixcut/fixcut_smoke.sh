#!/bin/bash
# Dry smoke of the F1FIX_FIXED_CUT build (F1FIX_MODEL=1 + F1FIX_FIXED_CUT=0.025) beside the live bot, touching nothing of it: target-fixcut/release/aiden-live with a scratch
# .env (mode 600) whose every path key points into scratch/fixcutsmoke, a throwaway solders keypair (700 dir, deleted after),
# LIVE_SEND=0, DRY_PROBES=0, public RPC (no Helius key: live's rate budget untouched); other settings as the live .env.
# Models are read (read-only) from models/ and models-live/. usage: fixcut_smoke.sh [seconds] [cut, default 0.025]
set -euo pipefail
SECS=${1:-660}
CUT=${2:-0.025}
S=/root/.hermes/cache/scratch/fixcutsmoke
rm -rf $S; mkdir -p $S/data $S/control; install -d -m 700 $S/secrets
cd /root/aiden-bot
PUB=$(/root/skadoosh-pump/.venv/bin/python - "$S/secrets/smoke-wallet.json" <<'EOF'
import json, os, sys
from solders.keypair import Keypair
k = Keypair()
p = sys.argv[1]
fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
os.write(fd, json.dumps(list(bytes(k))).encode()); os.close(fd)
print(k.pubkey())
EOF
)
E=$S/smoke.env
install -m 600 /dev/null $E
# every setting from the live .env except secrets, sending, RPC and paths (those are overridden below)
grep -E '^[A-Z_]+=' .env | grep -vE '^(HELIUS_API_KEY|LIVE_SEND|RPC_URL|SENDER_URL|DRY_PROBES|WALLET_KEY_FILE|WALLET_PUBKEY_EXPECTED|[A-Z_]*_FILE|[A-Z_]*_LOG|DATA_DIR|CONTROL_DIR|F1FIX_MODEL|F1FIX_FIXED_CUT)=' >> $E
cat >> $E <<EOF
LIVE_SEND=0
DRY_PROBES=0
RPC_URL=https://api.mainnet-beta.solana.com
WALLET_KEY_FILE=$S/secrets/smoke-wallet.json
WALLET_PUBKEY_EXPECTED=$PUB
DATA_DIR=$S/data
KILL_FILE=$S/data/KILL
PAUSE_FILE=$S/data/PAUSED
SESSION_FILE=$S/data/SESSION
RELOAD_FILE=$S/data/RELOAD
STATE_FILE=$S/data/state.json
POSITIONS_FILE=$S/data/positions.json
TRADES_LOG=$S/data/trades.jsonl
SIMS_LOG=$S/data/sims.jsonl
DECISIONS_LOG=$S/data/decisions.jsonl
ALERTS_LOG=$S/data/alerts.jsonl
ENGINE_STATUS_FILE=$S/data/engine.json
CONTROL_DIR=$S/control
CONTROL_LOG=$S/data/control.jsonl
F1FIX_MODEL=1
F1FIX_FIXED_CUT=$CUT
EOF
echo "smoke wallet $PUB; paths in $S"
grep -E '_FILE=|_LOG=|_DIR=' $E | grep -v "^MODELS_DIR=\|^F1_MODELS_DIR=\|^FRAMES_DIR=" | grep -v "$S" && { echo "a path is not in scratch: abort"; exit 1; } || true
target-fixcut/release/aiden-live --env $E fingerprint | tail -1 > $S/fingerprint_on.txt
set +e
systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=1500M nice -n 10 timeout $SECS target-fixcut/release/aiden-live --env $E > $S/smoke.log 2> $S/smoke.err &
PID=$!
peak=0
while kill -0 $PID 2>/dev/null; do
  sleep 20
  r=$(cat $S/data/engine.json 2>/dev/null | /root/skadoosh-pump/.venv/bin/python -c "import json,sys; print(json.load(sys.stdin).get('rss_mb',0))" 2>/dev/null || echo 0)
  [ "$r" -gt "$peak" ] 2>/dev/null && peak=$r
done
wait $PID
echo "exit $? ; peak rss_mb (engine.json) $peak" | tee $S/result.txt
rm -rf $S/secrets
echo "scratch key deleted: $(ls $S/secrets 2>&1 | head -1)"
