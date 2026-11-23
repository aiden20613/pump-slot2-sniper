#!/bin/bash
# Switch aiden-paper (PAPER ONLY: no keys, no transactions) to the 3-model build: base + template + shape.
#   * backs up models/ and target/release/aiden-paper to backup/switch-<time>/ and writes a rollback script there
#   * pm2 stop aiden-paper; new binary (target-next/release/aiden-paper) over target/release/aiden-paper;
#     models-next/ swapped into models/ (kept as is if models/ already holds a newer 3-model export from aiden-export)
#   * pm2 start aiden-paper; shows its log lines; prints the one-line rollback command
# Touches only aiden-paper's pm2 process and /root/aiden-bot. Run it by hand: bash /root/aiden-bot/switch_to_next.sh
set -euo pipefail
ROOT=/root/aiden-bot
NEW_BIN=$ROOT/target-next/release/aiden-paper
BIN=$ROOT/target/release/aiden-paper
NEXT=$ROOT/models-next
LIVE=$ROOT/models
PY=/root/skadoosh-pump/.venv/bin/python
cd "$ROOT"

die() { echo "switch_to_next: $*" >&2; exit 1; }
[ -x "$NEW_BIN" ] || die "no new binary at $NEW_BIN"
for f in meta.json base.txt template.txt shape.txt state.bin; do [ -s "$NEXT/$f" ] || die "missing $NEXT/$f"; done
"$PY" -c "import json,sys; m=json.load(open('$NEXT/meta.json'))['models']; sys.exit(0 if all(k in m and 'cutoff_q99' in m[k] for k in ('base','template','shape')) else 1)" \
  || die "$NEXT/meta.json lacks a model or cutoff_q99"
pm2 describe aiden-paper > /dev/null 2>&1 || die "pm2 has no aiden-paper process"

TS=$(date +%Y%m%d-%H%M%S)
BK=$ROOT/backup/switch-$TS
mkdir -p "$BK"
cp -a "$LIVE" "$BK/models"
cp -a "$BIN" "$BK/aiden-paper"
cat > "$BK/rollback.sh" <<EOF
#!/bin/bash
# Rollback of switch $TS: the previous binary and models/ back, aiden-paper restarted.
set -euo pipefail
pm2 stop aiden-paper
cp -a "$BK/aiden-paper" "$BIN.rollback" && mv -f "$BIN.rollback" "$BIN"
rm -rf "$LIVE.rolledback-$TS" && mv "$LIVE" "$LIVE.rolledback-$TS" && cp -a "$BK/models" "$LIVE"
pm2 start aiden-paper
sleep 20
pm2 logs aiden-paper --nostream --lines 30
EOF
chmod +x "$BK/rollback.sh"
echo "backup: $BK (models/ + binary + rollback.sh)"

# which models: models-next, unless the daily export already wrote a newer 3-model set into models/
KEEP_LIVE=$("$PY" - <<EOF
import json
live = json.load(open('$LIVE/meta.json')); nxt = json.load(open('$NEXT/meta.json'))
print(1 if 'shape' in live.get('models', {}) and live.get('last_day', '') >= nxt.get('last_day', '') else 0)
EOF
)

pm2 stop aiden-paper
cp -a "$NEW_BIN" "$BIN.next" && mv -f "$BIN.next" "$BIN"
if [ "$KEEP_LIVE" = 1 ]; then
  echo "models/ already holds a 3-model export at least as new as models-next/: kept"
else
  mv "$LIVE" "$ROOT/models.switch-old-$TS"
  mv "$NEXT" "$LIVE"
  rm -rf "$ROOT/models.switch-old-$TS"   # its copy is in $BK/models
  echo "models-next/ is now models/"
fi
pm2 start aiden-paper
echo "waiting 30 s for the warm state + catch-up..."
sleep 30
pm2 logs aiden-paper --nostream --lines 40
echo
echo "ROLLBACK: bash $BK/rollback.sh"
