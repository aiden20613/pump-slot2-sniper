#!/bin/bash
# Switch aiden-paper (PAPER ONLY: no keys, no wallet, no transactions) to v2:
#   pump-feed pipeline state (state.bin v2), 4 models (base, template, shape, copy), weather pause, daily learner
#   learner/daily.sh at 00:40 UTC (18:40 CST) instead of the skadoosh-based learner/export.py.
# Steps:
#   * checks: new binary, models-next/ (4 models with cutoff_q99, weather_theta, state.bin v2), parity/v2/PASS
#   * backs up models/, the binary, ecosystem.config.js and learner/ to backup/switch-v2-<time>/ (+ rollback.sh there)
#   * pm2 stop aiden-paper; installs target-next/release/aiden-paper and models-next/ (with state.bin v2) into models/
#   * ecosystem.config.js <- ecosystem.config.js.v2 (aiden-export = learner/daily.sh, cron 40 18 * * * server time,
#     CPUQuota=400% MemoryMax=8G nice 19); pm2 delete aiden-export && pm2 start ecosystem.config.js --only aiden-export
#   * pm2 start aiden-paper; pm2 save; waits for the catch-up; shows the logs; prints the rollback command
# Touches only the aiden-paper / aiden-export pm2 apps and /root/aiden-bot.
set -euo pipefail
ROOT=/root/aiden-bot
NEW_BIN=$ROOT/target-next/release/aiden-paper
BIN=$ROOT/target/release/aiden-paper
NEXT=$ROOT/models-next
LIVE=$ROOT/models
PY=/root/skadoosh-pump/.venv/bin/python
cd "$ROOT"

die() { echo "switch_to_v2: $*" >&2; exit 1; }
[ -x "$NEW_BIN" ] || die "no new binary at $NEW_BIN"
for f in meta.json base.txt template.txt shape.txt copy.txt state.bin; do [ -s "$NEXT/$f" ] || die "missing $NEXT/$f"; done
[ "$(head -c 8 "$NEXT/state.bin")" = "AIDST002" ] || die "$NEXT/state.bin is not a v2 state"
"$PY" -c "import json,sys; m=json.load(open('$NEXT/meta.json')); ms=m['models']; sys.exit(0 if all(k in ms and 'cutoff_q99' in ms[k] for k in ('base','template','shape','copy')) and 'weather_theta' in m else 1)" \
  || die "$NEXT/meta.json lacks a model, cutoff_q99 or weather_theta"
[ -f "$ROOT/parity/v2/PASS" ] || die "parity/v2/PASS missing: run the parity checks first"
[ -f "$ROOT/ecosystem.config.js.v2" ] || die "ecosystem.config.js.v2 missing"
pm2 describe aiden-paper > /dev/null 2>&1 || die "pm2 has no aiden-paper process"

TS=$(date +%Y%m%d-%H%M%S)
BK=$ROOT/backup/switch-v2-$TS
mkdir -p "$BK"
cp -a "$LIVE" "$BK/models"
cp -a "$BIN" "$BK/aiden-paper"
cp -a "$ROOT/ecosystem.config.js" "$BK/ecosystem.config.js"
cp -a "$ROOT/learner" "$BK/learner"
cat > "$BK/rollback.sh" <<EOF
#!/bin/bash
# Rollback of switch $TS: the previous binary, models/, ecosystem.config.js and learner/ back; aiden-paper restarted.
# The v2 aiden-export (learner/daily.sh) is deleted. The old aiden-export (skadoosh-based export.py) was stopped before
# the switch and is NOT restarted (to run it again: pm2 start $ROOT/ecosystem.config.js --only aiden-export).
set -euo pipefail
pm2 stop aiden-paper || true
pm2 delete aiden-export || true
cp -a "$BK/aiden-paper" "$BIN.rollback" && mv -f "$BIN.rollback" "$BIN"
rm -rf "$LIVE.rolledback-$TS" && mv "$LIVE" "$LIVE.rolledback-$TS" && cp -a "$BK/models" "$LIVE"
cp -a "$BK/ecosystem.config.js" "$ROOT/ecosystem.config.js"
rm -rf "$ROOT/learner.rolledback-$TS" && mv "$ROOT/learner" "$ROOT/learner.rolledback-$TS" && cp -a "$BK/learner" "$ROOT/learner"
pm2 start aiden-paper
pm2 save
sleep 30
pm2 logs aiden-paper --nostream --lines 30
EOF
chmod +x "$BK/rollback.sh"
echo "backup: $BK (models/, binary, ecosystem.config.js, learner/, rollback.sh)"

N0=$(grep -c 'live on' "$ROOT/logs/aiden-paper.err.log" 2>/dev/null || true)
pm2 stop aiden-paper
cp -a "$NEW_BIN" "$BIN.next" && mv -f "$BIN.next" "$BIN"
rm -rf "$LIVE.new" && cp -a "$NEXT" "$LIVE.new"
mv "$LIVE" "$ROOT/models.switch-old-$TS" && mv "$LIVE.new" "$LIVE" && rm -rf "$ROOT/models.switch-old-$TS"   # copy in $BK/models
echo "models-next/ installed as models/ ($(grep -o '"last_day": "[^"]*"' $LIVE/meta.json))"
cp -a "$ROOT/ecosystem.config.js.v2" "$ROOT/ecosystem.config.js"
pm2 delete aiden-export || true
pm2 start "$ROOT/ecosystem.config.js" --only aiden-export
pm2 start aiden-paper
pm2 save
echo "waiting for the warm state + catch-up..."
for i in $(seq 1 60); do
  sleep 5
  N=$(grep -c 'live on' "$ROOT/logs/aiden-paper.err.log" 2>/dev/null || true)
  if [ "${N:-0}" -gt "${N0:-0}" ]; then echo "live after ~$((i * 5)) s"; break; fi
done
pm2 logs aiden-paper --nostream --lines 25
pm2 logs aiden-export --nostream --lines 10
echo
echo "ROLLBACK: bash $BK/rollback.sh"
