#!/bin/bash
# Switch aiden-paper (PAPER ONLY: no keys, no wallet, no transactions) to 5 models: + 'ens' (copy A+B1: copy's 60
# inputs, mean of 5 LightGBM seeds trained on busy launches only, top 1% only), in the Rust engine and the nightly
# learner.
# Steps:
#   * checks: new binary, models-next/ (5 models, ens_1..5.txt, cutoff_q99, weather_theta, state.bin v2),
#     learner-next/daily.py, parity/ens/PASS
#   * backs up models/, the binary, ecosystem.config.js and learner/ to backup/switch-ens-<time>/ (+ rollback.sh there)
#   * pm2 stop aiden-paper; installs target-next/release/aiden-paper, models-next/ as models/, learner-next/ into learner/
#   * ecosystem.config.js: only if ecosystem.config.js.ens exists and differs (it does not by default: aiden-export's
#     definition is unchanged), installs it and re-creates aiden-export
#     (pm2 delete aiden-export && pm2 start ecosystem.config.js --only aiden-export)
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

die() { echo "switch_to_ens: $*" >&2; exit 1; }
[ -x "$NEW_BIN" ] || die "no new binary at $NEW_BIN"
for f in meta.json base.txt template.txt shape.txt copy.txt ens_1.txt ens_2.txt ens_3.txt ens_4.txt ens_5.txt state.bin; do
  [ -s "$NEXT/$f" ] || die "missing $NEXT/$f"
done
[ "$(head -c 8 "$NEXT/state.bin")" = "AIDST002" ] || die "$NEXT/state.bin is not a v2 state"
"$PY" -c "import json,sys; m=json.load(open('$NEXT/meta.json')); ms=m['models']; e=ms.get('ens',{}); sys.exit(0 if all(k in ms and 'cutoff_q99' in ms[k] for k in ('base','template','shape','copy','ens')) and 'weather_theta' in m and len(e.get('files',[]))==5 and e['cutoff']==e['cutoff_q99'] else 1)" \
  || die "$NEXT/meta.json lacks a model, ens files, cutoff_q99 or weather_theta"
[ -f "$ROOT/parity/ens/PASS" ] || die "parity/ens/PASS missing: run the parity checks first"
[ -s "$ROOT/learner-next/daily.py" ] && [ -s "$ROOT/learner-next/daily.sh" ] || die "learner-next/ missing"
pm2 describe aiden-paper > /dev/null 2>&1 || die "pm2 has no aiden-paper process"

TS=$(date +%Y%m%d-%H%M%S)
BK=$ROOT/backup/switch-ens-$TS
mkdir -p "$BK"
cp -a "$LIVE" "$BK/models"
cp -a "$BIN" "$BK/aiden-paper"
cp -a "$ROOT/ecosystem.config.js" "$BK/ecosystem.config.js"
cp -a "$ROOT/learner" "$BK/learner"
ECO_CHANGED=0
if [ -f "$ROOT/ecosystem.config.js.ens" ] && ! cmp -s "$ROOT/ecosystem.config.js.ens" "$ROOT/ecosystem.config.js"; then ECO_CHANGED=1; fi
cat > "$BK/rollback.sh" <<EOF
#!/bin/bash
# Rollback of switch-ens $TS: the previous binary, models/ (4 models), learner/ and ecosystem.config.js back;
# aiden-paper restarted (aiden-export re-created only if the switch changed its definition: $ECO_CHANGED).
set -euo pipefail
pm2 stop aiden-paper || true
cp -a "$BK/aiden-paper" "$BIN.rollback" && mv -f "$BIN.rollback" "$BIN"
rm -rf "$LIVE.rolledback-$TS" && mv "$LIVE" "$LIVE.rolledback-$TS" && cp -a "$BK/models" "$LIVE"
rm -rf "$ROOT/learner.rolledback-$TS" && mv "$ROOT/learner" "$ROOT/learner.rolledback-$TS" && cp -a "$BK/learner" "$ROOT/learner"
cp -a "$BK/ecosystem.config.js" "$ROOT/ecosystem.config.js"
if [ "$ECO_CHANGED" = 1 ]; then pm2 delete aiden-export || true; pm2 start "$ROOT/ecosystem.config.js" --only aiden-export; fi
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
echo "models-next/ installed as models/ ($(grep -o '"last_day": "[^"]*"' $LIVE/meta.json), models: $("$PY" -c "import json; print(' '.join(json.load(open('$LIVE/meta.json'))['models']))"))"
for f in daily.py daily.sh; do cp -a "$ROOT/learner-next/$f" "$ROOT/learner/$f.new" && mv -f "$ROOT/learner/$f.new" "$ROOT/learner/$f"; done
echo "learner-next/daily.py, daily.sh installed into learner/"
if [ "$ECO_CHANGED" = 1 ]; then
  cp -a "$ROOT/ecosystem.config.js.ens" "$ROOT/ecosystem.config.js"
  pm2 delete aiden-export || true
  pm2 start "$ROOT/ecosystem.config.js" --only aiden-export
else
  echo "ecosystem.config.js unchanged: aiden-export not restarted (it runs learner/daily.sh, now the ens learner)"
fi
pm2 start aiden-paper
pm2 save
echo "waiting for the warm state + catch-up..."
for i in $(seq 1 60); do
  sleep 5
  N=$(grep -c 'live on' "$ROOT/logs/aiden-paper.err.log" 2>/dev/null || true)
  if [ "${N:-0}" -gt "${N0:-0}" ]; then echo "live after ~$((i * 5)) s"; break; fi
done
pm2 logs aiden-paper --nostream --lines 25
echo
echo "ROLLBACK: bash $BK/rollback.sh"
