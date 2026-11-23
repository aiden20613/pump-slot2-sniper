#!/bin/bash
# Switch aiden-paper (PAPER ONLY: no keys, no wallet, no transactions) to 6 models: + 'fp' (the copy model's 60 inputs +
# the 21 operator-fingerprint group-form inputs of scratch/fp_extract.py + fp_tail.py; top 2%, weather pause), in the
# Rust engine, state.bin (v2 + fp extension section) and the nightly learner.
# Steps:
#   * checks: new binary, models-next/ (6 models: fp.txt, cutoff_q99, weather_theta, state.bin v2 WITH the fp section),
#     learner-next/daily.py, pipeline-next/ (states with the fp section + launch tables with the fp columns, made by
#     the new binary's cold replay), parity/fp/PASS
#   * backs up models/, the binary, ecosystem.config.js, learner/ and pipeline/ to backup/switch-fp-<time>/
#     (+ rollback.sh there)
#   * pm2 stop aiden-paper; installs target-next/release/aiden-paper, models-next/ as models/, learner-next/ into
#     learner/, pipeline-next/ as pipeline/
#   * ecosystem.config.js: only if ecosystem.config.js.fp exists and differs (it does not by default: aiden-export's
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
PNEXT=$ROOT/pipeline-next
PY=/root/skadoosh-pump/.venv/bin/python
cd "$ROOT"

die() { echo "switch_to_fp: $*" >&2; exit 1; }
has_ext() { "$PY" -c "import sys; d=open(sys.argv[1],'rb').read(); sys.exit(0 if d[:8]==b'AIDST002' and b'END2FPGF0001' in d[-(64<<20):] and d.endswith(b'END3') else 1)" "$1"; }
[ -x "$NEW_BIN" ] || die "no new binary at $NEW_BIN"
for f in meta.json base.txt template.txt shape.txt copy.txt fp.txt ens_1.txt ens_2.txt ens_3.txt ens_4.txt ens_5.txt state.bin; do
  [ -s "$NEXT/$f" ] || die "missing $NEXT/$f"
done
has_ext "$NEXT/state.bin" || die "$NEXT/state.bin is not a v2 state with the fp section"
"$PY" -c "import json,sys; m=json.load(open('$NEXT/meta.json')); ms=m['models']; sys.exit(0 if all(k in ms and 'cutoff_q99' in ms[k] for k in ('base','template','shape','copy','ens','fp')) and len(ms['fp']['features'])==81 and 'weather_theta' in m else 1)" \
  || die "$NEXT/meta.json lacks a model, fp's 81 inputs, cutoff_q99 or weather_theta"
[ -f "$ROOT/parity/fp/PASS" ] || die "parity/fp/PASS missing: run the parity checks first"
[ -s "$ROOT/learner-next/daily.py" ] && [ -s "$ROOT/learner-next/daily.sh" ] || die "learner-next/ missing"
LASTST=$(ls "$PNEXT"/states/state-*.bin 2>/dev/null | sort | tail -1)
[ -n "$LASTST" ] && has_ext "$LASTST" || die "$PNEXT/states: no state with the fp section"
"$PY" -c "import pyarrow.parquet as pq,glob,sys; fs=sorted(glob.glob('$PNEXT/launches/*.parquet')); sys.exit(0 if fs and all('k_lay_known6h' in pq.read_schema(f).names for f in fs) else 1)" \
  || die "$PNEXT/launches: tables without the fp columns"
pm2 describe aiden-paper > /dev/null 2>&1 || die "pm2 has no aiden-paper process"
if pgrep -f "learner/daily.py" > /dev/null; then die "the nightly learner (aiden-export) is running: switch after it finishes"; fi

TS=$(date +%Y%m%d-%H%M%S)
BK=$ROOT/backup/switch-fp-$TS
mkdir -p "$BK"
cp -a "$LIVE" "$BK/models"
cp -a "$BIN" "$BK/aiden-paper"
cp -a "$ROOT/ecosystem.config.js" "$BK/ecosystem.config.js"
cp -a "$ROOT/learner" "$BK/learner"
cp -a "$ROOT/pipeline" "$BK/pipeline"
ECO_CHANGED=0
if [ -f "$ROOT/ecosystem.config.js.fp" ] && ! cmp -s "$ROOT/ecosystem.config.js.fp" "$ROOT/ecosystem.config.js"; then ECO_CHANGED=1; fi
cat > "$BK/rollback.sh" <<EOF
#!/bin/bash
# Rollback of switch-fp $TS: the previous binary, models/ (5 models), learner/, pipeline/ and ecosystem.config.js back;
# aiden-paper restarted (aiden-export re-created only if the switch changed its definition: $ECO_CHANGED).
# (The previous binary also reads states written by the fp binary: it stops at their v2 part.)
set -euo pipefail
if pgrep -f "learner/daily.py" > /dev/null; then echo "the nightly learner is running: wait for it" >&2; exit 1; fi
pm2 stop aiden-paper || true
cp -a "$BK/aiden-paper" "$BIN.rollback" && mv -f "$BIN.rollback" "$BIN"
rm -rf "$LIVE.rolledback-$TS" && mv "$LIVE" "$LIVE.rolledback-$TS" && cp -a "$BK/models" "$LIVE"
rm -rf "$ROOT/learner.rolledback-$TS" && mv "$ROOT/learner" "$ROOT/learner.rolledback-$TS" && cp -a "$BK/learner" "$ROOT/learner"
rm -rf "$ROOT/pipeline.rolledback-$TS" && mv "$ROOT/pipeline" "$ROOT/pipeline.rolledback-$TS" && cp -a "$BK/pipeline" "$ROOT/pipeline"
cp -a "$BK/ecosystem.config.js" "$ROOT/ecosystem.config.js"
if [ "$ECO_CHANGED" = 1 ]; then pm2 delete aiden-export || true; pm2 start "$ROOT/ecosystem.config.js" --only aiden-export; fi
pm2 start aiden-paper
pm2 save
sleep 30
pm2 logs aiden-paper --nostream --lines 30
EOF
chmod +x "$BK/rollback.sh"
echo "backup: $BK (models/, binary, ecosystem.config.js, learner/, pipeline/, rollback.sh)"

N0=$(grep -c 'live on' "$ROOT/logs/aiden-paper.err.log" 2>/dev/null || true)
pm2 stop aiden-paper
cp -a "$NEW_BIN" "$BIN.next" && mv -f "$BIN.next" "$BIN"
rm -rf "$LIVE.new" && cp -a "$NEXT" "$LIVE.new"
mv "$LIVE" "$ROOT/models.switch-old-$TS" && mv "$LIVE.new" "$LIVE" && rm -rf "$ROOT/models.switch-old-$TS"   # copy in $BK/models
echo "models-next/ installed as models/ ($(grep -o '"last_day": "[^"]*"' $LIVE/meta.json), models: $("$PY" -c "import json; print(' '.join(json.load(open('$LIVE/meta.json'))['models']))"))"
for f in daily.py daily.sh; do cp -a "$ROOT/learner-next/$f" "$ROOT/learner/$f.new" && mv -f "$ROOT/learner/$f.new" "$ROOT/learner/$f"; done
echo "learner-next/daily.py, daily.sh installed into learner/"
rm -rf "$ROOT/pipeline.new" && cp -a "$PNEXT" "$ROOT/pipeline.new"
mv "$ROOT/pipeline" "$ROOT/pipeline.switch-old-$TS" && mv "$ROOT/pipeline.new" "$ROOT/pipeline" && rm -rf "$ROOT/pipeline.switch-old-$TS"   # copy in $BK/pipeline
echo "pipeline-next/ installed as pipeline/ (states with the fp section, launch tables with the fp columns)"
if [ "$ECO_CHANGED" = 1 ]; then
  cp -a "$ROOT/ecosystem.config.js.fp" "$ROOT/ecosystem.config.js"
  pm2 delete aiden-export || true
  pm2 start "$ROOT/ecosystem.config.js" --only aiden-export
else
  echo "ecosystem.config.js unchanged: aiden-export not restarted (it runs learner/daily.sh, now the fp learner)"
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
