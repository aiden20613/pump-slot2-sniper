#!/bin/bash
# livectl-whale.sh: Aiden's hand controls for aiden-live-whale (the whale-ride rule dev N1 M60, V1F wallet,
# /root/aiden-bot/.env.whale, data-live-whale/; research/live/WHALE_DEPLOY.md). Same commands and start phrase flow as
# livectl.sh (aiden-live), on the other bot's files only. Root only. Talks to the running engine through
# files only (the session / PAUSED / KILL / RELOAD files and the root-only CONTROL_DIR), never a network port. Every
# manual action is logged with a timestamp to CONTROL_LOG. Never prints secrets (HELIUS_API_KEY shows as set/unset;
# the wallet's secret key is never read here).
#
#   livectl-whale.sh status                 mode, wallet + balance, open positions (entry, now, P&L, age), today / session P&L,
#                                     pause / breaker / kill state, last errors
#   livectl-whale.sh start                  start a LIVE session (type the phrase); refused if LIVE_SEND=0 or the wallet is unfunded
#   livectl-whale.sh stop                   end the session: no new buys; open positions keep selling at their exits
#   livectl-whale.sh pause [reason]         pause buys (sales continue)          livectl.sh resume   resume buys
#   livectl-whale.sh kill                   KILL file: no new buys at once (sales continue)   livectl.sh unkill   remove it
#   livectl-whale.sh sell <mint> [--any-price]   sell one position now (configured slippage; --any-price: min 0 SOL)
#   livectl-whale.sh sell-all [--any-price]      sell every open position now
#   livectl-whale.sh config                 the effective non-secret settings (.env.whale)
#   livectl-whale.sh reload                 re-read .env.whale (applies once nothing is held)
#   livectl-whale.sh logs [N]               the last N log lines (default 50)
#   (report: not available here; live_report.py reads aiden-live's data-live/)
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "livectl.sh: root only"; exit 1; }
ROOT=/root/aiden-bot
BIN=$ROOT/target-whale/release/aiden-live
ENVF=${LIVECTL_WHALE_ENV:-$ROOT/.env.whale}   # (LIVECTL_WHALE_ENV: a smoke-test env only)
CONF=$("$BIN" --env "$ENVF" config 2>&1) || { echo "aiden-live config refused: $CONF"; exit 1; }
get() { printf '%s\n' "$CONF" | grep -E "^$1=" | head -1 | cut -d= -f2-; }
DATA=$(get DATA_DIR); KILL=$(get KILL_FILE); PAUSE=$(get PAUSE_FILE); SESSION=$(get SESSION_FILE)
RELOAD=$(get RELOAD_FILE); STATE=$(get STATE_FILE); CDIR=$(get CONTROL_DIR); CLOG=$(get CONTROL_LOG)
umask 077
mkdir -p "$CDIR"; chmod 700 "$CDIR"

note() {  # timestamped manual-action log
  python3 - "$CLOG" "$1" "$2" <<'PY'
import json, sys, time
path, action, detail = sys.argv[1:4]
with open(path, "a") as f:
    f.write(json.dumps({"at": time.time(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "by": "livectl-whale.sh",
                        "action": action, "detail": detail}) + "\n")
PY
  echo "$(date -u +%FT%TZ) $1: $2"
}

request() {  # a sell request to the engine (root-only directory), then wait for its outcome in CONTROL_LOG
  local action=$1 mint=$2 any=$3
  local n; n=$(wc -l < "$CLOG" 2>/dev/null || echo 0)
  local f="$CDIR/$(date +%s%N)-$action.json"
  python3 - "$f" "$action" "$mint" "$any" <<'PY'
import json, sys, time, os
f, action, mint, anyp = sys.argv[1:5]
tmp = f + ".tmp"
with open(tmp, "w") as o:
    json.dump({"action": action, "mint": mint or None, "any_price": anyp == "1", "at": time.time(), "by": "livectl-whale.sh"}, o)
os.rename(tmp, f)
PY
  note "$action" "mint=${mint:-all} any_price=$any (request sent)"
  for _ in $(seq 1 20); do
    sleep 0.5
    if [ ! -e "$f" ]; then
      tail -n +"$((n + 1))" "$CLOG" | python3 -c "
import json,sys
for l in sys.stdin:
    r=json.loads(l)
    if r.get('by')=='engine': print('engine:', r['outcome'])"
      return 0
    fi
  done
  echo "the engine hasn't taken the request yet (is aiden-live running? pm2 status aiden-live-whale)"
}

cmd=${1:-status}; shift || true
case "$cmd" in
  status)
    python3 - "$STATE" "$KILL" "$PAUSE" "$SESSION" <<'PY'
import json, os, sys, time
state, kill, pause, session = sys.argv[1:5]
try:
    s = json.load(open(state))
except Exception as e:
    print(f"no state ({e}): is aiden-live running? pm2 status aiden-live-whale"); sys.exit(1)
age = time.time() - s["updated"]
print(f"mode: {s['mode']}   (state {age:.0f} s old{'  STALE: engine down?' if age > 10 else ''})")
if s.get("not_armed_because"):
    print("  not live because: " + "; ".join(s["not_armed_because"]))
bal = s.get("balance_sol")
print(f"wallet: {s['wallet']}   balance: {'unknown' if bal is None else f'{bal:.4f} SOL'}")
st = s["settings"]
print(f"rule: {st['model']} {st['rule']} size {st['size_sol']} SOL{(' x ' + st.get('size_tier_mult', '0.5,1,1,1,2') + ' by score margin (edges ' + st.get('size_tier_edges', '0.0065,0.0155,0.0292,0.0549') + ')') if st.get('size_mode') == 'tiers' else ''}, exits +{(st['take_profit']-1)*100:.0f}% / -{(1-st['stop_loss'])*100:.0f}% / {st['time_limit_s']:.0f} s; fingerprint {s['fingerprint']}")
f1 = s.get("f1")
if st["model"] == "f1":
    print(f"F1 model: {'model day ' + str(f1.get('model_day')) + ' (trading day ' + str(f1.get('trading_day')) + '), cutoff q98 ' + format(f1.get('cutoff_q98'), '.6f') + ', ' + str(f1.get('inputs')) + ' inputs, ' + str(f1.get('fast_launches_followed')) + ' launches in the fast-input history' if f1 and f1.get('loaded') else 'NOT LOADED (no buys): ' + str((f1 or {}).get('dir'))}")
wh = s.get("whale")
if st["model"] == "whale":
    print(f"whale rule: {(wh or {}).get('rule', 'n/a')}")
    if wh:
        print(f"whale index: {wh.get('launches_indexed')} launches in the last ~66 min, since start {wh.get('decided')} launches decided, "
              f"{wh.get('whales_seen')} whales seen, {wh.get('buy_signals')} buy signals; flat {st['size_sol']} SOL, max {st['max_open_positions']} open")
    wl = s.get("whale_link")
    if wl and wl.get("on"):
        if wl.get("loaded"):
            print(f"whale link (c2): ON, cluster file {wl['age_s']/60:.1f} min old (max {wl['max_age_min']}), {wl['whales']} whales, "
                  f"{wl['wallets']} cluster wallets; signals {wl['signals']}: link ok {wl['link_ok']}, no link {wl['link_fail']}, blocked {wl['blocked_n']}")
        else:
            print(f"whale link (c2): ON, NO cluster file loaded ({wl.get('file')})")
        if wl.get("blocked"):
            print(f"  NO BUYS: {wl['blocked']}  (pm2 logs aiden-whale-links)")
    elif wl:
        print("whale link (c2): off (WHALE_LINK=0, the plain whale rule)")
if st["model"] not in ("f1", "whale"):
    cut = s.get("cutoff")
    print(f"{st['model']} model (paper models/, hot-reloaded nightly): model day {s.get('model_day') or 'n/a'}, buy line {st['rule']} "
          f"{'n/a' if cut is None else format(cut, '.6f')} (models/meta.json), flat {st['size_sol']} SOL, max {st['max_open_positions']} open")
fx = s.get("f1fix_model")
if st["model"] == "f1" and fx is not None:
    # the V1F (F1FIX) buy line: fixed (F1FIX_FIXED_CUT) or the model's dynamic cutoff; older binaries have no line_text
    lt = fx.get("line_text") or (f"dynamic {st['rule']} {fx.get('cutoff'):.4f}" if fx.get("cutoff") is not None else "n/a")
    print(f"V1F line: {lt}" + ("" if fx.get("on") else " (F1FIX_MODEL=0: logged only)")
          + (f", model day {fx.get('model_day')}" if fx.get("loaded") else ", V1F model NOT LOADED" + (" (no buys)" if fx.get("on") else "")))
fm = s.get("fac_model")
if st["model"] == "f1" and fm is not None:
    print(f"factory model: {'ON' if fm.get('on') else 'OFF (P logged only)'}, threshold {fm.get('threshold')}, "
          + (f"model day {fm.get('model_day')} (trading day {fm.get('trading_day')}), vetoed {fm.get('vetoed', 0)}" if fm.get('loaded')
             else 'NOT LOADED' + (' (FAC_MODEL=1: no buys)' if fm.get('on') else '')))
sf = s.get("stack_fp")
if st["model"] == "f1" and sf is not None:
    print(f"stack fp: {'ON' if sf.get('on') else 'OFF (logged only)'}, 2nd buy {sf.get('size_sol')} SOL when fp also picks an F1 buy; since start: "
          f"{sf.get('second_buys', 0)} 2nd buys of {sf.get('f1_buys', 0)} F1 buys (fp agreed {sf.get('fp_agreed', 0)}, skipped by the risk gate "
          f"{sf.get('skipped', 0)}, fp missing {sf.get('fp_missing', 0)}), open 2nd buys {sf.get('open_legs2', 0)}")
print(f"session: {'ON since ' + time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(s['session']['started'])) if s.get('session') else 'none (' + s.get('session_error', '') + ')'}")
print(f"buys paused: {s.get('paused') or 'no'}   KILL: {'YES' if s.get('kill') else 'no'}   breaker: session loss live {s['session_net_live']:+.4f} / max -{st['max_session_loss_sol']} SOL"
      + (f"   dry breaker: {s['dry_paused']}" if s.get("dry_paused") else ""))
w = s.get("weather") or {}
c30 = w.get("crash30")
print(f"weather pause: {'ON' if w.get('pause_on') else 'OFF (WEATHER_PAUSE=0: deviation from the backtest)'}, theta {w.get('theta')} ({w.get('theta_from')}), "
      f"crash30 now {'n/a' if c30 is None else f'{c30:.4f}'} over {w.get('n', 0)} launches -> {'PAUSED (no buys)' if w.get('paused_now') else 'not paused'}")
rm = s.get("rug_memory")
if rm is not None:
    if rm.get("min"):
        last = (rm.get("recent") or [None])[0]
        print(f"rug memory: {rm['min']} min, {rm.get('names_blocked_now', 0)} names/symbols blocked now ({rm.get('rugs_in_window', 0)} rugs in the window; "
              f"{rm.get('skipped', 0)} buys skipped since start)" + (f"; last rug {last['name'][:20]} {last['ago_s']:.0f} s ago" if last else ""))
    else:
        print(f"rug memory: OFF (RUG_MEMORY_MIN=0; {rm.get('rugs_seen', 0)} rugs seen since start, none blocks a buy)")
for k, lab in (("today_live", "today live"), ("today_dry", "today dry run"), ("live", "all live"), ("dry", "all dry run")):
    v = s.get(k) or {}
    print(f"{lab:14} {v.get('trades', 0):4} trades, {v.get('wins', 0):3} wins, net {v.get('net_sol', 0):+.4f} SOL")
op = s.get("open") or []
print(f"open positions: {len(op)}")
for p in op:
    tag = "PROBE" if p.get("probe") else ("dry" if p.get("dry") else "LIVE")
    mv = p.get("move"); pnl = p.get("pnl_if_sold_now_sol")
    if p.get("leg"): tag += f" leg {p['leg']}"
    print(f"  [{tag}] {p['mint']} {(p.get('name') or '')[:20]:20} {p['state']:8} entry {p.get('entry_price') or 0:.3e} now {p.get('now_price') or 0:.3e} "
          f"move {'' if mv is None else f'{mv*100:+.1f}%':>7} P&L-now {'' if pnl is None else f'{pnl:+.4f}':>8} age {p.get('age_s', 0)} s"
          + (f" selling ({p['sale_reason']}, {p['sell_attempts']} tries)" if p.get("sale_reason") else "")
          + (f" last error: {p['last_error'][:60]}" if p.get("last_error") else ""))
lat = s["latency_us"]["decision_line_to_signed"]
print(f"decisions {s['stats']['decisions']}, wanted {s['stats']['wanted']}, buys built {s['stats']['buys_built']}, sales built {s['stats']['sales_built']}; "
      f"decision->signed p50 {lat['p50']} µs p99 {lat['p99']} µs")
print(f"simulations: {s['stats']['sim_verdicts']}  layout errors: {s['stats']['layout_errors']}  alerts: {s['stats']['alerts']}")
errs = s.get("errors") or []
if errs:
    print("last errors:")
    for e in errs[-5:]:
        print("  " + time.strftime("%H:%M:%S", time.localtime(e["at"])) + " " + e["msg"][:160])
PY
    ;;
  start)
    LIVE_SEND=$(get LIVE_SEND)
    if [ "$LIVE_SEND" != "1" ]; then
      note start "refused: LIVE_SEND=0 in .env.whale"
      echo "Refused: LIVE_SEND=0 in /root/aiden-bot/.env.whale (set LIVE_SEND=1, then pm2 restart aiden-live-whale)."; exit 1
    fi
    BAL=$(python3 -c "import json;b=json.load(open('$STATE')).get('balance_sol');print(b if b is not None else 0)")
    if python3 -c "import sys;sys.exit(0 if float('$BAL') > 0 else 1)"; then :; else
      note start "refused: wallet unfunded (balance $BAL SOL)"
      echo "Refused: the wallet $(get WALLET_PUBKEY_EXPECTED) is unfunded (balance $BAL SOL)."; exit 1
    fi
    mapfile -t L < <("$BIN" --env "$ENVF" fingerprint)
    PHRASE="${L[0]}"; FP="${L[1]}"
    echo "Balance $BAL SOL. Settings fingerprint $FP:"; printf '%s\n' "$CONF" | grep -vE '_FILE=|_LOG=|_DIR=|FEED_SOCKET|^\(' 
    echo; echo "This session can lose real SOL. To start it, type exactly:  $PHRASE"
    read -r -p "> " TYPED
    if [ "$TYPED" != "$PHRASE" ]; then note start "refused: phrase mistyped"; echo "Not the phrase: no session."; exit 1; fi
    read -r -p "Session length in hours (empty: no end): " HOURS
    { echo "$PHRASE"; echo "$FP"; [ -n "$HOURS" ] && echo "hours=$HOURS"; } > "$SESSION.tmp"
    mv "$SESSION.tmp" "$SESSION"
    note start "session started (fingerprint $FP${HOURS:+, $HOURS h})"
    ;;
  stop)
    rm -f "$SESSION"; note stop "session ended: no new buys; open positions keep selling at their exits" ;;
  pause)
    echo "paused by hand $(date -u +%FT%TZ)${1:+: $*}" > "$PAUSE"; note pause "buys paused${1:+: $*} (sales continue)" ;;
  resume)
    rm -f "$PAUSE"; note resume "buys resumed (PAUSED file removed)" ;;
  kill)
    date -u +%FT%TZ > "$KILL"; note kill "KILL file written: no new buys (sales continue)" ;;
  unkill)
    rm -f "$KILL"; note unkill "KILL file removed" ;;
  sell)
    MINT=${1:-}; [ -n "$MINT" ] || { echo "usage: livectl.sh sell <mint> [--any-price]"; exit 1; }
    ANY=0; [ "${2:-}" = "--any-price" ] && ANY=1
    request sell "$MINT" "$ANY" ;;
  sell-all)
    ANY=0; [ "${1:-}" = "--any-price" ] && ANY=1
    request sell_all "" "$ANY" ;;
  config)
    printf '%s\n' "$CONF" ;;
  reload)
    touch "$RELOAD"; note reload "RELOAD requested (applies once nothing is held)" ;;
  logs)
    tail -n "${1:-50}" $ROOT/logs/aiden-live-whale.log ;;
  report)
    echo "report: not available for aiden-live-whale (live_report.py reads data-live/); see $ROOT/data-live-whale/trades.jsonl"; exit 1 ;;
  *)
    sed -n '2,20p' "$0"; exit 1 ;;
esac
