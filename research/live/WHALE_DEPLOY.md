# aiden-live-whale: the whale-ride rule 'dev N1 M60' live (PREPARED, DRY RUN, NOT STARTED)

Backtest: research/whale/analyze.py `signals('dev4', 1, 60)` + `run()` (30 Nov - 4 Dec, summary.txt: 1,798 buys,
+5.87 SOL at 0.05, max DD 0.98).

## What was built
- `src/live/whale.rs` (new): the rule + bounded launch/whale index (launches older than 60 min + 180 s + 2 min pruned).
  - key = dev4 = the engine's dev_sol (creator buys in slots 0-1, = the launch table's dev_sol) as rint(x*1e4); 0/NaN never match.
  - WHALE on launch j = buy >= 15 SOL, user != j's creator, slot > j's decision slot, event time - t0 in [0, 180] s; first by slot.
  - buy launch i iff >= 1 earlier same-key launch with t0 >= t0_i - 3600 has a whale with time <= t0_i.
- `LIVE_MODEL=whale` (cfg.rs): new keys WHALE_MIN_SOL=15, WHALE_WINDOW_S=180, WHALE_MEMORY_MIN=60, WHALE_MIN_COPIES=1
  (defaults = backtest; not serialized at defaults -> aiden-live 7abdf5eeefbcbe99 and aiden-live-fp 7ef5697d81714be5
  fingerprints unchanged). Needs WEATHER_PAUSE=0 (refused otherwise). RELOAD refuses switching to/from whale (restart).
- trader.rs: on each engine decision the whale rule decides (score 1/0, cut 1) -> existing risk gate -> existing buy,
  hedge, exits, sales. decisions.jsonl rows of buys carry `whale` {dev4, by, by_t0, w_ets, w_sol, w_user, prev};
  log lines `WHALE on <coin>`; state.json `whale` block; `livectl-whale.sh status` shows it.
- main.rs: whale mode starts a FRESH engine (no warm state; the rule needs only each launch's own decision slot and
  dev_sol, which are exact for launches created after the start) and catches up from the recordings 60 min + 180 s +
  5 min back; catch-up decisions only fill the whale index (never trade). New `aiden-live whale-replay` (parity tool).
- Binary: target-whale/release/aiden-live (target-live / target-fplive untouched; engine modules untouched).
- `.env.whale` (600 root, research/live/whale/make_env_whale.py: .env minus wallet/path/rule keys + the whale rule),
  `livectl-whale.sh`, ecosystem entry `aiden-live-whale` (not started), data-live-whale/, logs/aiden-live-whale.log.
  Fingerprint af7a86b20cadd139; phrase `I ACCEPT REAL LOSSES ON 66ESxhQP` (V1F wallet 66ESxhQPHHUcZzKa29SYvCL7ta5ku5QKXRkdXf8cuo4d).

## Settings vs backtest
```
setting                 bot (.env.whale)           backtest                 same?
rule                    dev N1 M60                 dev N1 M60               yes (parity 100%)
whale                   >=15 SOL, not creator,     same                     yes
                        after slot-2 slot, <=180 s
entry                   slot 2, live buy           slot-2 price             as every live bot
exits                   +30% / -20% / 120 s        same (engine outcome)    yes
max open                5                          5                        yes (live counts until the sale lands)
size                    0.03 SOL flat              0.05 flat                Aiden's choice (scales P&L and DD x0.6)
crash pause             OFF (WEATHER_PAUSE=0)      none                     yes
rug memory              OFF (RUG_MEMORY_MIN=0)     none                     yes (default would be 10!)
factory / rug veto      OFF                        none                     yes
stack / 2nd buy         OFF                        none                     yes
model score             none                       none                     yes
session-loss brake      1000 SOL (= off)           none                     yes
MIN_BALANCE_SOL         0.1 (kept from .env)       none                     SAFETY DEFAULT: no buys when balance < ~0.13
BUY_SLIPPAGE_BPS        5000 (kept)                no limit                 deviation (equivalent in practice, see skill)
TOO_LATE_SLOTS          4                          none                     live gate: skip if tip slot > launch slot+4
hedge buy               on (kept)                  n/a                      execution only (as other live bots)
other live skips        curve completed, already held, unknown token program, no blockhash
DRY_PROBES              1 (kept; dry run only)     n/a                      never active when live
```

## Parity (research/live/whale/PARITY.txt; run_replay.sh + parity.py, final binary)
- 30 Nov - 4 Dec relays (+ previous day 22-23 h, next day 00 h): universe 79,933/79,933 launches, t0 / decision slot /
  dev_sol identical 100%; whales on keyed launches 554/554 same launch and time (58 backtest whales are on dev 0 launches,
  never used by the rule).
- Buy signals before max open: backtest 1,834, bot 1,846: all 1,834 matched (100.00%); 12 extra = first 25 min of 30 Nov,
  triggered by 29 Nov whales the backtest table didn't contain (warm-up, not a rule difference).
- Max 5 open: backtest 1,798 buys; bot 1,798 same + the 12 warm-up extras = 100%. P&L of the bot's list: +5.796 SOL at 0.05
  (backtest +5.871), +3.04 at 0.03.
- Unit tests: 59/59 (`CARGO_TARGET_DIR=target-whale cargo test --release --offline --bin aiden-live`), 6 new.

## Startup check (3 min, public RPC, throwaway key, LIVE_SEND=0; 30-min smoke cancelled by Aiden)
- Started, connected to pump-feed, catch-up 68 min in 6 s (457 launches, 12 whales), no errors/alerts, RSS ~52 MB.
- 3 dry buys in 3 min (LONG CAT 0.9877 dev / Warren Currency 3.4568 / Pyjama Party 0.9877), the same 3 coins + triggers as an
  offline whale-replay of the same minutes; all shadow buy/sell sims 'would succeed'.

## Deploy steps (do NOT run without Aiden; the parent does them with him)
aiden-live (V1F) uses the SAME wallet: two bots trip each other's FOREIGN check, so V1F must be stopped first.
```
cd /root/aiden-bot
./livectl.sh status                        # must show open positions: 0 (wait if not)
./livectl.sh stop                          # ends V1F's session
pm2 stop aiden-live
cp -p .env.whale backup/env-whale-$(date -u +%Y%m%dT%H%M%SZ).bak
python3 - <<'EOF'
import re; p='/root/aiden-bot/.env.whale'; s=open(p).read()
s=re.sub(r'(?m)^LIVE_SEND=0$','LIVE_SEND=1',s); open(p,'r+').write(s)
EOF
stat -c '%a %U' .env.whale                 # 600 root
pm2 start ecosystem.config.js --only aiden-live-whale && pm2 save
sleep 20; ./livectl-whale.sh status        # DRY RUN, only 'no valid session'; whale index line filled
./livectl-whale.sh start                   # Aiden types: I ACCEPT REAL LOSSES ON 66ESxhQP
```
(The python edit keeps mode 600; `open(p,'r+')` rewrites in place. LIVE_SEND appears once in .env.whale.)
Rollback: `./livectl-whale.sh stop; pm2 stop aiden-live-whale; pm2 save` (wait for 0 open), then `pm2 start aiden-live`
and `./livectl.sh start` + phrase for V1F.
