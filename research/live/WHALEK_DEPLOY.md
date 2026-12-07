# Trusted whale (WHALE_MIN_PRIOR_BUYS=3) for aiden-live-whale — build, parity, deploy (NOT deployed)

Rule (research/whaleexit/trusted.py, 'whale has >= 3 whale buys'): the live whale rule's signal (dev N1 M60) buys only if
at least one triggering whale wallet (the whale of an earlier same-dev4 launch created in the last 60 min, whale time <=
our create) has >= 3 whale buys (>= 15 SOL, non-creator, after slot 2, <= 180 s, on ANY launch) with event time <= our
create time, its trigger buy included. Backtest 30 Nov - 7 Dec at 0.03, max 5 open: 2916 -> 2274 buys, +3.23 -> +3.45 SOL,
worst drop 0.70 -> 0.56. 30 Nov is cold-start biased (history from 29 Nov 22h).

## Build (target-whalek, on top of the c2 working tree; WHALE_LINK stays 0)
- whale.rs: WhaleHist = persistent whale-buy history (every whale event of the engine's launches, deduped on (mint,
  user, ets); per-wallet counts + itemized last 30 min; dedupe keys 6 h), trusted check in decide_full (Dec.hit =
  trusted signal, Dec.rule_hit = plain rule, Dec.trust = {ok, k, user, count}).
- cfg.rs: WHALE_MIN_PRIOR_BUYS (1 = off, default, not serialized: .env.whale fingerprint stays af7a86b20cadd139;
  =3 -> fd96d5f5299dc28d), file key WHALE_EVENTS_FILE (default DATA_DIR/whale_events.jsonl = data-live-whale/).
- main.rs: history loaded at start (log line 'whale history ...: N events ...'), appended as whales are seen (catch-up
  re-sees are duplicates); can't open the file with K > 1 = refuses to start; newest event > 60 min old = ALERT line.
  whale-replay --min-prior-buys K --whale-history FILE.
- trader.rs: decisions.jsonl `whale.trusted` (bool) + `whale.trust` {k, count, user, trig} on every rule signal (an
  untrusted signal is logged with want false); state.json `whale.trusted` {min_prior_buys, rule_signals,
  trusted_signals, history_events, history_newest_ets, history_write_errors}; RELOAD refuses K / file changes.
- Tests: cargo test 78/78 (count includes the trigger buy, ets <= t0, any trigger whale, K=1 == old rule on a random
  stream, history load / dedupe / torn line / append / bounded memory, cfg keys + fingerprints, trader K=3 no-buy + log).

## Parity (research/live/whalek: run_replay.sh, parity.py; output scratch/whalek/rp_K3_final/PARITY.txt)
- K=3 replay per day 30 Nov - 7 Dec, each seeded with the backtest's whale rows before its first hour (30 Nov: empty):
  trusted verdict by mint 2959/2959 (100%), 2300 = 2300 signals; max 5 open at 0.03: 2274 buys +3.449 / worst drop 0.560
  in both (identical).
- K=1 = the running binary: target-whale vs target-whalek whale-replay of 5 Dec 22h - 7 Dec 00h: 14512/14512 decisions
  identical (buy, trigger, whale time), 568 = 568 buys, 173 = 173 whales.
- Startup check (smoke env research/live/whalek/smoke_env_k.py: LIVE_SEND=0, throwaway wallet, public RPC, all paths in
  scratch/whalek/smoke/run1, a COPY of the seeded history, K=3), 3 min: history 1006 events / 272 wallets loaded, catch-up
  11 s (1221 decisions, 6 whales = 6 duplicates of the seed, 4 rule signals 4 trusted), live on the socket, 0 errors/alerts,
  RSS ~60 MB. No rule signal came in the live minutes (quiet), so the live 'trusted: false' path was shown by the tests only.

## Seed (research/live/whalek/seed.py; rerunnable, ~10 s)
Backtest whale rows (whalec2/rp_P2_final + whaleexit/rp 7 Dec) + a whale-replay from 7 Dec 13h to the newest relay hour
+ the file's existing events -> dedupe -> sorted -> data-live-whale/whale_events.jsonl (tmp + rename). It refuses while a
process holds the file open (the new bot appends to it), so run it BEFORE the restart (the old binary never opens it).

## Deploy (Aiden + parent; do NOT run without him)
```
cd /root/aiden-bot
# 1. to 0 open (stop = dry run, no new buys; open positions still exit)
./livectl-whale.sh status                     # note open positions
./livectl-whale.sh stop                       # wait until status shows open positions: 0
# 2. backups
TS=$(date -u +%Y%m%dT%H%M%SZ)
cp -p .env.whale backup/env-whale-$TS.bak
cp -p target-whale/release/aiden-live backup/aiden-live-whale-bin-$TS
# 3. seed the history to now (old binary running, file not open)
/root/skadoosh-pump/.venv/bin/python research/live/whalek/seed.py      # 'events: ~1000+ ... newest <few> min ago', 'written ...'
# 4. the flag (.env.whale stays 600 root)
printf 'WHALE_MIN_PRIOR_BUYS=3\n' >> .env.whale; stat -c '%a %U' .env.whale          # 600 root
# 5. binary swap (atomic rename; running inode safe)
install -m 755 target-whalek/release/aiden-live target-whale/release/aiden-live.new
mv -f target-whale/release/aiden-live.new target-whale/release/aiden-live
./target-whale/release/aiden-live --env .env.whale fingerprint | tail -1         # fd96d5f5299dc28d (was af7a86b20cadd139)
# 6. restart (only this app)
pm2 restart aiden-live-whale
sleep 30; ./livectl-whale.sh status
grep -E "whale history|whale index after|ALERT" logs/aiden-live-whale.log | tail -3
#    DRY RUN, not live because 'no valid session' (fingerprint changed); 'whale history ...: N events ... newest <1 h'
#    and 'min_prior_buys: 3' (state.json whale.trusted)
# 7. Aiden: ./livectl-whale.sh start   + phrase: I ACCEPT REAL LOSSES ON 66ESxhQP      (size stays 0.03)
```
Check later: `grep '"trusted"' data-live-whale/decisions.jsonl | tail` (trusted true/false + count per signal);
data-live-whale/whale_events.jsonl grows by the whales seen.

## Rollback
```
./livectl-whale.sh stop                           # wait for open positions 0
cp -p backup/env-whale-$TS.bak .env.whale         # removes WHALE_MIN_PRIOR_BUYS=3
install -m 755 backup/aiden-live-whale-bin-$TS target-whale/release/aiden-live.new && mv -f target-whale/release/aiden-live.new target-whale/release/aiden-live
./target-whale/release/aiden-live --env .env.whale fingerprint | tail -1          # af7a86b20cadd139
pm2 restart aiden-live-whale; sleep 30; ./livectl-whale.sh status
./livectl-whale.sh start + phrase
```
Faster rollback keeping the new binary: delete the WHALE_MIN_PRIOR_BUYS=3 line (or set it to 1) + `pm2 restart
aiden-live-whale` (= the plain rule, fingerprint af7a86b20cadd139, checked; the old binary would refuse the key). The
history file can stay (the old binary ignores it).

## Differences from the backtest
- None measured on 30 Nov - 7 Dec (100%). By construction: the bot counts a whale buy when its trade line arrives; a
  whale event with ets <= t0 arriving after our decision line would count in the backtest only (not seen in parity).
- Triggers = the CURRENT first whale of each earlier launch (the backtest takes every whale row of that launch; they
  differ only if an earlier whale replaces a later one, none in parity).
- After a restart the history has a gap only if the seed / file is older than the ~68-min catch-up (ALERT line then);
  fewer trusted whales = fewer buys, never more.
