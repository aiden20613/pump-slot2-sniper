# aiden-live-whale + 'c2' wallet link (WHALE_LINK=1): PREPARED, NOT DEPLOYED

Rule to match: research/walletlink/pit/pit_bt_ext.py variant **c2** = the live whale rule 'dev N1 M60' (unchanged) AND the
launch's creator or a slot 0-1 buyer is in the wallet cluster of a TRIGGERING whale (FINDINGS.md there).

## What was built
- `src/live/whale.rs`: a decision now also returns the launch's participants (creator + every buyer in slots <= create
  slot + 1 seen before the decision; pit_bt `parts`) and ALL triggering whales (the whale of every earlier same-dev4 launch
  in the 60-min window with w_ets <= t0; pit_bt `trig[i]`, not just the first). Whales are tracked on every decided
  launch (0-key ones too, for the sidecar); the rule itself is unchanged.
- `src/live/links.rs` (new): link file format + index. Edge (whale, wallet) usable strictly before the launch's create time
  (activation = max(tx time, whale known)); union-find over whales and wallets from `union_at`; check = some participant has
  an active edge to a whale whose root = a trigger whale's root. ~5.5 us per signal (replay p50, p99 ~20 us).
- `cfg.rs`: `WHALE_LINK` (0/1, default 0), `WHALE_LINK_MAX_AGE_MIN` (default 90) - not serialized at defaults (fingerprint
  of .env.whale unchanged: af7a86b20cadd139); file key `WHALE_LINK_FILE` (default data-whale-links/links.bin). WHALE_LINK=1
  needs LIVE_MODEL=whale. RELOAD refuses WHALE_LINK / WHALE_LINK_FILE changes (restart).
- `trader.rs`: with WHALE_LINK=1 a rule signal buys only if the link is OK. decisions.jsonl rows of EVERY rule signal carry
  `whale.rule_signal`, `whale.c2`, `whale.link` {ok, linked, wallet, via_whale, trig_whale, cluster, parts, trig, file_age_s,
  check_us} (or {blocked}). Missing / unreadable / > 90-min-old file: the signal is SKIPPED ("whale link: ..."), one ALERT
  per episode. state.json `whale_link` block; `livectl-whale.sh status` shows it.
- `main.rs`: the link file is loaded at start and hot-reloaded on change (parsed + unions applied in a watcher thread,
  never on the hot path); `whale-replay --links FILE` (parity); dec rows carry participants, whale rows every launch.
- `tools/whale_links.py` (new) = pm2 **aiden-whale-links** (ecosystem entry added, NOT started): ingests the relay
  recordings with target-whalec2's `whale-replay` (same code as the bot: participants + whales), fetches whale histories
  (Helius getTransactionsForAddress, fetchw.py's call, FREE keys only, 2 req/s per key, 429 back-off + rotation), extracts
  edges with copies of research edges.py/fetch.py compact() (selfcheck: 0 mismatches), owner-checks participants (hubs),
  writes `data-whale-links/links.bin` atomically every 60 s and `status.json`. Not rewritten while the relay ingest is
  unhealthy (> 10 min): the file ages and the bot stops buying at 90 min.
  `data-whale-links/state.sqlite` is PRE-SEEDED with the backtest's 271 cached whale histories (113,554 strong edges).
- Binary: `target-whalec2/release/aiden-live` (sha256 a2cdc20b572193e9…). target-whale untouched.
- Tests: `CARGO_TARGET_DIR=target-whalec2 cargo test --release --offline --bin aiden-live` 70/70 (11 new: rule
  participants/all triggers, link file roundtrip/corrupt, strict activation, union timing, whale-in-own-cluster, settings
  + fingerprint, trader: off = plain rule, link ok buys / fail doesn't, missing + stale file block + alert once, reload).
- Research/parity tools: research/live/whalec2/ (run_replay.sh, parity_build.py, parity_c2.py, real_trades.py,
  smoke_env_c2.py, PARITY.txt).

## Settings vs backtest (c2)
```
item                     bot (WHALE_LINK=1)                               backtest pit_bt_ext c2             same?
whale rule               dev N1 M60 (unchanged code)                      dev N1 M60                         yes
trigger whale            ANY whale of the earlier same-dev4 copies         trig[i] = all of them              yes
                         (60 min, w_ets <= t0)
participants             creator + buyers slot <= create+1 seen before     creator + S0 isb buys slot<=+1     yes (97.7% identical sets;
                         the decision                                                                          verdicts 100% same)
edge kinds               cosign, paid_by, sol_in/out >= 0.05, close_in,    same (edges.py copy)                yes
                         rent_to, airdrop_fp; Jito tips / NOTW dropped
hubs                     program-owned participants dropped               same (found 0)                     yes
point in time            edge used iff max(tx, whale known) < create t     same                               yes
union (group merge)      from the wallet's FIRST time as participant /    table-wide participant/whale sets  DEVIATION (no look-ahead
                         known whale                                       (incl. later ones)                 live); measured effect 0
edge availability        new whale: ~1-2 min after its 1st whale buy      instant                            DEVIATION: fetch delay
                         (ingest <= 60 s + fetch); new txs of a whale:                                        (sim 30-min grid: -2% c2
                         when it whales again (10-min debounce) or every                                      buys, same drop)
                         30 min if it whaled in the last 2 h
history window           seed = the backtest's cache; new whales 14 d      from 23 Nov, cap 20k newest        ~same (cap same)
                         back, cap 20k newest
cluster file pause       missing / > 90 min old -> no buys + alert         none                               SAFETY DEFAULT (new)
Helius                   free keys only, 2 req/s/key                       same keys                          n/a
size / exits / max open  0.03 / +30 -20 120 s / 5                          0.03 / stored slot-2 / 5           as the whale bot
other whale-bot items    MIN_BALANCE 0.1, slippage 5000, TOO_LATE 4,       -                                  unchanged (WHALE_DEPLOY.md)
                         hedge, no pause / rug memory / vetoes
```
Backtest-side note: on 6 Dec the research table took the create SIGNER as creator (30% of 6 Dec launches differ from the
engine's creator), so it has 203 extra plain-rule signals that the live bot never had; none was a c2 signal (c2 parity
unaffected), but FINDINGS' 6 Dec plain-rule numbers are inflated by them.

## Parity (PARITY.txt; 30 Nov 00:00 - 6 Dec 22:37, 104,339 launches, all decided by the replay)
- P1 link file from the backtest's own inputs: c2 894/894 (100%), 0 extra.
- P2 the sidecar's live inputs (whales + participants learned point in time from the bot's replay): 894/894 (100%), 0
  extra. Max 5 open: same 894 buys, +3.342 SOL at 0.03, max drop 0.302 (= backtest). Final binary re-checked: same.
- P3 = P2 + fetch-delay approximation (history usable 120 s after a whale is known, later txs on a 30-min grid): 876/894
  (98.0%), 0 extra; +3.446 SOL, drop 0.302. Live refreshes trigger whales when they whale again, so live should sit
  between P2 and P3.
- Plain rule: identical to the running bot except 12 warm-up signals on 30 Nov 00:xx (29 Nov whales) and the 203 6-Dec
  backtest-table extras above.
- Real trades of aiden-live-whale (655, to 6 Dec 22:37): c2 keeps the same 252 (net +0.606 SOL); P3: 249.

## Startup check (scratch: sidecar in scratch/whalec2/sc, bot with smoke env: LIVE_SEND=0, throwaway wallet, public RPC,
## every path in scratch, WHALE_LINK=1)
- Sidecar: seeded + 2 relay files ingested in 5-6 s, 10 new whales + 59 refreshes fetched (191 calls, 0 errors, 0 x 429,
  ~8k credits), file rebuilt every minute, day rollover handled, no errors.
- Bot (3 runs of 3-4.5 min): catch-up 13 s, links loaded (253 whales, ~103k cluster wallets, ~115k edges) and reloaded
  every minute, RSS ~78 MB, no errors/alerts. Run 2: 2 rule signals, both link ok (slot 0-1 buyer in Gb2bkW's cluster),
  both dry-bought (check 3.9 / 5.6 us), same 2 as an offline replay with the same file; the last 70 min of recordings:
  51 rule signals -> 23 c2. Run 3 (final binary): quiet minutes, 0 signals, links loaded/reloaded, no errors.

## Helius (free keys; getTransactionsForAddress = 10 credits per 100 txs returned, 10 minimum; getMultipleAccounts 1)
- Measured: catch-up after ~20 h of no refresh = 191 calls, ~8k credits; steady state ~3 calls / 4 quiet min.
- Estimate (not measured over a day): new whales ~30/day x ~300 credits + 'whaled again' refreshes ~150/day x 20 +
  30-min refreshes of the few whales active in the last 2 h ~10 x 48 x 20 ~ 20-25k credits/day ~ 0.7M/month spread over
  3 free keys (1M/month each; aiden-rugrec also uses free2/free3). status.json shows calls / 429 / credits_est.

## Deploy (Aiden + parent; do NOT run without him)
```
cd /root/aiden-bot
# 1. sidecar first (no effect on the bot): first start reads 7 days of recordings (~10 min at 3 replays) then fetches
pm2 start ecosystem.config.js --only aiden-whale-links && pm2 save
python3 -c "import json;s=json.load(open('data-whale-links/status.json'));print(s.get('last_build'),s['unfetched'],s['ingest_age_s'],s['rpc'],s['errors'][-3:])"
#    wait: last_build present, unfetched 0, ingest_age_s < 120, errors []
# 2. whale bot to 0 open
./livectl-whale.sh status          # open positions: 0 (wait if not)
./livectl-whale.sh stop            # ends the session; wait for 0 open
# 3. backups + the flag (.env.whale stays 600 root)
TS=$(date -u +%Y%m%dT%H%M%SZ)
cp -p .env.whale backup/env-whale-$TS.bak
cp -p target-whale/release/aiden-live backup/aiden-live-whale-bin-$TS
printf '\nWHALE_LINK=1\n' >> .env.whale; stat -c '%a %U' .env.whale        # 600 root
# 4. binary swap (atomic rename; livectl-whale.sh and the pm2 entry keep using target-whale/)
install -m 755 target-whalec2/release/aiden-live target-whale/release/aiden-live.new
mv -f target-whale/release/aiden-live.new target-whale/release/aiden-live
./target-whale/release/aiden-live --env .env.whale fingerprint | tail -1   # b9efa35d6c393fcf (was af7a86b20cadd139)
pm2 restart aiden-live-whale
sleep 30; ./livectl-whale.sh status
#    DRY RUN, not live because 'no valid session' (fingerprint changed); 'whale link (c2): ON, cluster file < 2 min old'
# 5. Aiden: ./livectl-whale.sh start   + phrase: I ACCEPT REAL LOSSES ON 66ESxhQP      (size stays 0.03)
```
## Rollback
```
./livectl-whale.sh stop                          # wait for open positions 0
cp -p backup/env-whale-$TS.bak .env.whale        # removes WHALE_LINK=1 (the OLD binary refuses that key)
install -m 755 backup/aiden-live-whale-bin-$TS target-whale/release/aiden-live.new && mv -f target-whale/release/aiden-live.new target-whale/release/aiden-live
pm2 restart aiden-live-whale; sleep 30; ./livectl-whale.sh status   # fingerprint af7a86b20cadd139
pm2 stop aiden-whale-links; pm2 save             # optional
./livectl-whale.sh start + phrase
```
Faster rollback keeping the new binary: remove the WHALE_LINK=1 line only + `pm2 restart aiden-live-whale` (WHALE_LINK=0 =
the plain rule, fingerprint af7a86b20cadd139, checked).
