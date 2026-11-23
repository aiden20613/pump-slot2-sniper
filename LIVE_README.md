# aiden-live: the LIVE trading option (ships in DRY RUN)

`aiden-live` trades the paper bot's decisions with real transactions, but **nothing has been sent**. It runs in
**dry-run mode**: every buy and sale is built and signed exactly as it would be sent, then only simulated
(`simulateTransaction`). Real sending needs every step in "Going live" below, plus Aiden's approvals.

- Wallet (fresh, made on this server): **`66ESxhQPHHUcZzKa29SYvCL7ta5ku5QKXRkdXf8cuo4d`**
  - The secret key is in `secrets/live-wallet.json`. The file is mode 600, its directory is mode 700, and the key was
    never printed.
  - aiden-live refuses a key file that is not mode 600, or whose public key isn't `WALLET_PUBKEY_EXPECTED`.
- Code: `src/live/` (binary `target-live/release/aiden-live`).
- Configuration: `/root/aiden-bot/.env`, the only source of settings (see `.env.example`).
- Hand controls: `livectl.sh`.
- pm2 app: `aiden-live`, capped with systemd-run CPUQuota=100%, MemoryMax=1G, nice 5.
- Logs: `logs/aiden-live.log` and `logs/aiden-live.err.log`.
- The paper bot is unchanged. aiden-paper's sources are byte-identical, and an old-vs-new replay of 2026-11-18 gives
  identical decisions, outcomes, trades and paused rows (`parity/live/paper_unchanged_1118.txt`). aiden-paper never
  reads `.env`.

## How it works
1. **Same engine, same decisions.** aiden-live runs the paper bot's engine (`src/engine.rs` etc., included unchanged)
   on the same pump-feed socket. It uses the same warm state, the same catch-up and the same nightly models, which it
   hot-reloads; the nightly `aiden-export` never restarts it.
   - At each decision (end of slot 1) it applies the live rule: model `LIVE_MODEL` (fp) and rule `LIVE_RULE`.
     - `q99`: score >= `cutoff_q99` in `models/meta.json` (top 1%).
     - `q98`: score >= `cutoff` (top 2%).
   - The weather pause applies (`WEATHER_PAUSE`, `WEATHER_THETA`).
2. **Buy at once.** The buy is built and signed on the hot thread: about 0.16 ms from reading the decision's line to
   the signed bytes. It targets a fill at the end of slot 2 and contains:
   - ComputeBudget limit 130k at 100k µlamports;
   - an idempotent token account, created under the coin's own token program (Token or Token-2022);
   - `buy_exact_sol_in`: 0.1 SOL, `min_tokens_out` = quote x 0.85, `track_volume`, plus the bonding-curve-v2 and
     buyback accounts;
   - a Helius Sender tip of 200,000 lamports.

   A hedge buy goes with it. It pays the creator vault of the sharing config and uses the non-idempotent token-account
   create, so only one of the two can land.
3. **Fills** come from the wallet's own TradeEvent on the feed. If a transaction landed but its event wasn't seen,
   aiden-live falls back to statuses every 250 ms, then `getTransaction`.
4. **Exits, exactly as backtested:** +30% / -20% from the fill price, or 120 s after the launch's timestamp. They are
   checked on every trade of a held coin and on a timer. A sale is:
   - `sell` all tokens + `CloseAccount` (the rent comes back) + tip;
   - take-profit and time-limit sales use a 15% price limit, retries 20%;
   - stop-loss sales take any price (`min_sol_output` 0).
5. **Retries:**
   - a sale not seen landing is re-sent after 8 s, priced afresh;
   - failed sales back off 0.4 x n s, up to 30 tries;
   - 6023 (not enough tokens): recount the token account, then sell what is there (3 times at most);
   - 2006 (creator vault moved): switch vault (3 times at most);
   - a completed curve (the feed's completion event / a trade leaving 0 real tokens, or a sale failing 6005): the
     coin migrated to the PumpSwap AMM, so **no more curve sales**: the position goes straight to the **Jupiter
     sale** (state `jupiter`, see "Migrated coins" below). Only if that fails too is it *stranded* with an ALERT.
6. **Risk gate (safety brakes).** These stop buys only; sales always continue:
   - at most 5 open positions;
   - one position per coin;
   - balance minus pending spends (30 s) must be >= size + token-account rent + 2 transaction fees + 0.1 SOL;
   - a -1.5 SOL session loss writes the `PAUSED` file;
   - the `KILL` file;
   - "too late": the chain tip > launch slot + 4;
   - wallet exclusivity: a trade on the wallet that aiden-live didn't sign pauses buys and raises an alert.
7. **Persistence** (all under `data-live/`):
   - `positions.json` (atomic);
   - `trades.jsonl`: one row per position, in skadoosh's fields: signatures, quote, min tokens, fill slot vs
     c_slot, cost incl. fees, proceeds, `tx_costs`, `sell_attempts`, `last_error`;
   - **P&L from the chain** (live positions): at the close a row is written with the estimate (TradeEvent amounts +
     our own fee count). The RPC thread then reads every transaction of the position back at low priority
     (getTransaction, finalized; buy, hedge, failed tries, sale(s), resends, Jupiter sends: `sigs`,
     `buy.signatures`, `sale.signature`), sums our wallet's `postBalances - preBalances` (fees, tips, rent paid and
     refunded included), and appends the row again with the same `id`: `chain_net_sol`, `chain_sigs`,
     `chain_sigs_found`, `chain_complete`; when complete `net_sol` = `chain_net_sol`, `ret` = net_sol / size_sol,
     the estimate kept as `net_sol_est`. Readers keep the **last row per id** (the viewer, live_report.py, the
     engine's restart totals). First read 15 s after the close, retries every 10 s, a signature still unknown to the
     cluster 90 s after the close never landed (0); after ~130 s it gives up and the estimate stays
     (`chain_complete: false`). It runs only while no trader request came for 1.5 s. A restart re-queues rows of
     the last 6 h without chain numbers. The session-loss breaker and `livectl.sh status` use the chain numbers.
     Why: pump.fun charges ~650,240 lamports of rent into a new creator fee vault on ~12% of buys, which the
     TradeEvent misses (the backfill of 23 Nov: -0.8777 SOL on the chain vs -0.8417 estimated over 451 trades).
   - `state.json`, `decisions.jsonl`, `sims.jsonl`, `alerts.jsonl`, `control.jsonl`.

   On a restart, live positions are reconciled with the wallet's token accounts (both token programs) and sold, and
   leftover coins are adopted and sold.
8. **Threads:**
   - the hot thread: feed, engine, trader, signing;
   - one RPC thread: rate-limited to 2 req/s with backoff on 429; reads the blockhash (+ lastValidBlockHeight) every
     1 s, the balance every 2 s and statuses every 250 ms. On the public RPC these intervals are slowed to
     5 s / 10 s / 1 s;
   - Sender threads (skipPreflight, maxRetries 0, kept-alive `/ping`). **These exist only if LIVE_SEND=1 at start.**
   - a writer thread;
   - a model watcher.

### Dry run (what runs now)
For every buy and sale, aiden-live simulates:
- **the real signed transaction** (sigVerify off, replaceRecentBlockhash). The wallet is empty, so this answers
  `AccountNotFound` (the fee payer has no SOL). That counts as the expected point;
- **the identical transaction with a funded stand-in payer** (shadow; nothing is signed for it). This tests every
  account and their order up to execution:
  - shadow buys alternate between a wallet that just bought another coin and a public exchange wallet that has never
    traded pump.fun (`DRY_FRESH_SHADOW_PAYER`, a "fresh wallet" like ours: its first buy must create the volume
    accumulator);
  - shadow sales use the coin's biggest holder as seen on the feed (all its tokens, so `CloseAccount` is valid too).

Verdicts:
- `pass`: accounts OK;
- `info`: a market outcome, not a layout problem (slippage, curve complete, a stand-in's balance);
- `fail`: a layout error.

Each instruction is also checked offline against the IDL (`/root/pumpbot/idl/pump_fun.json`): account count, every
PDA re-derived, signer/writable flags, discriminator. It is byte-checked against pumpbot's builder fixture
(`cargo test --bin aiden-live`).

Dry fills are hypothetical: at the end of slot 2, at the curve of the last trade of slots <= 2 (the backtest's entry).
The would-be sale happens at its trigger's curve.

**Probes:** launches the live rule skipped (the weather pause, top 2% but not 1%, and every 20th decision) are dry-run
the same way, for coverage. They are flagged `probe`, never counted in P&L or the gate, and never sent.

## Configuration: `/root/aiden-bot/.env`
- **Every** setting is in `.env`. `.env.example` documents each key with its default. The process environment and
  pm2 are not read.
- aiden-live refuses to start unless `.env` is **owned by root and mode 600**. Unknown keys are refused, so a typo
  can't silently become a default.
- The wallet's secret key is never in `.env`: `WALLET_KEY_FILE` names its mode-600 file, and `WALLET_PUBKEY_EXPECTED`
  is checked against it.
- `HELIUS_API_KEY` is never printed: logs, `config` and `status` show only `set` / `unset`. URLs are redacted.
- At start, aiden-live prints the effective non-secret configuration (`logs/aiden-live.err.log`). It is also
  available any time with `./livectl.sh config`.
- **Changes take effect on a restart** (`pm2 restart aiden-live`), or with `./livectl.sh reload`. A reload waits
  until nothing is held.
  - `LIVE_SEND`, `RPC_URL`, `SENDER_URL`, `HELIUS_API_KEY` and the wallet keys only change on a restart.
  - Any trading setting changes the *settings fingerprint*, which ends a live session.

Main keys (defaults):

| Group | Keys |
|---|---|
| Sending | `LIVE_SEND=0` |
| What to buy | `LIVE_MODEL=fp`, `LIVE_RULE=q99`, `SIZE_SOL=0.1` |
| Exits | `TAKE_PROFIT=1.3`, `STOP_LOSS=0.8`, `TIME_LIMIT_S=120` |
| Weather | `WEATHER_PAUSE=1`, `WEATHER_THETA=` (empty = meta.json's `weather_theta`, now 0.054) |
| Slippage | `BUY_SLIPPAGE_BPS=1500`, `TP_SELL_SLIPPAGE_BPS=1500`, `RETRY_SELL_SLIPPAGE_BPS=2000`, `SL_SELL_ANY_PRICE=1` |
| Fees | `CU_LIMIT=130000`, `CU_PRICE_MICROLAMPORTS=100000`, `TIP_LAMPORTS=200000`, `SELL_TIP_LAMPORTS=200000`, `HEDGE=1` |
| Risk gate | `MAX_OPEN_POSITIONS=5`, `MIN_BALANCE_SOL=0.1`, `MAX_SESSION_LOSS_SOL=1.5`, `TOO_LATE_SLOTS=4`, `SESSION_HOURS=0` |
| Network | `RPC_URL=` (empty: Helius with the key, else the public RPC), `SENDER_URL`, `HELIUS_API_KEY=` |
| Wallet | `WALLET_KEY_FILE`, `WALLET_PUBKEY_EXPECTED` |
| Dry run | `DRY_RUN_MAX_SIM_PER_SEC=0.5`, `DRY_PROBES=1`, `DRY_PROBE_EVERY_N=20` |
| Files | `KILL_FILE`, `PAUSE_FILE`, `SESSION_FILE`, `RELOAD_FILE`, `CONTROL_DIR`, `CONTROL_LOG`, the `*_LOG` / `*_FILE` paths |

Edit it as root, keeping the mode:
```
nano /root/aiden-bot/.env     # then check:
stat -c '%a %U' /root/aiden-bot/.env    # must print: 600 root
```

## livectl.sh: hand controls
Root only. Commands reach the running engine through files only: the session / PAUSED / KILL / RELOAD files, and the
root-only (mode 700) `CONTROL_DIR` for sale requests. There is no network port. Every manual action is appended with a
timestamp to `data-live/control.jsonl`; the engine also logs each request's outcome there and in the log. Secrets are
never printed.

```
./livectl.sh status                  # dry/live, why not live, wallet + balance, rule, session, pause/KILL/breaker,
                                     # weather (crash30 now, paused?), today / all P&L (live and dry), open positions
                                     # (entry, price now, move, P&L if sold now, age), latency, simulations, last errors
./livectl.sh start                   # start a LIVE session: refused if LIVE_SEND=0 or the wallet is unfunded;
                                     # shows the settings, then you type exactly: I ACCEPT REAL LOSSES ON 66ESxhQP
./livectl.sh stop                    # end the session: no new buys; open positions keep selling at their exits
./livectl.sh pause "too volatile"    # pause buys (sales continue)
./livectl.sh resume                  # resume buys (also clears a breaker or foreign-wallet pause)
./livectl.sh kill                    # KILL file: no new buys at once (sales continue)
./livectl.sh unkill                  # remove the KILL file
./livectl.sh sell 7Xyg...pump        # sell one position now at the configured slippage (15%)
./livectl.sh sell 7Xyg...pump --any-price   # ... at any price (min 0 SOL)
./livectl.sh sell-all [--any-price]  # sell every open position now
./livectl.sh config                  # the effective non-secret settings (HELIUS_API_KEY: set/unset)
./livectl.sh reload                  # re-read .env (applies once nothing is held)
./livectl.sh logs 100                # the last 100 log lines
./livectl.sh report [YYYY-MM-DD]     # the daily live-vs-paper per-coin report
```

## Going live: the exact steps for Aiden
Do this only after approving the deviations listed below, and after at least a day of dry run (Phase 2 of the plan).
1. **Save your Helius key** (your own key, never pump-feed's):
   - `nano /root/aiden-bot/.env` and set `HELIUS_API_KEY=<your key>`. Keep the file `600 root`.
   - `pm2 restart aiden-live`
   - `./livectl.sh config` must show `HELIUS_API_KEY=set`.
2. **Fund the wallet** `66ESxhQPHHUcZzKa29SYvCL7ta5ku5QKXRkdXf8cuo4d`. The plan's budget is about 4 SOL plus
   0.05 SOL for fees and rent; the minimum to buy at all is 0.1 + 0.1 reserve + about 0.003 SOL. Check with
   `./livectl.sh status` (balance).
3. **Start a live session:**
   - set `LIVE_SEND=1` in `.env`, then `pm2 restart aiden-live`. Sender threads now exist, but nothing is sent yet;
   - run `./livectl.sh start`, read the settings, and type `I ACCEPT REAL LOSSES ON 66ESxhQP`;
   - `./livectl.sh status` must now say `mode: LIVE`. Every condition must hold: LIVE_SEND=1, the Helius key, a
     session file with today's settings fingerprint, no KILL file, a funded wallet.
4. **Pause / stop / kill:**
   - `./livectl.sh pause` / `resume`: buys only.
   - `./livectl.sh stop`: ends the session; positions keep selling at their exits.
   - `./livectl.sh kill`: no new buys at once.
   - `./livectl.sh sell-all --any-price`: get out now.
   - Hard stop: `pm2 stop aiden-live`. **Held positions are not managed while it is stopped.** At the next start they
     are sold at once.

## Rollback
```
pm2 stop aiden-live && pm2 delete aiden-live && pm2 save     # the paper bot is unaffected
cp /root/.hermes/cache/scratch/ecosystem.config.js.before-live /root/aiden-bot/ecosystem.config.js   # optional
```
To return to dry run without removing it: set `LIVE_SEND=0` in `.env`, then `pm2 restart aiden-live`. Do this after
`sell-all` if anything is held.

## Deviations from the backtested rules: each needs Aiden's approval
The backtest (engine `outcome()`, paper bot) assumes:
- every buy fills at the end of slot 2 at the curve price, with no limits;
- exits at the exact trigger trade's price;
- 0.0006 SOL of costs.

The live trader differs here:
1. **Safety brakes** (not in the backtest; they only ever skip buys):
   - (a) at most 5 open positions;
   - (b) no buy unless the balance after spend + rent + 2 transactions stays >= 0.1 SOL (pending spends count for 30 s);
   - (c) buys pause at a -1.5 SOL session loss (PAUSED file);
   - (d) "too late": skip if the tip slot > launch slot + 4;
   - (e) the KILL / PAUSED files, the session (phrase + fingerprint, optional `SESSION_HOURS`), wallet exclusivity.
2. **Real fills.** A buy can land in slot 3+ (skadoosh: 79% slot 2, 20% slot 3) or fail. Exits are measured from the
   *actual* fill price (after our own buy), not the slot-2 curve.
3. **Price limits.** A buy fails if the price moves more than 15% (`min_tokens_out`). Take-profit and time-limit
   sales need >= 85% of the quote (80% on retries). Stop-loss sales take any price. The backtest always fills.
4. **Execution.** The time-limit sale is sent when the chain clock passes launch + 120 s (or the wall clock + 5 s); it
   lands a slot or more later. Sales are re-sent after 8 s.
5. **Costs.** Each landed transaction costs 5,000 + 13,000 + 200,000 lamports (≈0.000218 SOL, so ≈0.00044 SOL a
   round trip), plus about 0.000018 SOL for the hedge's failed copy. The token-account rent comes back at the close.
6. **Curve completes while held (6005):** not in the backtest (it books the curve price). Live sells through Jupiter
   (PumpSwap AMM) at once; the fill is whatever the AMM gives (see "Migrated coins").
7. **Restart:** held positions are sold at once (their exit's watch was broken).
8. **WEATHER_PAUSE=0** (or a `WEATHER_THETA` different from meta.json's) would be a deviation. The default (on,
   meta.json theta) is as backtested.
9. **Rule choice:** fp with q99 (top 1%) was suggested in LIVE_PLAN.md Phase 0. The paper bot's fp uses q98 (top 2%).
   Aiden still has to choose (q98 is `LIVE_RULE=q98`).
10. **Size 0.1 SOL** as backtested; a smaller size is a rule change.

## Dry-run results
See the end of this file: it is updated with the first run's numbers.


## Migrated coins: the Jupiter sale (stranded handling)

When a held coin's bonding curve completes, pump.fun migrates it to the PumpSwap AMM and every curve sale fails 6005.
aiden-live then sells ALL of it through Jupiter, on its own `jupiter` worker thread (never the feed thread):

1. **Trigger, no waiting:** the feed's completion event, a trade that leaves the curve with 0 real tokens, or a sale
   failing 6005. No curve-sale retry follows; a curve sale still in flight is ignored if it fails (and books the
   position if it landed first).
2. **quote -> swap** at `JUP_API` (keep-alive connection, warmed every 10 s with a tiny quote and a getBlockHeight),
   `slippageBps` = `JUP_SLIPPAGE_BPS`, `wrapAndUnwrapSol`, `dynamicComputeUnitLimit`, `prioritizationFeeLamports` =
   `JUP_PRIORITY_LAMPORTS`. First try: the position's tokens; later tries: what the wallet really holds.
3. **Checks before signing** (else REJECTED): version-0 message, one signer, fee payer = our wallet; top-level
   programs only ComputeBudget / System / Token / Token-2022 / ATA / Jupiter v6; System transfers only into our own
   wSOL account (CreateAccount only for rent); no token Approve / SetAuthority; CloseAccount pays us; priority fee <=
   3 x `JUP_PRIORITY_LAMPORTS`.
4. **Sign** (our signature at index 0 of the v0 transaction) and **simulate** (sigVerify on, our wallet's post
   balance): our SOL change must be >= the swap's minimum out - fees - 0.0025 SOL rent slack, else REJECTED.
5. **Send** through the Helius RPC (`sendTransaction`, skipPreflight, maxRetries 5; not Helius Sender: Jupiter's
   transaction carries no Sender tip and adding one would change the message) and **confirm** with
   getSignatureStatuses.
6. **Book** from getTransaction's pre/post SOL balance of our wallet: `sale.reason` = `migrated: Jupiter`,
   `proceeds_sol` = SOL change + fee, `tx_costs` += the fee; net_sol / ret as for every sale, in `trades.jsonl`.
   `why` keeps the original exit reason, the route, the slippage, the try and the timings
   (trigger -> quote -> swap -> signed -> simulated -> sent -> confirmed, ms).
7. **Retries:** re-quoted every 3 s until `JUP_GIVE_UP_S`; with `JUP_ANY_PRICE=1` the 2nd try uses the midpoint to
   10000 bps and later tries any price (a migrated coin is usually dumping). Then: *stranded* + ALERT, sell by hand.

Dry-run positions stop after the simulation (proceeds = Jupiter's quote, `sims.jsonl` role `own-jupiter`); the worker
can send only when aiden-live started with LIVE_SEND=1. `JUP_SELL=0` restores the old stranded + ALERT behaviour.
The JUP_* keys are process options, not settings: changing them doesn't change the settings fingerprint (the session
survives); JUP_API changes need a restart, the others apply to the next sale after a RELOAD.

Test without sending: `target-live/release/aiden-live jup-sim <mint> [--amount RAW] [--as HOLDER]` runs quote ->
swap -> checks -> sign -> local ed25519 verify -> simulateTransaction for our wallet (sigVerify on) and, with `--as`, the
same transaction for a real holder (unsigned, sigVerify off: the full swap executes in the simulation). Never sends.
