# aiden-live-fp: the paper fp model traded live in its own wallet (PREPARED 3 Dec 2026, NOT STARTED, NOT FUNDED)

A second instance of the aiden-live binary that trades aiden-paper's `fp` model exactly as the paper bot decides it.
Nothing here touches the running aiden-live (its binary, .env, data-live/, session, fingerprint `dbcad40668a5d611`).

## What it is

| piece | aiden-live-fp | (aiden-live, unchanged) |
|---|---|---|
| binary | `target-fplive/release/aiden-live` (commit below; = 6073be6 + this build) | `target-live/release/aiden-live` |
| settings | `/root/aiden-bot/.env.fp` (root, 600; made by `research/live/fplive/make_env_fp.py`) | `.env` |
| wallet | `secrets/live-fp-wallet.json` (600) / `.pubkey`: **5yDibmKHwvPeT5hryJTha9Fm4nv8PjKTKVRTxqXjWBZE** | 66ESxhQP… |
| data / control | `data-live-fp/` (state, trades, decisions, SESSION, PAUSED, KILL, control/) | `data-live/` |
| hand controls | `./livectl-fp.sh` (same commands and phrase flow as livectl.sh) | `./livectl.sh` |
| pm2 app | `aiden-live-fp` (in ecosystem.config.js, not started) | `aiden-live` |
| log | `logs/aiden-live-fp.log` / `.err.log` | `logs/aiden-live.log` |
| fingerprint | `7ef5697d81714be5` (phrase `I ACCEPT REAL LOSSES ON 5yDibmKH`) | `dbcad40668a5d611` |

No new .env key was added: aiden-live already supports `LIVE_MODEL=fp` (its original mode). The build only adds
`Settings::rule_pick` (the buy rule as one function, used by the trader and the replay), `fp-replay` (parity tool),
`keygen --key-file`, the paper flags in the fp decision log (`paper_buy`, `paper_buy_raw`, `engine_paused`, `wx_n`),
the q98 line in state.json/status for non-f1 models, and the breaker message naming the right PAUSED file. The f1 path is
unchanged (test `running_live_fingerprint_unchanged`: the 3 Dec live .env still gives `dbcad40668a5d611`; the new binary
prints `dbcad40668a5d611` on the real .env too).

## The rule, item by item against the paper bot (src/engine.rs decide(), same code: aiden-live includes it via #[path])

| item | paper bot (aiden-paper) | aiden-live-fp | same? |
|---|---|---|---|
| model | models/fp.txt + meta.json, hot-reloaded when aiden-export writes meta.json (~00:41 UTC) | same files (MODELS_DIR=models), same 2 s meta.json watcher | yes |
| score | engine fp score on its 81 inputs | the same engine decision record (`d.scores[fp]`) | yes |
| buy line | meta.json `models.fp.cutoff` = q98 of yesterday's scores (`d.cut[fp]`) | LIVE_RULE=q98 -> `d.cut[fp]` | yes |
| pick | `score >= cut` | `rule_pick`: `score >= cut` (NaN never buys) | yes |
| crash pause | crash30 = share of launches revealed in the last 30 min with ret < -40% (NaN under 20 launches); pause if `crash30 >= meta weather_theta` (0.054) | WEATHER_PAUSE=1, WEATHER_THETA empty -> the engine's own flag `d.wx.2` | yes |
| entry | decision at end of slot 1, entry price slot 2 | buy sent at the decision, lands slot 2 (~75% land in slot 2 live) | rule yes; real fills |
| size | ret per 0.1 (research scales to flat 0.05) | flat 0.05 SOL (SIZE_MODE=flat; no tiers) | yes (flat 0.05) |
| exits | +30% / -20% / 120 s | TAKE_PROFIT 1.3 / STOP_LOSS 0.8 / TIME_LIMIT_S 120 | yes |
| extras | none | RUG_MEMORY_MIN=0, RUG_MODEL=0, FAC_MODEL=0, STACK_FP=0 (no 2nd buy), F1FIX_MODEL=0 | yes (all off) |
| max open | **no cap** | MAX_OPEN_POSITIONS=5 | **differs** (see below) |
| risk gate | none | already held, too late (> 4 slots), curve completed, unknown token program, no blockhash, balance (min 0.1 SOL left), session-loss breaker 1.0 SOL, KILL / PAUSED, FOREIGN (someone else trades the wallet) | live-only safety |
| buy price limit | none (fills at any slot-2 price) | BUY_SLIPPAGE_BPS 5000 (same as aiden-live; 0.0% of fp picks jump > 2x) | ~equal |
| stale models 00:00-~00:43 UTC | previous night's models until the export reloads | the same (same watcher, same files) | yes |

Max-5 cap: on aiden-paper's real fp trades since 19 Nov (2,846 buys, pause on) a cap of 5 open would have skipped
9 buys (0.32%), would-be +0.024 SOL at 0.05 (`research/live/fplive/cap5.py`). The research/paper1 backtest already has the
cap (seed 1 + pause reproduced paper since 25 Nov within ~2%: 1,785 vs 1,797 buys, +3.24 vs +3.25 SOL).

## Matching backtest (research/paper1/report_final.txt, WITH weather pause theta 0.054, flat 0.05, max 5 open, 4 seeds)

```
fp with pause   TUNE +0.593/day   TEST +0.377/day   NEW +0.252/day   2 Dec +0.061   3 Dec* +0.554
                max DD TUNE+TEST mean -0.771, worst seed -0.874; worst day -0.686; 246 buys/day, 14.6% rugs
                wallet (4 x worst-seed DD) 3.60 SOL
(without pause: +0.599 / +0.455 / +0.310, DD -0.867 / worst -0.939, 315 buys/day, wallet 4.87)
```
Production trains ONE seed nightly (seed 1); the DD above is the worst of 4 seeds.

Budget: fund >= ~3.6 SOL (4 x worst DD). Breaker MAX_SESSION_LOSS_SOL=1.0 sits just past the worst backtest DD (-0.874);
it can only fire if balance - 0.1 (MIN_BALANCE_SOL) >= 1.0, i.e. fund >= 1.1 SOL at the very least.

## Checks done (3 Dec)

- `cargo test --release --bin aiden-live`: 53 passed (incl. new `fp_alone_tests::*`, `cfg::tests::fp_alone_settings`,
  `cfg::tests::running_live_fingerprint_unchanged`).
- Parity, 3 Dec 00:00-21:3x UTC (`research/live/fplive/`: paper_day.py, `aiden-live fp-replay --env .env.fp`, parity.py):
  13,396 decisions to 21:3x UTC (final binary, sha256 bd85aaaf9b84366d). After the nightly reload (models of 2 Dec):
  12,932 / 12,932 identical on score, cut, crash30, launch count, pause, pick (buy_raw) and buy (128 picks, 38 paused,
  90 buys). Before the reload (00:00-00:43, paper still on the 1 Dec models, rebuilt with
  research/stackfp/parity/fp_model_of.py, cutoff 0.007474 = the export log): 464 / 464 identical flags (17 picks, 17 buys),
  scores within 3e-17. The day: 145 picks, 38 blocked by the pause, 107 buys = the paper bot. (research/live/fplive/PARITY.txt)
- Dry smokes beside the running live bot (research/live/fplive/SMOKE.txt): 45 min on the final binary: 10 dry buys, all
  flat 0.05, the same 9 coins aiden-paper bought in the comparable window (0 extra, 0 missed), 43/43 logged decisions =
  paper flags; 0 layout errors, 0 alerts, 0 HTTP 429; plus 17 min (no fp pick, paper none either) and 5 min on Helius.

## Helius load with two bots (same HELIUS_API_KEY as aiden-live; never pump-feed's)

Each bot's RPC thread is capped at RPC_MAX_RPS=2 (blockhash every 1 s + balance every 2 s ~= 1.5 req/s steady, plus
statuses/chain reads around trades). Two bots: <= ~4 req/s (Helius RPC limits: free 10/s, Developer 50/s). Sender sends are
0 credits. Credits: ~1.5 req/s = ~130k/day = ~3.9M/month per bot, so ~8M/month for both (Developer plan = 10M included,
then $5 per million; a free plan (1M) cannot carry even one bot). The plan of this key isn't visible from here: check
dashboard.helius.dev before funding. If credits get tight, BALANCE_EVERY_MS=10000 in .env.fp alone saves ~1/3 of its calls
(an Options key: no fingerprint change, needs `pm2 restart aiden-live-fp`), offered, not set.

## Deploy (only on Aiden's go)

1. Fund the new wallet: send SOL on Solana to `5yDibmKHwvPeT5hryJTha9Fm4nv8PjKTKVRTxqXjWBZE` (small test first; ~3.6 SOL
   matches the backtest's 4 x worst DD). Back up `secrets/live-fp-wallet.json` offline: it is the only copy (no seed phrase).
2. Arm sending in .env.fp (it ships LIVE_SEND=0):
   `cp -p .env.fp backup/env-fp-$(date -u +%Y%m%dT%H%M%SZ).bak && sed -i 's/^LIVE_SEND=0$/LIVE_SEND=1/' .env.fp && stat -c '%a %U' .env.fp` (must be `600 root`).
3. `cd /root/aiden-bot && pm2 start ecosystem.config.js --only aiden-live-fp && pm2 save` (never a bare
   `pm2 start ecosystem.config.js`). Avoid 00:40-01:05 UTC (nightly jobs). Start-up catch-up ~40 s (status STALE meanwhile).
4. `./livectl-fp.sh status`: mode DRY RUN with only `no valid session`; wallet 5yDibmKH… with the balance; `rule: fp q98 size
   0.05 SOL, exits +30% / -20% / 120 s; fingerprint 7ef5697d81714be5`; `fp model ... buy line q98 <meta cutoff>`; weather
   pause ON theta 0.054; breaker max -1.0. `./livectl.sh status` must still show aiden-live LIVE with fingerprint dbcad40668a5d611.
5. Aiden types `./livectl-fp.sh start` and the phrase `I ACCEPT REAL LOSSES ON 5yDibmKH` himself.

## Stop / rollback

- `./livectl-fp.sh pause` (no buys, sales go on; `resume` lifts it), `./livectl-fp.sh stop` (ends the session: DRY RUN),
  `./livectl-fp.sh kill`, `./livectl-fp.sh sell-all`.
- Remove it: `./livectl-fp.sh stop`, wait for `open positions: 0`, `pm2 stop aiden-live-fp && pm2 delete aiden-live-fp && pm2 save`.
  The wallet keeps its SOL; withdraw by hand from the server (the `withdraw` tool is set up for aiden-live's wallet only).
- aiden-live is not affected by any of this (own files, own process).

## How the two bots coexist

- Separate wallet, settings, data dir, control files, breaker, session/phrase, pm2 app, binary build dir. Wallet
  exclusivity (FOREIGN pause) checks each bot's own wallet only, so the other bot's buys never trip it.
- Both read pump-feed's socket as ordinary clients and decide from the same engine code; aiden-live trades V1F, this one fp.
  They will often buy the SAME coin in the same slot (fp shares ~83% of V1F's coins: research/diversify): whichever buy
  lands second pays ~0.2-0.4% more (price ~ vsr^2: 2 x the other's 0.03-0.13 SOL on a ~35 SOL curve) and both bots lose
  together in rug waves. Judge the pair by combined drawdown, not each alone.
- Nightly: aiden-live-fp needs no new cron app; it hot-reloads models/ from aiden-export like aiden-paper.
- A later rebuild into target-fplive/ goes live on the next `pm2 restart aiden-live-fp` (and the queued F1FIX_FIXED_CUT
  change for aiden-live is already in this build's base commit 6073be6; it only matters for LIVE_MODEL=f1).
- The viewer (aiden-viewer2) does not show aiden-live-fp yet.
