# aiden-bot: pump.fun bots (paper + live)

## Current state (updated 7 Dec 2026)

| pm2 app | what | state |
|---|---|---|
| `aiden-paper` | paper bot, 6 models (base, template, shape, copy, ens, fp); described below | online |
| `aiden-export` | nightly learner for aiden-paper (00:40 UTC, pm2 cron; "stopped" between runs) | cron |
| `aiden-live-fp` | LIVE: the paper `fp` model alone, flat 0.05 SOL, top 2%, crash pause on, max 5 open; wallet `5yDibmKH…WBZE` | LIVE since 3 Dec 22:56 UTC |
| `aiden-live-whale` | LIVE: whale-ride rule `dev N1 M60` + trusted whale (`WHALE_MIN_PRIOR_BUYS=3`), flat 0.03 SOL, max 5 open, +30%/-20%/120 s; wallet `66ESxhQP…uo4d` (the old V1F wallet) | LIVE (K=3 since 7 Dec 16:15 UTC) |
| `aiden-whale-notify` | posts a 10-min summary of the whale bot's closed real trades to Discord (`tools/whale_notify.py`) | online |
| `aiden-rugrec` | log-only launch recorder (free Helius keys 2+3), `rugrec/README.md` | online |
| `aiden-viewer` | viewer (lives in /root/aiden-viewer2, :6789) | online |
| `aiden-live` | V1F / F1 live bot | stopped 5 Dec 08:19 UTC, deleted from pm2 7 Dec (definition kept; its wallet runs the whale bot) |
| `aiden-whale-links` | c2 wallet-link sidecar (`tools/whale_links.py`) for `WHALE_LINK=1` | built, NOT started |
| `aiden-f1`, `aiden-fac`, `aiden-f1fix`, `aiden-rug` | nightly learners for the stopped V1F bot | deleted from pm2 7 Dec (definitions kept) |

**Whale bot rule** (research/whale, research/whaleexit/trusted.py): at slot 2, buy a launch when an earlier launch with
the same creator buy (dev_sol rounded to 4 decimals, non-zero) created in the last 60 min got a whale buy (>= 15 SOL,
not the creator, after its slot-2 decision slot, <= 180 s after create) before this launch's create, AND at least one
of those whale wallets has >= 3 whale buys in its history (persistent log `data-live-whale/whale_events.jsonl`, seeded
by `research/live/whalek/seed.py`). Backtest 30 Nov-7 Dec at 0.03: 2274 buys, +3.45 SOL, worst drop 0.56.
Optional, off: `WHALE_LINK=1` (c2: creator or slot 0-1 buyer must be in the trigger whale's wallet cluster; needs the
`aiden-whale-links` sidecar, free Helius keys only).

**Controls:** `./livectl.sh` (V1F bot), `./livectl-fp.sh` (fp bot), `./livectl-whale.sh` (whale bot): `status`, `stop`,
`pause`, `resume`, `start` (+ the start phrase, typed by Aiden only). Config: `.env`, `.env.fp`, `.env.whale` (600 root,
never committed). Deploy / rollback notes: `research/live/{FPLIVE,WHALE,WHALEC2,WHALEK,FIXCUT}_DEPLOY.md`.

**Helius keys:** trading uses the main key in the `.env*` files; research, rugrec and the link sidecar use only the free
keys (`secrets/helius_free2.key`, `secrets/helius_free3.key`, the viewer's key). Never pump-feed's key.

**Source control:** commit after every built + tested + parity-checked change; tag every live deploy
(`live-fp-20261203`, `live-whale-k3-20261207`). `.gitignore` keeps secrets, keys, wallets, backups, data and big
outputs out. Remote: `git@github-aiden:aiden20613/pump-slot2-sniper.git` (deploy key) once set up.

**Research map (newest):** `research/whale` (whale-ride), `research/whaleexit` (exits per whale group: no gain;
trusted whale), `research/walletlink` (+ `pit/`: creator-whale links, c2), `research/fplink`, `research/link_all`,
`research/link_f1fac` (link inputs in models: none pass), `research/nov18` (18 Nov drop fixes), `research/buyseq`,
`research/facgate`, `research/facspec`, `research/rwfix`, `research/traps`, `research/paper1`.

---

# aiden-paper: paper-trading bot for pump.fun (PAPER ONLY)

No keys, no wallet, no transactions. It reads pump-feed, scores every new normal SOL launch with six LightGBM models
(the fifth, `ens`, is itself the mean of 5 boosters; the sixth, `fp`, adds the operator-fingerprint group form) and
writes what a 0.1 SOL buy would have made.

**Data:** everything (training table, cutoffs, warm state) comes from pump-feed's own recordings
(`/root/pump-feed/data/frames/<day>/relay-HH.ndjson.gz`, never the `.fill` files), replayed by this bot's own engine.
There is no skadoosh dependency (no facts, parquet, replay code or wallet lists). The skadoosh venv python
(`/root/skadoosh-pump/.venv/bin/python`) is only used as an interpreter for pandas / pyarrow / lightgbm.

## How it works
1. **Feed:** pump-feed's socket (`/root/pump-feed/data/feed.sock`). Events are decoded from the logs.
2. **Features:** the research features (`clf_baseline.py`, `clf_template.py`, `clf_shape.py`, and the copy/theme inputs
   of `pf_tests.py`). They are updated as slot-0/1 trades arrive, so the decision itself is a lookup (about 1 µs). When
   launches decided meanwhile change a pending launch's window counts, the bot patches those counts and re-scores only
   the models that use them. The result is bit-identical to a full recompute (checked with `AIDEN_NO_PATCH=1`).
   The copy/theme inputs and the weather depend only on the name and the history, so they are computed once, at the create.
3. **Decision** at the end of slot 1: the moment any line with slot >= launch slot + 2 arrives.
   - Models: `base` (27 inputs), `template` (36: + the rug-template inputs), `shape` (49: template + 13 pattern-shape /
     repeat-wallet inputs), `copy` (60: shape + 11 copy/theme inputs, below), `ens` (below) and `fp` (81: copy + the 21
     fingerprint group-form inputs, below).
   - A model buys when its score is >= its cutoff, the 98th percentile of its scores on the previous full UTC day
     (`ens`: the 99th, top 1% only; `fp`: the 98th, top 2%, like base/template/shape/copy)...
   - ... unless the **weather pause** is on (all models): see below.
4. **Paper fill** at the end of slot 2; **sell** at +30% / -20% / 2 min. Fees and 0.0006 SOL of transaction costs are
   included.
5. **History** (creator, name, wallet, template, shape, copy/theme, weather) learns each launch's result 150 s after it
   launches. Launches overlapping a recording hole (`gap`) never reveal a result.
6. **Daily learner** (`learner/daily.sh` -> `learner/daily.py`, pm2 `aiden-export`, 00:40 UTC), below.
7. **Startup:** load `models/state.bin` (v2: the engine's complete state at the end of the last learned day), replay the
   recorded frames since the state's end (a few seconds per hour of frames), then go live.

## The 5th model: `ens` ("copy A+B1", research `scratch/ab_test.py`, `pf/res_ab/summary.txt`)
- **Inputs:** exactly the copy model's 60 inputs (same order).
- **Busy gate:** only launches with `s_buy_sol + dev_sol >= 0.5` (creator + others put >= 0.5 SOL in by slot 1, about
  half of the launches) are scored; the others get no score (`null` in decisions.jsonl) and are never bought.
- **Training** (learner/daily.py): the copy model's rows (days < LAST, gap launches and launches re-created later
  excluded) restricted to busy launches; 5 LightGBM regressions with seeds 1, 2, 3, 4, 5, otherwise copy's parameters
  and 300 rounds. Files `ens_1.txt` .. `ens_5.txt`.
- **Score** = the plain mean of the 5 predictions (summed in order then / 5, as `np.mean(axis=0)`: bit-equal).
- **Top 1% only:** `cutoff` = `cutoff_q99` = the 99th percentile of LAST's scores over ALL its in-scope launches,
  non-busy counting as -inf (-1e9): about 1% of all launches, ~160-170 a day before the weather pause.
- The weather pause applies to it like the others. Its decisions / trades / paused / state.json entries use the key
  `ens`. Like the other models it is scored speculatively as slot-0/1 trades arrive (the decision stays a lookup).
- meta.json: `models.ens` = `{files, file (= files[0]), features, seeds, busy_min, cutoff, cutoff_q99, ...}`. A meta.json
  without `ens` = no ens model (score null, never buys); the old binary ignores `ens`.
- state.bin is unchanged (v2): per-model arrays are stored for the first 4 models only (states come from `--no-models`
  replays; loaded speculative scores are recomputed).

## The 6th model: `fp` (operator fingerprint, research `scratch/fp_extract.py` + `fp_tail.py`, `pf/res_fp/fp_summary.txt`)
- **Inputs:** the copy model's 60 + 21 "group form" inputs: for each of 3 keys, `<key>_n6h`, `_n1h`, `_ret6h`,
  `_crash6h`, `_fast6h`, `_ret1h`, `_known6h`. Not the bundle-layout inputs themselves (only as parts of `k_lay`).
- **Keys** (from the create's `transactionNotification`, which pump-feed relays for every create, and the slot-0/1
  trades):
  - `k_ix` = the top-level instruction tokens joined by `>` (`P`+first 2 data bytes for pump.fun, `Cp` / `Cl` compute
    price / limit, `St` system transfer, `A`/`T`/`Z`/`S`/`X` + the parsed type's first 6 letters, ...); `?` without the
    transaction;
  - `k_full` = `k_ix | floor(log2(cu_price + 1)) | floor(log2(tip / 1000 + 1)) | alt | n_signers` (tip = every top-level
    system transfer; alt = message.addressTableLookups non-empty; no transaction: `?|0|0|-1|-1`);
  - `k_lay` = `round(dev_sol + payer_buy * payer_not_creator, 2) | min(bw5, 12) | min(mtx_max, 6)`: payer = account 0,
    payer_buy = SOL bought by the create transaction itself, bw5 = distinct non-creator, non-payer wallets buying in the
    create slot within 5,000 µs of the create's receive time (create tx excluded), mtx_max = the most distinct such
    wallets in one transaction over slots 0-1. Only trades that came in logs lines count (as the research read them).
- **Group form** (per key): `n6h` / `n1h` = launches of the group before this one (by (ts, slot), ties in create order;
  gap launches included); results = `clip(ret, -1, 1)` and fastdump (stop loss within 5 s) of the group's non-gap
  launches revealed (ts + 150 s) in the last 6 h: `ret6h`, `crash6h` (< -0.4), `fast6h` (>= 3 of them), `ret1h`
  (>= 3 in the last hour), `known6h` = their count.
- **Live:** a launch enters its groups at its decision (decision-time keys); at its finalize (ts + 150 s: all its
  slot-0/1 trades and its transaction have arrived) the keys are recomputed and its entry moved if they changed, and
  its result is filed under the final keys (= the research's). The inputs are computed speculatively with the others
  (group-window changes since are tracked, so the decision stays a lookup or a small patch).
- **Live vs research** (the research read the complete recordings): a launch's own keys are its decision-time keys
  (create transaction not arrived yet: `k_ix` / `k_full` = `?`; a slot-0/1 trade arriving after the decision can
  change `k_lay`), and a group launch decided / moved / finalized after this decision is not counted yet. On 11-18
  this moved the group-form inputs of a small share of launches (see `parity/fp/parity_1118.txt`).
- **Training** (learner/daily.py): like copy (one LightGBM, seed 1, 300 rounds, days < LAST, gap / re-created
  excluded); `cutoff` = 98th, `cutoff_q99` = 99th percentile of LAST's scores. meta.json `models.fp` (absent = no fp
  model: score null, never buys; the older binaries ignore it). The weather pause applies.

## The 11 copy/theme inputs (pf_tests.py)
Presence counts at launch time (launches seen before this one, by launch timestamp); results only count 150 s after a
launch (`clip(ret, -1, 1)`; gap launches never reveal).
- **Copy** key = the lowercase name with everything but `[a-z0-9]` removed (none if empty; then the 6 `cp_*` are null):
  `cp_n_15m`, `cp_n_1h` (same-key launches in the last 15 min / 1 h), `cp_first_age_m` (minutes since the first one in
  the last 24 h, 0 if none), `cp_best_1h` (best revealed result in the last hour), `cp_ret_1h` / `cp_crash_1h` (mean
  result / share < -0.4, >= 2 revealed).
- **Theme** words = distinct `[a-z0-9]{3,}` runs of the lowercase name minus a stop list (the, and, for, coin, token,
  pump, sol, meme, inu, official, ...). Over the words: `th_n_1h` (the most launches any word had in the last hour),
  `th_trend` (that word's 1 h count / max(its 24 h count / 24, 0.5)), and over words with >= 5 results revealed in the
  last hour: `th_good_1h` (max share > +0.25), `th_ret_1h` (max mean), `th_crash_1h` (crash share of the word with the
  most launches in the last hour).

## Weather pause (all models)
`crash30` = the share of launches whose result was revealed in the last 30 minutes (reveal = launch ts + 150 s, gap
launches excluded) with ret < -0.4, measured at the launch timestamp; it needs >= 20 such launches (else null: no pause).
If `crash30 >= weather_theta` (`models/meta.json`, default 0.054 = the research's 90th percentile, changeable without a
rebuild: the bot hot-reloads meta.json; absent = no pause) no model buys.
- `decisions.jsonl`: `buy` = real buys (after the pause), `buy_raw` = what would have been bought without it, `weather`
  = `{crash30, n, paused}`.
- `trades.jsonl`: real buys only. `paused.jsonl`: the buys the pause skipped, with their hypothetical result (same
  fields + `paused`, `weather`), to measure what the pause saved.
- `state.json`: `weather` = `{theta, crash30, n, paused_now, paused_decisions, paused_buys, paused_closed,
  paused_net_sol}` (per model).

## Daily learner (pump-feed pipeline)
`aiden-export` runs `learner/daily.sh` at 18:40 server time (CST) = 00:40 UTC: pump-feed's UTC day is complete at
00:00 UTC. (Under daylight saving 18:40 CDT is 23:40 UTC; daily.py then waits until 00:40 UTC.) Capped at
CPUQuota=400%, MemoryMax=8G, nice 19. LAST = yesterday (UTC). A full run (1 day replayed + 11 boosters trained: base, template, shape, copy, fp, ens x 5) takes about 2 min 10 s, peak RSS about 4.4 GB (resume run of 11-18 under the caps, `parity/fp/resume_proof.txt`).
1. **Replay** with the bot's engine (`--research --no-models`): from the newest saved state
   `pipeline/states/state-S.bin` it replays the relay files of days S+1..LAST plus the first 10 min of LAST+1 (so
   LAST's last launches get their 150 s outcome), saving the state at the end of each day. About 1 min a day. Without
   a usable state (or `--cold`) it replays everything from 2026-10-09 (about 30 min). A state saved at a day's end
   followed by the next day's files gives exactly a continuous cold replay: checked byte for byte
   (`parity/v2/resume_proof.txt`).
2. **Launch table:** `pipeline/launches/<day>.parquet`, one row per launch: the 81 inputs, `crash30` / `wx_n`, the
   outcome (`ret`, `why`, `secs`, `gap`, `crash`, `hole`, ...), `mint`, `name`, `symbol`, `creator`, `ts`, `slot`, and
   the fingerprint fields at finalize (`fp_has_tx`, `fp_tx_at_decision`, `k_ix`, `fp_cu_price`, `fp_tip`, `fp_n_tip`,
   `fp_alt`, `fp_n_signers`, `payer_not_creator`, `payer_buy`, `bw5`, `mtx_max`, `k_lay`, `k_lay_dec`,
   `gf_moved_ix/full/lay`, `gf_gen_dec/fin`), all from the engine's research output (no separate parser).
   A resume needs a state with the fp section and tables with the fp columns (else it replays from further back / cold).
3. **Train** the 4 models + `fp` on days < LAST (gap launches and launches re-created later excluded), LightGBM regression on
   clip(ret, -1, 1), pf_tests.py parameters, 300 rounds, seed 1, 4 threads; and `ens`: the same rows, busy launches only,
   seeds 1..5.
4. **Cutoffs** from LAST's scores (same exclusions): `cutoff` = 98th percentile, `cutoff_q99` = 99th (read by the viewer);
   `ens`: cutoff = cutoff_q99 = 99th percentile over all launches (non-busy = -inf).
5. Writes `models-next/` (`base.txt template.txt shape.txt copy.txt fp.txt ens_1..5.txt meta.json state.bin`, state = end of LAST), then
   installs it into `models/` (tmp + rename, meta.json last). The bot hot-reloads the models; it reads state.bin at its
   next start. `learner/daily.py --help` for options (`--last`, `--out`, `--cold`, `--force`, no `--install`).
`learner/export.py` (the old skadoosh-facts learner) is no longer used.

## state.bin
- **v2** (`AIDST002`, `src/snap.rs`): the engine's complete state at a replay position: creators, names, wallets,
  template / shape / coarse-shape / repeat-wallet windows, copy/theme and weather windows, pending reveals, launches in
  flight (trades, decision), queues, orphan trades, recording holes. Maps are written sorted (same state, same bytes).
  Written by `aiden-paper --replay ... --save-state DAY=PATH` at the end of a UTC day.
- **fp extension section** (after v2's `END2`: `FPGF0001` ... `END3`): the fp group windows (presence + results per key
  kind, the change log, the generation, the sweep time) and the per-launch / per-orphan fields v2 lacks (create-tx
  fingerprint, per-trade signature / receive µs / logs flag, the fp part of the speculative and decided inputs). The v2
  part is unchanged (its feature arrays hold the first 60 inputs), so older binaries still read these states (they stop
  at `END2`); a state without the section loads with empty fp windows (a warning; they fill over 6 h).
- v1 (`AIDST001`, the old export.py's history) still loads (older backups).

## Engine flags (src/main.rs)
`--replay FILES` (deterministic replay), `--models DIR`, `--state FILE` (default MODELS/state.bin), `--out DIR`,
`--stop-after-us N`, `--cold` (empty history), `--no-models`, `--research` (write `launches.jsonl.gz`) /
`--research-full` (+ all_creates, early_buyers, paths), `--save-state DAY=PATH`, `--socket PATH` (feed socket),
`--frames DIR` (recordings for the catch-up), `--no-catchup`, `--exclude-wallets JSON`. Live (no `--replay`) behaves as
before, plus the copy model and the weather pause.

**Other nightly learners (for the stopped V1F bot `aiden-live`; their pm2 apps were deleted on 7 Dec, definitions kept in
`ecosystem.config.js`):** `learner/f1_daily.sh` (F1, `models-live/f1.*`), `learner/rug_daily.sh` (rug model),
`learner/fac_daily.sh` (factory detector, `models-live/fac.*`), `learner/f1fix_daily.sh` (V1F, `models-live/f1fix.*`).
Restart them (`pm2 start ecosystem.config.js --only aiden-f1,aiden-rug,aiden-fac,aiden-f1fix`) before restarting V1F.

## Files
- `data/trades.jsonl`: every real paper trade (model, entry, exit, reason, net SOL). `data/paused.jsonl`: buys skipped
  by the weather pause, with their hypothetical result.
- `data/decisions.jsonl`: every scored launch (score / cutoff / buy / buy_raw per model, weather, the 81 inputs).
- `data/state.json`: counters, P&L per model, weather, latency.
- `models/`: `base.txt`, `template.txt`, `shape.txt`, `copy.txt`, `fp.txt`, `ens_1.txt`..`ens_5.txt`, `meta.json`,
  `state.bin` (v2 + fp section).
- `pipeline/`: `states/` (the newest daily states), `launches/` (the launch table).
- `parity/v2/`: the v2 parity checks (`parity_v2.py`, `ident_cmp.py`, their outputs, `PASS`).
- `parity/fp/`: the fp parity checks (`replay_both.sh`, `parity_fp.py`, `parity_1118.txt`, `resume_proof.txt`, `PASS`).
- `parity/ens/`: the ens parity checks (`replay_both.sh`, `parity_ens.py`, `parity_1118.txt`, `PASS`).
- `switch_to_fp.sh`: the switch to 6 models (backup + rollback script in `backup/switch-fp-<time>/`).
- `switch_to_ens.sh`: the switch to 5 models (backup + rollback script in `backup/switch-ens-<time>/`).
- `switch_to_v2.sh`: the switch to v2 (backup + rollback script in `backup/switch-v2-<time>/`).
- Older: `parity/parity-1117*.txt`, `switch_to_next.sh`, `learner/export.py`, `learner/parity.py` (skadoosh era).

## pm2
```
pm2 logs aiden-paper
pm2 logs aiden-export
pm2 stop aiden-paper aiden-export      # stop
pm2 restart aiden-paper                # restart (loads models/state.bin, re-runs the catch-up)
```

## Known differences from the Python research
- Same-second ties use arrival order; the research's pandas order there is (ts, slot). This can move presence counts
  (`tpl_n_*`, `shp_n_*`, `csh_n_1h`, `cr_prev`, `nm_prev`, `cp_n_*`, `th_*`) and the order of a mean's terms
  (last-bit differences).
- Copy/theme presence is counted at the create: a launch whose create arrives after a later-timestamped one is not
  counted for it (the research sorts by ts). Launches the research drops as re-created (a create seen twice, days
  10-26..11-02) are counted here.
- Fingerprint inputs are missing when the launch's full transaction arrives after the decision (about 0.05%).
- fp group form: see "Live vs research" above. On 11-18 (parity/fp): all 81 fp inputs bit-equal to the research on
  99.74% of launches; the 43 others (0.26%) are all live timing: 14 creates whose full transaction arrived after the
  decision (own k_ix / k_full `?`), 29 + 8 launches of a group one of those sat outside of until its finalize, 1 late
  slot-0/1 trade (k_lay).
- Decision processing (replay of 11-18, line read -> decided): p50 0.7 µs, p99 56 µs with fp (29.6 µs before): when a
  same-group launch was decided on the same line just before, the group counts are patched and fp re-scored.

## Live trading (aiden-live binary, three bots)
One binary (`src/live/`) runs three pm2 apps with different env files: `aiden-live` (`.env`, F1/V1F, stopped),
`aiden-live-fp` (`.env.fp`, `LIVE_MODEL=fp`) and `aiden-live-whale` (`.env.whale`, `LIVE_MODEL=whale`, binary in
`target-whale/`). Each ships in DRY RUN until Aiden types its start phrase. aiden-paper is unchanged and never reads
these files. See `LIVE_README.md` (V1F/F1 details, controls, deviations) and the deploy notes in `research/live/`.
