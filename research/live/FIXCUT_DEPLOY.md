# F1FIX_FIXED_CUT: fixed V1F buy line (deploy notes)

Built in `target-fixcut/` (commit: `git log --oneline -1`), NOT deployed. The running aiden-live (target-live/ =
target-f1fix, commit 8ea00d4) is untouched. Approved by Aiden 3 Dec; he switches at 00:00 UTC.

## What it does
- `.env` key `F1FIX_FIXED_CUT` (float, default 0).
- 0 / absent: current behaviour. The V1F (F1FIX) buy line is models-live/f1fix.json's dynamic cutoff (q98 of the previous
  day's scores, changes every night: 0.014 -> 0.039 after the bait days). Not serialized: fingerprint unchanged
  (`dbcad40668a5d611` with the 3 Dec live .env, verified with the built binary on a copy of .env).
- > 0 (e.g. 0.025) with `F1FIX_MODEL=1` and `LIVE_RULE=q98`: the buy line is this fixed value:
  - pick: buy iff V1F score >= 0.025 (vetoes, max open, weather etc. unchanged);
  - tier margin: score - 0.025 (same SIZE_TIER_EDGES 0.0065/0.0155/0.0292/0.0549 and mults 0.5/1/1/1/2).
  - fingerprint with the 3 Dec live .env + `F1FIX_FIXED_CUT=0.025`: **`94d1f3ef25296e0c`** (ends the session: start + phrase).
- `LIVE_RULE=q99`: the fixed line is IGNORED (q99 keeps f1fix.json's cutoff_q99); status says "ignored".
- `F1FIX_MODEL=0`: nothing decides by it; it only sets the line of the logged shadow pick.
- Allowed values: 0 or (0, 0.5]; anything else is refused at start / RELOAD.
- The fixed line does not depend on the nightly model, so it holds from 00:00 UTC even while the previous night's V1F
  model is still loaded (until ~01:01 UTC).

## Logs / status
- decisions.jsonl `f1fix`: `cut` = the line used (0.025 when fixed), `cut_q98` = the model's dynamic q98, `fixed` true/false,
  `pick` = score >= line, `score`, `model_day`. Top-level `cut` = the line used (as before: the decision's bar),
  top-level `cut_q98`/`q98` = the model's q98 (unchanged meaning). Compare dynamic vs fixed later with `f1fix.cut_q98`.
- state.json `f1fix_model`: + `cutoff_q98`, `line`, `fixed`, `fixed_cut`, `line_text`.
- `./livectl.sh status`: new line `V1F line: fixed 0.025 (model q98 0.0390), model day ...` or `V1F line: dynamic q98 0.0390`.
  (livectl.sh is already updated in the repo; with the OLD binary it shows `dynamic q98 0.0390` from the old state block.)
- Start-up log: `aiden-live: F1FIX (F1FIX_MODEL=1) buy line: ...`; model-load log line adds `buy line ...`.
- `f1-replay --f1fix-dir D --f1fix-cut X`: f1fix rows get `line`, `fixed`, `pick`, `mult` (same cfg functions as the trader).

## Option A: OFF-first (recommended; deploy the binary now, session kept, at 00:00 only .env + reload + phrase)
Now (any time, nothing held, no .env change):
```bash
cd /root/aiden-bot
./livectl.sh pause                                     # no new buys
# poll every 3 s (<= 3 min) until 'open positions: 0'; if not reached: ./livectl.sh resume and abort
./livectl.sh status | grep 'open positions'
cp -p target-live/release/aiden-live backup/aiden-live-pre-fixcut.bin
cp target-fixcut/release/aiden-live target-live/release/aiden-live.new && mv target-live/release/aiden-live.new target-live/release/aiden-live
cmp target-live/release/aiden-live target-fixcut/release/aiden-live && echo SAME
target-live/release/aiden-live fingerprint | tail -1  # must print dbcad40668a5d611 (= status fingerprint: session kept)
PID=$(pm2 pid aiden-live); python3 tools/recover_trades.py $PID apply; ls -l /proc/$PID/fd | grep -c deleted   # 0
./livectl.sh resume                                    # the PAUSED file survives restarts: resume BEFORE the restart
pm2 restart aiden-live; sleep 75
./livectl.sh status    # mode LIVE (session kept), fingerprint dbcad40668a5d611, 'V1F line: dynamic q98 0.0390'
```
At 00:00 UTC (Aiden; only the .env line + reload + phrase):
```bash
cd /root/aiden-bot
cp -p .env backup/env-$(date -u +%Y%m%dT%H%M%SZ).bak
printf 'F1FIX_FIXED_CUT=0.025\n' >> .env
stat -c '%a %U' .env                                   # must print: 600 root
./livectl.sh reload                                    # applies when nothing is held (else at the next empty moment)
./livectl.sh status    # 'V1F line: fixed 0.025 (model q98 ...)', fingerprint 94d1f3ef25296e0c, mode DRY RUN (session fingerprint)
./livectl.sh start     # Aiden types the phrase himself
```

## Option B: all at once (binary + key, e.g. at 00:00)
```bash
cd /root/aiden-bot
./livectl.sh pause
# poll every 3 s (<= 3 min) until 'open positions: 0'; if not reached: ./livectl.sh resume and abort
./livectl.sh status | grep 'open positions'
cp -p target-live/release/aiden-live backup/aiden-live-pre-fixcut.bin
cp target-fixcut/release/aiden-live target-live/release/aiden-live.new && mv target-live/release/aiden-live.new target-live/release/aiden-live
cp -p .env backup/env-$(date -u +%Y%m%dT%H%M%SZ).bak
printf 'F1FIX_FIXED_CUT=0.025\n' >> .env
stat -c '%a %U' .env                                   # must print: 600 root
PID=$(pm2 pid aiden-live); python3 tools/recover_trades.py $PID apply; ls -l /proc/$PID/fd | grep -c deleted   # 0
./livectl.sh resume
pm2 restart aiden-live; sleep 75
grep 'buy line' logs/aiden-live.log | tail -2         # 'fixed 0.025 (model q98 ...)'
./livectl.sh status    # 'V1F line: fixed 0.025 (model q98 ...)', fingerprint 94d1f3ef25296e0c, DRY RUN (fingerprint reason only)
./livectl.sh start     # Aiden types the phrase himself
```
Note: the OLD binary refuses the unknown key F1FIX_FIXED_CUT on RELOAD/restart: never add the key before the new binary runs.

## Check after the first hour
- decisions.jsonl rows: `f1fix.fixed == true`, `f1fix.cut == 0.025`, buys have score >= 0.025; `f1fix.cut_q98` = model q98.
- More buys than the dynamic 0.039 line (2 Dec replay: 314 vs 231 picks/day; 3 Dec 01:06-10:00: 89 vs 68).

## Turn off / rollback
- Back to dynamic (keeps the new binary): back up .env, set `F1FIX_FIXED_CUT=0` (or delete the line) -> `./livectl.sh reload`
  -> fingerprint back to dbcad40668a5d611 -> `./livectl.sh start` + phrase.
- Full rollback: pause -> 0 open -> remove the F1FIX_FIXED_CUT line from .env (the old binary refuses it) ->
  `cp backup/aiden-live-pre-fixcut.bin target-live/release/aiden-live.new && mv target-live/release/aiden-live.new target-live/release/aiden-live`
  -> recover_trades -> resume -> `pm2 restart aiden-live` -> status (fingerprint dbcad40668a5d611; session kept).

## Tests / parity / smoke (research/live/fixcut/)
- `cargo test --release --bin aiden-live`: 48 passed (4 new: off keeps the fingerprint / line = model cut / q99 ignores it;
  fixed picks iff s >= 0.025 and the tier margin from 0.025; .env keys + validation; .env.example has every key).
- parity_1202.txt (run_replay.sh + parity.py, 2 Dec relay, models-live of 3 Dec = model day 2 Dec, i.e. IN-SAMPLE scores:
  rule parity only): 14583 decisions; V1F scores identical in fixed / dynamic / old binary (max diff 0); fixed 0.025:
  replay picks 314 = research rule s >= 0.025 picks 314, 0 pick and 0 tier mismatches; dynamic (0): 231 = s >= 0.038991
  (old rule), 0 mismatches; all 231 dynamic picks are also fixed picks (+83 extra); tier mix x0.5/x1/x2 fixed 46/185/83
  vs dynamic 31/131/69.
- live_vs_replay_1203.txt (3 Dec 01:06-10:00 UTC, exactly the live models): 69/69 live V1F scores = replay (max diff 0);
  replay picks at the dynamic 0.0390 = 68 = live want 68; at fixed 0.025: 89.
- smoke.txt: fixcut_smoke.sh dry runs beside live: 0.025 for 12 + 16 min (fingerprint 94d1f3ef25296e0c, status line
  'fixed 0.025 (model q98 0.0390)', ~245 live decisions, none >= 0.025 in that quiet hour (live logged none >= 0.039
  either), no errors); then 0.001 for 9 min to force the buy path: 4 dry buys, all below the dynamic 0.039, every
  decision's line/pick/want = the fixed rule, sizes = SIZE_SOL x tier of (score - fixed line), 0 mismatches.
