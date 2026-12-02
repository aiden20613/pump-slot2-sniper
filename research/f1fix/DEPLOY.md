# F1FIX ('V1F': F1 + 18 bait inputs + factory history inputs) — deploy and rollback

Built in `target-f1fix/` (commit: `git log --oneline -3`). NOT deployed. The running aiden-live (target-live/ = target-stack
build 095f44a, fingerprint ec8af34449921b06) is untouched. A binary copied into target-live/ goes live on ANY later restart.
Deploy only after the backtest passes AND Aiden says go.

## What it does
- New .env key `F1FIX_MODEL=0|1` (default 0). Needs LIVE_MODEL=f1.
- 1: the F1FIX model (models-live/f1fix.txt + f1fix.json, nightly learner/f1fix_daily.py) scores every launch at the end of
  slot 1 and its own q98 cutoff (LIVE_RULE q99: its q99) decides the buy instead of F1's. Size tiers (by its margin, same
  edges/mults), fp stack 'purple' (fp agreement as now), exits, max open, vetoes: unchanged. Rug/factory models (if on)
  keep F1's score as their input (as trained). F1FIX_MODEL=1 with no model loaded = no buys (fails closed, ALERT).
- 0: the f1fix score is only logged on every F1 pick (decisions.jsonl `f1fix: {on, score, cut, cut_q98, pick, model_day}`,
  plus `f1_score`); state.json has an `f1fix_model` block.
- Inputs: F1's 97 + 18 new from the factory index (src/live/facmodel.rs `new_inputs`, warmed from frames at start like the
  factory index) + the factory index's 31 history inputs (computed even with FAC_MODEL=0).

## Fingerprints (live .env today)
- F1FIX off (key absent or 0): **ec8af34449921b06** = unchanged (a restart keeps the session).
- F1FIX_MODEL=1: **694b17d48a72bc25** (session ends: Aiden types start + phrase).
- The OLD binary refuses the F1FIX_MODEL key: swap the binary before adding it.

## Model files
`learner/f1fix_daily.py --install --last DAY --no-wait` writes models-live/f1fix.txt + f1fix.json (sha256 inside);
f1.* / fac.* / rug.* untouched. Installed now: model day 2026-12-01 (trading day 2 Dec). It needs pipeline-fac/cache
covering LAST (= tonight's aiden-fac run), ~2.2 min, ~4.7 GB, 1 thread.
**Before switching on for a new UTC day, make sure models-live/f1fix.json `model_day` = yesterday** (run the trainer by hand
under caps if the nightly app is not running yet):
```
cd /root/aiden-bot && systemd-run --scope --quiet -p CPUQuota=400% -p MemoryMax=8G nice -n 19 learner/f1fix_daily.sh --last $(date -u -d yesterday +%F) --no-wait
python3 -c "import json;print(json.load(open('models-live/f1fix.json'))['model_day'])"
```

## Nightly pm2 app (prepared, NOT started) — add to ecosystem.config.js apps[] at deploy
```js
    {
      // Nightly F1FIX model (learner/f1fix_daily.sh) for aiden-live F1FIX_MODEL: after aiden-fac (it waits for the factory
      // model of LAST, whose cache it reads). ~2-3 min, peak ~4.7 GB.
      name: "aiden-f1fix",
      cwd: ROOT,
      script: "/usr/bin/systemd-run",
      args: ["--scope", "--quiet", "-p", "CPUQuota=400%", "-p", "MemoryMax=8G", "/usr/bin/nice", "-n", "19",
             "/bin/bash", `${ROOT}/learner/f1fix_daily.sh`],
      interpreter: "none",
      cron_restart: "58 18 * * *",
      autorestart: false,
      env: { OMP_NUM_THREADS: "1" },
      out_file: `${ROOT}/logs/aiden-f1fix.log`,
      error_file: `${ROOT}/logs/aiden-f1fix.log`,
      merge_logs: true,
      time: true,
    },
```
then `pm2 start ecosystem.config.js --only aiden-f1fix && pm2 save` (runs once at start: prints 'already holds ... nothing to
do' when current). Without it the model goes stale after one day.

## Deploy (only on Aiden's go; nothing held)
```
cd /root/aiden-bot
./livectl.sh pause                                     # no new buys
# poll every 3 s (<= 3 min) until 'open positions: 0'; if not reached: ./livectl.sh resume and abort
./livectl.sh status | grep 'open positions'
cp -p target-live/release/aiden-live backup/aiden-live-pre-f1fix.bin
cp target-f1fix/release/aiden-live target-live/release/aiden-live.new && mv target-live/release/aiden-live.new target-live/release/aiden-live
cp -p .env backup/env-$(date -u +%Y%m%dT%H%M%SZ).bak
printf 'F1FIX_MODEL=1\n' >> .env
stat -c '%a %U' .env                                   # must print: 600 root
PID=$(pm2 pid aiden-live); python3 tools/recover_trades.py $PID apply; ls -l /proc/$PID/fd | grep -c deleted   # 0
./livectl.sh resume                                    # the PAUSED file survives restarts: resume BEFORE the restart
pm2 restart aiden-live; sleep 75
grep 'F1FIX model loaded' logs/aiden-live.log | tail -1   # 'ON: decides the buys', model day = yesterday
./livectl.sh status    # mode DRY RUN, fingerprint 694b17d48a72bc25, not live only because of the session fingerprint
# + add/start the aiden-f1fix pm2 app (above)
```
Then Aiden runs `./livectl.sh start` and types the phrase himself.
(OFF-first variant that keeps the session: append `F1FIX_MODEL=0` instead; later set 1 -> `./livectl.sh reload` -> start + phrase.)

## Check after the first hour
- decisions.jsonl: rows with `f1fix.on == true`, `score` = f1fix score, `f1_score` = old F1; buys' `cut` ~ f1fix cutoff.
- `grep -c 'ALERT: F1FIX' logs/aiden-live.log` = 0; buys/hour similar to F1 (~same 2% rule).

## Turn off / rollback
- Off (keeps the new binary): back up .env, set `F1FIX_MODEL=0` -> `./livectl.sh reload` -> fingerprint back to
  ec8af34449921b06 -> `./livectl.sh start` + phrase.
- Full rollback: pause -> 0 open -> remove the F1FIX_MODEL line from .env (the old binary refuses it) ->
  `cp backup/aiden-live-pre-f1fix.bin target-live/release/aiden-live.new && mv target-live/release/aiden-live.new target-live/release/aiden-live`
  -> recover_trades -> resume -> `pm2 restart aiden-live` -> start + phrase. `pm2 stop aiden-f1fix` (files in models-live are
  ignored by the old binary).

## Parity / checks (research/f1fix/live/)
- cmp_matrix.py: trainer matrix vs research X.npy: identical except 167 of 142M cells (nmf_n60/syf_n60: the research's own
  unstable tie order in feats2.py, old days).
- exact_check.py: trainer code on the research matrix = research V1F seed 1 exactly (max diff 0, same cutoff).
- cmp_trainer.py: installed model vs research V1F seed 1 on 2 Dec: picks 142 vs 155, 134 shared, same decision 99.52%
  (1 Dec model: 180 vs 178, 158 shared, 99.77%) — caused only by the 167 cells (like a different seed).
- run_replay.sh + cmp_replay.py (2 Dec, 6046 launches): fp 81 / fast 16 / new 18 inputs 100% equal, factory 31 97% rows
  exact (rest: 3e-16 sum order, 2 missing create-tx payer flags), Rust score == Python model (max diff 0), picks 142 = 142.
- f1fix_smoke.sh: dry smoke beside live (scratch paths, throwaway key, LIVE_SEND=0, F1FIX_MODEL=1).

## Known differences / limits
- Production trains ONE seed (1) nightly; the backtest averages 4 seeds. The production input pipeline differs from the
  research matrix in 167 cells, so its model is not bit-identical to research seed 1 (≈ another seed).
- 00:00 UTC to the nightly install (~01:00 UTC) the previous night's model scores (same as F1 today).
- Rows decided before the 2 Dec 12:57 UTC research cut only; 1 Dec replay not run (skipped for speed).
