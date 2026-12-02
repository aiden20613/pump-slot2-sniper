# STACK_FP (fp stack, rule R2aF) — deploy and rollback

Built in `target-stack/` (commit: see `git log --oneline -3`). NOT deployed. The running aiden-live (target-live/,
fingerprint 3df45b16e614ecd7) is untouched. A binary copied into target-live/ goes live on ANY later restart.

## What it does
When F1 buys a coin (after the factory veto) and fp also picks it (engine fp score >= fp's q98 cutoff of yesterday =
`fp_score >= fp_cut_q98` in decisions.jsonl), a 2nd buy of STACK_FP_SIZE_SOL (0.0425, flat) goes out right behind the 1st.
- Each buy is its own position: own tokens, own sale, own P&L row in trades.jsonl (`"stack": {"leg": 1|2, "pair": id, ...}`).
- The 2nd buy needs its own free place under MAX_OPEN_POSITIONS (5), as eval.py's cap.
- Both legs sell at the same moment: leg 2's +30% / -20% are measured from leg 1's entry (the backtest gave the 2nd leg
  the same exit time as the 1st); the 120 s limit is the same anyway.
- Shared token account: a sale keeps the account while the other leg still holds tokens; when the coin's last leg is done
  a small CloseAccount transaction returns the rent (~0.002 SOL; cost ~0.000012 SOL). Restart recovery, the 6023 recount
  and the Jupiter (migrated coin) sale split the wallet's tokens per leg.
- fp score/cutoff missing = no 2nd buy. Every F1 pick logs `stack_fp: {on, fp_pick, leg2}` (shadow when off).

## Settings
- `STACK_FP=0|1` (default 0), `STACK_FP_SIZE_SOL=0.0425`. Off / 0.0425 = fingerprint unchanged (3df45b16e614ecd7).
- With STACK_FP=1 and today's other settings: fingerprint **994dfb57611f69b5** (session ends: start + phrase again).
- The OLD binary refuses the STACK_* keys: swap the binary before adding them.

## Deploy (only on Aiden's go; nothing held)
```
cd /root/aiden-bot
./livectl.sh pause                                     # no new buys
# poll every 3 s (<= 3 min) until 'open positions: 0'; if not reached: ./livectl.sh resume and abort
./livectl.sh status | grep 'open positions'
cp -p target-live/release/aiden-live backup/aiden-live-pre-stackfp.bin
cp target-stack/release/aiden-live target-live/release/aiden-live.new && mv target-live/release/aiden-live.new target-live/release/aiden-live
cp -p .env backup/env-$(date -u +%Y%m%dT%H%M%SZ).bak
printf 'STACK_FP=1\nSTACK_FP_SIZE_SOL=0.0425\n' >> .env
stat -c '%a %U' .env                                   # must print: 600 root
PID=$(pm2 pid aiden-live); python3 tools/recover_trades.py $PID apply; ls -l /proc/$PID/fd | grep -c deleted   # 0
./livectl.sh resume                                    # the PAUSED file survives restarts: resume BEFORE the restart
pm2 restart aiden-live; sleep 75
./livectl.sh status    # 'stack fp: ON, 2nd buy 0.0425 SOL ...', mode DRY RUN, fingerprint 994dfb57611f69b5,
                       # not live only because of the session fingerprint
```
Then Aiden runs `./livectl.sh start` and types the phrase himself.
Viewer: /root/aiden-viewer2/sizing.py already skips leg-2 rows for the paper-at-live-size display (backup
backup/viewer-sizing-pre-stackfp.py); it takes effect on the viewer's next restart (`pm2 restart aiden-viewer`, optional).

## Check after the first hour
- `grep -c '2ND BUY SENT' logs/aiden-live.log`, `grep 'CLOSE ACCOUNT' logs/aiden-live.log | tail` (each stacked coin: one close).
- trades.jsonl rows with `stack.leg == 2`: state closed, chain_net_sol present; status `accounts_to_close` back to 0.
- No `FOREIGN`, no `6023`/`CloseAccount failed` in the log.

## Turn off / rollback
- Off (keeps the new binary): set `STACK_FP=0` in .env (backup first) -> `./livectl.sh reload` (applies when nothing is
  held) -> fingerprint back to 3df45b16e614ecd7 -> `./livectl.sh start` + phrase.
- Full rollback: pause -> 0 open -> remove the STACK_* lines from .env (the old binary refuses them) ->
  `cp backup/aiden-live-pre-stackfp.bin target-live/release/aiden-live.new && mv target-live/release/aiden-live.new target-live/release/aiden-live`
  -> recover_trades -> resume -> `pm2 restart aiden-live` -> start + phrase.

## Known differences / limits (told to Aiden)
- Exit timing follows the backtest (both legs together), not a separate +30/-20 from leg 2's own (slightly higher) entry.
- Per-leg chain P&L: the account rent (~0.002 SOL) is paid by whichever leg's buy lands first and refunded to the leg that
  closes last, so a leg's chain P&L can be off by about ±0.002 SOL (the coin's total is exact).
- If aiden-live restarts between the two legs' sales, the empty account is not closed automatically (~0.002 SOL rent left;
  close it by hand with scratch/close_empty.py).
- The 2nd buy is quoted behind the 1st (slippage 15% on that price); if it lands later or fails, that is not in the backtest.
- viewer live.py 'paper vs live' pairs table keys live trades by mint (shows one leg per coin); totals elsewhere use all rows.
