# Rug study: all rug coins, every data source, rug types, causal features (28 Nov 2026)

Exploratory only (Aiden's order: watch all rugs → data inventory → behaviour/types → features; **no model built**).
Window: **26 Nov 12:00 → 27 Nov 12:00 UTC** (busy factory day). 15,840 SOL launches, **806 rugs** (ret < −0.4 under +30/−20/120 s, 5.1%).
Live bot in the window: 391 closed real trades, 86 on coins that rugged market-wide (−2.58 SOL).
Everything read-only; live bot untouched. 45.7k Helius calls on the three free keys (0 × 429). Stage files: `out/STAGE_1..3.txt`.

## 1. Data inventory (details: out/STAGE_1.txt)

```
source                       key fields                                              ready by           cost        history
relay logs (99% of lines)    TradeEvent: wallet, SOL, tokens, buy/sell, reserves;   live, ~57 ms into  free        9 Oct ->
                             CreateEvent: name/symbol/URI/creator; outer program;    the slot
                             trade events per tx (multi-wallet buy txs)
relay full create tx         signers, accounts, instruction order, launch tool,     +0.4 ms            free        9 Oct ->
                             CU limit/price, tips + tip accounts, ALT, ATA, buys
                             inside create, creator/payer SOL before/after, fee
launch tables (pipeline)     fp's 81 inputs + ret/secs (outcome = hindsight)         slot 1             free        9 Oct -> 27 Nov
F1 scores                    f1-replay of the live binary (~1.5 min/day)              slot 1             free        any day
Helius RPC (free keys)       creator history+funding, buyer wallet history,          create visible     1 call ea.  yes, but per-coin
                             token transfers / ATAs / closes, failed txs, holders    at 0.5 s; RTT     4/s/key     calls
                             NOW only (no as-of-slot holders)                        ~20 ms
token metadata (URI)         host (launch tool), description, twitter, website,      URI slot 0; JSON  free HTTP   URI yes; JSON/
                             image link; image bytes -> sha/dHash                    130 ms, image     <=5/s       image fetch now
                                                                                      245 ms (29/30 ok  (rugs delete
                                                                                      at age 0.2-2 s)   later)
pump.fun frontend-api-v3     /users/{w} profile; /coins-v2/user-created-coins/{w}   ~150 ms; coin      free HTTP   "now" values
                             count; /trades/...; /coins latest (coin listed ~3 s     itself ~3 s
                             after launch); /coins/{mint}, /replies = 404 now
Helius enhanced API          parsed history 100 txs/call incl. transfers             as RPC             100 credits  yes (too dear)
pump-feed frames-HH          every Helius message incl. FAILED txs                  live               free        yes
our records                  data-live trades/decisions, paper decisions (81 inputs) -                  free        24 Nov ->
```

Gaps: token transfers never reach the relay; no historical holders; early-buyer balances not recorded; metadata checked today is hindsight.

## 2. How rugs behave and their types (out/STAGE_2.txt, examples out/examples.txt)

- 99.6% of rugs are busy starts (≥ 8 SOL in the curve at slot 1; median 20.7 SOL, 10 buyers).
- Every rug is a one-slot cliff through the stop: the trigger slot ends at a median 0.38× entry, after 1.00× just before. 18% happen within 2 s, 55% within 10 s, 15% after 30 s. Little bait: only 16% pump +15% first.

```
type                                   rugs share  picks  live rug buys  live SOL  crash  sellers in  dev buy  SOL curve  buyers
                                                          (of 86)                 (med)  trig slot   (med)    slot 1     s0-1
F1 factory dump via transfer wallets    345   43%    52     58 (67%)     -1.72     10 s     30        0.99     20.9       11
F2 factory dump by slot-0-1 wallets     284   35%    22     19 (22%)     -0.58     10 s      8        3.36     20.7       10
S  single early-buyer exit               88   11%     5      5  (6%)     -0.16      4 s      1        0.00     16.0       5.5
D  dev dump                              74    9%     2      1  (1%)     -0.04    8.5 s      2       12.35     15.0       2
O  late-buyer selling / other            15    2%     3      3  (3%)     -0.07     16 s     13        0.99     10.1       7
```
Half-days (26 Nov pm / 27 Nov am): F1 203/142, F2 185/99, S 65/23, D 53/21, O 8/7.

RPC facts per type (weighted to the population):
```
                                   F1-type  F2-type  busy non-rug  pick non-rug
creator fresh (<= 2 txs)              84%      74%       62%          76%
creator funded <= 5 s before          65%      32%       29%          44%
creator funding (median SOL)          14.9      4.5       0.5          4.7
funder = an earlier RUG's creator     35%      11%       11%           6%
fan-out >= 10 transfer wallets
  by slot +1 (before our buy)         50%       1%       15%          16%
slot0-1 buyers with >= 50 old txs     94%      94%       92%          79%
```
The transfer wallets get their tokens in slot 0 (median), from the bundle wallets (never the creator), and sell 9-12 s later.

Examples (price × our slot-2 entry):
- **F1, little guy (GKNhsVpGfP5R…pump):** at slot 0 the dev buys 0.98 SOL and 3 txs each buy for 2-3 wallets (16.2 SOL in all). At slot 77 (16 s), 41 wallets that never bought sell 10.2 SOL in one slot, and the price drops to 0.36.
- **F1, Cash Inu (7KmVE1nH…pump, we bought it live):** one tx buys for 4 wallets. At slot 71 (15 s) the dev, 5 slot-0 wallets and 4 transfer wallets dump in one slot, down to 0.34.
- **F2, Jae (5rGLhXkM…pump, live):** at slot 4 (1 s), 5 slot-0 wallets sell 13.1 SOL, down to 0.36.

## 3. Features (out/STAGE_3.txt, full list out/sep_all.csv, table out/stage3_table.csv)

The populations are BUSY (4,113 launches with ≥ 8 SOL in the curve at slot 1, 19.5% rugs) and PICKS (F1 top 2%, 354 coins, 23.7% rugs). AUC|F1 measures separation inside groups with the same F1 score and the same SOL in the curve, so it shows information F1 doesn't already have. All of it is in-sample (1 day).

```
rank feature                                        ready         AUC busy AUC|F1 AUC pick cover  picks risky20% rug/ret vs rest  fake   inF1
 1 early wallets' earlier coins that rugged         slot 1          0.78   0.67   0.72    91%   46% / -1%  vs +2%            hard   no
 2 template crash share 6h (k_full_crash6h)         slot 1          0.79   0.67   0.73    92%   38% / +3%  vs  0%            medium YES
 3 same image bytes as an earlier rug (6h)          slot 1-2        0.67   0.63   0.66    32%   39% / -6%  vs +4%            easy   no
 4 creator last tx N s before create                slot 1 RPC      0.73   0.62   0.70    70%   35% / -6%  vs +3%            medium no
 5 creator funded N s before create                 slot 1 RPC      0.69   0.62   0.67    59%   33% / -6%  vs +3%            medium no
 6 creator funding amount                           slot 1 RPC      0.69   0.61   0.67   100%   38% / -6%  vs +2%            easy   no
 7 twitter link reused by earlier coins             slot 1 JSON     0.69   0.61   0.67    87%   36% / -7%  vs +4%            easy   no
 8 website reused by earlier coins                  slot 1 JSON     0.68   0.61   0.74    51%   40% / -7%  vs +9%            easy   no
 9 create tx fee / priority                         slot 0          0.62   0.60   0.67   100%   42% / -18% vs +5%            easy   no
10 creator pump.fun followers                       slot 1 API      0.67   0.60   0.59    15%   32% / -7%  vs +6%            easy   no
11 no tip/fee transfer in create tx                 slot 0          0.70   0.59   0.66   100%   31% / -2%  vs +8%            easy   ~tip
12 most buys packed in one tx s0-1 (mtx_max)        slot 1          0.70   0.58   0.75   100%   40% / -5%  vs +6%            medium no
13 creator SOL left after dev buy                   slot 0          0.61   0.58   0.71    71%   39% / -5%  vs +1%            easy   no
14 same-name copies 1h (cp_n_1h)                    slot 0          0.65   0.58   0.71    97%   43% / -16% vs +4%            easy   YES
15 slot0-1 buys on exact 0.01 SOL                   slot 1          0.59   0.57   0.72    97%   44% / -11% vs +2%            trivial no
16 same image link as an earlier rug                slot 1 JSON     0.61   0.57   0.63    93%   40% / -7%  vs +4%            easy   no
17 create tx compute units                          slot 0          0.67   0.56   0.66   100%   37% /  0%  vs +1%            easy   no
18 creator funded by an earlier rug's creator       slot 1 RPC      0.58   0.56   0.57    59%   28 picks: 54% rug, -18%      medium no
19 others' s0-1 SOL in multi-wallet buy txs         slot 1          0.69   0.56   0.73    97%   46% / -15% vs +3%            medium no
20 s0-1 buy txs with no compute budget              slot 1          0.54   0.55   0.64    97%   34% / -5%  vs +1%            easy   no
21 biggest early buyer's share (low = rug)          slot 1          0.66   0.56   0.70    97%   34% / -4%  vs +1%            easy   no
22 wallets given tokens by transfer by slot +1      slot1+0.1s RPC  0.56   0.55   0.62    75%   46% / -12% vs +4%            medium no
23 failed txs on the mint s0-1 (more = fewer rugs)  slot1+0.1s      0.60   0.55   0.56    75%   >3 failed: 14% rug, +9%      hard   no
24 creator fresh wallet                             slot 1 RPC      0.58   0.56   0.55   100%   26% / 0%   vs +1%            easy   no
25 early buyers fresh / veteran                     slot1+0.1s      0.51   0.51   0.60    97%   no signal (factory wallets old) -
```
Plain picks buckets: multi-wallet buy txs ≤ 1% of SOL gave 143 picks (7% rugs, +4.5%/buy); > 90% gave 183 picks (40% rugs, −4.8%). No tip in the create tx gave 262 picks (31%, −2.4%) against 92 picks with a tip (2%, +8.0%). A creator funded ≤ 5 s before the create gave 156 picks (35%, −6.3%) against 119 funded > 30 s before (11%, +4.4%). Counting 4 tells together (in-sample illustration): 0 tells gave 86 picks (2% rugs, +8.6%); 3-4 tells gave 183 picks (~40%, ~−4.5%).

Stability: "buys packed in one tx" was a rug sign only from 18 Nov (rug share 31-46%; before 12 Nov it was 3-22%, often below single-tx coins). It is the current factory's tool, not a law. "No tip in create" had 2-4× more rugs on every day since 1 Nov among busy starts, but the effect on picks' ret flips by day.

Not causal / not in time: who dumps (types), transfer wallets selling, the transfer-to-sell time (AUC up to 0.75, hindsight), mint transaction counts over 120 s, holders after +5/+30 s, metadata dead now (AUC 0.49 anyway), pump.fun coin page/replies (~3 s), pump.fun "now" counts (weak).

## 4. What to record live / backfill

```
what                                                   how / cost                                   backfill
multi-wallet buy txs, buys/tx, no-compute-budget txs,  relay logs + full create tx, compute at       YES, free: every relay day
round amounts, tip/fee transfers + tip accounts,       slot 1 (already partly in launch tables:     since 9 Oct (re-run rx.py/beh.py)
create fee/CU, creator SOL left, buys inside create    mtx_max, fp_tip, fp_n_signers)
early-wallet -> outcome memory (rug share of their     in-RAM index (RugIdx already keeps slot0-1   YES, free from relay
earlier coins, visible at exit)                        buyers + outcomes)
creator funding: last tx age, funder, amount, funder   1-2 Helius calls per BUSY launch (~170/h,    partly: ~2.5 calls/coin; e.g.
= earlier (rug) creator                                ~0.05 req/s), ~20-40 ms                      F1 top 10% x 10 days ~ 40k calls
metadata JSON + image sha/dHash + twitter/website      fetch at create (pinata ~130 ms; image       NO (links die/change): start now;
reuse store                                            ~250 ms); keep a 6-h fingerprint index       window's 15,840 JSONs saved
pre-buy transfer watcher (fan-out by slot +1)          getSignaturesForAddress(mint) at slot 1-2    YES via RPC but costly (~15
                                                       + getTransaction of non-curve sigs           calls/coin; 10% of busiest coins
                                                       (~3-10 calls per busy launch, ~0.4 req/s)    need >5 pages)
failed snipes at slots 0-1                             pump-feed frames-HH already holds failed txs YES, free (frames since Oct)
early-buyer wallet ages, pump.fun profile/count        skip: no signal / low coverage              -
```

Next step (Aiden's step 4, not done here): walk-forward test of ~10 of these as F1 or rug-model inputs (1-7, 9, 11, 12, 19, 22). Judge them on TEST days and on the newest factory days. Use fast recent-rug-share memory for the regime-bound ones (multi-wallet txs).

## Files
- Scripts: rx.py (relay decode), coins.py, prep.py, beh.py, feat.py, sep_relay.py, hel.py (3-key RPC client), fx.py (RPC fetch M/K/U/B),
  meta.py, pfapi.py, probe.py (latency), rpcfeat.py, metafeat.py, failed01.py, ev.py (separation), final_eval.py, stage3.py, types2.py,
  slot1_look.py, type_rpc.py, examples.py, pick_buckets.py, mtx_days.py, tip_days.py, km.py.
- Durable outputs: `out/` (all_feats.parquet = every feature per window launch, sample, types, sep tables, stage files, gz raw RPC/meta).
- Scratch (pruned after 24 h idle): /root/.hermes/cache/scratch/rugstudy (trades.parquet 1.06 M trades, rpc_cache.sqlite 1.4 GB).
- F1 scores: f1-replay with the live 27-Nov model rebuilt by `learner/f1_daily.py --last 2026-11-26 --out scratch` (cut 0.022718 = live).

## Caveats
- One 24-h window, so every bucket and threshold is in-sample. The factory changes tools (multi-wallet txs only since 18 Nov).
- Early-wallet history uses only the window itself as memory (thin in the first hours).
- 10% of the busiest coins have no early RPC transfer data (more than 5,000 signatures in 125 s). Token transfers that don't name the mint (plain Transfer) are missed.
- Metadata, images and pump.fun data were fetched about 1 day later. Image bytes cover only the first 1,906 sample coins.
- RPC features come from a sample, re-weighted to the population. Picks are exact (all sampled).
