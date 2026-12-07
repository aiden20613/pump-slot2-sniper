# Whale-creator links, done honestly (point-in-time) — 30 Nov to 6 Dec 2026

## Verdict (plain words)

- With no hindsight, the link signal is still real. A whale is only known after its first big buy (>= 15 SOL), and its
  cluster only uses transactions from before each decision.
  - Linked launches got a whale 12.4% of the time (5-6 Dec: 10.2%); other launches 0.35% (0.55%).
  - 56% of the whale-pumped coins were linked at create time (5-6 Dec: 42%), down from 77% with the hand-picked 15 whales.
- **Best variant: (c2) buy a live-rule copy only if it is linked to the triggering whale's own cluster.**
  - 30 Nov-4 Dec: +2.81 SOL, worst drop 0.30 (live rule: +3.09, drop 0.68).
  - Out-of-sample 5-6 Dec: +0.20, drop 0.11 (live rule: -0.28, drop 0.52).
  - It had a profit on 6 of 7 days. c2 is (b) and (c) combined. I wrote it before the first run, but it is still one pick
    out of 6 variants.
- **(b) linked copies only** beat the live rule out-of-sample (+0.12 vs -0.28, drop 0.20 vs 0.52). In-sample it was a bit
  lower (+2.25 vs +3.09, drop 0.50 vs 0.68).
- **(c) bait check alone** (skip a copy linked to a different cluster) helped in-sample only. Out-of-sample: -0.19, drop 0.57.
- **(d) cluster trigger without the dev-buy match** did no better than (b) in-sample and was flat or negative out-of-sample.
- **Satoshi Fake News bait** (dev 0.1185, whale 9ZrCRu): 54 copies on 5-6 Dec, 4 of them whale coins.
  - The live rule bought 34 in the backtest (-0.126 SOL at 0.03). The live bot really bought 34: 32 lost, -0.107 SOL real.
  - **b, c2, d, e and f bought none of them.** No creator or slot 0-1 buyer was in a known cluster. 9ZrCRu's links run
    through middle wallets (2 hops), which the 1-hop live index does not see.
  - (c) did **not** skip them: c only skips linked copies.
- The out-of-sample window is short: 5 Dec plus 6 Dec 00:00-02:30 UTC, 107-323 buys per variant. Treat it as a first
  check, not proof.

## Numbers (0.03 SOL/buy, max 5 open, stored slot-2 results under live exits; P&L/buy = size*(ret+0.006)-0.0006)

```
variant                                   30 Nov-4 Dec                     5-6 Dec (out-of-sample)
                                          buys   P&L    drop  P&L/drop     buys   P&L    drop  P&L/drop
a  live rule (dev N1 M60)                 1798  +3.09   0.68    4.5         323  -0.28   0.52   -0.5
b  linked copies only                      896  +2.25   0.50    4.5         161  +0.12   0.20    0.6
c  skip copies linked to ANOTHER cluster  1518  +3.63   0.62    5.9         269  -0.19   0.57   -0.3
c2 linked to the trigger whale's cluster   611  +2.81   0.30    9.3         107  +0.20   0.11    1.8
d  cluster trigger (no dev match)          847  +2.18   0.45    4.9         176  -0.04   0.26   -0.2
e  = b at 0.05 SOL                         896  +4.10   0.75    5.4         161  +0.26   0.31    0.8
f  = c2 at 0.06 SOL (about the same drop as a)  611  +6.00   0.59   10.2         107  +0.47   0.22    2.1
```
P&L per day (SOL):
```
              30 Nov  1 Dec  2 Dec  3 Dec  4 Dec |  5 Dec  6 Dec(2.5h)
a              +1.97  -0.08  +0.55  -0.42  +1.07 |  -0.30  +0.02
b              +1.29  +0.15  +0.43  -0.28  +0.66 |  -0.06  +0.17
c              +2.34  -0.16  +0.49  -0.20  +1.17 |  -0.20  +0.01
c2             +1.66  +0.07  +0.36  -0.06  +0.78 |  +0.04  +0.16
d              +1.51  -0.19  +0.22  -0.12  +0.76 |  -0.20  +0.16
```
Index refresh delay check: if each link only became usable 10 minutes later (LAG=600), c2 drops to +2.64 in-sample and
+0.185 out-of-sample (from +2.81 / +0.20); the drops stay the same (0.30 / 0.11).

## Live whale bot, real trades (data-live-whale/trades.jsonl, dry=false, closed)
Window: 5 Dec 10:17 to 6 Dec 02:40 UTC.
```
real:   246 buys, net -0.024 SOL, worst drop 0.44, win 24%   (5 Dec -0.114, 6 Dec +0.091)
backtest on the same window:  a 253 buys -0.20 (drop 0.52)   b 127 buys +0.09 (0.20)   c2 76 buys +0.19 (0.11)
the live trades that c2 would also have taken: 76, real net +0.236 SOL;  the ones b would have taken: 126, real +0.151
```
- The rebuilt live rule picks 245 of the bot's 246 real buys.
- On the same coins, the real average return is -0.3% vs -0.8% stored, so the stored results are not optimistic here.
- The real fills point the same way as the backtest: the copies c2 or b would skip are the ones that lost.

## Live feasibility
- **Data needed at slot 2:** the creator (from the create tx) and the slot 0-1 buyers (from TradeEvents). The bot already
  has both. The check is a set lookup (microseconds).
- **The cluster needs RPC; the relay stream alone is not enough.**
  - Relay `transactionNotification` lines are full transactions (signers, fee payer, balances) only for **create** txs.
  - Every other pump tx comes as logs only: the TradeEvent user, but no other signers, no fee payer, no SOL transfers.
  - Clean-up / close-account txs, where the whale co-signs with bundle wallets, are not pump txs, so they never reach the stream.
  - 1758 of 3285 linked launches were linked by **co-signing**, 1447 because the whale wallet itself bought in slot 0-1,
    and the rest by SOL or rent moves.
- **Stream-only version** (co-users of multi-wallet pump txs plus create co-signers, 2 hops, no RPC):
  - It finds 79% of the launches the RPC index links in-sample (78% on 5-6 Dec).
  - Live rule limited to it: +0.92, drop 0.67 in-sample; +0.20, drop 0.22 out-of-sample.
  - RPC version (b): +2.25 / 0.50 in-sample, +0.12 / 0.20 out-of-sample.
  - Usable as a no-RPC fallback, but clearly weaker in-sample.
  - Graph size: 235k wallets, 400k edges over 7 days (tens of MB in memory).
- **Timing:** link evidence is old by the time it matters.
  - At create time the linking wallet had been linked for a median of about 2 days. 99.3% were linked more than 5 minutes
    before, 97% more than 30 minutes.
  - So a background job is enough:
    - fetch a new whale's history when its first >= 15 SOL buy shows up (1-20 pages, about 1-2 s per page);
    - refresh active whales every 10-30 minutes.
  - Nothing needs to happen in the buy path.
- **Index size:** 100,626 cluster wallets at the end of the 7 days (about 15-20 MB as a Python set). Only 853 of them were
  ever a creator or slot 0-1 buyer. The whale groups (union-find over 208 whales) form 141 groups.
- **RPC cost:** this study used about 770 calls on the 3 free keys (208 whale histories, 6,000-20,000 txs each for busy
  wallets). Live cost is about 3 pages per new whale (about 30 new whales/day) plus small refresh pages. That fits the free
  keys with a 30-minute refresh. A 10-minute refresh for about 50 active whales is roughly 2M credits a month (estimate,
  from 10 credits per 100 txs). Not measured live.

## Caveats
- The out-of-sample window is short: 5 Dec plus 2.5 hours of 6 Dec.
  - The 5 Dec launch table has 12.7k launches, fewer than the other days, but every hour is present.
- Whale discovery starts cold on 30 Nov 00:00. Whales active before then become known only at their first buy in the
  window. This makes 30 Nov harder for the link variants, not easier.
- 9 very busy whale wallets (for example 6Z91Dg, Fm6Y1B, 8r6N8w) hit the 20,000-tx cap. For them, history before the cap
  is missing; for some, the coverage starts only on 4-6 Dec.
- One whale group merged 30 small one-buy whales through shared wallets, which may be a service and not one operator.
  This makes "same cluster" looser for those whales.
- The hub filter is structural only:
  - program-owned accounts, Jito tip accounts and fixed program IDs are dropped;
  - 0 of the 853 participant cluster wallets were program-owned.
  - There is no busy-wallet filter, so a shared trading service could create false links.
- The cluster is 1 hop from the whale (that is what a live bot can check quickly).
  - The 2-hop links of the earlier study, such as 9ZrCRu's, are missed.
  - This is also why the Satoshi bait was skipped: its copies simply were not linked.
- Results are stored slot-2 results, not real fills. The real-fill check above covers only the live window.
- 6 variants were tested, and c2 is the best of them. Re-check it on 6-7 Dec before going live.

## Files (`research/walletlink/pit/`; data in `scratch/walletlink/pit/`)
- `xpit.py` reads the relay recordings:
  - pass A: CreateEvents plus full create txs (signers, fee payer);
  - pass B: slot 0-1 buys, all buys of at least 15 SOL, and multi-user pump txs.
- `targets.py` builds the launch universe for 30 Nov-6 Dec:
  - 6 Dec from `data/outcomes.jsonl`, which matches the launch-table universe 100% on 5 Dec;
  - dev_sol for 6 Dec = the creator's buys in the create slot (matches the table on 99.6% of 5 Dec launches).
- `whales.py` builds the whale events. They match `launch_whale.parquet` exactly (612/612 coins, same wallets).
- `fetchw.py` and `fetch_older.py` fetch the whale histories (free keys, newest first, from 23 Nov).
- `pit_bt.py` builds the point-in-time clusters and groups and runs the variants:
  - output: `bt_pit.csv`, `bt_days.csv`, `satoshi.csv`, `bt_pit_log.txt`;
  - `LAG=600 SUF=_lag600` gives the delayed-index check.
- `extra.py` (`extra.txt`) covers the link kinds, the live bot vs backtest comparison and the stream-only index.
  `stream_bt.py` (`bt_stream.csv`) backtests the stream-only index.
- `plot_pit.py` draws `pnl_pit.png`.
- No bot, pm2 app, .env or wallet was touched. Only the 3 free Helius keys were used, and none was printed.
