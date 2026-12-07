# Are the whales and the factory creators the same operator?

Study window: 30 Nov - 6 Dec 2026 (launch table 30 Nov - 4 Dec, plus the live whale log for 5-6 Dec).
Chain data: Helius free keys only (`getTransactionsForAddress`, about 4,000 calls), cached in `scratch/walletlink/cache/`.

## Verdict

**Yes, for most of them. The proof is strong.** 13 of the 15 whale wallets studied are tied on-chain to the creators of the coins they pump.
The strongest kind of tie is **co-signing**: the same transaction carries both signatures. Only someone who holds both private keys can do that.
- Example: the creator's own wallet pays the fee for the whale's 67 SOL buy and signs it too.
- Example: the whale signs a "clean-up" transaction together with the 3 wallets that bought inside the creator's launch transaction.

The 2 whales with no link (6Z91Dg, 2HXRy3) buy random non-factory launches. They look like real big buyers.

```
creator group (sample)          pairs   direct link   linked within 2 hops   within 4 hops
pumped by that whale              239     68 (28%)        213 (89%)            219 (92%)
same wave, NOT pumped by it       486     13  (3%)        201 (41%)            209 (43%)
control creators (same hours)     411      0  (0%)          0  (0%)              0  (0%)
```
The table counts strong links only:
- co-signed transactions;
- fee paid for the other wallet's signed transaction;
- SOL moves of at least 0.05 SOL;
- token-account rent sent to the other wallet;
- the fee payer of a token airdrop.

Busy wallets and exchanges are excluded (1,000 transactions within 6 h, program accounts, Jito tip accounts, and any wallet that also touches 2 or more control creators).

Per whale (pumped creators linked within 2 hops / sampled; the controls were 0 for every whale):
```
ENa7CS 29/29   FhQt6N 33/33   Fm6Y1B 21/22   CzDqKn 32/34   HyWoWt 16/17   GLjbT9 11/11   Gb2bkW 35/35
FNpiJG 13/13   6Jq9E6  3/7    86Vsje  7/8    BfHei4  7/7    9ZrCRu  4/4    Dv1SU2  2/2
6Z91Dg  0/9    2HXRy3  0/8    <- not linked
```

## How they are tied (evidence)

**1. Creator signs and pays for the whale's buy.** This is true for every sampled pumped coin of 3 whales: FNpiJG 34/34, BfHei4 7/7, Dv1SU2 14/14.
- Tx [52R7Nvc1…](https://solscan.io/tx/52R7Nvc1YEYDacgcaaAb9u4GYv7d2su1yXhkYfZZHaUThYMBfQPC1p2i4Quaf9bP4p92qgfwcLoyzqP6iKxfKYva): creator 3wsVqs… pays the fee. It sends 68.02 SOL to 228Cqs…, which sends 68.02 SOL to whale FNpiJG…. The whale then buys 67.16 SOL of the coin, all in the same transaction, signed by all 3.
- After the dump, the whale pays SOL back to creators: FNpiJG → creator BxDto2… 124.9 SOL ([2Ko26nzZ…](https://solscan.io/tx/2Ko26nzZ5josp7GsYp4j9k9tEiigHfmQRzD8S79ykfdWdrxhQEscQgTxvrVuBmwdvfhxowuZXXZJAvTvNo7fFeC7)), and BfHei4 → creator F3GfCY… 98.6 SOL ([54ytntgJ…](https://solscan.io/tx/54ytntgJrYm3fg2BCsLf75Q5syGYxjKPqsnVXMkvQR73JR5iWVotdC94BgEKHJbWaZhZLMF5ytFHNvXyCrquQfcb)).

**2. The factory's own bundle wallets sign together with the whale.** This covers the 3.4568-SOL factory (ENa7, FhQt6N, CzDqKn, Gb2bkW, 7xL1BY) and the 3.4864 factory (GLjbT9, 6Jq9E6).
- Every create transaction of this factory has 5 signers: the creator plus 3 "bundle buyers" that buy 0.8 / 1.1 / 1.2 SOL inside the create.
- Those same bundle wallets later sign joint transactions with the whale.
- ENa7 example:
  - Create [355GSqKD…](https://solscan.io/tx/355GSqKDAUSXERfNXifdPc6CMbzDMStR32BAbG8uz8Yw8zLv5cAuJxqkYXxFVTkLZg3S58CgxADHHUE5WmzQahWX) is signed by creator HUrp1N… plus bundle wallets 83krph…, Bf3tvB… and 39fRKH….
  - Tx [5XLU9kHz…](https://solscan.io/tx/5XLU9kHzSHw9EQxCoU6Yc3uVxUPRZkmNxgqE7Jzw5DbevCXQQJphEd66j2grqqd7qwu8witznNDXg3o4ztFup1GC) closes empty token accounts for 7 wallets in one go. Its signers are ENa7 (the whale), 9fvhge… (another whale), 83krph…, Bf3tvB…, 39fRKH…, DAojgW… and 3uyCyo…. Their rent all goes to one wallet, 6Ghcen….
- FhQt6N example:
  - Clean-up [67CMA71P…](https://solscan.io/tx/67CMA71PBLk3eZQekZ2mxmcywoTYrpjbgHaGYHXsVvJEgaRAdYgdX3vDbsec1ZLgCejRt7ELERJ9hPJerwoNGJ6R) is signed by whale FhQt6N, whale 7xL1BY and bundle wallets AtF7Ys…, 8WLqAh… and 315kVL….
  - The same 3 bundle wallets sign creator 5zPURs…'s create [2hZ19rYp…](https://solscan.io/tx/2hZ19rYptkLDLAoWswG8QxBMp1SFLUt5jAwyhVuPqFNNA6wQDSm8j9AvSagiGM8ZfJpozmHiqNB5ADNooT3sSvHd).
  - AtF7Ys… alone signs together with 33 pumped and 76 copy creators of the sample, and with FhQt6N.
- Gb2bkW example: Gb2bkW co-signs [XSJNnU7W…](https://solscan.io/tx/XSJNnU7WSacYDG9LWWrEL2A3SuV8XMhybREC4jT5cwueHx2YJMAckLQcHgT8EX1a9oaE7BFuvRRWGrXwcFs5kN1) with EAobRz…, BzMoUq… and AS2F1c…. Those 3 are the bundle buyers in creator 9GxTFP…'s create [496Pkb54…](https://solscan.io/tx/496Pkb548wUQQcHt9gXsUhFD268oehhTYrdJqcfF9UmSTzs4eDpNXqmy2h4RhV4eSgvxUNTu8W1eqGaW62SU5jwx).
- Creator 8V27gm… pays for and signs a 5-wallet buy that includes 2 whales, FhQt6N and 7xL1BY ([ugxpCCCS…](https://solscan.io/tx/ugxpCCCSdHBd7fdWcwmU9YgizQoUbBAsk7VfsarLDA1iSYYE5FPPC3AXbRhXsYRgJPsdmwEowHNUGeVUqM91HKt)).
- The whale funds a creator through a wrapped-SOL close: CzDqKn → creator mLUifE…, 25.2 SOL ([2JZR3PqQ…](https://solscan.io/tx/2JZR3PqQzVu7V6XpekRppGea7db3LHesMCB8WDBtaoiJfVDcofMsyKDyr4R1S8uYEzNa68q4Eh8TzjBAPhVdtd27)).

**3. Whales are tied to each other** (`summary_links.txt`). The linked whales fall into at least 5 separate groups:
```
CzDqKn + Gb2bkW + GLjbT9 + 6Jq9E6   CzDqKn-Gb2bkW co-sign directly (5kNNMioq…); CzDqKn-GLjbT9 share 412 co-signer wallets
Fm6Y1B + HyWoWt                     ("| Official Team" name family; 1 shared co-signer)
FNpiJG + 86Vsje                     (1 shared wallet; weaker)
ENa7 (+ 9fvhge), FhQt6N (+ 7xL1BY)  separate from the CzDqKn group even though they pump the same 3.4568 factory
BfHei4, Dv1SU2, 9ZrCRu              alone
```
The two unlinked whales, 6Z91Dg and 2HXRy3, share 11 wallets with each other. This was not checked further and may be a shared trading service.

## Which signals worked

```
signal                                        result
co-signed tx (both wallets sign)              BEST: most links; proof grade
fee paid by the other side (signed tx)        strong (creator pays whale's buy; whale-side wallet pays cleanups)
direct SOL >= 0.05 / wrapped-SOL close         strong but rarer (pay-backs after the dump, funding via WSOL close)
rent of closed token accounts                 strong (joint clean-ups send all rent to one wallet)
ATA paid for / token transfers / airdrops     medium-weak: creators prepare token accounts for many wallets; not used as proof
CU limit/price, Jito tip                      tool fingerprint only: 3.4568 whales use CU limit 500,000 with no price and no tip;
                                               creates have no CU price and no tip (fingerprints.txt)
ALT, durable nonce                            not used (0 nonce, 7/366 creates with an ALT)
plain multi-hop SOL funding chain             not needed; the money is hidden (wrapped-SOL closes, relay wallets inside one tx)
```
**Pitfalls removed on the way:**
- Counting an "other signer" when our wallet did not sign, which happens when the wallet is only mentioned in the tx.
- Counting the fee payer of 1-lamport dust spam.
- Treating Jito tip accounts as shared funders.

The first loose version had all three problems and was replaced.

## Visible before the whale buy? Yes. Point-in-time backtest

A launch counts as **linked** when its creator, or any wallet buying in slot 0-1, is already in a whale's cluster at create time. The cluster is:
- the whale wallets studied, from their first whale buy on;
- plus every wallet with a strong link to a whale, counted from the time of the first transaction showing that link.

The slot 0-1 buyers come from pump-feed relay TradeEvents (`xs0.py`), so this is known in the first slot, before any whale buy.
- 76.7% of the 404 coins pumped by these whales were already linked at create time.
- Linked launches got a whale 13% of the time; other launches 0.37%. Counting only the studied whales: 12.2% vs 0.12%.

Backtest, 30 Nov - 4 Dec: 0.03 SOL per buy, at most 5 open, stored results (`bt_link.py`, `pnl_link.png`):
```
rule                                            buys   P&L SOL  worst drop  per buy  win%   by day (11-30 .. 12-04)
live rule (dev N1 M60)                          1798    +3.09     0.68       +5.7%   26%    +1.97 -0.08 +0.55 -0.42 +1.07
live rule, only linked copies                    858    +2.29     0.52       +8.9%   36%    +1.54 +0.14 +0.42 -0.28 +0.47
live rule, only NOT linked copies                946    +0.73     1.54       +2.6%   17%    +0.39 -0.23 +0.13 -0.14 +0.57
every linked launch (no whale wait)             1998    -0.44     2.36       -0.7%   28%    +1.34 -0.87 -0.44 -0.57 +0.10
linked + earlier linked copy, same dev, <60 min 1403    +1.21     0.90       +2.9%   31%
live rule OR linked                             2932    +0.40     3.05       +0.4%   25%
```
- Under the live rule, linked copies earn about 3.5 times more per buy than unlinked ones (+8.9% vs +2.6%), with a smaller drop.
- Keeping only the linked copies halves the buys and gives about 74% of the profit (+2.29 vs +3.09) with a lower drop (0.52 vs 0.68). Profit per unit of drop is about the same as the live rule (4.4 vs 4.5).
- Buying linked launches **without waiting for a whale loses money** (-0.44). Most linked copies (87%) never get pumped.

## Caveats

- **The 15 whales were picked with hindsight** (top whales of the same week). The link times are point-in-time, but a live version would have to keep adding new whales as they appear. Test it on 5 Dec and later before using it.
- 5 days, one market phase. By daily total, linked copies beat unlinked ones on 3 of 5 days (30 Nov, 1 Dec, 2 Dec). They were worse on 3 Dec (-0.28 vs -0.14) and about the same on 4 Dec (+0.47 vs +0.57).
- CzDqKn's history hit the 20,000-transaction cap before 2 Dec, so its own buys in the window were not seen. Its links come from the creators' side and from earlier transactions.
- **Creator sampling:** at most 10 pumped and 10 not-pumped creators per wave, 95 waves.
  - The very busy airdropping creators (71) were cut at 1,000 transactions; their links come from the first 1,000.
  - The broad 2-4 hop funding crawl was stopped early to save credits, so the 3-4 hop numbers are a lower bound. The 2-hop numbers are complete.
- The live whale log had other 5-6 Dec whales (GJraBF, 7Y1Gaq, DHLAr4 and smaller ones). They were not fetched.
- "Not linked" does not prove independence; a careful operator can avoid every on-chain link.
- No bot, pm2 app, .env or wallet was touched.

## Files (`/root/aiden-bot/research/walletlink/`)

- `cases.py` builds the case set (`cases.json`).
- `fetch.py` fetches the histories, with the RPC wrapper in `rpc.py`.
- `edges.py` builds the strict edges.
- `links.py` finds the paths, groups and controls, and writes `pairs_strict.csv`, `direct_links.csv`, `middles.csv`, `summary_links.txt` and `whale_groups.json`.
- `graph_edges.csv` holds every strong or medium edge between whales, creators and their middle wallets.
- `fp.py` writes `fingerprints.txt`.
- `xs0.py` decodes the slot 0-1 buyers from the relay files.
- `bt_link.py` runs the backtest (`bt_link.csv`, `linked_launches.csv`).
- `plot.py` draws `graph.png` and `pnl_link.png`.
