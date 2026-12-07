# Linking Solana wallets to one operator: methods, tools, and a recipe for rug-factory creators vs "whale" buyers

Written 2026-12-05. This is web research only: no chain calls, and nothing private was read.
Citations look like [n] and point to the source list at the end. If a claim has no citation, it comes from how the Solana RPC/JSON format works (standard `getTransaction` / `jsonParsed` field names) or it is our own reasoning, and the text says so.

## 0. The short version

- **Our case is harder than a normal "bundle check".** Bundle checkers look at the creation block, slot 0 [1][2]. Our whale buys 10–60 s after the create. Slots are now about 200 ms (blockhash expiry fell from about 60 s to about 30 s at 200 ms slots [3]), so the whale lands roughly 50–300 slots later. It is almost never in the creator's Jito bundle. The links that can still tie them are money links (funder, sink, back-payments), shared infrastructure (fee payer, ATA rent payer, ALT, nonce, blockhash) and behaviour across many waves (co-occurrence, fingerprints).
- **Factories hide funding on purpose.** Operators fund a main wallet from a CEX or mixer and then fund the dev and the buyers from it. Bubblemaps does not connect wallets whose funder is not itself a holder [4]. One tool openly sells "Binance-funded stealth wallets" to dodge bubble maps [5]. Other tricks seen: single-use relay hops inside one transaction [6], 6–9 hop layering with decoy transfers [7][8], and stake-account bounces [8][9].
- **No single signal proves "same operator" in our setting.** The right output is a **score from several independent signals plus a placebo test**. Without one, a whale who simply copy-trades every launch will look "linked" [10][11].

---

## 1. Ranked linking methods

How to read the "Strength" column:
- **Proof:** cryptographic, or someone controls both keys.
- **Strong:** rarely happens by chance once hubs are excluded.
- **Medium:** needs a second signal.
- **Weak:** context only.

The "When visible" column says whether a live bot could compute the signal about 1 s after the event, or only later.

| # | Method | Strength | Cost to compute | When visible |
|---|---|---|---|---|
| 1 | Co-signing / shared fee payer (one key signs or pays for both wallets' txs) | Proof | free from the tx itself | instantly (at the whale's buy) |
| 2 | Direct SOL/token transfer between creator family and whale (either direction, any time) | Proof-ish | history calls | instantly if a live transfer index exists; else 1–2 RPC calls |
| 3 | Same **funding transaction** (one tx pays many recipients) | Strong | history calls | ~1 s with a live index |
| 4 | Shared non-hub funder / common ancestor within 2–3 hops | Strong (falls with hop count and funder degree) | 2–6 calls per wallet | ~1 s with a live index; seconds-minutes with RPC |
| 5 | Common **sink**: profits swept or consolidated to the same wallet | Strong | history calls | only later (after the dump) |
| 6 | ATA rent payer / closeAccount rent destination | Strong | free from txs | creation: instant; close: later |
| 7 | Same Jito bundle ID | Proof when fee payers match; weak when they differ | Jito explorer (unofficial) | seconds; rarely applies to a 10–60 s whale |
| 8 | Same durable-nonce authority / nonce account | Proof | free from tx | instant; rare and being deprecated |
| 9 | Same ALT (address lookup table) owned/used by both | Strong if the ALT is private; weak if it is a public router ALT | free from tx + 1 `getAccountInfo` | instant |
| 10 | Time-correlated CEX withdrawals with matching amounts | Medium | history + CEX label list | ~1 s with a live index |
| 11 | Same `recentBlockhash` within a few slots | Medium | free from tx | instant |
| 12 | Fee fingerprint: exact CU price + CU limit + tip amount + tip account/landing service | Medium/weak (often marks a tool, not a person) | free from tx | instant |
| 13 | Program/router fingerprint (launch kit, terminal fee wallet, Proxima-style fee transfers) | Weak for the operator; strong for "same tool" | free from tx | instant / later |
| 14 | Identical / templated amounts | Medium | free | instant |
| 15 | Cross-wave co-occurrence (whale W keeps appearing after creator family F) | Strong statistically, with a placebo | your own launch tables | needs history of past waves (free) |
| 16 | Activity-hour / timezone profile | Weak | history | later |

### 1.1 Co-signing and shared fee payer (Proof)

- **What it is.** On Solana the fee payer is the first signer. Bitquery's schema says so: "Solana makes it the first signer" [12].
  - If one wallet signs and pays for txs whose token lands in other wallets, it controls them, or at least the operation. DeFade calls this "ONE PAYER, MANY WALLETS" [13]. Froth treats one fee payer for 2+ buys as high confidence on its own [14].
  - A tx that buys for several wallets needs all of their signatures, so MELT treats co-purchasers in one tx as one entity [15].
  - Privacy scanners rate fee-payer reuse and signer overlap as the most critical leaks. They call signer overlap "cryptographic proof" [16].
- **How to compute from raw RPC.** Call `getTransaction(sig, {encoding:"jsonParsed", maxSupportedTransactionVersion:0})`.
  - Fee payer = `transaction.message.accountKeys[0]`.
  - Signers = the `accountKeys` entries with `signer:true` (in raw encoding: the first `header.numRequiredSignatures` keys).
  - For a pump.fun buy, the token recipient is the `user` account of the buy instruction (or the `owner` in `postTokenBalances`). Link when `fee_payer != recipient_owner`, or when one tx has several signers who each receive tokens. (Field names: standard Solana JSON.)
- **Pitfall.** Relayers and "gasless" services pay fees for strangers [3]. A fee payer that has paid for thousands of unrelated wallets is a service (hub), not an operator. Count the payer's distinct "sponsored" wallets before you trust it.

### 1.2 Direct transfers between the two sides (Proof-ish)

- **Patterns seen in the wild:**
  - The creator funds a buyer.
  - A buyer pays the creator back. unbundle's case: five first buyers each sent SOL to the creator in the same second [17].
  - Linked wallets send tokens to each other. Bitquery's KIMCHI case found 129 transfers between three wallets, 81 into one collector [18].
  - The holder set is sprayed with tokens. RugCheck's "transfer networks" use 0.5%+ of supply across 100+ wallets [19].
- **How to compute.** For each wallet, list incoming and outgoing transfers:
  - SOL: System `transfer` / `transferWithSeed` / `createAccount` (lamports into a new account), top-level and inside `meta.innerInstructions[]`. Parsed info: `source`, `destination`, `lamports`.
  - Tokens: SPL `transfer` / `transferChecked`. Resolve token accounts to owners using `pre/postTokenBalances[].owner`.
  - Cheap cross-check: the per-tx `preBalances`/`postBalances` deltas (indexed like `accountKeys` + `meta.loadedAddresses.writable` + `.readonly`).
- **Pitfall (also in our own skill notes).** pump.fun buys move SOL by system-transfer CPI into the bonding curve. A naive scan therefore makes the curve look like "a wallet the buyer funded".
  - Only accept counterparties owned by the System Program (check with `getMultipleAccounts`).
  - Exclude the pump program's curve accounts, fee accounts, Jito/landing tip accounts and app fee wallets.

### 1.3 Same funding transaction (Strong)

- **The trick it beats.** Rugburn found a funder that paid 5 recipients per tx, each through a **single-use relay address created and emptied inside the same transaction**. Grouping by "first funder address" therefore showed 22 unrelated wallets. **Grouping by the funding transaction signature** recovered the cluster. The same root signed 48 such 5-recipient txs in 4 s [6].
- DeFade's EVM rule "FUNDED IN ONE TRANSACTION" (disperse/multisend) works the same way [13].
- **How to compute.**
  - Store the funding tx signature, not just the funder address.
  - Also store the tx's own fee payer and all System transfer `source`s inside it.
  - Two wallets whose first meaningful inflow sits in the same tx, or whose inflow txs share a fee payer, are linked.

### 1.4 Funding graph: first funder, multi-hop, CEX stop-nodes (Strong → Medium)

**What the sources do:**
- MELT links accounts with the same funding address and excludes CEX funders [15].
- "Meme Coin Factories" (15 M pump.fun coins) traces creator funders up to 3 hops. The cutoff is where new addresses stop appearing. Grouping creators by funding shows the top-1% groups create 58.6% of all coins [20].
- DeFade uses the shared first funder plus one hop further back ("SAME SOURCE (2 HOPS)") and never counts exchange hot wallets [13].
- solwatch makes CEX/hub funders "stop-nodes":
  - a funder with ≥1,000 signatures counts as a hub, not a person;
  - any cluster over 1,000 addresses is discarded as a merge error [21].
- Raiden walks `funding-chain` back until it reaches a labelled entity [22].
- Trench notes that factories fund one main wallet via a CEX/mixer and then fund the dev and the bundle from it, so a funder that is not a holder is invisible on a bubble map [4].

**How to compute (RPC only):**
1. `getSignaturesForAddress(w, {limit:1000})` and page to the oldest. Or use Helius `getTransactionsForAddress` with `sortOrder:"asc"`, which gets the oldest in one call: 10 credits per 100 full txs, or 10 credits flat for signatures only [23].
2. **Inflow** = the first tx where `w`'s lamports go up through a System transfer/createAccount from another System-owned account. Birdeye's definition also includes `createAccountWithSeed`, `UnwrapLamports` and `WithdrawExcessLamports` [24]. Add **stake-account withdrawals** (see §3).
3. For a wallet that existed long before, the creator's *first ever* funder is irrelevant. Use the largest inflow **before the create**. Our own earlier skill notes found factory creators funded 0–4 s before create.
4. Recurse 2–3 hops. Stop at hubs (≥1,000 txs), labelled CEX/bridge/router addresses, and program-owned accounts.

**Strength.**
- A shared, unlabelled, low-degree funder is strong evidence.
- A shared CEX hot wallet is **no evidence** by itself.
- Shared ancestry 3 hops back is medium.
- Gafarov's 200k-launch study warns that naive clustering "collapses into one giant component" [11].

### 1.5 Profit sink / consolidation (Strong, only after the fact)

- Bundler kits ship a "gather"/"sweep" step that sends every wallet's SOL back to one address [25][5].
- "Meme Coin Factories" detected about 8,000 coordinated sells in which many addresses consolidate tokens into one wallet that dumps [20].
- In Iris's Proxima case, the dev and all 7 buyers cashed out in one slot, with one blockhash, through throwaway stake accounts into one wallet. That wallet forwarded the money 2 s later to the wallet that first funded the dev's funder: a closed loop [8].
- unbundle: the launch money came from wallet D1iQ… and went back to it [17].
- **How to compute.**
  - After the whale sells, follow its outflows: System transfers and stake withdraws, for 1–3 hops.
  - Do the same for the creator's outflows.
  - Link if the paths meet at a non-hub address within N hours.
  - Also check the reverse: does the sink later fund a new creator? That reveals the "purse" of the next wave.

### 1.6 Token-account rent payer and close destination (Strong)

- Creating an ATA records who paid its rent. In jsonParsed, the AssociatedToken `create`/`createIdempotent` info has `source` (payer), `wallet` (owner), `account`, `mint`.
  - If wallet A pays for ATAs owned by B, C, D, they are linked ("ATA linkage") [16].
- `closeAccount` moves **all** lamports (the rent) to a `destination` the owner chooses [26].
  - Parsed SPL `closeAccount` info: `account`, `destination`, `owner`.
  - A whale whose closed token accounts send rent to a creator-family wallet (or a shared sink) is linked. This is cheap to hide (send rent to yourself), but sloppy scripts leak it.
- When visible: ATA creation shows inside the buy tx, so instantly. Closes come later.

### 1.7 Jito bundles (Proof / weak, depending on fee payers)

**Facts:**
- A bundle is up to 5 txs executed in order and all-or-nothing. The tip is a SOL transfer (top-level or CPI) to one of **8 tip accounts**, minimum 1,000 lamports [27][28]. The current list from `getTipAccounts`:
  `96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5, HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe, Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY, ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49, DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh, ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt, DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL, 3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT` [27].
- **The bundle ID is not on chain.** It is the SHA-256 of the bundle's tx signatures [27]. MELT crawled bundle IDs for 22.7 M pump.fun buy/sell txs from the Jito Explorer, because "these relationships are not included in on-chain data" [15].
- `getBundleStatuses` behaves like `getSignatureStatuses` without history search, so it is meant for **your own** recent bundle IDs [27].
- Community code uses the explorer's undocumented REST: `explorer.jito.wtf/wtfrest/api/v1/bundles/recent`, plus a bundle-info shape with `bundleId, slot, tippers[], txSignatures[], landedTipLamports` [29]. solwatch calls a "bundles.jito.wtf proof API" with a small per-scan budget [21]. **Unofficial, rate limits unknown.**
- **Detecting a bundle from chain data only (approximation):**
  - txs in the same slot with **consecutive** positions (index in `getBlock` order) [1];
  - exactly one of them transfers to a Jito tip account;
  - often the same `recentBlockhash`;
  - solwatch scores "same slot and both Jito-tipped" at only 0.4 and never unions on it alone [21].
- **Key caveat.** Different fee payers in one bundle prove co-submission by one searcher, **not** common ownership. A sandwich bundle puts the victim inside the attacker's bundle [21].
- **For our case.** A whale buying 10–60 s later is in a different slot, so it cannot share the create's bundle. Bundle IDs only help to link the *creator* to its slot-0 helpers.

### 1.8 Durable nonce accounts (Proof, rare)

- A nonce tx puts `AdvanceNonceAccount` as the **first instruction** and uses the stored nonce as `recentBlockhash`. The nonce account stores an **authority** pubkey [30].
  - Parsed System `advanceNonce` info: `nonceAccount`, `nonceAuthority`.
  - The same nonce authority across wallets proves shared control.
- Bot frameworks use nonces to pre-sign txs that never expire [31].
- Durable nonces **will be removed**, roughly six months after a replacement "offline signer program" is ready (no date set) [3]. Expect this signal to fade.

### 1.9 Address lookup tables (Strong if private)

- Launch bundles need an ALT to fit create + buys into 1,232 bytes [32]. Kits create one per launch or per account and close it afterwards to reclaim rent [33][25]. ZenyyDEV packs 4 buys per tx through an ALT [5].
- **How to compute.**
  - `transaction.message.addressTableLookups[].accountKey` lists the ALTs a v0 tx used.
  - `getAccountInfo(alt)` (jsonParsed) gives `authority`.
  - Link wallets whose txs use the same **private** ALT, or ALTs with the same authority.
  - Exclude ALTs used by thousands of wallets (routers/terminals publish shared ALTs). That last rule is our own inference: check the ALT's user count.

### 1.10 Time-correlated CEX withdrawals and "fresh wallets" (Medium)

- DeFade: CEX withdrawals don't link on their own, but **3+ wallets withdrawn from one exchange in matching amounts (within 1%) inside 30 min** do. It also flags 4+ buyers whose wallets were created within 24 h of launch [13].
- Bubblemaps' **Time Nodes** split an exchange into time windows and connect wallets that used it in the same window. Example: 150+ wallets funded from Binance in tight windows that all bought BULLISH [34]. Its **Magic Nodes** add non-holder intermediaries, such as a shared gas funder or a shared deposit address [35].
- The YZY cluster was linked through CEX funding the day before launch, CCTP bridge transfers and **shared deposit patterns** [36].
- **Deposit-address reuse.** CEX deposit addresses are per-user and get swept to consolidation wallets [37]. Two "unrelated" wallets that send profits to the **same deposit address** are one customer. This is the strongest CEX-side link; Bubblemaps uses it as a Magic Node [35].
- Labels: Dune `cex.addresses` [38]; Helius/Birdeye/Solscan "funded-by" answers carry `funderName`/`funderType` (e.g. "Coinbase 2", "exchange") [39].

### 1.11 Same recent blockhash (Medium)

- In Iris's Proxima case:
  - the first buyer landed +2 slots "on the dev's own blockhash";
  - the other 6 used one shared blockhash at +5..+16 slots;
  - the exit happened in one slot with one blockhash [8].
- **How to compute.** Use `transaction.message.recentBlockhash`.
  - Two wallets using the **same** blockhash in txs several slots apart (when newer blockhashes were available) suggests one process signed them.
  - Two bots that both fetch "latest" at the same moment can collide by chance, so require ≥2 slots of gap or repeats across waves (our inference).

### 1.12 Fee and tip fingerprints (Medium/weak)

- Priority fee = `SetComputeUnitPrice` (micro-lamports per CU) in the Compute Budget program [40]. Also read `SetComputeUnitLimit`. In raw data: program `ComputeBudget111111111111111111111111111111`, instruction data byte 2 = limit (u32), 3 = price (u64) (Solana format).
- DeFade groups launch buyers whose txs pin an **identical compute-unit price or Jito tip**. It excludes values most of the launch used ("generic_default") and app presets [41].
- Froth's group rule: "Same Jito tip: half or more paid an identical tip to a Jito tip account" [14].
- Landing services have their own tip addresses and minimums: Nozomi 0.001 SOL [42], bloXroute 0.001 SOL [43]. Bitquery found app users tip landing services 6.4× what they tip Jito, about half in a **separate tx** [44].
  - The fingerprint is therefore {which service, tip amount, tip in same/separate tx, CU limit, CU price}.
- An academic study of 200 bot addresses / 44 M txs shows bots cluster cleanly on execution features (submission intensity, cost, effectiveness) [45].
- **Caveat.** Trading terminals and launch kits set presets, so this often says "same software", not "same person" [41][6].

### 1.13 Program / router / launch-kit fingerprints (Weak for the person, strong for the tool)

- **Terminal fee wallets** identify the app. DefiLlama's Trojan adapter lists the Trojan bot fee wallet `9yMwSPk9mrXSN7yDHUuZurAh1sjbJsfpUqjZ7SvVtdco` and 5 terminal fee wallets, and finds Trojan trades via `solana.account_activity` balance increases on them [46]. Bitquery matched 25 apps' fee flows; Axiom took 48% [44].
  - Our inference: a "whale" trading through Axiom/Photon/BullX is more likely a human or copy-trader than a factory script. A whale using **raw pump.fun calls with a custom fee layout** that matches the creator's layout is suspicious.
- **Launch-kit marks**: Proxima takes 5% of each sell in a *separate* tx to a fresh per-wallet fee wallet, does 895,880-lamport "receipt" round trips, and sends multiple copies of each sell on one blockhash, one per landing service [8].
  - Kits like PumpX make "the dev wallet not connected on-chain" to buyers via a "ghost bundler wallet" [33].
  - Kits **link the tool, not necessarily the operator**: rugburn could not tell "one operator" from "a service sold to many customers" [6]. "Meme Coin Factories" documents Market-Manipulation-as-a-Service tools [20].

### 1.14 Identical or templated amounts (Medium)

- Iris: 70 payments of exactly 0.110001 SOL from 70 wallets in 21 s, 10 per buyer [8].
- DeFade: buys within 0.01 SOL of each other inside 5 s [13]. Froth: SOL spent within 12% of the median [14].
- For whales: a fixed size (e.g. always 20.000 SOL, or always "fill to X% of curve") repeated across waves is a fingerprint (our inference).

### 1.15 Cross-wave co-occurrence (Strong statistically, needs a control)

- Kamat: union-find on early-buyer co-occurrence across 166k launches gives 1,012 persistent cohorts. **But an activity-matched placebo showed a larger "effect" than the real cohorts** [10].
- Gafarov: multi-channel groups (co-buying, shared funding, joint signing, transfers, consolidation) over 200,443 launches. A follower entering at the earliest group signal lost money in all 32 configurations [11]. The same author separately studied serial rug-like exits [47].
- Raiden `/wallets/{addr}/related`: wallets that trade the same token in the same slot, and how many times [22]. DeFade "REPEAT BUYERS" works the same way [13].
- **For us.** Count, per (creator-family, whale) pair, how often the whale shows up 10–60 s after that family's creates. Compare with how often it shows up after *random* creates at the same hour. Only a big lift over that control counts.

### 1.16 Timezone / activity hours (Weak)

- Bitquery placed the Cyberleek deployer in UTC+1/+2 from its own tx timestamps [7]. Useful only as a tiebreaker.

---

## 2. Tools and APIs

Free/paid status, limits and prices are as stated on each page when read (Nov–Dec 2026).

| Tool / API | What it gives for linking | Free? | Cost / limits (as published) |
|---|---|---|---|
| **Plain Solana RPC** (`getSignaturesForAddress`, `getTransaction`, `getBlock`, `getAccountInfo`) | Everything in §1 if you parse it yourself | Public RPC is free but slow; Helius free tier is 1 M credits/mo | Helius Free 10 RPC req/s, 2 req/s for DAS/Enhanced; Developer $49 50 req/s [48][49] |
| **Helius `getTransactionsForAddress`** | Full history oldest-first in one call, time/slot filters, includes ATAs | All plans (credit-metered) | 10 credits per 100 full txs; no batching [23][48] |
| **Helius `getTransfersByAddress`** | Parsed SOL/token transfers with counterparty filters | Credit-metered | per docs [50] |
| **Helius Wallet API `/v1/wallet/{w}/funded-by`** | First funder, amount, slot, signature, `funderName`, `funderType` | **Paid plan only** (free → 403) | 100 credits/call [39][51] |
| Helius Enhanced Transactions | Parsed history (legacy, maintenance mode) | — | 100 credits; successor "Parsed Events" 10 credits [49] |
| **Solscan Pro** `/v2.0/account/funded-by` | Funder for up to 50 addresses per call | No: **Level 2+ ($199/mo)**; Lite ($49) excludes it | 100 CU/call, 1,000 req/min [52][53] |
| **Birdeye** `/wallet/v2/funded-by`, `/wallet/v2/tx/first-funded` | First SOL funder; first funding tx for up to 50 wallets (optionally per token) | API key needed | pricing not checked [24][54] |
| **Bitquery** | GraphQL transfers (first-inflow recipe), pump.fun APIs, **Pump.fun creator-funding dataset** (every SOL transfer into creators in the 24 h before launch, ~8.3 M rows, Parquet) | 7-day trial | Personal $49/mo 100K points 30 req/min; Pro $99 1M [55][12][56] |
| **Dune** | `solana.account_activity` (per-account pre/post balance, `signed`, `writable`, token owner), `tokens_solana.transfers`, `cex.addresses`, community "first funder" queries | Free tier exists (limits not checked) | [57][38][58][59] |
| Flipside | Solana SQL tables | **Unclear**: Flipside sold its data business to SonarX in May 2026 | [60] |
| **Jito** block engine + explorer | Tip accounts, bundle status (own bundles), explorer bundle lookups (unofficial REST) | Free; no auth for JSON-RPC "in the short term" | [27][61][29] |
| **Bubblemaps** | Holder clusters, Magic Nodes (intermediaries), Time Nodes (CEX timing) | App free; API paid | API 25 credits/map, +25 nodes, +50 history [62][63] |
| **RugCheck** | "Insider networks" (trade/transfer networks) per token: `GET api.rugcheck.xyz/v1/tokens/{id}/insiders/graph` | API | networks >2,000 accounts not returned [64][19] |
| **Trench (TrenchRadar)** | Bundle scanner per slot; BRI clusters by "temporal sync, shared funding, behavioral patterns" | Scanner free | [4][65] |
| **GMGN** | Dev / Sniper / Insider / Bundler tags; Bundle % | App free; Agent API exists | [66] |
| **Solana Tracker** | `/v2/pnl/tokens/{token}/first-buyers`, `/tokens/{mint}/bundled` | API key | [67][68] |
| **Raiden** | `/tokens/{mint}/launch` (slot + adjacency bundles), `/wallets/{a}/funding-chain`, `funding-clusters`, `related` | API key; 6-month rolling index since May 2026 | [1][22] |
| **DeFade** | Bundle checks incl. fee fingerprint (`get_fee_fingerprint`) | MCP/API | [13][41] |
| Mobula | Sniper/bundler/insider tags (block proximity, fresh wallet, funding pattern) | API | [69] |
| Arkham | Entity labels, counterparties | No: plans from $100/mo; x402 pay-per-call in USDC (per-endpoint prices in its OpenAPI; ~$0.20/call seen) | [70][71] |
| Moralis | Balances/swaps; **no funding endpoint listed** | — | [72] |
| Shyft | Parsed tx history, but docs say history is "limited to past 3-4 days" | — | [73] |
| Open source | solwatch (Rust, tiered clusters with stop-nodes) [21]; pump-bundle-check (TS; signals: same tx, same Jito bundle, creator-funded, shared funder) [74]; Froth/Glass (MIT) [14]; MELT dataset (bundle IDs, funding) [75] | Free | — |
| Bridges | wheredidtheybridge (deBridge, Mayan, LI.FI, Wormhole, CCTP…) | — | [76] |

**Cheapest path for us.** Use our own RPC/relay data plus Helius gTFA at 10 credits per 100 txs. Do not use `funded-by` at 100 credits per wallet. Our skill notes say the only Helius key on the server belongs to a senior's pump-feed, so ask before spending its credits.

---

## 3. Known factory hiding tricks and counters

| Trick | Evidence | Counter |
|---|---|---|
| Fund the dev and buyers from a CEX withdrawal ("Binance-funded stealth wallets", sequential payouts with jitter) | [5][4][36] | Time-window CEX matching: same exchange, amounts within 1%, inside 30 min [13]; Bubblemaps Time Nodes [34]; check where *profits* go (deposit-address reuse) [35][37] |
| Fund a main wallet via CEX/mixer, then fan out; the funder never holds the token | [4] | Walk 2–3 hops with stop-nodes [20][13]; add non-holder intermediaries (Magic Nodes) [35] |
| Single-use relay hops **inside one tx** | [6] | Group by funding **tx signature** and fee payer, not funder address [6] |
| Long layered chains (6–9 hops) with decoy look-alike transfers | [7][8] | Follow amount-consistent paths (decoys are small); limit by time; flag "zero funder collisions across many wallets" as itself suspicious, because real users collide on CEX hot wallets [6] |
| Stake-account bounce (create + fund + withdraw a stake account in one tx; no System transfer appears) | [8][9] | Treat Stake-program `withdraw` (`stakeAccount → destination`, with `withdrawAuthority`) and `createAccount` into stake accounts as transfers |
| Privacy mixers / private swaps (Privacy Cash, Houdini, wallet "privacy aggregators") | [77][78] | Usually a dead end; use timing + amount matching and behaviour |
| Cross-chain funding (CCTP, Wormhole, deBridge, Mayan) | [36][76] | Bridge tracers [76]; treat bridge-out addresses as labelled nodes |
| Dev buys nothing; buyers bought later, not in slot 0, to dodge "bundle %" | [8][4] | Watch a wider window (DeFade: 3 min launch + 24 h delayed + late cohorts) [13] |
| Separate txs in one slot instead of one multi-wallet tx ("mass snipe") | [4] | Same-slot adjacency + tip + funding [1] |
| Hide the dev link with a "ghost" funding wallet | [33] | Funder of the ghost; fee payer of the buys; shared ALT |
| Volume bots: mother → 20–100 children, buy/sell 30–180 s apart, random 0.05–0.4 SOL, sweep back | [79] | Near-complete bipartite funding/sweep subgraph [79]; same-tx buy+sell by two signers [80] |
| Different creator wallets per copy + copycat names | [20][6][81] | Group creators by funding (top-1% groups create 58.6% of coins [20]); name/ticker catalogue across deployers [6] |
| Metadata creator ≠ fee payer (explorer "deployer" lists come back empty) | [6][82] | Define creator = fee payer of the tx with `create` [82][20]; read pump.fun `creator` arg separately [83] |

---

## 4. Recipe for our case: is the creator wallet of a copy wave linked to the whale (15–50 SOL, 10–60 s after create)?

### 4.1 Data to collect per wave (all from raw txs)

1. **Wave members.** All creates with the same (homoglyph-folded) name inside the wave window.
   - For each create tx keep: slot, block index, `accountKeys[0]` (fee payer), all signers, pump.fun `creator` arg, `recentBlockhash`, ALTs used, CU limit/price, tip transfers (destination ∈ Jito 8 + landing-service lists), dev buy SOL.
2. **Whale buys.** The first buy ≥15 SOL in 10–60 s after each create. Keep the same fields plus the token recipient owner and whether an ATA was created and who paid it.
3. **Money graph.** For every creator and whale, use gTFA `asc` with a time window of create −24 h … +6 h (10 credits per 100 txs [23]).
   - Extract System transfers, `createAccount` lamports, stake withdraws, token transfers and `closeAccount` destinations, with the **tx signature and fee payer** of each.
   - Bitquery's creator-funding dataset already holds 24 h of creator inflows if buying data is cheaper than calls [12].
4. **Hub list.** Addresses with ≥1,000 signatures [21], Dune `cex.addresses` [38], pump.fun program/curve/fee accounts, Jito/landing tip accounts, terminal fee wallets [46].

### 4.2 Link tests (score per creator–whale pair)

| Test | Score (our proposal, not from a source) |
|---|---|
| Whale tx signed or fee-paid by a creator-family key; or a creator-family key paid the whale's ATA rent | 1.0 (proof) |
| Direct SOL/token transfer creator-family ↔ whale (any direction, ±6 h), System-owned counterparties only | 1.0 |
| Whale's pre-buy inflow and creator's pre-create inflow sit in the **same tx**, or in txs with the same fee payer | 0.9 |
| Common non-hub funder at hop 1 / hop 2 / hop 3 | 0.8 / 0.5 / 0.3 |
| Common post-dump sink (≤3 hops, ≤6 h) or same CEX **deposit address** | 0.8 |
| Same private ALT or same ALT authority | 0.7 |
| Same durable-nonce authority | 1.0 (rare) |
| Same `recentBlockhash` (gap ≥2 slots) | 0.4 |
| CEX withdrawals from the same exchange within 30 min and amounts within 1% | 0.3 |
| Exact CU price + CU limit + tip amount + tip service equal, value not a common preset | 0.2 |
| Fixed whale size pattern + appears after this family's waves far more than after random launches (lift ≥5× vs hour-matched placebo, n ≥10) | 0.5 |

- Union pairs at total ≥1.0, with any single proof-grade test, or with two independent medium tests.
- Never union through a hub.
- Report tiers the way solwatch does (proven / probable / lead) instead of one bubble map [21].

### 4.3 What a live bot can see in about 1 s

- **At create time (0 s):** creator fee payer and signers, creator balance (`preBalances`), dev buy, tip service, CU fingerprint, ALT, blockhash.
- **Within about 1 s, only if we keep our own streaming index:** the creator's funder. This needs an in-memory map of every System transfer from the last ~24 h, filled from the same feed. No funded-by call can return in 1 s. With the index, the 0–4 s pre-create funding (our skill notes) and the funding tx signature are known at create time.
- **At the whale's buy (10–60 s):** fee payer/signers, ATA payer, blockhash, ALT, tip/CU fingerprint, its funder from the index, plus the cross-wave co-occurrence count from our launch tables. That covers tests 1–3, 4 (hop 1–2), 6, 8–11.
- **Only later:** sinks/consolidation, close-account destinations, deposit-address reuse, Jito explorer bundle IDs.

### 4.4 Honest expectations

- The tools that find factory clusters mostly find them through **slot-0 funding and same-block behaviour** [15][66][84].
  - In MELT, funding links cover more supply (28.2%) than same-tx (9.2%) or Jito-bundle links (16.0%) [15].
  - A 10–60 s whale is outside most of those methods.
- If the whale is the factory's own pump, the most likely surviving links are §1.3/1.4 (funding tx / shared purse at hop 2–3), §1.5 (shared sink after the dump) and §1.15 (it repeats across that family's waves).
- If none of these fire across many waves, the honest reading is "not shown to be linked". That is not the same as "unlinked": CEX-funded, mixer-funded, separately-swept wallets cannot be linked from public chain data alone [4][6].
- Expect false links from copy-trade bots that follow every hot name. That is what the placebo test is for [10].

---

## Sources
1. https://terminal.raiden.wtf/blog/pump-fun-bundle-checker
2. https://solbundler.app/solana-bundle-checker
3. https://solana.com/upgrades/durable-nonce-deprecation
4. https://docs.trench.bot/bundle-tools/bundle-scanner-guide
5. https://github.com/ZenyyDEV/pumpfun-stealth-bundler
6. https://rugburn.io/blog/funded-before-the-token-existed
7. https://bitquery.io/investigations/cyberleek-deployer-funding-trace
8. https://iriscan.app/case/lj2mkc5a-zadxqlmvqmc2
9. https://phemex.com/news/article/proxima-uses-throwaway-stake-accounts-to-hide-sol-fee-collection-from-analytics-tools-101261
10. https://arxiv.org/abs/2607.02795
11. https://arxiv.org/abs/2610.39458v1
12. https://bitquery.io/datastore/datasets/pumpfun-creator-funding
13. https://defade.org/blog/what-defade-checks-in-a-bundle
14. https://froth.cc/method
15. https://arxiv.org/html/2602.13480v2
16. https://sps.guide/docs/reports/heuristics
17. https://unbundle.fun/research/self-lock-thin-float
18. https://bitquery.io/investigations/kimchi-pumpfun-launch-snipers
19. https://fluxrpc.com/docs/rugcheck/insider-trading-detection
20. https://arxiv.org/html/2609.10246v1
21. https://docs.rs/solwatch/latest/src/solwatch/checks/cluster.rs.html
22. https://terminal.raiden.wtf/blog/solana-insider-wallets-funding-clusters
23. https://www.helius.dev/docs/rpc/gettransactionsforaddress
24. https://data.birdeye.so/docs/data-api/wallet-networth-pnl/get-wallet-v2-funded-by
25. https://github.com/enlomy/pumpfun-bundler
26. https://github.com/solana-foundation/solana-com/blob/main/apps/docs/content/docs/en/tokens/basics/close-account.mdx
27. https://docs.jito.wtf/lowlatencytxnsend/
28. https://solscanner.org/jito-bundle-explorer
29. https://github.com/weeaa/jito-go/blob/fb024ace/api/types.go
30. https://solana.com/docs/core/transactions/durable-nonces
31. https://tierzero.dev/blog/solana-durable-nonces-presigned-bot-transactions
32. https://devbundler.com/blog/address-lookup-tables-explained
33. https://github.com/iSyqozz/pump.fun-bundler
34. https://wiki.bubblemaps.io/bubblemaps-v2/time-nodes
35. https://wiki.bubblemaps.io/bubblemaps-v2/magic-nodes
36. https://blockchain.news/flashnews/pre-funded-cex-wallet-cluster-sniped-yzy-at-launch-on-chain-links-to-hayden-davis-kelsier-warn-traders
37. https://xemas.io/guide/exchange-wallet-detection
38. https://docs.dune.com/data-catalog/curated/cex-flows/addresses
39. https://www.helius.dev/docs/api-reference/wallet-api/funded-by
40. https://preconfs.io/use-cases/priority-fee-pricing/
41. https://glama.ai/mcp/servers/DeFadeLtd/defade-sdk/tools/get_fee_fingerprint
42. https://use.temporal.xyz/nozomi/tipping-and-faq
43. https://docs.bloxroute.com/solana/trader-api/introduction/tip-and-tipping-addresses
44. https://bitquery.io/investigations/solana-jito-tips-trading-app-fees
45. https://arxiv.org/html/2607.28424
46. https://raw.githubusercontent.com/DefiLlama/dimension-adapters/master/dexs/trojan/index.ts
47. https://arxiv.org/abs/2610.41597
48. https://www.helius.dev/docs/billing/rate-limits
49. https://helius.dev/docs/billing/credits
50. https://www.helius.dev/blog/introducing-gettransfersbyaddress
51. https://www.helius.dev/wallet-api
52. https://pro-api.solscan.io/pro-api-docs/v2.0/reference/v2-account-funded-by
53. https://pro-api.solscan.io/pro-api-docs/v2.0/docs
54. https://data.birdeye.so/docs/data-api/wallet-networth-pnl/post-wallet-v2-tx-first-funded
55. https://docs.bitquery.io/docs/usecases/wallet-provenance
56. https://docs.bitquery.io/docs/plans/how-billing-works/
57. https://docs.dune.com/data-catalog/solana/account-activity
58. https://dune.com/queries/4292132
59. https://docs.dune.com/data-catalog/curated/token-transfers/solana/solana-token-transfers
60. http://yespress.io/flipside
61. https://github.com/jito-labs/mev-protos/blob/master/json_rpc/http.md
62. https://docs.bubblemaps.io/data/api/tokens/map
63. https://wiki.bubblemaps.io/bubblemaps-v2/how-does-it-work
64. https://fluxrpc.com/docs/rugcheck/getTokenInsiderGraph
65. https://trench.bot/clusters
66. https://gmgn.ai/blog/what-is-a-meme-coin-bundle
67. https://docs.solanatracker.io/guides/sniper-detection
68. https://github.com/agiprolabs/claude-trading-skills/blob/main/skills/sybil-detection/references/bundler_detection.md
69. https://docs.mobula.io/almanac/detecting-snipers-bundlers
70. https://arkm.com/api/docs/getting-started/access
71. https://api.arkm.com/x402/openapi.json
72. https://docs.moralis.com/data-api/solana/wallet/overview
73. https://docs.shyft.to/solana-apis/transactions/transaction-apis
74. https://github.com/opsec-bot/pump-bundle-check
75. https://github.com/git-disl/MELT
76. https://wheredidtheybridge.com/
77. https://cryptobriefing.com/binance-hacker-sol-privacy-cash-mixer/
78. https://houdini.com/
79. https://tierzero.dev/blog/pump-fun-volume-bot-wash-trading-detection-solana
80. https://bitquery.io/investigations/solana-volume-bots
81. https://aporius.com/blog/pumpfun-betas-why-every-runner-spawns-copies/
82. https://dev.to/tdkrhuang/how-to-find-the-dev-wallet-of-a-pumpfun-token-and-verify-it-yourself-oe9
83. https://github.com/pump-fun/pump-public-docs/
84. https://bitquery.io/investigations/pump-fun-snipers-bundles
