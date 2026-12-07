# walletlink progress

- 20:10 CST start. Read skills (rug-rules 'Wallet groups', factory funding notes). Data: scratch/whale/launch_whale.parquet (30 Nov-4 Dec), data-live-whale/decisions.jsonl (5-6 Dec), data-rugrec funding (creator funder at launch, free hop 1).
- First look: whales ENa7, FhQt6N, CzDqKn, Gb2bkW, 7xL1BY all pump ONLY the dev-buy 3.4568 SOL factory (1,367 copies, 1,310 creators, 30 Nov-4 Dec); GLjbT9 + 6Jq9E6 only the 3.4864 factory (Tesla / ni hao cat). Every pumped coin has its own creator.
- RPC: Helius `getTransactionsForAddress` (full txs, 1,000/call, 10 credits per 100 txs) works on the free keys -> used instead of per-tx getTransaction.
- ENa7's very first tx (18 Nov): a 3-signer tx by 6akpwYMn... that touches ENa7 AND 9fvhgeES... (another whale wallet, 3 coins 30 Nov). To be checked.
- 21:40 depth-0 histories for 15 whales + 1,174 creators fetched (gTFA). A wide depth-1 BFS was stopped: co-signer fan-out exploded and big pages cost too many credits; kept a capped funding-only depth-1 partial (~600 wallets).
- edges.py = strict edges (cosign only when BOTH signed; fee payer only when the wallet signed; >=0.05 SOL; rent/close; token = medium; spray = weak). First loose version had noise (non-signing account mentions, 1-lamport dust spam): rejected.
- RESULT (links.py, strong edges, hubs excluded): pumped creators linked to their whale within 2 hops 213/239 (89%), direct 68 (28%); same-wave copies not pumped by that whale 201/486 (41%); control creators 0/411. 13/15 whales linked; the two unlinked (6Z91Dg, 2HXRy3) buy random non-factory launches.
- Mechanism verified on raw txs: the creator's CREATE tx is co-signed by 3 'bundle buyer' wallets (0.8/1.1/1.2 SOL), and the same bundle wallets co-sign a 'close empty token accounts' tx together with the whale (e.g. ENa7 + 83krph/Bf3tvB/39fRKH, sig 5XLU9k...). FNpiJG: the creator pays the fee and signs the whale's own 67 SOL buy, SOL routed creator -> 228Cqs -> whale in the same tx (52R7Nvc1...).
- WEB_METHODS.md read: added fingerprints / placebo notes; co-signing = proof grade there too.
- next: step 4 point-in-time backtest (slot-0 wallets of a new launch already co-signed with a known whale?).
- 22:50 step 4: slot 0-1 buyers for all 79,933 launches decoded from pump-feed relay (xs0.py, 121 files, ~10 min). bt_link.py reproduces the live rule (+3.09 / drop 0.68 / 1,798 buys). Linked-only: +2.29 / 0.52 / 858 buys (+8.9%/buy vs +2.6% for unlinked). Buying linked launches without a whale: -0.44.
- Fingerprints (fp.py), whale-whale groups, graph.png, pnl_link.png, FINDINGS.md written. DONE (~3 h 20 min, ~4k Helius calls).
