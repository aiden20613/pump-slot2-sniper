# Live trading plan (drafted 2026-11-19, NOT started; waiting for Aiden's go)

Full analysis of the seniors' live engines: delegation deleg_4d8a237f (read-only), stats scripts in
/root/.hermes/cache/scratch/live_engines/. Rule: the live bot uses exactly the backtested rules; any change needs Aiden's OK.

## Phase 0: Aiden's decisions (open)
1. Model: fp top 1% (suggested; daily-retrain backtest: test +1.27 SOL/day, max DD -0.59; val DD -1.00) or fp top 2% (+1.60, DD -0.66 / -1.28).
2. Size 0.1 SOL (as backtested). 0.05 = rule change, needs OK.
3. Budget ~4 SOL (4x backtest max DD) + ~0.05 SOL for fees/rent.
4. Aiden's OWN Helius key, saved by him on the server in a mode-600 file (never in chat; never pump-feed's key).
5. Approve safety brakes: (a) max 5 open positions, (b) no buy if balance after fees < 0.1 SOL, (c) pause new buys at -1.5 SOL (sales continue).

## Phase 1: build (no money)
- New pm2 app aiden-live on the same decisions; paper bot unchanged beside it.
- Fresh wallet created on the server, key in a mode-600 file, never printed; only the pubkey shown.
- Tx like skadoosh's tx.rs/pump.rs: CU 130k @ 100k microlamports, idempotent ATA (Token-2022 aware), buy_exact_sol_in with 15% slippage, curve_v2 + buyback accounts, creator-vault hedge, Sender tip ~0.0002 SOL; sell + CloseAccount + tip; stop loss at any price.
- Helius Sender (skipPreflight, maxRetries 0, keep-alive ping), RPC thread for blockhash/balance/statuses; fills from our own TradeEvent on the feed.
- Live exits checked on every trade of a held mint + 120 s timer; sale re-send after 8 s, backoff 0.4*n s; 6023 recount; 6005 -> PumpSwap sale.
- Persist positions; reconcile on restart; nightly retrain must not restart live while holding.
- Log skadoosh-style per trade; daily live-vs-paper per coin report.

## Phase 2: dry run, 1 day (simulateTransaction only, nothing sent)
## Phase 3: small live test, 2-3 days, with go; pass = landing/fill like skadoosh (0.8% buy fails at slot 2, 79% slot-2 landing) and live vs paper within ~1 pt/trade; stop at the agreed loss.
