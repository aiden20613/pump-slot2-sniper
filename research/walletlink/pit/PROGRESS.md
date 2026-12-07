# walletlink/pit progress
- Relay pass A (creates + create txs, 148 files) and pass B (slot 0-1 buys, >=15 SOL buys, multi-user txs) at 5 procs, a few min each.
- Targets 30 Nov-6 Dec 02:28 UTC (93,821 launches); whale events reproduce launch_whale 612/612; 208 whale wallets (737 whale coins).
- Helius free keys: ~770 calls total (fetchw 409+111, fetch_older 231, accounts 9, tests ~10). 0 x 429.
- pit_bt.py (35 s), LAG=600 robustness, extra.py, stream_bt.py, plot_pit.py -> pnl_pit.png. FINDINGS.md written. DONE.
- EXT (6 Dec 22:40 UTC): relay 6 Dec 02-22 -> ext/x (pass A+B), targets_ext.py, whales_ext.py (35 new whales), fetchw/fetch_older
  for new whales only (123 Helius calls + 9 accounts, 0 x 429), pit_bt_ext.py (in-sample reproduces exactly), compare_ext.py
  (compare_ext.txt), plot_live_vs_c2.py -> pnl_live_vs_c2.png.
