"""real_trades.py REPLAYDIR...: the live whale bot's real trades (data-live-whale/trades.jsonl, dry=false, not probe,
closed/failed, opened up to the backtest table's end 6 Dec 22:37:23 = compare_ext.py's 655) -> which ones the replay's c2
keeps, vs pit_bt_ext selC2 (compare_ext.txt: 252 kept). Also participants agreement replay vs backtest on all launches."""
import sys, json, glob, collections
import pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'
P = pd.read_parquet(f'{S}/ext/linked_pit_ext.parquet').set_index('mint')
R = {}
for l in open('/root/aiden-bot/data-live-whale/trades.jsonl'):
    r = json.loads(l); R[r['id']] = r
L = pd.DataFrame(R.values())
L = L[(L.dry == False) & (L.probe != True) & L.state.isin(['closed', 'failed']) & (L.opened_at <= P.ts.max() + 1)].copy()
L['net'] = L.chain_net_sol.where(L.chain_net_sol.notna(), L.net_sol)
L['bt_c2'] = L.mint.map(P.selC2).fillna(False).astype(bool)
print(f'real trades {len(L)}, backtest c2 keeps {int(L.bt_c2.sum())} (net {L[L.bt_c2].net.sum():+.3f} SOL)')
for rp in sys.argv[1:]:
    rows = {}
    for f in sorted(glob.glob(f'{rp}/*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['type'] == 'dec' and r['mint'] not in rows: rows[r['mint']] = r
    L['rp_c2'] = L.mint.map(lambda m: bool((rows.get(m) or {}).get('c2')))
    L['rp_buy'] = L.mint.map(lambda m: bool((rows.get(m) or {}).get('buy')))
    k = L[L.rp_c2]
    print(f'{rp.split("/")[-1]}: replay rule-a signal on {int(L.rp_buy.sum())}/{len(L)} real trades; c2 keeps {len(k)} (net {k.net.sum():+.3f} SOL, '
          f'wins {int((k.net > 0).sum())}); same as backtest c2 {int((L.rp_c2 & L.bt_c2).sum())}, only replay {int((L.rp_c2 & ~L.bt_c2).sum())}, '
          f'only backtest {int((~L.rp_c2 & L.bt_c2).sum())}')
# participants: replay (creator + slot 0-1 buyers) vs backtest parts, all launches 30 Nov - 5 Dec (6 Dec backtest creator = signer)
T = pd.read_parquet(f'{S}/ext/launch_pit.parquet', columns=['mid', 'mint', 'creator', 'day'])
S0 = pd.read_parquet(f'{S}/ext/s0.parquet'); S0 = S0[S0.isb == 1]
m2 = dict(zip(T.mid, T.mint)); pb = collections.defaultdict(set)
for m, u in zip(S0.mid.values, S0.user.values): pb[m2[m]].add(u)
for m, c in zip(T.mint.values, T.creator.values): pb[m].add(c)
rows = {}
for f in sorted(glob.glob(f'{sys.argv[1]}/*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r['type'] == 'dec' and r['mint'] not in rows: rows[r['mint']] = r
cnt = collections.Counter()
for m, d in zip(T.mint.values, T.day.values):
    if d >= '2026-12-06': continue
    a = set((rows.get(m) or {}).get('parts') or []); b = pb[m]
    cnt['n'] += 1; cnt['same'] += a == b; cnt['rp_superset'] += a > b; cnt['bt_superset'] += b > a
print('participants 30 Nov-5 Dec, replay vs backtest:', dict(cnt))
