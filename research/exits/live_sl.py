"""Live stop-loss exits (data-live/trades.jsonl, last row per id, closed, real): booked ret distribution + trigger price."""
import json, numpy as np, pandas as pd
rows = {}
with open('/root/aiden-bot/data-live/trades.jsonl') as fh:
    for line in fh:
        try: r = json.loads(line)
        except Exception: continue
        rows[r.get('id')] = r
L = []
for r in rows.values():
    if r.get('state') != 'closed' or r.get('dry'): continue
    s = r.get('sale') or {}
    L.append(dict(reason=str(s.get('reason')), ret=r.get('ret'), trig=s.get('trigger_x'), ms=s.get('ms'), model=r.get('model')))
L = pd.DataFrame(L); print('closed live trades', len(L)); print(L.reason.value_counts().head(8).to_string())
sl = L[L.reason.str.contains('stop', case=False)]
print(f"stop-loss exits n={len(sl)}  mean ret {sl.ret.mean()*100:+.1f}%  median {sl.ret.median()*100:+.1f}%  share < -40%: {(sl.ret < -.4).mean()*100:.0f}%  < -60%: {(sl.ret < -.6).mean()*100:.0f}%")
if sl.trig.notna().any(): print(f"trigger price x (trade that fired the stop): median {sl.trig.median():.3f}, share <= 0.6: {(sl.trig <= 0.6).mean()*100:.0f}%, <= 0.4: {(sl.trig <= 0.4).mean()*100:.0f}%")
print(pd.cut(sl.ret, [-1.01, -0.6, -0.5, -0.4, -0.3, -0.2, 0.5]).value_counts().sort_index().to_string())
