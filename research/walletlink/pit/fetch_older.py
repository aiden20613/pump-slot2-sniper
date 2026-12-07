"""Older part for busy whales (capped at 6,000 newest txs in fetchw.py): [23 Nov, first fetched tx) newest-first,
cap 14,000 more, stored as '<addr>|older' in hist_pit.sqlite."""
import os, sys, json
os.environ['CAP'] = '14000'
import fetchw
from concurrent.futures import ThreadPoolExecutor
rows = fetchw.db().execute('select addr, meta from h').fetchall()
todo = [(a, json.loads(m)) for a, m in rows if '|' not in a and json.loads(m).get('busy')]
print('busy', len(todo), flush=True)
def job(x):
    a, m = x
    return fetchw.get(a, lt=int(m['first']), key=a + '|older')
with ThreadPoolExecutor(6) as ex:
    for a, mm, how in ex.map(job, todo):
        print(a[:8], how, mm.get('n'), 'busy' if mm.get('busy') else '', mm.get('calls'), flush=True)
print('calls', fetchw.calls[0], fetchw.rpc.STATS)
