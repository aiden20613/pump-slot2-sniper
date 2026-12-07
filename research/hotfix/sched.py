"""Task scheduler for wf.py: tasks file lines 'VAR SEED DAY'; runs up to N (default 8) wf.py processes (NT=1) inside the
caller's scope; during the nightly windows 18:40-19:00 and 00:40-01:00 UTC it runs at most 3 and sets the scope to 300%/6G
(starting 3 min before so running tasks drain), then restores 800%/12G.
    python sched.py TASKFILE SCOPE_UNIT [N]
"""
import os, subprocess, sys, time, datetime as dt
R = '/root/aiden-bot/research/hotfix'; PY = '/root/skadoosh-pump/.venv/bin/python'
tf, unit = sys.argv[1], sys.argv[2]; NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 8
tasks = [l.split() for l in open(tf) if l.strip()]
tasks = [t for t in tasks if not os.path.exists(f'{R}/cache/scores/{t[0]}_s{t[1]}_{t[2]}.parquet')]
def window(now):
    m = now.hour * 60 + now.minute
    return any(a - 3 <= m < b for a, b in ((18 * 60 + 40, 19 * 60), (40, 60)))
def setq(low):
    q, mem = ('300%', '6G') if low else ('800%', '12G')
    subprocess.run(['systemctl', 'set-property', '--runtime', unit, f'CPUQuota={q}', f'MemoryMax={mem}'], check=False)
    print(time.strftime('%H:%M:%S'), 'scope ->', q, mem, flush=True)
run = []; low = False
print(time.strftime('%H:%M:%S'), len(tasks), 'tasks', flush=True)
while tasks or run:
    run = [p for p in run if p.poll() is None]
    w = window(dt.datetime.utcnow())
    if w and not low and len(run) <= 3: setq(True); low = True
    if not w and low: setq(False); low = False
    try: NMAX = int(open(os.environ.get('NMAXF', f'{R}/nmax.txt')).read())       # live-adjustable worker count
    except Exception: pass
    lim = min(3, NMAX) if w else NMAX
    while tasks and len(run) < lim:
        v, s, d = tasks.pop(0)
        if os.path.exists(f'{R}/cache/scores/{v}_s{s}_{d}.parquet'): continue
        log = open(f'{R}/logs/wf_{v}_s{s}.log', 'a')
        run.append(subprocess.Popen([PY, f'{R}/wf.py', v, s, d], stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'NT': '1', 'OMP_NUM_THREADS': '1'}))
    time.sleep(5)
print(time.strftime('%H:%M:%S'), 'ALL_DONE', flush=True)
