import os, subprocess, datetime as dt
from zoneinfo import ZoneInfo
ET = ZoneInfo('America/New_York')
runs = [('today (Nov 23 ET, until 19:00 ET export end)', dt.datetime(2026, 11, 23, 0, 0, tzinfo=ET), 'today_full.png'),
        ("today's losing period (from the 14:27 ET peak)", dt.datetime(2026, 11, 23, 14, 27, tzinfo=ET), 'today_drop.png')]
for title, t0, png in runs:
    env = dict(os.environ, T0=str(t0.timestamp()), OUT='/root/aiden-bot/research/rugmem/' + png, TITLE=title)
    print('=====', title); print(subprocess.run(['/root/.hermes/venvs/img/bin/python', 'live_window.py'], env=env, capture_output=True, text=True).stdout)
