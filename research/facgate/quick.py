import sys, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *
G = load_g(); S = load_scores('ALL', 1); base = sim(picks_rule(S, G))
rows = []
for rule in ['BASE'] + sys.argv[1:]:
    for mode in (['-'] if rule == 'BASE' else ['FILT', 'RECUT', 'FIX25']):
        if rule == 'BASE': Y = base
        else:
            gm = gate(G, rule)
            Y = sim(picks_rule(S, G, gm, line={'FILT': 'old', 'RECUT': 'q98'}.get(mode), fixed=0.025 if mode == 'FIX25' else None))
        d = dict(rule=rule, mode=mode)
        for per in PER:
            st = stats(Y, per, base); d[f'{per[:4]}_day'] = st['sol_day']; d[f'{per[:4]}_dd'] = st['dd']
        d['T_buys'] = stats(Y, 'TUNE')['buys_day']
        rows.append(d)
pd.set_option('display.width', 250); print(pd.DataFrame(rows).round(3).to_string(index=False))
