"""write cache/gate_<NAME>.parquet (gated mints over all rows) for a rule; LAB = hindsight broad label (training-only use)."""
import sys, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *
G = load_g()
for name in sys.argv[1:]:
    rule = name.replace('+', '|')
    gm = (G.broad == 1) if rule == 'LAB' else gate(G, rule)
    pd.DataFrame({'mint': G.index[gm.to_numpy()]}).to_parquet(f'{C}/gate_{name}.parquet', index=False)
    print(name, 'gated', int(gm.sum()), f'{100*gm.mean():.2f}%')
