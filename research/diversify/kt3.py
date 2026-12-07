import pandas as pd, numpy as np
P=pd.read_csv('pairs_final.csv'); g=P[(P.main=='FIX')&(P.cand=='FT_q98')&np.isclose(P['size'],0.085)&(P.per=='ALL')]
print('pen mean pt', (g.pen*100).round(3).tolist())
print(g[['seed','main_sol','main_dd','comb_sol','comb_dd','c_sol','c_dd','corr','overlap']].round(3).to_string())
