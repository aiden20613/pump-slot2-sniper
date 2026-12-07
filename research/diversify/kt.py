import pandas as pd, numpy as np
C=pd.read_csv('choice_final.csv'); C=C[C.main=='FIX'].set_index('cand')
cols=[]
for c in ['FT_q98','FT_fix0.015','FT_fix0.02','FT_fix0.025','NIGHT','FTX_q98','V4t99','V4t','V4w','ens','base','base99','X50']:
    r=C.loc[c]; s=f"{c:12s} sz {r['size']:.3f} fit {r.fits} ov {r.ALL_ov if pd.notna(r.get('ALL_ov')) else r.TUNE_ov:3.0f} rugov {r.ALL_rugov if pd.notna(r.get('ALL_rugov')) else r.TUNE_rugov:3.0f} corrALL {r.get('ALL_corr',np.nan):+.2f} corrT/T {r.TUNE_corr:+.2f}/{r.TEST_corr:+.2f}"
    for p in ['TUNE','TEST','NEW','D2','ALL']:
        if pd.notna(r.get(f'{p}_comb_sol')): s+=f" | {p} {r[f'{p}_comb_sol']:+.2f} {r[f'{p}_comb_dd']:+.2f}/{r[f'{p}_comb_ddw']:+.2f} (V1F {r[f'{p}_main_sol']:+.2f} {r[f'{p}_main_dd']:+.2f}/{r[f'{p}_main_ddw']:+.2f}) b{int(r[f'{p}_better'])}"
    s+=f" | c@sz TUNE {r.TUNE_c_sol:+.3f} TEST {r.TEST_c_sol:+.3f} NEW {r.get('NEW_c_sol',np.nan):+.3f} D2 {r.get('D2_c_sol',np.nan):+.3f} ddw TUNE {r.TUNE_c_ddw:+.2f} TEST {r.TEST_c_ddw:+.2f} NEW {r.get('NEW_c_ddw',np.nan):+.2f} pct {r.TUNE_c_pct:+.1f}/{r.TEST_c_pct:+.1f}"
    print(s)
