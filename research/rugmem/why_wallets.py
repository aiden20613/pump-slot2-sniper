exec(open('why_rugs.py').read().split("C = bst.predict")[0])
cols = ['n_buyers01', 'w_known', 'w_hist_n', 'w_mean', 'w_max', 'w_min', 'w_pos']
print(P.groupby('grp')[cols].median().round(4).to_string())
print('\nshare with w_known==0 (no buyer has history):', P.assign(z=P.w_known.fillna(0) == 0).groupby('grp').z.mean().round(2).to_dict())
C = pd.DataFrame(bst.predict(P[FE], pred_contrib=True, num_threads=2)[:, :-1], columns=FE, index=P.index)
print('w_* contribution sum (mean) by group:', C[[c for c in FE if c.startswith('w_')]].sum(axis=1).groupby(P.grp).mean().round(4).to_dict())
print('all launches median:', D[cols].median().round(4).to_dict())
