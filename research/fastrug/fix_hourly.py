p = '/root/aiden-bot/research/fastrug/hourly.py'; s = open(p).read()
a = """    full_ix = np.nonzero(busy & (ts < p1))[0]
    full = lgb.Dataset(X_of(full_ix), y[full_ix], feature_name=names, reference=ref, free_raw_data=False,
                       params={'max_bin': 255, 'verbose': -1}).construct()
"""
b = """        if os.environ.get('REBIN'):
            ds = lgb.Dataset(X_of(itr), y[itr], weight=w, feature_name=names, reference=ref, free_raw_data=True)
        else:
            ds = full.subset(np.searchsorted(full_ix, itr).astype(np.int32))
            if w is not None: ds.set_weight(w)
"""
assert a in s and b in s
s = s.replace(a, '').replace('    # every busy row binned ONCE with the pre-period bins; each hour trains on a subset (no re-binning)\n',
                             '    # (a subset-of-one-binned-Dataset shortcut was tried and dropped: weighted subsets did not reproduce the re-binned result)\n')
s = s.replace(b, "        ds = lgb.Dataset(X_of(itr), y[itr], weight=w, feature_name=names, reference=ref, free_raw_data=True)\n")
open(p, 'w').write(s)
