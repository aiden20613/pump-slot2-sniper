import json, pandas as pd, rpc
S='/root/.hermes/cache/scratch/earlywarn'
W=pd.read_parquet('/root/.hermes/cache/scratch/groups/coin_wallets.parquet')
C=pd.read_parquet(f'{S}/curve.parquet')
for tid,pref in [('8681dce56231','6eJMRc'),('0700de97f097','GqwwPS')]:
    mint=[m for m in W.mint.unique() if m.startswith(pref)][0]
    sg=json.load(open(f'{S}/sigs/{tid}.json')); ss={x['sig']:x for x in sg}
    for w in list(W[(W.mint==mint)&(W.role=='seller:never_bought')].wallet)[:2]:
        sell=C[(C.mint==mint)&(C.user==w)&(C.isb==0)].sort_values('slot').iloc[0]
        s=rpc.call('getSignaturesForAddress',[w,{'limit':4,'before':sell.sig}])
        for x in s:
            tx=rpc.call('getTransaction',[x['signature'],{'encoding':'jsonParsed','maxSupportedTransactionVersion':1}])
            keys=[a['pubkey'] for a in tx['transaction']['message']['accountKeys']]
            ins=tx['transaction']['message']['instructions']+[i for ii in tx['meta']['innerInstructions'] for i in ii['instructions']]
            tys=[(i.get('program'),(i.get('parsed') or {}).get('type') if isinstance(i.get('parsed'),dict) else i.get('programId')[:6]) for i in ins]
            print(pref, w[:6], 'sell slot', sell.slot, '| tx slot', x['slot'], 'err', x['err'] is not None, 'in mint sigs', x['signature'] in ss, 'mint in keys', mint in keys, tys[:8])
            xf=[i['parsed']['info'] for i in ins if isinstance(i.get('parsed'),dict) and i['parsed'].get('type') in ('transfer','transferChecked')]
            print('    ', json.dumps(xf)[:400])
rpc._save()
