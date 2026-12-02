import json, pandas as pd, rpc
W=pd.read_parquet('/root/.hermes/cache/scratch/groups/coin_wallets.parquet')
mint=[m for m in W.mint.unique() if m.startswith('6eJMRc')][0]
w=[x for x in W[(W.mint==mint)&(W.role=='seller:never_bought')].wallet if x.startswith('DQDXFg')][0]
s=rpc.call('getSignaturesForAddress',[w,{'limit':20}])
s=sorted(s,key=lambda x:x['slot'])
print([(x['slot'],x['err'] is not None) for x in s][:12])
sg=json.load(open('/root/.hermes/cache/scratch/earlywarn/sigs/8681dce56231.json')); ss=set(x['sig'] for x in sg)
print('mint sigs n',len(sg),'min slot',min(x['slot'] for x in sg))
for x in s[:3]:
    tx=rpc.call('getTransaction',[x['signature'],{'encoding':'jsonParsed','maxSupportedTransactionVersion':1}])
    keys=[a['pubkey'] for a in tx['transaction']['message']['accountKeys']]
    ins=tx['transaction']['message']['instructions']+[i for ii in tx['meta']['innerInstructions'] for i in ii['instructions']]
    print(x['slot'], 'in mint sigs', x['signature'] in ss, 'mint in keys', mint in keys, 'version', tx.get('version'))
    for i in ins: print('   ', i.get('program'), (i.get('parsed') or {}).get('type') if isinstance(i.get('parsed'),dict) else i.get('programId'), json.dumps((i.get('parsed') or {}).get('info',{}))[:250] if isinstance(i.get('parsed'),dict) else '')
rpc._save()
