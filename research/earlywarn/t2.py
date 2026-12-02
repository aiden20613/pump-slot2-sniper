import json, rpc
bad=[l for l in open('/root/.hermes/cache/scratch/earlywarn/errors.log')]
# find a sig that failed: re-run one candidate quickly
r=rpc.call('getTransaction',['3VcumSKLSMi2b5sjTJzcu4Ex9yeXuibtTgKiq3uYBSMuYXc5nffqtYW6jRkcu3QYM3WesAucPoHtNDLtxWJZp1nR',{'encoding':'jsonParsed','maxSupportedTransactionVersion':1}])
print(r is not None, r and r.get('version')); rpc._save()
