import pandas as pd
D=pd.read_parquet('/root/.hermes/cache/scratch/earlywarn/trades.parquet'); D=D[D.state=='closed']
print(len(D),(D.ret<-0.4).sum(),(D.ret>0.1).sum(),((D.ret>=-0.4)&(D.ret<=0.1)).sum(), (D.ret>0).sum())
print(D.mint.nunique(), D.net.sum())
print(((D.sale_slot-D.buy_slot)).describe())
print(D.tp.value_counts())
