# Creator-wallet inputs from the create tx (2026-11-23)

- extract.py: relay-*.ndjson.gz -> raw/<day>.parquet (zcat | grep transactionNotification + `Instruction: Create(V2)"`; CPI events from innerInstructions; pre/post balances). ~45 s/day, 2 jobs.
- build.py: feats.parquet (13 cw_* inputs, NaN when the full tx was not at decision). 100% of 830k launches matched, creator 100% equal, dev_sol == creator buy 99.0%.
- verify.py -> verify_factory.csv: 27/27 found; on the 24 funded <=5 s before the create, the create-tx pre-balance equals the RPC funding amount exactly.
- wf.py G|H seeds (copy of rugmem/wf.py), eval.py (rugmem/eval.py with C10 only; base/F1 scores from rugmem/scores), plot.py -> creator_pnl.png, importance.py -> importance_new.csv, factory_shape.csv.
- Result: creator inputs add ~7% of gain but don't separate factory coins (pre-balance looks like a normal wealthy dev). G+C10+pause best ALL DD (-0.33 vs -0.39 base+C10+pause) but only from VAL; TEST/RECENT slightly worse than base+C10. Not recommended over base+C10.
