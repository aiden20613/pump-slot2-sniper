hotfix (2 Dec 2026): monotone constraints / dropped 1h inputs vs factory copy-spray bait. SIMULATED walk-forward.
wf.py (f1fix wf + monotone / drop; variants <BASE>_<A|B1|B2|AB|ABB>), sched.py (task queue, nightly-window throttle),
ext/ (f1fix replay/prep copies -> 2 Dec cache to 17:30 UTC), score2.py (rescore saved 2 Dec models on ext), det1202.py
(factory P for 2 Dec, parity vs live fac_p: corr 0.992, same 0.2 decision 98%), eval.py, report.py, rerank.py, plot.py.
Results: report_final.txt, rerank_final.txt, STAGE_*.txt, pnl_hotfix.png.  Verdict: V1F_A + veto 0.2 passes (just); sprays not fixed.
Note: research V1F 2 Dec cut 0.01226 vs live f1fix.json 0.01414 (live trains on pipeline-fac cache; 99.5% same decisions, f1fix/live/parity_1202.txt).
