# link_f1fac PROGRESS (started 7 Dec 12:01 UTC)
- 12:05 F1 matrix = COPY of scratch/link_all/V first 97 cols (prep_f1.py) -> scratch/link_f1fac/F. wf_f1.py = link_all/wf_v1f.py with F1/F1L/F1LL.
- 12:10 F1 REPRO OK: rebuilt F1 s1 = rugwave F1 (20 Nov, 2.8e-17), fac2 F1 (30 Nov 1.8e-15, 1 Dec 1.1e-16); q98 cuts identical.
- 12:15 link_x.py (copy of fplink/link.py + 4 factory link extras lkx_*; lk_* columns identical to link_best).
- 12:20 det_lf.py (= fac2/det2.py OLD on a COPY of pipeline-fac/cache + link inputs). OLD rebuild vs fac2 OLD_s1: corr 0.995,
  same 0.2 decision 99.2-99.6%, max |dP| 0.11 (cache changed since 2 Dec; labels identical). Compare OLD-rebuilt vs new variants.
- 12:38 STAGE_1 written (seed 1, 30 Nov-6 Dec): F1+LINK +1.82 DD -0.93 vs F1 +0.62 DD -1.19; detector +LINK catches 2-3 pts more
  rugs on F1 picks; any veto wipes the newest week's profit (good coins blocked ~48% at 0.2).
- running: 4 F1 workers (tasks_f1.txt), 1 detector pool NPROC=3 (tasks_det.txt, OLD/LK/LX 4 seeds then LT).
- 12:41 STAGE_2 (seed 1 all periods): F1+LITE passes s1, F1+LINK fails (TEST profit -28%); new detector ~= old (AUC .968 vs .967); 0.2 veto ~-22% profit.
- 13:05 F1 walk-forward done (456 tasks). Detector: LT (lite) dropped for seeds 2-4 (memory-bound: only ~4 GB free on box; LT=OLD on stage 1).
- 13:06 F1 4 seeds: F1 = pure F1 study (TUNE +0.795 -0.50/-0.58). F1+LINK FAIL 1/4 94%, F1+LITE FAIL 2/4 98%. STAGE_3 written.
- 13:27 ALL DONE. 4-seed detector OLD/LK/LX + LT seed 1. summary.txt, report_final.txt, report_lt1.txt, pnl_f1_link.png, pnl_fac_link.png.
