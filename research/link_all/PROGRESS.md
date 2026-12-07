# link_all PROGRESS (started 7 Dec 03:20 UTC)
- 03:20 setup; copied pipeline-fac cache (feats, feats2, targets, x/tr_*) to scratch/link_all/fac for V1F rows 4-6 Dec.
- 03:25 V1F matrix: XL.npy (<= 3 Dec) + nightly-learner build on the cache copy for 4-6 Dec (prep_v1f.py). Parity nightly vs XL
  on <= 3 Dec: 92 of 1,004,272 rows differ (nmf_n60/syf_n60 only, known). Link rows found for 100% of V1F rows.
- 03:30 BASELINE REPRODUCTION OK (repro_check.txt): rebuilt V1F BASE scores = facgate ALL (max diff 6e-17) on 2 spot days;
  paper base/copy/ens/shape/template = stored paper1/stackfp scores (<= 9e-14) on 6 spot days.
  Period numbers from stored scores: V1F BASE TUNE +0.769 -0.46/-0.50, TEST +0.836 -0.58/-0.62, NEW +0.668 -0.66/-0.90 (= rwfix);
  paper with-pause rows = paper1 report exactly (copy +0.321/+0.252/+0.161, T+T DD -0.544/-0.561 etc.).
- 03:30 running: 2 V1F workers (tasks_v1f.txt: seed-1 quick 30 Nov-6 Dec first) + 2 paper workers (tasks_paper.txt: baselines 3-6 Dec,
  then +L/+LL seed by seed). Each worker own scope 200%, 3-3.5G.
- 03:26 QUICK STAGE (V1F seed 1 only, 30 Nov-6 Dec, live rule; NOT a verdict):
    V1F          +2.65 SOL, max DD -1.46, 282 buys/day, rugs 25.8%
    V1F+LINK     +3.58 SOL, max DD -1.13, rugs 25.3%
    V1F+LITE     +3.56 SOL, max DD -1.65
    FIX25        +4.79 SOL, max DD -1.05
    FIX25+LINK   +4.55 SOL, max DD -0.88 (smallest DD)
    FIX25+LITE   +5.04 SOL, max DD -1.38
  -> LINK helps V1F on the newest week for seed 1 (more profit, smaller DD); 4-seed TUNE/TEST run continues.
- 03:50 V1F seed 1, all periods (report_v1s1.txt; 1 seed, not a verdict): V1F+LINK TUNE +0.839 DD -0.44 (V1F +0.753 -0.47),
  TEST +0.719 DD -0.84 (V1F +0.876 -0.57) -> worse TEST, same pattern as fp. V1F+LITE TEST DD -0.76. FIX25+LITE better DD in
  TUNE+TEST than V1F at 101% profit (seed 1); FIX25+LINK TEST DD -0.58 vs -0.57 (miss). Link inputs = 2.9% of gain (lk_ret #12).
  Seeds 2-4 running (~1 h), paper models running in parallel.
- 04:52 V1F 4 SEEDS DONE (report_v1f.txt). vs V1F (live): V1F+LINK FAIL 0/4 (100% profit), V1F+LITE FAIL 1/4 (103%),
  FIX25+LINK FAIL 2/4 (95%), FIX25+LITE PASS 3/4 (99%) - but FIX25 alone also passes 3/4 (95%); vs FIX25 the lite adds
  only 2/4 (105%) -> the pass comes from the fixed line. Upside: 2-6 Dec V1F+LINK +0.465 SOL/day vs +0.275, DD -1.00 vs -1.22 mean.
  Paper workers 3-4 started (4 paper workers now).
- 05:02 PAPER seed 1 done (report_ps1.txt, 1 seed, not a verdict; crash pause ON): link inputs lift TUNE profit for every model
  (+0.02..+0.13 SOL/day). DD better in TUNE+TEST on seed 1 for shape (+LINK, +LITE) and base (+LINK, +LITE); copy, ens, template
  get a worse TEST DD (ens+LINK TEST -0.88 vs -0.62). Seeds 2-4 running (4 workers, ~45 min per seed).
- 05:45 PAPER seeds 1-2 done (report_ps12.txt, 2 seeds): link raises TUNE profit for all 5 models; only base+LITE has better
  TUNE+TEST DD on 2/2 seeds (190% profit); copy/ens/template/shape 0-1 of 2. 2-6 Dec: LINK worse for copy/ens/template, LITE
  ~equal or better for copy/shape. Seeds 3-4 running (~45 min).
- 07:15 ALL DONE (4 seeds, V1F + 5 paper models). summary.txt, report_final.txt, pnl_v1f_link.png, pnl_models_link.png.
  Verdict: only FIX25+LITE (3/4, 99%; but FIX25 alone passes too) and base+LITE (4/4, 164%) pass; everything else fails.
