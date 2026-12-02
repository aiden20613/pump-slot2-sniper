"""Compact stage tables for Discord (code blocks) from grid.csv -> scratch/exits/STAGE_1.txt, STAGE_2.txt."""
import pandas as pd
O = '/root/aiden-bot/research/exits'; S = '/root/.hermes/cache/scratch/exits'
W = pd.read_csv(f'{O}/grid.csv'); B = W[(W.fill == 'slot') & (~W.cap)]
HDR = (f"{'option':24s} {'TEST/d':>7s} {'DD':>6s} {'wSeed':>6s} {'wDay':>6s} {'win%':>4s} {'aWin':>5s} {'aLoss':>5s} {'rug%':>4s} {'hold':>4s} | {'TUNE/d':>6s} {'DD':>6s}")
def line(r):
    return (f"{r.name:24s} {r.TEST_sol_day:+7.3f} {r.TEST_dd:+6.2f} {r.TEST_dd_worst:+6.2f} {r.TEST_worst_day:+6.2f} {r.TEST_win*100:4.0f} {r.TEST_avg_win*100:+5.0f} "
            f"{r.TEST_avg_loss*100:+5.0f} {r.TEST_rug*100:4.0f} {r.TEST_hold:4.0f} | {r.TUNE_sol_day:+6.3f} {r.TUNE_dd:+6.2f}")
head = ("SIMULATED, F1 picks, 4 seeds (mean; wSeed = worst seed DD), tiers sizing 0.0425 x [0.5,1,1,1,2], fill = end of trigger slot (= engine/replay)\n"
        "TEST 17-25 Nov (9 days), TUNE 30 Oct-16 Nov (18 days). SOL/day, max DD in SOL, wDay = worst day (seed mean), avg win/loss in %/buy, hold in s.\n"
        "Baseline check: re-sim of +30/-20/120 s = TEST +0.844/day DD -0.557 (worst seed -0.683), TUNE +0.798 DD -0.501 -> identical to the known baseline; per coin 99.70% of picks give the exact stored ret.\n")
b120 = B[B.name.str.endswith(' 120s') & ~B.name.str.contains('trail')].sort_values('TEST_dd', ascending=False)
with open(f'{S}/STAGE_1.txt', 'w') as f:
    f.write('STAGE 1: TP x SL grid, time limit 120 s, sorted by TEST max DD\n' + head + '```\n' + HDR + '\n' + '\n'.join(line(r) for r in b120.itertuples()) + '\n```\n')
rest = B[~B.name.str.endswith(' 120s') | B.name.str.contains('trail')].sort_values('TEST_dd', ascending=False)
sel = pd.concat([rest.head(14), rest[rest.name.str.contains('trail|TP\\+100 SL-60|TP\\+100 SL-20|TPnone SLnone', regex=True)]]).drop_duplicates('name')
with open(f'{S}/STAGE_2.txt', 'w') as f:
    f.write('STAGE 2: 300 / 600 s holds + trailing stops (trail X% from the peak once +30% is reached), sorted by TEST max DD\n' + head +
            '```\n' + HDR + '\n' + next(line(r) for r in B[B.name == "TP+30 SL-20 120s"].itertuples()) + '   <- now\n' + '\n'.join(line(r) for r in sel.itertuples()) + '\n```\n')
print(open(f'{S}/STAGE_1.txt').read()); print(open(f'{S}/STAGE_2.txt').read())
