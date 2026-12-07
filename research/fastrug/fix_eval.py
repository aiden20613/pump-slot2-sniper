p = '/root/aiden-bot/research/fastrug/eval.py'; s = open(p).read()
s = s.replace("""PER = {'ALL 20Nov-2Dec': ('2026-11-20', '2026-12-02'), '20-25 Nov': ('2026-11-20', '2026-11-25'), '26Nov-1Dec': ('2026-11-26', '2026-12-01'),
       '29Nov-1Dec': ('2026-11-29', '2026-12-01'), '2 Dec 00-12h': ('2026-12-02', '2026-12-02')}""",
"""PER = {'26Nov-2Dec12h': ('2026-11-26', '2026-12-02'), '26Nov-1Dec': ('2026-11-26', '2026-12-01'),
       '29Nov-1Dec': ('2026-11-29', '2026-12-01'), '2Dec 00-12h': ('2026-12-02', '2026-12-02')}""")
s = s.replace("DAYS = pd.date_range('2026-11-20', '2026-12-02')", "DAYS = pd.date_range('2026-11-26', '2026-12-02')")
s = s.replace("THR = [0.2, 0.3, 0.4]", "THR = [0.2, 0.3]")
s = s.replace("""    for f in sorted(glob.glob(f'{C}/hr/*_s{seed}_2026-11-20_2026-12-02.parquet')):
        nm = re.sub(rf'_s{seed}_2026-11-20_2026-12-02\\.parquet$', '', os.path.basename(f))
        out[nm] = pd.read_parquet(f, columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p
    return out""", """    want = os.environ.get('VARS', 'OLD_N_none,OLD_H_none,GEN_H_hl24').split(',')
    for nm in want:
        fl = sorted(glob.glob(f'{C}/hr/{nm}_s{seed}_*.parquet'))
        if not fl: continue
        out[nm] = pd.concat([pd.read_parquet(f, columns=['mint', 'p']) for f in fl]).drop_duplicates('mint').set_index('mint').p
    return out""")
s = s.replace("for purple in (True, False):", "for purple in ((True, False) if os.environ.get('NOPURPLE') else (True,)):")
s = s.replace("SEEDS', '1,2,3,4'", "SEEDS', '1,2'")
open(p, 'w').write(s)
