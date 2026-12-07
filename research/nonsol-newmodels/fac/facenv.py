"""nonsol-newmodels copy: FAC_CACHE (default ../cache = SOL + non-SOL universe), launch tables = ../launches (nonsol-exits table)."""
import os, glob
NM = '/root/aiden-bot/research/nonsol-newmodels'
CACHE = os.environ.get('FAC_CACHE', f'{NM}/cache')
LAST = os.environ.get('FAC_LAST', '9999-12-31')
LDIR = os.environ.get('FAC_LDIR', f'{NM}/launches')
LFILES = [f for f in sorted(glob.glob(f'{LDIR}/*.parquet')) if os.path.basename(f)[:10] <= LAST]
