"""f1fix copy: launch tables = pipeline/launches (<= 1 Dec, read-only) + f1fix/pl/launches (2 Dec partial replay)."""
import os, glob
CACHE = os.environ.get('FAC_CACHE', '/root/aiden-bot/research/hotfix/ext/cache')
LAST = os.environ.get('FAC_LAST', '9999-12-31')
_A = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if os.path.basename(f)[:10] <= '2026-12-01']
_B = sorted(glob.glob('/root/aiden-bot/research/hotfix/ext/pl/launches/*.parquet'))
LFILES = [f for f in _A + _B if os.path.basename(f)[:10] <= LAST]
