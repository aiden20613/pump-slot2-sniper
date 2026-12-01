"""Paths for the production copy of the factory-detector pipeline (research/protect/fac = research/factory + 29 Nov).
FAC_CACHE: the durable cache dir (default pipeline-fac/cache); FAC_LAST: only launch tables of days <= FAC_LAST."""
import os, glob
CACHE = os.environ.get('FAC_CACHE', '/root/aiden-bot/pipeline-fac/cache')
LAST = os.environ.get('FAC_LAST', '9999-12-31')
LFILES = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if os.path.basename(f)[:10] <= LAST]
