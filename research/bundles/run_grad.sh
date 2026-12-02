#!/bin/bash
cd /root/aiden-bot/research/bundles
rm -f out/grad-2026-11-18-18.parquet
ls -d /root/pump-feed/data/frames/2026-11-{10..20} | xargs -n1 basename | \
  xargs -P 4 -I{} systemd-run --scope --quiet -p CPUQuota=100% -p MemoryMax=2G nice -n 19 \
  /root/skadoosh-pump/.venv/bin/python grad_extract.py {} 2>&1 | grep -vi warn
