#!/bin/bash
# Fixed picks: BASE (current models) for the new days 11-25..11-29 (4 threads = nonsol-live) + parity day 11-24.
cd /root/aiden-bot/research/nonsol-exits
PY=/root/skadoosh-pump/.venv/bin/python
T() { /usr/bin/time -f "%e s wall, peak RSS %M KB: $*" "$@"; }
FIRST_OOS=2026-11-24 LAST_OOS=2026-11-24 T $PY wf.py BASE_parity B,C 11 > wf_parity.log 2>&1
$PY import_base.py parity >> wf_parity.log 2>&1
FIRST_OOS=2026-11-25 T $PY wf.py BASE B,C 11 22 33 44 > wf_base.log 2>&1
echo done > wf_base.done
