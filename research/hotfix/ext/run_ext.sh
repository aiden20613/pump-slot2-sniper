#!/bin/bash
# extend the 2 Dec cache to 17:30 UTC (copies of f1fix replay/prep/build_new/prep_x with paths -> hotfix/ext)
set -e
cd /root/aiden-bot/research/hotfix/ext
PY=/root/skadoosh-pump/.venv/bin/python
bash replay.sh 17
bash prep.sh 17
$PY build_new.py
$PY prep_x.py
echo EXT_DONE
