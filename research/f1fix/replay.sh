#!/bin/bash
# replay 2 Dec relay hours 00..$1 from the 1 Dec saved state with the paper engine (research mode, no models) into f1fix/work,
# then write the 2 Dec launch table to f1fix/pl/launches (copy of research/fastrug/replay2.sh)
set -e
cd /root/aiden-bot/research/f1fix
H=$1
F=""
for h in $(seq -w 0 $H); do F="$F /root/pump-feed/data/frames/2026-12-02/relay-$h.ndjson.gz"; done
rm -rf work/run; mkdir -p work/run
/root/aiden-bot/target/release/aiden-paper --no-models --research --out work/run --state /root/aiden-bot/pipeline/states/state-2026-12-01.bin --replay $F > work/run/replay.log 2>&1
AIDEN_PIPELINE=/root/aiden-bot/research/f1fix/pl /root/skadoosh-pump/.venv/bin/python -c "
import sys; sys.path.insert(0,'/root/aiden-bot/learner'); import daily; daily.write_tables('work/run/launches.jsonl.gz', ['2026-12-02'])"
ls -la pl/launches
echo REPLAY_DONE
