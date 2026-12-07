#!/bin/sh
cd /root/aiden-bot/research/skidea
for s in 2 3 4; do /root/skadoosh-pump/.venv/bin/python deep.py $s > logs/deep_s$s.log 2>&1 & done
wait
