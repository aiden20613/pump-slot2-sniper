#!/bin/sh
cd /root/aiden-bot/research/skidea
NP=${NP:-7} /root/skadoosh-pump/.venv/bin/python xall.py extract $(cat files.txt) > logs/x.log 2>&1
echo done >> logs/x.log
