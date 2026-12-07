#!/bin/sh
cd /root/aiden-bot/research/delay
NP=8 /root/skadoosh-pump/.venv/bin/python xd.py extract $(cat files.txt) > cache/x.log 2>&1
echo done >> cache/x.log
